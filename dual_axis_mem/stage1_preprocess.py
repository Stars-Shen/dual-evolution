"""Stage-1 offline preprocessing and resumable SQLite/JSONL cache (spec v1.1 §5).

Responsibilities:
1. Read ``locomo3_minidev_v3.json`` strictly read-only, verify its SHA-256 when
   configured, strip ``evolution_qa`` (and all other gold/annotation keys), and
   sequentially normalise every session's ``dia_id`` values (eliminating ``_inj_``
   markers while preserving a full reversible ``original_to_runtime`` /
   ``runtime_to_original`` mapping table for evaluation traceability).
2. Extract atomic propositions and 3-way certainty labels (``Factual_Action``,
   ``Tentative_Wish``, ``Emotional_Vent``) per session via Qwen3-8B with mandatory
   ``enable_thinking=False``, Guided Decoding, strict Pydantic JSON validation,
   ``asyncio`` concurrency control, and automatic exponential-backoff retries.
3. Encode every extracted atomic statement via ``Qwen3EmbeddingEncoder.encode_memory``
   (official SentenceTransformer / vLLM Last-Token Pooling with ``padding_side="left"``
   and ``normalize_embeddings=True``, NO prefix for memory items; asymmetric
   instruction prefix reserved for ``encode_query``).
4. Persist session outputs into SQLite keyed by ``(sample_id, session_id, content_hash)``
   for instant cache hits and crash-safe checkpoint resumption, with optional JSONL export.
5. Provide a lightweight cosine distribution statistics utility for recalibrating
   ``tau_attach``, ``theta_var``, and ``tau_ripple`` on Qwen3-Embedding-0.6B vectors.
"""
from __future__ import annotations

import asyncio
import copy
import dataclasses
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

try:
    from .config import (
        CERTAINTY_LABELS,
        EMBEDDING_CALIBRATION_PARAMS,
        MODALITY_SCORES,
        DualAxisConfig,
        EmbeddingConfig,
        LLMConfig,
    )
    from .schema import AtomicLeaf, CertaintyLabel
except ImportError:
    from config import (
        CERTAINTY_LABELS,
        EMBEDDING_CALIBRATION_PARAMS,
        MODALITY_SCORES,
        DualAxisConfig,
        EmbeddingConfig,
        LLMConfig,
    )
    from schema import AtomicLeaf, CertaintyLabel


_SESSION_KEY_RE = re.compile(r'^session_(\d+)$')
_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_LOCOMO_DATE_FORMAT = '%I:%M %p on %d %B, %Y'


def _assert_live_models_allowed(component: str) -> None:
    if os.environ.get('DAM_FORBID_LIVE_MODELS') == '1':
        raise RuntimeError(
            f'Live model inference blocked for {component} because DAM_FORBID_LIVE_MODELS=1'
        )


# --------------------------------------------------------------------------- #
# Dataset loading, gold stripping, timestamp parsing, and dia_id normalisation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SanitizedTurn:
    dia_id: str
    original_dia_id: str
    speaker: str
    text: str
    rendered_text: str


@dataclass(frozen=True)
class SanitizedSession:
    sample_id: str
    session_id: int
    session_key: str
    session_date_time: str
    timestamp_days: float
    turns: Tuple[SanitizedTurn, ...]
    participants: Tuple[str, ...] = ()


@dataclass(frozen=True)
class SanitizedSample:
    sample_id: str
    conversation: Dict[str, Any]
    sessions: Tuple[SanitizedSession, ...]
    dia_id_mapping: Dict[str, Dict[str, str]]  # {'original_to_runtime': ..., 'runtime_to_original': ...}


@dataclass(frozen=True)
class SanitizedDataset:
    dataset_path: Path
    dataset_sha256: str
    samples: Tuple[SanitizedSample, ...]
    dia_id_mappings: Dict[str, Dict[str, Dict[str, str]]]


def parse_locomo_datetime(value: str) -> datetime:
    """Parse LoCoMo timestamps like '11:01 am on 17 December, 2022' (or ISO-8601)."""
    text = value.strip()
    # Normalise lowercase am/pm for locale-independent strptime.
    normalised = re.sub(r'\b(am|pm)\b', lambda m: m.group(1).upper(), text, flags=re.IGNORECASE)
    try:
        return datetime.strptime(normalised, _LOCOMO_DATE_FORMAT)
    except ValueError:
        return datetime.fromisoformat(text)


def sorted_session_keys(conversation: Mapping[str, Any]) -> List[str]:
    matched = []
    for key in conversation:
        m = _SESSION_KEY_RE.match(key)
        if m:
            matched.append((int(m.group(1)), key))
    matched.sort(key=lambda pair: pair[0])
    return [key for _, key in matched]


def _render_turn_text(turn: Mapping[str, Any], include_image_captions: bool) -> str:
    text = str(turn.get('text', '')).strip()
    if include_image_captions:
        caption = str(turn.get('blip_caption', '') or '').strip()
        if caption:
            return f'{text} [shares a photo: {caption}]' if text else f'[shares a photo: {caption}]'
    return text


def sanitize_samples(
    raw_samples: Sequence[Mapping[str, Any]],
    *,
    keep_sample_keys: Sequence[str] = ('sample_id', 'conversation'),
    include_image_captions: bool = True,
) -> Tuple[Tuple[SanitizedSample, ...], Dict[str, Dict[str, Dict[str, str]]]]:
    """Strip gold/annotation keys (incl. ``evolution_qa``) and normalise ``dia_id`` sequentially.

    Never mutates ``raw_samples`` in place.
    """
    keep_set = set(keep_sample_keys)
    sanitized_samples: List[SanitizedSample] = []
    all_mappings: Dict[str, Dict[str, Dict[str, str]]] = {}

    for raw in raw_samples:
        sample_id = str(raw['sample_id'])
        # Copy only allowed keys (strictly stripping evolution_qa, qa, event_summary, etc.).
        filtered = {k: copy.deepcopy(v) for k, v in raw.items() if k in keep_set}
        if 'evolution_qa' in filtered:
            raise ValueError('evolution_qa must be stripped before preprocessing')
        conv: Dict[str, Any] = filtered['conversation']

        session_keys = sorted_session_keys(conv)
        if not session_keys:
            raise ValueError(f'sample {sample_id} has no session_* entries')

        first_dt_str = str(conv[f'{session_keys[0]}_date_time'])
        t0 = parse_locomo_datetime(first_dt_str)
        conv_participants = tuple(
            sorted(
                {
                    str(conv[k]).strip()
                    for k in ('speaker_a', 'speaker_b')
                    if k in conv and str(conv[k]).strip()
                }
            )
        )

        orig_to_runtime: Dict[str, str] = {}
        runtime_to_orig: Dict[str, str] = {}
        sanitized_sessions: List[SanitizedSession] = []

        for skey in session_keys:
            s_num = int(skey.split('_', 1)[1])
            dt_str = str(conv[f'{skey}_date_time'])
            dt = parse_locomo_datetime(dt_str)
            timestamp_days = max(0.0, (dt - t0).total_seconds() / 86400.0)

            turns_list: List[SanitizedTurn] = []
            for turn_idx, turn in enumerate(conv[skey], start=1):
                original_id = str(turn['dia_id'])
                normalised_id = f'D{s_num}:{turn_idx}'
                if original_id in orig_to_runtime:
                    raise ValueError(f'duplicate original dia_id {original_id} in {sample_id}/{skey}')
                turn['dia_id'] = normalised_id
                orig_to_runtime[original_id] = normalised_id
                runtime_to_orig[normalised_id] = original_id
                turns_list.append(
                    SanitizedTurn(
                        dia_id=normalised_id,
                        original_dia_id=original_id,
                        speaker=str(turn['speaker']).strip(),
                        text=str(turn.get('text', '')).strip(),
                        rendered_text=_render_turn_text(turn, include_image_captions),
                    )
                )

            session_speakers = tuple(
                sorted(set(conv_participants) | {t.speaker for t in turns_list if t.speaker})
            )
            sanitized_sessions.append(
                SanitizedSession(
                    sample_id=sample_id,
                    session_id=s_num,
                    session_key=skey,
                    session_date_time=dt_str,
                    timestamp_days=timestamp_days,
                    turns=tuple(turns_list),
                    participants=session_speakers,
                )
            )

        if '_inj_' in json.dumps(conv, ensure_ascii=False):
            raise ValueError(f'_inj_ marker remained in sanitised conversation {sample_id}')

        mapping = {
            'original_to_runtime': orig_to_runtime,
            'runtime_to_original': runtime_to_orig,
        }
        all_mappings[sample_id] = mapping
        sanitized_samples.append(
            SanitizedSample(
                sample_id=sample_id,
                conversation=conv,
                sessions=tuple(sanitized_sessions),
                dia_id_mapping=mapping,
            )
        )

    return tuple(sanitized_samples), all_mappings


def load_and_sanitize_dataset(
    dataset_path: Path,
    *,
    expected_sha256: Optional[str] = None,
    keep_sample_keys: Sequence[str] = ('sample_id', 'conversation'),
    include_image_captions: bool = True,
) -> SanitizedDataset:
    """Read a LoCoMo Mini-Dev dataset file strictly read-only and sanitise it."""
    path = Path(dataset_path)
    raw_bytes = path.read_bytes()
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(
            f'Dataset SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual_sha256}'
        )
    raw_data = json.loads(raw_bytes.decode('utf-8'))
    samples, mappings = sanitize_samples(
        raw_data,
        keep_sample_keys=keep_sample_keys,
        include_image_captions=include_image_captions,
    )
    return SanitizedDataset(
        dataset_path=path,
        dataset_sha256=actual_sha256,
        samples=samples,
        dia_id_mappings=mappings,
    )


def compute_session_content_hash(
    session: SanitizedSession,
    cfg: DualAxisConfig,
) -> str:
    """Deterministic SHA-256 content hash for ``(sample_id, session_id, content_hash)`` caching."""
    payload = {
        'sample_id': session.sample_id,
        'session_id': session.session_id,
        'session_date_time': session.session_date_time,
        'timestamp_days': round(session.timestamp_days, 9),
        'prompt_version': cfg.stage1.prompt_version,
        'include_image_captions': cfg.stage1.include_image_captions,
        'llm_model': cfg.llm.model_name,
        'embed_model_id': cfg.embedding.model_id,
        'turns': [
            {'dia_id': t.dia_id, 'speaker': t.speaker, 'text': t.rendered_text}
            for t in session.turns
        ],
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()


# --------------------------------------------------------------------------- #
# Guided-decoding extraction schema, prompt, and strict validation
# --------------------------------------------------------------------------- #
class ExtractedStatementItem(BaseModel):
    model_config = ConfigDict(extra='forbid')
    dia_id: str = Field(min_length=1)
    speaker: str = Field(min_length=1)
    text: str = Field(min_length=1)
    certainty_label: CertaintyLabel


class SessionExtractionOutput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    statements: List[ExtractedStatementItem]


def build_extraction_json_schema(
    session: SanitizedSession,
    *,
    max_items: int = 80,
) -> Dict[str, Any]:
    """Self-contained JSON Schema (no $defs/$ref) for vLLM xgrammar/outlines guided decoding."""
    valid_dia_ids = [t.dia_id for t in session.turns]
    valid_speakers = list(session.participants) or sorted({t.speaker for t in session.turns if t.speaker})

    dia_id_schema: Dict[str, Any] = {'type': 'string', 'minLength': 1}
    if valid_dia_ids:
        dia_id_schema['enum'] = valid_dia_ids

    speaker_schema: Dict[str, Any] = {'type': 'string', 'minLength': 1}
    if valid_speakers:
        speaker_schema['enum'] = valid_speakers

    return {
        'type': 'object',
        'additionalProperties': False,
        'required': ['statements'],
        'properties': {
            'statements': {
                'type': 'array',
                'maxItems': max_items,
                'items': {
                    'type': 'object',
                    'additionalProperties': False,
                    'required': ['dia_id', 'speaker', 'text', 'certainty_label'],
                    'properties': {
                        'dia_id': dia_id_schema,
                        'speaker': speaker_schema,
                        'text': {'type': 'string', 'minLength': 1},
                        'certainty_label': {
                            'type': 'string',
                            'enum': list(CERTAINTY_LABELS),
                        },
                    },
                },
            }
        },
    }


def build_extraction_messages(session: SanitizedSession, *, max_statements: int = 140) -> List[Dict[str, str]]:
    """Single-purpose prompt: ONLY atomic statement extraction + 3-way certainty classification."""
    system_prompt = (
        'You are a precise conversational memory extractor. Perform ONLY two tasks in one pass:\n'
        '1. Extract concise, standalone atomic third-person propositions for genuine facts, '
        'preferences, past history, schedules, or tentative ideas stated in the dialogue turns:\n'
        '   - Multi-sentence completeness: when a turn states multiple distinct facts or preferences, '
        'extract a separate proposition for each point (never drop trailing clauses or collapse '
        'specific named foods, dishes, artists, books, pets, venues, or home locations into vague '
        'category words).\n'
        '   - Preserve temporal qualifiers and contrasts verbatim (e.g. "used to do X when younger '
        'but has not in a while", explicit dates, durations, frequencies, and negations).\n'
        '   - Preserve semantic agent: keep the exact initiator/organizer/giver of events (e.g. '
        'distinguish "X\'s siblings organized/threw Y for X" from "X organized/had Y with siblings").\n'
        '   - Split mixed turns: if a speaker mentions BOTH an unconfirmed idea/wondering AND their '
        'current ongoing habit in the same turn (e.g. "thinking about Y, but still doing X for now"), '
        'emit TWO separate statements — one "Tentative_Wish" for Y and one "Factual_Action" for still doing X.\n'
        '   - Skip phatic/empathy backchannels: if a turn is ONLY listener comfort, sympathy, empathy, '
        'agreement, greeting, or a courtesy follow-up question about the other speaker\'s state '
        '(introducing no new objective fact, preference, plan, or life event of the speaker), '
        'emit NO items for that turn.\n'
        '   - Resolve pronouns using this session context.\n'
        '2. Classify each proposition into exactly one certainty_label:\n'
        '   - "Factual_Action": established fact, current/past habit, preference, appreciation, '
        'completed event, or confirmed state.\n'
        '   - "Tentative_Wish": tentative idea, wondering, undecided consideration, wish, or unconfirmed option.\n'
        '   - "Emotional_Vent": momentary negative emotional venting, complaining, burnout, frustration, '
        'exaggeration, or sarcasm (do NOT label calm positive appreciation as "Emotional_Vent").\n'
        '   - Pragmatic frame preservation: when decomposing a multi-clause turn uttered in a clear '
        'context of complaining, venting, burnout, exaggeration, or sarcasm, EVERY emotion-driven '
        'extreme assertion in that turn MUST inherit "Emotional_Vent" — NEVER strip the emotional '
        'context and bleach trailing clauses into "Factual_Action".\n'
        'Do NOT perform memory updates, conflict resolution, clustering, or boundary classification. '
        f'Return strict JSON with key "statements" (at most {max_statements} items) and keys '
        '"dia_id", "speaker", "text", "certainty_label".'
    )
    transcript_lines = [
        f'[{t.dia_id}] {t.speaker}: {t.rendered_text}'
        for t in session.turns
    ]
    user_prompt = (
        f'Session: {session.session_key} | Date: {session.session_date_time} '
        f'(day {session.timestamp_days:.2f})\n'
        'Dialogue:\n' + '\n'.join(transcript_lines)
    )
    return [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': user_prompt},
    ]


def parse_and_validate_extraction(
    raw_content: str,
    session: SanitizedSession,
    *,
    finish_reason: str = 'stop',
    max_statements: int = 80,
    max_statement_chars: int = 400,
) -> SessionExtractionOutput:
    """Strictly parse and validate Qwen3-8B JSON extraction output."""
    if finish_reason != 'stop':
        raise ValueError(f'Incomplete generation: finish_reason={finish_reason!r}')
    if '<think>' in raw_content or '</think>' in raw_content:
        raise ValueError('Thinking tags detected in output; enable_thinking=False was violated')

    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise ValueError(f'Malformed JSON from LLM: {exc}') from exc

    try:
        output = SessionExtractionOutput.model_validate(parsed)
    except ValidationError as exc:
        raise ValueError(f'Extraction JSON failed schema validation: {exc}') from exc

    if len(output.statements) > max_statements:
        raise ValueError(f'Too many statements ({len(output.statements)} > {max_statements})')

    valid_turns = {t.dia_id: t for t in session.turns}
    valid_speakers = set(session.participants) | {t.speaker for t in session.turns}
    cleaned: List[ExtractedStatementItem] = []

    for item in output.statements:
        if '_inj_' in item.dia_id:
            raise ValueError(f'Raw "_inj_" dia_id in LLM output: {item.dia_id}')
        if item.dia_id not in valid_turns:
            raise ValueError(f'Unknown dia_id {item.dia_id!r} for {session.sample_id}/{session.session_key}')
        if item.speaker not in valid_speakers:
            raise ValueError(f'Unknown speaker {item.speaker!r} for {session.sample_id}/{session.session_key}')
        text = item.text.strip()
        if not text:
            raise ValueError('Empty atomic statement text')
        if len(text) > max_statement_chars:
            raise ValueError(f'Statement exceeds max_statement_chars ({len(text)} > {max_statement_chars})')
        cleaned.append(
            ExtractedStatementItem(
                dia_id=item.dia_id,
                speaker=item.speaker,
                text=text,
                certainty_label=item.certainty_label,
            )
        )

    return SessionExtractionOutput(statements=cleaned)


# --------------------------------------------------------------------------- #
# Async Qwen3-8B vLLM client (enable_thinking=False + Guided Decoding + Retry)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LLMResponse:
    content: str
    finish_reason: str = 'stop'
    model: str = 'Qwen3-8B'
    endpoint: str = ''
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class AsyncLLMClient(Protocol):
    async def complete_json(
        self,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        *,
        max_tokens: int,
    ) -> LLMResponse: ...


def build_vllm_chat_request(
    llm_cfg: LLMConfig,
    messages: List[Dict[str, str]],
    json_schema: Dict[str, Any],
    *,
    max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Construct a vLLM /v1/chat/completions payload with enable_thinking=False + Guided Decoding."""
    if llm_cfg.enable_thinking:
        raise ValueError('enable_thinking must be False for Qwen3-8B extraction')

    payload: Dict[str, Any] = {
        'model': llm_cfg.model_name,
        'messages': messages,
        'temperature': llm_cfg.temperature,
        'max_tokens': max_tokens if max_tokens is not None else llm_cfg.max_tokens_extract,
        'chat_template_kwargs': {'enable_thinking': False},
    }
    if llm_cfg.guided_decoding == 'guided_json':
        payload['guided_json'] = json_schema
    elif llm_cfg.guided_decoding == 'json_schema':
        payload['response_format'] = {
            'type': 'json_schema',
            'json_schema': {
                'name': 'stage1_atomic_extraction',
                'schema': json_schema,
                'strict': True,
            },
        }
    else:
        raise ValueError(f'Unsupported guided_decoding mode: {llm_cfg.guided_decoding!r}')

    if llm_cfg.guided_decoding_backend is not None:
        payload['guided_decoding_backend'] = llm_cfg.guided_decoding_backend
    return payload


class VLLMQwen3Client:
    """Async HTTP client targeting local vLLM Qwen3-8B replicas."""

    def __init__(self, llm_cfg: LLMConfig) -> None:
        _assert_live_models_allowed('VLLMQwen3Client')
        if llm_cfg.enable_thinking:
            raise ValueError('VLLMQwen3Client requires enable_thinking=False')
        self.cfg = llm_cfg
        self._rr_idx = 0
        self._client: Optional[httpx.AsyncClient] = None
        self._ep_queue: Optional[asyncio.Queue[str]] = None
        self._ep_queue_loop: Optional[asyncio.AbstractEventLoop] = None

    def _get_ep_queue(self) -> asyncio.Queue[str]:
        loop = asyncio.get_running_loop()
        if self._ep_queue is None or self._ep_queue_loop is not loop:
            q: asyncio.Queue[str] = asyncio.Queue()
            for ep in self.cfg.endpoints:
                q.put_nowait(ep)
            self._ep_queue = q
            self._ep_queue_loop = loop
        return self._ep_queue

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            # trust_env=False matches existing project baselines so proxies never hijack localhost.
            self._client = httpx.AsyncClient(
                trust_env=False,
                timeout=httpx.Timeout(self.cfg.request_timeout_s),
            )
        return self._client

    def _next_endpoint(self) -> str:
        ep = self.cfg.endpoints[self._rr_idx % len(self.cfg.endpoints)]
        self._rr_idx += 1
        return ep

    async def complete_json(
        self,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        *,
        max_tokens: int,
    ) -> LLMResponse:
        _assert_live_models_allowed('VLLMQwen3Client.complete_json')
        client = await self._get_client()
        total_attempts = self.cfg.max_retries + 1
        last_err: Optional[Exception] = None

        req_keys = list(json_schema.get('required', []))
        allowed_keys = set((json_schema.get('properties') or {}).keys())
        disallow_extra = json_schema.get('additionalProperties') is False

        for attempt in range(total_attempts):
            payload = build_vllm_chat_request(self.cfg, messages, json_schema, max_tokens=max_tokens)
            if attempt >= 1:
                # Guard against vLLM 0.8.5 xgrammar whitespace-runaway loops on retries:
                # fall back to json_object mode + mild presence_penalty + concrete key spec
                # (never dump raw JSON Schema object text or 8B may echo the schema itself).
                payload.pop('guided_json', None)
                payload['response_format'] = {'type': 'json_object'}
                payload['presence_penalty'] = 0.15
                props = json_schema.get('properties') or {}
                key_specs = ', '.join(
                    f'"{k}" ({props[k].get("enum") or props[k].get("type", "any")})'
                    for k in req_keys
                    if k in props
                )
                schema_hint = (
                    '\nIMPORTANT: Output ONLY a concrete single-line JSON data instance '
                    f'containing exact top-level keys [{key_specs}] (do NOT output a JSON Schema definition).'
                )
                patched_msgs = [dict(m) for m in messages]
                patched_msgs[-1]['content'] = patched_msgs[-1]['content'] + schema_hint
                payload['messages'] = patched_msgs

            ep_queue = self._get_ep_queue()
            endpoint = await ep_queue.get()
            url = f'{endpoint}/chat/completions'
            try:
                t_req = time.perf_counter()
                try:
                    response = await client.post(url, json=payload)
                finally:
                    ep_queue.put_nowait(endpoint)
                elapsed_ms = (time.perf_counter() - t_req) * 1000.0
                if response.status_code in _RETRYABLE_STATUS_CODES:
                    raise httpx.HTTPStatusError(
                        f'Transient HTTP {response.status_code} from {url}',
                        request=response.request,
                        response=response,
                    )
                response.raise_for_status()
                body = response.json()
                if body.get('model') and body['model'] != self.cfg.model_name:
                    raise ValueError(f"Expected model {self.cfg.model_name!r}, got {body['model']!r}")
                choice = body['choices'][0]
                content = str(choice['message']['content']).strip()
                finish_reason = str(choice.get('finish_reason', ''))
                if finish_reason != 'stop':
                    raise ValueError(f'LLM generation truncated (finish_reason={finish_reason!r})')
                # Validate JSON structure & required top-level keys inside the retry loop.
                parsed_obj = json.loads(content)
                if not isinstance(parsed_obj, dict):
                    raise ValueError('Expected JSON object at top level')
                missing_k = [k for k in req_keys if k not in parsed_obj]
                if missing_k:
                    raise ValueError(f'Missing required JSON keys: {missing_k}')
                if disallow_extra and allowed_keys:
                    extra_k = [k for k in parsed_obj if k not in allowed_keys]
                    if extra_k:
                        raise ValueError(f'Unexpected extra JSON keys: {extra_k}')
                usage = body.get('usage') or {}
                return LLMResponse(
                    content=content,
                    finish_reason=finish_reason,
                    model=str(body.get('model', self.cfg.model_name)),
                    endpoint=url,
                    prompt_tokens=int(usage.get('prompt_tokens', 0) or 0),
                    completion_tokens=int(usage.get('completion_tokens', 0) or 0),
                    latency_ms=elapsed_ms,
                )
            except (httpx.TransportError, httpx.HTTPStatusError, ValueError, json.JSONDecodeError) as exc:
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code not in _RETRYABLE_STATUS_CODES:
                    raise
                last_err = exc
                if attempt + 1 >= total_attempts:
                    break
                await asyncio.sleep(min(self.cfg.retry_backoff_base_s * (2 ** attempt), 8.0))

        raise RuntimeError(f'VLLMQwen3Client failed after {total_attempts} attempts: {last_err}') from last_err

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


# --------------------------------------------------------------------------- #
# Local Qwen/Qwen3-Embedding-0.6B Encoder (official pooling + dual interface)
# --------------------------------------------------------------------------- #
def ensure_l2_normalized(vectors: Any) -> List[List[float]]:
    """Validate and L2-normalise a 2D array/sequence of vectors to unit norm."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError(f'Expected 2D non-empty embedding matrix, got shape {arr.shape}')
    if not np.all(np.isfinite(arr)):
        raise ValueError('Embedding contains NaN or Inf values')
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError('Embedding contains a zero-norm vector')
    unit = arr / norms
    return unit.astype(np.float64).tolist()


class EmbeddingEncoder(Protocol):
    def encode_memory(self, texts: Sequence[str]) -> List[List[float]]: ...
    def encode_query(self, texts: Sequence[str]) -> List[List[float]]: ...


class Qwen3EmbeddingEncoder:
    """Wrapper around local ``Qwen/Qwen3-Embedding-0.6B`` (1024-d).

    Enforces:
    1. Official pooling ONLY via ``SentenceTransformer(..., tokenizer_kwargs={'padding_side': 'left'})``
       with ``normalize_embeddings=True`` (or vLLM ``/v1/embeddings``). Never hand-rolls
       ``AutoModel`` Mean/CLS pooling.
    2. Symmetric/asymmetric dual interface:
       - ``encode_memory(texts)``: raw texts, NO instruction prefix (for leaves,
         event cluster summaries, and memory summary items).
       - ``encode_query(texts)``: automatically prepends
         ``Instruct: Given a conversational query, retrieve relevant user memory statements and event constraints\\nQuery: {text}``
         (for read-time user queries and cross-cluster ripple probes).
    """

    def __init__(
        self,
        cfg: EmbeddingConfig,
        *,
        st_model: Optional[Any] = None,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        if not cfg.normalize_embeddings:
            raise ValueError('Qwen3EmbeddingEncoder requires normalize_embeddings=True')
        if cfg.padding_side != 'left':
            raise ValueError('Qwen3EmbeddingEncoder requires padding_side="left"')
        if cfg.memory_prefix != '':
            raise ValueError('encode_memory must not use any prefix')
        self.cfg = cfg
        self._st_model = st_model
        self._http_client = http_client

    def _load_sentence_transformer(self) -> Any:
        if self._st_model is not None:
            return self._st_model
        _assert_live_models_allowed('Qwen3EmbeddingEncoder(SentenceTransformer)')
        import torch
        from sentence_transformers import SentenceTransformer

        if self.cfg.device == 'cpu':
            torch.set_num_threads(min(8, os.cpu_count() or 8))
        source = str(self.cfg.model_path) if self.cfg.model_path.exists() else self.cfg.model_id
        model = SentenceTransformer(
            source,
            device=self.cfg.device,
            tokenizer_kwargs={'padding_side': self.cfg.padding_side},
        )
        if hasattr(model, 'tokenizer') and getattr(model.tokenizer, 'padding_side', None) != 'left':
            model.tokenizer.padding_side = 'left'
        self._st_model = model
        return self._st_model

    def _encode_raw(self, inputs: Sequence[str]) -> List[List[float]]:
        if not inputs:
            return []
        text_list = [str(t) for t in inputs]

        if self.cfg.backend == 'sentence_transformers':
            model = self._load_sentence_transformer()
            if hasattr(model, 'tokenizer') and getattr(model.tokenizer, 'padding_side', None) != 'left':
                model.tokenizer.padding_side = 'left'
            vectors = model.encode(
                text_list,
                batch_size=self.cfg.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return ensure_l2_normalized(vectors)

        if self.cfg.backend == 'vllm':
            if not self.cfg.vllm_endpoint:
                raise ValueError('vllm_endpoint is required when backend="vllm"')
            if self._http_client is None:
                _assert_live_models_allowed('Qwen3EmbeddingEncoder(vLLM)')
                self._http_client = httpx.Client(trust_env=False, timeout=180.0)
            url = f"{self.cfg.vllm_endpoint.rstrip('/')}/embeddings"
            out: List[List[float]] = []
            for start in range(0, len(text_list), self.cfg.batch_size):
                batch = text_list[start:start + self.cfg.batch_size]
                resp = self._http_client.post(
                    url,
                    json={'model': self.cfg.model_id, 'input': batch},
                )
                resp.raise_for_status()
                rows = sorted(resp.json()['data'], key=lambda r: r['index'])
                out.extend(ensure_l2_normalized([r['embedding'] for r in rows]))
            return out

        raise ValueError(f'Unsupported embedding backend: {self.cfg.backend!r}')

    def encode_memory(self, texts: Sequence[str]) -> List[List[float]]:
        """Encode memory items (atomic leaves, summaries, cluster texts) with NO prefix."""
        return self._encode_raw(texts)

    def encode_query(self, texts: Sequence[str]) -> List[List[float]]:
        """Encode read-time user queries or cross-cluster ripple probes with instruction prefix."""
        formatted = [self.cfg.format_query(str(t)) for t in texts]
        return self._encode_raw(formatted)


# --------------------------------------------------------------------------- #
# Resumable SQLite disk cache (+ JSONL exporter)
# --------------------------------------------------------------------------- #
class Stage1CacheStore:
    """SQLite cache keyed by ``(sample_id, session_id, content_hash)``."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute('PRAGMA journal_mode=WAL;')
            self._conn.execute('PRAGMA synchronous=NORMAL;')
            self._conn.execute(
                '''
                CREATE TABLE IF NOT EXISTS dataset_manifests (
                    dataset_sha256 TEXT PRIMARY KEY,
                    dataset_path TEXT NOT NULL,
                    dia_id_mappings_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                '''
            )
            self._conn.execute(
                '''
                CREATE TABLE IF NOT EXISTS session_cache (
                    sample_id TEXT NOT NULL,
                    session_id INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    session_key TEXT NOT NULL,
                    session_date_time TEXT NOT NULL,
                    timestamp_days REAL NOT NULL,
                    leaves_json TEXT NOT NULL,
                    raw_llm_json TEXT NOT NULL,
                    llm_model TEXT NOT NULL,
                    embed_model TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (sample_id, session_id, content_hash)
                )
                '''
            )
            self._conn.execute(
                'CREATE INDEX IF NOT EXISTS idx_stage1_sample_session '
                'ON session_cache (sample_id, session_id)'
            )

    def save_manifest(self, dataset: SanitizedDataset) -> None:
        with self._conn:
            self._conn.execute(
                '''
                INSERT OR REPLACE INTO dataset_manifests
                    (dataset_sha256, dataset_path, dia_id_mappings_json, created_at)
                VALUES (?, ?, ?, ?)
                ''',
                (
                    dataset.dataset_sha256,
                    str(dataset.dataset_path),
                    json.dumps(dataset.dia_id_mappings, ensure_ascii=False, sort_keys=True),
                    time.time(),
                ),
            )

    def load_manifest(self, dataset_sha256: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            'SELECT dataset_sha256, dataset_path, dia_id_mappings_json, created_at '
            'FROM dataset_manifests WHERE dataset_sha256 = ?',
            (dataset_sha256,),
        ).fetchone()
        if row is None:
            return None
        return {
            'dataset_sha256': row['dataset_sha256'],
            'dataset_path': row['dataset_path'],
            'dia_id_mappings': json.loads(row['dia_id_mappings_json']),
            'created_at': row['created_at'],
        }

    def get_session(
        self,
        sample_id: str,
        session_id: int,
        content_hash: str,
    ) -> Optional[List[AtomicLeaf]]:
        row = self._conn.execute(
            '''
            SELECT leaves_json FROM session_cache
            WHERE sample_id = ? AND session_id = ? AND content_hash = ?
            ''',
            (sample_id, session_id, content_hash),
        ).fetchone()
        if row is None:
            return None
        raw_items = json.loads(row['leaves_json'])
        return [AtomicLeaf.model_validate(item) for item in raw_items]

    def put_session(
        self,
        session: SanitizedSession,
        content_hash: str,
        leaves: Sequence[AtomicLeaf],
        *,
        raw_llm_json: str,
        llm_model: str,
        embed_model: str,
    ) -> None:
        leaves_payload = [leaf.model_dump(mode='json') for leaf in leaves]
        with self._conn:
            self._conn.execute(
                '''
                INSERT OR REPLACE INTO session_cache (
                    sample_id, session_id, content_hash, session_key,
                    session_date_time, timestamp_days, leaves_json,
                    raw_llm_json, llm_model, embed_model, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''',
                (
                    session.sample_id,
                    session.session_id,
                    content_hash,
                    session.session_key,
                    session.session_date_time,
                    session.timestamp_days,
                    json.dumps(leaves_payload, ensure_ascii=False),
                    raw_llm_json,
                    llm_model,
                    embed_model,
                    time.time(),
                ),
            )

    def load_leaves_for_keys(
        self,
        keys: Sequence[Tuple[str, int, str]],
    ) -> List[AtomicLeaf]:
        leaves: List[AtomicLeaf] = []
        for sample_id, session_id, content_hash in keys:
            found = self.get_session(sample_id, session_id, content_hash)
            if found is not None:
                leaves.extend(found)
        return leaves

    def count_cached_sessions(self) -> int:
        row = self._conn.execute('SELECT COUNT(*) AS n FROM session_cache').fetchone()
        return int(row['n'])

    def export_jsonl(
        self,
        output_path: Path,
        *,
        keys: Optional[Sequence[Tuple[str, int, str]]] = None,
    ) -> int:
        """Export cached ``AtomicLeaf`` records as JSONL for downstream inspection/loading."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if keys is not None:
            leaves = self.load_leaves_for_keys(keys)
        else:
            rows = self._conn.execute(
                'SELECT sample_id, session_id, leaves_json FROM session_cache '
                'ORDER BY sample_id ASC, session_id ASC, created_at DESC'
            ).fetchall()
            seen_sessions = set()
            leaves = []
            for row in rows:
                s_key = (row['sample_id'], row['session_id'])
                if s_key in seen_sessions:
                    continue
                seen_sessions.add(s_key)
                for item in json.loads(row['leaves_json']):
                    leaves.append(AtomicLeaf.model_validate(item))
        temp = out.with_name(f'{out.name}.{os.getpid()}.tmp')
        with temp.open('w', encoding='utf-8') as f:
            for leaf in leaves:
                f.write(leaf.model_dump_json() + '\n')
        temp.replace(out)
        return len(leaves)

    def close(self) -> None:
        self._conn.close()


# --------------------------------------------------------------------------- #
# Stage-1 async preprocessing pipeline
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SessionPreprocessResult:
    sample_id: str
    session_id: int
    content_hash: str
    leaves: Tuple[AtomicLeaf, ...]
    cache_hit: bool


@dataclass(frozen=True)
class PreprocessRunReport:
    dataset_sha256: str
    total_sessions: int
    cache_hits: int
    cache_misses: int
    total_leaves: int
    session_results: Tuple[SessionPreprocessResult, ...]
    dia_id_mappings: Dict[str, Dict[str, Dict[str, str]]]


class Stage1Preprocessor:
    """Offline Stage-1 pipeline: sanitise -> async LLM extract -> encode_memory -> SQLite cache."""

    def __init__(
        self,
        cfg: DualAxisConfig,
        *,
        llm_client: Optional[AsyncLLMClient] = None,
        embedder: Optional[EmbeddingEncoder] = None,
        cache: Optional[Stage1CacheStore] = None,
        sleep_fn: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        self.cfg = cfg
        self._owns_llm = llm_client is None
        self._llm = llm_client
        self._embedder = embedder
        self._owns_cache = cache is None
        self.cache = cache if cache is not None else Stage1CacheStore(cfg.paths.stage1_db)
        self._sleep = sleep_fn
        self._embed_lock = asyncio.Lock()

    def _get_llm(self) -> AsyncLLMClient:
        if self._llm is None:
            self._llm = VLLMQwen3Client(self.cfg.llm)
        return self._llm

    def _get_embedder(self) -> EmbeddingEncoder:
        if self._embedder is None:
            self._embedder = Qwen3EmbeddingEncoder(self.cfg.embedding)
        return self._embedder

    async def _extract_session_with_retry(
        self,
        session: SanitizedSession,
    ) -> Tuple[SessionExtractionOutput, str]:
        # Chunk ultra-long sessions (>28 turns, e.g. 44-turn sessions) into balanced <=24-turn
        # halves extracted concurrently so guided_json stays compact, fast, and truncation-free.
        if len(session.turns) > 28:
            mid = len(session.turns) // 2
            sub_a = SanitizedSession(
                sample_id=session.sample_id,
                session_id=session.session_id,
                session_key=session.session_key,
                session_date_time=session.session_date_time,
                timestamp_days=session.timestamp_days,
                turns=session.turns[:mid],
                participants=session.participants,
            )
            sub_b = SanitizedSession(
                sample_id=session.sample_id,
                session_id=session.session_id,
                session_key=session.session_key,
                session_date_time=session.session_date_time,
                timestamp_days=session.timestamp_days,
                turns=session.turns[mid:],
                participants=session.participants,
            )
            (out_a, _), (out_b, _) = await asyncio.gather(
                self._extract_session_with_retry(sub_a),
                self._extract_session_with_retry(sub_b),
            )
            merged_stmts = list(out_a.statements) + list(out_b.statements)
            merged = SessionExtractionOutput(
                statements=merged_stmts[: self.cfg.stage1.max_statements_per_session]
            )
            raw_merged = json.dumps(merged.model_dump(mode='json'), ensure_ascii=False)
            return merged, raw_merged

        messages = build_extraction_messages(
            session,
            max_statements=self.cfg.stage1.max_statements_per_session,
        )
        json_schema = build_extraction_json_schema(
            session,
            max_items=self.cfg.stage1.max_statements_per_session,
        )
        llm = self._get_llm()
        last_error: Optional[Exception] = None
        total_attempts = self.cfg.llm.max_retries + 1

        for attempt in range(total_attempts):
            try:
                resp = await llm.complete_json(
                    messages,
                    json_schema,
                    max_tokens=self.cfg.llm.max_tokens_extract,
                )
                parsed = parse_and_validate_extraction(
                    resp.content,
                    session,
                    finish_reason=resp.finish_reason,
                    max_statements=self.cfg.stage1.max_statements_per_session,
                    max_statement_chars=self.cfg.stage1.max_statement_chars,
                )
                return parsed, resp.content
            except (
                httpx.TransportError,
                httpx.HTTPStatusError,
                TimeoutError,
                ConnectionError,
                ValueError,
            ) as exc:
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code not in _RETRYABLE_STATUS_CODES:
                    raise
                last_error = exc
                if attempt + 1 >= total_attempts:
                    break
                delay = min(
                    self.cfg.llm.retry_backoff_base_s * (2 ** attempt),
                    self.cfg.llm.retry_backoff_max_s,
                )
                await self._sleep(delay)

        raise RuntimeError(
            f'Stage-1 extraction failed for {session.sample_id}/{session.session_key} '
            f'after {total_attempts} attempts: {last_error}'
        ) from last_error

    async def process_session(
        self,
        session: SanitizedSession,
        semaphore: Optional[asyncio.Semaphore] = None,
    ) -> SessionPreprocessResult:
        content_hash = compute_session_content_hash(session, self.cfg)
        cached = self.cache.get_session(session.sample_id, session.session_id, content_hash)
        if cached is not None:
            return SessionPreprocessResult(
                sample_id=session.sample_id,
                session_id=session.session_id,
                content_hash=content_hash,
                leaves=tuple(cached),
                cache_hit=True,
            )

        if semaphore is not None:
            async with semaphore:
                extracted, raw_llm_json = await self._extract_session_with_retry(session)
        else:
            extracted, raw_llm_json = await self._extract_session_with_retry(session)

        leaves: List[AtomicLeaf] = []
        if extracted.statements:
            texts = [item.text for item in extracted.statements]
            # Symmetric memory encoding: strictly NO query instruction prefix.
            # Offloaded via to_thread under an async lock so concurrent LLM HTTP calls stay unblocked.
            async with self._embed_lock:
                raw_vecs = await asyncio.to_thread(self._get_embedder().encode_memory, texts)
            embeddings = ensure_l2_normalized(raw_vecs)
            if len(embeddings) != len(extracted.statements):
                raise ValueError(
                    f'Embedder returned {len(embeddings)} vectors for {len(extracted.statements)} statements'
                )
            for idx, (item, vec) in enumerate(zip(extracted.statements, embeddings), start=1):
                leaves.append(
                    AtomicLeaf(
                        leaf_id=f'{session.sample_id}_s{session.session_id}_{idx:03d}',
                        sample_id=session.sample_id,
                        speaker=item.speaker,
                        text=item.text,
                        timestamp_days=session.timestamp_days,
                        session_id=session.session_id,
                        dia_id=item.dia_id,
                        embedding=vec,
                        certainty_label=item.certainty_label,
                        certainty_score=MODALITY_SCORES[item.certainty_label],
                    )
                )

        self.cache.put_session(
            session,
            content_hash,
            leaves,
            raw_llm_json=raw_llm_json,
            llm_model=self.cfg.llm.model_name,
            embed_model=self.cfg.embedding.model_id,
        )
        return SessionPreprocessResult(
            sample_id=session.sample_id,
            session_id=session.session_id,
            content_hash=content_hash,
            leaves=tuple(leaves),
            cache_hit=False,
        )

    async def run_dataset(
        self,
        dataset: Optional[SanitizedDataset] = None,
        *,
        sample_ids: Optional[Sequence[str]] = None,
        export_jsonl_path: Optional[Path] = None,
    ) -> PreprocessRunReport:
        ds = dataset or load_and_sanitize_dataset(
            self.cfg.paths.dataset,
            expected_sha256=self.cfg.paths.expected_dataset_sha256,
            keep_sample_keys=self.cfg.stage1.keep_sample_keys,
            include_image_captions=self.cfg.stage1.include_image_captions,
        )
        self.cache.save_manifest(ds)

        selected_samples = ds.samples
        if sample_ids is not None:
            wanted = set(sample_ids)
            selected_samples = tuple(s for s in ds.samples if s.sample_id in wanted)

        all_sessions: List[SanitizedSession] = [
            sess for sample in selected_samples for sess in sample.sessions
        ]
        semaphore = asyncio.Semaphore(self.cfg.llm.concurrency)
        raw_outcomes = await asyncio.gather(
            *(self.process_session(sess, semaphore=semaphore) for sess in all_sessions),
            return_exceptions=True,
        )
        errors = [item for item in raw_outcomes if isinstance(item, BaseException)]
        if errors:
            first = errors[0]
            if isinstance(first, Exception):
                raise first
            raise RuntimeError(f'Stage-1 session task aborted: {first!r}') from first
        results: List[SessionPreprocessResult] = [
            item for item in raw_outcomes if isinstance(item, SessionPreprocessResult)
        ]

        if export_jsonl_path is not None:
            keys = [(r.sample_id, r.session_id, r.content_hash) for r in results]
            self.cache.export_jsonl(export_jsonl_path, keys=keys)

        hits = sum(1 for r in results if r.cache_hit)
        misses = len(results) - hits
        total_leaves = sum(len(r.leaves) for r in results)
        return PreprocessRunReport(
            dataset_sha256=ds.dataset_sha256,
            total_sessions=len(results),
            cache_hits=hits,
            cache_misses=misses,
            total_leaves=total_leaves,
            session_results=tuple(results),
            dia_id_mappings=ds.dia_id_mappings,
        )

    async def aclose(self) -> None:
        if self._owns_llm and isinstance(self._llm, VLLMQwen3Client):
            await self._llm.aclose()
        if self._owns_cache:
            self.cache.close()


# --------------------------------------------------------------------------- #
# Lightweight cosine distribution statistics for Qwen3-Embedding calibration
# --------------------------------------------------------------------------- #
DEFAULT_CALIBRATION_QUANTILES: Tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


def _summarize_values(values: np.ndarray, quantiles: Sequence[float]) -> Dict[str, Any]:
    if values.size == 0:
        return {
            'count': 0,
            'mean': None,
            'std': None,
            'min': None,
            'max': None,
            'quantiles': {f'p{int(round(q * 100)):02d}': None for q in quantiles},
        }
    q_vals = np.quantile(values, quantiles)
    return {
        'count': int(values.size),
        'mean': float(np.mean(values)),
        'std': float(np.std(values)),
        'min': float(np.min(values)),
        'max': float(np.max(values)),
        'quantiles': {
            f'p{int(round(q * 100)):02d}': float(val)
            for q, val in zip(quantiles, q_vals)
        },
    }


def compute_cosine_distribution_stats(
    leaves: Sequence[AtomicLeaf],
    *,
    event_group_fn: Optional[Callable[[AtomicLeaf], str]] = None,
    quantiles: Sequence[float] = DEFAULT_CALIBRATION_QUANTILES,
    within_sample_only: bool = True,
) -> Dict[str, Any]:
    """Compute intra-event and inter-event cosine similarity quantiles on cached leaves.

    Use this after running real Stage-1 caching with ``Qwen/Qwen3-Embedding-0.6B`` to
    inspect empirical similarity and dispersion (``1 - cos``) distributions before
    recalibrating ``tau_attach``, ``theta_var``, and ``tau_ripple`` in ``config.py``.

    Args:
        leaves: Cached ``AtomicLeaf`` objects with L2-normalised embeddings.
        event_group_fn: Maps each leaf to an event/episode group key. Defaults to
            ``"{sample_id}::s{session_id}"`` (same-session proxy when gold event clusters
            are not supplied).
        quantiles: Quantile levels in ``[0, 1]`` to report.
        within_sample_only: When True, compare pairs only within the same ``sample_id``.
    """
    if len(leaves) < 2:
        empty = _summarize_values(np.array([], dtype=np.float64), quantiles)
        return {
            'num_leaves': len(leaves),
            'embedding_dim': len(leaves[0].embedding) if leaves else 0,
            'intra_event_cosine': empty,
            'inter_event_cosine': empty,
            'intra_event_dispersion': empty,
        }

    group_fn = event_group_fn or (lambda leaf: f'{leaf.sample_id}::s{leaf.session_id}')
    mat = np.asarray([leaf.embedding for leaf in leaves], dtype=np.float64)
    # Re-normalise defensively so dot product equals exact cosine similarity.
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError('Zero-norm embedding encountered during cosine distribution stats')
    mat = mat / norms
    sim = np.clip(mat @ mat.T, -1.0, 1.0)

    groups = [group_fn(leaf) for leaf in leaves]
    samples = [leaf.sample_id for leaf in leaves]

    intra: List[float] = []
    inter: List[float] = []
    n = len(leaves)
    for i in range(n):
        for j in range(i + 1, n):
            if within_sample_only and samples[i] != samples[j]:
                continue
            score = float(sim[i, j])
            if groups[i] == groups[j]:
                intra.append(score)
            else:
                inter.append(score)

    intra_arr = np.asarray(intra, dtype=np.float64)
    inter_arr = np.asarray(inter, dtype=np.float64)
    return {
        'num_leaves': n,
        'embedding_dim': int(mat.shape[1]),
        'intra_event_cosine': _summarize_values(intra_arr, quantiles),
        'inter_event_cosine': _summarize_values(inter_arr, quantiles),
        'intra_event_dispersion': _summarize_values(1.0 - intra_arr, quantiles),
    }


def build_minidev_event_group_fn(
    dataset_path: Path,
    dia_id_mappings: Mapping[str, Mapping[str, Mapping[str, str]]],
) -> Callable[[AtomicLeaf], str]:
    """Build an offline calibration grouper mapping case evidence turns to their ``evo_id``.

    Strictly for post-Stage-1 threshold calibration diagnostics (never passed to the
    memory engine): maps ``(sample_id, runtime_dia_id)`` of ``baseline_evidence`` and
    ``trigger_evidence`` to ``evo_id`` so cross-session intra-event cosine quantiles
    can be measured directly on ``locomo3_minidev_v3.json``. Non-case turns fall back
    to ``"{sample_id}::s{session_id}"``.
    """
    raw_data = json.loads(Path(dataset_path).read_text(encoding='utf-8'))
    turn_to_evo: Dict[Tuple[str, str], str] = {}
    for sample in raw_data:
        cid = str(sample['sample_id'])
        orig_to_rt = dia_id_mappings.get(cid, {}).get('original_to_runtime', {})
        for case in sample.get('evolution_qa', []):
            evo_id = str(case['evo_id'])
            for raw_did in list(case.get('baseline_evidence', [])) + list(case.get('trigger_evidence', [])):
                rt_did = orig_to_rt.get(raw_did, raw_did)
                turn_to_evo[(cid, rt_did)] = evo_id

    def _group(leaf: AtomicLeaf) -> str:
        return turn_to_evo.get((leaf.sample_id, leaf.dia_id), f'{leaf.sample_id}::s{leaf.session_id}')

    return _group


def format_cosine_calibration_report(
    stats: Mapping[str, Any],
    cfg: Optional[DualAxisConfig] = None,
) -> str:
    """Format a human-readable quantile report for recalibrating Qwen3-Embedding thresholds."""
    cfg = cfg or DualAxisConfig()
    lines = [
        f"Cosine Distribution Calibration Report ({cfg.embedding.model_id}, dim={stats['embedding_dim']}, leaves={stats['num_leaves']})",
        'Current configured thresholds: '
        + ', '.join(f'{name}={getattr(cfg.hparams, name):.2f}' for name in EMBEDDING_CALIBRATION_PARAMS),
    ]
    for label, key in (
        ('Intra-event cosine (attach signal)', 'intra_event_cosine'),
        ('Inter-event cosine (cross-event baseline)', 'inter_event_cosine'),
        ('Intra-event dispersion 1-cos (split var)', 'intra_event_dispersion'),
    ):
        bucket = stats[key]
        if bucket['count'] == 0:
            lines.append(f'  {label}: count=0')
            continue
        q_str = ' '.join(f'{k}={v:.3f}' for k, v in bucket['quantiles'].items())
        lines.append(
            f"  {label}: n={bucket['count']} mean={bucket['mean']:.3f} std={bucket['std']:.3f} | {q_str}"
        )
    return '\n'.join(lines)


async def _cli_main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description='Run Stage-1 offline preprocessing and cache.')
    parser.add_argument('--export-jsonl', type=Path, default=None, help='Optional JSONL export path.')
    parser.add_argument(
        '--print-calibration',
        action='store_true',
        help='Print Qwen3-Embedding cosine distribution quantiles after caching.',
    )
    args = parser.parse_args()

    cfg = DualAxisConfig()
    prep = Stage1Preprocessor(cfg)
    try:
        report = await prep.run_dataset(export_jsonl_path=args.export_jsonl)
        print(
            json.dumps(
                {
                    'dataset_sha256': report.dataset_sha256,
                    'total_sessions': report.total_sessions,
                    'cache_hits': report.cache_hits,
                    'cache_misses': report.cache_misses,
                    'total_leaves': report.total_leaves,
                },
                indent=2,
            )
        )
        if args.print_calibration:
            all_leaves = [leaf for r in report.session_results for leaf in r.leaves]
            group_fn = build_minidev_event_group_fn(cfg.paths.dataset, report.dia_id_mappings)
            stats = compute_cosine_distribution_stats(all_leaves, event_group_fn=group_fn)
            print(format_cosine_calibration_report(stats, cfg))
    finally:
        await prep.aclose()


if __name__ == '__main__':
    asyncio.run(_cli_main())
