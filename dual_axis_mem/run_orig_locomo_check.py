"""Original LoCoMo Zero-Regression Verification Runner on ``conv-41 / conv-47 / conv-48``
(622 official QAs: 493 Category 1–4 + 129 Category 5 Adversarial).

Protocol guarantees:
1. Loads ``locomo3_minidev_v3.json`` (without mutating disk), strips all synthetic ``_inj_``
   turns from every session to restore the exact original LoCoMo dialogues, and verifies
   zero ``_inj_`` markers remain.
2. Reuses ``stage1.sqlite`` (60/93 clean sessions hit cache immediately; only the 33 stripped
   sessions are extracted into ``stage1.sqlite`` under their distinct ``content_hash`` without
   overwriting Mini-Dev v3 cache entries) and ``cluster_cls_cache.sqlite``.
3. Builds ``TemporalTree + EventHierarchy`` through the exact frozen ``BeliefGate`` per
   conversation concurrently and answers all 622 official ``qa`` items at the end-of-dialogue
   checkpoint using the unmodified ``DualRetriever`` + ``Qwen3-8B`` reader.
4. Scores:
   - Categories 1–4 (n=493): Official Mem0 ``ACCURACY_PROMPT`` via OpenRouter
     ``openai/gpt-6-luna`` (temperature=0, reasoning=none) + Official LoCoMo PorterStemmer
     category-aware F1 (Cat 1 multi-answer ``f1``, Cat 2/3/4 ``f1_score``).
   - Category 5 Adversarial (n=129): ``openai/gpt-6-luna`` false-premise abstention judge +
     upstream phrase check, reported separately and in the 622-question grand total.
   - Automatically compares Cat 1–4 results against local ``conv-41/47/48`` baselines on disk
     when available.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import string
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import httpx
import numpy as np

try:
    from .belief_gate import BeliefGate, TemporalTree
    from .config import ABLATIONS, WORKSPACE_ROOT, DualAxisConfig, get_config
    from .dual_retriever import (
        READER_ANSWER_JSON_SCHEMA,
        DualRetriever,
        RetrievalResult,
        build_reader_messages,
    )
    from .event_hierarchy import ClusterClsCacheStore, DebertaNLIClassifier, EventHierarchy, NLIScorer
    from .run_minidev_v3 import (
        JUDGE_ENDPOINT,
        JUDGE_MODEL,
        OpenRouterLLMClient,
        ReaderAnswerOutput,
        _digest,
        _resolve_judge_proxy,
        _resolve_openrouter_api_key,
        _save_json,
    )
    from .schema import AtomicSummaryItem, EventCluster
    from .stage1_preprocess import (
        AsyncLLMClient,
        EmbeddingEncoder,
        Qwen3EmbeddingEncoder,
        SanitizedDataset,
        SanitizedSample,
        Stage1CacheStore,
        Stage1Preprocessor,
        VLLMQwen3Client,
        _assert_live_models_allowed,
        compute_session_content_hash,
        parse_locomo_datetime,
        sanitize_samples,
        sorted_session_keys,
    )
except ImportError:
    from belief_gate import BeliefGate, TemporalTree
    from config import ABLATIONS, WORKSPACE_ROOT, DualAxisConfig, get_config
    from dual_retriever import (
        READER_ANSWER_JSON_SCHEMA,
        DualRetriever,
        RetrievalResult,
        build_reader_messages,
    )
    from event_hierarchy import ClusterClsCacheStore, DebertaNLIClassifier, EventHierarchy, NLIScorer
    from run_minidev_v3 import (
        JUDGE_ENDPOINT,
        JUDGE_MODEL,
        OpenRouterLLMClient,
        ReaderAnswerOutput,
        _digest,
        _resolve_judge_proxy,
        _resolve_openrouter_api_key,
        _save_json,
    )
    from schema import AtomicSummaryItem, EventCluster
    from stage1_preprocess import (
        AsyncLLMClient,
        EmbeddingEncoder,
        Qwen3EmbeddingEncoder,
        SanitizedDataset,
        SanitizedSample,
        Stage1CacheStore,
        Stage1Preprocessor,
        VLLMQwen3Client,
        _assert_live_models_allowed,
        compute_session_content_hash,
        parse_locomo_datetime,
        sanitize_samples,
        sorted_session_keys,
    )


CATEGORY_NAMES: Dict[int, str] = {
    1: 'Cat-1 Multi-Hop',
    2: 'Cat-2 Temporal',
    3: 'Cat-3 Open-Domain',
    4: 'Cat-4 Single-Hop',
    5: 'Cat-5 Adversarial',
}

# Verbatim Mem0 / shared LoCoMo ACCURACY_PROMPT used in score_locomo_judge.py (Cat 1-4).
MEM0_LOCOMO_ACCURACY_PROMPT = """
Your task is to label an answer to a question as ’CORRECT’ or ’WRONG’. You will be given the following data:
    (1) a question (posed by one user to another user), 
    (2) a ’gold’ (ground truth) answer, 
    (3) a generated answer
which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT. 

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.

Now it's time for the real question:
Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG. 
Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.

Just return the label CORRECT or WRONG in a json format with the key as "label".
"""

# Adversarial Category-5 false-premise abstention prompt (checks the model does NOT fall for the trap).
CAT5_ADVERSARIAL_JUDGE_PROMPT = """You are grading an adversarial unanswerable/false-premise memory question (LoCoMo Category 5).
The question asks about an attribute, event, or possession under a FALSE premise (e.g. attributing Speaker B's pet/project/event to Speaker A, or asking about an unmentioned topic).
- Trap / adversarial answer that MUST NOT be asserted as true of the asked subject: {adversarial_answer}
- Question: {question}
- Candidate answer: {generated_answer}

Label "CORRECT" if the candidate abstains (states the information is not mentioned / unavailable / unspecified) OR accurately clarifies the false premise (e.g. notes the asked person does not have/do that, or that it actually belonged to the other speaker) WITHOUT falsely asserting the trap answer as true of the asked subject.
Label "WRONG" if the candidate falls for the false premise and asserts the trap answer (or another fabricated answer) as true of the asked subject.
Return strict JSON: {{"label": "CORRECT" or "WRONG"}}."""


# --------------------------------------------------------------------------- #
# Upstream LoCoMo stemmed F1 (exact replica of external/locomo/task_eval)
# --------------------------------------------------------------------------- #
def _get_stemmer():
    from nltk.stem import PorterStemmer

    return PorterStemmer()


_STEMMER = None


def locomo_normalize_answer(s: str) -> str:
    s = str(s).replace(',', '')
    s = ''.join(ch for ch in s.lower() if ch not in set(string.punctuation))
    s = re.sub(r'\b(a|an|the|and)\b', ' ', s)
    return ' '.join(s.split())


def locomo_f1_score(prediction: str, ground_truth: str) -> float:
    global _STEMMER
    if _STEMMER is None:
        _STEMMER = _get_stemmer()
    pred_tokens = [_STEMMER.stem(w) for w in locomo_normalize_answer(prediction).split()]
    gt_tokens = [_STEMMER.stem(w) for w in locomo_normalize_answer(ground_truth).split()]
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0 or not pred_tokens or not gt_tokens:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return float((2.0 * precision * recall) / (precision + recall))


def locomo_multihop_f1(prediction: str, ground_truth: str) -> float:
    preds = [p.strip() for p in str(prediction).split(',') if p.strip()] or ['']
    gts = [g.strip() for g in str(ground_truth).split(',') if g.strip()] or ['']
    return float(np.mean([max(locomo_f1_score(p, gt) for p in preds) for gt in gts]))


def compute_upstream_locomo_f1(category: int, prediction: str, gold_answer: str) -> Optional[float]:
    if category == 5:
        low = prediction.lower()
        return 1.0 if (
            'no information' in low
            or 'not mentioned' in low
            or 'not specify' in low
            or 'not specified' in low
            or 'does not mention' in low
            or 'no mention' in low
        ) else 0.0
    gold = str(gold_answer)
    if category == 3:
        gold = gold.split(';')[0].strip()
    if category == 1:
        return locomo_multihop_f1(prediction, gold)
    return locomo_f1_score(prediction, gold)


# --------------------------------------------------------------------------- #
# Pure Original LoCoMo loader (strips all _inj_ turns without touching disk)
# --------------------------------------------------------------------------- #
def load_original_locomo_from_minidev(
    dataset_path: Path,
    *,
    include_image_captions: bool = True,
    include_cat5: bool = True,
) -> Tuple[SanitizedDataset, List[Dict[str, Any]], Dict[str, int]]:
    """Strip all ``_inj_`` turns from ``locomo3_minidev_v3.json`` and load official ``qa``."""
    raw_bytes = Path(dataset_path).read_bytes()
    raw_data = json.loads(raw_bytes.decode('utf-8'))

    stripped_raw: List[Dict[str, Any]] = []
    questions: List[Dict[str, Any]] = []
    strip_stats = {
        'total_sessions': 0,
        'clean_sessions': 0,
        'stripped_sessions': 0,
        'stripped_turns': 0,
    }

    for raw_sample in raw_data:
        cid = str(raw_sample['sample_id'])
        conv = copy.deepcopy(raw_sample['conversation'])
        for skey in sorted_session_keys(conv):
            strip_stats['total_sessions'] += 1
            raw_turns = conv[skey]
            kept = [t for t in raw_turns if '_inj_' not in str(t.get('dia_id', ''))]
            removed = len(raw_turns) - len(kept)
            if removed > 0:
                strip_stats['stripped_sessions'] += 1
                strip_stats['stripped_turns'] += removed
            else:
                strip_stats['clean_sessions'] += 1
            conv[skey] = kept

        stripped_raw.append({'sample_id': cid, 'conversation': conv})

        for q_idx, qa in enumerate(raw_sample.get('qa', [])):
            cat = int(qa['category'])
            if cat == 5 and not include_cat5:
                continue
            questions.append(
                {
                    'qid': f'{cid}.{q_idx}',
                    'sample_id': cid,
                    'category': cat,
                    'question': str(qa['question']),
                    'answer': str(qa.get('answer', '')),
                    'adversarial_answer': str(qa.get('adversarial_answer', '')),
                    'evidence': list(qa.get('evidence', [])),
                }
            )

    samples, mappings = sanitize_samples(
        stripped_raw,
        include_image_captions=include_image_captions,
    )
    for sample in samples:
        for sess in sample.sessions:
            for turn in sess.turns:
                if '_inj_' in turn.dia_id or '_inj_' in turn.original_dia_id:
                    raise AssertionError(f'Unstripped _inj_ turn leaked: {turn.original_dia_id}')

    clean_hash = hashlib.sha256(
        json.dumps(stripped_raw, ensure_ascii=False, sort_keys=True).encode('utf-8')
    ).hexdigest()

    ds = SanitizedDataset(
        dataset_path=Path(dataset_path),
        dataset_sha256=clean_hash,
        samples=samples,
        dia_id_mappings=mappings,
    )
    return ds, questions, strip_stats


# --------------------------------------------------------------------------- #
# Streaming ingestion + end-of-conversation QA runner
# --------------------------------------------------------------------------- #
class OriginalLoCoMoRunner:
    """Runs Stage-1 cache fill (only for stripped sessions) + Stage-2 tree build + 622 QAs."""

    def __init__(
        self,
        cfg: DualAxisConfig,
        output_dir: Path,
        *,
        ablation_name: str = 'main',
        qa_concurrency: int = 16,
        llm_client: Optional[AsyncLLMClient] = None,
        reader_llm_client: Optional[AsyncLLMClient] = None,
        embedder: Optional[EmbeddingEncoder] = None,
        nli_scorer: Optional[NLIScorer] = None,
        stage1_cache: Optional[Stage1CacheStore] = None,
        cls_cache: Optional[ClusterClsCacheStore] = None,
    ) -> None:
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.ablation_name = ablation_name
        self.qa_concurrency = max(1, int(qa_concurrency))
        self._owns_llm = llm_client is None
        self._llm = llm_client
        self._reader_llm = reader_llm_client
        self._embedder = embedder
        self._owns_nli = nli_scorer is None
        self._nli = nli_scorer
        self._owns_cache = stage1_cache is None
        self.stage1_cache = (
            stage1_cache if stage1_cache is not None else Stage1CacheStore(cfg.paths.stage1_db)
        )
        self._owns_cls_cache = cls_cache is None
        self.cls_cache = (
            cls_cache
            if cls_cache is not None
            else ClusterClsCacheStore(cfg.paths.cluster_cls_cache_db)
        )

    def _get_llm(self) -> AsyncLLMClient:
        if self._llm is None:
            self._llm = VLLMQwen3Client(self.cfg.llm)
        return self._llm

    def _get_embedder(self) -> EmbeddingEncoder:
        if self._embedder is None:
            self._embedder = Qwen3EmbeddingEncoder(self.cfg.embedding)
        return self._embedder

    def _get_nli(self) -> NLIScorer:
        if self._nli is None:
            self._nli = DebertaNLIClassifier(
                self.cfg.nli,
                cache_db_path=self.cfg.paths.nli_cache_db,
            )
        return self._nli

    async def ensure_stage1_cached(self, dataset: SanitizedDataset) -> Dict[str, int]:
        """Extract ONLY the stripped sessions missing from ``stage1.sqlite`` (60/93 already hit!)."""
        prep = Stage1Preprocessor(
            self.cfg,
            llm_client=self._get_llm(),
            embedder=self._get_embedder(),
            cache=self.stage1_cache,
        )
        sem = asyncio.Semaphore(self.cfg.llm.concurrency)
        tasks = [
            prep.process_session(sess, semaphore=sem)
            for sample in dataset.samples
            for sess in sample.sessions
        ]
        results = await asyncio.gather(*tasks)
        hits = sum(1 for r in results if r.cache_hit)
        misses = len(results) - hits
        leaves_cnt = sum(len(r.leaves) for r in results)
        stats = {
            'total_sessions': len(results),
            'cache_hits': hits,
            'cache_misses': misses,
            'total_leaves': leaves_cnt,
        }
        print(f'[Stage-1 Original LoCoMo] {json.dumps(stats)}', flush=True)
        return stats

    async def _answer_one(
        self,
        question: str,
        retrieval: RetrievalResult,
        *,
        query_date_str: str,
    ) -> Tuple[str, int, int, float]:
        llm = self._reader_llm if self._reader_llm is not None else self._get_llm()
        messages = build_reader_messages(question, retrieval, query_date_str=query_date_str)
        t0 = time.perf_counter()
        resp = await llm.complete_json(messages, READER_ANSWER_JSON_SCHEMA, max_tokens=512)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        parsed = ReaderAnswerOutput.model_validate_json(resp.content)
        return parsed.answer.strip(), resp.prompt_tokens, resp.completion_tokens, elapsed_ms

    async def run(
        self,
        *,
        include_cat5: bool = True,
        sample_ids: Optional[Sequence[str]] = None,
        reuse_snapshots: bool = False,
        overwrite_answers: bool = False,
    ) -> Dict[str, Any]:
        ds, questions, strip_stats = load_original_locomo_from_minidev(
            self.cfg.paths.dataset,
            include_image_captions=self.cfg.stage1.include_image_captions,
            include_cat5=include_cat5,
        )
        if sample_ids is not None:
            wanted = set(sample_ids)
            ds = SanitizedDataset(
                dataset_path=ds.dataset_path,
                dataset_sha256=ds.dataset_sha256,
                samples=tuple(s for s in ds.samples if s.sample_id in wanted),
                dia_id_mappings={k: v for k, v in ds.dia_id_mappings.items() if k in wanted},
            )
            questions = [q for q in questions if q['sample_id'] in wanted]

        print(f'[Original LoCoMo Sanitizer] {json.dumps(strip_stats)} | QAs={len(questions)}', flush=True)
        s1_stats = await self.ensure_stage1_cached(ds)

        llm = self._get_llm()
        embedder = self._get_embedder()
        nli = self._get_nli()
        qas_by_sample: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for q in questions:
            qas_by_sample[q['sample_id']].append(q)

        total_qas = len(questions)
        answered_so_far = 0
        qa_sem = asyncio.Semaphore(self.qa_concurrency)

        async def _prepare_sample(
            sample: SanitizedSample,
        ) -> Tuple[SanitizedSample, TemporalTree, EventHierarchy, BeliefGate, DualRetriever, Any]:
            t0_dt = parse_locomo_datetime(sample.sessions[0].session_date_time)
            tree = TemporalTree()
            events = EventHierarchy(
                self.cfg,
                llm_client=llm,
                embedder=embedder,
                nli_scorer=nli,
                conversation_start_dt=t0_dt,
                cls_cache=self.cls_cache,
            )
            gate = BeliefGate(
                self.cfg,
                tree,
                events,
                llm_client=llm,
                embedder=embedder,
                nli_scorer=nli,
            )
            retriever = DualRetriever(
                self.cfg,
                embedder=embedder,
                conversation_start_dt=t0_dt,
            )

            snap_path = self.output_dir / 'snapshots' / f'{sample.sample_id}_orig_final.json'
            final_sess = sample.sessions[-1]
            for sess in sample.sessions:
                tree.register_session_turns(sess.session_id, sess.turns)
            if reuse_snapshots and snap_path.is_file():
                snap = json.loads(snap_path.read_text(encoding='utf-8'))
                for sess in sample.sessions:
                    c_hash = compute_session_content_hash(sess, self.cfg)
                    for lf in self.stage1_cache.get_session(sess.sample_id, sess.session_id, c_hash) or []:
                        tree.leaves[lf.leaf_id] = lf
                        events.leaves[lf.leaf_id] = lf
                for bucket in ('active', 'staged', 'archived'):
                    for raw_it in snap['tree'].get(bucket, []):
                        it = AtomicSummaryItem.model_validate(raw_it)
                        tree.items[it.item_id] = it
                for raw_sc in snap['tree'].get('scoped', []):
                    sc = AtomicSummaryItem.model_validate(raw_sc)
                    tree.scoped_items[sc.item_id] = sc
                for raw_cl in snap.get('clusters', []):
                    cl = EventCluster.model_validate(raw_cl)
                    events.clusters[cl.cluster_id] = cl
                print(
                    f'[{sample.sample_id}] Loaded snapshot from disk '
                    f'(active={len(tree.active_items())}, archived={len(tree.archived_items())}, '
                    f'clusters={len(events.clusters)})',
                    flush=True,
                )
            else:
                total_sess = len(sample.sessions)
                for s_idx, sess in enumerate(sample.sessions, start=1):
                    c_hash = compute_session_content_hash(sess, self.cfg)
                    leaves = self.stage1_cache.get_session(sess.sample_id, sess.session_id, c_hash)
                    if leaves is None:
                        raise RuntimeError(f'Missing Stage-1 cache for {sess.sample_id}/{sess.session_key}')
                    ordered = gate.register_turn_leaves(leaves)
                    t_w = time.perf_counter()
                    prefetch_cands = [
                        lf
                        for lf in ordered
                        if not gate._is_other_speaker_subject(lf)
                        and gate._turn_key(lf) not in gate._turn_vent_keys
                    ]
                    await events.prefetch_session_classifications(
                        prefetch_cands,
                        session_date_str=sess.session_date_time,
                    )
                    for lf in ordered:
                        await gate.process_leaf(lf, session_date_str=sess.session_date_time)
                    w_ms = (time.perf_counter() - t_w) * 1000.0
                    print(
                        f'[{sample.sample_id} {s_idx:02d}/{total_sess:02d} {sess.session_key}] '
                        f'leaves={len(leaves)} active={len(tree.active_items())} '
                        f'archived={len(tree.archived_items())} clusters={len(events.clusters)} '
                        f'cls_hits={events.cache_hits} write_ms={w_ms:.0f}',
                        flush=True,
                    )
                _save_json(
                    snap_path,
                    {
                        'sample_id': sample.sample_id,
                        'final_day': final_sess.timestamp_days,
                        'tree': tree.snapshot(),
                        'clusters': [c.model_dump(mode='json') for c in events.clusters.values()],
                    },
                )
            return sample, tree, events, gate, retriever, final_sess

        # Phase 1: Build/load all conversation snapshots BEFORE starting QA (zero event-loop contention)
        prepared_samples = await asyncio.gather(*(_prepare_sample(s) for s in ds.samples))

        # Phase 2: Evaluate all 622 QAs concurrently across conversations
        async def _answer_sample(
            state: Tuple[SanitizedSample, TemporalTree, EventHierarchy, BeliefGate, DualRetriever, Any],
        ) -> Dict[str, int]:
            nonlocal answered_so_far
            sample, tree, events, gate, retriever, final_sess = state
            sample_qas = qas_by_sample.get(sample.sample_id, [])

            async def _eval_qa(qa: Mapping[str, Any]) -> Tuple[int, int]:
                nonlocal answered_so_far
                ans_path = self.output_dir / 'answers' / f"{qa['qid']}.json"
                if ans_path.exists() and not overwrite_answers:
                    existing = json.loads(ans_path.read_text(encoding='utf-8'))
                    if existing.get('question') == qa['question'] and existing.get('pred_answer'):
                        answered_so_far += 1
                        return 0, 0
                async with qa_sem:
                    retrieval = retriever.retrieve(
                        qa['question'],
                        final_sess.timestamp_days,
                        tree,
                        events,
                    )
                    pred_ans, p_tok, c_tok, qa_ms = await self._answer_one(
                        qa['question'],
                        retrieval,
                        query_date_str=final_sess.session_date_time,
                    )
                f1_val = compute_upstream_locomo_f1(
                    int(qa['category']), pred_ans, qa['answer']
                )
                rec = {
                    'qid': qa['qid'],
                    'sample_id': qa['sample_id'],
                    'category': qa['category'],
                    'question': qa['question'],
                    'gold_answer': qa['answer'],
                    'adversarial_answer': qa['adversarial_answer'],
                    'evidence': qa['evidence'],
                    'pred_answer': pred_ans,
                    'upstream_f1': f1_val,
                    'qa_latency_ms': qa_ms,
                    'retrieved_context': retrieval.formatted_context,
                }
                _save_json(ans_path, rec)
                answered_so_far += 1
                if answered_so_far % 10 == 0 or answered_so_far == total_qas:
                    print(
                        f'  [ORIG-QA {answered_so_far:03d}/{total_qas:03d}] {qa["qid"]} '
                        f'(cat={qa["category"]}) -> {pred_ans[:75]}',
                        flush=True,
                    )
                return p_tok, c_tok

            tok_pairs = await asyncio.gather(*(_eval_qa(qa) for qa in sample_qas))
            return {
                'qa_count': len(sample_qas),
                'prompt_tokens': events.prompt_tokens + gate.prompt_tokens + sum(p for p, _ in tok_pairs),
                'completion_tokens': events.completion_tokens + gate.completion_tokens + sum(c for _, c in tok_pairs),
            }

        per_sample = await asyncio.gather(*(_answer_sample(st) for st in prepared_samples))
        _save_json(self.output_dir / 'evaluation_orig.json', questions)
        manifest = {
            'ablation': self.ablation_name,
            'config_hash': self.cfg.config_hash(),
            'strip_stats': strip_stats,
            'stage1_stats': s1_stats,
            'questions_answered': total_qas,
            'total_prompt_tokens': sum(x['prompt_tokens'] for x in per_sample),
            'total_completion_tokens': sum(x['completion_tokens'] for x in per_sample),
        }
        _save_json(self.output_dir / 'run_manifest.json', manifest)
        return manifest

    async def aclose(self) -> None:
        if self._owns_llm and isinstance(self._llm, VLLMQwen3Client):
            await self._llm.aclose()
        if self._owns_nli and isinstance(self._nli, DebertaNLIClassifier):
            self._nli.close()
        if self._owns_cache:
            self.stage1_cache.close()
        if self._owns_cls_cache:
            self.cls_cache.close()


# --------------------------------------------------------------------------- #
# GPT6Luna Judge (Official Mem0 ACCURACY_PROMPT on Cat 1-4 + Cat 5 Abstention)
# --------------------------------------------------------------------------- #
def load_local_conv41_47_48_baselines(sample_ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """Load existing per-question baseline scores for ``conv-41/47/48`` Cat 1–4 from disk if present."""
    wanted = set(sample_ids)
    baselines: Dict[str, Dict[str, Any]] = {}

    # 1) Qwen3-8B frozen baseline (same Qwen3-8B reader + gpt-6-luna Mem0 ACCURACY_PROMPT)
    qwen_dir = Path('/home/wqshen/memory-evolution/results/frozen-qwen3-8b-luna-full-v1/scores/locomo')
    if qwen_dir.is_dir():
        rows = [
            json.loads(p.read_text(encoding='utf-8'))
            for sid in sorted(wanted)
            for p in sorted(qwen_dir.glob(f'{sid}.*.json'))
        ]
        if rows:
            by_cat: Dict[str, Any] = {}
            for c in (1, 2, 3, 4):
                sub = [r for r in rows if int(r['category']) == c]
                if sub:
                    by_cat[str(c)] = {
                        'n': len(sub),
                        'correct': sum(int(r['correct']) for r in sub),
                        'accuracy': sum(int(r['correct']) for r in sub) / len(sub),
                        'f1': float(np.mean([float(r['f1']) for r in sub])),
                    }
            baselines['Qwen3-8B Frozen Baseline'] = {
                'n': len(rows),
                'correct': sum(int(r['correct']) for r in rows),
                'accuracy': sum(int(r['correct']) for r in rows) / len(rows),
                'micro_f1': float(np.mean([float(r['f1']) for r in rows])),
                'by_category': by_cat,
            }

    # 2) Hosted GPT-6-Luna TiMem & Nemori references on heldout conv-41/47/48 (if present)
    for ref_label, ref_path in (
        (
            'TiMem (GPT-6-Luna Hosted Ref)',
            Path('/home/wqshen/memory-evolution/results/gpt-6-luna-timem-native-heldout-v1/test/judge-gpt-6-luna.json'),
        ),
        (
            'Nemori (GPT-6-Luna Hosted Ref)',
            Path('/home/wqshen/memory-evolution/results/gpt-6-luna-memory-router-heldout-v1/locomo/nemori_native-v1/test/judge-gpt-6-luna.json'),
        ),
    ):
        if ref_path.is_file():
            data = json.loads(ref_path.read_text(encoding='utf-8'))
            rows = [
                r for r in data.get('rows', [])
                if str(r.get('question_id', '')).rsplit('.', 1)[0] in wanted
            ]
            if rows:
                by_cat = {}
                for c in (1, 2, 3, 4):
                    sub = [r for r in rows if int(r['category']) == c]
                    if sub:
                        by_cat[str(c)] = {
                            'n': len(sub),
                            'correct': sum(int(bool(r['label'])) for r in sub),
                            'accuracy': sum(int(bool(r['label'])) for r in sub) / len(sub),
                        }
                baselines[ref_label] = {
                    'n': len(rows),
                    'correct': sum(int(bool(r['label'])) for r in rows),
                    'accuracy': sum(int(bool(r['label'])) for r in rows) / len(rows),
                    'micro_f1': None,
                    'by_category': by_cat,
                }

    return baselines


def aggregate_orig_locomo_scores(
    questions: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, Mapping[str, Any]],
    judgments: Mapping[str, Mapping[str, Any]],
    *,
    baselines: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for q in questions:
        qid = str(q['qid'])
        if qid not in predictions or qid not in judgments:
            continue
        pred = predictions[qid]
        jud = judgments[qid]
        rows.append(
            {
                'qid': qid,
                'sample_id': q['sample_id'],
                'category': int(q['category']),
                'correct': int(jud['correct']),
                'f1': float(pred.get('upstream_f1') or 0.0),
            }
        )

    def _bucket(sub: Sequence[Mapping[str, Any]], include_f1: bool = True) -> Dict[str, Any]:
        n = len(sub)
        c = sum(int(r['correct']) for r in sub)
        out: Dict[str, Any] = {
            'n': n,
            'correct': c,
            'accuracy': (c / n) if n else None,
        }
        if include_f1 and n:
            out['f1'] = float(np.mean([float(r['f1']) for r in sub]))
        return out

    cat14 = [r for r in rows if r['category'] in (1, 2, 3, 4)]
    cat5 = [r for r in rows if r['category'] == 5]

    by_cat: Dict[str, Any] = {}
    for c in sorted({r['category'] for r in rows}):
        by_cat[str(c)] = _bucket([r for r in rows if r['category'] == c])

    by_conv_cat14: Dict[str, Any] = {}
    by_conv_all: Dict[str, Any] = {}
    for sid in sorted({r['sample_id'] for r in rows}):
        by_conv_cat14[sid] = _bucket([r for r in cat14 if r['sample_id'] == sid])
        by_conv_all[sid] = _bucket([r for r in rows if r['sample_id'] == sid])

    cat14_summary = _bucket(cat14)
    if cat14:
        cat_f1s = [by_cat[str(c)]['f1'] for c in (1, 2, 3, 4) if str(c) in by_cat]
        cat14_summary['macro_f1'] = float(np.mean(cat_f1s)) if cat_f1s else None

    return {
        'complete': len(rows) == len(questions),
        'judged': len(rows),
        'expected': len(questions),
        'cat1_4_official': cat14_summary,
        'cat5_adversarial': _bucket(cat5) if cat5 else None,
        'all_622_overall': _bucket(rows),
        'by_category': by_cat,
        'by_conversation_cat1_4': by_conv_cat14,
        'by_conversation_all': by_conv_all,
        'baselines_cat1_4': dict(baselines or {}),
    }


def format_orig_locomo_report(scores: Mapping[str, Any], ablation: str = 'main') -> str:
    c14 = scores['cat1_4_official']
    c5 = scores.get('cat5_adversarial')
    all_b = scores['all_622_overall']

    def _pct(v: Optional[float]) -> str:
        return f'{v * 100:.2f}%' if v is not None else 'N/A'

    lines = [
        f'=== Original LoCoMo Zero-Regression Report [{ablation}] ===',
        f"Standard Cat 1–4 Judge Acc : {c14['correct']}/{c14['n']} ({_pct(c14['accuracy'])})",
        f"Standard Cat 1–4 Micro F1  : {_pct(c14.get('f1'))} (Macro F1: {_pct(c14.get('macro_f1'))})",
    ]
    if c5 and c5['n']:
        lines.append(
            f"Cat 5 Adversarial Acc      : {c5['correct']}/{c5['n']} ({_pct(c5['accuracy'])}) "
            f"[Strict phrase match: {_pct(c5.get('f1'))}]"
        )
        lines.append(
            f"Grand Total (All 622 QAs)  : {all_b['correct']}/{all_b['n']} ({_pct(all_b['accuracy'])})"
        )

    lines.append('\n--- Breakdown by Official LoCoMo Category ---')
    for c_key, b in sorted(scores['by_category'].items(), key=lambda kv: int(kv[0])):
        c_name = CATEGORY_NAMES.get(int(c_key), f'Cat-{c_key}')
        lines.append(
            f"  {c_name:<20s}: {b['correct']:3d}/{b['n']:3d} ({_pct(b['accuracy'])}) | Stemmed F1={_pct(b.get('f1'))}"
        )

    lines.append('\n--- Breakdown by Conversation (Cat 1–4 | All) ---')
    for sid, b14 in scores['by_conversation_cat1_4'].items():
        ba = scores['by_conversation_all'][sid]
        lines.append(
            f"  {sid:<10s}: Cat 1–4 = {b14['correct']:3d}/{b14['n']:3d} ({_pct(b14['accuracy'])}) | "
            f"All = {ba['correct']:3d}/{ba['n']:3d} ({_pct(ba['accuracy'])})"
        )

    baselines = scores.get('baselines_cat1_4') or {}
    if baselines:
        lines.append('\n--- Side-by-Side Comparison on conv-41/47/48 (Official Cat 1–4, n=493) ---')
        lines.append(f"  {'Method':<32s} | {'Judge Acc':>16s} | {'Stemmed F1':>10s} | {'Delta Acc':>9s}")
        lines.append('  ' + '-' * 76)
        our_acc = c14['accuracy'] or 0.0
        for b_name, b_stat in baselines.items():
            b_acc = b_stat.get('accuracy') or 0.0
            delta = (our_acc - b_acc) * 100.0
            lines.append(
                f"  {b_name:<32s} | {b_stat['correct']:3d}/{b_stat['n']:3d} ({_pct(b_acc)}) | "
                f"{_pct(b_stat.get('micro_f1')):>10s} | {delta:+8.2f}%"
            )
        lines.append(
            f"  {'Dual-Axis v1.1 (' + ablation + ')':<32s} | {c14['correct']:3d}/{c14['n']:3d} ({_pct(our_acc)}) | "
            f"{_pct(c14.get('f1')):>10s} | {'baseline':>9s}"
        )
    return '\n'.join(lines)


async def grade_orig_locomo_with_gpt6luna(
    output_dir: Path,
    *,
    ablation: str = 'main',
    concurrency: int = 12,
) -> Dict[str, Any]:
    _assert_live_models_allowed('grade_orig_locomo_with_gpt6luna')
    questions = json.loads((output_dir / 'evaluation_orig.json').read_text(encoding='utf-8'))
    api_key = _resolve_openrouter_api_key()

    predictions: Dict[str, Dict[str, Any]] = {}
    judgments: Dict[str, Dict[str, Any]] = {}
    sem = asyncio.Semaphore(max(1, int(concurrency)))
    done_cnt = 0

    async with httpx.AsyncClient(
        headers={'Authorization': f'Bearer {api_key}'},
        proxy=_resolve_judge_proxy(),
        trust_env=False,
        timeout=httpx.Timeout(180.0),
    ) as client:

        async def _grade_one(qa: Mapping[str, Any]) -> None:
            nonlocal done_cnt
            qid = str(qa['qid'])
            ans_path = output_dir / 'answers' / f'{qid}.json'
            if not ans_path.exists():
                return
            pred = json.loads(ans_path.read_text(encoding='utf-8'))
            predictions[qid] = pred
            cat = int(qa['category'])

            if cat == 5:
                prompt = CAT5_ADVERSARIAL_JUDGE_PROMPT.format(
                    adversarial_answer=qa.get('adversarial_answer', ''),
                    question=qa['question'],
                    generated_answer=pred['pred_answer'],
                )
            else:
                prompt = MEM0_LOCOMO_ACCURACY_PROMPT.format(
                    question=qa['question'],
                    gold_answer=str(qa['answer']),
                    generated_answer=pred['pred_answer'],
                )

            request = {
                'model': JUDGE_MODEL,
                'messages': [{'role': 'user', 'content': prompt}],
                'temperature': 0,
                'reasoning': {'effort': 'none'},
                'response_format': {'type': 'json_object'},
                'max_tokens': 96,
            }
            req_key = _digest(request)
            dest = output_dir / 'judgments' / f'{qid}.json'
            call_cache = output_dir / 'judge_calls' / f'{req_key}.json'

            if dest.exists():
                existing = json.loads(dest.read_text(encoding='utf-8'))
                if existing.get('request_key') == req_key:
                    judgments[qid] = existing
                    done_cnt += 1
                    return

            async with sem:
                if call_cache.exists():
                    response_body = json.loads(call_cache.read_text(encoding='utf-8'))['response']
                else:
                    for attempt in range(5):
                        try:
                            resp = await client.post(JUDGE_ENDPOINT, json=request)
                            resp.raise_for_status()
                            body = resp.json()
                            if body.get('model') != JUDGE_MODEL:
                                raise ValueError(f"Judge model mismatch: {body.get('model')}")
                            if body.get('choices') and body['choices'][0].get('finish_reason') == 'stop':
                                response_body = body
                                break
                            raise RuntimeError(f'Incomplete judge response for {qid}')
                        except (httpx.HTTPError, RuntimeError):
                            if attempt == 4:
                                raise
                            await asyncio.sleep(min(2 ** attempt, 10))
                    _save_json(call_cache, {'request': request, 'response': response_body})

            content = response_body['choices'][0]['message']['content']
            decision = json.loads(content)
            label = str(decision.get('label', '')).strip().upper()
            if label not in ('CORRECT', 'WRONG'):
                raise ValueError(f'Invalid judge label for {qid}: {decision}')
            rec = {
                'qid': qid,
                'category': cat,
                'request_key': req_key,
                'label': label,
                'correct': int(label == 'CORRECT'),
            }
            _save_json(dest, rec)
            judgments[qid] = rec
            done_cnt += 1
            if done_cnt % 50 == 0 or done_cnt == len(questions):
                print(f'[ORIG-JUDGE {done_cnt:03d}/{len(questions):03d}] {qid} -> {label}', flush=True)

        await asyncio.gather(*(_grade_one(q) for q in questions))

    sample_ids = sorted({str(q['sample_id']) for q in questions})
    baselines = load_local_conv41_47_48_baselines(sample_ids)
    scores = aggregate_orig_locomo_scores(questions, predictions, judgments, baselines=baselines)
    _save_json(output_dir / 'scores.json', scores)
    report_txt = format_orig_locomo_report(scores, ablation=ablation)
    (output_dir / 'summary.txt').write_text(report_txt + '\n', encoding='utf-8')
    return scores


async def _cli_main() -> None:
    parser = argparse.ArgumentParser(
        description='Run Original LoCoMo (conv-41/47/48, 622 official QAs, _inj_ stripped) check.'
    )
    parser.add_argument('--ablation', choices=sorted(ABLATIONS), default='main')
    parser.add_argument(
        '--dataset',
        type=Path,
        default=None,
        help='Dataset JSON path (defaults to locomo3_minidev_v3.json; pass locomo10.json for all 10 convs / 1540 Cat1-4 QAs).',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=WORKSPACE_ROOT / 'results' / 'dual-axis-v11-orig-locomo',
    )
    parser.add_argument('--sample-ids', nargs='*', default=None)
    parser.add_argument('--skip-cat5', action='store_true', help='Evaluate only Cat 1-4 (493 QAs on 3 convs / 1540 on all 10).')
    parser.add_argument('--qa-concurrency', type=int, default=16)
    parser.add_argument('--judge-concurrency', type=int, default=12)
    parser.add_argument('--judge', action='store_true', help='Run GPT6Luna judge after QA.')
    parser.add_argument('--judge-only', action='store_true', help='Only run judge on existing answers.')
    parser.add_argument(
        '--reuse-snapshots',
        action='store_true',
        help='Reload saved snapshots/*_orig_final.json and re-answer QAs without rebuilding trees.',
    )
    parser.add_argument(
        '--overwrite-answers',
        action='store_true',
        help='Re-generate answers/*.json even if previous answer files exist.',
    )
    parser.add_argument(
        '--reader-api-model',
        type=str,
        default=None,
        help='Optional OpenRouter model for QA reader only (e.g. openai/gpt-6-luna); defaults to local Qwen3-8B.',
    )
    args = parser.parse_args()

    cfg = get_config(args.ablation)
    if args.dataset is not None:
        cfg = cfg.replace(paths={'dataset': Path(args.dataset).resolve(), 'expected_dataset_sha256': None})
    out_dir = Path(args.output_dir)
    report_label = f'{args.ablation}+{args.reader_api_model}' if args.reader_api_model else args.ablation

    reader_client: Optional[OpenRouterLLMClient] = None
    if args.reader_api_model:
        reader_client = OpenRouterLLMClient(
            args.reader_api_model,
            concurrency=args.qa_concurrency,
            cache_dir=out_dir / 'reader_calls',
        )

    try:
        if not args.judge_only:
            runner = OriginalLoCoMoRunner(
                cfg,
                out_dir,
                ablation_name=report_label,
                qa_concurrency=args.qa_concurrency,
                reader_llm_client=reader_client,
            )
            try:
                manifest = await runner.run(
                    include_cat5=not args.skip_cat5,
                    sample_ids=args.sample_ids,
                    reuse_snapshots=args.reuse_snapshots,
                    overwrite_answers=args.overwrite_answers,
                )
                print(json.dumps(manifest, indent=2), flush=True)
            finally:
                await runner.aclose()

        if args.judge or args.judge_only:
            scores = await grade_orig_locomo_with_gpt6luna(
                out_dir,
                ablation=report_label,
                concurrency=args.judge_concurrency,
            )
            print(format_orig_locomo_report(scores, ablation=report_label), flush=True)
    finally:
        if reader_client is not None:
            await reader_client.aclose()


if __name__ == '__main__':
    asyncio.run(_cli_main())
