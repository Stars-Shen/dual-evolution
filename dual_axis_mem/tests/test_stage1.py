"""Unit tests for Stage-1 config, schema, dataset sanitisation, embedding wrapper, and caching.

Strictly offline: sets ``DAM_FORBID_LIVE_MODELS=1`` and uses Mock LLM / Mock Embedding
backends only so local GPU inference services are never touched.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence

# Hard guard: prevent any accidental live vLLM or SentenceTransformer model load.
os.environ['DAM_FORBID_LIVE_MODELS'] = '1'

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pytest
from pydantic import ValidationError

from config import (
    EMBEDDING_CALIBRATION_PARAMS,
    MINIDEV_V3_SHA256,
    MODALITY_SCORES,
    PROMPT_PARTITION_HEADERS,
    QWEN3_EMBED_QUERY_INSTRUCTION_TEMPLATE,
    DualAxisConfig,
    EmbeddingConfig,
    EvolutionConfig,
    HyperParams,
    LLMConfig,
    get_config,
    theta_rev_sweep_configs,
)
from schema import (
    AtomicLeaf,
    AtomicSummaryItem,
    ConstraintPatch,
    EventCluster,
    EvolutionActionLog,
)
from stage1_preprocess import (
    LLMResponse,
    Qwen3EmbeddingEncoder,
    Stage1CacheStore,
    Stage1Preprocessor,
    VLLMQwen3Client,
    build_extraction_json_schema,
    build_minidev_event_group_fn,
    build_vllm_chat_request,
    compute_cosine_distribution_stats,
    compute_session_content_hash,
    format_cosine_calibration_report,
    load_and_sanitize_dataset,
    parse_and_validate_extraction,
    sanitize_samples,
)


# --------------------------------------------------------------------------- #
# Deterministic offline mocks
# --------------------------------------------------------------------------- #
def _unit_vec(seed: int, dim: int = 1024) -> List[float]:
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float64)
    vec /= np.linalg.norm(vec)
    return vec.tolist()


class MockEmbedder:
    """Deterministic hash-based mock embedder returning unnormalised raw vectors
    (or normalised via encode_memory/encode_query) to test Stage-1 L2 normalisation."""

    def __init__(self, dim: int = 1024, *, scale: float = 3.5) -> None:
        self.dim = dim
        self.scale = scale
        self.memory_calls: List[List[str]] = []
        self.query_calls: List[List[str]] = []

    def _raw_vectors(self, texts: Sequence[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode('utf-8')).digest()[:8], 'little')
            rng = np.random.default_rng(seed)
            vec = rng.standard_normal(self.dim).astype(np.float64) * self.scale
            out.append(vec.tolist())
        return out

    def encode_memory(self, texts: Sequence[str]) -> List[List[float]]:
        items = list(texts)
        self.memory_calls.append(items)
        return self._raw_vectors(items)

    def encode_query(self, texts: Sequence[str]) -> List[List[float]]:
        items = list(texts)
        self.query_calls.append(items)
        return self._raw_vectors(items)


class FakeSentenceTransformer:
    """Mimics ``sentence_transformers.SentenceTransformer`` without loading weights."""

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.tokenizer = type('Tok', (), {'padding_side': 'left'})()
        self.calls: List[Dict[str, Any]] = []

    def encode(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = False,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.calls.append(
            {
                'sentences': list(sentences),
                'batch_size': batch_size,
                'normalize_embeddings': normalize_embeddings,
                'convert_to_numpy': convert_to_numpy,
                'padding_side': self.tokenizer.padding_side,
            }
        )
        rows = []
        for s in sentences:
            seed = int.from_bytes(hashlib.sha256(s.encode('utf-8')).digest()[:8], 'little')
            v = np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)
            if normalize_embeddings:
                v = v / np.linalg.norm(v)
            rows.append(v)
        return np.stack(rows, axis=0)


class MockLLMClient:
    """Async mock Qwen3-8B extractor tracking concurrency, payloads, failures, and retries."""

    def __init__(
        self,
        *,
        fail_plan: Dict[str, List[Any]] | None = None,
        delay_s: float = 0.0,
    ) -> None:
        # fail_plan maps session_key (e.g. "session_2") -> list of scripted errors/bad payloads
        self.fail_plan: Dict[str, List[Any]] = {
            k: list(v) for k, v in (fail_plan or {}).items()
        }
        self.delay_s = delay_s
        self.call_count = 0
        self.active = 0
        self.max_concurrency = 0
        self.seen_schemas: List[Dict[str, Any]] = []
        self.seen_sessions: List[str] = []

    async def complete_json(
        self,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        *,
        max_tokens: int,
    ) -> LLMResponse:
        self.call_count += 1
        self.active += 1
        self.max_concurrency = max(self.max_concurrency, self.active)
        self.seen_schemas.append(json_schema)
        try:
            if self.delay_s > 0:
                await asyncio.sleep(self.delay_s)

            user_msg = messages[-1]['content']
            session_key = user_msg.splitlines()[0].split('Session:', 1)[1].split('|', 1)[0].strip()
            self.seen_sessions.append(session_key)

            if self.fail_plan.get(session_key):
                action = self.fail_plan[session_key].pop(0)
                if isinstance(action, Exception):
                    raise action
                if isinstance(action, LLMResponse):
                    return action
                return LLMResponse(content=str(action), finish_reason='stop')

            # Build valid statements from the session's dialogue lines.
            dia_ids = json_schema['properties']['statements']['items']['properties']['dia_id']['enum']
            speakers = json_schema['properties']['statements']['items']['properties']['speaker']['enum']
            labels = ['Factual_Action', 'Tentative_Wish', 'Emotional_Vent']
            stmts = []
            for idx, dia_id in enumerate(dia_ids):
                speaker = speakers[idx % len(speakers)]
                stmts.append(
                    {
                        'dia_id': dia_id,
                        'speaker': speaker,
                        'text': f'{speaker} expressed statement from {dia_id}.',
                        'certainty_label': labels[idx % len(labels)],
                    }
                )
            return LLMResponse(content=json.dumps({'statements': stmts}), finish_reason='stop')
        finally:
            self.active -= 1


def _synthetic_raw_samples() -> List[Dict[str, Any]]:
    return [
        {
            'sample_id': 'conv-test',
            'conversation': {
                'speaker_a': 'Alice',
                'speaker_b': 'Bob',
                'session_1_date_time': '10:00 am on 1 January, 2023',
                'session_1': [
                    {'speaker': 'Alice', 'dia_id': 'D1:1', 'text': 'I walk my dog Max every morning.'},
                    {'speaker': 'Bob', 'dia_id': 'D1:99_inj_1', 'text': 'Maybe I will try rowing someday.'},
                ],
                'session_2_date_time': '10:00 am on 8 January, 2023',
                'session_2': [
                    {'speaker': 'Alice', 'dia_id': 'D2:1', 'text': 'Work is driving me crazy, I quit!'},
                    {
                        'speaker': 'Bob',
                        'dia_id': 'D2:10_inj_2',
                        'text': 'Look at this sunrise.',
                        'blip_caption': 'a bright sunrise over the lake',
                    },
                ],
                'session_3_date_time': '10:00 am on 15 January, 2023',
                'session_3': [
                    {'speaker': 'Alice', 'dia_id': 'D3:1', 'text': 'I moved to Seattle permanently.'},
                ],
            },
            'evolution_qa': [{'evo_id': 'conv-test_01', 'qa_pairs': [{'question': 'q', 'answer': 'a'}]}],
            'qa': [{'question': 'orig_q', 'answer': 'orig_a'}],
            'event_summary': {'session_1': 'secret gold summary'},
            'observation': {'session_1': 'secret gold obs'},
            'session_summary': {'session_1': 'secret session summary'},
        }
    ]


# --------------------------------------------------------------------------- #
# 1. Config & v1.1 spec verification
# --------------------------------------------------------------------------- #
def test_config_v11_defaults_and_constraints():
    cfg = DualAxisConfig()

    # Table 4 defaults / calibrated thresholds within SEARCH_SPACE
    assert (cfg.hparams.alpha, cfg.hparams.beta, cfg.hparams.gamma) == (0.42, 0.44, 0.14)
    assert math.isclose(cfg.hparams.alpha + cfg.hparams.beta + cfg.hparams.gamma, 1.0)
    assert cfg.hparams.theta_rev == 0.46
    assert cfg.hparams.theta_noise == 0.05
    assert cfg.hparams.half_life_days == 30.0
    assert math.isclose(cfg.hparams.lambda_decay, math.log(2) / 30.0, rel_tol=1e-9)
    assert cfg.hparams.kappa_t == 1.5
    assert cfg.hparams.eta == 0.80
    assert cfg.hparams.kappa_c == 0.50
    # Dual-channel trigger parameters (Eq. 3 & Eq. 4)
    assert cfg.hparams.tau_nli == 0.60
    assert cfg.hparams.tau_ent == 0.55
    assert cfg.hparams.channel_b_boundary_type == 'Permanent_Shift'
    assert cfg.hparams.m_fact == 1.00
    # Cosine-dependent thresholds calibrated on Qwen3-Embedding-0.6B Stage-1 cache
    assert cfg.hparams.tau_attach == 0.65
    assert cfg.hparams.theta_var == 0.20
    assert cfg.hparams.tau_ripple == 0.40
    assert cfg.hparams.delta_scope == 0.25
    assert EMBEDDING_CALIBRATION_PARAMS == ('tau_attach', 'theta_var', 'tau_ripple')

    # Qwen3-Embedding-0.6B defaults
    assert cfg.embedding.model_id == 'Qwen/Qwen3-Embedding-0.6B'
    assert cfg.embedding.embedding_dim == 1024
    assert cfg.embedding.padding_side == 'left'
    assert cfg.embedding.normalize_embeddings is True
    assert cfg.embedding.memory_prefix == ''
    assert cfg.embedding.query_instruction_template == QWEN3_EMBED_QUERY_INSTRUCTION_TEMPLATE

    # DeBERTa-v3-large NLI path & label order check (JSON read-only, zero model load)
    assert cfg.nli.model_id == 'cross-encoder/nli-deberta-v3-large'
    assert cfg.nli.model_path.exists(), f'Missing NLI model dir: {cfg.nli.model_path}'
    assert (cfg.nli.model_path / 'model.safetensors').is_file()
    nli_hf_cfg = json.loads((cfg.nli.model_path / 'config.json').read_text(encoding='utf-8'))
    id2label = tuple(nli_hf_cfg['id2label'][str(i)] for i in range(len(cfg.nli.label_names)))
    assert id2label == cfg.nli.label_names

    # All ablation switches are boolean
    evo = cfg.evolution
    for f in evo.__dataclass_fields__.values():
        assert isinstance(getattr(evo, f.name), bool)

    assert get_config('wo_ripple_materialization').evolution.enable_ripple_materialization is False
    assert get_config('diag_single_channel').evolution.enable_channel_b is False
    assert get_config('diag_noisy_or').evolution.use_noisy_or_fusion is True

    sweep = theta_rev_sweep_configs(cfg)
    assert len(sweep) == 9
    assert 0.42 in sweep and 0.58 in sweep

    # Hard invariants
    with pytest.raises(ValueError, match='enable_thinking'):
        DualAxisConfig(llm=LLMConfig(enable_thinking=True))
    with pytest.raises(ValueError, match='normalize_embeddings'):
        DualAxisConfig(embedding=EmbeddingConfig(normalize_embeddings=False))
    with pytest.raises(ValueError, match='alpha'):
        DualAxisConfig(hparams=HyperParams(alpha=0.5, beta=0.5, gamma=0.5))


def test_live_model_guard_blocks_real_clients():
    cfg = DualAxisConfig()
    with pytest.raises(RuntimeError, match='DAM_FORBID_LIVE_MODELS'):
        VLLMQwen3Client(cfg.llm)
    encoder = Qwen3EmbeddingEncoder(cfg.embedding)
    with pytest.raises(RuntimeError, match='DAM_FORBID_LIVE_MODELS'):
        encoder.encode_memory(['hello'])


# --------------------------------------------------------------------------- #
# 2. Schema serialisation / deserialisation & invariants
# --------------------------------------------------------------------------- #
def test_schema_roundtrip_and_validation():
    vec = _unit_vec(42, dim=16)

    # AtomicLeaf: canonical fields + spec alias input + round-trip
    leaf = AtomicLeaf(
        leaf_id='conv-41_s1_001',
        sample_id='conv-41',
        speaker='Maria',
        text='Maria volunteers at the shelter on Sundays.',
        timestamp_days=0.0,
        session_id=1,
        dia_id='D1:3',
        embedding=vec,
        certainty_label='Factual_Action',
        certainty_score=1.00,
    )
    leaf_rt = AtomicLeaf.model_validate_json(leaf.model_dump_json())
    assert leaf_rt == leaf
    assert leaf_rt.timestamp_day == 0.0
    assert leaf_rt.modality_label == 'Factual_Action'
    assert leaf_rt.modality_score == 1.00

    # Spec-name aliases + auto-derived certainty_score + sample_id from leaf_id
    leaf_alias = AtomicLeaf(
        leaf_id='conv-41_s2_001',
        speaker='John',
        text='John is considering taking up rowing.',
        timestamp_day=7.5,
        session_id=2,
        dia_id='D2:4',
        embedding=vec,
        modality_label='Tentative_Wish',
    )
    assert leaf_alias.certainty_score == MODALITY_SCORES['Tentative_Wish'] == 0.45
    assert leaf_alias.sample_id == 'conv-41'

    # Rejects unnormalised embedding, mismatched score, or leaked _inj_
    with pytest.raises(ValidationError):
        AtomicLeaf(
            leaf_id='conv-41_s1_002',
            speaker='Maria',
            text='Bad norm.',
            timestamp_days=0.0,
            session_id=1,
            dia_id='D1:4',
            embedding=[2.0, 0.0, 0.0],
            certainty_label='Factual_Action',
        )
    with pytest.raises(ValidationError):
        AtomicLeaf(
            leaf_id='conv-41_s1_003',
            speaker='Maria',
            text='Score mismatch.',
            timestamp_days=0.0,
            session_id=1,
            dia_id='D1:4',
            embedding=vec,
            certainty_label='Emotional_Vent',
            certainty_score=1.00,
        )
    with pytest.raises(ValidationError):
        AtomicLeaf(
            leaf_id='conv-41_s1_004',
            speaker='Maria',
            text='Leaked dia_id.',
            timestamp_days=0.0,
            session_id=1,
            dia_id='D1:4_inj_1',
            embedding=vec,
            certainty_label='Factual_Action',
        )

    # ConstraintPatch + AtomicSummaryItem (Active / Staged / Archived)
    patch = ConstraintPatch(
        patch_id='patch_001',
        source_cluster_id='cluster_pet_01',
        constraint_text='Because John adopted a puppy, weekend solo trips now require pet care.',
        created_day=42.0,
        probe_query='Does adopting a puppy restrict weekend travel?',
        ripple_score=0.78,
    )
    assert ConstraintPatch.model_validate_json(patch.model_dump_json()) == patch

    active_item = AtomicSummaryItem(
        item_id='item_travel_01',
        speaker='John',
        domain='travel',
        stmt='John takes spontaneous weekend solo flights.',
        status='Active',
        valid_start_day=5.0,
        valid_end_day=None,
        leaf_ids=['conv-41_s1_001'],
        staged_leaves=[],
        constraints=[patch],
    )
    assert AtomicSummaryItem.model_validate_json(active_item.model_dump_json()) == active_item
    assert active_item.is_valid_at(50.0)

    archived_item = AtomicSummaryItem(
        item_id='item_diet_01',
        speaker='Maria',
        domain='diet',
        stmt='Maria eats banana split sundaes after volunteering.',
        status='Archived',
        valid_start_day=10.0,
        valid_end_day=120.0,
        leaf_ids=['conv-41_s13_002'],
    )
    assert archived_item.is_valid_at(50.0)
    assert not archived_item.is_valid_at(120.0)

    with pytest.raises(ValidationError):
        AtomicSummaryItem(
            item_id='bad_arch',
            speaker='Maria',
            domain='diet',
            stmt='Missing valid_end_day.',
            status='Archived',
            valid_start_day=10.0,
            valid_end_day=None,
        )

    # EventCluster
    cluster = EventCluster(
        cluster_id='cluster_pet_01',
        domain='family_pets',
        summary='John adopted a puppy named Coco.',
        centroid=vec,
        start_day=42.0,
        end_day=None,
        boundary_type='Permanent_Shift',
        salience=0.62,
        leaf_ids=['conv-41_s30_001'],
    )
    assert EventCluster.model_validate_json(cluster.model_dump_json()) == cluster
    assert cluster.is_bounded is False

    temp_cluster = EventCluster(
        cluster_id='cluster_aunt_01',
        domain='diet',
        summary='Staying with vegan aunt for one week.',
        centroid=vec,
        start_day=20.0,
        end_day=27.0,
        boundary_type='Bounded_Temporary',
        salience=0.10,
        leaf_ids=['conv-41_s5_001'],
    )
    assert temp_cluster.is_bounded is True

    # EvolutionActionLog (dual-channel REVISE + RIPPLE_UPDATE -> Action F1 labels)
    log = EvolutionActionLog(
        log_id='log_001',
        sample_id='conv-41',
        session_id=30,
        timestamp_days=200.0,
        leaf_id='conv-41_s30_001',
        dia_id='D30:10',
        config_hash=DualAxisConfig().config_hash(),
        cluster_id='cluster_pet_01',
        cluster_created=True,
        boundary_type='Permanent_Shift',
        trigger_a=True,
        trigger_b=True,
        p_contra_max=0.88,
        p_entail_max=0.12,
        target_item_id='item_diet_01',
        n_eff=1.0,
        e_time=0.0,
        e_event=0.89,
        certainty_score=1.0,
        belief=0.53,
        route='REVISE',
        primitives=['PATCH_ARCHIVE', 'ATTACH_CONSTRAINT'],
        archived_item_ids=['item_diet_01'],
        new_item_ids=['item_diet_02'],
        ripple_target_ids=['item_travel_01'],
        patch_ids=['patch_001'],
    )
    log_rt = EvolutionActionLog.model_validate_json(log.model_dump_json())
    assert log_rt == log
    assert log_rt.action_labels() == frozenset({'REVISE', 'ARCHIVE', 'RIPPLE_UPDATE'})

    # Pure Channel B implicit ripple ("Max passed away": TriggerA=0 -> KEEP/APPEND + ATTACH_CONSTRAINT)
    ripple_only_log = EvolutionActionLog(
        log_id='log_002',
        sample_id='conv-41',
        session_id=29,
        timestamp_days=195.0,
        leaf_id='conv-41_s29_001',
        dia_id='D29:15',
        trigger_a=False,
        trigger_b=True,
        belief=1.0 + 1e-7,  # tiny IEEE-754 float overshoot clamped cleanly
        route='KEEP/APPEND',
        primitives=['KEEP', 'ATTACH_CONSTRAINT'],
        ripple_target_ids=['item_routine_01'],
        patch_ids=['patch_max_01'],
    )
    assert ripple_only_log.belief == 1.0
    assert ripple_only_log.action_labels() == frozenset({'RIPPLE_UPDATE'})
    assert set(PROMPT_PARTITION_HEADERS) == {'temporary_override', 'active_baseline', 'archived_history'}


# --------------------------------------------------------------------------- #
# 3. Real locomo3_minidev_v3.json loading, evolution_qa stripping & dia_id cleaning
# --------------------------------------------------------------------------- #
def test_v3_dataset_load_strips_gold_and_normalises_dia_ids_without_mutating_file():
    cfg = DualAxisConfig()
    v3_path = cfg.paths.dataset
    assert v3_path.exists(), f'Missing frozen v3 dataset at {v3_path}'

    before_sha = hashlib.sha256(v3_path.read_bytes()).hexdigest()
    before_mtime = v3_path.stat().st_mtime_ns
    assert before_sha == MINIDEV_V3_SHA256

    ds = load_and_sanitize_dataset(
        v3_path,
        expected_sha256=cfg.paths.expected_dataset_sha256,
        keep_sample_keys=cfg.stage1.keep_sample_keys,
        include_image_captions=cfg.stage1.include_image_captions,
    )

    # Original file is strictly untouched.
    assert hashlib.sha256(v3_path.read_bytes()).hexdigest() == before_sha
    assert v3_path.stat().st_mtime_ns == before_mtime

    assert len(ds.samples) == 3
    assert [s.sample_id for s in ds.samples] == ['conv-41', 'conv-47', 'conv-48']
    assert sum(len(s.sessions) for s in ds.samples) == 93

    for sample in ds.samples:
        # Gold / evaluation fields are completely absent.
        assert 'evolution_qa' not in sample.conversation
        assert '_inj_' not in json.dumps(sample.conversation, ensure_ascii=False)

        mapping = sample.dia_id_mapping
        o2r = mapping['original_to_runtime']
        r2o = mapping['runtime_to_original']
        assert len(o2r) == len(r2o)
        # Every original _inj_ id was captured and cleanly remapped.
        inj_originals = [orig for orig in o2r if '_inj_' in orig]
        assert len(inj_originals) > 0
        for orig in inj_originals:
            runtime_id = o2r[orig]
            assert '_inj_' not in runtime_id
            assert r2o[runtime_id] == orig

        # Sessions are chronological with timestamp_days starting at 0.0 and sequential D{N}:{1..M}.
        assert sample.sessions[0].timestamp_days == 0.0
        prev_day = -1.0
        for sess in sample.sessions:
            assert sess.timestamp_days >= prev_day
            prev_day = sess.timestamp_days
            expected_ids = [f'D{sess.session_id}:{i}' for i in range(1, len(sess.turns) + 1)]
            assert [t.dia_id for t in sess.turns] == expected_ids


# --------------------------------------------------------------------------- #
# 4. Qwen3-Embedding-0.6B dual interface & cosine distribution calibration
# --------------------------------------------------------------------------- #
def test_qwen3_embedding_dual_interface_and_official_pooling():
    fake_st = FakeSentenceTransformer(dim=1024)
    cfg = EmbeddingConfig()
    encoder = Qwen3EmbeddingEncoder(cfg, st_model=fake_st)

    mem_texts = ['Maria volunteers at the shelter.', 'John walks Max every morning.']
    mem_vecs = encoder.encode_memory(mem_texts)
    assert len(mem_vecs) == 2 and len(mem_vecs[0]) == 1024
    # encode_memory MUST NOT prepend any prefix, and MUST pass normalize_embeddings=True + left padding.
    assert fake_st.calls[0]['sentences'] == mem_texts
    assert fake_st.calls[0]['normalize_embeddings'] is True
    assert fake_st.calls[0]['padding_side'] == 'left'
    for v in mem_vecs:
        assert math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, abs_tol=1e-5)

    query_texts = ['Where does Maria volunteer?']
    q_vecs = encoder.encode_query(query_texts)
    assert len(q_vecs) == 1 and len(q_vecs[0]) == 1024
    expected_prefixed = [
        'Instruct: Given a conversational query, retrieve relevant user memory statements '
        'and event constraints\nQuery: Where does Maria volunteer?'
    ]
    assert fake_st.calls[1]['sentences'] == expected_prefixed
    assert fake_st.calls[1]['normalize_embeddings'] is True
    assert fake_st.calls[1]['padding_side'] == 'left'
    assert math.isclose(math.sqrt(sum(x * x for x in q_vecs[0])), 1.0, abs_tol=1e-5)


def test_cosine_distribution_calibration_stats():
    # Two tight intra-event pairs near [1,0,0,0] and [0,1,0,0], orthogonal across events.
    v_a1 = [1.0, 0.0, 0.0, 0.0]
    v_a2 = [math.cos(0.2), math.sin(0.2), 0.0, 0.0]
    v_b1 = [0.0, 0.0, 1.0, 0.0]
    v_b2 = [0.0, 0.0, math.cos(0.3), math.sin(0.3)]

    leaves = [
        AtomicLeaf(leaf_id='c_s1_001', sample_id='c', speaker='A', text='a1', timestamp_days=0.0,
                   session_id=1, dia_id='D1:1', embedding=v_a1, certainty_label='Factual_Action'),
        AtomicLeaf(leaf_id='c_s1_002', sample_id='c', speaker='A', text='a2', timestamp_days=0.0,
                   session_id=1, dia_id='D1:2', embedding=v_a2, certainty_label='Factual_Action'),
        AtomicLeaf(leaf_id='c_s2_001', sample_id='c', speaker='A', text='b1', timestamp_days=5.0,
                   session_id=2, dia_id='D2:1', embedding=v_b1, certainty_label='Factual_Action'),
        AtomicLeaf(leaf_id='c_s2_002', sample_id='c', speaker='A', text='b2', timestamp_days=5.0,
                   session_id=2, dia_id='D2:2', embedding=v_b2, certainty_label='Factual_Action'),
    ]
    stats = compute_cosine_distribution_stats(leaves)
    assert stats['num_leaves'] == 4
    assert stats['embedding_dim'] == 4
    assert stats['intra_event_cosine']['count'] == 2
    assert stats['inter_event_cosine']['count'] == 4
    assert stats['intra_event_cosine']['mean'] > 0.95
    assert math.isclose(stats['inter_event_cosine']['mean'], 0.0, abs_tol=1e-9)
    assert stats['intra_event_dispersion']['mean'] < 0.05

    report = format_cosine_calibration_report(stats)
    assert 'Qwen/Qwen3-Embedding-0.6B' in report
    assert 'tau_attach=0.65' in report
    assert 'theta_var=0.20' in report
    assert 'tau_ripple=0.40' in report


# --------------------------------------------------------------------------- #
# 5. Request payload, strict JSON validation, retry, concurrency, cache & resume
# --------------------------------------------------------------------------- #
def test_vllm_request_enforces_thinking_false_and_guided_json():
    samples, _ = sanitize_samples(_synthetic_raw_samples())
    sess = samples[0].sessions[0]
    cfg = DualAxisConfig()
    schema = build_extraction_json_schema(sess)
    payload = build_vllm_chat_request(cfg.llm, [{'role': 'user', 'content': 'hi'}], schema)
    assert payload['chat_template_kwargs'] == {'enable_thinking': False}
    assert payload['guided_json'] == schema
    assert 'response_format' not in payload  # avoid conflicting vLLM guided decoding fields

    # Strict validation rejects thinking tags and invalid dia_id
    with pytest.raises(ValueError, match='Thinking tags'):
        parse_and_validate_extraction('<think>hmm</think>{"statements":[]}', sess)
    with pytest.raises(ValueError, match='Unknown dia_id'):
        parse_and_validate_extraction(
            json.dumps({'statements': [{
                'dia_id': 'D1:999',
                'speaker': 'Alice',
                'text': 'bad id',
                'certainty_label': 'Factual_Action',
            }]}),
            sess,
        )


def test_stage1_cache_hit_checkpoint_resume_retry_and_invalidation(tmp_path: Path):
    raw = _synthetic_raw_samples()
    dataset_file = tmp_path / 'mini.json'
    dataset_file.write_text(json.dumps(raw), encoding='utf-8')

    cfg = DualAxisConfig().replace(
        llm={'concurrency': 2, 'max_retries': 2, 'retry_backoff_base_s': 0.0},
        paths={'dataset': dataset_file, 'expected_dataset_sha256': None, 'cache_dir': tmp_path / 'cache'},
    )

    async def _no_sleep(_: float) -> None:
        return None

    # --- Phase 1: simulate a crash on session_2 after session_1 & session_3 succeed ---
    failing_llm = MockLLMClient(
        fail_plan={
            # session_1 succeeds after 1 transient malformed JSON retry
            'session_1': ['not valid json'],
            # session_2 fails all 3 attempts (1 + max_retries=2) -> forces mid-run crash
            'session_2': [TimeoutError('t1'), TimeoutError('t2'), TimeoutError('t3')],
        },
        delay_s=0.01,
    )
    embedder_1 = MockEmbedder(dim=1024)
    prep_1 = Stage1Preprocessor(cfg, llm_client=failing_llm, embedder=embedder_1, sleep_fn=_no_sleep)

    with pytest.raises(RuntimeError, match='session_2'):
        asyncio.run(prep_1.run_dataset())

    # Concurrency was capped by asyncio.Semaphore(2)
    assert failing_llm.max_concurrency <= 2
    # session_1 and session_3 were persisted before session_2 raised
    assert prep_1.cache.count_cached_sessions() == 2
    prep_1.cache.close()

    # --- Phase 2: resume from checkpoint -> only session_2 calls LLM & Embedder ---
    resume_llm = MockLLMClient(delay_s=0.0)
    embedder_2 = MockEmbedder(dim=1024)
    prep_2 = Stage1Preprocessor(cfg, llm_client=resume_llm, embedder=embedder_2, sleep_fn=_no_sleep)

    jsonl_out = tmp_path / 'stage1_leaves.jsonl'
    report_2 = asyncio.run(prep_2.run_dataset(export_jsonl_path=jsonl_out))

    assert report_2.total_sessions == 3
    assert report_2.cache_hits == 2
    assert report_2.cache_misses == 1
    assert resume_llm.call_count == 1
    assert resume_llm.seen_sessions == ['session_2']
    assert len(embedder_2.memory_calls) == 1
    assert len(embedder_2.query_calls) == 0  # Stage 1 MUST use encode_memory, never encode_query

    # Verify every cached leaf has unit L2 norm (1024-d), valid certainty_score, and no _inj_
    all_leaves = [leaf for r in report_2.session_results for leaf in r.leaves]
    assert len(all_leaves) == 5
    for leaf in all_leaves:
        assert '_inj_' not in leaf.dia_id
        assert len(leaf.embedding) == 1024
        norm = math.sqrt(sum(x * x for x in leaf.embedding))
        assert math.isclose(norm, 1.0, abs_tol=1e-5)
        assert leaf.certainty_score == MODALITY_SCORES[leaf.certainty_label]

    # Verify JSONL export round-trips cleanly
    exported = [AtomicLeaf.model_validate_json(line) for line in jsonl_out.read_text().splitlines()]
    assert exported == all_leaves

    # --- Phase 3: repeat full run -> 100% cache hit, zero LLM & Embedding calls ---
    repeat_llm = MockLLMClient()
    embedder_3 = MockEmbedder(dim=1024)
    prep_3 = Stage1Preprocessor(cfg, llm_client=repeat_llm, embedder=embedder_3, sleep_fn=_no_sleep)
    report_3 = asyncio.run(prep_3.run_dataset())
    assert report_3.cache_hits == 3
    assert report_3.cache_misses == 0
    assert repeat_llm.call_count == 0
    assert len(embedder_3.memory_calls) == 0
    assert [l for r in report_3.session_results for l in r.leaves] == all_leaves

    # --- Phase 4: edit 1 turn in session_1 -> content_hash invalidates ONLY session_1 ---
    raw_modified = _synthetic_raw_samples()
    raw_modified[0]['conversation']['session_1'][0]['text'] = 'I walk my dog Max every evening now.'
    dataset_file.write_text(json.dumps(raw_modified), encoding='utf-8')

    inv_llm = MockLLMClient()
    embedder_4 = MockEmbedder(dim=1024)
    prep_4 = Stage1Preprocessor(cfg, llm_client=inv_llm, embedder=embedder_4, sleep_fn=_no_sleep)
    report_4 = asyncio.run(prep_4.run_dataset())
    assert report_4.cache_hits == 2
    assert report_4.cache_misses == 1
    assert inv_llm.seen_sessions == ['session_1']
    assert len(embedder_4.memory_calls) == 1

    # Verify content hash differs only for session_1
    ds_orig = load_and_sanitize_dataset(dataset_file)
    h1_new = compute_session_content_hash(ds_orig.samples[0].sessions[0], cfg)
    assert h1_new != report_2.session_results[0].content_hash
    assert report_4.session_results[1].content_hash == report_2.session_results[1].content_hash
    assert report_4.session_results[2].content_hash == report_2.session_results[2].content_hash

    # Verify export_jsonl(keys=None) deduplicates to only the latest revision per (sample_id, session_id)
    dedup_jsonl = tmp_path / 'dedup.jsonl'
    exported_count = prep_4.cache.export_jsonl(dedup_jsonl)
    assert exported_count == 5

    # Verify build_minidev_event_group_fn maps v3 case evidence turns across sessions
    v3_cfg = DualAxisConfig()
    v3_ds = load_and_sanitize_dataset(v3_cfg.paths.dataset, expected_sha256=v3_cfg.paths.expected_dataset_sha256)
    group_fn = build_minidev_event_group_fn(v3_cfg.paths.dataset, v3_ds.dia_id_mappings)
    rt_d13_18 = v3_ds.dia_id_mappings['conv-41']['original_to_runtime']['D13:18']
    rt_d29_inj = v3_ds.dia_id_mappings['conv-41']['original_to_runtime']['D29:19_inj_1']
    leaf_b = AtomicLeaf(
        leaf_id='conv-41_s13_001', sample_id='conv-41', speaker='Maria', text='baseline',
        timestamp_days=80.0, session_id=13, dia_id=rt_d13_18, embedding=_unit_vec(1, 8),
        certainty_label='Factual_Action',
    )
    leaf_t = AtomicLeaf(
        leaf_id='conv-41_s29_001', sample_id='conv-41', speaker='Maria', text='trigger',
        timestamp_days=190.0, session_id=29, dia_id=rt_d29_inj, embedding=_unit_vec(2, 8),
        certainty_label='Factual_Action',
    )
    assert group_fn(leaf_b) == group_fn(leaf_t) == 'conv-41_causal_shift_01'

    prep_2.cache.close()
    prep_3.cache.close()
    prep_4.cache.close()
