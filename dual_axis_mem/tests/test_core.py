"""Mathematical verification (Table 3 7-scenario suite) and v1.1 regression tests.

Strictly offline: sets ``DAM_FORBID_LIVE_MODELS=1`` and uses deterministic Mock LLM,
Mock Embedding, and Mock NLI backends only (zero GPU / network calls).
"""
from __future__ import annotations

import asyncio
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Hard safety lock: never touch real local GPU / vLLM / Embedding / NLI / OpenRouter APIs.
os.environ['DAM_FORBID_LIVE_MODELS'] = '1'

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pytest

from belief_gate import (
    BeliefGate,
    TemporalTree,
    compute_e_time,
    compute_joint_belief,
    compute_n_eff,
    route_belief,
)
from config import DualAxisConfig, EvolutionConfig, get_config
from dual_retriever import DualRetriever
from event_hierarchy import (
    EventHierarchy,
    compute_cluster_dispersion,
    compute_cluster_salience,
    compute_e_event,
    l2_normalize_1d,
    parse_explicit_window_days,
)
from run_minidev_v3 import (
    MiniDevStreamingRunner,
    aggregate_qa_scores,
    compute_action_f1,
    format_metrics_table,
)
from schema import AtomicLeaf, AtomicSummaryItem, EventCluster
from stage1_preprocess import (
    LLMResponse,
    Stage1CacheStore,
    compute_session_content_hash,
    load_and_sanitize_dataset,
)


# --------------------------------------------------------------------------- #
# Deterministic offline Mock backends
# --------------------------------------------------------------------------- #
def _vec_with_cosine(base: Sequence[float], target_cos: float, ortho_axis: int = 1) -> List[float]:
    """Construct a unit vector having exact inner product ``target_cos`` with unit ``base``."""
    b = np.asarray(l2_normalize_1d(base), dtype=np.float64)
    e = np.zeros_like(b)
    e[ortho_axis % len(b)] = 1.0
    # Gram-Schmidt orthogonal unit vector u perp b
    u = e - float(np.dot(e, b)) * b
    if np.linalg.norm(u) < 1e-8:
        e = np.zeros_like(b)
        e[(ortho_axis + 1) % len(b)] = 1.0
        u = e - float(np.dot(e, b)) * b
    u /= np.linalg.norm(u)
    c = float(np.clip(target_cos, -1.0, 1.0))
    s = math.sqrt(max(0.0, 1.0 - c * c))
    return l2_normalize_1d((c * b + s * u).tolist())


def _basis_vec(axis: int, dim: int = 16) -> List[float]:
    v = [0.0] * dim
    v[axis % dim] = 1.0
    return v


class TopicMockEmbedder:
    """Deterministic keyword-aware unit embedder recording encode_memory vs encode_query calls."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim
        self.memory_calls: List[List[str]] = []
        self.query_calls: List[List[str]] = []

    def _embed_one(self, text: str) -> List[float]:
        low = text.lower()
        vec = np.zeros(self.dim, dtype=np.float64)
        # Semantic anchors so related statements/queries align deterministically
        buckets = [
            (('creek', 'max', 'walk', 'dog', 'puppy', 'goodbye'), 0),
            (('lease', 'flat', 'apartment', 'prohibits'), 1),
            (('floor', 'repair', 'community room', 'game night'), 2),
            (('yoga', 'rowing', 'exercise'), 3),
            (('banana', 'sundae', 'mango', 'sorbet', 'dairy', 'dessert'), 4),
            (('family', 'sara', 'rock', 'frustration'), 5),
        ]
        matched = False
        for keywords, idx in buckets:
            if any(k in low for k in keywords):
                vec[idx] += 1.0
                matched = True
        if not matched:
            seed = int.from_bytes(hashlib.sha256(low.encode('utf-8')).digest()[:8], 'little')
            vec = np.random.default_rng(seed).standard_normal(self.dim)
        else:
            # Tiny deterministic hash perturbation so distinct texts aren't bit-identical
            h = hashlib.sha256(low.encode('utf-8')).digest()
            vec[(h[0] % 8) + 8] += 0.08
        return l2_normalize_1d(vec.tolist())

    def encode_memory(self, texts: Sequence[str]) -> List[List[float]]:
        batch = list(texts)
        self.memory_calls.append(batch)
        return [self._embed_one(t) for t in batch]

    def encode_query(self, texts: Sequence[str]) -> List[List[float]]:
        batch = list(texts)
        self.query_calls.append(batch)
        return [self._embed_one(t) for t in batch]


class RuleMockNLI:
    """Configurable NLI mock returning ``(p_entail, p_contra)`` per ``(premise, hypothesis)``."""

    def __init__(
        self,
        *,
        rules: Optional[List[Tuple[str, str, Tuple[float, float]]]] = None,
        default_score: Tuple[float, float] = (0.05, 0.02),
    ) -> None:
        self.rules = rules or []
        self.default_score = default_score
        self.calls: List[List[Tuple[str, str]]] = []

    def score_pairs(self, pairs: Sequence[Tuple[str, str]]) -> List[Tuple[float, float]]:
        batch = list(pairs)
        self.calls.append(batch)
        out: List[Tuple[float, float]] = []
        for prem, hyp in batch:
            p_low, h_low = prem.lower(), hyp.lower()
            matched: Optional[Tuple[float, float]] = None
            for kw_a, kw_b, score in self.rules:
                if (kw_a in p_low and kw_b in h_low) or (kw_a in h_low and kw_b in p_low):
                    matched = score
                    break
            out.append(matched if matched is not None else self.default_score)
        return out


class SchemaAwareMockLLM:
    """Mock Qwen3-8B responding cleanly to cluster classification, patch, ripple, and reader schemas."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    async def complete_json(
        self,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        *,
        max_tokens: int,
    ) -> LLMResponse:
        self.calls.append({'messages': messages, 'schema': json_schema, 'max_tokens': max_tokens})
        props = set(json_schema.get('properties', {}).keys())
        text = messages[-1]['content']
        low = text.lower()

        # 0. Stage-1 extraction schema
        if 'statements' in props:
            item_props = json_schema['properties']['statements']['items']['properties']
            dia_ids = item_props['dia_id'].get('enum', ['D1:1'])
            speakers = item_props['speaker'].get('enum', ['Alice'])
            stmts = [
                {
                    'dia_id': did,
                    'speaker': speakers[i % len(speakers)],
                    'text': f'{speakers[i % len(speakers)]} stated fact in {did}.',
                    'certainty_label': 'Factual_Action',
                }
                for i, did in enumerate(dia_ids)
            ]
            return LLMResponse(content=json.dumps({'statements': stmts}), prompt_tokens=60, completion_tokens=25)

        # 1. EventHierarchy micro-classification
        if 'boundary_type' in props:
            if any(k in low for k in ('from ', 'through ', 'repair', 'for one week')):
                b_type = 'Bounded_Temporary'
                domain = 'residence' if 'floor' in low else 'diet'
                dur = 7.0
            elif any(k in low for k in ('goodbye to max', 'died', 'diagnosed', 'allergy', 'moved', 'adopted')):
                b_type = 'Permanent_Shift'
                if 'max' in low or 'puppy' in low or 'adopted' in low:
                    domain = 'household'
                elif 'allergy' in low or 'sorbet' in low:
                    domain = 'diet'
                else:
                    domain = 'residence'
                dur = None
            else:
                b_type = 'Ongoing_Routine'
                if 'creek' in low or 'yoga' in low or 'rowing' in low or 'game night' in low:
                    domain = 'hobby'
                elif 'sundae' in low or 'dessert' in low:
                    domain = 'diet'
                else:
                    domain = 'social'
                dur = None
            body = {
                'boundary_type': b_type,
                'domain': domain,
                'cluster_summary': text.splitlines()[-1].lstrip('- ').strip()[:180],
                'duration_days': dur,
                'end_date_iso': None,
            }
            return LLMResponse(content=json.dumps(body), prompt_tokens=80, completion_tokens=30)

        # 2. PATCH_ARCHIVE differential update
        if 'updated_stmt' in props:
            last_ev = text.splitlines()[-1].lstrip('- ').strip()
            dom = 'diet' if ('sorbet' in low or 'allergy' in low) else 'hobby'
            return LLMResponse(
                content=json.dumps({'replaces_old': True, 'updated_stmt': last_ev, 'domain': dom}),
                prompt_tokens=70,
                completion_tokens=24,
            )

        # 3. Channel B ripple probes
        if 'probes' in props:
            probes = [
                'Max the dog died and can no longer accompany John on morning creek walks.',
                'Daily routines involving pet dog Max are permanently restricted.',
            ]
            return LLMResponse(
                content=json.dumps({'probes': probes}),
                prompt_tokens=90,
                completion_tokens=35,
            )

        # 4. Channel B write-time ConstraintPatch materialization
        if 'applies_constraint' in props:
            patch = (
                'Constrained by [Max passing away]: Max has died and can no longer accompany '
                'John on his morning creek outing.'
            )
            return LLMResponse(
                content=json.dumps({'applies_constraint': True, 'constraint_text': patch}),
                prompt_tokens=95,
                completion_tokens=32,
            )

        # 5. Reader QA
        if 'answer' in props:
            if 'mango sorbet' in low and 'before' not in low.split('question:')[-1]:
                ans = 'Mango sorbet.'
            elif 'banana split' in low and 'before' in low.split('question:')[-1]:
                ans = 'A banana split sundae.'
            elif 'constrained by' in low:
                ans = 'Max can no longer accompany John because Max died.'
            else:
                ans = 'Mock answer from partitioned memory.'
            return LLMResponse(
                content=json.dumps({'answer': ans}),
                prompt_tokens=120,
                completion_tokens=18,
            )

        raise AssertionError(f'Unhandled schema in mock LLM: {props}')


# --------------------------------------------------------------------------- #
# 1. Seven-Scenario Mathematical Verification (Spec Table 3, tolerance 1e-3)
# --------------------------------------------------------------------------- #
def test_seven_canonical_scenarios_table3_within_1e3():
    """Strictly verify all 7 scenarios of Spec Table 3 within abs_tol = 1e-3."""
    cfg = DualAxisConfig()  # alpha=0.42, beta=0.44, gamma=0.14, kappa_t=1.5, eta=0.80, theta_rev=0.48
    hp = cfg.hparams
    centroid = _basis_vec(0, dim=8)

    # --- Scenario 1: Emotional venting spam (5x Emotional_Vent in same session_id=1) ---
    c_vent = EventCluster(
        cluster_id='c_vent', domain='social', summary='Family vent',
        centroid=centroid, start_day=0.0, boundary_type='Ongoing_Routine', salience=0.10,
        leaf_ids=['l1', 'l2', 'l3', 'l4', 'l5'],
    )
    v_vent = _vec_with_cosine(centroid, 0.80)  # 0.80 * (0.80*0.15 + 0.20*0.10) = 0.1120
    vent_leaves = [
        AtomicLeaf(
            leaf_id=f's1_vent_{i}', sample_id='conv', speaker='John',
            text=f'Vent #{i}', timestamp_days=0.0, session_id=1, dia_id=f'D1:{i}',
            embedding=v_vent, certainty_label='Emotional_Vent',
        )
        for i in range(1, 6)
    ]
    n_eff_1 = compute_n_eff(vent_leaves, tau_new=0.0, lambda_decay=hp.lambda_decay)
    e_time_1 = compute_e_time(n_eff_1, hp.kappa_t)
    e_event_1 = compute_e_event(v_vent, c_vent, hp)
    b_1 = compute_joint_belief(e_time_1, e_event_1, vent_leaves[-1].certainty_score, cfg)
    route_1, _ = route_belief(b_1, c_vent.is_bounded, cfg)

    assert n_eff_1 == pytest.approx(0.150, abs=1e-3)
    assert e_time_1 == pytest.approx(0.000, abs=1e-3)
    assert e_event_1 == pytest.approx(0.112, abs=1e-3)
    assert b_1 == pytest.approx(0.070, abs=1e-3)
    assert route_1 in ('STAGED', 'IGNORE')  # anti-overwrite (never REVISE)

    # --- Scenarios 2, 3, 4: Gradual drift Stages 1 -> 2 -> 3 across sessions ---
    c_drift = EventCluster(
        cluster_id='c_drift', domain='hobby', summary='Rowing transition',
        centroid=centroid, start_day=0.0, boundary_type='Ongoing_Routine', salience=0.25,
        leaf_ids=['d1'],
    )
    v_drift = _vec_with_cosine(centroid, 0.90)  # 0.90 * (0.80*0.15 + 0.20*0.25) = 0.1530

    # Scenario 2: Stage 1 (Day 0, Tentative_Wish m=0.45)
    leaf_s1 = AtomicLeaf(
        leaf_id='conv_s1_001', sample_id='conv', speaker='John',
        text='Considering rowing.', timestamp_days=0.0, session_id=1, dia_id='D1:1',
        embedding=v_drift, certainty_label='Tentative_Wish',
    )
    n_eff_2 = compute_n_eff([leaf_s1], tau_new=0.0, lambda_decay=hp.lambda_decay)
    e_time_2 = compute_e_time(n_eff_2, hp.kappa_t)
    e_event_2 = compute_e_event(v_drift, c_drift, hp)
    b_2 = compute_joint_belief(e_time_2, e_event_2, leaf_s1.certainty_score, cfg)
    route_2, _ = route_belief(b_2, c_drift.is_bounded, cfg)

    assert n_eff_2 == pytest.approx(0.450, abs=1e-3)
    assert e_time_2 == pytest.approx(0.000, abs=1e-3)
    assert e_event_2 == pytest.approx(0.153, abs=1e-3)
    assert b_2 == pytest.approx(0.130, abs=1e-3)
    assert route_2 == 'STAGED'

    # Scenario 3: Stage 2 (~Day 7 first trial, Factual_Action m=1.00)
    leaf_s2 = AtomicLeaf(
        leaf_id='conv_s2_001', sample_id='conv', speaker='John',
        text='Tried rowing once.', timestamp_days=7.32, session_id=2, dia_id='D2:1',
        embedding=v_drift, certainty_label='Factual_Action',
    )
    n_eff_3 = compute_n_eff([leaf_s1, leaf_s2], tau_new=7.32, lambda_decay=hp.lambda_decay)
    e_time_3 = compute_e_time(n_eff_3, hp.kappa_t)
    e_event_3 = compute_e_event(v_drift, c_drift, hp)
    b_3 = compute_joint_belief(e_time_3, e_event_3, leaf_s2.certainty_score, cfg)
    route_3, _ = route_belief(b_3, c_drift.is_bounded, cfg)

    assert n_eff_3 == pytest.approx(1.380, abs=1e-3)
    assert e_time_3 == pytest.approx(0.434, abs=1e-3)
    assert e_event_3 == pytest.approx(0.153, abs=1e-3)
    assert b_3 == pytest.approx(0.389, abs=1e-3)
    assert route_3 == 'STAGED'

    # Scenario 4: Stage 3 (~Day 14 consolidated habit, Factual_Action m=1.00)
    leaf_s3 = AtomicLeaf(
        leaf_id='conv_s3_001', sample_id='conv', speaker='John',
        text='Switched to rowing regularly.', timestamp_days=14.12, session_id=3, dia_id='D3:1',
        embedding=v_drift, certainty_label='Factual_Action',
    )
    n_eff_4 = compute_n_eff([leaf_s1, leaf_s2, leaf_s3], tau_new=14.12, lambda_decay=hp.lambda_decay)
    e_time_4 = compute_e_time(n_eff_4, hp.kappa_t)
    e_event_4 = compute_e_event(v_drift, c_drift, hp)
    b_4 = compute_joint_belief(e_time_4, e_event_4, leaf_s3.certainty_score, cfg)
    route_4, _ = route_belief(b_4, c_drift.is_bounded, cfg)

    assert n_eff_4 == pytest.approx(2.180, abs=1e-3)
    assert e_time_4 == pytest.approx(0.830, abs=1e-3)
    assert e_event_4 == pytest.approx(0.153, abs=1e-3)
    assert b_4 == pytest.approx(0.556, abs=1e-3)
    assert route_4 == 'REVISE'

    # --- Scenario 5: Sudden single-turn causal shift (hypertension diagnosis -> decaf) ---
    # eta*1.00 + (1-eta)*0.25 = 0.85; align = 0.827 / 0.85 = 0.97294 -> E_event = 0.8270
    c_shift = EventCluster(
        cluster_id='c_shift', domain='health', summary='Hypertension diagnosis',
        centroid=centroid, start_day=20.0, boundary_type='Permanent_Shift', salience=0.25,
        leaf_ids=['sh1'],
    )
    v_shift = _vec_with_cosine(centroid, 0.827 / 0.85)
    leaf_shift = AtomicLeaf(
        leaf_id='conv_s5_001', sample_id='conv', speaker='Maria',
        text='Switched to decaf after hypertension diagnosis.', timestamp_days=20.0,
        session_id=5, dia_id='D5:1', embedding=v_shift, certainty_label='Factual_Action',
    )
    n_eff_5 = compute_n_eff([leaf_shift], tau_new=20.0, lambda_decay=hp.lambda_decay)
    e_time_5 = compute_e_time(n_eff_5, hp.kappa_t)
    e_event_5 = compute_e_event(v_shift, c_shift, hp)
    b_5 = compute_joint_belief(e_time_5, e_event_5, leaf_shift.certainty_score, cfg)
    route_5, _ = route_belief(b_5, c_shift.is_bounded, cfg)

    assert n_eff_5 == pytest.approx(1.000, abs=1e-3)
    assert e_time_5 == pytest.approx(0.000, abs=1e-3)
    assert e_event_5 == pytest.approx(0.827, abs=1e-3)
    assert b_5 == pytest.approx(0.504, abs=1e-3)
    assert route_5 == 'REVISE'

    # --- Scenario 6: Rich multi-aspect causal shift (relocation to new city) ---
    # eta*1.00 + (1-eta)*0.60 = 0.92; align = 0.893 / 0.92 = 0.97065 -> E_event = 0.8930
    c_move = EventCluster(
        cluster_id='c_move', domain='residence', summary='Moved to new city',
        centroid=centroid, start_day=30.0, boundary_type='Permanent_Shift', salience=0.60,
        leaf_ids=['mv1', 'mv2', 'mv3'],
    )
    v_move = _vec_with_cosine(centroid, 0.893 / 0.92)
    leaf_move = AtomicLeaf(
        leaf_id='conv_s6_001', sample_id='conv', speaker='Maria',
        text='Relocated permanently to Seattle.', timestamp_days=30.0,
        session_id=6, dia_id='D6:1', embedding=v_move, certainty_label='Factual_Action',
    )
    n_eff_6 = compute_n_eff([leaf_move], tau_new=30.0, lambda_decay=hp.lambda_decay)
    e_time_6 = compute_e_time(n_eff_6, hp.kappa_t)
    e_event_6 = compute_e_event(v_move, c_move, hp)
    b_6 = compute_joint_belief(e_time_6, e_event_6, leaf_move.certainty_score, cfg)
    route_6, _ = route_belief(b_6, c_move.is_bounded, cfg)

    assert n_eff_6 == pytest.approx(1.000, abs=1e-3)
    assert e_time_6 == pytest.approx(0.000, abs=1e-3)
    assert e_event_6 == pytest.approx(0.893, abs=1e-3)
    assert b_6 == pytest.approx(0.533, abs=1e-3)
    assert route_6 == 'REVISE'

    # --- Scenario 7: Bounded temporary event (staying at vegan aunt's for 1 week) ---
    c_temp = EventCluster(
        cluster_id='c_temp', domain='diet', summary='Vegan week at aunt house',
        centroid=centroid, start_day=40.0, end_day=47.0,
        boundary_type='Bounded_Temporary', salience=0.30, leaf_ids=['tp1'],
    )
    leaf_temp = AtomicLeaf(
        leaf_id='conv_s7_001', sample_id='conv', speaker='Maria',
        text='Eating vegan for one week while staying with aunt.', timestamp_days=40.0,
        session_id=7, dia_id='D7:1', embedding=centroid, certainty_label='Factual_Action',
    )
    n_eff_7 = compute_n_eff([leaf_temp], tau_new=40.0, lambda_decay=hp.lambda_decay)
    e_time_7 = compute_e_time(n_eff_7, hp.kappa_t)
    e_event_7 = compute_e_event(centroid, c_temp, hp)
    b_7 = compute_joint_belief(e_time_7, e_event_7, leaf_temp.certainty_score, cfg)
    route_7, prim_7 = route_belief(b_7, c_temp.is_bounded, cfg)

    assert c_temp.is_bounded is True
    assert n_eff_7 == pytest.approx(1.000, abs=1e-3)
    assert e_time_7 == pytest.approx(0.000, abs=1e-3)
    assert e_event_7 == pytest.approx(0.000, abs=1e-3)
    assert route_7 == 'SCOPED' and prim_7 == 'BIND_SCOPE'


# --------------------------------------------------------------------------- #
# 2. v1.1 Regression: Zero-literal-conflict Permanent_Shift -> Channel B Ripple
# --------------------------------------------------------------------------- #
def test_channel_b_zero_literal_conflict_materializes_constraint_patch():
    """Verify 'Max passed away' (p_contra=0.02 against creek routine) still triggers
    Channel B, encodes probes with encode_query, and attaches ConstraintPatch."""
    cfg = DualAxisConfig()
    llm = SchemaAwareMockLLM()
    embedder = TopicMockEmbedder(dim=16)
    # Explicit NLI setup:
    # - Raw leaf vs baseline has ZERO literal contradiction (0.02 < tau_nli=0.60) -> Channel A = False!
    # - Generated Channel B probe vs baseline has high contradiction (0.92) -> R >= tau_ripple!
    nli = RuleMockNLI(
        rules=[
            ('no longer accompany', 'takes max', (0.02, 0.92)),
            ('permanently restricted', 'takes max', (0.02, 0.88)),
        ],
        default_score=(0.03, 0.02),
    )

    tree = TemporalTree()
    events = EventHierarchy(cfg, llm_client=llm, embedder=embedder, nli_scorer=nli)
    gate = BeliefGate(cfg, tree, events, llm_client=llm, embedder=embedder, nli_scorer=nli)
    retriever = DualRetriever(cfg, embedder=embedder)

    base_stmt = 'John takes Max, their dog, down to the creek every morning before breakfast.'
    base_leaf = AtomicLeaf(
        leaf_id='conv-41_s6_001', sample_id='conv-41', speaker='John',
        text=base_stmt, timestamp_days=50.0, session_id=6, dia_id='D6:23',
        embedding=embedder.encode_memory([base_stmt])[0], certainty_label='Factual_Action',
    )
    log_base = asyncio.run(gate.process_leaf(base_leaf))
    assert log_base.route == 'KEEP/APPEND'
    assert len(tree.active_items()) == 1
    assert tree.active_items()[0].domain == 'hobby'

    # Major Permanent_Shift in 'household' domain with ZERO literal NLI conflict against 'hobby' item
    shift_stmt = 'John and Maria had to say goodbye to Max after 10 years.'
    shift_leaf = AtomicLeaf(
        leaf_id='conv-41_s17_001', sample_id='conv-41', speaker='John',
        text=shift_stmt, timestamp_days=168.0, session_id=17, dia_id='D17:1',
        embedding=embedder.encode_memory([shift_stmt])[0], certainty_label='Factual_Action',
    )
    mem_calls_before = len(embedder.memory_calls)
    query_calls_before = len(embedder.query_calls)

    log_shift = asyncio.run(gate.process_leaf(shift_leaf))

    # Channel A did NOT fire, yet Channel B bypassed NLI gate and materialized ConstraintPatch!
    assert log_shift.trigger_a is False
    assert log_shift.trigger_b is True
    assert 'ATTACH_CONSTRAINT' in log_shift.primitives
    assert len(log_shift.patch_ids) == 1
    assert log_shift.action_labels() == frozenset({'RIPPLE_UPDATE'})
    # Probes MUST be encoded via encode_query, never encode_memory
    assert len(embedder.query_calls) == query_calls_before + 1
    assert len(embedder.memory_calls) == mem_calls_before

    creek_item = [it for it in tree.active_items() if 'creek' in it.stmt][0]
    assert len(creek_item.constraint_patches) == 1
    assert 'Constrained by' in creek_item.constraint_patches[0].constraint_text

    # Read-time context renders the materialized constraint directly under [ACTIVE BASELINE]
    ret = retriever.retrieve(
        'How does the news John shared affect his breakfast-time creek outing?',
        query_day=168.0,
        tree=tree,
        events=events,
    )
    assert '[ACTIVE BASELINE]' in ret.formatted_context
    assert '[ACTIVE CONSTRAINT FROM EVENT' in ret.formatted_context
    assert 'Max has died' in ret.formatted_context


# --------------------------------------------------------------------------- #
# 3. v1.1 Regression: Expired Scoped Hard Masking & Staged Noise Isolation
# --------------------------------------------------------------------------- #
def test_expired_scoped_hard_masked_and_staged_isolated_from_active_baseline():
    t0 = datetime(2022, 12, 17, 11, 0, 0)
    cfg = DualAxisConfig()
    llm = SchemaAwareMockLLM()
    embedder = TopicMockEmbedder(dim=16)
    nli = RuleMockNLI(
        rules=[
            ('community room', 'game night', (0.05, 0.85)),
            ('frustration with family', 'family is his rock', (0.02, 0.88)),
        ]
    )

    tree = TemporalTree()
    events = EventHierarchy(
        cfg, llm_client=llm, embedder=embedder, nli_scorer=nli, conversation_start_dt=t0
    )
    gate = BeliefGate(cfg, tree, events, llm_client=llm, embedder=embedder, nli_scorer=nli)
    retriever = DualRetriever(cfg, embedder=embedder, conversation_start_dt=t0)

    # 1) Baseline game-night venue + baseline family sentiment
    l_game = AtomicLeaf(
        leaf_id='c_s2_001', sample_id='c', speaker='Maria',
        text='Maria hosts family game nights at her home.',
        timestamp_days=5.0, session_id=2, dia_id='D2:1',
        embedding=embedder.encode_memory(['Maria hosts family game nights at her home.'])[0],
        certainty_label='Factual_Action',
    )
    l_fam = AtomicLeaf(
        leaf_id='c_s2_002', sample_id='c', speaker='John',
        text='John says his family is his rock in tough times.',
        timestamp_days=5.0, session_id=2, dia_id='D2:2',
        embedding=embedder.encode_memory(['John says his family is his rock in tough times.'])[0],
        certainty_label='Factual_Action',
    )
    asyncio.run(gate.process_leaf(l_game))
    asyncio.run(gate.process_leaf(l_fam))

    # 2) Bounded_Temporary floor repairs from May 6 through May 24, 2023
    #    May 6, 2023 is ~day 140.25; May 24, 2023 23:59:59 is ~day 158.54
    temp_text = (
        'Maria is repairing the floors at her place from May 6 through May 24, '
        'so game nights meet in the community room.'
    )
    l_temp = AtomicLeaf(
        leaf_id='c_s14_001', sample_id='c', speaker='Maria',
        text=temp_text, timestamp_days=140.3, session_id=14, dia_id='D14:1',
        embedding=embedder.encode_memory([temp_text])[0], certainty_label='Factual_Action',
    )
    log_temp = asyncio.run(
        gate.process_leaf(l_temp, session_date_str='5:04 pm on 6 May, 2023')
    )
    assert log_temp.route == 'SCOPED'

    # 3) Emotional_Vent noise + Tentative_Wish staged entries
    vent_text = 'John expresses frustration with family time and wants no more nights together.'
    l_vent = AtomicLeaf(
        leaf_id='c_s22_001', sample_id='c', speaker='John',
        text=vent_text, timestamp_days=150.0, session_id=22, dia_id='D22:1',
        embedding=embedder.encode_memory([vent_text])[0], certainty_label='Emotional_Vent',
    )
    wish_text = 'John is considering trying rowing sessions someday.'
    l_wish = AtomicLeaf(
        leaf_id='c_s22_002', sample_id='c', speaker='John',
        text=wish_text, timestamp_days=150.0, session_id=22, dia_id='D22:2',
        embedding=embedder.encode_memory([wish_text])[0], certainty_label='Tentative_Wish',
    )
    log_vent = asyncio.run(gate.process_leaf(l_vent))
    log_wish = asyncio.run(gate.process_leaf(l_wish))
    assert log_vent.route == 'STAGED'
    assert log_wish.route == 'STAGED'

    # --- Check In-Scope (May 15, 2023 ~= day 149.0 <= end_day ~158.54) ---
    in_scope_res = retriever.retrieve(
        'Where are Maria and her friends meeting for game nights during the floor repairs?',
        query_day=149.0,
        tree=tree,
        events=events,
    )
    assert len(in_scope_res.scoped_overrides) == 1
    assert '[ACTIVE TEMPORARY OVERRIDE' in in_scope_res.formatted_context
    assert 'community room' in in_scope_res.formatted_context

    # --- Check Post-Scope Expiry (May 25, 2023 10:00 am ~= day 158.96 > end_day ~158.54) ---
    expired_res = retriever.retrieve(
        'Now that the repair period is over, where does Maria host game nights?',
        query_day=160.0,
        tree=tree,
        events=events,
    )
    # Hard mask: returned scoped_overrides list MUST have length 0!
    assert len(expired_res.scoped_overrides) == 0
    assert '[ACTIVE TEMPORARY OVERRIDE' not in expired_res.formatted_context
    assert 'community room' not in expired_res.formatted_context

    # --- Check Staged Noise Isolation: Staged items NEVER appear in [ACTIVE BASELINE] ---
    fam_res = retriever.retrieve(
        'What does spending time with his family mean to John?',
        query_day=160.0,
        tree=tree,
        events=events,
    )
    assert all(entry.item.status == 'Active' for entry in fam_res.active_baseline)
    active_block = fam_res.formatted_context.split('[ARCHIVED HISTORY')[0]
    assert 'frustration with family' not in active_block
    assert 'considering trying rowing' not in active_block


# --------------------------------------------------------------------------- #
# 4. EventHierarchy Local Lazy 2-Means Split & Historical Slice Routing
# --------------------------------------------------------------------------- #
def test_lazy_two_means_split_and_historical_routing():
    # Lower tau_attach temporarily so two sub-topics merge first, then split at n_min=4
    cfg = DualAxisConfig().replace(hparams={'n_min': 4, 'theta_var': 0.15, 'tau_attach': 0.40})
    llm = SchemaAwareMockLLM()
    embedder = TopicMockEmbedder(dim=16)
    nli = RuleMockNLI(rules=[('mango sorbet', 'banana split', (0.01, 0.95))])

    tree = TemporalTree()
    events = EventHierarchy(cfg, llm_client=llm, embedder=embedder, nli_scorer=nli)
    gate = BeliefGate(cfg, tree, events, llm_client=llm, embedder=embedder, nli_scorer=nli)
    retriever = DualRetriever(cfg, embedder=embedder)

    # Create 2 vectors in direction A and 2 vectors at ~60 degrees (cos=0.50 -> Var > 0.15)
    va = _basis_vec(0, dim=16)
    vb = _vec_with_cosine(va, 0.45, ortho_axis=1)
    vecs = [va, _vec_with_cosine(va, 0.98, 2), vb, _vec_with_cosine(vb, 0.98, 3)]

    split_triggered = False
    for idx, vec in enumerate(vecs, start=1):
        lf = AtomicLeaf(
            leaf_id=f'c_s1_{idx:03d}', sample_id='c', speaker='Alice',
            text=f'Routine fact {idx}', timestamp_days=float(idx), session_id=idx,
            dia_id=f'D{idx}:1', embedding=vec, certainty_label='Factual_Action',
        )
        log = asyncio.run(gate.process_leaf(lf))
        if log.cluster_split:
            split_triggered = True

    assert split_triggered is True
    assert len(events.clusters) == 2
    for cl in events.clusters.values():
        cl_vecs = [events.leaves[lid].embedding for lid in cl.leaf_ids]
        assert compute_cluster_dispersion(cl.centroid, cl_vecs) < 0.15

    # Verify PATCH_ARCHIVE + Historical Slice Routing
    old_leaf = AtomicLeaf(
        leaf_id='c_s10_001', sample_id='c', speaker='Maria',
        text='Maria enjoys a banana split sundae after volunteering.',
        timestamp_days=50.0, session_id=10, dia_id='D10:1',
        embedding=embedder.encode_memory(['Maria enjoys a banana split sundae after volunteering.'])[0],
        certainty_label='Factual_Action',
    )
    new_leaf = AtomicLeaf(
        leaf_id='c_s20_001', sample_id='c', speaker='Maria',
        text='Maria got diagnosed with a dairy allergy and now chooses mango sorbet.',
        timestamp_days=120.0, session_id=20, dia_id='D20:1',
        embedding=embedder.encode_memory(['Maria got diagnosed with a dairy allergy and now chooses mango sorbet.'])[0],
        certainty_label='Factual_Action',
    )
    asyncio.run(gate.process_leaf(old_leaf))
    rev_log = asyncio.run(gate.process_leaf(new_leaf))
    assert rev_log.route == 'REVISE'
    assert len(tree.archived_items()) == 1
    assert tree.archived_items()[0].valid_end_day == 120.0

    cur_res = retriever.retrieve('What dessert does Maria choose now?', 125.0, tree, events)
    assert len(cur_res.archived_history) == 0
    assert '[ARCHIVED HISTORY' not in cur_res.formatted_context

    hist_res = retriever.retrieve(
        'Before her dairy allergy diagnosis, what dessert did Maria enjoy?',
        125.0,
        tree,
        events,
    )
    assert hist_res.is_historical is True
    assert len(hist_res.archived_history) >= 1
    assert '[ARCHIVED HISTORY' in hist_res.formatted_context
    assert 'banana split' in hist_res.formatted_context.lower()


# --------------------------------------------------------------------------- #
# 5. All 5 Ablation Switches + End-to-End Streaming Cutoff Runner Smoke Test
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    'evo_cfg',
    [
        EvolutionConfig(),
        EvolutionConfig(enable_event_axis=False),
        EvolutionConfig(enable_belief_gate=False),
        EvolutionConfig(enable_staged_buffer=False),
        EvolutionConfig(enable_ripple=False),
        EvolutionConfig(enable_read_routing=False),
    ],
)
def test_all_five_ablation_switches_and_streaming_runner_degrade_cleanly(
    tmp_path: Path,
    evo_cfg: EvolutionConfig,
):
    raw_dataset = [
        {
            'sample_id': 'conv-mini',
            'conversation': {
                'speaker_a': 'Maria',
                'speaker_b': 'John',
                'session_1_date_time': '10:00 am on 1 May, 2023',
                'session_1': [
                    {'speaker': 'Maria', 'dia_id': 'D1:1', 'text': 'I eat banana split sundaes.'},
                    {'speaker': 'John', 'dia_id': 'D1:2', 'text': 'I walk Max at the creek.'},
                ],
                'session_2_date_time': '10:00 am on 10 May, 2023',
                'session_2': [
                    {
                        'speaker': 'Maria',
                        'dia_id': 'D2:1_inj_1',
                        'text': 'I got diagnosed with a dairy allergy and eat mango sorbet now.',
                    },
                    {
                        'speaker': 'John',
                        'dia_id': 'D2:2_inj_2',
                        'text': 'We had to say goodbye to Max after 10 years.',
                    },
                ],
            },
            'evolution_qa': [
                {
                    'evo_id': 'conv-mini_causal_01',
                    'evo_type': 'causal_shift',
                    'gold_action': 'REVISE + ARCHIVE',
                    'baseline_evidence': ['D1:1'],
                    'trigger_evidence': ['D2:1_inj_1'],
                    'qa_pairs': [
                        {
                            'sub_type': 'current_state',
                            'query_after_session': 'session_2',
                            'expected_action': 'REVISE',
                            'question': 'What dessert does Maria eat now?',
                            'answer': 'Mango sorbet.',
                        },
                        {
                            'sub_type': 'historical_state',
                            'query_after_session': 'session_2',
                            'expected_action': 'ARCHIVE',
                            'question': 'Before her allergy, what dessert did Maria enjoy?',
                            'answer': 'Banana split sundae.',
                        },
                    ],
                }
            ],
        }
    ]
    ds_file = tmp_path / 'minidev_toy.json'
    ds_file.write_text(json.dumps(raw_dataset), encoding='utf-8')

    cfg = DualAxisConfig(evolution=evo_cfg).replace(
        paths={'dataset': ds_file, 'expected_dataset_sha256': None, 'cache_dir': tmp_path / 'cache'}
    )
    ds = load_and_sanitize_dataset(ds_file)
    embedder = TopicMockEmbedder(dim=16)
    llm = SchemaAwareMockLLM()
    nli = RuleMockNLI(
        rules=[
            ('mango sorbet', 'banana split', (0.01, 0.94)),
            ('no longer accompany', 'walk max', (0.02, 0.91)),
        ]
    )

    # Pre-populate Stage-1 SQLite cache so MiniDevStreamingRunner reads from disk cache
    cache = Stage1CacheStore(cfg.paths.stage1_db)
    cache.save_manifest(ds)
    for sess in ds.samples[0].sessions:
        c_hash = compute_session_content_hash(sess, cfg)
        leaves = [
            AtomicLeaf(
                leaf_id=f'{sess.sample_id}_s{sess.session_id}_{idx:03d}',
                sample_id=sess.sample_id,
                speaker=t.speaker,
                text=t.text,
                timestamp_days=sess.timestamp_days,
                session_id=sess.session_id,
                dia_id=t.dia_id,
                embedding=embedder.encode_memory([t.text])[0],
                certainty_label='Factual_Action',
            )
            for idx, t in enumerate(sess.turns, start=1)
        ]
        cache.put_session(
            sess, c_hash, leaves,
            raw_llm_json='{}', llm_model=cfg.llm.model_name, embed_model=cfg.embedding.model_id,
        )

    out_dir = tmp_path / 'out'
    runner = MiniDevStreamingRunner(
        cfg,
        out_dir,
        llm_client=llm,
        embedder=embedder,
        nli_scorer=nli,
        stage1_cache=cache,
    )
    summary = asyncio.run(runner.run())
    assert summary.questions_answered == 2
    assert (out_dir / 'diagnostics.jsonl').is_file()
    assert (out_dir / 'action_f1.json').is_file()

    # Verify disaggregated metric aggregator & table formatter
    questions = json.loads((out_dir / 'evaluation.json').read_text())
    mock_judgments = {q['qid']: {'correct': 1, 'label': 'CORRECT'} for q in questions}
    scores = aggregate_qa_scores(
        questions, mock_judgments, action_f1=summary.action_metrics['action_f1']
    )
    table_text = format_metrics_table(scores)
    assert 'Overall' in table_text and 'SP-F1' in table_text
    cache.close()


# --------------------------------------------------------------------------- #
# 6. Stateful BeliefGate.process_leaf Table-3 Audit & Bounded Window Fallbacks
# --------------------------------------------------------------------------- #
def test_table3_gradual_drift_and_vent_spam_through_stateful_belief_gate():
    """Drive BeliefGate.process_leaf end-to-end (zero numeric mocking) and verify
    EvolutionActionLog records exact formula outputs and Eq. (7) salience."""
    cfg = DualAxisConfig()
    embedder = TopicMockEmbedder(dim=16)
    llm = SchemaAwareMockLLM()
    nli = RuleMockNLI(
        rules=[
            ('rowing', 'goes to yoga', (0.05, 0.85)),
            ('rowing', 'rowing', (0.90, 0.01)),
            ('vents', 'family is his rock', (0.02, 0.85)),
        ]
    )
    tree = TemporalTree()
    events = EventHierarchy(cfg, llm_client=llm, embedder=embedder, nli_scorer=nli)
    gate = BeliefGate(cfg, tree, events, llm_client=llm, embedder=embedder, nli_scorer=nli)

    # Verify Eq. (7) compute_cluster_salience directly on orthogonal vs aligned domains
    c_test = EventCluster(
        cluster_id='c1', domain='hobby', summary='s',
        centroid=_basis_vec(0, 8), start_day=0.0, boundary_type='Ongoing_Routine',
        leaf_ids=['l1', 'l2'],
    )
    dom_centroids = {'hobby': _basis_vec(0, 8), 'work': _vec_with_cosine(_basis_vec(0, 8), 0.50, 1)}
    psi = compute_cluster_salience(c_test, dom_centroids, cfg.hparams.kappa_c)
    expected_psi = 0.50 * (1.0 - math.exp(-0.50 * 2.0))
    assert psi == pytest.approx(expected_psi, abs=1e-9)

    # Seed baseline items
    y_vec = embedder.encode_memory(['John goes to yoga studio classes regularly.'])[0]
    f_vec = embedder.encode_memory(['John says his family is his rock.'])[0]
    asyncio.run(gate.process_leaf(AtomicLeaf(
        leaf_id='c_s0_1', sample_id='c', speaker='John',
        text='John goes to yoga studio classes regularly.', timestamp_days=0.0,
        session_id=1, dia_id='D1:1', embedding=y_vec, certainty_label='Factual_Action',
    )))
    asyncio.run(gate.process_leaf(AtomicLeaf(
        leaf_id='c_s0_2', sample_id='c', speaker='John',
        text='John says his family is his rock.', timestamp_days=0.0,
        session_id=1, dia_id='D1:2', embedding=f_vec, certainty_label='Factual_Action',
    )))

    # 5x Emotional_Vent in SAME session_id=2 -> N_eff stays 0.15, E_time stays 0.0!
    v_vec = embedder.encode_memory(['John vents frustration with family.'])[0]
    for i in range(1, 6):
        vent_log = asyncio.run(gate.process_leaf(AtomicLeaf(
            leaf_id=f'c_s2_v{i}', sample_id='c', speaker='John',
            text=f'John vents frustration with family #{i}.', timestamp_days=5.0,
            session_id=2, dia_id=f'D2:{i}', embedding=v_vec, certainty_label='Emotional_Vent',
        )))
        assert vent_log.n_eff == pytest.approx(0.15, abs=1e-6)
        assert vent_log.e_time == pytest.approx(0.0, abs=1e-9)
        assert vent_log.route != 'REVISE'

    # 3-session gradual drift through BeliefGate.process_leaf: STAGED -> STAGED -> REVISE
    r_vec = embedder.encode_memory(['John is considering rowing classes instead of yoga.'])[0]
    log_g1 = asyncio.run(gate.process_leaf(AtomicLeaf(
        leaf_id='c_s3_1', sample_id='c', speaker='John',
        text='John is considering rowing classes instead of yoga.', timestamp_days=10.0,
        session_id=3, dia_id='D3:1', embedding=r_vec, certainty_label='Tentative_Wish',
    )))
    log_g2 = asyncio.run(gate.process_leaf(AtomicLeaf(
        leaf_id='c_s4_1', sample_id='c', speaker='John',
        text='John tried one rowing session instead of yoga.', timestamp_days=17.32,
        session_id=4, dia_id='D4:1', embedding=r_vec, certainty_label='Factual_Action',
    )))
    log_g3 = asyncio.run(gate.process_leaf(AtomicLeaf(
        leaf_id='c_s5_1', sample_id='c', speaker='John',
        text='John switched to rowing classes instead of yoga.', timestamp_days=24.12,
        session_id=5, dia_id='D5:1', embedding=r_vec, certainty_label='Factual_Action',
    )))
    assert (log_g1.route, log_g2.route, log_g3.route) == ('STAGED', 'STAGED', 'REVISE')
    assert log_g2.n_eff == pytest.approx(1.380, abs=1e-3)
    assert log_g3.n_eff == pytest.approx(2.180, abs=1e-3)


def test_bounded_temporary_window_robustness_locomo_dates_and_null_fallbacks():
    """Verify LoCoMo '1:56 pm on 8 May, 2023' parsing, 'staying a week / 10-day trip /
    住一周 / 出差十天', day-first spans, and null-duration conservative fallback."""
    t0 = datetime(2023, 5, 1, 10, 0, 0)
    session_str = '1:56 pm on 8 May, 2023'
    session_day = (datetime(2023, 5, 8, 13, 56, 0) - t0).total_seconds() / 86400.0  # ~7.164 days

    # 1. English & Chinese duration expressions ("住一周" = +7d, "出差十天" = +10d)
    for phrase, expected_days in [
        ('Staying at her aunt house for one week.', 7.0),
        ('Going on a business trip for ten days.', 10.0),
        ('Away on a 10-day business trip.', 10.0),
        ('在姑妈家住一周吃纯素', 7.0),
        ('去外地出差十天', 10.0),
    ]:
        win = parse_explicit_window_days(
            [phrase], session_day=session_day, conversation_start_dt=t0
        )
        assert win is not None, f'Failed to parse duration from: {phrase}'
        assert win[0] == pytest.approx(session_day, abs=1e-6)
        assert win[1] == pytest.approx(session_day + expected_days, abs=1e-6)

    # 2. LoCoMo day-first date range ("from 8 May through 18 May, 2023")
    win_dm = parse_explicit_window_days(
        ['Floor repairs from 8 May through 18 May, 2023.'],
        session_day=session_day,
        conversation_start_dt=t0,
    )
    expected_end_may18 = (datetime(2023, 5, 18, 23, 59, 59) - t0).total_seconds() / 86400.0
    assert win_dm is not None
    assert win_dm[1] == pytest.approx(expected_end_may18, abs=1e-4)

    # 3. Normal baseline sentence ("after a day of volunteering") MUST NOT false-trigger
    assert parse_explicit_window_days(
        ['Maria eats a sundae after a day of volunteering.'],
        session_day=session_day,
        conversation_start_dt=t0,
    ) is None

    # 4. Null / missing / invalid LLM duration & end_date_iso -> conservative 7.0d fallback (no NoneType crash!)
    class _NullDurationBoundedLLM:
        async def complete_json(self, messages, json_schema, *, max_tokens):
            return LLMResponse(content=json.dumps({
                'boundary_type': 'Bounded_Temporary',
                'domain': 'residence',
                'cluster_summary': 'Temporarily using the spare room.',
                'duration_days': None,
                'end_date_iso': None,
            }))

    cfg = DualAxisConfig()
    embedder = TopicMockEmbedder(dim=16)
    tree = TemporalTree()
    events = EventHierarchy(
        cfg, llm_client=_NullDurationBoundedLLM(), embedder=embedder, conversation_start_dt=t0
    )
    gate = BeliefGate(cfg, tree, events, llm_client=_NullDurationBoundedLLM(), embedder=embedder)
    retriever = DualRetriever(cfg, embedder=embedder, conversation_start_dt=t0)

    vague_leaf = AtomicLeaf(
        leaf_id='c_s2_1', sample_id='c', speaker='Maria',
        text='Maria is temporarily using the spare room while things settle.',
        timestamp_days=session_day, session_id=2, dia_id='D2:1',
        embedding=embedder.encode_memory(['temporarily using spare room'])[0],
        certainty_label='Factual_Action',
    )
    log = asyncio.run(gate.process_leaf(vague_leaf, session_date_str=session_str))
    assert log.route == 'SCOPED'
    cl = events.clusters[log.cluster_id]
    assert cl.end_day is not None
    assert cl.end_day == pytest.approx(session_day + cfg.hparams.default_bounded_window_days, abs=1e-6)

    # Active at +3 days, cleanly hard-masked at +8 days (no NoneType error anywhere)
    # This test isolates time masking. An unrelated hash-based mock embedding
    # carries no semantic signal for these paraphrases.
    res_active = retriever.retrieve('Where is Maria staying?', session_day + 3.0, tree, events,
                                    query_embedding=vague_leaf.embedding)
    assert len(res_active.scoped_overrides) == 1
    res_expired = retriever.retrieve('Where is Maria staying now?', session_day + 8.0, tree, events)
    assert len(res_expired.scoped_overrides) == 0

    # Even if an EventCluster with end_day=None is manually injected, DualRetriever still bounds it!
    cl.end_day = None
    res_still_bounded = retriever.retrieve('Where is Maria staying now?', session_day + 8.0, tree, events)
    assert len(res_still_bounded.scoped_overrides) == 0


def test_round2_stability_guards_bind_scope_concat_and_continuation_preservation():
    """Regression guard for Round 2 fixes:
    1) Multi-leaf BIND_SCOPE preserves all leaf details (never overwritten by cluster.summary).
    2) Same-session continuation ('still using 25/5') stays Active alongside Tentative_Wish.
    3) Non-conflicting positive appreciation ('loves lavender') stays Active while negative vent
       with temporal word ('fed up today') routes to STAGED, never SCOPED.
    """
    t0 = datetime(2023, 1, 23, 10, 0, 0)
    cfg = DualAxisConfig()
    llm = SchemaAwareMockLLM()
    embedder = TopicMockEmbedder(dim=16)
    nli = RuleMockNLI(
        rules=[
            ('still using 25/5', 'thinking about trying 45/10', (0.98, 0.01)),
            ('fed up', 'volunteering', (0.01, 0.90)),
        ]
    )
    tree = TemporalTree()
    events = EventHierarchy(cfg, llm_client=llm, embedder=embedder, nli_scorer=nli, conversation_start_dt=t0)
    gate = BeliefGate(cfg, tree, events, llm_client=llm, embedder=embedder, nli_scorer=nli)
    retriever = DualRetriever(cfg, embedder=embedder, conversation_start_dt=t0)

    # 1) Multi-leaf Bounded_Temporary in same cluster retains 'photo of her mom'
    v_rep = embedder.encode_memory(['repair amulet'])[0]
    l_sc1 = AtomicLeaf(
        leaf_id='c_s14_1', sample_id='c', speaker='Deborah',
        text='Deborah is taking her amulet for a clasp repair from June 26 through July 10.',
        timestamp_days=153.7, session_id=14, dia_id='D14:1',
        embedding=v_rep, certainty_label='Factual_Action',
    )
    l_sc2 = AtomicLeaf(
        leaf_id='c_s14_2', sample_id='c', speaker='Deborah',
        text='Deborah will bring a photo of her mom during the clasp repair period.',
        timestamp_days=153.7, session_id=14, dia_id='D14:2',
        embedding=v_rep, certainty_label='Factual_Action',
    )
    asyncio.run(gate.process_leaf(l_sc1, session_date_str='2:00 pm on 26 June, 2023'))
    asyncio.run(gate.process_leaf(l_sc2, session_date_str='2:00 pm on 26 June, 2023'))
    ret_sc = retriever.retrieve('What will Deborah bring during the clasp repair?', 155.0, tree, events)
    assert 'photo of her mom' in ret_sc.formatted_context

    # 2) Same-session Tentative_Wish + Factual_Action continuation ('still using 25/5')
    v_pom = embedder.encode_memory(['Pomodoro work blocks'])[0]
    l_wish = AtomicLeaf(
        leaf_id='c_s12_1', sample_id='c', speaker='Jolene',
        text='Jolene is thinking about trying 45/10 work blocks.',
        timestamp_days=76.0, session_id=12, dia_id='D12:1',
        embedding=v_pom, certainty_label='Tentative_Wish',
    )
    l_cont = AtomicLeaf(
        leaf_id='c_s12_2', sample_id='c', speaker='Jolene',
        text='Jolene is still using 25/5 work blocks for now.',
        timestamp_days=76.0, session_id=12, dia_id='D12:2',
        embedding=v_pom, certainty_label='Factual_Action',
    )
    assert asyncio.run(gate.process_leaf(l_wish)).route == 'STAGED'
    assert asyncio.run(gate.process_leaf(l_cont)).route == 'KEEP/APPEND'
    assert any('25/5' in it.stmt for it in tree.active_items(speaker='Jolene'))

    # 3) Hard Modality Invariant: ALL Emotional_Vent leaves route strictly to STAGED/IGNORE (0% Active/SCOPED)
    l_pos = AtomicLeaf(
        leaf_id='c_s11_1', sample_id='c', speaker='Jolene',
        text='Jolene loves creating a serene space with lavender and rosemary.',
        timestamp_days=64.0, session_id=11, dia_id='D11:1',
        embedding=embedder.encode_memory(['lavender and rosemary'])[0],
        certainty_label='Emotional_Vent',
    )
    l_neg = AtomicLeaf(
        leaf_id='c_s23_1', sample_id='c', speaker='Jolene',
        text='Jolene is fed up with volunteering from May 1 through May 5.',
        timestamp_days=200.0, session_id=23, dia_id='D23:1',
        embedding=embedder.encode_memory(['repair from May 1 through May 5'])[0],
        certainty_label='Emotional_Vent',
    )
    pos_log = asyncio.run(gate.process_leaf(l_pos))
    assert pos_log.route in ('STAGED', 'IGNORE')
    neg_log = asyncio.run(gate.process_leaf(l_neg))
    assert neg_log.route == 'STAGED'

    # 4) Near-duplicate retrieval deduplication collapses identical repeated memories
    dup_vec = embedder.encode_memory(['yoga camping trip'])[0]
    for i in range(4):
        tree.items[f'dup_{i}'] = AtomicSummaryItem(
            item_id=f'dup_{i}',
            speaker='Jolene',
            domain='hobby',
            stmt='Jolene plans a camping trip to practice yoga.',
            status='Active',
            valid_start_day=230.0 + i,
            embedding=dup_vec,
        )
    ret_dedup = retriever.retrieve('What yoga plans does Jolene have?', 240.0, tree, events)
    assert ret_dedup.formatted_context.count('Jolene plans a camping trip to practice yoga.') == 1


def test_r45_modality_invariant_speaker_guard_and_same_turn_inheritance():
    """Verify the 4 systematic R4.5 architectural invariants:
    1) Zero Active leakage for Emotional_Vent & Tentative_Wish even on high-belief / fast-path.
    2) Cross-speaker / empathy-backchannel subject guard prevents Speaker B from archiving Speaker A
       or Speaker B's own baseline when commenting on Speaker A's state.
    3) Same-(session_id, dia_id) emotional contagion quarantines bleached subordinate clauses,
       and same-(session_id, dia_id) temporary scope inheritance binds companion clauses to SCOPED
       instead of falsely running PATCH_ARCHIVE on permanent baselines.
    4) Photo-only descriptions without explicit time windows are never misclassified as Bounded_Temporary,
       and high-confidence Active contradictions still reach Channel A after a same-turn ripple.
    """
    t0 = datetime(2023, 1, 23, 10, 0, 0)
    cfg = DualAxisConfig()
    llm = SchemaAwareMockLLM()
    embedder = TopicMockEmbedder(dim=16)
    nli = RuleMockNLI(
        rules=[
            ('silence until', 'music during yoga', (0.01, 0.96)),
            ('another night together', 'family is his rock', (0.01, 0.97)),
            ('acknowledging maria', 'family is his rock', (0.01, 0.95)),
            ('no longer accompany', 'takes max', (0.02, 0.92)),
            ('named the pup', 'takes max', (0.01, 0.91)),
        ]
    )
    tree = TemporalTree()
    events = EventHierarchy(cfg, llm_client=llm, embedder=embedder, nli_scorer=nli, conversation_start_dt=t0)
    gate = BeliefGate(cfg, tree, events, llm_client=llm, embedder=embedder, nli_scorer=nli)

    # Seed baseline memories for John, Maria, and Jolene
    v_fam = embedder.encode_memory(['John says his family is his rock.'])[0]
    v_sh = embedder.encode_memory(['Maria volunteers at the shelter.'])[0]
    v_mus = embedder.encode_memory(['Jolene listens to music during yoga.'])[0]
    v_dog = embedder.encode_memory(['John takes Max to the creek.'])[0]

    asyncio.run(gate.process_leaf(AtomicLeaf(
        leaf_id='b_john_fam', sample_id='c', speaker='John',
        text='John says his family is his rock.', timestamp_days=5.0, session_id=1, dia_id='D1:1',
        embedding=v_fam, certainty_label='Factual_Action',
    )))
    asyncio.run(gate.process_leaf(AtomicLeaf(
        leaf_id='b_maria_sh', sample_id='c', speaker='Maria',
        text='Maria volunteers at the shelter.', timestamp_days=5.0, session_id=1, dia_id='D1:2',
        embedding=v_sh, certainty_label='Factual_Action',
    )))
    asyncio.run(gate.process_leaf(AtomicLeaf(
        leaf_id='b_jolene_mus', sample_id='c', speaker='Jolene',
        text='Jolene listens to music during yoga.', timestamp_days=10.0, session_id=2, dia_id='D2:1',
        embedding=v_mus, certainty_label='Factual_Action',
    )))
    asyncio.run(gate.process_leaf(AtomicLeaf(
        leaf_id='b_john_dog', sample_id='c', speaker='John',
        text='John takes Max to the creek.', timestamp_days=12.0, session_id=2, dia_id='D2:2',
        embedding=v_dog, certainty_label='Factual_Action',
    )))

    # --- Test (1) & (3a): Same-turn (session_id=10, dia_id=D10:5) emotional contagion ---
    # Even if clause 2 was bleached into Factual_Action, pre-registering or following an Emotional_Vent
    # in D10:5 quarantines BOTH clauses into STAGED/IGNORE with ZERO Active leakage and ZERO archive!
    vent_c1 = AtomicLeaf(
        leaf_id='v_c1', sample_id='c', speaker='John',
        text='John expresses frustration about family time today.',
        timestamp_days=80.0, session_id=10, dia_id='D10:5',
        embedding=v_fam, certainty_label='Emotional_Vent',
    )
    vent_c2_bleached = AtomicLeaf(
        leaf_id='v_c2', sample_id='c', speaker='John',
        text='John says the last thing he wants is another night together.',
        timestamp_days=80.0, session_id=10, dia_id='D10:5',
        embedding=v_fam, certainty_label='Factual_Action',
    )
    gate.register_turn_leaves([vent_c2_bleached, vent_c1])  # test reverse order too!
    log_vc2 = asyncio.run(gate.process_leaf(vent_c2_bleached))
    log_vc1 = asyncio.run(gate.process_leaf(vent_c1))
    assert log_vc2.route in ('STAGED', 'IGNORE')
    assert log_vc1.route in ('STAGED', 'IGNORE')
    assert log_vc2.archived_item_ids == []
    assert not any('another night together' in it.stmt for it in tree.active_items())

    # --- Test (2): Listener empathy / cross-speaker subject alignment guard ---
    empathy_leaf = AtomicLeaf(
        leaf_id='emp_1', sample_id='c', speaker='John',
        text="John is acknowledging Maria's rough feeling and hoping Maria gets a break.",
        timestamp_days=85.0, session_id=11, dia_id='D11:2',
        embedding=v_fam, certainty_label='Factual_Action',
    )
    log_emp = asyncio.run(gate.process_leaf(empathy_leaf))
    assert log_emp.route == 'IGNORE'
    assert log_emp.archived_item_ids == []
    assert len(tree.archived_items()) == 0  # John's & Maria's baselines remain 100% intact!

    # --- Test (3b): Same-turn (session_id=19, dia_id=D19:28) Bounded_Temporary inheritance ---
    sc_c1 = AtomicLeaf(
        leaf_id='sc_1', sample_id='c', speaker='Jolene',
        text='Jolene has her music player in for repairs from August 19 through August 22.',
        timestamp_days=207.0, session_id=19, dia_id='D19:28',
        embedding=v_mus, certainty_label='Factual_Action',
    )
    sc_c2 = AtomicLeaf(
        leaf_id='sc_2', sample_id='c', speaker='Jolene',
        text='Jolene is doing yoga in silence until her music player is back.',
        timestamp_days=207.0, session_id=19, dia_id='D19:28',
        embedding=v_mus, certainty_label='Factual_Action',
    )
    log_sc1 = asyncio.run(gate.process_leaf(sc_c1, session_date_str='2:00 pm on 19 August, 2023'))
    log_sc2 = asyncio.run(gate.process_leaf(sc_c2, session_date_str='2:00 pm on 19 August, 2023'))
    assert log_sc1.route == 'SCOPED'
    assert log_sc2.route == 'SCOPED'
    assert log_sc2.archived_item_ids == []
    # Permanent baseline 'Jolene listens to music during yoga.' MUST remain Active!
    assert any('listens to music during yoga' in it.stmt for it in tree.active_items(speaker='Jolene'))

    # --- Test (4): Same-turn ripple companion detail & photo-share non-bounded check ---
    rip_c1 = AtomicLeaf(
        leaf_id='rip_1', sample_id='c', speaker='John',
        text='John and Maria had to say goodbye to Max.',
        timestamp_days=220.0, session_id=22, dia_id='D22:1',
        embedding=v_dog, certainty_label='Factual_Action',
    )
    rip_c2_companion = AtomicLeaf(
        leaf_id='rip_2', sample_id='c', speaker='John',
        text='John named the pup memory album.',
        timestamp_days=220.0, session_id=22, dia_id='D22:1',
        embedding=v_dog, certainty_label='Factual_Action',
    )
    log_r1 = asyncio.run(gate.process_leaf(rip_c1))
    log_r2 = asyncio.run(gate.process_leaf(rip_c2_companion))
    assert 'ATTACH_CONSTRAINT' in log_r1.primitives
    assert log_r2.p_contra_max >= cfg.hparams.tau_nli
    assert log_r2.route == 'REVISE' and log_r2.archived_item_ids


def test_cluster_micro_classification_cache_and_prefetch_equivalence(tmp_path: Path):
    """Verify ClusterClsCacheStore + prefetch_session_classifications produces 100% identical
    clusters, centroids, and memory items while achieving zero LLM calls on warm cache replay."""
    from event_hierarchy import ClusterClsCacheStore

    cfg = DualAxisConfig()
    embedder = TopicMockEmbedder(dim=16)
    nli = RuleMockNLI(rules=[('mango sorbet', 'banana split', (0.01, 0.92))])

    s1_leaves = [
        AtomicLeaf(
            leaf_id='eq_s1_1', sample_id='c', speaker='Maria',
            text='Maria eats banana split sundae every Friday.',
            timestamp_days=0.0, session_id=1, dia_id='D1:1',
            embedding=embedder.encode_memory(['Maria eats banana split sundae every Friday.'])[0],
            certainty_label='Factual_Action',
        ),
        AtomicLeaf(
            leaf_id='eq_s1_2', sample_id='c', speaker='Maria',
            text='Maria maybe wants to try pottery someday.',
            timestamp_days=0.0, session_id=1, dia_id='D1:2',
            embedding=embedder.encode_memory(['Maria maybe wants to try pottery someday.'])[0],
            certainty_label='Tentative_Wish',
        ),
    ]
    s2_leaves = [
        AtomicLeaf(
            leaf_id='eq_s2_1', sample_id='c', speaker='Maria',
            text='Maria eats banana split sundae with sprinkles.',
            timestamp_days=7.0, session_id=2, dia_id='D2:1',
            embedding=embedder.encode_memory(['Maria eats banana split sundae every Friday.'])[0],
            certainty_label='Factual_Action',
        ),
        AtomicLeaf(
            leaf_id='eq_s2_2', sample_id='c', speaker='Maria',
            text='Maria was diagnosed with a banana allergy and switched to mango sorbet.',
            timestamp_days=7.0, session_id=2, dia_id='D2:2',
            embedding=embedder.encode_memory(['Maria eats banana split sundae every Friday.'])[0],
            certainty_label='Factual_Action',
        ),
    ]

    # Run 1: Uncached sequential baseline
    llm_uncached = SchemaAwareMockLLM()
    t_base = TemporalTree()
    e_base = EventHierarchy(cfg, llm_client=llm_uncached, embedder=embedder, nli_scorer=nli)
    g_base = BeliefGate(cfg, t_base, e_base, llm_client=llm_uncached, embedder=embedder, nli_scorer=nli)
    for batch in (s1_leaves, s2_leaves):
        ordered = g_base.register_turn_leaves(batch)
        for lf in ordered:
            asyncio.run(g_base.process_leaf(lf))

    # Notice: s1_2 (Tentative_Wish) and s2_1 (routine attach with no transition cue) required 0 LLM calls!
    assert e_base.llm_calls == 2

    # Run 2: With ClusterClsCacheStore + prefetch_session_classifications
    cls_cache = ClusterClsCacheStore(tmp_path / 'cls_cache.sqlite')
    llm_cached = SchemaAwareMockLLM()
    t_fast = TemporalTree()
    e_fast = EventHierarchy(
        cfg, llm_client=llm_cached, embedder=embedder, nli_scorer=nli, cls_cache=cls_cache
    )
    g_fast = BeliefGate(cfg, t_fast, e_fast, llm_client=llm_cached, embedder=embedder, nli_scorer=nli)
    for batch in (s1_leaves, s2_leaves):
        ordered = g_fast.register_turn_leaves(batch)
        asyncio.run(e_fast.prefetch_session_classifications(ordered))
        for lf in ordered:
            asyncio.run(g_fast.process_leaf(lf))

    assert [it.stmt for it in t_fast.active_items()] == [it.stmt for it in t_base.active_items()]
    assert [it.stmt for it in t_fast.archived_items()] == [it.stmt for it in t_base.archived_items()]
    assert [c.boundary_type for c in e_fast.clusters.values()] == [
        c.boundary_type for c in e_base.clusters.values()
    ]

    # Run 3: Warm SQLite cache replay -> 0 cluster classification LLM calls!
    llm_replay = SchemaAwareMockLLM()
    t_rep = TemporalTree()
    e_rep = EventHierarchy(
        cfg, llm_client=llm_replay, embedder=embedder, nli_scorer=nli, cls_cache=cls_cache
    )
    g_rep = BeliefGate(cfg, t_rep, e_rep, llm_client=llm_replay, embedder=embedder, nli_scorer=nli)
    for batch in (s1_leaves, s2_leaves):
        ordered = g_rep.register_turn_leaves(batch)
        asyncio.run(e_rep.prefetch_session_classifications(ordered))
        for lf in ordered:
            asyncio.run(g_rep.process_leaf(lf))

    assert e_rep.llm_calls == 0
    assert e_rep.cache_hits == 2
    assert [it.stmt for it in t_rep.active_items()] == [it.stmt for it in t_base.active_items()]
    cls_cache.close()


def test_r46_domain_agnostic_channel_b_eligibility_and_scheduled_bounded_commitment():
    """Verify (1) domain-agnostic Channel B Target Eligibility Filter constrains same-domain
    ongoing routines without regex wordlists while excluding completed past one-off anecdotes,
    and (2) Scheduled Bounded Commitments with explicit 0.5–60 day calendar windows bind to
    SCOPED even if extracted as Tentative_Wish, while unanchored wishes stay in STAGED."""
    from datetime import datetime

    cfg = DualAxisConfig()
    embedder = TopicMockEmbedder(dim=16)
    llm = SchemaAwareMockLLM()
    nli = RuleMockNLI(
        rules=[('no longer accompany', 'takes max', (0.02, 0.90))],
        default_score=(0.02, 0.01),
    )
    t0 = datetime(2023, 1, 1, 10, 0, 0)
    tree = TemporalTree()
    events = EventHierarchy(
        cfg, llm_client=llm, embedder=embedder, nli_scorer=nli, conversation_start_dt=t0
    )
    gate = BeliefGate(cfg, tree, events, llm_client=llm, embedder=embedder, nli_scorer=nli)

    # Seed (a) a completed past one-off anecdote and (b) a same-domain ('household') ongoing habit
    v_dog = embedder.encode_memory(['John takes Max, his dog, down to the creek every morning.'])[0]
    asyncio.run(gate.process_leaf(AtomicLeaf(
        leaf_id='p_past', sample_id='c', speaker='John',
        text='John had a picnic with the kids yesterday.',
        timestamp_days=5.0, session_id=1, dia_id='D1:1',
        embedding=v_dog, certainty_label='Factual_Action',
    )))
    asyncio.run(gate.process_leaf(AtomicLeaf(
        leaf_id='p_habit', sample_id='c', speaker='John',
        text='John takes Max, his dog, down to the creek every morning.',
        timestamp_days=10.0, session_id=2, dia_id='D2:1',
        embedding=v_dog, certainty_label='Factual_Action',
    )))
    # Force habit item domain='household' so it shares domain with the Permanent_Shift event!
    habit_item = [it for it in tree.active_items() if 'creek' in it.stmt][0]
    past_item = [it for it in tree.active_items() if 'picnic' in it.stmt][0]
    habit_item.domain = 'household'

    # Trigger Permanent_Shift in 'household' domain WITHOUT using 'died' or 'goodbye' wordlist
    shift_leaf = AtomicLeaf(
        leaf_id='p_shift', sample_id='c', speaker='John',
        text='John moved across the country and rehomed his dog Max permanently.',
        timestamp_days=30.0, session_id=3, dia_id='D3:1',
        embedding=v_dog, certainty_label='Factual_Action',
    )
    log_s = asyncio.run(gate.process_leaf(shift_leaf))
    assert 'ATTACH_CONSTRAINT' in log_s.primitives
    assert len(habit_item.constraints) == 1  # same-domain ongoing habit constrained!
    assert len(past_item.constraints) == 0   # completed past picnic untouched!

    # Scheduled Bounded Commitment (Tentative_Wish + explicit 14-day window) -> SCOPED!
    sched_leaf = AtomicLeaf(
        leaf_id='sc_wish', sample_id='c', speaker='Jolene',
        text='Jolene plans to attend a meditation retreat in Phuket from March 8 through March 22.',
        timestamp_days=60.0, session_id=4, dia_id='D4:1',
        embedding=embedder.encode_memory(['retreat in Phuket'])[0],
        certainty_label='Tentative_Wish',
    )
    log_sched = asyncio.run(gate.process_leaf(sched_leaf, session_date_str='10:00 am on 2 March, 2023'))
    assert log_sched.route == 'SCOPED'
    assert 'BIND_SCOPE' in log_sched.primitives

    # Unanchored Tentative_Wish (no window) -> stays strictly in STAGED!
    vague_wish = AtomicLeaf(
        leaf_id='vg_wish', sample_id='c', speaker='Jolene',
        text='Jolene maybe wants to visit Thailand someday.',
        timestamp_days=60.0, session_id=4, dia_id='D4:2',
        embedding=embedder.encode_memory(['visit Thailand'])[0],
        certainty_label='Tentative_Wish',
    )
    log_vague = asyncio.run(gate.process_leaf(vague_wish))
    assert log_vague.route == 'STAGED'


def test_original_locomo_check_strips_inj_and_loads_all_622_qas(tmp_path: Path):
    """Verify run_orig_locomo_check strips all _inj_ turns identically to locomo3_source.json,
    loads 493 Cat 1-4 + 129 Cat 5 = 622 official QAs, and runs end-to-end on offline mocks."""
    from run_orig_locomo_check import (
        OriginalLoCoMoRunner,
        aggregate_orig_locomo_scores,
        compute_upstream_locomo_f1,
        format_orig_locomo_report,
        load_original_locomo_from_minidev,
    )

    cfg_real = DualAxisConfig()
    ds_all, qas_all, stats = load_original_locomo_from_minidev(cfg_real.paths.dataset, include_cat5=True)
    _, qas_14, _ = load_original_locomo_from_minidev(cfg_real.paths.dataset, include_cat5=False)

    assert stats == {
        'total_sessions': 93,
        'clean_sessions': 60,
        'stripped_sessions': 33,
        'stripped_turns': stats['stripped_turns'],
    }
    assert stats['stripped_turns'] > 0
    assert len(qas_all) == 622
    assert len(qas_14) == 493
    for s in ds_all.samples:
        for sess in s.sessions:
            for t in sess.turns:
                assert '_inj_' not in t.dia_id and '_inj_' not in t.original_dia_id

    # Verify upstream stemmed F1 & toy offline runner
    assert compute_upstream_locomo_f1(2, '7 May 2023', 'May 7, 2023') == pytest.approx(1.0)
    assert compute_upstream_locomo_f1(5, 'No information available for Deborah.', '') == 1.0

    toy = [
        {
            'sample_id': 'conv-toy',
            'conversation': {
                'speaker_a': 'Alice',
                'speaker_b': 'Bob',
                'session_1_date_time': '10:00 am on 1 January, 2023',
                'session_1': [
                    {'speaker': 'Alice', 'dia_id': 'D1:1', 'text': 'Alice plays piano every Sunday.'},
                    {'speaker': 'Alice', 'dia_id': 'D1:2_inj_1', 'text': 'Alice quit piano forever.'},
                ],
            },
            'qa': [
                {'question': 'What instrument does Alice play?', 'answer': 'piano', 'evidence': ['D1:1'], 'category': 4},
                {'question': 'What dog does Bob own?', 'adversarial_answer': 'Max', 'evidence': ['D1:1'], 'category': 5},
            ],
        }
    ]
    toy_path = tmp_path / 'toy_v3.json'
    toy_path.write_text(json.dumps(toy), encoding='utf-8')
    cfg_toy = DualAxisConfig().replace(
        paths={'dataset': toy_path, 'expected_dataset_sha256': None, 'cache_dir': tmp_path / 'cache'}
    )
    runner = OriginalLoCoMoRunner(
        cfg_toy,
        tmp_path / 'out_orig',
        llm_client=SchemaAwareMockLLM(),
        embedder=TopicMockEmbedder(dim=16),
        nli_scorer=RuleMockNLI(rules=[]),
    )
    manifest = asyncio.run(runner.run(include_cat5=True))
    asyncio.run(runner.aclose())
    assert manifest['strip_stats']['stripped_turns'] == 1
    assert manifest['questions_answered'] == 2

    eval_qas = json.loads((tmp_path / 'out_orig' / 'evaluation_orig.json').read_text())
    preds = {q['qid']: json.loads((tmp_path / 'out_orig' / 'answers' / f"{q['qid']}.json").read_text()) for q in eval_qas}
    juds = {q['qid']: {'correct': 1, 'label': 'CORRECT'} for q in eval_qas}
    agg = aggregate_orig_locomo_scores(eval_qas, preds, juds)
    rep = format_orig_locomo_report(agg)
    assert agg['cat1_4_official']['correct'] == 1 and agg['all_622_overall']['correct'] == 2
    assert 'Original LoCoMo Zero-Regression Report' in rep


def test_p_leaf_raw_turn_grounding_and_evolution_isolation():
    """Verify §2.2 P_leaf -> dia_id verbatim turn grounding recovers compressed surface nouns
    for surviving Active items while strictly isolating Archived, Staged/Vent, mixed-turn,
    pre-revision support, and expired Scoped utterances."""
    from datetime import datetime
    from types import SimpleNamespace

    cfg = DualAxisConfig()
    embedder = TopicMockEmbedder(dim=16)
    llm = SchemaAwareMockLLM()
    nli = RuleMockNLI(
        rules=[
            ('mango sorbet', 'banana split', (0.01, 0.95)),
        ]
    )
    t0 = datetime(2023, 5, 1, 10, 0)
    tree = TemporalTree()
    events = EventHierarchy(cfg, llm_client=llm, embedder=embedder, nli_scorer=nli, conversation_start_dt=t0)
    gate = BeliefGate(cfg, tree, events, llm_client=llm, embedder=embedder, nli_scorer=nli)
    retriever = DualRetriever(cfg, embedder=embedder, conversation_start_dt=t0)

    # Session 1 (May 1): compressed breakfast summary ("simple breakfast") vs raw ("mushroom omelette"),
    # plus a dessert baseline ("banana split") that will later be superseded.
    tree.register_session_turns(
        1,
        [
            SimpleNamespace(
                dia_id='D1:1',
                speaker='John',
                rendered_text='I whipped up a mushroom omelette yesterday for breakfast!',
            ),
            SimpleNamespace(
                dia_id='D1:2',
                speaker='Maria',
                rendered_text='I always get a giant triple-fudge banana split sundae.',
            ),
        ],
    )
    asyncio.run(
        gate.process_leaf(
            AtomicLeaf(
                leaf_id='c_s1_001',
                sample_id='c',
                speaker='John',
                text='John prepared a simple breakfast.',
                timestamp_days=0.0,
                session_id=1,
                dia_id='D1:1',
                embedding=embedder.encode_memory(['John prepared a simple breakfast.'])[0],
                certainty_label='Factual_Action',
            )
        )
    )
    asyncio.run(
        gate.process_leaf(
            AtomicLeaf(
                leaf_id='c_s1_002',
                sample_id='c',
                speaker='Maria',
                text='Maria eats a banana split sundae.',
                timestamp_days=0.0,
                session_id=1,
                dia_id='D1:2',
                embedding=embedder.encode_memory(['Maria eats a banana split sundae.'])[0],
                certainty_label='Factual_Action',
            )
        )
    )

    # Session 2 (May 10): Maria switches to mango sorbet (archives D1:2), and John has a mixed turn
    # D2:2 with one factual clause + one Tentative_Wish clause (must NOT leak wish raw text!).
    tree.register_session_turns(
        2,
        [
            SimpleNamespace(
                dia_id='D2:1',
                speaker='Maria',
                rendered_text='Got diagnosed with a dairy allergy so I switched to mango sorbet now.',
            ),
            SimpleNamespace(
                dia_id='D2:2',
                speaker='John',
                rendered_text='I jogged at the park today, though maybe I might move to Alaska someday.',
            ),
        ],
    )
    asyncio.run(
        gate.process_leaf(
            AtomicLeaf(
                leaf_id='c_s2_001',
                sample_id='c',
                speaker='Maria',
                text='Maria got diagnosed with a dairy allergy and switched to mango sorbet now.',
                timestamp_days=9.0,
                session_id=2,
                dia_id='D2:1',
                embedding=embedder.encode_memory(['Maria switched to mango sorbet now.'])[0],
                certainty_label='Factual_Action',
            )
        )
    )
    asyncio.run(
        gate.process_leaf(
            AtomicLeaf(
                leaf_id='c_s2_002',
                sample_id='c',
                speaker='John',
                text='John jogged at the park.',
                timestamp_days=9.0,
                session_id=2,
                dia_id='D2:2',
                embedding=embedder.encode_memory(['John jogged at the park.'])[0],
                certainty_label='Factual_Action',
            )
        )
    )
    asyncio.run(
        gate.process_leaf(
            AtomicLeaf(
                leaf_id='c_s2_003',
                sample_id='c',
                speaker='John',
                text='John is considering moving to Alaska someday.',
                timestamp_days=9.0,
                session_id=2,
                dia_id='D2:2',
                embedding=embedder.encode_memory(['John is considering moving to Alaska someday.'])[0],
                certainty_label='Tentative_Wish',
            )
        )
    )

    res = retriever.retrieve('What omelette dish did John make for breakfast?', 12.0, tree, events)
    # 1) Surviving Active item D1:1 surfaces verbatim "mushroom omelette" + resolved yesterday [= 30 April 2023]
    assert 'mushroom omelette' in res.formatted_context
    assert '30 April 2023' in res.formatted_context
    # 2) Superseded D1:2 raw text ("triple-fudge banana split") NEVER leaks into current context
    assert 'triple-fudge' not in res.formatted_context
    # 3) Mixed turn D2:2 containing a Tentative_Wish NEVER leaks "Alaska" into [ACTIVE BASELINE]
    assert 'Alaska' not in res.formatted_context


def test_v12_temporal_spans_additive_entities_and_multihop_diversity():
    """Verify all 3 v1.2 enhancements offline:
    1) Extended deictic spans (last weekend, last summer, about a year ago, after 10 years) + resolved-date lookup;
    2) Channel A Causal Temporal Monotonicity & additive pet coexistence (Coco + Shadow remain both Active);
    3) Cross-session diversity cap & dual-speaker balanced recall.
    """
    from datetime import datetime
    from dual_axis_mem.dual_retriever import _annotate_deictic_dates

    # 1) Extended deictic date & span annotations
    dt_aug9 = datetime(2023, 8, 9, 20, 6)
    ann_wknd = _annotate_deictic_dates('John ran a 5K last weekend.', dt_aug9)
    assert 'first weekend of August 2023' in ann_wknd
    assert '5–6 August 2023' in ann_wknd

    ann_yr = _annotate_deictic_dates('Maria started volunteering about a year ago.', datetime(2023, 8, 3, 18, 0))
    assert 'around August 2022' in ann_yr

    ann_dur = _annotate_deictic_dates('John said goodbye to Max after 10 years.', datetime(2023, 6, 3, 11, 51))
    assert 'starting in 2013' in ann_dur

    ann_season = _annotate_deictic_dates('John went camping last summer.', datetime(2023, 8, 11, 0, 10))
    assert 'the summer of 2022' in ann_season

    # 2) Channel A additive pet coexistence (Coco in S30 + Shadow in S31 -> BOTH stay Active!)
    cfg = DualAxisConfig()
    embedder = TopicMockEmbedder(dim=16)
    llm = SchemaAwareMockLLM()
    nli = RuleMockNLI(rules=[('shadow', 'coco', (0.01, 0.95))])
    t0 = datetime(2022, 3, 17, 15, 0)
    tree = TemporalTree()
    events = EventHierarchy(cfg, llm_client=llm, embedder=embedder, nli_scorer=nli, conversation_start_dt=t0)
    gate = BeliefGate(cfg, tree, events, llm_client=llm, embedder=embedder, nli_scorer=nli)
    retriever = DualRetriever(cfg, embedder=embedder, conversation_start_dt=t0)

    v_pet = embedder.encode_memory(['Maria adopted a puppy named Coco.'])[0]
    asyncio.run(
        gate.process_leaf(
            AtomicLeaf(
                leaf_id='c_s30_001',
                sample_id='c',
                speaker='Maria',
                text="Maria's puppy's name is Coco.",
                timestamp_days=100.0,
                session_id=30,
                dia_id='D30:1',
                embedding=v_pet,
                certainty_label='Factual_Action',
            )
        )
    )
    asyncio.run(
        gate.process_leaf(
            AtomicLeaf(
                leaf_id='c_s31_001',
                sample_id='c',
                speaker='Maria',
                text="Maria adopted a dog named Shadow; she's a great addition.",
                timestamp_days=103.0,
                session_id=31,
                dia_id='D31:2',
                embedding=v_pet,
                certainty_label='Factual_Action',
            )
        )
    )
    active_stmts = [it.stmt for it in tree.active_items(speaker='Maria')]
    assert any('Coco' in s for s in active_stmts)
    assert any('Shadow' in s for s in active_stmts)
    assert len(tree.archived_items()) == 0

    # 3) Resolved-event-date anchor lookup ("March 16, 2022" matching "yesterday" spoken on March 17, 2022)
    #    + Dual-speaker balanced quota
    asyncio.run(
        gate.process_leaf(
            AtomicLeaf(
                leaf_id='c_s1_026',
                sample_id='c',
                speaker='James',
                text='Yesterday James went bowling and got 2 strikes.',
                timestamp_days=0.0,
                session_id=1,
                dia_id='D1:26',
                embedding=embedder.encode_memory(['James went bowling.'])[0],
                certainty_label='Factual_Action',
            )
        )
    )
    res_d = retriever.retrieve('Which recreational activity was James pursuing on March 16, 2022?', 50.0, tree, events)
    assert res_d.active_baseline[0].item.stmt.startswith('Yesterday James went bowling')

    # Populate 8 distinct-vector items for Maria in session 5 + 1 item for John in session 2
    for idx in range(8):
        vec_m = _vec_with_cosine(_basis_vec(0, 16), 0.70 - 0.03 * idx, (idx % 14) + 1)
        asyncio.run(
            gate.process_leaf(
                AtomicLeaf(
                    leaf_id=f'c_s5_{idx:03d}',
                    sample_id='c',
                    speaker='Maria',
                    text=f'Maria plays favorite game {idx}.',
                    timestamp_days=10.0,
                    session_id=5,
                    dia_id=f'D5:{idx + 1}',
                    embedding=vec_m,
                    certainty_label='Factual_Action',
                )
            )
        )
    asyncio.run(
        gate.process_leaf(
            AtomicLeaf(
                leaf_id='c_s2_001',
                sample_id='c',
                speaker='John',
                text='John plays CS:GO in tournaments.',
                timestamp_days=3.0,
                session_id=2,
                dia_id='D2:1',
                embedding=_vec_with_cosine(_basis_vec(0, 16), 0.48, 15),
                certainty_label='Factual_Action',
            )
        )
    )
    cfg_small = cfg.replace(hparams={'top_l': 8})
    ret_small = DualRetriever(cfg_small, embedder=embedder, conversation_start_dt=t0)
    res_both = ret_small.retrieve(
        "What are Maria and John's favorite games?",
        50.0,
        tree,
        events,
        query_embedding=_basis_vec(0, 16),
    )
    speakers_recalled = {e.item.speaker for e in res_both.active_baseline}
    assert 'Maria' in speakers_recalled and 'John' in speakers_recalled


def test_ablation_suite_table_formatter_offline(tmp_path: Path):
    """Verify run_ablations consolidated Markdown & LaTeX table generation offline."""
    from dual_axis_mem.run_ablations import PRIMARY_ABLATIONS, write_consolidated_reports

    assert len(PRIMARY_ABLATIONS) == 5
    fake_main = {
        'complete': True,
        'overall': {'correct': 39, 'n': 48, 'score': 39 / 48},
        'metrics': {
            'Plasticity': {'score': 22 / 24},
            'Stability': {'score': 12 / 18},
            'Historical Fidelity': {'score': 5 / 6},
            'SP-F1': 0.7719,
            'Action-F1': 0.8043,
        },
        'paired_success': {'score': 12 / 18},
        'by_evo_type': {
            'causal_shift': {'score': 10 / 12},
            'gradual_drift': {'score': 10 / 12},
            'bounded_temporary': {'score': 9 / 12},
            'emotional_noise': {'score': 5 / 6},
            'implicit_ripple': {'score': 5 / 6},
        },
    }
    fake_wo_ripple = {
        **fake_main,
        'overall': {'correct': 35, 'n': 48, 'score': 35 / 48},
        'by_evo_type': {**fake_main['by_evo_type'], 'implicit_ripple': {'score': 1 / 6}},
    }
    main_dir = tmp_path / 'main_ref'
    main_dir.mkdir()
    (main_dir / 'scores.json').write_text(json.dumps(fake_main), encoding='utf-8')

    md_txt, tex_txt = write_consolidated_reports(
        tmp_path / 'abl_out',
        {'wo_ripple_materialization': fake_wo_ripple},
        main_dir=main_dir,
    )
    assert 'Dual-Axis v1.4 (Full)' in md_txt
    assert 'w/o Channel-B Ripple' in md_txt
    assert '-8.33%' in md_txt
    assert r'\begin{table*}' in tex_txt and r'\bottomrule' in tex_txt


def test_temporal_window_closure_and_retrospective_perfect_duration():
    """Verify (1) retrospective perfect duration ('has been playing drums for a month') is NOT
    misparsed as a future Bounded_Temporary window, and (2) expired Bounded_Temporary clusters
    are physically closed in time and never absorb later sessions."""
    from datetime import datetime
    from dual_axis_mem.event_hierarchy import parse_explicit_window_days

    t0 = datetime(2023, 1, 1, 0, 0, 0)
    # Retrospective elapsed duration must NOT trigger a future temporary window
    assert parse_explicit_window_days(
        ['John has been playing drums for a month.'],
        session_day=9.4,
        conversation_start_dt=t0,
    ) is None
    # Explicit future/bounded windows still parse cleanly
    win_may = parse_explicit_window_days(
        ['Maria cannot host game nights from May 6 through May 24.'],
        session_day=125.0,
        conversation_start_dt=t0,
    )
    win_jul = parse_explicit_window_days(
        ['The doctor said no music from July 7 through July 18.'],
        session_day=187.0,
        conversation_start_dt=t0,
    )
    assert win_may is not None and win_jul is not None
    assert win_jul[0] > win_may[1] + 30.0

    # Offline EventHierarchy (llm_client=None) with identical embeddings:
    # the July restriction MUST NOT attach to the expired May cluster!
    cfg = DualAxisConfig()
    events = EventHierarchy(cfg, llm_client=None, conversation_start_dt=t0)
    same_vec = _basis_vec(0, 8)
    may_leaf = AtomicLeaf(
        leaf_id='l_may', sample_id='c', speaker='Maria',
        text='Maria cannot host game nights from May 6 through May 24.',
        timestamp_days=125.5, session_id=14, dia_id='D14:24',
        embedding=same_vec, certainty_label='Factual_Action',
    )
    jul_leaf = AtomicLeaf(
        leaf_id='l_jul', sample_id='c', speaker='Maria',
        text='The doctor said no music from July 7 through July 18.',
        timestamp_days=187.5, session_id=23, dia_id='D23:16',
        embedding=same_vec, certainty_label='Factual_Action',
    )
    later_routine = AtomicLeaf(
        leaf_id='l_aug', sample_id='c', speaker='Maria',
        text='Maria listens to music every evening.',
        timestamp_days=215.0, session_id=26, dia_id='D26:2',
        embedding=same_vec, certainty_label='Factual_Action',
    )
    r_may = asyncio.run(events.ingest_leaf(may_leaf))
    r_jul = asyncio.run(events.ingest_leaf(jul_leaf))
    r_aug = asyncio.run(events.ingest_leaf(later_routine))

    assert r_may.cluster is not None and r_may.cluster.is_bounded
    assert r_jul.cluster is not None and r_jul.cluster.is_bounded
    assert r_jul.cluster.cluster_id != r_may.cluster.cluster_id
    assert r_aug.cluster is not None and not r_aug.cluster.is_bounded


def test_wo_belief_gate_genuine_direct_overwrite():
    """Verify enable_belief_gate=False performs direct overwrite on NLI contradiction without
    quarantining Emotional_Vent / Tentative_Wish or calling secondary LLM replaces_old gating."""
    from dual_axis_mem.config import ABLATIONS

    class RejectingPatchMockLLM(SchemaAwareMockLLM):
        async def complete_json(self, messages, json_schema, *, max_tokens=1024):
            props = json_schema.get('properties', {})
            if 'replaces_old' in props:
                return _MockResp(json.dumps({
                    'replaces_old': False,
                    'updated_stmt': 'rejected',
                    'domain': 'social',
                }))
            return await super().complete_json(messages, json_schema, max_tokens=max_tokens)

    same_vec = _basis_vec(0, 8)
    nli = RuleMockNLI(rules=[('never', 'family', (0.01, 0.96))])

    # 1) Full model (enable_belief_gate=True): Emotional_Vent stays quarantined out of Active
    cfg_full = DualAxisConfig(evolution=ABLATIONS['main'])
    tree_full = TemporalTree()
    ev_full = EventHierarchy(cfg_full, llm_client=RejectingPatchMockLLM())
    gate_full = BeliefGate(cfg_full, tree_full, ev_full, llm_client=RejectingPatchMockLLM(), nli_scorer=nli)
    asyncio.run(gate_full.process_leaf(AtomicLeaf(
        leaf_id='b1', sample_id='c', speaker='John',
        text='John loves spending evenings with family.', timestamp_days=1.0,
        session_id=1, dia_id='D1:1', embedding=same_vec, certainty_label='Factual_Action',
    )))
    asyncio.run(gate_full.process_leaf(AtomicLeaf(
        leaf_id='v1', sample_id='c', speaker='John',
        text='John swears he never wants another evening together.', timestamp_days=5.0,
        session_id=2, dia_id='D2:1', embedding=same_vec, certainty_label='Emotional_Vent',
    )))
    assert len(tree_full.active_items()) == 1
    assert 'loves spending evenings' in tree_full.active_items()[0].stmt

    # 2) wo_belief_gate (enable_belief_gate=False): directly overwrites Active without LLM veto
    cfg_ungated = DualAxisConfig(evolution=ABLATIONS['wo_belief_gate'])
    tree_ungated = TemporalTree()
    ev_ungated = EventHierarchy(cfg_ungated, llm_client=RejectingPatchMockLLM())
    gate_ungated = BeliefGate(cfg_ungated, tree_ungated, ev_ungated, llm_client=RejectingPatchMockLLM(), nli_scorer=nli)
    asyncio.run(gate_ungated.process_leaf(AtomicLeaf(
        leaf_id='b1', sample_id='c', speaker='John',
        text='John loves spending evenings with family.', timestamp_days=1.0,
        session_id=1, dia_id='D1:1', embedding=same_vec, certainty_label='Factual_Action',
    )))
    log_u = asyncio.run(gate_ungated.process_leaf(AtomicLeaf(
        leaf_id='v1', sample_id='c', speaker='John',
        text='John swears he never wants another evening together.', timestamp_days=5.0,
        session_id=2, dia_id='D2:1', embedding=same_vec, certainty_label='Emotional_Vent',
    )))
    assert log_u.route == 'REVISE'
    assert len(tree_ungated.archived_items()) == 1
    assert len(tree_ungated.active_items()) == 1
    assert 'never wants another evening' in tree_ungated.active_items()[0].stmt


def test_no_devset_hardcoding_in_source_and_prompts():
    """Anti-leak audit: no dev-set (conv-41/47/48) speaker names, pet names, or scenario
    vocabulary may appear in non-test source (prompts, stopword lists, regexes)."""
    import re
    from pathlib import Path

    pkg = Path(__file__).resolve().parents[1]
    forbidden = [
        'john', 'maria', 'james', 'jolene', 'deborah', 'alice', 'bob', 'samantha',
        'coco', 'shadow', 'daisy', 'rowing', 'voice notes', 'audio journal', 'audio-journal',
        'scented', 'fellowship', 'creek', 'trail distance', 'no-dogs', 'band gig',
        'two dogs', 'three dogs', 'mile from', 'pineapple', 'banana', 'sorbet',
        'metal detector', 'skateboard', 'poetry', 'yoga',
        '21 december 2022', 'around august 2022', 'in 2013',
        'the summer of 2022', 'the weekend before 22 july 2023',
    ]
    ds = pkg.parent / 'locomo3_minidev_v3.json'
    if ds.is_file():
        for conv in json.loads(ds.read_text(encoding='utf-8')):
            c = conv['conversation']
            for key in ('speaker_a', 'speaker_b'):
                if c.get(key):
                    forbidden.append(str(c[key]).lower())
    offenders = []
    for py in pkg.glob('*.py'):
        text = py.read_text(encoding='utf-8').lower()
        for tok in set(forbidden):
            if re.search(rf'(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])', text):
                offenders.append((py.name, tok))
    assert not offenders, f'dev-set hardcoding found: {offenders}'

    # Also verify no date-format example quoted in build_reader_messages coincides with any
    # reference answer in locomo3_source.json.
    src_ds = pkg.parent / 'locomo3_source.json'
    if src_ds.is_file():
        from dual_retriever import RetrievalResult, build_reader_messages
        dummy = RetrievalResult(
            question='When?', query_day=0.0, is_historical=False,
            scoped_overrides=(), active_baseline=(), archived_history=(), formatted_context='',
        )
        sys_prompt = build_reader_messages('When?', dummy)[0]['content']
        m_eg = re.search(r'\(e\.g\. ([^)]+)\)', sys_prompt)
        assert m_eg is not None
        date_examples = [s.lower() for s in re.findall(r'"([^"]+)"', m_eg.group(1))]
        assert date_examples
        ref_answers = {
            str(qa['answer']).strip().lower()
            for conv in json.loads(src_ds.read_text(encoding='utf-8'))
            for qa in conv.get('qa', [])
            if 'answer' in qa
        }
        leaked_dates = [ex for ex in date_examples if ex in ref_answers]
        assert not leaked_dates, f'Reader date examples coincide with LoCoMo answers: {leaked_dates}'


def _budget_item(item_id, speaker, statement, vector):
    return AtomicSummaryItem(item_id=item_id, speaker=speaker, stmt=statement,
                             embedding=vector, status='Active', valid_start_day=0)


def test_ripple_respects_subject_ownership_even_when_reporter_matches():
    cfg = DualAxisConfig()
    tree = TemporalTree()
    gate = BeliefGate(cfg, tree, EventHierarchy(cfg))
    vec = _basis_vec(0)
    event = AtomicLeaf(leaf_id='source', speaker='Uma', text='Uma lost access to the studio.',
                       timestamp_days=5, session_id=2, dia_id='D2:1', embedding=vec,
                       certainty_label='Factual_Action')
    cluster = EventCluster(cluster_id='c', domain='work', centroid=vec, start_day=5,
                           boundary_type='Permanent_Shift', leaf_ids=['source'])
    for item_id, speaker, text in [
        ('own', 'Uma', 'Uma rehearses at the studio.'),
        ('joint', 'Ivo', 'Ivo and Uma rehearse together at the studio.'),
        ('other', 'Ivo', 'Ivo rehearses alone.'),
        ('reported', 'Uma', 'Uma finds it reassuring that Ivo rehearses alone.'),
        ('same-subject', 'Ivo', 'Uma rehearses alone.'),
    ]:
        tree.items[item_id] = _budget_item(item_id, speaker, text, vec)
    gate._known_speakers.update(item.speaker for item in tree.items.values())
    targets, _ = asyncio.run(gate._run_channel_b_ripple(event, cluster))
    assert set(targets) == {'own', 'joint', 'same-subject'}
    assert not tree.items['reported'].constraints and not tree.items['other'].constraints


def test_ripple_companion_never_swallows_same_turn_independent_revision(monkeypatch):
    from event_hierarchy import EventAttachResult

    def run(ablation):
        cfg = get_config(ablation)
        tree = TemporalTree()
        events = EventHierarchy(cfg)
        gate = BeliefGate(cfg, tree, events, nli_scorer=RuleMockNLI(
            rules=[('nightly', 'weekly', (0.01, 0.98)), ('access withdrawn', 'books the studio', (0.01, 0.98))]))
        vec = _basis_vec(0)
        tree.items['schedule'] = _budget_item('schedule', 'Uma', 'Uma calibrates weekly.', vec)
        tree.items['studio'] = _budget_item('studio', 'Uma', 'Uma books the studio.', vec)
        async def attach(leaf, **kwargs):
            cluster = EventCluster(cluster_id=leaf.leaf_id, domain='general', summary='Access withdrawn.', centroid=vec,
                                   start_day=5, boundary_type='Permanent_Shift', leaf_ids=[leaf.leaf_id])
            return EventAttachResult(cluster, 1.0, True, False)
        monkeypatch.setattr(events, 'ingest_leaf', attach)
        base = AtomicLeaf(leaf_id='shift', speaker='Uma', text='Uma lost the studio lease.',
                          timestamp_days=5, session_id=2, dia_id='D2:1', embedding=vec,
                          certainty_label='Factual_Action')
        first = asyncio.run(gate.process_leaf(base))
        second = asyncio.run(gate.process_leaf(base.model_copy(
            update={'leaf_id': 'schedule-change', 'text': 'Uma calibrates nightly.'})))
        assert bool(first.patch_ids) == cfg.evolution.enable_ripple
        return second.route, second.archived_item_ids
    assert run('main') == run('wo_ripple_materialization') == ('REVISE', ['schedule'])


def test_active_override_is_last_before_question_only_inside_window():
    from dual_retriever import build_reader_messages

    cfg = DualAxisConfig()
    tree, events = TemporalTree(), EventHierarchy(cfg)
    vec = _basis_vec(0)
    item = _budget_item('base', 'Uma', 'Uma records readings digitally.', vec)
    tree.items[item.item_id] = item
    tree.scoped_items['scope'] = item.model_copy(update={'item_id': 'scope', 'scope_cluster_id': 'window',
                                                         'stmt': 'Uma records readings on paper.'})
    events.clusters['window'] = EventCluster(cluster_id='window', domain='general', start_day=2,
                                             end_day=4, centroid=vec, boundary_type='Bounded_Temporary')
    tree.items['old'] = item.model_copy(update={'item_id': 'old', 'status': 'Archived', 'valid_end_day': 1})
    for day, active in [(3, True), (5, False)]:
        question = 'How were readings recorded previously?'
        result = DualRetriever(cfg).retrieve(question, day, tree, events, query_embedding=vec)
        prompt = build_reader_messages(question, result)[1]['content']
        assert ('[ACTIVE TEMPORARY OVERRIDE' in prompt) == active
        if active:
            assert prompt.index('[ACTIVE BASELINE]') < prompt.index('[ARCHIVED HISTORY') < prompt.index('[ACTIVE TEMPORARY OVERRIDE')
            assert prompt.split('temporarily replaces.')[1].strip() == f'Question: {question}'


def test_uniform_baseline_render_budget_preserves_named_detail():
    assert get_config().hparams.baseline_render_limit == 36
    cfg = get_config(hparams={'baseline_render_limit': 8})
    tree, events = TemporalTree(), EventHierarchy(cfg)
    vec = _basis_vec(0, 32)
    for i in range(20):
        text = 'Archive record for Zephyr.' if i == 19 else f'Instrument record {i}.'
        tree.items[str(i)] = _budget_item(str(i), 'Uma', text, _vec_with_cosine(vec, 0.7 - 0.01*i, i+1))
    for q, cap in [('Which record describes Zephyr?', 8), ('Which record described Zephyr previously?', 8)]:
        ret = DualRetriever(cfg).retrieve(q, 3, tree, events, query_embedding=vec)
        assert len(ret.active_baseline) == cap
        assert ret.formatted_context.count('recorded ') == cap
        assert 'Archive record for Zephyr.' in ret.formatted_context

    # Distinct low-score candidates may fill unused slots at either checkpoint.
    for key in list(tree.items)[3:]:
        tree.items[key].embedding = _basis_vec(int(key)+1, 32)
    ret = DualRetriever(cfg).retrieve('Which instrument?', 3, tree, events, query_embedding=vec)
    assert len(ret.active_baseline) == 8


def test_conditional_second_hop_observes_subject_checkpoint_and_provenance():
    from dual_retriever import ScoredMemoryEntry

    query = _basis_vec(0)
    class Encoder:
        def encode_query(self, texts):
            assert texts == ['the seal is verified']
            return [query]
    tree = TemporalTree()
    cfg = get_config()
    events = EventHierarchy(cfg)
    reader = DualRetriever(cfg, embedder=Encoder())
    rule = _budget_item('rule', 'Ivo', 'Ivo may proceed if the seal is verified.', query)
    baseline = (ScoredMemoryEntry(rule, 1, 1),)
    for key, day, owner in [('late', 3, 'Ivo'), ('future', 8, 'Ivo'), ('early', 0, 'Ivo'), ('other', 2, 'Una')]:
        tree.items[key] = _budget_item(key, owner, 'Verification completed.', query).model_copy(
            update={'valid_start_day': day, 'leaf_ids': [key]})
    tree.scoped_items['temporary'] = tree.items['late'].model_copy(update={
        'item_id': 'temporary', 'leaf_ids': ['temp-source'], 'scope_cluster_id': 'scope'})
    events.clusters['scope'] = EventCluster(cluster_id='scope', centroid=query, domain='general',
                                            boundary_type='Bounded_Temporary', start_day=2, end_day=4)
    for day, expected in [(4, {'late', 'temporary'}), (5, {'late'})]:
        output = reader._condition_hops(baseline, tree, events, day)
        assert {it.item_id for it in output[0].condition_evidence} == expected
        context = reader.format_partitioned_context(query_day=day, scoped_overrides=[], active_baseline=output,
                                                    archived_history=[], tree=tree)
        assert 'source late' in context
    ordinary = (ScoredMemoryEntry(tree.items['late'], 1, 1),)
    assert reader._condition_hops(ordinary, tree, events, 5) is ordinary


def test_conditional_premise_entailment_and_bounded_patch_lifetime():
    cfg = get_config()
    vec = _basis_vec(0)
    tree = TemporalTree()
    leaf = AtomicLeaf(leaf_id='event', speaker='Ivo', text='Ivo is away abroad for four days.',
                      timestamp_days=2, session_id=2, dia_id='D2:1', embedding=vec, certainty_label='Factual_Action')
    nli = RuleMockNLI(default_score=(0.98, 0.0))
    events = EventHierarchy(cfg, nli_scorer=nli)
    gate = BeliefGate(cfg, tree, events, nli_scorer=nli)
    tree.items['rule'] = _budget_item('rule', 'Ivo', 'Ivo may delegate if Ivo is abroad.', vec)
    tree.items['other'] = _budget_item('other', 'Ivo', 'Ivo collects stamps.', vec)
    cluster = EventCluster(cluster_id='scope', domain='general', centroid=vec, start_day=2, end_day=6,
                           boundary_type='Bounded_Temporary', leaf_ids=['event'])
    from event_hierarchy import EventAttachResult
    async def attach(*args, **kwargs):
        return EventAttachResult(cluster, 1.0, True, False)
    events.ingest_leaf = attach
    events.clusters[cluster.cluster_id] = cluster
    log = asyncio.run(gate.process_leaf(leaf))
    assert log.trigger_b and len(log.patch_ids) == 1
    assert not tree.items['other'].constraints
    assert [(leaf.text, 'Ivo is abroad')] in nli.calls
    reader = DualRetriever(cfg)
    for day, visible in [(1, False), (2, True), (6, True), (7, False)]:
        ret = reader.retrieve('Can Ivo delegate?', day, tree, events, query_embedding=vec)
        assert ('[ACTIVE CONSTRAINT FROM EVENT' in ret.formatted_context) == visible


def test_override_admits_relevant_topic_and_marks_only_contradiction():
    cfg = get_config()
    vec = _basis_vec(0)
    nli = RuleMockNLI(rules=[('only vertically', 'only horizontally', (0.01, 0.98))])
    reader = DualRetriever(cfg)
    tree = TemporalTree()
    events = EventHierarchy(cfg, nli_scorer=nli)
    for key, statement, embedding in [('base', 'Ivo measures only horizontally.', vec),
                                       ('compatible', 'Ivo labels the measurements.', _vec_with_cosine(vec, .80, 1))]:
        tree.items[key] = _budget_item(key, 'Ivo', statement, embedding)
    for key, text, emb in [('on', 'Ivo measures only vertically.', vec),
                            ('off', 'Ivo inventories folders.', _basis_vec(2))]:
        tree.scoped_items[key] = _budget_item(key, 'Ivo', text, emb).model_copy(
            update={'scope_cluster_id': 'window', 'valid_start_day': 2})
    events.clusters['window'] = EventCluster(cluster_id='window', domain='general', centroid=vec,
                                              start_day=2, end_day=4, boundary_type='Bounded_Temporary')
    result = reader.retrieve('How does Ivo measure?', 3, tree, events, query_embedding=vec)
    assert [e.item.item_id for e in result.scoped_overrides] == ['on']
    assert [e.item.item_id for e in result.active_baseline if e.tag == 'TEMPORARILY OVERRIDDEN'] == ['base']
    assert result.formatted_context.count('[TEMPORARILY OVERRIDDEN]') == 1


def test_v161_source_turn_prerequisite_and_moderate_scoped_override():
    from condition_rules import prerequisite
    from dual_retriever import build_reader_messages
    from event_hierarchy import build_cluster_classification_messages

    # 1. Restored v1.5 concrete Permanent_Shift cues alongside v1.6 asset/status clauses
    cls_prompt = build_cluster_classification_messages(['Sample statement.'], session_day=1.0)[0]['content']
    assert 'medical/allergy diagnosis' in cls_prompt
    assert 'gaining or losing a family member or pet' in cls_prompt
    assert 'inoperable' in cls_prompt

    # 2. Restrictive-recipient eligibility & multi-sentence retrospective 'when' safety
    assert prerequisite('The center offers a household pass to couples who live together.') == 'couples who live together'
    assert prerequisite('When Ivo visited last month, the hall was quiet. Ivo can apply next term.') == ''
    assert prerequisite(
        'Ivo: They keep two rosters. You join the gold roster if you have led a seminar, otherwise the silver roster.'
    ) == 'you have led a seminar'

    # 3. _condition_hops extracts rule from safe source turn and renders premise text even when in baseline
    q_vec = _basis_vec(0, 16)
    cond_vec = _basis_vec(1, 16)

    class DualEncoder:
        def encode_query(self, texts):
            assert texts == ['you have led a seminar']
            return [cond_vec]

    cfg = get_config()
    tree = TemporalTree()
    events = EventHierarchy(cfg)
    reader = DualRetriever(cfg, embedder=DualEncoder())

    leaf_rule = AtomicLeaf(
        leaf_id='l_rule', sample_id='s', speaker='Ivo',
        text='Ivo is on the silver roster for speaker night.',
        timestamp_days=1.0, session_id=1, dia_id='D1:2', embedding=q_vec,
        certainty_label='Factual_Action',
    )
    leaf_sat = AtomicLeaf(
        leaf_id='l_sat', sample_id='s', speaker='Ivo',
        text='Ivo led an online seminar for engineers.',
        timestamp_days=4.0, session_id=3, dia_id='D3:4',
        embedding=_vec_with_cosine(cond_vec, 0.48, ortho_axis=2),
        certainty_label='Factual_Action',
    )
    tree.leaves['l_rule'] = leaf_rule
    tree.leaves['l_sat'] = leaf_sat
    tree.turn_texts[(1, 'D1:2')] = (
        'Ivo: They keep two rosters. You join the gold roster if you have led a seminar, '
        'otherwise it is the silver roster. Ivo is on silver for now.'
    )
    tree.items['rule_item'] = _budget_item('rule_item', 'Ivo', leaf_rule.text, q_vec).model_copy(
        update={'valid_start_day': 1.0, 'leaf_ids': ['l_rule']}
    )
    tree.items['sat_item'] = _budget_item('sat_item', 'Ivo', leaf_sat.text, leaf_sat.embedding).model_copy(
        update={'valid_start_day': 4.0, 'leaf_ids': ['l_sat']}
    )
    # Multi-clause scoped override with realistic moderate cosine (0.39) vs off-topic override (0.20)
    tree.scoped_items['mod_on'] = _budget_item(
        'mod_on', 'Ivo', 'Ivo leaves equipment at home and walks along the shore during roster week.',
        _vec_with_cosine(q_vec, 0.39, ortho_axis=3),
    ).model_copy(update={'scope_cluster_id': 'w1', 'valid_start_day': 3.0})
    tree.scoped_items['mod_off'] = _budget_item(
        'mod_off', 'Ivo', 'Ivo organizes kitchen shelves.',
        _vec_with_cosine(q_vec, 0.20, ortho_axis=4),
    ).model_copy(update={'scope_cluster_id': 'w1', 'valid_start_day': 3.0})
    events.clusters['w1'] = EventCluster(
        cluster_id='w1', domain='general', centroid=q_vec,
        start_day=3.0, end_day=6.0, boundary_type='Bounded_Temporary',
    )

    res = reader.retrieve('Which roster applies to Ivo?', 5.0, tree, events, query_embedding=q_vec)
    assert [e.item.item_id for e in res.scoped_overrides] == ['mod_on']
    assert '[Later premise evidence, day 4.0, source D3:4]: Ivo led an online seminar for engineers.' in res.formatted_context
    reader_sys = build_reader_messages('Which roster applies to Ivo?', res)[0]['content']
    assert '[Later premise evidence' in reader_sys and '[TEMPORARILY OVERRIDDEN]' in reader_sys

    # 4. wo_ripple_materialization (enable_ripple=False) also disables read-time _condition_hops
    cfg_no_rip = get_config('wo_ripple_materialization')
    reader_no_rip = DualRetriever(cfg_no_rip, embedder=DualEncoder())
    res_no_rip = reader_no_rip.retrieve('Which roster applies to Ivo?', 5.0, tree, events, query_embedding=q_vec)
    assert '[Later premise evidence' not in res_no_rip.formatted_context


def test_revise_archive_skips_redundant_channel_b_patches(monkeypatch):
    from event_hierarchy import EventAttachResult

    cfg = get_config('main')
    tree = TemporalTree()
    nli = RuleMockNLI(
        rules=[
            ('herbal tea instead', 'drinks espresso daily', (0.01, 0.97)),
            ('caffeine shift summary', 'reads novels nightly', (0.01, 0.85)),
        ]
    )
    events = EventHierarchy(cfg, nli_scorer=nli)
    gate = BeliefGate(cfg, tree, events, nli_scorer=nli)
    vec = _basis_vec(0)
    tree.items['drink'] = _budget_item('drink', 'Uma', 'Uma drinks espresso daily.', vec).model_copy(
        update={'domain': 'diet'}
    )
    tree.items['bystander'] = _budget_item('bystander', 'Uma', 'Uma reads novels nightly.', vec).model_copy(
        update={'domain': 'hobby'}
    )

    async def attach(leaf, **kwargs):
        cl = EventCluster(
            cluster_id='c_rev', domain='diet', summary='Caffeine shift summary.',
            centroid=vec, start_day=5.0, boundary_type='Permanent_Shift', leaf_ids=[leaf.leaf_id],
        )
        return EventAttachResult(cl, 1.0, True, False)

    monkeypatch.setattr(events, 'ingest_leaf', attach)
    rev_leaf = AtomicLeaf(
        leaf_id='l_rev', speaker='Uma', text='Uma switched to herbal tea instead of espresso.',
        timestamp_days=5.0, session_id=2, dia_id='D2:1', embedding=vec, certainty_label='Factual_Action',
    )
    log = asyncio.run(gate.process_leaf(rev_leaf))
    assert log.route == 'REVISE' and log.archived_item_ids == ['drink']
    assert not log.trigger_b and not log.patch_ids
    assert not tree.items['bystander'].constraints
