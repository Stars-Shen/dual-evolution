"""Horizontal Event Cluster Hierarchy (spec v1.1 §2.3, §3.1, §3.3, §3.7).

Implements:
1. Online O(K) incremental leaf attachment with L2-normalised centroid updates.
2. Single-pass Qwen3-8B micro-classification (``enable_thinking=False`` + Guided Decoding)
   producing ``boundary_type`` (``Bounded_Temporary | Permanent_Shift | Ongoing_Routine``),
   canonical life ``domain``, concise ``cluster_summary``, and deterministic scalar time
   window ``[start_day, end_day]`` for ``Bounded_Temporary`` clusters.
3. Cross-domain cluster salience ``Psi(C_k)`` (Eq. 7) and event-axis causal anchoring
   ``E_event(u_new, C_k)`` (Eq. 8) with boundary isolation gate ``I_bounded(C_k)``.
4. Local lazy 2-Means split (Eq. 13) triggered only when ``|C_k| >= N_min`` and internal
   semantic dispersion ``Var(C_k) > theta_var`` or NLI contradiction rate ``CR(C_k) > theta_cr``.
5. Shared local ``DeBERTa-v3-large`` batched NLI scorer + SQLite pair cache.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Set, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

try:
    from .config import BOUNDARY_TYPES, DualAxisConfig, HyperParams, NLIConfig
    from .schema import AtomicLeaf, BoundaryType, EventCluster
    from .stage1_preprocess import (
        AsyncLLMClient,
        EmbeddingEncoder,
        _assert_live_models_allowed,
        ensure_l2_normalized,
        parse_locomo_datetime,
    )
except ImportError:
    from config import BOUNDARY_TYPES, DualAxisConfig, HyperParams, NLIConfig
    from schema import AtomicLeaf, BoundaryType, EventCluster
    from stage1_preprocess import (
        AsyncLLMClient,
        EmbeddingEncoder,
        _assert_live_models_allowed,
        ensure_l2_normalized,
        parse_locomo_datetime,
    )


CANONICAL_DOMAINS: Tuple[str, ...] = (
    'diet',
    'work',
    'residence',
    'household',
    'travel',
    'health',
    'social',
    'hobby',
    'general',
)

# Refresh cluster summary/boundary when cluster size hits power-of-two milestones.
_EXPANSION_MILESTONES = frozenset({2, 4, 8, 16, 32})

_MONTH_NAMES = {
    'january': 1, 'jan': 1,
    'february': 2, 'feb': 2,
    'march': 3, 'mar': 3,
    'april': 4, 'apr': 4,
    'may': 5,
    'june': 6, 'jun': 6,
    'july': 7, 'jul': 7,
    'august': 8, 'aug': 8,
    'september': 9, 'sep': 9, 'sept': 9,
    'october': 10, 'oct': 10,
    'november': 11, 'nov': 11,
    'december': 12, 'dec': 12,
}

# Explicit English date-window patterns:
# 1) Month-first: "from July 7 through July 18", "from April 23 through May 3"
_DATE_SPAN_MD_RE = re.compile(
    r'\bfrom\s+([A-Za-z]+)\s+(\d{1,2})(?:,?\s*(\d{4}))?\s+'
    r'(?:through|to|until|-|–)\s+'
    r'(?:([A-Za-z]+)\s+)?(\d{1,2})(?:,?\s*(\d{4}))?\b',
    flags=re.IGNORECASE,
)
# 2) Day-first (LoCoMo style): "from 8 May through 18 May, 2023"
_DATE_SPAN_DM_RE = re.compile(
    r'\bfrom\s+(\d{1,2})\s+([A-Za-z]+)(?:,?\s*(\d{4}))?\s+'
    r'(?:through|to|until|-|–)\s+'
    r'(\d{1,2})\s+([A-Za-z]+)(?:,?\s*(\d{4}))?\b',
    flags=re.IGNORECASE,
)
_UNTIL_MD_RE = re.compile(
    r'\b(?:until|through|by)\s+([A-Za-z]+)\s+(\d{1,2})(?:,?\s*(\d{4}))?\b',
    flags=re.IGNORECASE,
)
_UNTIL_DM_RE = re.compile(
    r'\b(?:until|through|by)\s+(\d{1,2})\s+([A-Za-z]+)(?:,?\s*(\d{4}))?\b',
    flags=re.IGNORECASE,
)
_NUM_PATTERN = (
    r'a\s+couple\s+of|a\s+few|a|an|one|two|three|four|five|six|seven|eight|nine|ten|'
    r'eleven|twelve|fourteen|fifteen|twenty|thirty|\d+'
)
_DURATION_PREP_RE = re.compile(
    rf'\b(?:for|over|within|staying|away)\s+(?:the\s+next\s+|another\s+|about\s+)?'
    rf'({_NUM_PATTERN})\s+(day|days|week|weeks|month|months)\b',
    flags=re.IGNORECASE,
)
_DURATION_NEXT_RE = re.compile(
    rf'\b(?:the\s+)?next\s+({_NUM_PATTERN})\s+(day|days|week|weeks|month|months)\b',
    flags=re.IGNORECASE,
)
_DURATION_HYPHEN_RE = re.compile(
    rf'\b({_NUM_PATTERN})-(day|week|month)\b|\b(day|week|month)-long\b',
    flags=re.IGNORECASE,
)
_RETROSPECTIVE_PERFECT_FOR_RE = re.compile(
    rf'\b(?:has|have|had)\s+(?:been\s+\w+ing|worked|lived|played|practiced|known|owned|used|volunteered)\b'
    rf'[^.;!?]*?\bfor\s+(?:about\s+)?({_NUM_PATTERN})\s+(day|days|week|weeks|month|months)\b',
    flags=re.IGNORECASE,
)
_FUTURE_BOUNDED_CUE_RE = re.compile(
    r'\b(?:for\s+the\s+next|for\s+another|next\s+\w+\s+(?:day|days|week|weeks|month|months)|'
    r'until|through|temporary|temporarily|while\s+it\'?s|repair\w*|doctor\s+said)\b',
    flags=re.IGNORECASE,
)
_CN_DURATION_RE = re.compile(
    r'(?:住|待|出差|持续|为期|休养|维修|暂住)?([一二两三四五六七八九十\d]+)\s*(?:个)?(天|日|周|星期|礼拜|月)'
)
_WORD_NUM = {
    'a': 1, 'an': 1, 'one': 1, 'a couple of': 2, 'two': 2, 'a few': 3, 'three': 3,
    'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
    'eleven': 11, 'twelve': 12, 'fourteen': 14, 'fifteen': 15, 'twenty': 20, 'thirty': 30,
}
_CN_NUM = {
    '一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5,
    '六': 6, '七': 7, '八': 8, '九': 9, '十': 10,
}


# --------------------------------------------------------------------------- #
# Local DeBERTa-v3-large NLI scorer + persistent SQLite pair cache
# --------------------------------------------------------------------------- #
class NLIScorer(Protocol):
    """Batched NLI scorer returning ``(p_entail, p_contra)`` per ``(premise, hypothesis)``."""

    def score_pairs(self, pairs: Sequence[Tuple[str, str]]) -> List[Tuple[float, float]]: ...


class NLICacheStore:
    """SQLite cache for deterministic local NLI pair probabilities."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        with self._conn:
            self._conn.execute('PRAGMA journal_mode=WAL;')
            self._conn.execute('PRAGMA synchronous=NORMAL;')
            self._conn.execute(
                '''
                CREATE TABLE IF NOT EXISTS nli_pair_cache (
                    pair_hash TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    p_entail REAL NOT NULL,
                    p_contra REAL NOT NULL,
                    created_at REAL NOT NULL
                )
                '''
            )

    @staticmethod
    def _hash(model_id: str, premise: str, hypothesis: str) -> str:
        blob = json.dumps([model_id, premise, hypothesis], ensure_ascii=False, separators=(',', ':'))
        return hashlib.sha256(blob.encode('utf-8')).hexdigest()

    def get_many(
        self,
        model_id: str,
        pairs: Sequence[Tuple[str, str]],
    ) -> Dict[int, Tuple[float, float]]:
        out: Dict[int, Tuple[float, float]] = {}
        for idx, (prem, hyp) in enumerate(pairs):
            key = self._hash(model_id, prem, hyp)
            row = self._conn.execute(
                'SELECT p_entail, p_contra FROM nli_pair_cache WHERE pair_hash = ?',
                (key,),
            ).fetchone()
            if row is not None:
                out[idx] = (float(row[0]), float(row[1]))
        return out

    def put_many(
        self,
        model_id: str,
        pairs: Sequence[Tuple[str, str]],
        scores: Sequence[Tuple[float, float]],
    ) -> None:
        now = time.time()
        rows = [
            (self._hash(model_id, prem, hyp), model_id, float(pe), float(pc), now)
            for (prem, hyp), (pe, pc) in zip(pairs, scores)
        ]
        if not rows:
            return
        with self._conn:
            self._conn.executemany(
                '''
                INSERT OR REPLACE INTO nli_pair_cache
                    (pair_hash, model_id, p_entail, p_contra, created_at)
                VALUES (?, ?, ?, ?, ?)
                ''',
                rows,
            )

    def close(self) -> None:
        self._conn.close()


class DebertaNLIClassifier:
    """Lazy local ``cross-encoder/nli-deberta-v3-large`` batched scorer with SQLite caching."""

    def __init__(
        self,
        cfg: NLIConfig,
        *,
        cache_db_path: Optional[Path] = None,
    ) -> None:
        self.cfg = cfg
        self._cache = NLICacheStore(cache_db_path) if cache_db_path is not None else None
        self._tokenizer: Any = None
        self._model: Any = None
        self._entail_idx: int = 1
        self._contra_idx: int = 0

    def _resolve_device(self) -> str:
        import torch

        if self.cfg.device != 'auto':
            return self.cfg.device
        if torch.cuda.is_available():
            for dev_idx in range(torch.cuda.device_count()):
                try:
                    free_bytes, _ = torch.cuda.mem_get_info(dev_idx)
                    if free_bytes >= int(1.5 * 1024 ** 3):
                        return f'cuda:{dev_idx}'
                except Exception:
                    continue
        return 'cpu'

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        _assert_live_models_allowed('DebertaNLIClassifier')
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._resolved_device = self._resolve_device()
        if self._resolved_device == 'cpu':
            torch.set_num_threads(max(1, int(self.cfg.cpu_threads)))

        source = str(self.cfg.model_path) if self.cfg.model_path.exists() else self.cfg.model_id
        self._tokenizer = AutoTokenizer.from_pretrained(source)
        dtype = (
            torch.float16
            if (self._resolved_device.startswith('cuda') and self.cfg.use_fp16_on_cuda)
            else torch.float32
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(source, torch_dtype=dtype)
        self._model.to(self._resolved_device)
        self._model.eval()

        id2label = {int(k): str(v).lower() for k, v in self._model.config.id2label.items()}
        label2id = {v: k for k, v in id2label.items()}
        if 'entailment' not in label2id or 'contradiction' not in label2id:
            raise ValueError(f'Unexpected NLI id2label mapping: {id2label}')
        self._entail_idx = label2id['entailment']
        self._contra_idx = label2id['contradiction']

    def score_pairs(self, pairs: Sequence[Tuple[str, str]]) -> List[Tuple[float, float]]:
        if not pairs:
            return []

        cached: Dict[int, Tuple[float, float]] = {}
        if self._cache is not None:
            cached = self._cache.get_many(self.cfg.model_id, pairs)
            if len(cached) == len(pairs):
                return [cached[i] for i in range(len(pairs))]

        self._ensure_loaded()
        import torch

        missing_indices = [i for i in range(len(pairs)) if i not in cached]
        missing_pairs = [pairs[i] for i in missing_indices]
        computed: List[Tuple[float, float]] = []

        with torch.no_grad():
            for start in range(0, len(missing_pairs), self.cfg.batch_size):
                batch = missing_pairs[start:start + self.cfg.batch_size]
                premises = [p for p, _ in batch]
                hypotheses = [h for _, h in batch]
                enc = self._tokenizer(
                    premises,
                    hypotheses,
                    padding=True,
                    truncation=True,
                    max_length=self.cfg.max_length,
                    return_tensors='pt',
                ).to(self._resolved_device)
                logits = self._model(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                for row in probs:
                    computed.append((float(row[self._entail_idx]), float(row[self._contra_idx])))

        if self._cache is not None:
            self._cache.put_many(self.cfg.model_id, missing_pairs, computed)

        results: List[Tuple[float, float]] = [None] * len(pairs)  # type: ignore[list-item]
        for idx, score in cached.items():
            results[idx] = score
        for idx, score in zip(missing_indices, computed):
            results[idx] = score
        return results

    def close(self) -> None:
        if self._cache is not None:
            self._cache.close()


# --------------------------------------------------------------------------- #
# Deterministic vector math & Eqs. (7), (8), (13)
# --------------------------------------------------------------------------- #
def cosine_sim(u: Sequence[float], v: Sequence[float]) -> float:
    a = np.asarray(u, dtype=np.float64)
    b = np.asarray(v, dtype=np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


def l2_normalize_1d(vec: Sequence[float]) -> List[float]:
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError('Cannot normalise near-zero vector')
    return (arr / norm).tolist()


def incremental_centroid_update(
    old_centroid: Sequence[float],
    old_count: int,
    new_vec: Sequence[float],
) -> List[float]:
    if old_count <= 0:
        return l2_normalize_1d(new_vec)
    c = np.asarray(old_centroid, dtype=np.float64) * float(old_count) + np.asarray(new_vec, dtype=np.float64)
    return l2_normalize_1d(c)


def compute_cluster_salience(
    cluster: EventCluster,
    domain_centroids: Mapping[str, Sequence[float]],
    kappa_c: float,
) -> float:
    """Eq. (7): Cross-domain cluster salience Psi(C_k) in [0, 1)."""
    other_domains = [vec for dom, vec in domain_centroids.items() if dom != cluster.domain]
    n_leaves = max(1, len(cluster.leaf_ids))
    size_factor = 1.0 - math.exp(-kappa_c * float(n_leaves))
    if not other_domains:
        return 0.0
    mean_align = sum(max(0.0, cosine_sim(cluster.centroid, d_vec)) for d_vec in other_domains) / len(other_domains)
    return float(min(1.0, max(0.0, mean_align * size_factor)))


def compute_e_event(
    leaf_embedding: Sequence[float],
    cluster: Optional[EventCluster],
    hparams: HyperParams,
    *,
    align_override: Optional[float] = None,
) -> float:
    """Eq. (8): Event-axis causal anchoring E_event(u_new, C_k) with boundary gate I_bounded."""
    if cluster is None or cluster.is_bounded:
        return 0.0
    align = (
        max(0.0, float(align_override))
        if align_override is not None
        else max(0.0, cosine_sim(leaf_embedding, cluster.centroid))
    )
    omega_b = float(hparams.omega[cluster.boundary_type])
    prior_mix = hparams.eta * omega_b + (1.0 - hparams.eta) * float(cluster.salience)
    return float(min(1.0, max(0.0, align * prior_mix)))


def compute_cluster_dispersion(
    cluster_centroid: Sequence[float],
    leaf_embeddings: Sequence[Sequence[float]],
) -> float:
    """Eq. (13) first term: Var(C_k) = (1 / |C_k|) * sum_{u in C_k} (1 - cos(e_u, c_k))."""
    if not leaf_embeddings:
        return 0.0
    return float(
        sum(1.0 - cosine_sim(vec, cluster_centroid) for vec in leaf_embeddings) / len(leaf_embeddings)
    )


def compute_cluster_contradiction_rate(
    leaf_texts: Sequence[str],
    nli_scorer: NLIScorer,
    tau_nli: float,
    *,
    max_window: int = 12,
) -> float:
    """Eq. (13) second term: CR(C_k) = (1 / |P_k|) * sum_{(u,v) in P_k} I(p_contra(u, v) >= tau_nli)."""
    window = leaf_texts[-max_window:] if len(leaf_texts) > max_window else leaf_texts
    n = len(window)
    if n < 2:
        return 0.0
    pairs: List[Tuple[str, str]] = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((window[i], window[j]))
    scores = nli_scorer.score_pairs(pairs)
    hits = sum(1 for _, p_contra in scores if p_contra >= tau_nli)
    return float(hits / len(pairs))


def spherical_two_means(
    embeddings: Sequence[Sequence[float]],
    *,
    max_iter: int = 15,
) -> Tuple[List[int], List[int]]:
    """Deterministic 2-Means on unit vectors initialised from the farthest pair."""
    mat = np.asarray(ensure_l2_normalized(embeddings), dtype=np.float64)
    n = mat.shape[0]
    if n < 2:
        return list(range(n)), []

    sim = mat @ mat.T
    np.fill_diagonal(sim, 2.0)
    flat_idx = int(np.argmin(sim))
    seed_a, seed_b = divmod(flat_idx, n)
    if seed_a == seed_b:
        seed_a, seed_b = 0, n - 1

    c_a = mat[seed_a].copy()
    c_b = mat[seed_b].copy()
    group_a: List[int] = []
    group_b: List[int] = []

    for _ in range(max_iter):
        sim_a = mat @ c_a
        sim_b = mat @ c_b
        new_a = [i for i in range(n) if sim_a[i] >= sim_b[i]]
        new_b = [i for i in range(n) if sim_a[i] < sim_b[i]]
        if not new_a or not new_b:
            # Fallback: split around median similarity to seed_a.
            order = np.argsort(sim_a)
            mid = n // 2
            new_a = sorted(order[mid:].tolist())
            new_b = sorted(order[:mid].tolist())
            group_a, group_b = new_a, new_b
            break
        if new_a == group_a and new_b == group_b:
            break
        group_a, group_b = new_a, new_b
        c_a = mat[group_a].mean(axis=0)
        c_a /= max(1e-12, float(np.linalg.norm(c_a)))
        c_b = mat[group_b].mean(axis=0)
        c_b /= max(1e-12, float(np.linalg.norm(c_b)))

    return group_a, group_b


# --------------------------------------------------------------------------- #
# Deterministic + LLM Bounded_Temporary time window extraction
# --------------------------------------------------------------------------- #
def _parse_cn_int(token: str) -> Optional[int]:
    t = token.strip()
    if t.isdigit():
        return int(t)
    if t in _CN_NUM:
        return _CN_NUM[t]
    if t.startswith('十') and len(t) == 2 and t[1] in _CN_NUM:
        return 10 + _CN_NUM[t[1]]
    if t.endswith('十') and len(t) == 2 and t[0] in _CN_NUM:
        return _CN_NUM[t[0]] * 10
    if len(t) == 3 and t[1] == '十' and t[0] in _CN_NUM and t[2] in _CN_NUM:
        return _CN_NUM[t[0]] * 10 + _CN_NUM[t[2]]
    return None


def _parse_flexible_end_datetime(raw: str, default_year: int) -> Optional[datetime]:
    """Parse ISO ('2023-05-18'), LoCoMo ('1:56 pm on 8 May, 2023'), '18 May, 2023', or 'May 18, 2023'."""
    text = raw.strip()
    if not text or text.lower() in ('null', 'none', 'n/a', 'unknown'):
        return None
    try:
        dt = parse_locomo_datetime(text.rstrip('Z'))
        return dt.replace(hour=23, minute=59, second=59)
    except ValueError:
        pass
    cleaned = text.replace(',', ' ')
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    for fmt in ('%d %B %Y', '%d %b %Y', '%B %d %Y', '%b %d %Y'):
        try:
            return datetime.strptime(cleaned, fmt).replace(hour=23, minute=59, second=59)
        except ValueError:
            continue
    for fmt in ('%d %B', '%d %b', '%B %d', '%b %d'):
        try:
            return datetime.strptime(f'{cleaned} {default_year}', f'{fmt} %Y').replace(
                hour=23, minute=59, second=59
            )
        except ValueError:
            continue
    return None


def parse_explicit_window_days(
    texts: Sequence[str],
    *,
    session_day: float,
    conversation_start_dt: Optional[datetime] = None,
    session_dt: Optional[datetime] = None,
) -> Optional[Tuple[float, float]]:
    """Deterministically parse explicit date windows ('from July 7 through July 18',
    'from 8 May through 18 May, 2023') or durations ('for one week', 'for ten days',
    '10-day', '住一周', '出差十天') into scalar ``(start_day, end_day)``."""
    joined = ' '.join(texts)
    ref_year = session_dt.year if session_dt is not None else (
        (conversation_start_dt + timedelta(days=session_day)).year
        if conversation_start_dt is not None
        else 2023
    )

    # 1) Explicit calendar span (Month-Day or Day-Month)
    if conversation_start_dt is not None:
        m_md = _DATE_SPAN_MD_RE.search(joined)
        if m_md:
            m1_s, d1_s, y1_s, m2_s, d2_s, y2_s = m_md.groups()
            m1 = _MONTH_NAMES.get(m1_s.lower())
            m2 = _MONTH_NAMES.get((m2_s or m1_s).lower())
            if m1 and m2:
                y1 = int(y1_s) if y1_s else ref_year
                y2 = int(y2_s) if y2_s else (y1 + 1 if m2 < m1 else y1)
                try:
                    dt_s = datetime(y1, m1, int(d1_s), 0, 0, 0)
                    dt_e = datetime(y2, m2, int(d2_s), 23, 59, 59)
                    s_day = max(0.0, (dt_s - conversation_start_dt).total_seconds() / 86400.0)
                    e_day = max(s_day, (dt_e - conversation_start_dt).total_seconds() / 86400.0)
                    return (min(session_day, s_day), e_day)
                except ValueError:
                    pass

        m_dm = _DATE_SPAN_DM_RE.search(joined)
        if m_dm:
            d1_s, m1_s, y1_s, d2_s, m2_s, y2_s = m_dm.groups()
            m1 = _MONTH_NAMES.get(m1_s.lower())
            m2 = _MONTH_NAMES.get(m2_s.lower())
            if m1 and m2:
                y1 = int(y1_s) if y1_s else ref_year
                y2 = int(y2_s) if y2_s else (y1 + 1 if m2 < m1 else y1)
                try:
                    dt_s = datetime(y1, m1, int(d1_s), 0, 0, 0)
                    dt_e = datetime(y2, m2, int(d2_s), 23, 59, 59)
                    s_day = max(0.0, (dt_s - conversation_start_dt).total_seconds() / 86400.0)
                    e_day = max(s_day, (dt_e - conversation_start_dt).total_seconds() / 86400.0)
                    return (min(session_day, s_day), e_day)
                except ValueError:
                    pass

        for until_re, day_first in ((_UNTIL_MD_RE, False), (_UNTIL_DM_RE, True)):
            m_u = until_re.search(joined)
            if m_u:
                g1, g2, y_s = m_u.groups()
                m_str, d_str = (g2, g1) if day_first else (g1, g2)
                m_num = _MONTH_NAMES.get(m_str.lower())
                if m_num:
                    yr = int(y_s) if y_s else ref_year
                    try:
                        dt_e = datetime(yr, m_num, int(d_str), 23, 59, 59)
                        e_day = (dt_e - conversation_start_dt).total_seconds() / 86400.0
                        if e_day >= session_day:
                            return (session_day, e_day)
                    except ValueError:
                        pass

    # 2) Relative English duration ("for one week", "for ten days", "10-day", "week-long")
    # Exclude retrospective present/past-perfect elapsed durations ("has been doing X for a month"),
    # which denote [t - delta, t] history rather than a future temporary override [t, t + delta].
    is_retrospective_elapsed = (
        bool(_RETROSPECTIVE_PERFECT_FOR_RE.search(joined))
        and not bool(_FUTURE_BOUNDED_CUE_RE.search(joined))
    )
    for dur_re in (_DURATION_PREP_RE, _DURATION_NEXT_RE):
        if dur_re is _DURATION_PREP_RE and is_retrospective_elapsed:
            continue
        m_d = dur_re.search(joined)
        if m_d:
            raw_n, unit = m_d.groups()
            norm_n = re.sub(r'\s+', ' ', raw_n.lower().strip())
            count = _WORD_NUM.get(norm_n)
            if count is None and norm_n.isdigit():
                count = int(norm_n)
            if count is not None and count > 0:
                u = unit.lower()
                mult = 7.0 if u.startswith('week') else (30.0 if u.startswith('month') else 1.0)
                return (session_day, session_day + float(count) * mult)

    m_hyph = _DURATION_HYPHEN_RE.search(joined)
    if m_hyph:
        raw_n, unit_a, unit_b = m_hyph.groups()
        if unit_b:
            u = unit_b.lower()
            mult = 7.0 if u == 'week' else (30.0 if u == 'month' else 1.0)
            return (session_day, session_day + mult)
        norm_n = re.sub(r'\s+', ' ', raw_n.lower().strip())
        count = _WORD_NUM.get(norm_n)
        if count is None and norm_n.isdigit():
            count = int(norm_n)
        if count is not None and count > 0:
            u = unit_a.lower()
            mult = 7.0 if u == 'week' else (30.0 if u == 'month' else 1.0)
            return (session_day, session_day + float(count) * mult)

    # 3) Relative Chinese duration ("住一周", "出差十天", "两星期")
    m_cn = _CN_DURATION_RE.search(joined)
    if m_cn:
        n_str, unit_cn = m_cn.groups()
        count = _parse_cn_int(n_str)
        if count is not None and count > 0:
            mult = 7.0 if unit_cn in ('周', '星期', '礼拜') else (30.0 if unit_cn == '月' else 1.0)
            return (session_day, session_day + float(count) * mult)

    return None


class ClusterClassificationOutput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    boundary_type: BoundaryType
    domain: str = Field(min_length=1)
    cluster_summary: str = Field(min_length=1)
    duration_days: Optional[float] = None
    end_date_iso: Optional[str] = None  # optional YYYY-MM-DD when Bounded_Temporary

    @field_validator('duration_days', mode='before')
    @classmethod
    def _sanitize_duration(cls, value: Any) -> Optional[float]:
        if value is None or isinstance(value, bool):
            return None
        try:
            fval = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fval) or fval <= 0.0:
            return None
        return fval


CLUSTER_CLASSIFICATION_JSON_SCHEMA: Dict[str, Any] = {
    'type': 'object',
    'additionalProperties': False,
    'required': ['boundary_type', 'domain', 'cluster_summary', 'duration_days', 'end_date_iso'],
    'properties': {
        'boundary_type': {'type': 'string', 'enum': list(BOUNDARY_TYPES)},
        'domain': {'type': 'string', 'enum': list(CANONICAL_DOMAINS)},
        'cluster_summary': {'type': 'string', 'minLength': 1},
        'duration_days': {'anyOf': [{'type': 'number', 'minimum': 0.0}, {'type': 'null'}]},
        'end_date_iso': {'anyOf': [{'type': 'string'}, {'type': 'null'}]},
    },
}


_PHOTO_SHARE_ONLY_RE = re.compile(
    r'\b(?:shared?\s+a\s+(?:photo|picture)|posing\s+for\s+a\s+(?:photo|picture))\b',
    re.IGNORECASE,
)
_PERMANENT_RULE_WINDOW_RE = re.compile(
    r'\b(?:prohibits?|banned|forbids?|lease)\b',
    re.IGNORECASE,
)


def is_scheduled_bounded_window(
    texts: Sequence[str],
    *,
    session_day: float,
    conversation_start_dt: Optional[datetime] = None,
    session_dt: Optional[datetime] = None,
) -> Optional[Tuple[float, float]]:
    """Return ``(start_day, end_day)`` when ``texts`` state an explicit finite 0.5–60 day
    calendar/duration commitment (Scheduled Bounded Commitment), excluding photo shares
    and long-term prohibitory rules/leases."""
    joined = ' '.join(texts)
    if _PHOTO_SHARE_ONLY_RE.search(joined) or _PERMANENT_RULE_WINDOW_RE.search(joined):
        return None
    win = parse_explicit_window_days(
        texts,
        session_day=session_day,
        conversation_start_dt=conversation_start_dt,
        session_dt=session_dt,
    )
    if win is None:
        return None
    span = win[1] - win[0]
    if 0.5 <= span <= 60.0:
        return win
    return None
_TRANSITION_ARRIVAL_RE = re.compile(
    r'\b(?:allerg\w*|diagnos\w*|injur\w*|prescrib\w*|banned|prohibit\w*|forbid\w*|'
    r'closed|closing|shut\s+down|stopped|stopping|quit|quitting|dropped|abandoned|'
    r'gave\s+up|given\s+up|no\s+longer|anymore|instead\s+of|from\s+now\s+on|'
    r'switched|switching|replaced|replacing|transition\w*|changed\s+to|'
    r'settled\s+into|joined|signed\s+on|hired|promot\w*|resign\w*|laid\s+off|retired|'
    r'moved?\b|moving|rented|relocat\w*|lease|policy|restriction|'
    r'adopted|adopt\w*|goodbye|died|passed\s+away|put\s+down|'
    r'intern(?:ing|ship)|retreat|travel\w*|trip|vacation|visiting|'
    r'malfunction\w*|inoperable|failed|damaged|acquired|transferred|departed|absent|'
    r'authorized|revoked|qualified|disqualified|admitted|withdrawn|repair\w*|broken|fixing|renov\w*|temporary|temporarily)\b'
    r'|(?:辞职|搬家|确诊|过敏|禁止|关闭|停用|放弃|改用|换成|不再|领养|去世|维修|出差|休假|暂时)',
    re.IGNORECASE,
)


class ClusterClsCacheStore:
    """Persistent SQLite cache for deterministic (T=0, thinking=False) cluster micro-classifications."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        with self._conn:
            self._conn.execute('PRAGMA journal_mode=WAL;')
            self._conn.execute('PRAGMA synchronous=NORMAL;')
            self._conn.execute(
                '''
                CREATE TABLE IF NOT EXISTS cluster_cls_cache (
                    req_hash TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    raw_json TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    created_at REAL NOT NULL
                )
                '''
            )

    @staticmethod
    def _hash(model_id: str, messages: Sequence[Mapping[str, str]]) -> str:
        blob = json.dumps([model_id, list(messages)], ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(blob.encode('utf-8')).hexdigest()

    def get(
        self,
        model_id: str,
        messages: Sequence[Mapping[str, str]],
    ) -> Optional[Tuple[str, int, int]]:
        key = self._hash(model_id, messages)
        row = self._conn.execute(
            'SELECT raw_json, prompt_tokens, completion_tokens FROM cluster_cls_cache WHERE req_hash = ?',
            (key,),
        ).fetchone()
        if row is None:
            return None
        return (str(row[0]), int(row[1]), int(row[2]))

    def put(
        self,
        model_id: str,
        messages: Sequence[Mapping[str, str]],
        raw_json: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        key = self._hash(model_id, messages)
        with self._conn:
            self._conn.execute(
                '''
                INSERT OR REPLACE INTO cluster_cls_cache
                    (req_hash, model_id, raw_json, prompt_tokens, completion_tokens, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ''',
                (key, model_id, raw_json, int(prompt_tokens), int(completion_tokens), time.time()),
            )

    def close(self) -> None:
        self._conn.close()


def build_cluster_classification_messages(
    texts: Sequence[str],
    *,
    session_day: float,
    session_date_str: str = '',
) -> List[Dict[str, str]]:
    sys_msg = (
        'Classify the conversational event cluster into strict JSON:\n'
        '- boundary_type:\n'
        '  * "Bounded_Temporary": ONLY events with a clear finite time window or bounded duration '
        'that temporarily alters, pauses, or relocates an ongoing daily habit/routine/schedule, '
        'including a finite cross-day change of physical presence (e.g. item/home repairs from '
        'date A to B, doctor restriction for N days, temporary survey, multi-day trip/retreat). '
        'One-off static past anecdotes, single completed outings, or photo-sharing descriptions '
        'MUST be classified as "Ongoing_Routine", NEVER "Bounded_Temporary".\n'
        '  * "Permanent_Shift": concrete lasting life transition, medical/allergy diagnosis, '
        'building rule ban, closure of a long-used venue or organization, permanent switch/abandonment '
        'of an old habit ("stopped X", "gave up X", "instead of X from now on", "committed to an '
        'ongoing recurring engagement"), moving apartments/cities or moving in together, household '
        'change such as gaining or losing a family member or pet, an asset/vehicle/device becoming '
        'inoperable or newly acquired, attaining a lasting qualification/milestone/release, or '
        'starting a demanding job/internship. Do NOT label vague project setbacks, emotional '
        'remarks, or third-party stories as Permanent_Shift.\n'
        '  * "Ongoing_Routine": open-ended everyday habit, hobby, preference, static anecdote, '
        'photo description, or gradual interest.\n'
        f'- domain: one of {list(CANONICAL_DOMAINS)}.\n'
        '- cluster_summary: concise 1-sentence third-person summary preserving names and dates.\n'
        '- duration_days: numeric duration in days if boundary_type is "Bounded_Temporary" (else null).\n'
        '- end_date_iso: "YYYY-MM-DD" end date if boundary_type is "Bounded_Temporary" and a calendar date '
        'is stated or computable from the session date (else null).'
    )
    user_msg = (
        f'Current session date: {session_date_str or f"day {session_day:.2f}"} (day={session_day:.2f})\n'
        'Cluster statements:\n' + '\n'.join(f'- {t}' for t in texts)
    )
    return [
        {'role': 'system', 'content': sys_msg},
        {'role': 'user', 'content': user_msg},
    ]


# --------------------------------------------------------------------------- #
# EventHierarchy manager
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EventAttachResult:
    cluster: Optional[EventCluster]
    e_event: float
    cluster_created: bool
    cluster_split: bool
    align_cosine: float = 0.0


class EventHierarchy:
    """Online O(K) event cluster hierarchy with lazy 2-Means split."""

    def __init__(
        self,
        cfg: DualAxisConfig,
        *,
        llm_client: Optional[AsyncLLMClient] = None,
        embedder: Optional[EmbeddingEncoder] = None,
        nli_scorer: Optional[NLIScorer] = None,
        conversation_start_dt: Optional[datetime] = None,
        cls_cache: Optional[ClusterClsCacheStore] = None,
    ) -> None:
        self.cfg = cfg
        self._llm = llm_client
        self._embedder = embedder
        self._nli = nli_scorer
        self.conversation_start_dt = conversation_start_dt
        self._cls_cache = cls_cache
        self.clusters: Dict[str, EventCluster] = {}
        self.leaves: Dict[str, AtomicLeaf] = {}
        self._unclassified_cluster_ids: Set[str] = set()
        self._seq = 0
        self.llm_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cache_hits = 0

    def _next_cluster_id(self) -> str:
        self._seq += 1
        return f'evt_{self._seq:04d}'

    def _domain_centroids(self) -> Dict[str, List[float]]:
        grouped: Dict[str, List[np.ndarray]] = {}
        for cluster in self.clusters.values():
            grouped.setdefault(cluster.domain, []).append(np.asarray(cluster.centroid, dtype=np.float64))
        out: Dict[str, List[float]] = {}
        for dom, vecs in grouped.items():
            mean_vec = np.mean(np.stack(vecs, axis=0), axis=0)
            norm = float(np.linalg.norm(mean_vec))
            if norm >= 1e-12:
                out[dom] = (mean_vec / norm).tolist()
        return out

    @property
    def nli_scorer(self) -> Optional[NLIScorer]:
        return self._nli

    def refresh_all_saliences(self) -> None:
        dom_centroids = self._domain_centroids()
        for cid, cluster in list(self.clusters.items()):
            cluster.salience = compute_cluster_salience(
                cluster,
                dom_centroids,
                self.cfg.hparams.kappa_c,
            )

    def _resolve_bounded_window(
        self,
        parsed: ClusterClassificationOutput,
        texts: Sequence[str],
        *,
        start_day: float,
        session_day: float,
        session_date_str: str = '',
    ) -> Tuple[float, float]:
        session_dt: Optional[datetime] = None
        if session_date_str:
            try:
                session_dt = parse_locomo_datetime(session_date_str)
            except ValueError:
                session_dt = None

        explicit = parse_explicit_window_days(
            texts,
            session_day=session_day,
            conversation_start_dt=self.conversation_start_dt,
            session_dt=session_dt,
        )
        if explicit is not None:
            return explicit

        if parsed.end_date_iso and self.conversation_start_dt is not None:
            ref_yr = session_dt.year if session_dt is not None else (
                (self.conversation_start_dt + timedelta(days=session_day)).year
            )
            end_dt = _parse_flexible_end_datetime(parsed.end_date_iso, default_year=ref_yr)
            if end_dt is not None:
                end_day = (end_dt - self.conversation_start_dt).total_seconds() / 86400.0
                if end_day >= start_day:
                    return (start_day, float(end_day))

        fallback_days = float(self.cfg.hparams.default_bounded_window_days)
        if parsed.duration_days is not None and parsed.duration_days > 0:
            return (float(start_day), float(max(start_day, session_day + float(parsed.duration_days))))

        # If the same speaker already opened an explicit Bounded_Temporary window in this exact
        # session (e.g. turn states repair dates in clause 1 and temporary substitute in clause 2),
        # inherit that active window before falling back to default_bounded_window_days.
        for existing in self.clusters.values():
            if (
                existing.is_bounded
                and existing.end_day is not None
                and existing.end_day > session_day + 1e-6
                and abs(existing.start_day - session_day) <= 2.0
            ):
                if any(
                    lid in self.leaves and math.isclose(self.leaves[lid].timestamp_days, session_day, abs_tol=1e-6)
                    for lid in existing.leaf_ids
                ):
                    return (float(existing.start_day), float(existing.end_day))

        return (float(start_day), float(max(start_day, session_day + fallback_days)))

    async def _classify_cluster_texts(
        self,
        texts: Sequence[str],
        *,
        start_day: float,
        session_day: float,
        session_date_str: str = '',
    ) -> Tuple[BoundaryType, str, str, float, Optional[float]]:
        if self._llm is None:
            # Deterministic offline fallback when no LLM is supplied.
            explicit = parse_explicit_window_days(
                texts,
                session_day=session_day,
                conversation_start_dt=self.conversation_start_dt,
            )
            summary = ' '.join(texts)[:300]
            if explicit is not None:
                return ('Bounded_Temporary', 'general', summary, explicit[0], explicit[1])
            return ('Ongoing_Routine', 'general', summary, start_day, None)

        messages = build_cluster_classification_messages(
            texts,
            session_day=session_day,
            session_date_str=session_date_str,
        )
        model_id = self.cfg.llm.model_name
        cached_hit = self._cls_cache.get(model_id, messages) if self._cls_cache is not None else None
        if cached_hit is not None:
            raw_content, _, _ = cached_hit
            self.cache_hits += 1
            parsed = ClusterClassificationOutput.model_validate_json(raw_content)
        else:
            resp = await self._llm.complete_json(
                messages,
                CLUSTER_CLASSIFICATION_JSON_SCHEMA,
                max_tokens=512,
            )
            self.llm_calls += 1
            self.prompt_tokens += resp.prompt_tokens
            self.completion_tokens += resp.completion_tokens
            parsed = ClusterClassificationOutput.model_validate_json(resp.content)
            if self._cls_cache is not None:
                self._cls_cache.put(
                    model_id,
                    messages,
                    resp.content,
                    resp.prompt_tokens,
                    resp.completion_tokens,
                )

        domain = parsed.domain.strip().lower()
        if domain not in CANONICAL_DOMAINS:
            domain = 'general'
        summary = parsed.cluster_summary.strip()

        if parsed.boundary_type == 'Bounded_Temporary':
            joined_txt = ' '.join(texts)
            if (
                _PHOTO_SHARE_ONLY_RE.search(joined_txt)
                and parse_explicit_window_days(
                    texts,
                    session_day=session_day,
                    conversation_start_dt=self.conversation_start_dt,
                ) is None
            ):
                return ('Ongoing_Routine', domain, summary, start_day, None)
            win_start, win_end = self._resolve_bounded_window(
                parsed,
                texts,
                start_day=start_day,
                session_day=session_day,
                session_date_str=session_date_str,
            )
            return ('Bounded_Temporary', domain, summary, win_start, win_end)

        if parsed.boundary_type == 'Ongoing_Routine':
            sess_dt: Optional[datetime] = None
            if session_date_str:
                try:
                    sess_dt = parse_locomo_datetime(session_date_str)
                except ValueError:
                    sess_dt = None
            sched_win = is_scheduled_bounded_window(
                texts,
                session_day=session_day,
                conversation_start_dt=self.conversation_start_dt,
                session_dt=sess_dt,
            )
            if sched_win is not None:
                return ('Bounded_Temporary', domain, summary, sched_win[0], sched_win[1])

        return (parsed.boundary_type, domain, summary, start_day, None)

    async def maybe_lazy_split(
        self,
        cluster_id: str,
        *,
        session_day: float,
        session_date_str: str = '',
    ) -> Optional[Tuple[EventCluster, EventCluster]]:
        """Eq. (13): Local lazy 2-Means split when |C_k| >= N_min and Var > theta_var or CR > theta_cr."""
        cluster = self.clusters.get(cluster_id)
        if cluster is None or len(cluster.leaf_ids) < self.cfg.hparams.n_min:
            return None

        cluster_leaves = [self.leaves[lid] for lid in cluster.leaf_ids if lid in self.leaves]
        if len(cluster_leaves) < self.cfg.hparams.n_min:
            return None

        leaf_vecs = [lf.embedding for lf in cluster_leaves]
        var_ck = compute_cluster_dispersion(cluster.centroid, leaf_vecs)
        should_split = var_ck > self.cfg.hparams.theta_var

        if not should_split and self._nli is not None:
            cr_ck = compute_cluster_contradiction_rate(
                [lf.text for lf in cluster_leaves],
                self._nli,
                self.cfg.hparams.tau_nli,
            )
            should_split = cr_ck > self.cfg.hparams.theta_cr

        if not should_split:
            return None

        idx_a, idx_b = spherical_two_means(leaf_vecs)
        if not idx_a or not idx_b:
            return None

        del self.clusters[cluster_id]
        created_pair: List[EventCluster] = []
        for group_indices in (idx_a, idx_b):
            sub_leaves = [cluster_leaves[i] for i in group_indices]
            sub_mat = np.asarray([lf.embedding for lf in sub_leaves], dtype=np.float64)
            centroid = l2_normalize_1d(sub_mat.mean(axis=0))
            s_day = min(lf.timestamp_days for lf in sub_leaves)
            b_type, dom, summary, w_start, w_end = await self._classify_cluster_texts(
                [lf.text for lf in sub_leaves[-6:]],
                start_day=s_day,
                session_day=session_day,
                session_date_str=session_date_str,
            )
            new_cid = self._next_cluster_id()
            sub_cluster = EventCluster(
                cluster_id=new_cid,
                domain=dom,
                summary=summary,
                centroid=centroid,
                start_day=w_start,
                end_day=w_end,
                boundary_type=b_type,
                salience=0.0,
                leaf_ids=[lf.leaf_id for lf in sub_leaves],
                speaker=sub_leaves[0].speaker,
            )
            self.clusters[new_cid] = sub_cluster
            created_pair.append(sub_cluster)

        self.refresh_all_saliences()
        return (created_pair[0], created_pair[1])

    async def prefetch_session_classifications(
        self,
        leaves: Sequence[AtomicLeaf],
        *,
        session_date_str: str = '',
    ) -> None:
        """Warm ``ClusterClsCacheStore`` concurrently via ``asyncio.gather`` for candidate
        ``Factual_Action`` leaves in a session before sequential ``ingest_leaf`` runs.
        Pure engineering prefetch: mutates zero ``EventHierarchy`` state and preserves
        100% bit-identical sequential attach/window/centroid mathematics."""
        if (
            self._llm is None
            or self._cls_cache is None
            or not self.cfg.evolution.enable_event_axis
            or not leaves
        ):
            return

        sess_dt: Optional[datetime] = None
        if session_date_str:
            try:
                sess_dt = parse_locomo_datetime(session_date_str)
            except ValueError:
                sess_dt = None

        model_id = self.cfg.llm.model_name
        seen_hashes: Set[str] = set()
        pending_msgs: List[List[Dict[str, str]]] = []

        for leaf in leaves:
            if leaf.certainty_label != 'Factual_Action':
                continue
            best_cluster: Optional[EventCluster] = None
            best_sim = -1.0
            for cluster in self.clusters.values():
                if cluster.is_bounded:
                    eff_end = (
                        cluster.end_day
                        if cluster.end_day is not None
                        else (cluster.start_day + float(self.cfg.hparams.default_bounded_window_days))
                    )
                    if leaf.timestamp_days > eff_end + 1e-6:
                        continue
                    if cluster.speaker and leaf.speaker and cluster.speaker != leaf.speaker:
                        continue
                sim = cosine_sim(leaf.embedding, cluster.centroid)
                if sim > best_sim:
                    best_sim = sim
                    best_cluster = cluster

            has_transition_cue = bool(_TRANSITION_ARRIVAL_RE.search(leaf.text))
            has_new_window = (
                parse_explicit_window_days(
                    [leaf.text],
                    session_day=leaf.timestamp_days,
                    conversation_start_dt=self.conversation_start_dt,
                    session_dt=sess_dt,
                )
                is not None
            )
            needs_cls = (
                best_cluster is None
                or best_sim < self.cfg.hparams.tau_attach
                or has_transition_cue
                or has_new_window
                or best_cluster.cluster_id in self._unclassified_cluster_ids
            )
            if not needs_cls:
                continue

            msgs = build_cluster_classification_messages(
                [leaf.text],
                session_day=leaf.timestamp_days,
                session_date_str=session_date_str,
            )
            h = self._cls_cache._hash(model_id, msgs)
            if h in seen_hashes or self._cls_cache.get(model_id, msgs) is not None:
                continue
            seen_hashes.add(h)
            pending_msgs.append(msgs)

        if not pending_msgs:
            return

        async def _warm_one(msgs: List[Dict[str, str]]) -> Tuple[List[Dict[str, str]], Any]:
            resp = await self._llm.complete_json(  # type: ignore[union-attr]
                msgs,
                CLUSTER_CLASSIFICATION_JSON_SCHEMA,
                max_tokens=512,
            )
            ClusterClassificationOutput.model_validate_json(resp.content)
            return msgs, resp

        results = await asyncio.gather(*(_warm_one(m) for m in pending_msgs))
        for msgs, resp in results:
            self.llm_calls += 1
            self.prompt_tokens += resp.prompt_tokens
            self.completion_tokens += resp.completion_tokens
            self._cls_cache.put(
                model_id,
                msgs,
                resp.content,
                resp.prompt_tokens,
                resp.completion_tokens,
            )

    async def ingest_leaf(
        self,
        leaf: AtomicLeaf,
        *,
        session_date_str: str = '',
    ) -> EventAttachResult:
        """O(K) incremental attachment + salience/E_event scoring."""
        self.leaves[leaf.leaf_id] = leaf
        if not self.cfg.evolution.enable_event_axis:
            return EventAttachResult(
                cluster=None,
                e_event=0.0,
                cluster_created=False,
                cluster_split=False,
                align_cosine=0.0,
            )

        sess_dt_top: Optional[datetime] = None
        if session_date_str:
            try:
                sess_dt_top = parse_locomo_datetime(session_date_str)
            except ValueError:
                sess_dt_top = None
        sched_window_leaf = (
            is_scheduled_bounded_window(
                [leaf.text],
                session_day=leaf.timestamp_days,
                conversation_start_dt=self.conversation_start_dt,
                session_dt=sess_dt_top,
            )
            if leaf.certainty_label != 'Emotional_Vent'
            else None
        )

        best_cluster: Optional[EventCluster] = None
        best_sim = -1.0
        for cluster in self.clusters.values():
            if cluster.is_bounded:
                # Temporal Window Closure Invariant: an expired Bounded_Temporary cluster
                # (t_leaf > t_end) is physically closed in time and never absorbs later sessions;
                # bounded temporary overrides are also strictly scoped to their speaker.
                eff_end = (
                    cluster.end_day
                    if cluster.end_day is not None
                    else (cluster.start_day + float(self.cfg.hparams.default_bounded_window_days))
                )
                if leaf.timestamp_days > eff_end + 1e-6:
                    continue
                if cluster.speaker and leaf.speaker and cluster.speaker != leaf.speaker:
                    continue
                if leaf.certainty_label != 'Factual_Action' and sched_window_leaf is None:
                    continue
            sim = cosine_sim(leaf.embedding, cluster.centroid)
            if sim > best_sim:
                best_sim = sim
                best_cluster = cluster

        created = False
        if best_cluster is not None and best_sim >= self.cfg.hparams.tau_attach:
            sess_dt = sess_dt_top
            has_new_window = parse_explicit_window_days(
                [leaf.text],
                session_day=leaf.timestamp_days,
                conversation_start_dt=self.conversation_start_dt,
                session_dt=sess_dt,
            ) is not None
            has_transition_cue = (
                leaf.certainty_label == 'Factual_Action'
                and bool(_TRANSITION_ARRIVAL_RE.search(leaf.text))
            )
            needs_deferred_cls = (
                leaf.certainty_label == 'Factual_Action'
                and best_cluster.cluster_id in self._unclassified_cluster_ids
            )

            spawn_separate = False
            reclassified: Optional[Tuple[BoundaryType, str, str, float, Optional[float]]] = None

            # Prune redundant milestone reclassifications when neither transition cue nor
            # bounded date window is present (100% mathematically invariant on Ongoing_Routine).
            if has_transition_cue or has_new_window or needs_deferred_cls:
                reclassified = await self._classify_cluster_texts(
                    [leaf.text],
                    start_day=(
                        leaf.timestamp_days
                        if (has_transition_cue or has_new_window)
                        else best_cluster.start_day
                    ),
                    session_day=leaf.timestamp_days,
                    session_date_str=session_date_str,
                )
                self._unclassified_cluster_ids.discard(best_cluster.cluster_id)
                cand_b, cand_dom, _, _, cand_w_end = reclassified
                # Do not swallow a Bounded_Temporary exception into an Ongoing_Routine cluster or
                # into a Bounded_Temporary cluster with a distinct calendar end date; and do not
                # swallow a new-session Permanent_Shift into an older Ongoing_Routine cluster.
                if cand_b == 'Bounded_Temporary' and (
                    best_cluster.boundary_type != 'Bounded_Temporary'
                    or (
                        cand_w_end is not None
                        and best_cluster.end_day is not None
                        and abs(cand_w_end - best_cluster.end_day) > 1.5
                    )
                ):
                    spawn_separate = True
                elif cand_b == 'Permanent_Shift' and (
                    cand_dom != best_cluster.domain
                    or (
                        best_cluster.boundary_type != 'Permanent_Shift'
                        and best_cluster.start_day < leaf.timestamp_days - 1e-6
                    )
                ):
                    spawn_separate = True

            if spawn_separate and reclassified is not None:
                created = True
                cid = self._next_cluster_id()
                b_type, dom, summary, w_start, w_end = reclassified
                target = EventCluster(
                    cluster_id=cid,
                    domain=dom,
                    summary=summary,
                    centroid=list(leaf.embedding),
                    start_day=w_start,
                    end_day=w_end,
                    boundary_type=b_type,
                    salience=0.0,
                    leaf_ids=[leaf.leaf_id],
                    speaker=leaf.speaker,
                )
                self.clusters[cid] = target
            else:
                target = best_cluster
                old_n = len(target.leaf_ids)
                target.centroid = incremental_centroid_update(target.centroid, old_n, leaf.embedding)
                target.leaf_ids.append(leaf.leaf_id)
                target.start_day = min(target.start_day, leaf.timestamp_days)
                if reclassified is not None:
                    b_type, dom, summary, w_start, w_end = reclassified
                    if b_type == 'Permanent_Shift' or target.boundary_type != 'Permanent_Shift':
                        target.boundary_type = b_type
                    target.domain = dom
                    target.summary = summary
                    if b_type == 'Bounded_Temporary':
                        target.start_day = min(target.start_day, w_start)
                        target.end_day = w_end
        else:
            created = True
            cid = self._next_cluster_id()
            if leaf.certainty_label != 'Factual_Action':
                if sched_window_leaf is not None:
                    # Scheduled Bounded Commitment: explicit 0.5–60 day calendar window on a
                    # non-vent plan/commitment binds directly as Bounded_Temporary.
                    b_type = 'Bounded_Temporary'
                    dom = best_cluster.domain if (best_cluster is not None and best_sim >= 0.45) else 'travel'
                    summary = leaf.text[:300]
                    w_start, w_end = sched_window_leaf
                else:
                    # Unanchored tentative wishes and emotional vents are Ongoing_Routine states;
                    # skip redundant LLM call and mark deferred in case a Factual_Action attaches later.
                    b_type = 'Ongoing_Routine'
                    dom = best_cluster.domain if (best_cluster is not None and best_sim >= 0.45) else 'general'
                    summary = leaf.text[:300]
                    w_start = leaf.timestamp_days
                    w_end = None
                    self._unclassified_cluster_ids.add(cid)
            else:
                b_type, dom, summary, w_start, w_end = await self._classify_cluster_texts(
                    [leaf.text],
                    start_day=leaf.timestamp_days,
                    session_day=leaf.timestamp_days,
                    session_date_str=session_date_str,
                )
            target = EventCluster(
                cluster_id=cid,
                domain=dom,
                summary=summary,
                centroid=list(leaf.embedding),
                start_day=w_start,
                end_day=w_end,
                boundary_type=b_type,
                salience=0.0,
                leaf_ids=[leaf.leaf_id],
                speaker=leaf.speaker,
            )
            self.clusters[cid] = target

        self.refresh_all_saliences()
        align_cos = max(0.0, cosine_sim(leaf.embedding, target.centroid))
        e_event = compute_e_event(
            leaf.embedding,
            target,
            self.cfg.hparams,
            align_override=align_cos,
        )
        return EventAttachResult(
            cluster=target,
            e_event=e_event,
            cluster_created=created,
            cluster_split=False,
            align_cosine=align_cos,
        )
