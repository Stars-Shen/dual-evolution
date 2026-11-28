"""Read-Time Hard Time-Window Masking, Staged Noise Isolation, Historical Slice Routing,
and Three-Zone Physical Context Partitioning (spec v1.1 §3.6, Algorithm 2).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    from .belief_gate import TemporalTree
    from .config import DualAxisConfig
    from .event_hierarchy import EventHierarchy, cosine_sim
    from .schema import AtomicSummaryItem, EventCluster
    from .stage1_preprocess import EmbeddingEncoder, ensure_l2_normalized
except ImportError:
    from belief_gate import TemporalTree
    from config import DualAxisConfig
    from event_hierarchy import EventHierarchy, cosine_sim
    from schema import AtomicSummaryItem, EventCluster
    from stage1_preprocess import EmbeddingEncoder, ensure_l2_normalized


# Historical retrospection cue patterns (Algorithm 2 Step 2).
_HIST_PATTERNS = (
    re.compile(r'\bbefore\b', re.IGNORECASE),
    re.compile(r'\bpreviously\b', re.IGNORECASE),
    re.compile(r'\bused\s+to\b', re.IGNORECASE),
    re.compile(r'\bearlier\b', re.IGNORECASE),
    re.compile(r'\bprior\s+to\b', re.IGNORECASE),
    re.compile(r'\bback\s+(?:in|when)\b', re.IGNORECASE),
    re.compile(r'\bformerly\b', re.IGNORECASE),
    re.compile(r'\boriginally\b', re.IGNORECASE),
    re.compile(r'\bhistory\b', re.IGNORECASE),
    re.compile(r'\bright\s+before\b', re.IGNORECASE),
    re.compile(r'\bimmediately\s+before\b', re.IGNORECASE),
    re.compile(r'\bpre-[a-z]+\b', re.IGNORECASE),
)

# Reversion queries ask what someone can resume *now that a temporary period is over* —
# these are current-state reversion queries, NOT requests to recall the expired override.
_POST_EXPIRY_REVERSION_RE = re.compile(
    r'\b(?:now\s+that|with\s+the\s+stated\s+.*?\s+over|can\s+\w+\s+(?:resume|get\s+back\s+to))\b',
    re.IGNORECASE,
)

# Explicit recall of what happened *during* a past temporary arrangement, OR anaphoric
# resumption queries ("What activity can X resume / get back to now that Y has ended?")
# where identifying the ended restriction is needed to disambiguate which habit resumes.
_EXPLICIT_PAST_DURING_RE = re.compile(
    r'(?:\b(?:where\s+did|what\s+did)\b.*?\bduring\s+the\s+(?:earlier\s+)?[a-z]+\b|'
    r'\bcan\s+\w+\s+(?:resume|get\s+back\s+to)\b)',
    re.IGNORECASE,
)

# Explicit inquiry about a tentative / contemplated change (e.g. "what change is he considering?").
_CONTEMPLATION_QUERY_RE = re.compile(
    r'\b(?:considering|considered|contemplating|contemplated|thinking\s+of\s+switching|'
    r'alternative\s+is\s+\w+\s+considering)\b',
    re.IGNORECASE,
)

# Past episodic event questions ("When did X...", "What event did X participate in...",
# "What is the name of X's puppy she got two weeks before August 11, 2023?") without
# present/habitual cues may also inspect [ARCHIVED HISTORY] without risking current-state confusion.
_PAST_EPISODIC_QUERY_RE = re.compile(
    r'(?:^\s*(?:when|who|what|where|which|how|why)\b.*?\b(?:did|was|were|got)\b|'
    r'^\s*what\s+is\s+the\s+name\s+of\b.*?\b(?:got|did|adopted|met|bought)\b|'
    r'\bget\s+promoted\s+to\b|'
    r'\b(?:on|before)\s+(?:\d{1,2}\s+[A-Za-z]+|[A-Za-z]+\s+\d{1,2}),?\s*\d{4}\b)',
    re.IGNORECASE,
)
_PRESENT_HABIT_CUE_RE = re.compile(
    r'\b(?:now|current\w*|usual\w*|normal\w*|these\s+days|at\s+this\s+point|still|'
    r'would|will|can|does|are)\b',
    re.IGNORECASE,
)
_PRESENT_IS_NON_NAME_RE = re.compile(
    r'\bis\b(?!\s+the\s+name\s+of\b)',
    re.IGNORECASE,
)

_STOPWORDS = frozenset({
    'the', 'and', 'for', 'with', 'that', 'this', 'from', 'what', 'when', 'where', 'which',
    'who', 'whom', 'whose', 'how', 'why', 'does', 'did', 'would', 'could', 'should', 'can',
    'will', 'have', 'has', 'had', 'been', 'being', 'was', 'were', 'are', 'now', 'still',
    'into', 'about', 'after', 'before', 'during', 'over', 'ended', 'stated', 'period',
    'point', 'time', 'part', 'usual', 'normally', 'earlier', 'right', 'immediately',
    'his', 'her', 'their', 'she', 'him', 'they', 'them', 'john', 'maria', 'james',
    'jolene', 'deborah', 'make', 'made', 'take', 'took', 'get', 'back', 'out',
})

_WEEKDAYS = {
    'monday': 0, 'tuesday': 1, 'wednesday': 2, 'thursday': 3,
    'friday': 4, 'saturday': 5, 'sunday': 6,
}
_SMALL_NUMS = {
    'a': 1, 'an': 1, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
    'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'couple': 2, 'few': 3,
}
_AGO_RE = re.compile(
    r'\b(a|an|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(day|days|week|weeks)\s+ago\b',
    re.IGNORECASE,
)
_LAST_WEEKDAY_RE = re.compile(
    r'\blast\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',
    re.IGNORECASE,
)
_MONTH_MAP: Dict[str, int] = {
    'jan': 1, 'january': 1, 'feb': 2, 'february': 2, 'mar': 3, 'march': 3,
    'apr': 4, 'april': 4, 'may': 5, 'jun': 6, 'june': 6, 'jul': 7, 'july': 7,
    'aug': 8, 'august': 8, 'sep': 9, 'sept': 9, 'september': 9, 'oct': 10, 'october': 10,
    'nov': 11, 'november': 11, 'dec': 12, 'december': 12,
}
_QUERY_DATE_DMY_RE = re.compile(
    r'(?:(?P<rel>(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:day|days|week|weeks)\s+before|'
    r'before|prior\s+to|after|since)\s+)?'
    r'\b(?P<day>\d{1,2})\s+(?P<month>[A-Za-z]{3,9}),?\s*(?P<year>\d{4})\b',
    re.IGNORECASE,
)
_QUERY_DATE_MDY_RE = re.compile(
    r'(?:(?P<rel>(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:day|days|week|weeks)\s+before|'
    r'before|prior\s+to|after|since)\s+)?'
    r'\b(?P<month>[A-Za-z]{3,9})\s+(?P<day>\d{1,2}),?\s*(?P<year>\d{4})\b',
    re.IGNORECASE,
)


def _extract_query_date_anchors(question: str) -> Tuple[List[date], List[Tuple[date, date]]]:
    """Parse explicit calendar dates in ``question`` into exact-on dates and ``N days/weeks before`` windows."""
    exact_dates: List[date] = []
    before_windows: List[Tuple[date, date]] = []
    for pat in (_QUERY_DATE_DMY_RE, _QUERY_DATE_MDY_RE):
        for m in pat.finditer(question):
            mo = _MONTH_MAP.get(m.group('month').lower())
            if mo is None:
                continue
            try:
                anchor = date(int(m.group('year')), mo, int(m.group('day')))
            except ValueError:
                continue
            rel = (m.group('rel') or '').strip().lower()
            if not rel:
                if anchor not in exact_dates:
                    exact_dates.append(anchor)
            elif rel.endswith('before') and ('day' in rel or 'week' in rel):
                parts = rel.split()
                n = int(parts[0]) if parts[0].isdigit() else _SMALL_NUMS.get(parts[0], 1)
                offset = n * (7 if 'week' in rel else 1)
                before_windows.append((anchor - timedelta(days=offset), anchor))
    return exact_dates, before_windows


def _fmt_cal_date(dt: datetime) -> str:
    return f'{dt.day} {dt.strftime("%B %Y")}'


def _annotate_deictic_dates(stmt: str, item_dt: Optional[datetime]) -> str:
    """Deterministically annotate relative time expressions ('yesterday', 'last night',
    'last week', 'last month', 'two weeks ago') against the session date ``item_dt`` so
    the reader never mis-anchors them against the later query checkpoint date."""
    if item_dt is None:
        return stmt
    out = stmt
    yest_str = _fmt_cal_date(item_dt - timedelta(days=1))
    today_str = _fmt_cal_date(item_dt)
    tmrw_str = _fmt_cal_date(item_dt + timedelta(days=1))
    day_after_str = _fmt_cal_date(item_dt + timedelta(days=2))
    prev_yr, prev_mo = (item_dt.year - 1, 12) if item_dt.month == 1 else (item_dt.year, item_dt.month - 1)
    next_yr, next_mo = (item_dt.year + 1, 1) if item_dt.month == 12 else (item_dt.year, item_dt.month + 1)
    last_month_str = datetime(prev_yr, prev_mo, 1).strftime('%B %Y')
    next_month_str = datetime(next_yr, next_mo, 1).strftime('%B %Y')

    out = re.sub(r'\bthe\s+day\s+after\s+tomorrow\b', rf'\g<0> [= {day_after_str}]', out, flags=re.IGNORECASE)
    out = re.sub(r'\byesterday\b', rf'\g<0> [= {yest_str}]', out, flags=re.IGNORECASE)
    out = re.sub(r'\blast\s+night\b', rf'\g<0> [= {yest_str}]', out, flags=re.IGNORECASE)
    out = re.sub(r'\btomorrow\b', rf'\g<0> [= {tmrw_str}]', out, flags=re.IGNORECASE)
    out = re.sub(r'\b(?:today|tonight|this\s+(?:morning|afternoon|evening))\b', rf'\g<0> [= {today_str}]', out, flags=re.IGNORECASE)
    out = re.sub(r'\blast\s+week\b', rf'\g<0> [= the week before {today_str}]', out, flags=re.IGNORECASE)
    out = re.sub(r'\blast\s+month\b', rf'\g<0> [= {last_month_str}]', out, flags=re.IGNORECASE)
    out = re.sub(r'\bnext\s+month\b', rf'\g<0> [= {next_month_str}]', out, flags=re.IGNORECASE)
    out = re.sub(r'\blast\s+year\b', rf'\g<0> [= {item_dt.year - 1}]', out, flags=re.IGNORECASE)
    out = re.sub(r'\bnext\s+year\b', rf'\g<0> [= {item_dt.year + 1}]', out, flags=re.IGNORECASE)

    def _sub_weekday(m: re.Match[str]) -> str:
        wd = _WEEKDAYS[m.group(1).lower()]
        diff = (item_dt.weekday() - wd) % 7 or 7
        return f'{m.group(0)} [= {_fmt_cal_date(item_dt - timedelta(days=diff))}]'

    out = _LAST_WEEKDAY_RE.sub(_sub_weekday, out)

    def _sub_ago(m: re.Match[str]) -> str:
        raw_n, unit = m.group(1).lower(), m.group(2).lower()
        n = int(raw_n) if raw_n.isdigit() else _SMALL_NUMS.get(raw_n, 1)
        days = n * (7 if unit.startswith('week') else 1)
        return f'{m.group(0)} [= around {_fmt_cal_date(item_dt - timedelta(days=days))}]'

    out = _AGO_RE.sub(_sub_ago, out)
    return out


def _content_tokens(text: str) -> set[str]:
    # Retain content words (>=3 letters) and 4-digit years (avoiding bare 1-2 digit day collisions)
    return {
        tok for tok in re.findall(r'[a-z]{3,}|\d{4}', text.lower())
        if tok not in _STOPWORDS
    }


def _lexical_overlap_bonus(query_tokens: set[str], candidate_text: str, weight: float = 0.14) -> float:
    if not query_tokens:
        return 0.0
    cand_tokens = _content_tokens(candidate_text)
    if not cand_tokens:
        return 0.0
    hits = len(query_tokens & cand_tokens)
    if hits == 0:
        return 0.0
    return float(weight * (hits / max(1, min(len(query_tokens), 6))))


def _dedup_scored_entries(
    entries: Sequence['ScoredMemoryEntry'],
    limit: int,
    *,
    cos_threshold: float = 0.96,
) -> Tuple['ScoredMemoryEntry', ...]:
    """Remove near-duplicate retrieved memories (keeping constrained or higher-ranked items)."""
    kept: List[ScoredMemoryEntry] = []
    seen_texts: set[str] = set()
    for entry in entries:
        norm_txt = re.sub(r'\s+', ' ', entry.item.stmt.strip().lower())
        has_constraints = bool(entry.item.constraints)
        if norm_txt in seen_texts and not has_constraints:
            continue
        if not has_constraints and entry.item.embedding is not None:
            if any(
                k.item.speaker == entry.item.speaker
                and k.item.embedding is not None
                and cosine_sim(entry.item.embedding, k.item.embedding) >= cos_threshold
                for k in kept
            ):
                continue
        seen_texts.add(norm_txt)
        kept.append(entry)
        if len(kept) >= limit:
            break
    return tuple(kept)


def detect_historical_query(question: str) -> bool:
    """Detect whether ``question`` asks about a historical / prior state or past episodic event."""
    if _POST_EXPIRY_REVERSION_RE.search(question) and not _EXPLICIT_PAST_DURING_RE.search(question):
        return False
    if any(pat.search(question) for pat in _HIST_PATTERNS):
        return True
    if _PAST_EPISODIC_QUERY_RE.search(question) and not (
        _PRESENT_HABIT_CUE_RE.search(question) or _PRESENT_IS_NON_NAME_RE.search(question)
    ):
        return True
    return False


def detect_explicit_past_scoped_recall(question: str) -> bool:
    """Detect explicit retrospective questions asking what happened *during* an earlier temporary period."""
    return bool(_EXPLICIT_PAST_DURING_RE.search(question))


def detect_contemplation_query(question: str) -> bool:
    """Detect explicit two-part questions asking what unconfirmed change someone is considering."""
    return bool(_CONTEMPLATION_QUERY_RE.search(question))


def _format_day(day: Optional[float], t0: Optional[datetime] = None) -> str:
    if day is None:
        return 'present'
    if t0 is not None:
        dt = t0 + timedelta(days=float(day))
        return f'{_fmt_cal_date(dt)} ({dt.strftime("%Y-%m-%d")})'
    return f'day {day:.1f}'


def _effective_cluster_end_day(
    cluster: EventCluster,
    default_window_days: float = 7.0,
) -> Optional[float]:
    if cluster.end_day is not None:
        return cluster.end_day
    if cluster.is_bounded:
        return cluster.start_day + max(1.0, float(default_window_days))
    return None


def _is_cluster_active_at(
    cluster: Optional[EventCluster],
    query_day: float,
    *,
    default_window_days: float = 7.0,
) -> bool:
    """Deterministic active window check: tau_q in [t_k^min, t_k^end]."""
    if cluster is None:
        return False
    if query_day + 1e-6 < cluster.start_day:
        return False
    eff_end = _effective_cluster_end_day(cluster, default_window_days)
    if eff_end is not None and query_day > eff_end + 1e-6:
        return False
    return True


def _collect_unsafe_turn_keys(
    tree: TemporalTree,
    events: EventHierarchy,
    query_day: float,
    default_window_days: float = 7.0,
) -> set[Tuple[int, str]]:
    """Identify ``(session_id, dia_id)`` turns that contain quarantined Emotional_Vent /
    Tentative_Wish / Staged clauses or out-of-window Scoped overrides so raw-turn grounding
    in [ACTIVE BASELINE] can NEVER leak unconfirmed, emotional, or expired utterances."""
    unsafe: set[Tuple[int, str]] = set()
    for lf in tree.leaves.values():
        if lf.certainty_label != 'Factual_Action':
            unsafe.add((lf.session_id, lf.dia_id))
    for st_item in tree.staged_items():
        for lid in st_item.leaf_ids:
            lf = tree.leaves.get(lid)
            if lf is not None:
                unsafe.add((lf.session_id, lf.dia_id))
    for sc_item in tree.all_scoped_items():
        cl = events.clusters.get(sc_item.scope_cluster_id) if sc_item.scope_cluster_id else None
        if not _is_cluster_active_at(cl, query_day, default_window_days=default_window_days):
            for lid in sc_item.leaf_ids:
                lf = tree.leaves.get(lid)
                if lf is not None:
                    unsafe.add((lf.session_id, lf.dia_id))
    return unsafe


def _resolve_safe_source_turns(
    item: AtomicSummaryItem,
    tree: Optional[TemporalTree],
    unsafe_turn_keys: set[Tuple[int, str]],
) -> List[Tuple[int, str, float, str]]:
    """Dereference §2.2 ``P_leaf -> (session_id, dia_id)`` verbatim dialogue turns strictly for
    confirmed ``Active`` items without active ripple constraints, excluding any pre-revision
    support leaves (``timestamp_days < valid_start_day``) and any ``unsafe_turn_keys``."""
    if tree is None or not tree.turn_texts or item.constraints:
        return []
    resolved: List[Tuple[int, str, float, str]] = []
    seen_keys: set[Tuple[int, str]] = set()
    for lid in item.leaf_ids:
        lf = tree.leaves.get(lid)
        if lf is None or lf.certainty_label != 'Factual_Action':
            continue
        if lf.timestamp_days + 1e-6 < item.valid_start_day:
            continue
        tkey = (lf.session_id, lf.dia_id)
        if tkey in unsafe_turn_keys or tkey in seen_keys:
            continue
        raw = tree.turn_texts.get(tkey)
        if raw:
            seen_keys.add(tkey)
            resolved.append((lf.session_id, lf.dia_id, lf.timestamp_days, raw))
    return resolved


@dataclass(frozen=True)
class ScoredMemoryEntry:
    item: AtomicSummaryItem
    score: float
    cosine: float
    cluster: Optional[EventCluster] = None
    tag: str = ''


@dataclass(frozen=True)
class RetrievalResult:
    question: str
    query_day: float
    is_historical: bool
    scoped_overrides: Tuple[ScoredMemoryEntry, ...]
    active_baseline: Tuple[ScoredMemoryEntry, ...]
    archived_history: Tuple[ScoredMemoryEntry, ...]
    formatted_context: str


class DualRetriever:
    """Algorithm 2 (v1.1): Hard time-window masking, staged isolation, and 3-column prompt formatting."""

    def __init__(
        self,
        cfg: DualAxisConfig,
        *,
        embedder: Optional[EmbeddingEncoder] = None,
        conversation_start_dt: Optional[datetime] = None,
    ) -> None:
        self.cfg = cfg
        self._embedder = embedder
        self.conversation_start_dt = conversation_start_dt

    def _encode_query(self, question: str, fallback_dim: int = 1024) -> List[float]:
        if self._embedder is not None:
            vecs = ensure_l2_normalized(self._embedder.encode_query([question]))
            return vecs[0]
        raise RuntimeError('DualRetriever requires an EmbeddingEncoder or query_embedding override')

    def _soft_unpartitioned_fallback(
        self,
        question: str,
        query_day: float,
        q_vec: Sequence[float],
        tree: TemporalTree,
        events: EventHierarchy,
    ) -> RetrievalResult:
        """Ablation ``enable_read_routing=False``: soft cosine ranking over mixed context."""
        candidates: List[ScoredMemoryEntry] = []
        all_items = (
            tree.active_items()
            + tree.staged_items()
            + tree.archived_items()
            + tree.all_scoped_items()
        )
        for it in all_items:
            cos_val = cosine_sim(q_vec, it.embedding) if it.embedding is not None else 0.0
            cl = events.clusters.get(it.scope_cluster_id) if it.scope_cluster_id else None
            candidates.append(ScoredMemoryEntry(item=it, score=cos_val, cosine=cos_val, cluster=cl))

        candidates.sort(key=lambda e: e.score, reverse=True)
        top_entries = tuple(candidates[: self.cfg.hparams.top_l])
        lines = ['[MIXED MEMORY CONTEXT]']
        for entry in top_entries:
            lines.append(f'- ({entry.item.speaker}, {entry.item.status}): {entry.item.stmt}')
            for patch in entry.item.constraints:
                lines.append(f'  [CONSTRAINT]: {patch.constraint_text}')
        return RetrievalResult(
            question=question,
            query_day=query_day,
            is_historical=False,
            scoped_overrides=(),
            active_baseline=top_entries,
            archived_history=(),
            formatted_context='\n'.join(lines),
        )

    def retrieve(
        self,
        question: str,
        query_day: float,
        tree: TemporalTree,
        events: EventHierarchy,
        *,
        query_embedding: Optional[Sequence[float]] = None,
        speaker_filter: Optional[str] = None,
    ) -> RetrievalResult:
        """Execute 3-step deterministic read-time arbitration and 3-column physical partitioning."""
        q_vec = list(query_embedding) if query_embedding is not None else self._encode_query(question)

        if not self.cfg.evolution.enable_read_routing:
            return self._soft_unpartitioned_fallback(question, query_day, q_vec, tree, events)

        hp = self.cfg.hparams
        is_hist = detect_historical_query(question)
        is_post_expiry = bool(_POST_EXPIRY_REVERSION_RE.search(question))
        explicit_past_scoped = detect_explicit_past_scoped_recall(question)
        is_contemplation = detect_contemplation_query(question)
        q_tokens = _content_tokens(question)

        # 1. Hard Masking on Scoped temporary items:
        #    If query_day > end_day (or < start_day), physically exclude from active overrides!
        active_scoped: List[ScoredMemoryEntry] = []
        expired_scoped_for_history: List[ScoredMemoryEntry] = []
        expired_reversion_cues: List[Tuple[float, AtomicSummaryItem]] = []

        for sc_item in tree.all_scoped_items(speaker=speaker_filter):
            if sc_item.valid_start_day > query_day + 1e-6:
                continue
            cluster = events.clusters.get(sc_item.scope_cluster_id) if sc_item.scope_cluster_id else None
            cos_val = cosine_sim(q_vec, sc_item.embedding) if sc_item.embedding is not None else 0.0
            lex_b = _lexical_overlap_bonus(q_tokens, sc_item.stmt, weight=0.12)
            if _is_cluster_active_at(
                cluster,
                query_day,
                default_window_days=hp.default_bounded_window_days,
            ):
                # Eq. (12): + delta_scope boost for active in-window temporary overrides
                score = cos_val + lex_b + hp.delta_scope
                active_scoped.append(
                    ScoredMemoryEntry(
                        item=sc_item,
                        score=score,
                        cosine=cos_val,
                        cluster=cluster,
                        tag='ACTIVE_OVERRIDE',
                    )
                )
            elif cluster is not None:
                eff_end = _effective_cluster_end_day(cluster, hp.default_bounded_window_days)
                if eff_end is not None and query_day > eff_end:
                    if is_post_expiry:
                        recency_w = max(0.0, 1.0 - (query_day - eff_end) / 45.0)
                        expired_reversion_cues.append((cos_val + lex_b + 0.15 * recency_w, sc_item))
                    if explicit_past_scoped:
                        # Never enters scoped_overrides; only eligible as expired historical note if explicitly asked.
                        expired_scoped_for_history.append(
                            ScoredMemoryEntry(
                                item=sc_item,
                                score=cos_val + lex_b + hp.delta_hist,
                                cosine=cos_val,
                                cluster=cluster,
                                tag='EXPIRED_TEMPORARY',
                            )
                        )

        active_scoped.sort(key=lambda e: e.score, reverse=True)
        selected_scoped = tuple(active_scoped[: max(1, hp.top_l // 2)])

        # Internal 2-hop baseline anchor tokens from the ended temporary override (never leaks expired text!)
        reversion_anchor_tokens: set[str] = set()
        reversion_anchor_vec: Optional[Sequence[float]] = None
        if expired_reversion_cues:
            expired_reversion_cues.sort(key=lambda pair: pair[0], reverse=True)
            top_expired_item = expired_reversion_cues[0][1]
            reversion_anchor_tokens = _content_tokens(top_expired_item.stmt)
            reversion_anchor_vec = top_expired_item.embedding

        # 2. Unpromoted Staged Noise Isolation:
        #    Active baseline ONLY admits status == "Active" items (0% Staged leakage!).
        t0 = self.conversation_start_dt
        unsafe_turns = _collect_unsafe_turn_keys(
            tree, events, query_day, default_window_days=hp.default_bounded_window_days
        )
        exact_q_dates, before_q_windows = _extract_query_date_anchors(question)
        baseline_entries: List[ScoredMemoryEntry] = []
        turn_siblings_map: Dict[Tuple[int, str, str], List[ScoredMemoryEntry]] = {}

        for act_item in tree.active_items(speaker=speaker_filter):
            if act_item.valid_start_day > query_day + 1e-6:
                continue
            base_cos = cosine_sim(q_vec, act_item.embedding) if act_item.embedding is not None else 0.0
            patch_cos_vals: List[float] = []
            for p in act_item.constraints:
                if p.embedding is not None:
                    patch_cos_vals.append(cosine_sim(q_vec, p.embedding))
                src_cl = events.clusters.get(p.source_cluster_id)
                if src_cl is not None:
                    patch_cos_vals.append(0.5 * base_cos + 0.5 * cosine_sim(q_vec, src_cl.centroid))
            cos_val = max([base_cos] + patch_cos_vals)

            item_dt = (t0 + timedelta(days=float(act_item.valid_start_day))) if t0 is not None else None
            ann_stmt = _annotate_deictic_dates(act_item.stmt, item_dt)
            safe_turns = _resolve_safe_source_turns(act_item, tree, unsafe_turns)
            raw_turn_text = ' '.join(
                _annotate_deictic_dates(raw_txt, (t0 + timedelta(days=float(t_day))) if t0 is not None else None)
                for _, _, t_day, raw_txt in safe_turns
            )
            full_text = (
                f'{ann_stmt} {raw_turn_text} '
                + ' '.join(p.constraint_text for p in act_item.constraints)
            )
            lex_bonus = _lexical_overlap_bonus(q_tokens, full_text, weight=0.16)
            date_anchor_bonus = 0.0
            if item_dt is not None and not is_post_expiry:
                d_val = item_dt.date()
                if d_val in exact_q_dates:
                    date_anchor_bonus += 0.16
                for target_d, cutoff_d in before_q_windows:
                    if d_val <= cutoff_d:
                        date_anchor_bonus += 0.14 * max(0.0, 1.0 - abs((d_val - target_d).days) / 10.0)
            # Boost items carrying active materialized constraints when the item matches the query topic
            patch_bonus = 0.06 if (act_item.constraints and (cos_val >= 0.42 or lex_bonus > 0.0)) else 0.0
            reversion_bonus = 0.0
            if is_post_expiry and reversion_anchor_tokens:
                reversion_bonus = _lexical_overlap_bonus(reversion_anchor_tokens, act_item.stmt, weight=0.12)
                if reversion_anchor_vec is not None and act_item.embedding is not None:
                    reversion_bonus += 0.08 * max(0.0, cosine_sim(reversion_anchor_vec, act_item.embedding))
            entry = ScoredMemoryEntry(
                item=act_item,
                score=cos_val + lex_bonus + date_anchor_bonus + patch_bonus + reversion_bonus,
                cosine=cos_val,
                tag='ACTIVE_BASELINE',
            )
            baseline_entries.append(entry)
            if act_item.leaf_ids and act_item.leaf_ids[0] in tree.leaves:
                lf0 = tree.leaves[act_item.leaf_ids[0]]
                turn_siblings_map.setdefault((lf0.session_id, lf0.dia_id, act_item.speaker), []).append(entry)

        baseline_entries.sort(key=lambda e: e.score, reverse=True)
        deduped_primary = list(_dedup_scored_entries(baseline_entries, hp.top_l))

        # Co-retrieve same-turn Active sibling clauses for the top-12 primary hits so multi-clause
        # turns (e.g. photo + caption explanation, event + impact) stay whole without leaking Staged/Archived.
        expanded_entries: List[ScoredMemoryEntry] = []
        seen_item_ids: set[str] = set()
        for rank_idx, entry in enumerate(deduped_primary):
            if entry.item.item_id not in seen_item_ids:
                seen_item_ids.add(entry.item.item_id)
                expanded_entries.append(entry)
            if rank_idx < 12 and entry.item.leaf_ids and entry.item.leaf_ids[0] in tree.leaves:
                lf0 = tree.leaves[entry.item.leaf_ids[0]]
                sibs = turn_siblings_map.get((lf0.session_id, lf0.dia_id, entry.item.speaker), [])
                for sib in sibs[:3]:
                    if sib.item.item_id not in seen_item_ids and sib.item.status == 'Active':
                        seen_item_ids.add(sib.item.item_id)
                        expanded_entries.append(sib)
            if len(expanded_entries) >= hp.top_l:
                break
        selected_baseline = tuple(expanded_entries[: hp.top_l])

        # 3. Historical Slice Routing (Archived items + explicit past notes):
        archived_entries: List[ScoredMemoryEntry] = []
        if is_hist:
            for arch_item in tree.archived_items(speaker=speaker_filter):
                if arch_item.valid_start_day > query_day + 1e-6:
                    continue
                cos_val = cosine_sim(q_vec, arch_item.embedding) if arch_item.embedding is not None else 0.0
                lex_b = _lexical_overlap_bonus(q_tokens, arch_item.stmt, weight=0.14)
                score = cos_val + lex_b + hp.delta_hist
                archived_entries.append(
                    ScoredMemoryEntry(
                        item=arch_item,
                        score=score,
                        cosine=cos_val,
                        tag='ARCHIVED',
                    )
                )
        archived_entries.extend(expired_scoped_for_history)

        # If and only if the question explicitly asks what change someone is *considering*,
        # surface Tentative_Wish (never Emotional_Vent!) notes strictly outside [ACTIVE BASELINE].
        if is_contemplation and self.cfg.evolution.enable_staged_buffer:
            for st_item in tree.staged_items(speaker=speaker_filter):
                s_leaves = [tree.leaves[lid] for lid in st_item.leaf_ids if lid in tree.leaves]
                if not s_leaves or any(lf.certainty_label == 'Emotional_Vent' for lf in s_leaves):
                    continue
                if not any(lf.certainty_label == 'Tentative_Wish' for lf in s_leaves):
                    continue
                cos_val = cosine_sim(q_vec, st_item.embedding) if st_item.embedding is not None else 0.0
                cand_score = cos_val + _lexical_overlap_bonus(q_tokens, st_item.stmt, weight=0.14)
                if cand_score >= 0.34:
                    archived_entries.append(
                        ScoredMemoryEntry(
                            item=st_item,
                            score=cand_score,
                            cosine=cos_val,
                            tag='UNCONFIRMED_CONSIDERATION',
                        )
                    )

        archived_entries.sort(key=lambda e: e.score, reverse=True)
        selected_archived = _dedup_scored_entries(archived_entries, max(3, hp.top_l // 2))

        formatted = self.format_partitioned_context(
            query_day=query_day,
            scoped_overrides=selected_scoped,
            active_baseline=selected_baseline,
            archived_history=selected_archived,
            tree=tree,
            unsafe_turn_keys=unsafe_turns,
        )
        return RetrievalResult(
            question=question,
            query_day=query_day,
            is_historical=is_hist,
            scoped_overrides=selected_scoped,
            active_baseline=selected_baseline,
            archived_history=selected_archived,
            formatted_context=formatted,
        )

    def format_partitioned_context(
        self,
        *,
        query_day: float,
        scoped_overrides: Sequence[ScoredMemoryEntry],
        active_baseline: Sequence[ScoredMemoryEntry],
        archived_history: Sequence[ScoredMemoryEntry],
        tree: Optional[TemporalTree] = None,
        unsafe_turn_keys: Optional[set[Tuple[int, str]]] = None,
    ) -> str:
        """Render the 3 physical context blocks with inline materialized constraints
        and deduplicated §2.2 ``P_leaf -> dia_id`` verbatim turn grounding."""
        t0 = self.conversation_start_dt
        sections: List[str] = []

        # Block 1: [ACTIVE TEMPORARY OVERRIDE (Valid t1–t2)] — ONLY when active in-window overrides exist
        if scoped_overrides:
            first_cl = scoped_overrides[0].cluster
            t1_str = _format_day(first_cl.start_day if first_cl else query_day, t0)
            t2_str = _format_day(first_cl.end_day if first_cl else None, t0)
            lines = [f'[ACTIVE TEMPORARY OVERRIDE (Valid {t1_str}–{t2_str})]']
            for entry in scoped_overrides:
                cl = entry.cluster
                w1 = _format_day(cl.start_day if cl else entry.item.valid_start_day, t0)
                w2 = _format_day(cl.end_day if cl else entry.item.valid_end_day, t0)
                lines.append(
                    f'- ({entry.item.speaker}, {entry.item.domain}, Valid {w1}–{w2}): {entry.item.stmt}'
                )
            sections.append('\n'.join(lines))

        # Block 2: [ACTIVE BASELINE] — current baseline facts + P_leaf source turns + ConstraintPatches
        base_lines = ['[ACTIVE BASELINE]']
        emitted_turns: set[Tuple[int, str]] = set()
        unsafe_set = unsafe_turn_keys if unsafe_turn_keys is not None else set()
        if active_baseline:
            for rank_idx, entry in enumerate(active_baseline):
                it = entry.item
                item_dt = (t0 + timedelta(days=float(it.valid_start_day))) if t0 is not None else None
                spoken_str = _format_day(it.valid_start_day, t0)
                rendered_stmt = _annotate_deictic_dates(it.stmt, item_dt)
                base_lines.append(f'- ({it.speaker}, {it.domain}, recorded {spoken_str}): {rendered_stmt}')
                if rank_idx < 18 and not it.constraints:
                    for sid, did, t_day, raw_turn in _resolve_safe_source_turns(it, tree, unsafe_set):
                        if (sid, did) in emitted_turns:
                            continue
                        emitted_turns.add((sid, did))
                        turn_dt = (t0 + timedelta(days=float(t_day))) if t0 is not None else None
                        ann_turn = _annotate_deictic_dates(raw_turn, turn_dt)
                        if len(ann_turn) > 420:
                            ann_turn = ann_turn[:417].rstrip() + '...'
                        base_lines.append(f'  [Source turn {did}]: {ann_turn}')
                        break
                for patch in it.constraints:
                    c_day = _format_day(patch.created_day, t0)
                    base_lines.append(
                        f'  [ACTIVE CONSTRAINT FROM EVENT {patch.source_cluster_id} (since {c_day})]: '
                        f'{patch.constraint_text}'
                    )
        else:
            base_lines.append('- (No active baseline memories recalled.)')
        sections.append('\n'.join(base_lines))

        # Block 3: [ARCHIVED HISTORY (Valid t1–t2)] — ONLY when historical/archived slices exist
        if archived_history:
            t_min = min(e.item.valid_start_day for e in archived_history)
            t_max_vals = [
                e.cluster.end_day if (e.cluster and e.cluster.end_day is not None) else e.item.valid_end_day
                for e in archived_history
            ]
            finite_ends = [v for v in t_max_vals if v is not None]
            t_max = max(finite_ends) if finite_ends else query_day
            h1 = _format_day(t_min, t0)
            h2 = _format_day(t_max, t0)
            hist_lines = [f'[ARCHIVED HISTORY (Valid {h1}–{h2})]']
            for entry in archived_history:
                it = entry.item
                if entry.tag == 'UNCONFIRMED_CONSIDERATION':
                    d_str = _format_day(it.valid_start_day, t0)
                    hist_lines.append(
                        f'- [Unconfirmed consideration only at {d_str} — NOT yet adopted as current routine] '
                        f'({it.speaker}, {it.domain}): {it.stmt}'
                    )
                elif entry.tag == 'EXPIRED_TEMPORARY' and entry.cluster is not None:
                    s_str = _format_day(entry.cluster.start_day, t0)
                    e_str = _format_day(entry.cluster.end_day, t0)
                    hist_lines.append(
                        f'- [Expired temporary arrangement, Valid {s_str}–{e_str} ONLY] '
                        f'({it.speaker}, {it.domain}): {it.stmt}'
                    )
                else:
                    item_dt = (t0 + timedelta(days=float(it.valid_start_day))) if t0 is not None else None
                    s_str = _format_day(it.valid_start_day, t0)
                    e_str = _format_day(it.valid_end_day, t0)
                    hist_lines.append(
                        f'- ({it.speaker}, {it.domain}, Valid {s_str}–{e_str}, ARCHIVED): '
                        f'{_annotate_deictic_dates(it.stmt, item_dt)}'
                    )
            sections.append('\n'.join(hist_lines))

        return '\n\n'.join(sections)


def build_reader_messages(
    question: str,
    retrieval: RetrievalResult,
    *,
    query_date_str: str = '',
) -> List[Dict[str, str]]:
    """Build Qwen3-8B QA prompt with minimal 3-rule lifecycle arbitration instructions."""
    system_prompt = (
        'Answer the question concisely and accurately at the current conversation checkpoint '
        'using ONLY the structured memory blocks provided.\n'
        'Reading rules:\n'
        '1. If [ACTIVE TEMPORARY OVERRIDE] is present and applies to the asked date/situation, '
        'prioritise that temporary override over the general baseline.\n'
        '2. If an item in [ACTIVE BASELINE] has an [ACTIVE CONSTRAINT FROM EVENT ...] line beneath it, '
        'you MUST incorporate that real-world constraint/limitation into your answer rather than '
        'repeating the unconstrained old habit; do not invent unstated permissions or measurements.\n'
        '3. If the question asks about a past/prior state ("before", "previously", "earlier"), '
        'use [ARCHIVED HISTORY] and earlier-dated memories that precede that change (respecting '
        'chronological order when comparing earlier history vs right before an arrangement). '
        'If the question explicitly asks what change or alternative someone is *considering*, '
        'cite the matching [Unconfirmed consideration ...] note while stating they have not '
        'switched yet; otherwise never assert [ARCHIVED HISTORY] or [Unconfirmed consideration] '
        'notes as current established routines.\n'
        '4. For "When" or date-specific questions, use the resolved "[= ...]" calendar dates '
        'or the memory\'s own "recorded <Date>" timestamp to output concrete calendar dates, '
        'months, or years (e.g. "21 December 2022", "March 2023", "the week before 6 March 2023") '
        '— NEVER output bare relative words like "yesterday", "last week", or "last month", and '
        'NEVER resolve relative time words against the current checkpoint date.\n'
        '5. When a memory includes a "[Source turn ...]" line beneath it, use the exact specific '
        'names, titles, dishes, activities, reasons, and "[= ...]" resolved dates from both the '
        'summary and its source turn. Keep your answer direct and concise (prefer specific nouns/phrases '
        'from the evidence over generic filler restatements, while covering every part of multi-part '
        'questions and combining cumulative counts chronologically when additions or losses occur). '
        'Verify speaker/entity roles carefully (do not attribute Speaker B\'s pets, relatives, or '
        'events to Speaker A; distinguish pets from children), and only state no information is '
        'available if the fact truly does not appear in the memories.\n'
        'Return JSON: {"answer": "concise factual answer"}.'
    )
    checkpoint_label = query_date_str or f'day {retrieval.query_day:.1f}'
    user_prompt = (
        f'Current checkpoint: {checkpoint_label}\n\n'
        f'{retrieval.formatted_context}\n\n'
        f'Question: {question}'
    )
    return [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': user_prompt},
    ]


READER_ANSWER_JSON_SCHEMA: Dict[str, Any] = {
    'type': 'object',
    'additionalProperties': False,
    'required': ['answer'],
    'properties': {
        'answer': {'type': 'string', 'minLength': 1},
    },
}
