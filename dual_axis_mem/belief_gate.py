"""Temporal Tree state store, v1.1 Dual-Channel Trigger Gate, Four-State Belief Router,
and Write-Time Cross-Domain Constraint Materialization (spec v1.1 §2.2, §3.1–§3.5, Alg. 1).
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from pydantic import BaseModel, ConfigDict, Field

try:
    from .condition_rules import prerequisite
    from .config import DualAxisConfig
    from .event_hierarchy import (
        CANONICAL_DOMAINS,
        EventAttachResult,
        EventHierarchy,
        NLIScorer,
        cosine_sim,
        incremental_centroid_update,
        is_scheduled_bounded_window,
    )
    from .schema import (
        AtomicLeaf,
        AtomicSummaryItem,
        ConstraintPatch,
        EventCluster,
        EvolutionActionLog,
        Primitive,
        Route,
    )
    from .stage1_preprocess import AsyncLLMClient, EmbeddingEncoder, ensure_l2_normalized
except ImportError:
    from condition_rules import prerequisite
    from config import DualAxisConfig
    from event_hierarchy import (
        CANONICAL_DOMAINS,
        EventAttachResult,
        EventHierarchy,
        NLIScorer,
        cosine_sim,
        incremental_centroid_update,
        is_scheduled_bounded_window,
    )
    from schema import (
        AtomicLeaf,
        AtomicSummaryItem,
        ConstraintPatch,
        EventCluster,
        EvolutionActionLog,
        Primitive,
        Route,
    )
    from stage1_preprocess import AsyncLLMClient, EmbeddingEncoder, ensure_l2_normalized


# --------------------------------------------------------------------------- #
# Pure mathematical formulas: Eqs. (5), (6), (9), (10), (11)
# --------------------------------------------------------------------------- #
def compute_n_eff(
    support_leaves: Sequence[AtomicLeaf],
    tau_new: float,
    lambda_decay: float,
) -> float:
    """Eq. (5): Cross-session effective recurrence N_eff(u_new) with per-session dedup.

    At most one leaf (highest ``certainty_score``) contributes per distinct ``session_id``,
    guaranteeing single-session repeated venting has |S_supp| = 1 -> N_eff <= 1 -> E_time = 0.
    """
    if not support_leaves:
        return 0.0
    per_session: Dict[int, Tuple[float, float]] = {}
    for leaf in support_leaves:
        sid = leaf.session_id
        prev = per_session.get(sid)
        if prev is None:
            per_session[sid] = (leaf.certainty_score, leaf.timestamp_days)
        else:
            per_session[sid] = (
                max(prev[0], leaf.certainty_score),
                max(prev[1], leaf.timestamp_days),
            )

    total = 0.0
    for max_m, tau_s in per_session.values():
        delta_days = max(0.0, float(tau_new) - float(tau_s))
        total += float(max_m) * math.exp(-float(lambda_decay) * delta_days)
    return float(total)


def compute_e_time(n_eff: float, kappa_t: float) -> float:
    """Eq. (6): Zero-shifted exponential saturation E_time(u_new, h*) in [0, 1)."""
    excess = max(0.0, float(n_eff) - 1.0)
    if excess <= 0.0:
        return 0.0
    return float(1.0 - math.exp(-float(kappa_t) * excess))


def compute_joint_belief(
    e_time: float,
    e_event: float,
    m_new: float,
    cfg: DualAxisConfig,
) -> float:
    """Eq. (9): Linear belief score alpha*E_time + beta*E_event + gamma*m_new (or Noisy-OR)."""
    et = min(1.0, max(0.0, float(e_time)))
    ee = min(1.0, max(0.0, float(e_event))) if cfg.evolution.enable_event_axis else 0.0
    mn = min(1.0, max(0.0, float(m_new)))
    if cfg.evolution.use_noisy_or_fusion:
        raw = 1.0 - (1.0 - et) * (1.0 - ee)
    else:
        hp = cfg.hparams
        raw = hp.alpha * et + hp.beta * ee + hp.gamma * mn
    return float(min(1.0, max(0.0, raw)))


def route_belief(
    belief: float,
    is_bounded: bool,
    cfg: DualAxisConfig,
) -> Tuple[Route, Primitive]:
    """Eq. (10): Deterministic four-state lifecycle router."""
    if is_bounded and cfg.evolution.enable_event_axis:
        return ('SCOPED', 'BIND_SCOPE')
    if not cfg.evolution.enable_belief_gate:
        return ('REVISE', 'PATCH_ARCHIVE')
    if belief >= cfg.hparams.theta_rev:
        return ('REVISE', 'PATCH_ARCHIVE')
    if belief >= cfg.hparams.theta_noise:
        if cfg.evolution.enable_staged_buffer:
            return ('STAGED', 'INSERT_STAGED')
        return ('IGNORE', 'KEEP')
    return ('IGNORE', 'KEEP')


def compute_ripple_impact_score(
    probe_embeddings: Sequence[Sequence[float]],
    item_embedding: Sequence[float],
    probe_contra_probs: Sequence[float],
) -> Tuple[float, int]:
    """Eq. (11): R(C_k, h) = max_{p in Q_probe} (cos(e_p, e(h)) * p_contra(p, stmt(h)))."""
    best_score = 0.0
    best_idx = -1
    for idx, (e_p, p_contra) in enumerate(zip(probe_embeddings, probe_contra_probs)):
        cos_val = max(0.0, cosine_sim(e_p, item_embedding))
        score = cos_val * float(p_contra)
        if score > best_score:
            best_score = score
            best_idx = idx
    return float(min(1.0, max(0.0, best_score))), best_idx


# --------------------------------------------------------------------------- #
# Guided-decoding schemas & prompts for PATCH_ARCHIVE & Channel B Ripple
# --------------------------------------------------------------------------- #
class DifferentialPatchOutput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    replaces_old: bool = True
    updated_stmt: str = ''
    domain: str = Field(min_length=1)


DIFFERENTIAL_PATCH_JSON_SCHEMA: Dict[str, Any] = {
    'type': 'object',
    'additionalProperties': False,
    'required': ['replaces_old', 'updated_stmt', 'domain'],
    'properties': {
        'replaces_old': {'type': 'boolean'},
        # Allow "" when replaces_old is false so xgrammar never stalls on minLength=1!
        'updated_stmt': {'type': 'string'},
        'domain': {'type': 'string', 'enum': list(CANONICAL_DOMAINS)},
    },
}


class RippleProbeOutput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    probes: List[str] = Field(min_length=1, max_length=4)


def build_ripple_probe_schema(max_probes: int = 3) -> Dict[str, Any]:
    return {
        'type': 'object',
        'additionalProperties': False,
        'required': ['probes'],
        'properties': {
            'probes': {
                'type': 'array',
                'minItems': 1,
                'maxItems': max(1, max_probes),
                'items': {'type': 'string', 'minLength': 1},
            }
        },
    }


class ConstraintMaterializationOutput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    applies_constraint: bool
    constraint_text: str = ''


CONSTRAINT_MATERIALIZATION_JSON_SCHEMA: Dict[str, Any] = {
    'type': 'object',
    'additionalProperties': False,
    'required': ['applies_constraint', 'constraint_text'],
    'properties': {
        'applies_constraint': {'type': 'boolean'},
        # Allow empty string "" when applies_constraint is false so xgrammar never stalls!
        'constraint_text': {'type': 'string'},
    },
}


def build_patch_archive_messages(
    old_stmt: str,
    new_statements: Sequence[str],
    speaker: str,
    default_domain: str,
) -> List[Dict[str, str]]:
    sys_msg = (
        'Compare the existing baseline memory item with the new confirmed evidence for the same speaker.\n'
        '- Set "replaces_old" to true ONLY if BOTH statements describe the EXACT SAME habit, routine, '
        'preference, or membership AND the latest evidence explicitly stops, quits, switches away from, '
        'or replaces that specific old state (e.g. switched from provider A to provider B, quit '
        'activity X and took up activity Y, stopped using item Z, an organization or venue closed and '
        'was replaced by another, gave up a food for a medical reason).\n'
        '- Set "replaces_old" to false if they apply to different places/situations (e.g. a rule that '
        'holds at one location vs an unrelated activity at another), different hobbies, '
        'acquiring or naming an additional item/pet/member while the earlier one remains (people can '
        'own several simultaneously), planning a separate outing/meetup on another occasion, '
        'participating in an additional community/charity cause, '
        'or any compatible facts that both remain true; when false, set "updated_stmt" to "".\n'
        '- When "replaces_old" is true, write "updated_stmt" as a complete standalone third-person '
        'proposition stating the NEW current habit/arrangement from the new evidence (including what '
        'they switched TO, not only what they stopped) AND preserving the high-level purpose/context '
        'slot from the old baseline if one is stated (e.g. its purpose, occasion, or object), '
        'while never asserting the abandoned old option as still active.\n'
        f'Return strict JSON with keys "replaces_old", "updated_stmt", and "domain" (from {list(CANONICAL_DOMAINS)}).'
    )
    user_msg = (
        f'Speaker: {speaker} | Previous domain: {default_domain}\n'
        f'Outdated candidate baseline statement: {old_stmt}\n'
        'New confirmed evidence:\n' + '\n'.join(f'- {s}' for s in new_statements)
    )
    return [{'role': 'system', 'content': sys_msg}, {'role': 'user', 'content': user_msg}]


def build_ripple_probe_messages(
    cluster_summary: str,
    trigger_text: str,
    speaker: str,
    cluster_domain: str,
    n_probes: int,
) -> List[Dict[str, str]]:
    sys_msg = (
        f'Given a confirmed state change for {speaker} in domain "{cluster_domain}", '
        f'generate {n_probes} declarative probes about its necessary cross-domain effects. '
        'Describe concrete incompatibilities or newly satisfied prerequisites. Preserve affected '
        'subjects, entities, time limits and polarity. Do not invent entitlements or prior rules. '
        'Return strict JSON {"probes": [...]}.'
    )
    user_msg = f'Event summary: {cluster_summary}\nLatest statement: {trigger_text}'
    return [{'role': 'system', 'content': sys_msg}, {'role': 'user', 'content': user_msg}]


def build_constraint_materialization_messages(
    cluster_summary: str,
    trigger_text: str,
    target_item: AtomicSummaryItem,
    *,
    event_speaker: str,
    bounded_absence: bool = False,
) -> List[Dict[str, str]]:
    sys_msg = (
        'Determine whether the major life event imposes a direct, concrete, undeniable '
        'physical/logistical/rule constraint, count update, or invalidation on the existing '
        'baseline statement. Identify the affected subject of each fact independently of who said it. '
        'Another person reporting, observing or approving an activity does not own it. Require '
        'the same affected subject, or explicit evidence of a shared activity or entity directly '
        'affected by the event. Do not infer shared ownership, kinship or household changes. '
        'Set "applies_constraint" to true ONLY if the baseline is an ONGOING routine/habit, '
        'active rule/contract, location or distance reference tied to an old place, count or routine '
        'of owned things, or future plan that genuinely conflicts with or is updated by this event '
        '(e.g. loss of the specific entity named in the routine, acquiring something that conflicts '
        'with an active rule or updates a prior count, moving away from a place whose distance was '
        'stated, or starting a demanding job that makes leisure time harder). '
        'NEVER set "applies_constraint" to true on a completed one-off past outing, trip, event, '
        'donation, photo share, or conversational greeting from an earlier date (a later event '
        'cannot retroactively constrain what already happened in the past), nor on vague project '
        'setbacks, emotional states, or speculative assumptions. '
        'When true, write a specific 1-sentence patch starting with "Constrained by [Event]: ..." '
        'stating the EXACT consequence on that baseline item (e.g. if the baseline states a '
        'distance from a prior place and they moved elsewhere, state that the distance was '
        'for the earlier place and the new distance is unstated; if a named entity is lost, state '
        'that it can no longer be involved; if a count changed, state the updated total '
        'or the rule conflict) — NEVER merely repeat the event sentence verbatim and NEVER '
        'invent unstated permissions or measurements. '
        'When false, set "constraint_text" to "". Return compact single-line JSON.'
    )
    if bounded_absence:
        sys_msg += (' For this finite change of location, require that the old activity actually '
                    'needs the affected subject physically present. Limit any consequence to the stated window.')
    condition = prerequisite(target_item.stmt)
    if condition:
        sys_msg += (
            f' The stated prerequisite is "{condition}". A patch can also apply if the confirmed '
            'event directly establishes that prerequisite. Identify the applicable branch using '
            'the original polarity, including exceptions and termination conditions. Describe '
            'only what the rule permits or requires, without claiming the action took place.'
        )
    else:
        sys_msg += ' Do not infer activation or permission for an unconditional baseline.'
    user_msg = (
        f'Major event ({event_speaker}): {cluster_summary} ({trigger_text})\n'
        f'Existing baseline statement ({target_item.speaker}, {target_item.domain}): {target_item.stmt}'
    )
    return [{'role': 'system', 'content': sys_msg}, {'role': 'user', 'content': user_msg}]


_ONE_OFF_TRIAL_RE = re.compile(
    r'\b(?:tried\s+(?:one|a|an)\b|recorded\s+an?\b.*?\bthis\s+week\b|'
    r'(?:mostly|usually)\b.*?\btried\b)\b',
    re.IGNORECASE,
)
_CONTINUATION_ONLY_RE = re.compile(
    r'\b(?:still\s+(?:using|going|writing|running|taking|reading|doing|attending)|'
    r'continues\s+to\s+\w+|confirms\s+\w+\s+is\s+still)\b',
    re.IGNORECASE,
)
_SWITCH_COMPLETION_RE = re.compile(
    r'\b(?:switched|stopped|gave\s+up|given\s+up|no\s+longer|anymore|instead\s+of|from\s+now\s+on|'
    r'settled\s+into|joined\s+an?\b|\bnow\s+(?:gets|prefers|chooses|eats|uses)\b|'
    r'\bis\s+\w+\s+now\b)\b',
    re.IGNORECASE,
)
_COMPLETED_PAST_ANECDOTE_RE = re.compile(
    r'\b(?:yesterday|last\s+(?:week|weekend|month|year|night|friday|saturday|sunday)|'
    r'had\s+a\s+(?:picnic|blast|great\s+time)|road\s+trip\s+was|just\s+got\s+back\s+from|'
    r'donated|shared?\s+a\s+(?:photo|picture)|has\s+to\s+run|offers?\s+to\s+(?:help|assist|find)|'
    r'agrees?\s+(?:with|that)|went\s+to\s+an?\b.*?\blast\b)\b',
    re.IGNORECASE,
)
_ONGOING_OR_RULE_CUE_RE = re.compile(
    r'\b(?:every|most\s+mornings|usually|regularly|always|daily|weekly|'
    r'lease|prohibits?|rules?|policy|(?:miles?|km|kilomet\w+|blocks?)\s+(?:away\s+)?from)\b',
    re.IGNORECASE,
)
_ENTITY_STOPWORDS = frozenset({
    'the', 'and', 'for', 'with', 'that', 'this', 'from', 'have', 'has', 'had', 'was', 'were',
    'are', 'been', 'will', 'his', 'her', 'their', 'she', 'him', 'they', 'them',
    'into', 'about', 'after', 'before', 'last',
    'week', 'ago', 'two', 'new', 'very', 'much', 'lots', 'some', 'more', 'most', 'also', 'just',
})
_ABSENCE_RE = re.compile(
    r"\b(?:away|abroad|absent|out of town|elsewhere|travel(?:ling|ing|led|ed)?|"
    r"staying (?:at|in|with)|depart(?:ing|ed)?)\b", re.I,
)
_LOCAL_ROUTINE_CUE_RE = re.compile(
    r'\b(?:in\s+[A-Z][a-z]+|down\s+the\s+street|near\s+(?:his|her|their|my)\s+'
    r'(?:place|home|apartment|flat|house)|neighborhood|local\s+\w+|in[- ]person)\b',
)
_OBJECTIVE_SHIFT_CUE_RE = re.compile(
    r'\b(?:diagnosed|allergy|allergic|banned|closed\s+for\s+good|from\s+[A-Z][a-z]+\s+\d+|'
    r'through\s+[A-Z][a-z]+\s+\d+)\b',
    re.IGNORECASE,
)
_BACKCHANNEL_VERB_RE = re.compile(
    r'\b(?:asks?|asked|asking|acknowledg\w*|hopes?|hoped|hoping|sympath\w*|congratulat\w*|'
    r'is\s+sorry\s+to\s+hear|suggests?\s+that|reminds?)\b',
    re.IGNORECASE,
)
# Channel A Causal Temporal Monotonicity: completed one-off past episodes & photo shares
# cannot become retroactively false when new events occur later.
_IMMUTABLE_PAST_EPISODE_RE = re.compile(
    r'\b(?:shares?\s+a\s+(?:photo|picture)|shared\s+a\s+(?:photo|picture)|picture\s+reminds|'
    r'participated\s+in\s+an?\b|raised\s+awareness\s+and\s+funds|'
    r'took\s+.*?\s+to\s+(?:the\s+clinic|a\s+.*?\s+outing)|went\s+on\s+a\s+.*?\s+outing|'
    r'saw\s+.*?\s+at\s+the\s+party|were\s+at\s+[A-Z]|'
    r'found\s+the\s+experience\s+of\s+volunteering\s+at\s+the)\b',
    re.IGNORECASE,
)
_REPLACEMENT_OR_LOSS_CUE_RE = re.compile(
    r'\b(?:switched|stopped|quit|gave\s+up|given\s+up|no\s+longer|anymore|instead\s+of|'
    r'taken\s+the\s+place|replaced|replacing|closed|allergy|allergic|ban|banned|prohibit\w*|'
    r'goodbye|passed\s+away|died|rehomed|moved\s+out|settled\s+into)\b',
    re.IGNORECASE,
)
_ADDITIVE_ACQUISITION_RE = re.compile(
    r'\b(?:great\s+addition|new\s+addition|another\s+(?!time\b|day\b|week\b|one\b)\w+|'
    r'also\s+(?:adopted|got|bought|joined))\b',
    re.IGNORECASE,
)


# --------------------------------------------------------------------------- #
# TemporalTree structured memory store
# --------------------------------------------------------------------------- #
class TemporalTree:
    """Structured atomic item store separating Active, Staged, Archived, and Scoped items."""

    def __init__(self) -> None:
        self.items: Dict[str, AtomicSummaryItem] = {}
        self.scoped_items: Dict[str, AtomicSummaryItem] = {}
        self.leaves: Dict[str, AtomicLeaf] = {}
        # Verbatim dialogue turn store keyed by (session_id, runtime_dia_id) for §2.2 P_leaf grounding
        self.turn_texts: Dict[Tuple[int, str], str] = {}
        # Links standalone Staged item_id -> optional target Active item_id
        self.staged_target_map: Dict[str, Optional[str]] = {}
        self._item_seq = 0
        self._patch_seq = 0

    def register_session_turns(self, session_id: int, turns: Sequence[Any]) -> None:
        """Register sanitized dialogue turns for read-time P_leaf -> dia_id grounding."""
        sid = int(session_id)
        for t in turns:
            did = str(getattr(t, 'dia_id', '')).strip()
            speaker = str(getattr(t, 'speaker', '')).strip()
            body = str(getattr(t, 'rendered_text', '') or getattr(t, 'text', '')).strip()
            if did and body:
                self.turn_texts[(sid, did)] = f'{speaker}: {body}' if speaker else body

    def next_item_id(self, prefix: str = 'mem') -> str:
        self._item_seq += 1
        return f'{prefix}_{self._item_seq:04d}'

    def next_patch_id(self) -> str:
        self._patch_seq += 1
        return f'patch_{self._patch_seq:04d}'

    def active_items(self, speaker: Optional[str] = None) -> List[AtomicSummaryItem]:
        return [
            it for it in self.items.values()
            if it.status == 'Active' and (speaker is None or it.speaker == speaker)
        ]

    def staged_items(self, speaker: Optional[str] = None) -> List[AtomicSummaryItem]:
        return [
            it for it in self.items.values()
            if it.status == 'Staged' and (speaker is None or it.speaker == speaker)
        ]

    def archived_items(self, speaker: Optional[str] = None) -> List[AtomicSummaryItem]:
        return [
            it for it in self.items.values()
            if it.status == 'Archived' and (speaker is None or it.speaker == speaker)
        ]

    def all_scoped_items(self, speaker: Optional[str] = None) -> List[AtomicSummaryItem]:
        return [
            it for it in self.scoped_items.values()
            if speaker is None or it.speaker == speaker
        ]

    def snapshot(self) -> Dict[str, Any]:
        return {
            'active': [it.model_dump(mode='json') for it in self.active_items()],
            'staged': [it.model_dump(mode='json') for it in self.staged_items()],
            'archived': [it.model_dump(mode='json') for it in self.archived_items()],
            'scoped': [it.model_dump(mode='json') for it in self.all_scoped_items()],
        }


# --------------------------------------------------------------------------- #
# BeliefGate engine (Algorithm 1 v1.1)
# --------------------------------------------------------------------------- #
class BeliefGate:
    """Dual-channel write trigger gate, 4-state lifecycle router, and ripple materializer."""

    def __init__(
        self,
        cfg: DualAxisConfig,
        tree: TemporalTree,
        events: EventHierarchy,
        *,
        llm_client: Optional[AsyncLLMClient] = None,
        embedder: Optional[EmbeddingEncoder] = None,
        nli_scorer: Optional[NLIScorer] = None,
    ) -> None:
        self.cfg = cfg
        self.tree = tree
        self.events = events
        self._llm = llm_client
        self._embedder = embedder
        self._nli = nli_scorer
        self.action_logs: List[EvolutionActionLog] = []
        self._log_seq = 0
        self._processed_ripple_clusters: Set[Tuple[str, str]] = set()
        self._session_shift_e: Dict[Tuple[int, str], float] = {}
        self._known_speakers: Set[str] = set()
        self._turn_leaves_by_key: Dict[Tuple[str, int, str, str], List[AtomicLeaf]] = {}
        self._turn_vent_keys: Set[Tuple[str, int, str, str]] = set()
        self._turn_scoped_cluster: Dict[Tuple[str, int, str, str], EventCluster] = {}
        self._turn_staged_item: Dict[Tuple[str, int, str, str], str] = {}
        self._turn_ripple_sources: Dict[Tuple[str, int, str, str], List[Tuple[str, Set[str]]]] = {}
        self.llm_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    @staticmethod
    def _turn_key(leaf: AtomicLeaf) -> Tuple[str, int, str, str]:
        return (leaf.sample_id or 'default', leaf.session_id, leaf.dia_id, leaf.speaker)

    def _entity_tokens(self, text: str) -> Set[str]:
        """Content tokens minus generic function words and the runtime-injected speaker names."""
        spk_tokens = {
            tok for sp in self._known_speakers for tok in re.findall(r'[a-z]{3,}', sp.lower())
        }
        return {
            tok for tok in re.findall(r'[a-z]{3,}', text.lower())
            if tok not in _ENTITY_STOPWORDS and tok not in spk_tokens
        }

    def register_turn_leaves(self, leaves: Sequence[AtomicLeaf]) -> List[AtomicLeaf]:
        """Pre-register a batch/session of leaves to enable bidirectional same-dia_id frame
        inheritance, returning leaves with explicit bounded-window clauses ordered first
        within each single ``(sample_id, session_id, dia_id, speaker)`` utterance."""
        try:
            from .event_hierarchy import parse_explicit_window_days
        except ImportError:
            from event_hierarchy import parse_explicit_window_days

        by_turn: Dict[Tuple[str, int, str, str], List[AtomicLeaf]] = {}
        for lf in leaves:
            if lf.speaker:
                self._known_speakers.add(lf.speaker)
            by_turn.setdefault(self._turn_key(lf), []).append(lf)

        ordered_groups: Dict[Tuple[str, int, str, str], List[AtomicLeaf]] = {}
        for tkey, grp in by_turn.items():
            has_vent = any(x.certainty_label == 'Emotional_Vent' for x in grp)
            has_obj_shift = any(_OBJECTIVE_SHIFT_CUE_RE.search(x.text) for x in grp)
            if has_vent and not has_obj_shift:
                self._turn_vent_keys.add(tkey)
            # Within the exact same utterance (dia_id), process explicit bounded-window clauses
            # before subordinate substitute-routine clauses so SCOPED inheritance is bidirectional.
            sorted_grp = sorted(
                grp,
                key=lambda x: (
                    0
                    if (
                        x.certainty_label == 'Factual_Action'
                        and parse_explicit_window_days(
                            [x.text],
                            session_day=x.timestamp_days,
                            conversation_start_dt=self.events.conversation_start_dt,
                        )
                        is not None
                    )
                    else 1
                ),
            )
            self._turn_leaves_by_key[tkey] = sorted_grp
            ordered_groups[tkey] = sorted_grp

        # Reassemble preserving exact turn arrival order across the session
        emitted_keys: Set[Tuple[str, int, str, str]] = set()
        ordered_leaves: List[AtomicLeaf] = []
        for lf in leaves:
            tk = self._turn_key(lf)
            if tk not in emitted_keys:
                emitted_keys.add(tk)
                ordered_leaves.extend(ordered_groups[tk])
        return ordered_leaves

    def _is_other_speaker_subject(self, leaf: AtomicLeaf) -> bool:
        """Return True if ``leaf`` attributed to ``leaf.speaker`` is actually commentary/empathy
        about a different participant rather than a self-referential update about ``leaf.speaker``."""
        text = leaf.text.strip()
        others = {s for s in self._known_speakers if s and s != leaf.speaker}
        for other in others:
            esc = re.escape(other)
            # Grammatical subject is the other participant (e.g. speaker='A', text="B is struggling...")
            if re.match(rf'^{esc}(?:\b|\'s)', text, re.IGNORECASE):
                return True
            # Listener empathy / backchannel / question directed at the other participant's state
            if _BACKCHANNEL_VERB_RE.search(text) and re.search(rf'\b{esc}(?:\b|\'s)', text, re.IGNORECASE):
                if not _SWITCH_COMPLETION_RE.search(text):
                    return True
            if re.search(
                rf'^{re.escape(leaf.speaker)}\s+(?:finds?|found|thinks?|believes?)\s+{esc}\'s\b',
                text,
                re.IGNORECASE,
            ):
                return True
        return False

    def _next_log_id(self) -> str:
        self._log_seq += 1
        return f'act_{self._log_seq:05d}'

    def _encode_memory_one(self, text: str, fallback_vec: Sequence[float]) -> List[float]:
        if self._embedder is None:
            return list(fallback_vec)
        vecs = ensure_l2_normalized(self._embedder.encode_memory([text]))
        return vecs[0]

    def lazy_ttl_gc(self, current_day: float) -> List[str]:
        """§3.4 Staged TTL GC: evict stale Staged hypotheses when idle >= T_TTL and N_eff < eps_gc."""
        evicted: List[str] = []
        lam = self.cfg.hparams.lambda_decay
        ttl = self.cfg.hparams.ttl_days
        eps = self.cfg.hparams.eps_gc

        for item_id, item in list(self.tree.items.items()):
            if item.status != 'Staged':
                continue
            s_leaves = [self.tree.leaves[lid] for lid in item.leaf_ids if lid in self.tree.leaves]
            if not s_leaves:
                del self.tree.items[item_id]
                self.tree.staged_target_map.pop(item_id, None)
                evicted.append(item_id)
                continue
            last_day = max(lf.timestamp_days for lf in s_leaves)
            if (current_day - last_day) >= ttl:
                n_eff = compute_n_eff(s_leaves, current_day, lam)
                if n_eff < eps:
                    del self.tree.items[item_id]
                    self.tree.staged_target_map.pop(item_id, None)
                    evicted.append(item_id)

        for item in self.tree.active_items():
            if not item.staged_leaves:
                continue
            s_leaves = [self.tree.leaves[lid] for lid in item.staged_leaves if lid in self.tree.leaves]
            if not s_leaves:
                item.staged_leaves = []
                continue
            last_day = max(lf.timestamp_days for lf in s_leaves)
            if (current_day - last_day) >= ttl and compute_n_eff(s_leaves, current_day, lam) < eps:
                item.staged_leaves = []

        return evicted

    def _recall_channel_a_candidates(
        self,
        leaf: AtomicLeaf,
    ) -> Tuple[List[AtomicSummaryItem], List[Tuple[AtomicLeaf, Optional[str], Optional[str]]]]:
        """Recall Top-M same-speaker Active candidates H_cand and Staged candidates S_cand."""
        hp = self.cfg.hparams
        if self._is_other_speaker_subject(leaf):
            return [], []

        is_pure_continuation = bool(
            leaf.certainty_label == 'Factual_Action'
            and _CONTINUATION_ONLY_RE.search(leaf.text)
            and not _SWITCH_COMPLETION_RE.search(leaf.text)
            and not _ONE_OFF_TRIAL_RE.search(leaf.text)
        )
        if is_pure_continuation:
            return [], []

        same_spk_active = [
            it for it in self.tree.active_items(speaker=leaf.speaker)
            if it.speaker == leaf.speaker
        ]

        scored_active: List[Tuple[float, AtomicSummaryItem]] = []
        for it in same_spk_active:
            # Co-occurring Factual_Action statements in the exact same session are additive
            # baseline facts, not cross-time state revisions.
            if (
                leaf.certainty_label == 'Factual_Action'
                and math.isclose(it.valid_start_day, leaf.timestamp_days, abs_tol=1e-6)
            ):
                continue
            # Causal Temporal Monotonicity (Channel A): completed one-off past episodes/photo
            # shares without ongoing habitual cues cannot be retroactively overwritten.
            if _IMMUTABLE_PAST_EPISODE_RE.search(it.stmt) and not _ONGOING_OR_RULE_CUE_RE.search(it.stmt):
                continue
            vec = it.embedding
            sim = cosine_sim(leaf.embedding, vec) if vec is not None else 0.0
            scored_active.append((sim, it))
        scored_active.sort(key=lambda pair: pair[0], reverse=True)

        h_cand = [it for sim, it in scored_active[:hp.top_m] if sim >= hp.tau_ret]

        # Collect Staged candidates: (staged_leaf, linked_active_id, staged_item_id)
        s_cand: List[Tuple[AtomicLeaf, Optional[str], Optional[str]]] = []
        if self.cfg.evolution.enable_staged_buffer:
            seen_lids: Set[str] = set()
            for act_it in h_cand:
                for lid in act_it.staged_leaves:
                    if lid in self.tree.leaves and lid not in seen_lids:
                        s_lf = self.tree.leaves[lid]
                        if leaf.certainty_label == 'Factual_Action' and s_lf.session_id == leaf.session_id:
                            continue
                        seen_lids.add(lid)
                        s_cand.append((s_lf, act_it.item_id, None))
            for st_it in self.tree.staged_items(speaker=leaf.speaker):
                linked_act = self.tree.staged_target_map.get(st_it.item_id)
                for lid in st_it.leaf_ids:
                    if lid in self.tree.leaves and lid not in seen_lids:
                        lf = self.tree.leaves[lid]
                        if leaf.certainty_label == 'Factual_Action' and lf.session_id == leaf.session_id:
                            continue
                        if cosine_sim(leaf.embedding, lf.embedding) >= hp.tau_ret:
                            seen_lids.add(lid)
                            s_cand.append((lf, linked_act, st_it.item_id))

        return h_cand, s_cand

    def _evaluate_channel_a(
        self,
        leaf: AtomicLeaf,
    ) -> Tuple[
        bool,
        bool,
        Optional[AtomicSummaryItem],
        float,
        float,
        List[AtomicLeaf],
        List[str],
    ]:
        """Run Channel A NLI checks (Eq. 3) and gather supporting staged leaves U_supp."""
        hp = self.cfg.hparams
        h_cand, s_cand = self._recall_channel_a_candidates(leaf)

        p_contra_max = 0.0
        best_active: Optional[AtomicSummaryItem] = None
        contradicted_actives: List[AtomicSummaryItem] = []

        if h_cand and self._nli is not None:
            pairs = [(leaf.text, it.stmt) for it in h_cand]
            scores = self._nli.score_pairs(pairs)
            for it, (_, p_contra) in zip(h_cand, scores):
                if p_contra >= hp.tau_nli:
                    contradicted_actives.append(it)
                if p_contra > p_contra_max:
                    p_contra_max = p_contra
                    best_active = it

        p_entail_max = 0.0
        matched_staged_leaves: List[AtomicLeaf] = []
        matched_staged_item_ids: List[str] = []
        inferred_active_id: Optional[str] = None

        if s_cand and self.cfg.evolution.enable_staged_buffer:
            if self._nli is not None:
                # Check bidirectional entailment & contradiction (tentative idea <-> concrete action).
                fwd_pairs = [(s_lf.text, leaf.text) for s_lf, _, _ in s_cand]
                rev_pairs = [(leaf.text, s_lf.text) for s_lf, _, _ in s_cand]
                fwd_scores = self._nli.score_pairs(fwd_pairs)
                rev_scores = self._nli.score_pairs(rev_pairs)
                nli_entails = [
                    max(f[0], r[0]) for f, r in zip(fwd_scores, rev_scores)
                ]
                nli_contras = [
                    max(f[1], r[1]) for f, r in zip(fwd_scores, rev_scores)
                ]
            else:
                nli_entails = [0.0] * len(s_cand)
                nli_contras = [0.0] * len(s_cand)

            for (s_lf, linked_act_id, st_item_id), p_ent, p_con_s in zip(s_cand, nli_entails, nli_contras):
                cos_match = cosine_sim(leaf.embedding, s_lf.embedding)
                p_entail_max = max(p_entail_max, p_ent)
                # Gradual drift link: accept NLI entailment >= tau_ent OR cross-session semantic
                # progression (cos >= 0.68 without NLI contradiction) on non-vent hypotheses.
                if self._nli is not None:
                    is_staged_match = (p_ent >= hp.tau_ent) or (
                        s_lf.certainty_label != 'Emotional_Vent'
                        and leaf.certainty_label != 'Emotional_Vent'
                        and s_lf.session_id < leaf.session_id
                        and cos_match >= 0.68
                        and p_con_s < 0.35
                    )
                else:
                    is_staged_match = cos_match >= 0.85

                if is_staged_match:
                    matched_staged_leaves.append(s_lf)
                    if st_item_id is not None and st_item_id not in matched_staged_item_ids:
                        matched_staged_item_ids.append(st_item_id)
                    if inferred_active_id is None and linked_act_id is not None:
                        inferred_active_id = linked_act_id

        contra_hit = p_contra_max >= hp.tau_nli
        entail_hit = (
            self.cfg.evolution.enable_staged_buffer
            and self.cfg.evolution.enable_staged_entailment_trigger
            and bool(matched_staged_leaves)
        )
        trigger_a = bool(contra_hit or entail_hit)

        target_active: Optional[AtomicSummaryItem] = None
        if contra_hit and best_active is not None:
            target_active = best_active
        elif entail_hit:
            if inferred_active_id and inferred_active_id in self.tree.items:
                cand_item = self.tree.items[inferred_active_id]
                if cand_item.status == 'Active':
                    target_active = cand_item
            if target_active is None and best_active is not None:
                if cosine_sim(leaf.embedding, best_active.embedding or leaf.embedding) >= hp.tau_ret:
                    target_active = best_active

        # Also pull any staged_leaves already stored on target_active that match u_new.
        if target_active is not None and self.cfg.evolution.enable_staged_buffer and target_active.staged_leaves:
            existing_ids = {lf.leaf_id for lf in matched_staged_leaves}
            extra_cands = [
                self.tree.leaves[lid]
                for lid in target_active.staged_leaves
                if lid in self.tree.leaves and lid not in existing_ids
            ]
            if extra_cands:
                if self._nli is not None:
                    fwd = self._nli.score_pairs([(c.text, leaf.text) for c in extra_cands])
                    rev = self._nli.score_pairs([(leaf.text, c.text) for c in extra_cands])
                    ents = [max(a[0], b[0]) for a, b in zip(fwd, rev)]
                else:
                    ents = [0.0] * len(extra_cands)
                for c, pe in zip(extra_cands, ents):
                    p_entail_max = max(p_entail_max, pe)
                    extra_ok = (pe >= hp.tau_ent) if self._nli is not None else (
                        cosine_sim(leaf.embedding, c.embedding) >= 0.85
                    )
                    if extra_ok:
                        matched_staged_leaves.append(c)

        return (
            trigger_a,
            entail_hit,
            target_active,
            contradicted_actives,
            p_contra_max,
            p_entail_max,
            matched_staged_leaves,
            matched_staged_item_ids,
        )

    async def _execute_patch_archive(
        self,
        leaf: AtomicLeaf,
        target_active: Optional[AtomicSummaryItem],
        contradicted_actives: Sequence[AtomicSummaryItem],
        support_leaves: Sequence[AtomicLeaf],
        matched_staged_item_ids: Sequence[str],
        default_domain: str,
    ) -> Tuple[List[str], List[str]]:
        """Execute PATCH_ARCHIVE: archive h* (plus redundant old copies) and insert new Active item."""
        archived_ids: List[str] = []
        inherited_domain = (
            (target_active.domain or default_domain)
            if target_active is not None
            else default_domain
        )

        updated_stmt = leaf.text
        new_domain = inherited_domain
        replaces_old = True

        if not self.cfg.evolution.enable_belief_gate:
            # Ablation enable_belief_gate=False: genuine ungated direct overwrite on NLI conflict
            replaces_old = True
            updated_stmt = leaf.text
        elif self._llm is not None and target_active is not None:
            # Include all same-turn (same session_id & dia_id) confirmed sibling clauses from the
            # same speaker (both preceding and trailing within the utterance) so split turns
            # ("switched to X" + "stopped doing Y") always synthesize into one complete update.
            turn_pool = list(self._turn_leaves_by_key.get(self._turn_key(leaf), [])) + [
                lf
                for lf in self.tree.leaves.values()
                if lf.session_id == leaf.session_id
                and lf.dia_id == leaf.dia_id
                and lf.speaker == leaf.speaker
            ]
            same_turn_texts = [
                lf.text
                for lf in turn_pool
                if lf.certainty_label == 'Factual_Action'
                and lf.leaf_id != leaf.leaf_id
            ]
            evidence_texts = list(dict.fromkeys([leaf.text] + same_turn_texts))
            turn_joined = ' '.join(evidence_texts)
            has_staged_chain = bool(matched_staged_item_ids) or any(
                lf.leaf_id != leaf.leaf_id for lf in support_leaves
            )
            has_explicit_replace = bool(_REPLACEMENT_OR_LOSS_CUE_RE.search(turn_joined))
            is_additive_pet_or_entity = (
                not has_staged_chain
                and not has_explicit_replace
                and (
                    bool(_ADDITIVE_ACQUISITION_RE.search(turn_joined))
                )
            )
            if is_additive_pet_or_entity:
                replaces_old = False
                updated_stmt = leaf.text
            else:
                messages = build_patch_archive_messages(
                    target_active.stmt,
                    evidence_texts,
                    leaf.speaker,
                    inherited_domain,
                )
                resp = await self._llm.complete_json(
                    messages,
                    DIFFERENTIAL_PATCH_JSON_SCHEMA,
                    max_tokens=384,
                )
                self.llm_calls += 1
                self.prompt_tokens += resp.prompt_tokens
                self.completion_tokens += resp.completion_tokens
                parsed = DifferentialPatchOutput.model_validate_json(resp.content)
                replaces_old = bool(parsed.replaces_old)
                updated_stmt = parsed.updated_stmt.strip() or leaf.text
                if parsed.domain in CANONICAL_DOMAINS:
                    new_domain = parsed.domain

        if replaces_old and target_active is not None:
            items_to_archive: List[AtomicSummaryItem] = []
            if target_active.status == 'Active' and target_active.speaker == leaf.speaker:
                items_to_archive.append(target_active)
            # Also sweep redundant earlier mentions of the exact same superseded habit
            # (e.g. multiple prior mentions of the same superseded habit) while requiring
            # shared content tokens at moderate cosine so distinct hobbies never collateral-archive.
            if target_active.embedding is not None:
                target_tokens = self._entity_tokens(target_active.stmt)
                for extra_it in contradicted_actives:
                    if (
                        extra_it.item_id == target_active.item_id
                        or extra_it.status != 'Active'
                        or extra_it.speaker != leaf.speaker
                    ):
                        continue
                    if extra_it.embedding is not None:
                        extra_cos = cosine_sim(extra_it.embedding, target_active.embedding)
                        extra_tokens = self._entity_tokens(extra_it.stmt)
                        if extra_cos >= 0.78 or (extra_cos >= 0.66 and bool(target_tokens & extra_tokens)):
                            items_to_archive.append(extra_it)

            for old_it in items_to_archive:
                end_day = max(old_it.valid_start_day, leaf.timestamp_days)
                archived_item = old_it.model_copy(
                    update={
                        'status': 'Archived',
                        'valid_end_day': end_day,
                        'staged_leaves': [],
                    }
                )
                AtomicSummaryItem.model_validate(archived_item.model_dump())
                self.tree.items[old_it.item_id] = archived_item
                archived_ids.append(old_it.item_id)

        if replaces_old:
            # Clear any standalone Staged items that were promoted into this revision.
            for st_id in matched_staged_item_ids:
                if st_id in self.tree.items and self.tree.items[st_id].status == 'Staged':
                    del self.tree.items[st_id]
                    self.tree.staged_target_map.pop(st_id, None)

        emb = (
            list(leaf.embedding)
            if updated_stmt == leaf.text
            else self._encode_memory_one(updated_stmt, leaf.embedding)
        )
        all_leaf_ids = list(dict.fromkeys([lf.leaf_id for lf in support_leaves] + [leaf.leaf_id]))
        new_id = self.tree.next_item_id('mem')
        new_item = AtomicSummaryItem(
            item_id=new_id,
            speaker=leaf.speaker,
            domain=new_domain,
            stmt=updated_stmt,
            status='Active',
            valid_start_day=leaf.timestamp_days,
            valid_end_day=None,
            leaf_ids=all_leaf_ids,
            staged_leaves=[],
            constraints=[],
            embedding=emb,
        )
        self.tree.items[new_id] = new_item
        return archived_ids, [new_id]

    def _execute_insert_staged(
        self,
        leaf: AtomicLeaf,
        target_active: Optional[AtomicSummaryItem],
        matched_staged_item_ids: Sequence[str],
        domain: str,
    ) -> List[str]:
        """Execute INSERT_STAGED: isolate unpromoted hypothesis in Staged buffer."""
        if target_active is not None and leaf.leaf_id not in target_active.staged_leaves:
            target_active.staged_leaves.append(leaf.leaf_id)

        if matched_staged_item_ids:
            primary_id = matched_staged_item_ids[0]
            st_item = self.tree.items[primary_id]
            if leaf.leaf_id not in st_item.leaf_ids:
                st_item.leaf_ids.append(leaf.leaf_id)
            st_item.stmt = leaf.text
            st_item.embedding = list(leaf.embedding)
            if target_active is not None and self.tree.staged_target_map.get(primary_id) is None:
                self.tree.staged_target_map[primary_id] = target_active.item_id
            return [primary_id]

        st_id = self.tree.next_item_id('stg')
        st_item = AtomicSummaryItem(
            item_id=st_id,
            speaker=leaf.speaker,
            domain=domain,
            stmt=leaf.text,
            status='Staged',
            valid_start_day=leaf.timestamp_days,
            valid_end_day=None,
            leaf_ids=[leaf.leaf_id],
            staged_leaves=[],
            constraints=[],
            embedding=list(leaf.embedding),
        )
        self.tree.items[st_id] = st_item
        self.tree.staged_target_map[st_id] = target_active.item_id if target_active is not None else None
        return [st_id]

    def _execute_bind_scope(
        self,
        leaf: AtomicLeaf,
        cluster: EventCluster,
    ) -> str:
        """Execute BIND_SCOPE: bind temporary exception to cluster window without touching Active."""
        for item in self.tree.scoped_items.values():
            if item.scope_cluster_id == cluster.cluster_id and item.speaker == leaf.speaker:
                if leaf.leaf_id not in item.leaf_ids:
                    item.leaf_ids.append(leaf.leaf_id)
                if leaf.text not in item.stmt:
                    item.stmt = f'{item.stmt}; {leaf.text}'
                item.embedding = self._encode_memory_one(item.stmt, leaf.embedding)
                return item.item_id

        sc_id = self.tree.next_item_id('scp')
        scoped_item = AtomicSummaryItem(
            item_id=sc_id,
            speaker=leaf.speaker,
            domain=cluster.domain,
            stmt=leaf.text,
            status='Active',
            valid_start_day=cluster.start_day,
            valid_end_day=None,
            leaf_ids=[leaf.leaf_id],
            staged_leaves=[],
            constraints=[],
            embedding=list(leaf.embedding),
            scope_cluster_id=cluster.cluster_id,
        )
        self.tree.scoped_items[sc_id] = scoped_item
        return sc_id

    def _ripple_subject_matches(self, leaf: AtomicLeaf, item: AtomicSummaryItem) -> bool:
        """Treat attribution as a first filter, and require evidence for joint ownership."""
        owner = re.escape(leaf.speaker)
        participants = self._known_speakers | {item.speaker}
        for person in participants - {leaf.speaker}:
            other = re.escape(person)
            mentions_other = re.search(rf'\b{other}\b', item.stmt, re.I)
            if not mentions_other:
                if item.speaker != person or re.match(rf'^\s*{owner}\b', item.stmt, re.I):
                    continue
            # Explicit co-subjects, or an explicitly shared referent in both statements.
            joint = rf'\b(?:{owner}\s+(?:and|&)\s+{other}|{other}\s+(?:and|&)\s+{owner})\b'
            shared = r'\b(?:our|shared|joint)\s+([\w-]+)'
            shared_event = set(re.findall(shared, leaf.text.casefold()))
            shared_item = set(re.findall(shared, item.stmt.casefold()))
            if not (re.search(joint, item.stmt, re.I) or shared_event & shared_item):
                return False
        return True

    async def _run_channel_b_ripple(
        self,
        leaf: AtomicLeaf,
        cluster: EventCluster,
    ) -> Tuple[List[str], List[str]]:
        """Channel B (§3.5, Eq. 11): bypass NLI gate on Permanent_Shift & materialize ConstraintPatch
        under Causal Temporal Monotonicity (Target Eligibility Filter across ongoing baselines)."""
        cluster_lids = set(cluster.leaf_ids)
        turn_siblings = [
            lf.text
            for lf in self._turn_leaves_by_key.get(self._turn_key(leaf), [])
            if lf.certainty_label == 'Factual_Action'
        ]
        turn_event_text = ' '.join(dict.fromkeys([leaf.text] + turn_siblings))

        # Domain-agnostic Target Eligibility Filter: allow both cross-domain and same-domain
        # ongoing routines, rules/leases, distance references, counts, and future plans while
        # excluding same-cluster/same-turn items and completed one-off past anecdotes.
        cross_domain_items = [
            it for it in self.tree.active_items()
            if self._ripple_subject_matches(leaf, it)
            and not (set(it.leaf_ids) & cluster_lids)
            and not any(
                lid in self.tree.leaves
                and self.tree.leaves[lid].session_id == leaf.session_id
                and self.tree.leaves[lid].dia_id == leaf.dia_id
                for lid in it.leaf_ids
            )
            and it.valid_start_day < leaf.timestamp_days - 1e-6
            and not any(p.source_cluster_id == cluster.cluster_id for p in it.constraints)
            and not (
                _COMPLETED_PAST_ANECDOTE_RE.search(it.stmt)
                and not _ONGOING_OR_RULE_CUE_RE.search(it.stmt)
            )
        ]
        if not cross_domain_items:
            return [], []

        n_probes = self.cfg.hparams.n_probe_queries
        summary_text = cluster.summary or leaf.text

        if self._llm is not None:
            probe_msgs = build_ripple_probe_messages(
                summary_text,
                turn_event_text,
                leaf.speaker,
                cluster.domain,
                n_probes,
            )
            resp = await self._llm.complete_json(
                probe_msgs,
                build_ripple_probe_schema(n_probes),
                max_tokens=384,
            )
            self.llm_calls += 1
            self.prompt_tokens += resp.prompt_tokens
            self.completion_tokens += resp.completion_tokens
            probes = [
                p.strip()
                for p in RippleProbeOutput.model_validate_json(resp.content).probes
                if p.strip()
            ]
        else:
            probes = [summary_text, leaf.text]

        if not probes:
            return [], []

        # Asymmetric probe encoding: MUST call encode_query (with Qwen3-Embedding instruction prefix).
        if self._embedder is not None:
            probe_vecs = ensure_l2_normalized(self._embedder.encode_query(probes))
        else:
            probe_vecs = [list(cluster.centroid) for _ in probes]

        # Pre-filter & symmetric NLI + shared-entity implicit-consequence scoring:
        tau_rip = self.cfg.hparams.tau_ripple
        event_tokens = self._entity_tokens(f'{summary_text} {turn_event_text}')
        candidate_pairs: List[Tuple[int, int, float]] = []  # (item_idx, probe_idx, cos_val)
        nli_fwd: List[Tuple[str, str]] = []
        nli_rev: List[Tuple[str, str]] = []
        for i_idx, item in enumerate(cross_domain_items):
            item_vec = item.embedding if item.embedding is not None else cluster.centroid
            for p_idx, e_p in enumerate(probe_vecs):
                c_val = max(0.0, cosine_sim(e_p, item_vec))
                if c_val >= tau_rip:
                    candidate_pairs.append((i_idx, p_idx, c_val))
                    nli_fwd.append((probes[p_idx], item.stmt))
                    nli_rev.append((item.stmt, probes[p_idx]))

        if not candidate_pairs:
            return [], []

        if self._nli is not None:
            scored_fwd = self._nli.score_pairs(nli_fwd)
            scored_rev = self._nli.score_pairs(nli_rev)
            scored_contra = [max(f[1], r[1]) for f, r in zip(scored_fwd, scored_rev)]
        else:
            scored_contra = [1.0] * len(nli_fwd)

        # Only the observed event may establish a rule premise. A generated probe is
        # a retrieval cue and cannot supply evidence of an enabling state change.
        premises = {i: prerequisite(cross_domain_items[i].stmt) for i, _, _ in candidate_pairs}
        premise_pairs = [(i, clause) for i, clause in premises.items() if clause]
        entailed = {}
        if premise_pairs and self._nli is not None:
            scores = self._nli.score_pairs([(leaf.text, clause) for _, clause in premise_pairs])
            entailed = {i: probs[0] for (i, _), probs in zip(premise_pairs, scores, strict=True)
                        if probs[0] >= self.cfg.hparams.tau_nli}

        best_by_item: Dict[int, Tuple[float, int]] = {}
        is_bounded_absence = bool(cluster.is_bounded and _ABSENCE_RE.search(leaf.text))
        eff_bounded_end = (
            cluster.end_day
            if cluster.end_day is not None
            else (
                cluster.start_day + self.cfg.hparams.default_bounded_window_days
                if cluster.is_bounded
                else None
            )
        )
        for (i_idx, p_idx, c_val), p_contra in zip(candidate_pairs, scored_contra):
            item_stmt = cross_domain_items[i_idx].stmt
            item_tokens = self._entity_tokens(item_stmt)
            shares_entity = bool(event_tokens & item_tokens)
            local_absence_hit = (
                is_bounded_absence
                and c_val >= 0.44
                and bool(_ONGOING_OR_RULE_CUE_RE.search(item_stmt))
                and bool(_LOCAL_ROUTINE_CUE_RE.search(item_stmt))
            )
            # Symmetric Eq. (11) with implicit-consequence floor when a probe aligns strongly
            # with an entity-linked ongoing baseline (or a local in-person routine during bounded absence)
            # where literal NLI is neutral.
            r_nli = c_val * max(float(p_contra), entailed.get(i_idx, 0.0))
            r_implicit = (
                (0.85 * c_val if local_absence_hit else 0.80 * c_val)
                if ((shares_entity and c_val >= 0.52) or local_absence_hit) and self._llm is not None
                else 0.0
            )
            r_val = float(min(1.0, max(0.0, r_nli, r_implicit)))
            prev = best_by_item.get(i_idx)
            if prev is None or r_val > prev[0]:
                best_by_item[i_idx] = (r_val, p_idx)

        ripple_targets: List[str] = []
        created_patch_ids: List[str] = []

        ranked_candidates = sorted(
            best_by_item.items(),
            key=lambda kv: kv[1][0],
            reverse=True,
        )[: self.cfg.hparams.top_k_ripple_targets]

        valid_candidates = [
            (idx, r_score, best_p_idx)
            for idx, (r_score, best_p_idx) in ranked_candidates
            if r_score >= tau_rip and best_p_idx >= 0
        ]

        async def _materialize_one(
            idx: int,
            r_score: float,
            best_p_idx: int,
        ) -> Tuple[int, float, int, bool, str, int, int]:
            item = cross_domain_items[idx]
            if self._llm is None:
                return (
                    idx,
                    r_score,
                    best_p_idx,
                    True,
                    f'Constrained by [{summary_text}]: {probes[best_p_idx]}',
                    0,
                    0,
                )
            mat_msgs = build_constraint_materialization_messages(
                summary_text, leaf.text if cluster.is_bounded else turn_event_text, item,
                event_speaker=leaf.speaker, bounded_absence=cluster.is_bounded
            )
            mat_resp = await self._llm.complete_json(
                mat_msgs,
                CONSTRAINT_MATERIALIZATION_JSON_SCHEMA,
                max_tokens=256,
            )
            mat_out = ConstraintMaterializationOutput.model_validate_json(mat_resp.content)
            applies = mat_out.applies_constraint and bool(mat_out.constraint_text.strip())
            c_text = mat_out.constraint_text.strip()
            if applies and not c_text.lower().startswith('constrained by'):
                c_text = f'Constrained by [{summary_text}]: {c_text}'
            return (
                idx,
                r_score,
                best_p_idx,
                applies,
                c_text,
                mat_resp.prompt_tokens,
                mat_resp.completion_tokens,
            )

        mat_results = await asyncio.gather(
            *(_materialize_one(idx, r_score, best_p_idx) for idx, r_score, best_p_idx in valid_candidates)
        )

        for idx, r_score, best_p_idx, applies, constraint_text, p_tok, c_tok in mat_results:
            if self._llm is not None:
                self.llm_calls += 1
                self.prompt_tokens += p_tok
                self.completion_tokens += c_tok
            if not applies:
                continue
            item = cross_domain_items[idx]
            patch_id = self.tree.next_patch_id()
            patch_emb = (
                incremental_centroid_update(item.embedding, 1, cluster.centroid)
                if item.embedding is not None
                else None
            )
            patch = ConstraintPatch(
                patch_id=patch_id,
                source_cluster_id=cluster.cluster_id,
                constraint_text=constraint_text,
                created_day=leaf.timestamp_days,
                valid_from_day=cluster.start_day if cluster.is_bounded else None,
                valid_until_day=eff_bounded_end if cluster.is_bounded else None,
                probe_query=probes[best_p_idx],
                ripple_score=r_score,
                embedding=patch_emb,
            )
            item.constraints.append(patch)
            ripple_targets.append(item.item_id)
            created_patch_ids.append(patch_id)

        return ripple_targets, created_patch_ids

    async def process_leaf(
        self,
        leaf: AtomicLeaf,
        *,
        session_date_str: str = '',
    ) -> EvolutionActionLog:
        """Execute Algorithm 1 (v1.1) on one incoming AtomicLeaf and append EvolutionActionLog."""
        if leaf.speaker:
            self._known_speakers.add(leaf.speaker)
        self.tree.leaves[leaf.leaf_id] = leaf
        self.lazy_ttl_gc(leaf.timestamp_days)

        tkey = self._turn_key(leaf)
        if leaf.certainty_label == 'Emotional_Vent' and not _OBJECTIVE_SHIFT_CUE_RE.search(leaf.text):
            self._turn_vent_keys.add(tkey)
        turn_quarantined_vent = (
            self.cfg.evolution.enable_belief_gate
            and (
                leaf.certainty_label == 'Emotional_Vent'
                or (tkey in self._turn_vent_keys and not _OBJECTIVE_SHIFT_CUE_RE.search(leaf.text))
            )
        )
        other_speaker_subject = (
            self.cfg.evolution.enable_belief_gate and self._is_other_speaker_subject(leaf)
        )

        # Step 1: Event cluster O(K) attachment & E_event calculation.
        # 4.2 Turn-level temporary scope inheritance: if an earlier clause in this exact
        # (sample_id, session_id, dia_id, speaker) turn already bound to a Bounded_Temporary
        # cluster, companion clauses in the same turn inherit that SCOPED cluster.
        inherited_scoped_cluster = (
            self._turn_scoped_cluster.get(tkey)
            if (
                self.cfg.evolution.enable_event_axis
                and not turn_quarantined_vent
                and not other_speaker_subject
                and leaf.certainty_label == 'Factual_Action'
            )
            else None
        )

        if other_speaker_subject:
            attach = EventAttachResult(
                cluster=None,
                e_event=0.0,
                cluster_created=False,
                cluster_split=False,
                align_cosine=0.0,
            )
        elif inherited_scoped_cluster is not None:
            if leaf.leaf_id not in inherited_scoped_cluster.leaf_ids:
                inherited_scoped_cluster.leaf_ids.append(leaf.leaf_id)
            attach = EventAttachResult(
                cluster=inherited_scoped_cluster,
                e_event=0.0,
                cluster_created=False,
                cluster_split=False,
                align_cosine=cosine_sim(leaf.embedding, inherited_scoped_cluster.centroid),
            )
        else:
            leaf_for_event = (
                leaf.model_copy(
                    update={
                        'certainty_label': 'Emotional_Vent',
                        'certainty_score': min(
                            leaf.certainty_score,
                            self.cfg.hparams.omega.get('Ongoing_Routine', 0.15),
                        ),
                    }
                )
                if (turn_quarantined_vent and leaf.certainty_label != 'Emotional_Vent')
                else leaf
            )
            attach = await self.events.ingest_leaf(
                leaf_for_event,
                session_date_str=session_date_str,
            )

        cluster = attach.cluster
        e_event = attach.e_event if self.cfg.evolution.enable_event_axis else 0.0
        item_domain = cluster.domain if cluster is not None else 'general'
        if (
            self.cfg.evolution.enable_event_axis
            and cluster is not None
            and cluster.boundary_type == 'Permanent_Shift'
            and leaf.certainty_label == 'Factual_Action'
            and not turn_quarantined_vent
            and not other_speaker_subject
        ):
            key_ss = (leaf.session_id, leaf.speaker)
            self._session_shift_e[key_ss] = max(self._session_shift_e.get(key_ss, 0.0), e_event)

        # Step 2 (parallel): Channel A NLI conflict & staged entailment evaluation.
        (
            trigger_a,
            entail_hit,
            target_active,
            contradicted_actives,
            p_contra_max,
            p_entail_max,
            matched_staged_leaves,
            matched_staged_ids,
        ) = self._evaluate_channel_a(leaf)

        route: Route
        primitives: List[Primitive] = []
        archived_ids: List[str] = []
        new_ids: List[str] = []
        staged_ids: List[str] = []
        n_eff_val: Optional[float] = None
        e_time_val: Optional[float] = None
        belief_val: Optional[float] = None
        cluster_split = False

        has_sched_bounded = (
            not turn_quarantined_vent
            and not other_speaker_subject
            and leaf.certainty_label != 'Emotional_Vent'
            and is_scheduled_bounded_window(
                [leaf.text],
                session_day=leaf.timestamp_days,
                conversation_start_dt=self.events.conversation_start_dt,
            )
            is not None
        )
        is_bounded = bool(
            self.cfg.evolution.enable_event_axis
            and cluster is not None
            and cluster.is_bounded
            and (leaf.certainty_label == 'Factual_Action' or has_sched_bounded)
            and not turn_quarantined_vent
            and not other_speaker_subject
        )
        if is_bounded and cluster is not None:
            self._turn_scoped_cluster[tkey] = cluster

        # 4.4 Same-turn ripple companion deduplication: if an earlier clause in this exact
        # turn already executed RIPPLE_UPDATE, companion descriptive clauses without explicit
        # switch/cessation cues do not inherit Permanent_Shift anchoring to force REVISE.
        detail_tokens = self._entity_tokens(leaf.text)
        detail_names = {s.casefold() for s in re.findall(r'\b[A-Z][a-z]+\b', leaf.text)} & detail_tokens
        is_ripple_companion_detail = (
            p_contra_max < self.cfg.hparams.tau_nli
            and any(
                (cluster is not None and cluster.cluster_id == source_id)
                or bool(detail_names & source_tokens)
                or len(detail_tokens & source_tokens) >= 2
                for source_id, source_tokens in self._turn_ripple_sources.get(tkey, ())
            )
            and not bool(_SWITCH_COMPLETION_RE.search(leaf.text))
        )
        if (
            self.cfg.evolution.enable_event_axis
            and trigger_a
            and not is_bounded
            and not turn_quarantined_vent
            and not other_speaker_subject
            and not is_ripple_companion_detail
            and leaf.certainty_label == 'Factual_Action'
        ):
            sess_anchor = self._session_shift_e.get((leaf.session_id, leaf.speaker), 0.0)
            if sess_anchor > e_event:
                e_event = sess_anchor

        # Step 3: Lifecycle routing & TemporalTree update.
        if other_speaker_subject:
            # Speaker/subject alignment guard: commentary/empathy about another speaker's state
            # never mutates or archives the speaker's own memory baseline.
            route = 'IGNORE'
            primitives.append('KEEP')
        elif turn_quarantined_vent:
            # Hard Modality Invariant (1): Emotional_Vent (and same-turn subordinate vent clauses)
            # can ONLY route to STAGED or IGNORE — 0% probability of Active or REVISE/PATCH_ARCHIVE.
            eff_score = min(leaf.certainty_score, self.cfg.hparams.omega.get('Ongoing_Routine', 0.15))
            if leaf.certainty_label == 'Emotional_Vent':
                eff_score = leaf.certainty_score
            support = (
                (matched_staged_leaves + [leaf])
                if self.cfg.evolution.enable_staged_buffer
                else [leaf]
            )
            if leaf.certainty_label != 'Emotional_Vent':
                # Inherited subordinate clause uses vent modality score for quarantine scoring
                quarantined_leaf = leaf.model_copy(
                    update={'certainty_label': 'Emotional_Vent', 'certainty_score': eff_score}
                )
                self.tree.leaves[leaf.leaf_id] = quarantined_leaf
                support = (
                    (matched_staged_leaves + [quarantined_leaf])
                    if self.cfg.evolution.enable_staged_buffer
                    else [quarantined_leaf]
                )
            n_eff_val = compute_n_eff(support, leaf.timestamp_days, self.cfg.hparams.lambda_decay)
            e_time_val = compute_e_time(n_eff_val, self.cfg.hparams.kappa_t)
            belief_val = compute_joint_belief(e_time_val, e_event, eff_score, self.cfg)
            if self.cfg.evolution.enable_staged_buffer and belief_val >= self.cfg.hparams.theta_noise:
                route = 'STAGED'
                primitives.append('INSERT_STAGED')
                turn_stg = self._turn_staged_item.get(tkey)
                stg_chain = [turn_stg] if (turn_stg and turn_stg in self.tree.items) else matched_staged_ids
                staged_ids = self._execute_insert_staged(
                    self.tree.leaves[leaf.leaf_id],
                    target_active,
                    stg_chain,
                    target_active.domain if target_active is not None else item_domain,
                )
                if staged_ids:
                    self._turn_staged_item[tkey] = staged_ids[0]
            else:
                route = 'IGNORE'
                primitives.append('KEEP')
        elif is_bounded and cluster is not None:
            support = matched_staged_leaves + [leaf]
            n_eff_val = compute_n_eff(support, leaf.timestamp_days, self.cfg.hparams.lambda_decay)
            e_time_val = compute_e_time(n_eff_val, self.cfg.hparams.kappa_t)
            route = 'SCOPED'
            primitives.append('BIND_SCOPE')
            sc_id = self._execute_bind_scope(leaf, cluster)
            new_ids.append(sc_id)
        elif self.cfg.evolution.enable_belief_gate and leaf.certainty_label == 'Tentative_Wish':
            # Hard Modality Invariant (2): Unanchored Tentative_Wish NEVER enters Active via
            # fast-path or finalizes REVISE on its own; strictly isolated in STAGED.
            support = (
                (matched_staged_leaves + [leaf])
                if self.cfg.evolution.enable_staged_buffer
                else [leaf]
            )
            n_eff_val = compute_n_eff(support, leaf.timestamp_days, self.cfg.hparams.lambda_decay)
            e_time_val = compute_e_time(n_eff_val, self.cfg.hparams.kappa_t)
            belief_val = compute_joint_belief(e_time_val, e_event, leaf.certainty_score, self.cfg)
            if self.cfg.evolution.enable_staged_buffer and belief_val >= self.cfg.hparams.theta_noise:
                route = 'STAGED'
                primitives.append('INSERT_STAGED')
                turn_stg = self._turn_staged_item.get(tkey)
                stg_chain = [turn_stg] if (turn_stg and turn_stg in self.tree.items) else matched_staged_ids
                staged_ids = self._execute_insert_staged(
                    leaf,
                    target_active,
                    stg_chain,
                    target_active.domain if target_active is not None else item_domain,
                )
                if staged_ids:
                    self._turn_staged_item[tkey] = staged_ids[0]
            else:
                route = 'IGNORE'
                primitives.append('KEEP')
        elif not trigger_a or is_ripple_companion_detail:
            route = 'KEEP/APPEND'
            primitives.append('KEEP')
            new_id = self.tree.next_item_id('mem')
            self.tree.items[new_id] = AtomicSummaryItem(
                item_id=new_id,
                speaker=leaf.speaker,
                domain=item_domain,
                stmt=leaf.text,
                status='Active',
                valid_start_day=leaf.timestamp_days,
                valid_end_day=None,
                leaf_ids=[leaf.leaf_id],
                staged_leaves=[],
                constraints=[],
                embedding=list(leaf.embedding),
            )
            new_ids.append(new_id)
            if self.cfg.evolution.enable_event_axis and cluster is not None:
                split_res = await self.events.maybe_lazy_split(
                    cluster.cluster_id,
                    session_day=leaf.timestamp_days,
                    session_date_str=session_date_str,
                )
                cluster_split = split_res is not None
        else:
            support = (
                (matched_staged_leaves + [leaf])
                if self.cfg.evolution.enable_staged_buffer
                else [leaf]
            )
            n_eff_val = compute_n_eff(support, leaf.timestamp_days, self.cfg.hparams.lambda_decay)
            e_time_val = compute_e_time(n_eff_val, self.cfg.hparams.kappa_t)
            belief_val = compute_joint_belief(e_time_val, e_event, leaf.certainty_score, self.cfg)
            route, prim = route_belief(belief_val, False, self.cfg)

            if route == 'REVISE':
                if target_active is None and not matched_staged_ids:
                    dummy_old = AtomicSummaryItem(
                        item_id=self.tree.next_item_id('init'),
                        speaker=leaf.speaker,
                        domain=item_domain,
                        stmt=support[0].text,
                        status='Active',
                        valid_start_day=support[0].timestamp_days,
                        leaf_ids=[support[0].leaf_id],
                        embedding=list(support[0].embedding),
                    )
                    self.tree.items[dummy_old.item_id] = dummy_old
                    target_active = dummy_old
                archived_ids, new_ids = await self._execute_patch_archive(
                    leaf,
                    target_active,
                    contradicted_actives,
                    support,
                    matched_staged_ids,
                    item_domain,
                )
                if archived_ids:
                    primitives.append('PATCH_ARCHIVE')
                else:
                    # Compatible additive fact (replaces_old=False): keep both Active
                    route = 'KEEP/APPEND'
                    primitives.append('KEEP')
            elif route == 'STAGED':
                is_one_off_trial = bool(_ONE_OFF_TRIAL_RE.search(leaf.text))
                if not is_one_off_trial:
                    # Confirmed Factual_Action without one-off trial wording is a real-world
                    # fact/event: never swallow it into STAGED even when B < theta_rev!
                    route = 'KEEP/APPEND'
                    primitives.append('KEEP')
                    new_id = self.tree.next_item_id('mem')
                    self.tree.items[new_id] = AtomicSummaryItem(
                        item_id=new_id,
                        speaker=leaf.speaker,
                        domain=item_domain,
                        stmt=leaf.text,
                        status='Active',
                        valid_start_day=leaf.timestamp_days,
                        valid_end_day=None,
                        leaf_ids=[leaf.leaf_id],
                        staged_leaves=[],
                        constraints=[],
                        embedding=list(leaf.embedding),
                    )
                    new_ids.append(new_id)
                else:
                    primitives.append('INSERT_STAGED')
                    staged_ids = self._execute_insert_staged(
                        leaf,
                        target_active,
                        matched_staged_ids,
                        target_active.domain if target_active is not None else item_domain,
                    )
            else:
                primitives.append(prim)

        # Step 4: Channel B — Independent Cross-Cluster Implicit Ripple Gate (Eq. 4 & §3.5).
        # Bypasses NLI conflict gate completely when enable_channel_b=True.
        eff_cluster_end = (
            cluster.end_day
            if (cluster is not None and cluster.end_day is not None)
            else (
                cluster.start_day + self.cfg.hparams.default_bounded_window_days
                if (cluster is not None and cluster.is_bounded)
                else None
            )
        )
        bounded_absence = (
            is_bounded and eff_cluster_end is not None
            and eff_cluster_end >= cluster.start_day + 1
            and leaf.timestamp_days <= eff_cluster_end
            and bool(_ABSENCE_RE.search(leaf.text))
        )
        trigger_b = bool(
            self.cfg.evolution.enable_event_axis
            and self.cfg.evolution.enable_ripple
            and not turn_quarantined_vent
            and not other_speaker_subject
            and cluster is not None
            and (cluster.boundary_type == self.cfg.hparams.channel_b_boundary_type or bounded_absence)
            and leaf.certainty_label == 'Factual_Action'
            and leaf.certainty_score >= self.cfg.hparams.m_fact
            and ((not archived_ids) if self.cfg.evolution.enable_channel_b else (route == 'REVISE'))
        )

        ripple_targets: List[str] = []
        patch_ids: List[str] = []
        if trigger_b and cluster is not None:
            dedup_key = (cluster.cluster_id, f's{leaf.session_id}')
            if dedup_key not in self._processed_ripple_clusters:
                self._processed_ripple_clusters.add(dedup_key)
                ripple_targets, patch_ids = await self._run_channel_b_ripple(leaf, cluster)
                if patch_ids:
                    primitives.append('ATTACH_CONSTRAINT')
                    self._turn_ripple_sources.setdefault(tkey, []).append(
                        (cluster.cluster_id, self._entity_tokens(leaf.text))
                    )

        log = EvolutionActionLog(
            log_id=self._next_log_id(),
            sample_id=leaf.sample_id or 'default',
            session_id=leaf.session_id,
            timestamp_days=leaf.timestamp_days,
            leaf_id=leaf.leaf_id,
            dia_id=leaf.dia_id,
            config_hash=self.cfg.config_hash(),
            cluster_id=cluster.cluster_id if cluster is not None else None,
            cluster_created=attach.cluster_created,
            cluster_split=cluster_split,
            boundary_type=cluster.boundary_type if cluster is not None else None,
            trigger_a=trigger_a,
            trigger_b=trigger_b,
            p_contra_max=p_contra_max,
            p_entail_max=p_entail_max,
            target_item_id=target_active.item_id if target_active is not None else None,
            n_eff=n_eff_val,
            e_time=e_time_val,
            e_event=e_event,
            certainty_score=leaf.certainty_score,
            belief=belief_val,
            route=route,
            primitives=primitives,
            archived_item_ids=archived_ids,
            new_item_ids=new_ids,
            staged_item_ids=staged_ids,
            ripple_target_ids=ripple_targets,
            patch_ids=patch_ids,
        )
        self.action_logs.append(log)
        return log
