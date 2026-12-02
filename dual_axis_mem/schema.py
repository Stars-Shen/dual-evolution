"""Core data structures of the shared-leaf Temporal x Event memory (spec v1.1 §2, §5.1).

Field names follow the v1.1 blueprint. Canonical serialisation uses
``timestamp_days``, ``certainty_label`` and ``certainty_score``; the spec's alternate
names (``timestamp_day``, ``modality_label``, ``modality_score``) are accepted on
input via Pydantic aliases and exposed as read-only properties so both vocabularies
round-trip losslessly.
"""
from __future__ import annotations

import math
from typing import Dict, FrozenSet, List, Literal, Optional, Sequence

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

try:
    from .config import MODALITY_SCORES, EvolutionConfig  # noqa: F401
except ImportError:
    from config import MODALITY_SCORES, EvolutionConfig  # noqa: F401

CertaintyLabel = Literal['Factual_Action', 'Tentative_Wish', 'Emotional_Vent']
ItemStatus = Literal['Active', 'Staged', 'Archived']
BoundaryType = Literal['Bounded_Temporary', 'Permanent_Shift', 'Ongoing_Routine']
# Five atomic differential primitives permitted on the temporal tree (§2.2).
Primitive = Literal['KEEP', 'PATCH_ARCHIVE', 'INSERT_STAGED', 'BIND_SCOPE', 'ATTACH_CONSTRAINT']
# Algorithm 1 return outcomes: KEEP/APPEND (TriggerA = 0) + the four router outcomes of Eq. 10.
Route = Literal['KEEP/APPEND', 'APPEND', 'KEEP', 'SCOPED', 'REVISE', 'STAGED', 'IGNORE']

NORM_TOLERANCE = 1e-3
PROB_EPS = 1e-6


def _clamp_unit_prob(value: Optional[float], name: str) -> Optional[float]:
    if value is None:
        return None
    if not math.isfinite(value) or value < -PROB_EPS or value > 1.0 + PROB_EPS:
        raise ValueError(f'{name} must lie in [0, 1] (got {value})')
    return min(1.0, max(0.0, float(value)))


def _check_unit_norm(vector: Sequence[float], name: str) -> None:
    if not vector:
        raise ValueError(f'{name} must be a non-empty vector')
    norm = math.sqrt(math.fsum(x * x for x in vector))
    if not math.isfinite(norm) or abs(norm - 1.0) > NORM_TOLERANCE:
        raise ValueError(f'{name} must be L2-normalised (got norm={norm:.6f})')


class _Model(BaseModel):
    model_config = ConfigDict(extra='forbid', populate_by_name=True, validate_assignment=True)


# --------------------------------------------------------------------------- #
# §2.1 Shared atomic evidence pool:  u_i = (text_i, tau_i, s_i, e_i, m_i)
# --------------------------------------------------------------------------- #
class AtomicLeaf(_Model):
    leaf_id: str = Field(min_length=1)  # unique id: {sample_id}_s{session_id}_{idx:03d}
    sample_id: str = ''
    speaker: str = Field(min_length=1)
    text: str = Field(min_length=1)
    timestamp_days: float = Field(ge=0.0, validation_alias=AliasChoices('timestamp_days', 'timestamp_day'))
    session_id: int = Field(ge=1)
    dia_id: str = Field(min_length=1)  # normalised runtime id "D{session}:{turn}"
    embedding: List[float]
    certainty_label: CertaintyLabel = Field(
        validation_alias=AliasChoices('certainty_label', 'modality_label'))
    certainty_score: float = Field(
        gt=0.0, le=1.0, validation_alias=AliasChoices('certainty_score', 'modality_score'))

    @model_validator(mode='before')
    @classmethod
    def _derive_defaults(cls, data):
        if isinstance(data, dict):
            updated = dict(data)
            if not ({'certainty_score', 'modality_score'} & updated.keys()):
                label = updated.get('certainty_label', updated.get('modality_label'))
                if label in MODALITY_SCORES:
                    updated['certainty_score'] = MODALITY_SCORES[label]
            if not updated.get('sample_id') and isinstance(updated.get('leaf_id'), str):
                lid = updated['leaf_id']
                if '_s' in lid:
                    updated['sample_id'] = lid.split('_s', 1)[0]
            return updated
        return data

    @field_validator('dia_id')
    @classmethod
    def _no_injection_marker(cls, value: str) -> str:
        if '_inj_' in value:
            raise ValueError('raw "_inj_" dia_id leaked into a leaf; normalise first')
        return value

    @field_validator('embedding')
    @classmethod
    def _unit_embedding(cls, value: List[float]) -> List[float]:
        _check_unit_norm(value, 'embedding')
        return value

    @model_validator(mode='after')
    def _score_matches_label(self) -> 'AtomicLeaf':
        expected = MODALITY_SCORES[self.certainty_label]
        if not math.isclose(self.certainty_score, expected, abs_tol=1e-9):
            raise ValueError(f'certainty_score {self.certainty_score} != m({self.certainty_label})={expected}')
        return self

    # Spec-name read-only accessors
    @property
    def timestamp_day(self) -> float:
        return self.timestamp_days

    @property
    def modality_label(self) -> str:
        return self.certainty_label

    @property
    def modality_score(self) -> float:
        return self.certainty_score


# --------------------------------------------------------------------------- #
# §3.5 [v1.1] Write-time materialised cross-cluster constraint patch
# --------------------------------------------------------------------------- #
class ConstraintPatch(_Model):
    patch_id: str = Field(min_length=1)
    source_cluster_id: str = Field(min_length=1)  # Permanent_Shift cluster ID that triggered it
    constraint_text: str = Field(min_length=1)  # concrete natural-language constraint description
    created_day: float = Field(ge=0.0)  # effective timestamp
    valid_from_day: Optional[float] = None
    valid_until_day: Optional[float] = None

    def applies_at(self, day: float) -> bool:
        start = self.created_day if self.valid_from_day is None else max(self.created_day, self.valid_from_day)
        return start <= day and (self.valid_until_day is None or day <= self.valid_until_day)

    probe_query: Optional[str] = None  # optional Q_probe(C_k) query that hit the target item
    ripple_score: Optional[float] = None  # optional Eq. 11 R(C_k, h)
    embedding: Optional[List[float]] = None  # optional e(stmt + constraint_text) for read-time recall

    @field_validator('ripple_score')
    @classmethod
    def _valid_ripple_score(cls, value: Optional[float]) -> Optional[float]:
        return _clamp_unit_prob(value, 'ripple_score')

    @field_validator('embedding')
    @classmethod
    def _unit_patch_embedding(cls, value: Optional[List[float]]) -> Optional[List[float]]:
        if value is not None:
            _check_unit_norm(value, 'embedding')
        return value


# --------------------------------------------------------------------------- #
# §2.2 Structured atomic item: h = (id, stmt, status, [t_start, t_end], P_leaf, C_patch)
# --------------------------------------------------------------------------- #
class AtomicSummaryItem(_Model):
    item_id: str = Field(min_length=1)
    speaker: str = Field(min_length=1)
    domain: str = Field(default='general', min_length=1)
    stmt: str = Field(min_length=1)
    status: ItemStatus
    valid_start_day: float = Field(ge=0.0)
    valid_end_day: Optional[float] = None  # None while Active / Staged
    leaf_ids: List[str] = Field(default_factory=list)  # P_leaf
    staged_leaves: List[str] = Field(default_factory=list)  # staged observation slot (Eq. 5 dedup)
    constraints: List[ConstraintPatch] = Field(
        default_factory=list,
        validation_alias=AliasChoices('constraints', 'constraint_patches'),
    )  # [v1.1] C_patch
    embedding: Optional[List[float]] = None  # optional e(h) from encode_memory(stmt) (Eq. 3, 11, 12)
    scope_cluster_id: Optional[str] = None  # non-None when bound via BIND_SCOPE

    @property
    def constraint_patches(self) -> List[ConstraintPatch]:
        return self.constraints

    @field_validator('embedding')
    @classmethod
    def _unit_item_embedding(cls, value: Optional[List[float]]) -> Optional[List[float]]:
        if value is not None:
            _check_unit_norm(value, 'embedding')
        return value

    @model_validator(mode='after')
    def _interval_matches_status(self) -> 'AtomicSummaryItem':
        if self.status == 'Archived':
            if self.valid_end_day is None:
                raise ValueError('Archived items require valid_end_day (PATCH_ARCHIVE timestamp)')
            if self.valid_end_day < self.valid_start_day:
                raise ValueError('valid_end_day precedes valid_start_day')
        elif self.valid_end_day is not None:
            raise ValueError(f'{self.status} items must have valid_end_day=None')
        if len({p.patch_id for p in self.constraints}) != len(self.constraints):
            raise ValueError('duplicate patch_id in constraints')
        return self

    def is_valid_at(self, day: float, *, inclusive_end: bool = False) -> bool:
        """Validity interval check ([t_start, t_end) by default, [t_start, t_end] for Eq. 12)."""
        if day < self.valid_start_day:
            return False
        if self.valid_end_day is None:
            return True
        if inclusive_end or math.isclose(self.valid_start_day, self.valid_end_day, abs_tol=1e-9):
            return day <= self.valid_end_day
        return day < self.valid_end_day


# --------------------------------------------------------------------------- #
# §2.3 Event cluster node C_k
# --------------------------------------------------------------------------- #
class EventCluster(_Model):
    cluster_id: str = Field(min_length=1)
    domain: str = Field(min_length=1)  # D(C_k)
    summary: str = ''  # sum(C_k)
    centroid: List[float]  # c_k, L2-normalised
    start_day: float = Field(ge=0.0)  # t_k^min
    end_day: Optional[float] = None  # t_k^end (explicit end for Bounded_Temporary)
    boundary_type: BoundaryType  # b_k
    salience: float = 0.0  # Psi(C_k), Eq. 7
    leaf_ids: List[str] = Field(default_factory=list)
    speaker: Optional[str] = None  # optional speaker scope

    @field_validator('centroid')
    @classmethod
    def _unit_centroid(cls, value: List[float]) -> List[float]:
        _check_unit_norm(value, 'centroid')
        return value

    @field_validator('salience')
    @classmethod
    def _valid_salience(cls, value: float) -> float:
        clamped = _clamp_unit_prob(value, 'salience')
        assert clamped is not None
        return clamped

    @model_validator(mode='after')
    def _span(self) -> 'EventCluster':
        if self.end_day is not None and self.end_day < self.start_day:
            raise ValueError('end_day precedes start_day')
        return self

    @property
    def is_bounded(self) -> bool:  # I_bounded(C_k)
        return self.boundary_type == 'Bounded_Temporary'


# --------------------------------------------------------------------------- #
# Process log (one record per incoming leaf, Algorithm 1) -> Memory Action F1
# --------------------------------------------------------------------------- #
_ROUTE_LABELS: Dict[str, FrozenSet[str]] = {
    'REVISE': frozenset({'REVISE', 'ARCHIVE'}),
    'STAGED': frozenset({'STAGED'}),
    'SCOPED': frozenset({'SCOPED'}),
    'IGNORE': frozenset({'KEEP'}),
    'APPEND': frozenset({'KEEP'}),
    'KEEP': frozenset({'KEEP'}),
    'KEEP/APPEND': frozenset({'KEEP'}),
}
_ROUTE_PRIMITIVE: Dict[str, str] = {
    'REVISE': 'PATCH_ARCHIVE',
    'STAGED': 'INSERT_STAGED',
    'SCOPED': 'BIND_SCOPE',
    'IGNORE': 'KEEP',
    'APPEND': 'KEEP',
    'KEEP': 'KEEP',
    'KEEP/APPEND': 'KEEP',
}
_NOOP_ROUTES: FrozenSet[str] = frozenset({'IGNORE', 'APPEND', 'KEEP', 'KEEP/APPEND'})


class EvolutionActionLog(_Model):
    log_id: str = Field(min_length=1)
    sample_id: str = Field(min_length=1)
    session_id: int = Field(ge=1)
    timestamp_days: float = Field(ge=0.0)
    leaf_id: str = Field(min_length=1)
    dia_id: str = Field(min_length=1)
    config_hash: str = ''  # DualAxisConfig.config_hash() -> ablation / sweep provenance
    # Event axis
    cluster_id: Optional[str] = None
    cluster_created: bool = False
    cluster_split: bool = False  # True when Eq. 13 lazy 2-Means split fired
    boundary_type: Optional[BoundaryType] = None
    # Dual-channel trigger (Eq. 3 / Eq. 4)
    trigger_a: bool = False
    trigger_b: bool = False
    p_contra_max: Optional[float] = None
    p_entail_max: Optional[float] = None
    target_item_id: Optional[str] = None  # h*
    # Belief scoring (Eq. 5-9)
    n_eff: Optional[float] = Field(default=None, ge=0.0)
    e_time: Optional[float] = None
    e_event: Optional[float] = None
    certainty_score: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    belief: Optional[float] = None
    # Decision
    route: Route
    primitives: List[Primitive] = Field(min_length=1)
    archived_item_ids: List[str] = Field(default_factory=list)
    new_item_ids: List[str] = Field(default_factory=list)
    staged_item_ids: List[str] = Field(default_factory=list)
    ripple_target_ids: List[str] = Field(default_factory=list)  # items with R(C_k, h) >= tau_ripple
    patch_ids: List[str] = Field(default_factory=list)  # ATTACH_CONSTRAINT outputs
    note: Optional[str] = None

    @field_validator('p_contra_max', 'p_entail_max', 'e_time', 'e_event', 'belief')
    @classmethod
    def _valid_unit_scores(cls, value: Optional[float], info) -> Optional[float]:
        return _clamp_unit_prob(value, info.field_name)

    @model_validator(mode='after')
    def _consistent(self) -> 'EvolutionActionLog':
        required = _ROUTE_PRIMITIVE[self.route]
        if required not in self.primitives:
            raise ValueError(f'route {self.route} requires primitive {required}')
        if ('ATTACH_CONSTRAINT' in self.primitives) != bool(self.patch_ids):
            raise ValueError('ATTACH_CONSTRAINT and patch_ids must co-occur')
        if self.route == 'REVISE' and not self.archived_item_ids:
            raise ValueError('REVISE must record at least one archived_item_ids entry')
        return self

    def action_labels(self) -> FrozenSet[str]:
        """Labels in the Mini-Dev v3 gold vocabulary used to compute Memory Action F1."""
        if 'ATTACH_CONSTRAINT' in self.primitives and self.route in _NOOP_ROUTES:
            return frozenset({'RIPPLE_UPDATE'})
        labels = set(_ROUTE_LABELS[self.route])
        if 'ATTACH_CONSTRAINT' in self.primitives:
            labels.add('RIPPLE_UPDATE')
        return frozenset(labels)


__all__ = [
    'AtomicLeaf', 'ConstraintPatch', 'AtomicSummaryItem', 'EventCluster', 'EvolutionActionLog',
    'EvolutionConfig', 'CertaintyLabel', 'ItemStatus', 'BoundaryType', 'Primitive', 'Route',
]
