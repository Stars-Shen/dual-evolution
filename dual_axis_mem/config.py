"""Central configuration for the dual-axis (Temporal x Event) memory engine (spec v1.1).

Every default hyper-parameter from spec Table 4, the model / endpoint configuration
(local Qwen3-8B vLLM replicas, local Qwen/Qwen3-Embedding-0.6B 1024-d encoder,
DeBERTa-v3-large NLI path), disk cache paths, and all boolean ablation switches are
centralised here so main runs, ablations, and theta_rev sweeps require zero core edits.

Values marked ``[spec: unspecified]`` appear in v1.1 equations/algorithms without a
fixed number in the PDF and serve as initial defaults for Mini-Dev v3 calibration.
Cosine-dependent thresholds ``tau_attach=0.65`` and ``theta_var=0.20`` are empirically
calibrated on the frozen ``Qwen/Qwen3-Embedding-0.6B`` Stage-1 cache (2,166 leaves);
``tau_ripple=0.45`` awaits Stage-2 asymmetric probe x NLI verification.

Environment overrides (paths / endpoints only, never hyper-parameters):
    DAM_DATASET, DAM_CACHE_DIR, DAM_QWEN_ENDPOINTS (comma-separated),
    DAM_EMBED_MODEL, DAM_EMBED_MODEL_ID, DAM_EMBED_BACKEND,
    DAM_EMBED_VLLM_ENDPOINT, DAM_NLI_MODEL
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Literal, Mapping, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_ROOT.parent  # /home/wqshen/dual-evolution
MEMEVO_ROOT = Path('/home/wqshen/memory-evolution')  # shared local models / serving runtime

# --------------------------------------------------------------------------- #
# Fixed enumerations / priors (spec §2.1, §3.3)
# --------------------------------------------------------------------------- #
CERTAINTY_LABELS: Tuple[str, ...] = ('Factual_Action', 'Tentative_Wish', 'Emotional_Vent')
# m_i: Factual_Action -> 1.00, Tentative_Wish -> 0.45, Emotional_Vent -> 0.15   (Eq. 1)
MODALITY_SCORES: Dict[str, float] = {
    'Factual_Action': 1.00,
    'Tentative_Wish': 0.45,
    'Emotional_Vent': 0.15,
}
BOUNDARY_TYPES: Tuple[str, ...] = ('Bounded_Temporary', 'Permanent_Shift', 'Ongoing_Routine')
# omega(b_k) in Eq. 8. Bounded_Temporary is zeroed by (1 - I_bounded) as well.
BOUNDARY_PRIOR_OMEGA: Dict[str, float] = {
    'Permanent_Shift': 1.00,
    'Ongoing_Routine': 0.15,
    'Bounded_Temporary': 0.00,
}

# Frozen benchmark: rubric (locomo3_minidev_v3.rubric.json) is hash-bound to this SHA-256.
MINIDEV_V3_SHA256 = 'c67c5728a78c34eba1be15fe2cfaf0b210e48fbbec4349919d08f9cf0a0fece0'

# Asymmetric instruction template for Qwen/Qwen3-Embedding-0.6B query/probe encoding.
QWEN3_EMBED_QUERY_INSTRUCTION_TEMPLATE = (
    'Instruct: Given a conversational query, retrieve relevant user memory statements '
    'and event constraints\nQuery: {text}'
)

# Thresholds originally estimated for bge-m3; must be calibrated against Qwen3-Embedding-0.6B.
EMBEDDING_CALIBRATION_PARAMS: Tuple[str, ...] = ('tau_attach', 'theta_var', 'tau_ripple')

# Canonical 3-zone physical context headers for Algorithm 2 / §3.6 read-time partitioning.
PROMPT_PARTITION_HEADERS: Dict[str, str] = {
    'temporary_override': '[ACTIVE TEMPORARY OVERRIDE (Valid {t1}–{t2})]',
    'active_baseline': '[ACTIVE BASELINE & MATERIALIZED CONSTRAINTS]',
    'archived_history': '[ARCHIVED HISTORY (Valid {t_start}–{t_end})]',
}


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


def _env_endpoints() -> Tuple[str, ...]:
    value = os.environ.get('DAM_QWEN_ENDPOINTS')
    if value:
        return tuple(v.strip().rstrip('/') for v in value.split(',') if v.strip())
    # Same two local vLLM 0.8.5.post1 BF16 replicas used by the TiMem / Nemori baselines.
    return ('http://127.0.0.1:18200/v1', 'http://127.0.0.1:18201/v1')


# --------------------------------------------------------------------------- #
# Model configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LLMConfig:
    """Qwen3-8B served by vLLM (OpenAI-compatible /v1/chat/completions)."""
    model_name: str = 'Qwen3-8B'
    endpoints: Tuple[str, ...] = field(default_factory=_env_endpoints)
    model_manifest: Path = MEMEVO_ROOT / 'configs/qwen3-model.json'
    serving: str = 'vllm-0.8.5.post1-bf16'
    temperature: float = 0.0
    enable_thinking: bool = False  # hard requirement; client refuses True
    # 'guided_json' -> vLLM top-level {"guided_json": schema}
    # 'json_schema' -> OpenAI {"response_format": {"type": "json_schema", ...}}
    guided_decoding: Literal['guided_json', 'json_schema'] = 'guided_json'
    guided_decoding_backend: Optional[str] = None  # None -> server default (xgrammar w/ fallback)
    max_tokens_extract: int = 12288
    request_timeout_s: float = 900.0
    concurrency: int = 16  # asyncio semaphore across dual vLLM replicas (8 per replica)
    max_retries: int = 4  # extra attempts after the initial try
    retry_backoff_base_s: float = 2.0
    retry_backoff_max_s: float = 30.0


@dataclass(frozen=True)
class EmbeddingConfig:
    """Local Qwen/Qwen3-Embedding-0.6B (1024-d) configuration.

    Must use official pooling via ``sentence_transformers.SentenceTransformer``
    (native ``padding_side="left"`` + Last-Token Pooling + ``normalize_embeddings=True``)
    or an OpenAI-compatible vLLM ``/v1/embeddings`` server. Hand-written AutoModel
    Mean/CLS pooling is strictly prohibited.
    """
    model_id: str = field(
        default_factory=lambda: os.environ.get('DAM_EMBED_MODEL_ID', 'Qwen/Qwen3-Embedding-0.6B'))
    model_path: Path = field(default_factory=lambda: _env_path(
        'DAM_EMBED_MODEL', MEMEVO_ROOT / 'models/Qwen3-Embedding-0.6B'))
    embedding_dim: int = 1024
    backend: Literal['sentence_transformers', 'vllm'] = field(
        default_factory=lambda: os.environ.get('DAM_EMBED_BACKEND', 'sentence_transformers'))  # type: ignore[arg-type]
    vllm_endpoint: Optional[str] = field(
        default_factory=lambda: os.environ.get('DAM_EMBED_VLLM_ENDPOINT'))
    device: str = 'cpu'
    batch_size: int = 32
    padding_side: Literal['left'] = 'left'  # required by Qwen3-Embedding Last-Token Pooling
    normalize_embeddings: bool = True  # always L2-normalise (||e_i||_2 = 1)
    # Dual symmetric/asymmetric prefixes:
    #   encode_memory -> no prefix (atomic leaves, cluster summaries, summary items)
    #   encode_query  -> instruction prefix (read-time user queries & ripple probes)
    memory_prefix: str = ''
    query_instruction_template: str = QWEN3_EMBED_QUERY_INSTRUCTION_TEMPLATE

    def format_query(self, text: str) -> str:
        return self.query_instruction_template.format(text=text)


@dataclass(frozen=True)
class NLIConfig:
    """Local DeBERTa-v3-large NLI cross-encoder (used by belief_gate / event_hierarchy)."""
    model_id: str = 'cross-encoder/nli-deberta-v3-large'
    model_path: Path = field(default_factory=lambda: _env_path(
        'DAM_NLI_MODEL', WORKSPACE_ROOT / 'models/nli-deberta-v3-large'))
    fallback_base_path: Path = MEMEVO_ROOT / 'models/nli-deberta-v3-base'
    # 'auto' selects cuda:0 fp16 (~850 MiB) when >= 1.5 GiB VRAM is free, else cpu
    device: str = field(default_factory=lambda: os.environ.get('DAM_NLI_DEVICE', 'auto'))
    use_fp16_on_cuda: bool = True
    cpu_threads: int = 8
    batch_size: int = 32
    max_length: int = 256
    # Verified against cross-encoder/nli-deberta-v3-large config.json id2label:
    # {"0": "contradiction", "1": "entailment", "2": "neutral"}.
    label_names: Tuple[str, ...] = ('contradiction', 'entailment', 'neutral')


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PathsConfig:
    dataset: Path = field(default_factory=lambda: _env_path(
        'DAM_DATASET', WORKSPACE_ROOT / 'locomo3_minidev_v3.json'))
    # None disables the frozen-hash assertion (unit tests / other datasets).
    expected_dataset_sha256: Optional[str] = MINIDEV_V3_SHA256
    cache_dir: Path = field(default_factory=lambda: _env_path('DAM_CACHE_DIR', PROJECT_ROOT / 'cache'))

    @property
    def stage1_db(self) -> Path:
        return self.cache_dir / 'stage1.sqlite'

    @property
    def stage1_export_dir(self) -> Path:
        return self.cache_dir / 'stage1'

    @property
    def nli_cache_db(self) -> Path:  # reserved for belief_gate offline NLI cache
        return self.cache_dir / 'nli_scores.sqlite'

    @property
    def cluster_cls_cache_db(self) -> Path:  # deterministic T=0 cluster micro-classification cache
        return self.cache_dir / 'cluster_cls_cache.sqlite'


# --------------------------------------------------------------------------- #
# Stage-1 preprocessing knobs
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Stage1Config:
    prompt_version: str = 'stage1-extract-v3'  # part of content_hash; bump to invalidate
    include_image_captions: bool = True  # LoCoMo blip_caption -> "[shares a photo: ...]"
    max_statements_per_session: int = 140
    max_statement_chars: int = 400
    # Retain only these top-level sample keys; gold/annotation fields (evolution_qa, qa,
    # event_summary, observation, session_summary) are stripped before preprocessing.
    keep_sample_keys: Tuple[str, ...] = ('sample_id', 'conversation')


# --------------------------------------------------------------------------- #
# Hyper-parameters (spec Table 3 / Table 4 + equations)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class HyperParams:
    # Eq. 9 joint belief: B = alpha*E_time + beta*E_event + gamma*m_new
    alpha: float = 0.42
    beta: float = 0.44
    gamma: float = 0.14
    # Eq. 10 four-state router (calibrated within Table 4 [0.42, 0.58] preserving Table 3 7 scenarios)
    theta_rev: float = 0.46
    theta_noise: float = 0.05
    # Eq. 5-6 cross-session recurrence
    half_life_days: float = 30.0  # lambda_decay = ln(2) / T_half ~= 0.0231 / day
    kappa_t: float = 1.5
    # Eq. 7-8 event-axis anchoring
    eta: float = 0.80
    kappa_c: float = 0.50
    omega: Mapping[str, float] = field(default_factory=lambda: dict(BOUNDARY_PRIOR_OMEGA))
    # §3.1 incremental attach (O(K))
    # Calibrated on Qwen3-Embedding-0.6B Stage-1 cache (diff-event p95=0.642 vs same-event
    # attach p25=0.655, mean=0.730; Table 4 bge-m3 prior estimate was 0.72).
    tau_attach: float = 0.65
    top_k_clusters: int = 5  # [spec: unspecified] Top-K clusters scanned on attach
    # Conservative fallback window (days) when a Bounded_Temporary event states no explicit duration/date
    default_bounded_window_days: float = 7.0
    # Eq. 3 Channel A (explicit Active conflict OR Staged positive entailment)
    # Calibrated on Qwen3-Embedding-0.6B (covers cross-phrasing causal shifts >= 0.526)
    tau_ret: float = 0.52
    top_m: int = 12  # [spec: unspecified] Top-M active items passed to NLI
    tau_nli: float = 0.60  # p_contra threshold
    tau_ent: float = 0.55  # p_entail threshold (within Table 4 [0.50, 0.75])
    # Eq. 4 Channel B (Permanent_Shift AND m_new >= m_fact), bypasses NLI conflict gate
    channel_b_boundary_type: Literal['Permanent_Shift'] = 'Permanent_Shift'
    m_fact: float = 1.00  # [spec: unspecified] 1.00 == Factual_Action leaves trigger Channel B
    # Eq. 11 cross-cluster ripple + write-time constraint materialisation
    tau_ripple: float = 0.40  # calibrated within Table 4 [0.35, 0.55] for asymmetric query probes
    top_k_ripple_targets: int = 6  # cap materialization LLM calls to top-6 highest-R targets
    n_probe_queries: int = 3  # spec §3.5: "2-3" probe queries per Permanent_Shift cluster
    ripple_probe_dimensions: Tuple[str, ...] = (
        'residence', 'commute', 'time_availability', 'pet_family_care', 'diet_restriction')
    # Eq. 12 read-time rerank (Algorithm 2)
    delta_scope: float = 0.25
    delta_hist: float = 0.25  # [spec: unspecified] mirrors delta_scope
    top_l: int = 36  # Recall depth before applying the partitioned Reader's baseline budget
    baseline_render_limit: int = 36
    gamma_sess: float = 0.025  # Submodular intra-session marginal decay for unified single/multi-hop recall
    # Eq. 13 lazy local 2-Means split
    n_min: int = 6  # [spec: unspecified] minimum cluster size before split check
    # Calibrated on Qwen3-Embedding-0.6B Stage-1 cache (single-event Var(C_k) p95=0.197 vs
    # merged-2-events Var(C1 U C2) p10=0.199, mean=0.227; Table 4 bge-m3 estimate was 0.35).
    theta_var: float = 0.20
    theta_cr: float = 0.30  # [spec: unspecified] internal NLI contradiction-rate split floor
    # Staged TTL garbage collection (§3.4)
    ttl_days: float = 60.0  # [spec: unspecified] T_TTL
    eps_gc: float = 0.25  # [spec: unspecified] epsilon_gc on decayed N_eff

    @property
    def lambda_decay(self) -> float:
        return math.log(2.0) / self.half_life_days

    def validate(self) -> None:
        if not math.isclose(self.alpha + self.beta + self.gamma, 1.0, abs_tol=1e-6):
            raise ValueError('alpha + beta + gamma must equal 1 (Eq. 9)')
        if not 0.0 <= self.theta_noise < self.theta_rev <= 1.0:
            raise ValueError('require 0 <= theta_noise < theta_rev <= 1 (Eq. 10)')
        for name in ('alpha', 'beta', 'gamma', 'eta', 'tau_nli', 'tau_ent', 'tau_attach',
                     'tau_ripple', 'tau_ret', 'm_fact', 'theta_var', 'theta_cr'):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f'{name} must lie in [0, 1]')
        if self.baseline_render_limit < 1:
            raise ValueError('baseline render budgets must be positive')
        if self.half_life_days <= 0 or self.kappa_t <= 0 or self.kappa_c <= 0:
            raise ValueError('half_life_days, kappa_t, kappa_c must be positive')
        if set(self.omega) != set(BOUNDARY_TYPES):
            raise ValueError('omega must cover every boundary type')


# Table 4 Mini-Dev search intervals (for sweeps; not hard-coded in algorithm logic).
SEARCH_SPACE: Dict[str, Tuple[float, float]] = {
    'alpha': (0.35, 0.50),
    'beta': (0.35, 0.50),
    'theta_rev': (0.42, 0.58),
    'kappa_t': (1.0, 2.0),
    'eta': (0.70, 0.90),
    'tau_nli': (0.50, 0.75),
    'tau_ent': (0.50, 0.75),
    'tau_attach': (0.60, 0.75),  # Qwen3-Embedding-0.6B calibrated interval (centred at 0.65)
    'theta_var': (0.16, 0.25),   # Qwen3-Embedding-0.6B calibrated interval (centred at 0.20)
    'tau_ripple': (0.35, 0.55),  # 待结合 Stage-2 encode_query x NLI p_contra 复核
    'delta_scope': (0.15, 0.35),
}
THETA_REV_SWEEP: Tuple[float, ...] = tuple(round(0.42 + 0.02 * i, 2) for i in range(9))  # 0.42..0.58


# --------------------------------------------------------------------------- #
# Boolean ablation switches (spec §5.1 EvolutionConfig + alias compatibility)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EvolutionConfig:
    """Unified boolean ablation switches.

    Supports both the §5.1 blueprint names (``enable_ripple_materialization``,
    ``enable_hard_read_mask``) and the short Stage-2 names (``enable_ripple``,
    ``enable_read_routing``) interchangeably.
    """
    # --- Five primary v1.1 ablation switches ---
    enable_event_axis: bool = True              # False -> pure temporal tree
    enable_belief_gate: bool = True             # False -> direct overwrite without gating
    enable_staged_buffer: bool = True           # False -> disable Staged slot & cross-session accumulation
    enable_ripple_materialization: bool = True  # False -> disable Channel B write-time ConstraintPatch
    enable_hard_read_mask: bool = True          # False -> soft ranking over mixed unpartitioned context
    # --- Synchronised aliases (None -> inherit canonical field above) ---
    enable_ripple: Optional[bool] = None
    enable_read_routing: Optional[bool] = None
    # --- Additional v1.1 diagnostic boolean switches ---
    enable_channel_b: bool = True               # False -> v1.0 single NLI gate (no Permanent_Shift bypass)
    enable_staged_entailment_trigger: bool = True  # False -> v1.0 Channel A (p_contra only, no S_cand p_entail)
    use_noisy_or_fusion: bool = False           # True  -> probabilistic Noisy-OR 1-(1-E_time)(1-E_event) (§3.4)

    def __post_init__(self) -> None:
        if self.enable_ripple is not None:
            object.__setattr__(self, 'enable_ripple_materialization', bool(self.enable_ripple))
        object.__setattr__(self, 'enable_ripple', bool(self.enable_ripple_materialization))

        if self.enable_read_routing is not None:
            object.__setattr__(self, 'enable_hard_read_mask', bool(self.enable_read_routing))
        object.__setattr__(self, 'enable_read_routing', bool(self.enable_hard_read_mask))


ABLATIONS: Dict[str, EvolutionConfig] = {
    'main': EvolutionConfig(),
    'wo_event_axis': EvolutionConfig(enable_event_axis=False),
    'wo_belief_gate': EvolutionConfig(enable_belief_gate=False),
    'wo_staged_buffer': EvolutionConfig(enable_staged_buffer=False),
    'wo_ripple_materialization': EvolutionConfig(enable_ripple_materialization=False),
    'wo_ripple': EvolutionConfig(enable_ripple=False),
    'wo_hard_read_mask': EvolutionConfig(enable_hard_read_mask=False),
    'wo_read_routing': EvolutionConfig(enable_read_routing=False),
    'diag_single_channel': EvolutionConfig(enable_channel_b=False),
    'diag_no_staged_entailment': EvolutionConfig(enable_staged_entailment_trigger=False),
    'diag_noisy_or': EvolutionConfig(use_noisy_or_fusion=True),
}


# --------------------------------------------------------------------------- #
# Top-level config bundle
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DualAxisConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    nli: NLIConfig = field(default_factory=NLIConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    stage1: Stage1Config = field(default_factory=Stage1Config)
    hparams: HyperParams = field(default_factory=HyperParams)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)

    def __post_init__(self) -> None:
        self.hparams.validate()
        if self.llm.enable_thinking:
            raise ValueError('Qwen3-8B must run with enable_thinking=False')
        if not self.llm.endpoints:
            raise ValueError('at least one Qwen3-8B endpoint is required')
        if not self.embedding.normalize_embeddings:
            raise ValueError('embedding.normalize_embeddings must be True (Eq. 1 requires ||e_i||_2 = 1)')
        if self.embedding.padding_side != 'left':
            raise ValueError('Qwen3-Embedding requires padding_side="left" for Last-Token Pooling')
        if self.embedding.memory_prefix != '':
            raise ValueError('encode_memory must not prepend any instruction prefix')
        if '{text}' not in self.embedding.query_instruction_template:
            raise ValueError('query_instruction_template must contain "{text}" placeholder')
        if self.embedding.backend == 'vllm' and not self.embedding.vllm_endpoint:
            raise ValueError('vllm embedding backend requires embedding.vllm_endpoint')

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(dataclasses.asdict(self))

    def config_hash(self) -> str:
        """Stable 16-hex-char fingerprint of all settings for logs and run manifests."""
        blob = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def replace(self, **sections: Any) -> 'DualAxisConfig':
        """Override whole sections or nested fields, e.g. replace(hparams={'theta_rev': 0.5})."""
        updates = {}
        for name, value in sections.items():
            current = getattr(self, name)
            updates[name] = dataclasses.replace(current, **value) if isinstance(value, dict) else value
        return dataclasses.replace(self, **updates)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def get_config(ablation: str = 'main', **sections: Any) -> DualAxisConfig:
    cfg = DualAxisConfig(evolution=ABLATIONS[ablation])
    return cfg.replace(**sections) if sections else cfg


def theta_rev_sweep_configs(base: Optional[DualAxisConfig] = None) -> Dict[float, DualAxisConfig]:
    base = base or DualAxisConfig()
    return {t: base.replace(hparams={'theta_rev': t}) for t in THETA_REV_SWEEP}
