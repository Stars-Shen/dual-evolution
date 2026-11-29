# Temporal × Event Dual-Axis Collaborative Memory Evolution (`v1.3-freeze`)

Reference implementation and evaluation suite for the **Temporal × Event Dual-Axis Collaborative Memory Evolution** framework on **LoCoMo Mini-Dev v3** (dynamic memory evolution) and **Original LoCoMo** (zero-regression static & temporal/multi-hop recall verification).

## Frozen Model & Hyperparameter Configuration (`v1.3-freeze`, `config_hash = 07ab2dc4d89e5700`)

All core hyperparameters are locked in [`dual_axis_mem/config.py`](dual_axis_mem/config.py):

- **Backbone Writer & Reader**: `Qwen3-8B` (`temperature=0.0`, `enable_thinking=False`, per-GPU serialized `guided_json`)
- **Embedding Encoder**: `Qwen/Qwen3-Embedding-0.6B` (`SentenceTransformer` Last-Token Pooling, `padding_side="left"`, `normalize_embeddings=True`)
- **NLI Scorer**: `cross-encoder/nli-deberta-v3-large`
- **Stage-1 Extraction**: `stage1-extract-v3` (3-way certainty framing: `Factual_Action`, `Tentative_Wish`, `Emotional_Vent`)
- **Write-Time Dual-Channel, Temporal Window Closure & Causal Temporal Monotonicity**:
  - `theta_rev = 0.46`, `theta_noise = 0.05`, `tau_ret = 0.52`, `top_m = 12`
  - `tau_nli = 0.60`, `tau_ent = 0.55`
  - `tau_ripple = 0.40`, `top_k_ripple_targets = 6`
  - Temporal Window Closure on expired `Bounded_Temporary` clusters (`t_leaf > t_end` closed to future attachments) & retrospective perfect-aspect duration disambiguation
  - Unified Causal Temporal Monotonicity across Channel A (immutable completed episodes & additive entity coexistence) and Channel B (ongoing target eligibility filter)
- **Read-Time Arbitration, `P_leaf` Grounding & Submodular Session Decay**:
  - `top_l = 36`, `delta_scope = 0.25`, `delta_hist = 0.25`, `gamma_sess = 0.025`
  - Submodular intra-session marginal utility: $\tilde{s}(h) = s(h) - \gamma_{\text{sess}} \cdot c_{\text{sess}}(h)$
  - §2.2 `P_leaf -> dia_id` verbatim turn grounding strictly isolated to surviving `Active` items

## Benchmark Checksums

- `locomo3_minidev_v3.json`: `c67c5728a78c34eba1be15fe2cfaf0b210e48fbbec4349919d08f9cf0a0fece0`
- `locomo3_minidev_v3.rubric.json`: Locked `openai/gpt-6-luna` item-level evaluation rubric

## Verified Milestone Results

### 1. Mini-Dev v3 Dynamic Memory Evolution & Full 5-Ablation Study (`Qwen3-8B` Backbone, `n=48`)

Summary reports:
- Main (`v1.3-freeze`): [`results/dual-axis-v13-main/summary.txt`](results/dual-axis-v13-main/summary.txt)
- Full 5-Ablation Markdown & LaTeX tables: [`results/dual-axis-v13-ablations/ablation_summary.md`](results/dual-axis-v13-ablations/ablation_summary.md), [`results/dual-axis-v13-ablations/ablation_table.tex`](results/dual-axis-v13-ablations/ablation_table.tex)

| Method / Variant | Overall | $\Delta$ Overall | Plasticity | Stability | SP-F1 | Hist. | Paired | Act-F1 | Causal | Drift | Scoped | Noise | Ripple |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TiMem (`Qwen3-8B`) | 29/48 (`60.42%`) | -27.08% | 54.17% | 61.11% | 57.43% | 83.33% | 55.56% | — | 83.33% | 66.67% | 66.67% | 50.00% | 0.00% |
| Nemori (`Qwen3-8B`) | 30/48 (`62.50%`) | -25.00% | 58.33% | 55.56% | 56.91% | 100.00% | 61.11% | — | 91.67% | 58.33% | 66.67% | 50.00% | 16.67% |
| Dual-Axis `v1.2-freeze` (`Qwen3-8B`) | 39/48 (`81.25%`) | -6.25% | 91.67% | 66.67% | 77.19% | 83.33% | 66.67% | 80.43% | 83.33% | 83.33% | 75.00% | 83.33% | 83.33% |
| Dual-Axis `v1.2.1` (`gpt-6-luna` Reader) | 40/48 (`83.33%`) | -4.17% | 91.67% | 72.22% | 80.79% | 83.33% | 72.22% | 80.43% | 83.33% | 83.33% | 83.33% | 83.33% | 83.33% |
| **Dual-Axis `v1.3-freeze` (Full, `Qwen3-8B`)** | **42/48 (`87.50%`)** | **—** | **95.83%** | **72.22%** | **82.37%** | **100.00%** | **77.78%** | **81.32%** | **100.00%** | **83.33%** | **83.33%** | **83.33%** | **83.33%** |
| w/o Event Axis | 39/48 (`81.25%`) | -6.25% | 87.50% | 66.67% | 75.68% | 100.00% | 72.22% | 44.44% | 100.00% | 83.33% | 75.00% | 83.33% | 50.00% |
| w/o Belief Gate | 41/48 (`85.42%`) | -2.08% | 87.50% | 77.78% | 82.35% | 100.00% | 83.33% | 50.51% | 100.00% | 83.33% | 91.67% | 83.33% | 50.00% |
| w/o Staged Buffer | 33/48 (`68.75%`) | -18.75% | 87.50% | 38.89% | 53.85% | 83.33% | 55.56% | 71.05% | 91.67% | 41.67% | 83.33% | 33.33% | 83.33% |
| w/o Channel-B Ripple | 40/48 (`83.33%`) | -4.17% | 87.50% | 72.22% | 79.13% | 100.00% | 77.78% | 83.95% | 100.00% | 83.33% | 83.33% | 83.33% | 50.00% |
| w/o Hard Read Mask | 36/48 (`75.00%`) | -12.50% | 70.83% | 72.22% | 71.52% | 100.00% | 66.67% | 81.32% | 91.67% | 75.00% | 75.00% | 83.33% | 33.33% |

### 2. Original LoCoMo Zero-Regression Verification (`conv-41/47/48`, `_inj_` Stripped)

Summary report: [`results/dual-axis-v12-orig-locomo-submod/summary.txt`](results/dual-axis-v12-orig-locomo-submod/summary.txt)

| Method | Backbone | Cat 1–4 Acc (`493`) | Cat-1 Multi-Hop (`72`) | Cat-2 Temporal (`103`) | Cat-3 Open (`31`) | Cat-4 Single-Hop (`287`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TiMem (Hosted Ref) | `gpt-6-luna` | 78.30% (`386`) | 69.44% (`50`) | 78.64% (`81`) | 51.61% (`16`) | 83.28% (`239`) |
| Frozen 3-View Ensemble | `Qwen3-8B` (×3) | 76.27% (`376`) | 58.33% (`42`) | 55.34% (`57`) | 61.29% (`19`) | 89.90% (`258`) |
| **Dual-Axis `v1.2` (`Qwen3-8B` Write + `gpt-6-luna` Read)** | **`Qwen3-8B` / `gpt-6-luna`** | **75.25% (`371`)** | **54.17% (`39`)** | **73.79% (`76`)** | **48.39% (`15`)** | **83.97% (`241`)** |
| **Dual-Axis `v1.2-freeze` (`Qwen3-8B` Full Local)** | **`Qwen3-8B` (×1)** | **73.43% (`362`)** | **54.17% (`39`)** | **71.84% (`74`)** | **48.39% (`15`)** | **81.53% (`234`)** |
| Nemori (Hosted Ref) | `gpt-6-luna` | 72.01% (`355`) | 54.17% (`39`) | 64.08% (`66`) | 41.94% (`13`) | 82.58% (`237`) |
| Dual-Axis `v1.1-freeze` | `Qwen3-8B` (×1) | 68.97% (`340`) | 50.00% (`36`) | 55.34% (`57`) | 41.94% (`13`) | 81.53% (`234`) |

Per-Conversation Official Cat 1–4 Accuracy (`v1.2-freeze`):
- `conv-41`: **81.58%** (`124/152`)
- `conv-47`: **68.00%** (`102/150`)
- `conv-48`: **71.20%** (`136/191`)

## Reproduction Commands

```bash
# 1. Offline unit test suite (zero live model/network calls)
DAM_FORBID_LIVE_MODELS=1 pytest dual_axis_mem/tests -q

# 2. Stage-1 offline extraction & embedding cache
python -m dual_axis_mem.stage1_preprocess

# 3. Mini-Dev v3 streaming evaluation + locked rubric judge
python -m dual_axis_mem.run_minidev_v3 \
  --ablation main \
  --output-dir results/dual-axis-v13-main \
  --judge

# 4. Full 5-variant ablation suite + Markdown/LaTeX table export
python -m dual_axis_mem.run_ablations \
  --output-root results/dual-axis-v13-ablations \
  --main-dir results/dual-axis-v13-main

# 5. Original LoCoMo (622 QAs, _inj_ stripped) zero-regression check
python -m dual_axis_mem.run_orig_locomo_check \
  --ablation main \
  --output-dir results/dual-axis-v12-orig-locomo-submod \
  --judge
```
