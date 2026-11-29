# Temporal × Event Dual-Axis Collaborative Memory Evolution (`v1.2-freeze`)

Reference implementation and evaluation suite for the **Temporal × Event Dual-Axis Collaborative Memory Evolution** framework on **LoCoMo Mini-Dev v3** (dynamic memory evolution) and **Original LoCoMo** (zero-regression static & temporal/multi-hop recall verification).

## Frozen Model & Hyperparameter Configuration (`v1.2-freeze`, `config_hash = 07ab2dc4d89e5700`)

All core hyperparameters are locked in [`dual_axis_mem/config.py`](dual_axis_mem/config.py):

- **Backbone Writer & Reader**: `Qwen3-8B` (`temperature=0.0`, `enable_thinking=False`, per-GPU serialized `guided_json`)
- **Embedding Encoder**: `Qwen/Qwen3-Embedding-0.6B` (`SentenceTransformer` Last-Token Pooling, `padding_side="left"`, `normalize_embeddings=True`)
- **NLI Scorer**: `cross-encoder/nli-deberta-v3-large`
- **Stage-1 Extraction**: `stage1-extract-v3` (3-way certainty framing: `Factual_Action`, `Tentative_Wish`, `Emotional_Vent`)
- **Write-Time Dual-Channel & Causal Temporal Monotonicity**:
  - `theta_rev = 0.46`, `theta_noise = 0.05`, `tau_ret = 0.52`, `top_m = 12`
  - `tau_nli = 0.60`, `tau_ent = 0.55`
  - `tau_ripple = 0.40`, `top_k_ripple_targets = 6`
  - Unified Causal Temporal Monotonicity across Channel A (immutable completed episodes & additive entity coexistence) and Channel B (ongoing target eligibility filter)
- **Read-Time Arbitration, `P_leaf` Grounding & Submodular Session Decay**:
  - `top_l = 36`, `delta_scope = 0.25`, `delta_hist = 0.25`, `gamma_sess = 0.025`
  - Submodular intra-session marginal utility: $\tilde{s}(h) = s(h) - \gamma_{\text{sess}} \cdot c_{\text{sess}}(h)$
  - §2.2 `P_leaf -> dia_id` verbatim turn grounding strictly isolated to surviving `Active` items

## Benchmark Checksums

- `locomo3_minidev_v3.json`: `c67c5728a78c34eba1be15fe2cfaf0b210e48fbbec4349919d08f9cf0a0fece0`
- `locomo3_minidev_v3.rubric.json`: Locked `openai/gpt-6-luna` item-level evaluation rubric

## Verified Milestone Results (`v1.2-freeze`, Identical `config_hash = 07ab2dc4d89e5700`)

### 1. Mini-Dev v3 Dynamic Memory Evolution (`Qwen3-8B` Backbone, `n=48`)

Summary report: [`results/dual-axis-v12-main-submod/summary.txt`](results/dual-axis-v12-main-submod/summary.txt)

| Method | Overall | Plasticity | Stability | SP-F1 | Historical Fidelity | Paired Success | Action-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TiMem (`Qwen3-8B`) | 60.42% (`29/48`) | 54.17% | 61.11% | 57.43% | 83.33% | 38.89% (`7/18`) | — |
| Nemori (`Qwen3-8B`) | 62.50% (`30/48`) | 58.33% | 55.56% | 56.91% | 100.00% | 38.89% (`7/18`) | — |
| Dual-Axis `v1.1-freeze` | 81.25% (`39/48`) | 95.83% | 61.11% | 74.63% | 83.33% | 61.11% (`11/18`) | 81.82% |
| **Dual-Axis `v1.2-freeze` (`Qwen3-8B` Reader)** | **81.25% (`39/48`)** | **91.67%** | **66.67%** | **77.19%** | **83.33%** | **66.67% (`12/18`)** | **80.43%** |
| **Dual-Axis `v1.2-freeze` (`gpt-6-luna` Reader)** | **83.33% (`40/48`)** | **91.67%** | **72.22%** | **80.79%** | **83.33%** | **72.22% (`13/18`)** | **80.43%** |

5-Category Evolution Breakdown (`v1.2-freeze`):
- `causal_shift`: **83.33%** (`10/12`)
- `gradual_drift`: **83.33%** (`10/12`)
- `emotional_noise`: **83.33%** (`5/6`)
- `implicit_ripple`: **83.33%** (`5/6`, vs TiMem `0/6`, Nemori `1/6`)
- `bounded_temporary`: **75.00%** (`9/12`, `in_scope = 6/6 = 100%`)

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
  --output-dir results/dual-axis-v12-main-submod \
  --judge

# 4. Original LoCoMo (622 QAs, _inj_ stripped) zero-regression check
python -m dual_axis_mem.run_orig_locomo_check \
  --ablation main \
  --output-dir results/dual-axis-v12-orig-locomo-submod \
  --judge
```
