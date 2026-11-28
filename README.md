# Temporal × Event Dual-Axis Collaborative Memory Evolution (`v1.1-freeze`)

Reference implementation and evaluation suite for the **Temporal × Event Dual-Axis Collaborative Memory Evolution** framework on **LoCoMo Mini-Dev v3** (dynamic memory evolution) and **Original LoCoMo** (zero-regression static recall verification).

## Frozen Model & Hyperparameter Configuration (`v1.1-freeze`)

All core hyperparameters are locked in [`dual_axis_mem/config.py`](dual_axis_mem/config.py):

- **Backbone Writer & Reader**: `Qwen3-8B` (`temperature=0.0`, `enable_thinking=False`)
- **Embedding Encoder**: `Qwen/Qwen3-Embedding-0.6B` (`SentenceTransformer` Last-Token Pooling, `padding_side="left"`, `normalize_embeddings=True`)
- **NLI Scorer**: `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`
- **Stage-1 Extraction**: `stage1-extract-v3` (3-way certainty framing: `Factual_Action`, `Tentative_Wish`, `Emotional_Vent`)
- **Frozen Thresholds**:
  - `theta_rev = 0.46`, `theta_noise = 0.08`, `tau_ret = 0.52`, `top_m = 12`
  - `tau_contra = 0.45`, `tau_ent = 0.55`
  - `tau_ripple = 0.40`, `top_k_ripple_targets = 6`
  - `top_l = 36`, `delta_scope = 0.25`, `delta_hist = 0.15`

## Benchmark Checksums

- `locomo3_minidev_v3.json`: `c67c5728a78c34eba1be15fe2cfaf0b210e48fbbec4349919d08f9cf0a0fece0`
- `locomo3_minidev_v3.rubric.json`: Locked `openai/gpt-6-luna` item-level evaluation rubric

## Verified Milestone Results (`v1.1-freeze`)

### 1. Mini-Dev v3 Dynamic Memory Evolution (`Qwen3-8B` Backbone, `n=48`)

| Method | Overall | Plasticity | Stability | SP-F1 | Historical Fidelity | Implicit Ripple | Action-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TiMem (`Qwen3-8B`) | 60.42% (`29/48`) | 54.17% | 61.11% | 57.43% | 83.33% | 0.00% (`0/6`) | — |
| Nemori (`Qwen3-8B`) | 62.50% (`30/48`) | 58.33% | 55.56% | 56.91% | 100.00% | 16.67% (`1/6`) | — |
| **Dual-Axis v1.1 (`r48`)** | **81.25% (`39/48`)** | **95.83%** | **61.11%** | **74.63%** | **83.33%** | **100.00% (`6/6`)** | **81.82%** |

### 2. Original LoCoMo Zero-Regression Verification (`conv-41/47/48`, `_inj_` Stripped)

- **Official Cat 1–4 Judge Accuracy (`n=493`)**: **68.97% (`340/493`)**, Stemmed Micro-F1 **42.31%**
  - Cat-4 Single-Hop: **81.53% (`234/287`)**
  - Cat-2 Temporal: **55.34% (`57/103`)** (matches same-backbone `Qwen3-8B` 3-View Ensemble `57/103 = 55.34%`)
  - Cat-1 Multi-Hop: **50.00% (`36/72`)**
  - Evolution archive collateral rate on static QAs: **0.41% (`2/493`)**

## Reproduction Commands

```bash
# 1. Offline unit test suite (zero live model/network calls)
DAM_FORBID_LIVE_MODELS=1 pytest dual_axis_mem/tests -q

# 2. Stage-1 offline extraction & embedding cache
python -m dual_axis_mem.stage1_preprocess

# 3. Mini-Dev v3 streaming evaluation + locked rubric judge
python -m dual_axis_mem.run_minidev_v3 \
  --ablation main \
  --output-dir results/dual-axis-v11-main-r48 \
  --judge

# 4. Original LoCoMo (622 QAs, _inj_ stripped) zero-regression check
python -m dual_axis_mem.run_orig_locomo_check \
  --ablation main \
  --output-dir results/dual-axis-v11-orig-locomo \
  --judge
```
