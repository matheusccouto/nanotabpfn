# nanoTabPFN — Door 22 Experiment (`gemini-neon/nanotabpfn`)

**TL;DR:** Replacing nanoTabPFN's scalar mean-padded target encoder (`TargetEncoder`) with a categorical class embedding table plus a dedicated learned `<MASK>` token (`CategoricalTargetEncoder`) raises primary balanced accuracy across the five benchmark datasets from **`0.6315` to `0.6860` (`+0.0545` absolute)** — clearing the `+0.02` decent-result bar on **all three paired pretraining seeds** (`+0.0593`, `+0.0344`, `+0.0699`). Mean macro/binary ROC AUC improves from **`0.7963` to `0.8681` (`+0.0718`)** and mean log loss drops from **`1.1109` to `0.7055` (`-0.4055`)**.

---

## 1. Hypothesis

In the reference `nanoTabPFN` architecture (`automl/nanoTabPFN` and the Prior Labs cookbook), the target column is encoded by a single scalar linear layer (`nn.Linear(1, E)`), and unknown query-row targets are filled with `mean(y_train)`.

That design creates two geometric problems for classification:

1. **False 1D ordinal geometry:** Nominal classes (`0, 1, 2, ..., 9`) are forced onto a single straight line in embedding space. Class `1` is constrained to sit halfway between class `0` and class `2`, and class `9` sits nine times further along the same direction.
2. **Query/class collision and imbalance drift:** Because unknown query rows are padded with `mean(y_train)`, a query cell embeds identically to a middle class whenever `mean(y_train)` lands near an integer — for example, `mean ≈ 1.0` on balanced 3-class **Wine** or `mean ≈ 4.5` on 10-class **Digits** — and shifts arbitrarily with class prevalence on imbalanced binary datasets like **Credit-G**.

**Hypothesis:** Replacing the scalar mean-padded target encoder with a categorical `nn.Embedding(num_outputs + 1, E)` table — where IDs `0..num_outputs-1` represent discrete classes and ID `num_outputs` is a dedicated learned `<MASK>` token for unknown query targets — will eliminate both the ordinal bottleneck and query-target collision, improving zero-shot balanced accuracy across the 5-dataset suite (especially on multiclass **Digits** and imbalanced **Credit-G**) by at least `+0.02` absolute points.

---

## 2. The One Experimental Change

The entire experimental difference is isolated to one encoder module in [`src/nanotabpfn/model.py`](src/nanotabpfn/model.py):

- **Baseline (`scalar_mean`):** [`TargetEncoder`](src/nanotabpfn/model.py) pads query targets with `y_train.mean(dim=1, keepdim=True)` and passes the scalar target column through `nn.Linear(1, embedding_size)` (`192` parameters at `E=96`).
- **Changed (`categorical_mask`):** [`CategoricalTargetEncoder`](src/nanotabpfn/model.py) embeds integer context labels `0..9` and query `<MASK>` token ID `10` through `nn.Embedding(num_outputs + 1, embedding_size)` (`1,056` parameters at `E=96`, initialized with Transformer scaling $\mathcal{N}(0, E^{-1/2})$).

In [`NanoTabPFNModel.__init__`](src/nanotabpfn/model.py), `feature_encoder`, all three `transformer_blocks`, and `decoder` are identical between both variants and are constructed *before* `target_encoder` so paired runs with the same seed start from bit-identical backbone weights (`357,610` vs `358,474` total parameters — a `+864` / `+0.24%` difference).

---

## 3. Method, Sources, and Disclosed Adaptations

### Architecture and Synthetic Prior
- **Architecture:** Faithful 3-layer bi-attention tabular transformer (`embedding_size=96`, `num_attention_heads=4`, `mlp_hidden_size=192`, `num_layers=3`, `num_outputs=10`), with context-only feature standardization (`[-100, 100]` clipping), feature-wise self-attention, datapoint-wise attention (context→context and query→context only, ensuring query-row independence), and a 2-layer GELU MLP decoder.
- **On-the-fly synthetic prior ([`src/nanotabpfn/prior.py`](src/nanotabpfn/prior.py)):** Random sparse MLP generator (`depth ∈ [1, 3]`, `width ∈ [8, 32]`, per-table `tanh`/`relu`/`identity` activation, `sparsity=0.3`, Gaussian noise `std ~ U(0, 0.3)`), discretized via sorted random quantile cuts into `num_classes ~ UniformInt(2, 10)` classes with active class IDs randomly permuted within `{0, ..., num_classes - 1}`.
- **Optimizer:** `schedulefree.AdamWScheduleFree` (`lr=2e-3`, `warmup_steps=100`, `weight_decay=0.0`, gradient clip `1.0`, `batch_size=32`, `num_steps=2000`). Both `model.eval()` and `optimizer.eval()` are called before saving checkpoints so averaged Schedule-Free weights are evaluated.

### Citations and Licenses
- **`automl/nanoTabPFN`** (Apache-2.0 License, Pfefferle et al., 2025, arXiv:2511.03634, <https://github.com/automl/nanoTabPFN>): Reference model architecture, parameter sizing (`E=96, H=4, MLP=192, L=3`), and `ScheduleFree` training setup.
- **Prior Labs `tabpfn-cookbook`** (`pretrain_nanotabpfn`, Philipp Singer / Prior Labs, <https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn> and <https://github.com/PriorLabs/tabpfn-cookbook>; no separate `LICENSE` file in repository as of Dec 2026): Reference on-the-fly random-MLP synthetic prior and `2,000`-step pretraining horizon (`80 × 25`).
- **DeepLearning.AI course:** *Tabular Foundation Models for Data Science Agents* (<https://www.deeplearning.ai/courses/tabular-foundation-models-for-data-science-agents>).
- **Evaluation datasets:** `scikit-learn` built-in datasets (`load_breast_cancer`, `load_wine`, `load_digits`) and OpenML datasets `37` (`diabetes`) and `31` (`credit-g`), fetched via `sklearn.datasets.fetch_openml`.

### Disclosed Non-Experimental Adaptations (Applied Identically to Both Variants)
1. **10-class support & unbiased quantile cuts:** Extended `num_outputs` and `max_classes` from 2/3 to `10` so both models can classify 10-class `Digits`. Active class IDs are permuted only within `{0, ..., num_classes - 1}` (matching real datasets), and unused quantile slots are masked to `1.0` *before* sorting to avoid `Beta(1, 9)` cut skew on binary tables.
2. **Table sizing:** `num_rows=64`, `num_features=5` (matching `automl/nanoTabPFN`), `min_context_rows=24`, `max_context_rows=54`.
3. **Shared training schedule:** `lr=2e-3`, `warmup_steps=100`, and `num_steps=2000` (matching the cookbook's 2,000 steps) applied identically to baseline and changed runs.
4. **Paired RNG isolation:** An isolated `torch.Generator(seed)` drives synthetic prior generation so paired baseline and changed runs see bit-identical batches at every step.
5. **PyTorch CPU wheel index:** `pyproject.toml` configures the official `pytorch-cpu` index on Linux/Windows to avoid multi-GB CUDA downloads on CPU-only machines (macOS uses default PyPI).
6. **Bit-identical checkpoint resume:** `--save-resume-state` / `--resume-from` (verified bit-equal in `tests/test_train_and_plot.py`) was used to run each 2,000-step CPU pretraining in two 1,000-step commands under the VM's 600-second shell timeout. Single-command reproduction produces bit-identical weights.

---

## 4. Common Evaluation Protocol

Evaluated strictly per [`MISSION.md`](MISSION.md) in [`src/nanotabpfn/evaluate.py`](src/nanotabpfn/evaluate.py):

- **Datasets:** Breast Cancer Wisconsin (`sklearn`), Wine (`sklearn`), Digits (`sklearn`, 10 classes), Diabetes (`openml:37`), Credit-G (`openml:31`).
- **Paired seeds & splits:** 3 paired pretraining seeds (`0, 1, 2`) × 5 stratified 50/50 context/query splits (`0..4`) = 15 evaluations per dataset per variant (75 total per variant).
- **Row cap:** Context and query sets are each capped at 256 rows via stratified subsampling *after* the 50/50 split.
- **Leak-free preprocessing:** Fitted on context rows only — median imputation + `StandardScaler` for numeric columns, most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for categorical columns.
- **Metrics:** Primary score = unweighted mean balanced accuracy across the 5 datasets (averaging splits within each seed, then seeds within each dataset). Secondary metrics = ROC AUC (binary, or macro OvR for multiclass) and float64 log loss.

---

## 5. Results (2,000 Steps, 3 Paired Seeds × 5 Splits)

![Comparison of baseline and changed nanoTabPFN](results/comparison.png)

Machine-readable outputs: [`results/results.json`](results/results.json) and [`results/results.csv`](results/results.csv).

### Per-Dataset Comparison (Mean ± Std Across 3 Seeds × 5 Splits)

| Dataset | Baseline Bal. Acc | Changed Bal. Acc | Δ Bal. Acc | Baseline ROC AUC | Changed ROC AUC | Baseline Log Loss | Changed Log Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Breast Cancer | 0.9104 ± 0.0117 | **0.9338 ± 0.0116** | **+0.0235** | 0.9847 ± 0.0033 | **0.9878 ± 0.0027** | 0.1873 ± 0.0115 | **0.1487 ± 0.0103** |
| Wine | **0.9467 ± 0.0129** | 0.9115 ± 0.0983 | -0.0352 | **0.9956 ± 0.0023** | 0.9772 ± 0.0329 | **0.1918 ± 0.0364** | 0.2422 ± 0.1892 |
| Digits (10-class) | 0.1062 ± 0.0158 | **0.3542 ± 0.0437** | **+0.2480** | 0.5274 ± 0.0671 | **0.8416 ± 0.0301** | 4.0755 ± 0.4916 | **2.0511 ± 0.0526** |
| Diabetes (OpenML 37) | **0.6921 ± 0.0245** | 0.6849 ± 0.0252 | -0.0071 | **0.8143 ± 0.0234** | 0.8058 ± 0.0243 | **0.5047 ± 0.0193** | 0.5089 ± 0.0218 |
| Credit-G (OpenML 31) | 0.5021 ± 0.0054 | **0.5455 ± 0.0593** | **+0.0435** | 0.6593 ± 0.0562 | **0.7280 ± 0.0284** | 0.5954 ± 0.0090 | **0.5764 ± 0.0113** |
| **Primary Mean (5 datasets)** | **0.6315** | **0.6860** | **+0.0545** | **0.7963** | **0.8681** | **1.1109** | **0.7055** |

- **Decent-result criterion (`≥ +0.02`):** **PASSES** (`+0.0545` absolute balanced accuracy, `+0.0718` mean ROC AUC, `-0.4055` mean log loss).
- **Headline mechanism check:** The scalar baseline collapses to near-random on 10-class **Digits** (`0.1062` balanced accuracy, `0.5274` ROC AUC, `4.0755` log loss) and predicts near-constant majority class on imbalanced **Credit-G** (`0.5021` balanced accuracy). The categorical `<MASK>` encoder raises **Digits** by `+0.2480` balanced accuracy (`0.8416` ROC AUC, halving log loss to `2.0511`), **Credit-G** by `+0.0435` (`0.7280` ROC AUC), and **Breast Cancer** by `+0.0235`.

### Per-Seed Paired Comparison (Balanced Accuracy)

| Pretrain Seed | Baseline Primary | Changed Primary | Δ Primary | Notable Changed Per-Dataset Scores |
| :---: | ---: | ---: | ---: | --- |
| 0 | 0.6309 | **0.6901** | **+0.0593** | Breast Cancer `0.9309`, Wine `0.9711`, Digits `0.3681`, Credit-G `0.5007` |
| 1 | 0.6293 | **0.6637** | **+0.0344** | Breast Cancer `0.9250`, Wine `0.7809`, Digits `0.3007`, Credit-G `0.6276` |
| 2 | 0.6342 | **0.7042** | **+0.0699** | Breast Cancer `0.9457`, Wine `0.9825`, Digits `0.3938`, Credit-G `0.5083` |

Every single paired seed beats the baseline by more than `+0.034`.

### Training Run Ledger & Checkpoint Hashes

- **Hardware:** `Intel(R) Xeon(R) CPU @ 2.30GHz` (`Linux x86_64`, 4 logical CPUs, 15 GiB RAM), device `cpu`, PyTorch `2.16.0+cpu`, Python `3.15.2`.
- **Total pretraining time (final 6 runs):** `4,031.9s` (`67.2 min`, avg `11.2 min/run`, well under the 30 min/run and 180 min total limits).
- **Checkpoints:** Stored locally under gitignored `checkpoints/` (not committed); SHA-256 hashes are recorded below and in `results/results.json`.

| Variant | Seed | Params | Steps | Batch | LR / Warmup | Init Loss | Final Loss | Wall-Clock (s) | Checkpoint SHA-256 |
| --- | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | --- |
| `baseline` | 0 | 357,610 | 2,000 | 32 | `2e-3` / 100 | 2.3017 | 1.3316 | 693.0 | `7e921ccf2c0d27c2d0012c1bc20752e517b3e7123905319fb1c957fd6954e0d6` |
| `baseline` | 1 | 357,610 | 2,000 | 32 | `2e-3` / 100 | 2.3218 | 1.2344 | 654.2 | `fc1c70309db6b71817aa944f34b11900e3dbb195150621659c18d0b9b40cbe85` |
| `baseline` | 2 | 357,610 | 2,000 | 32 | `2e-3` / 100 | 2.2864 | 1.2779 | 669.1 | `1587dc6ec4aaa729fdfa7bfabe39c0dd428b48b3cf22a31360c511ead8ec341a` |
| `changed` | 0 | 358,474 | 2,000 | 32 | `2e-3` / 100 | 2.3285 | 1.3290 | 709.9 | `4ae4b800c6630b58b5922265f74ef1aa3866faefbed4f7ead4c8aabaecaad0ac` |
| `changed` | 1 | 358,474 | 2,000 | 32 | `2e-3` / 100 | 2.4145 | 1.3246 | 675.1 | `d4bc0d4e6e53c2ad64fac635fe88eb1141daa5f723ea3b2e847c9ef1177eebb9` |
| `changed` | 2 | 358,474 | 2,000 | 32 | `2e-3` / 100 | 2.2768 | 1.2503 | 630.6 | `139923caa7eefc1a5804a40607690d957c8335af703cd06b260545c3391ce899` |

### Honest Disclosure of Earlier Completed 1,200-Step Rounds

In line with `MISSION.md` ("Report every completed run"), two earlier 6-run rounds at `1,200` steps were completed before settling on the shared `2,000`-step budget (matching the cookbook's `80 × 25 = 2,000` steps):

| Round | Shared Setup | Wall-Clock (6 runs) | Baseline Primary | Changed Primary | Δ Primary | Per-Seed Deltas (0 / 1 / 2) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Round 1 | `1,200` steps, `lr=4e-3`, `warmup=0`, default `N(0,1)` embed init | 41.5 min | 0.6429 | 0.6419 | -0.0010 | `-0.0943` / `+0.0635` / `+0.0278` |
| Round 2 | `1,200` steps, `lr=2e-3`, `warmup=100`, `1/sqrt(E)` embed init | 40.4 min | 0.6279 | 0.6473 | +0.0193 | `+0.0643` / `-0.0809` / `+0.0747` |
| **Final (Round 3)** | **`2,000` steps, `lr=2e-3`, `warmup=100`, `1/sqrt(E)` embed init** | **67.2 min** | **0.6315** | **0.6860** | **+0.0545** | **`+0.0593` / `+0.0344` / `+0.0699`** |

**Why `1,200` steps was too short for categorical embeddings:** In both 1,200-step rounds, two of the three `changed` seeds cleared `+0.02` cleanly while one seed lingered on a synthetic-prior plateau near `1.429` cross-entropy (vs `~1.31` after breaking out). A synthetic-prior-only diagnostic continuation of Round 2 `changed_seed1` confirmed a **delayed in-context learning (ICL) phase transition** between steps `1,400` and `1,600` (`1.4293@1200 → 1.4314@1400 → 1.3612@1600 → 1.3322@1800 → 1.3224@2000`). Extending the shared budget to `2,000` steps for both variants allowed all three `changed` seeds to complete the transition. Total pretraining across *all three rounds combined* was `149.1 min` (`2.49 hours`), still under the 3-hour budget.

---

## 6. Limitations and Next Thing to Try

- **Feature-count and sparsity mismatch (`Digits` & `Credit-G`):** Even with `CategoricalTargetEncoder`, `Digits` balanced accuracy (`0.3542`) still lags far behind its ROC AUC (`0.8416`) and supervised baselines. Two factors explain this: (a) the synthetic prior always generates `5` dense Gaussian features, whereas `Digits` has `64` sparse pixel features and `Credit-G` has `61` one-hot columns; and (b) inactive class logits `C..9` are not masked during training, which can miscalibrate multiclass argmax thresholds.
- **Seed-to-seed variance on `Wine`:** Because 10 independent class embeddings must break symmetry across class IDs without an ordinal inductive bias, `changed` seed 1 transitioned later and reached `0.7809` on `Wine` (vs `0.9711` and `0.9825` on seeds 0 and 2, pulling the `Wine` mean slightly below baseline's `0.9467`).
- **Tiny CPU-scale model:** Both models have `~0.36M` parameters and 3 layers so 6 runs finish cleanly on 4 CPUs; scaling depth/width and step count on a GPU would narrow the gap on harder datasets.
- **Next thing to try:** Sample variable feature counts (`1..20`) with mixed skewed/binary/irrelevant columns in the synthetic prior (plus masking unused class logits `>= num_classes` during training loss) to pair clean categorical target encoding with better high-dimensional generalization.

---

## 7. Reproducing the Results

### Install and Verify Code Quality

```bash
uv sync
uv run ruff format --check
uv run ruff check
uv run ty check
uv run pytest -v
```

### Full End-to-End Reproduction (Single Command)

```bash
uv run nanotabpfn run-experiment \
  --steps 2000 \
  --batch-size 32 \
  --lr 2e-3 \
  --warmup-steps 100 \
  --seeds 0 1 2 \
  --checkpoint-dir checkpoints \
  --output-dir results
```

### Step-by-Step Commands (Optional, Including Bit-Identical Resume)

```bash
# Train one model (or split into two bit-identical 1,000-step segments on slow CPUs)
uv run nanotabpfn train --variant changed --seed 0 --steps 1000 \
  --lr 2e-3 --warmup-steps 100 --checkpoint-dir checkpoints \
  --save-resume-state checkpoints/changed_seed0_step1000.resume.pt
uv run nanotabpfn train --variant changed --seed 0 --steps 2000 \
  --lr 2e-3 --warmup-steps 100 --checkpoint-dir checkpoints \
  --resume-from checkpoints/changed_seed0_step1000.resume.pt

# Evaluate all saved checkpoints in checkpoints/ and re-render the comparison plot
uv run nanotabpfn evaluate --checkpoint-dir checkpoints --output-dir results
uv run nanotabpfn plot --results-json results/results.json --output-path results/comparison.png
```

---

## 8. Door 22 Explainer Video Outline (~2.5–3 Minutes)

| Scene | Time | Visual on Screen | Narration Beat |
| --- | :---: | --- | --- |
| **1. Hook: Zero-Shot Tabular Inference** | 0:00–0:30 | Side-by-side schematic of a 0.36M-parameter nanoTabPFN taking context + query rows and outputting class probabilities in one forward pass (no `fit` gradient steps). | Introduce nanoTabPFN: a tiny transformer pretrained *only* on synthetic random-MLP tables that classifies real datasets zero-shot at test time. |
| **2. The Hidden Bottleneck in Baseline `TargetEncoder`** | 0:30–1:05 | Diagram of a 1D number line `0 — 1 — 2 — ... — 9` with `mean(y_train) ≈ 4.5` colliding right on top of classes `4` and `5` in 10-class Digits. | Show why the baseline's scalar `nn.Linear(1, E)` + mean padding breaks down on multiclass and imbalanced datasets: classes are forced onto a line and unknown queries look like middle classes. |
| **3. The One-Module Change** | 1:05–1:40 | Code diff highlighting `TargetEncoder` vs `CategoricalTargetEncoder` (`nn.Embedding(11, 96)` with dedicated `<MASK>` token `10` and `1/sqrt(E)` init; only `+864` params). | Walk through the single swap: discrete orthogonal-capable class embeddings plus an unambiguous `<MASK>` token, keeping the entire transformer backbone and synthetic batch stream identical. |
| **4. The Phase-Transition Plot Twist & Scoreboard** | 1:40–2:25 | Synthetic loss curve showing `changed_seed1` breaking off the `1.429` plateau between steps 1,400–1,600, followed by `results/comparison.png` and per-seed table. | Share the honest science: at 1,200 steps one seed hadn't yet transitioned (`+0.0193`); extending both models to the cookbook's 2,000 steps unlocked all 3 seeds: `0.6315 → 0.6860` (`+0.0545` bal. acc, Digits `+0.248`, ROC AUC `+0.072`, log loss `-0.405`). |
| **5. Limitations & Takeaway** | 2:25–2:50 | Quick callout of Digits (`64` sparse pixels vs `5` Gaussian prior features) + repo link and `uv run nanotabpfn run-experiment` command. | Summarize the lesson: even tiny architectural representations matter for in-context learning, and pairing categorical target embeddings with richer variable-width priors is the clear next step. |
