# nanoTabPFN: one change, honestly compared

Branch `claude/nanotabpfn` for Door 22 of the Advent of TabPFN-4 (see
`MISSION.md`). A tiny TabPFN-style model is pretrained only on synthetic
tables, then evaluated zero-shot (in-context, no gradient steps) on five
small real datasets. The baseline and the changed model differ in exactly
one thing.

## Hypothesis

Real small tables are not clean isotropic Gaussians: columns are correlated,
skewed, redundant, binary or quantized, and some are pure noise. A model
pretrained only on clean Gaussian features has to spend its in-context
inference discovering that. If the synthetic prior observes the same latent
tables through a realistic tabular process, the model should learn to ignore
junk columns and handle skewed/correlated ones, and predict real tables
better.

## The one change

`Prior(realistic=True)` in `src/nanotabpfn/prior.py` — the observation
process of the synthetic prior, nothing else.

- Baseline: features are isotropic Gaussian; a random sparse MLP maps them
  to a scalar; the scalar is cut at random quantiles into 2-10 classes with
  shuffled ids (following the Prior Labs cookbook).
- Changed: the *same* latent tables and labels (paired RNG streams, same
  order) are observed realistically. About 60% of columns stay informative
  as correlated mixtures with skewed, heavy-tailed, or squashed monotone
  transforms; the rest become noisy redundant copies, binary indicators of
  informative columns, or irrelevant Gaussian/binary/skewed columns. Column
  order is shuffled per table.

Architecture, steps, batch size, context size, class/feature-count
distributions, optimizer, seeds, and evaluation are identical and paired.

## Method

- Architecture (`src/nanotabpfn/model.py`): cell-wise embeddings (every table
  cell is a vector, target appended as an extra column), 3 blocks alternating
  attention between features of a row and attention between datapoints of a
  column, embedding size 48, 4 heads, MLP hidden 96, 91,690 parameters.
  Query rows attend only to context rows, never to each other or to any query
  label. Decoder is a 2-layer MLP on the query target-cell embedding, up to
  10 classes.
- Prior tables: 64 context + 32 query rows; feature count sampled per batch
  (2-6 with p=0.30, 7-12 p=0.30, 13-24 p=0.20, 25-64 p=0.20); class count
  from {2,2,2,3,3,4,5,7,10,10}. Random sparse MLP (depth 1-3, tanh) plus
  noise, quantile cuts, shuffled class ids.
- Training: AdamW, lr 2e-3 with 50-step warmup and cosine decay to 10%,
  gradient clipping 1.0, cross-entropy on query rows only (restricted to
  the classes present in each table), 1,200 steps, batch 16 tables
  (19,200 synthetic tables per run). Paired pretraining seeds 0, 1, 2 for
  both variants (6 runs).
- Evaluation: exact `MISSION.md` protocol. Breast Cancer, Wine, Digits
  (scikit-learn), Diabetes (OpenML 37), Credit-G (OpenML 31); five stratified
  50/50 context/query splits (seeds 0-4); context and query capped at 256
  rows by stratified sampling; preprocessing fitted on context only (median
  imputation + standardization for numeric, most-frequent + one-hot for
  categorical); same rows and preprocessing for both models. Primary metric:
  balanced accuracy, averaged over seeds and splits per dataset, then
  unweighted mean over the five datasets. ROC AUC and log loss secondary.
  Every run is reported in `results.json` (150 evaluations); `results.svg`
  plots the comparison.

## Results

| Dataset | BA baseline | BA realistic | ΔBA | AUC baseline | AUC realistic | log loss baseline | log loss realistic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| breast_cancer | 0.8847 | 0.8839 | -0.0008 | 0.9521 | 0.9503 | 0.2874 | 0.3193 |
| wine | 0.5861 | 0.5894 | +0.0033 | 0.7980 | 0.7828 | 0.7950 | 0.8235 |
| digits | 0.0955 | 0.0970 | +0.0015 | 0.5334 | 0.5231 | 2.3076 | 2.3108 |
| diabetes | 0.6732 | 0.6718 | -0.0014 | 0.7719 | 0.7679 | 0.5442 | 0.5570 |
| credit_g | 0.5000 | 0.5000 | +0.0000 | 0.5415 | 0.5032 | 0.6135 | 0.6142 |
| **primary (mean BA)** | **0.5479** | **0.5484** | **+0.0005** | | | | |

![Balanced accuracy by dataset](results.svg)

**Verdict: the change does not clear the +0.02 decent-result bar.**
Primary balanced accuracy is 0.5479 (baseline) vs 0.5484 (realistic prior),
a difference of +0.0005. Per-seed primary scores are equally flat
(baseline 0.5478/0.5481/0.5478; realistic 0.5490/0.5476/0.5486 for seeds
0/1/2), so this is a genuine near-zero effect at this scale, not one bad
seed. The model does learn in-context prediction where the prior matches
the data (Breast Cancer BA 0.88, Diabetes 0.67), but Digits (64 features,
10 classes) and Credit-G (61 features after one-hot, mostly sparse binary
columns) stay at chance balanced accuracy for both variants, which caps
the primary score and leaves little room for the prior change to show.
Secondary metrics slightly favor the baseline (ROC AUC and log loss are
better for the baseline on most datasets), so the realistic observation
process as designed did not help here.

## Runtime and hardware

Per-run pretraining wall time: baseline seeds 0/1/2 took 21.7/20.7/21.4
minutes; realistic-prior seeds 0/1/2 took 21.9/22.9/26.0 minutes. Total
pretraining 134.7 minutes (2.24 h), inside the mission limits (30 min/run,
3 h total). Evaluation of all 150 protocol cells took about 1.5 minutes.

CPU-only cloud VM with 4 vCPU available (torch pinned to 1 thread because
that was fastest on this shared-CPU VM), no GPU, PyTorch 2.9.1+cpu,
scikit-learn 1.10.0, Python 3.12. The committed `results.json` records the
processor only as `x86_64`; the code now records the real CPU model and
`os.cpu_count()` for future runs. Each run is far inside the mission limits
(30 min/run, 3 h total).

## Reproduce

```bash
uv sync
uv run nanotabpfn all --steps 1200 --batch-size 16 \
    --checkpoint-dir checkpoints --cache-dir data/openml --out results.json
uv run ruff format --check
uv run ruff check
uv run ty check
uv run pytest
```

`all` trains the six runs (reusing a checkpoint only when its recorded
code/config hash still matches the current source and config), evaluates
the full protocol, and writes `results.json` + `results.svg`. Future
results files also record per-dataset provenance (source, OpenML version
and MD5 for Diabetes/Credit-G, and a SHA-256 of the loaded frame); the
committed `results.json` predates that recording, so it carries no dataset
version or frame hash. `evaluate` alone refuses to overwrite a full
results file; give it a different `--out`.
Checkpoints and the OpenML cache stay out of git (see `.gitignore`);
`results.json` records each checkpoint's SHA-256. Single runs:
`uv run nanotabpfn train --variant baseline --seed 0` (or
`--variant realistic_prior`).

## Adaptations disclosed (not the experimental change)

- Python `>=3.12,<3.14` instead of the skeleton's `>=3.15`, because
  torch/scikit-learn wheels target 3.12 here; CPU-only torch from the
  official PyTorch index.
- Learned unknown-target embedding and a 10-class label embedding instead of
  the cookbook's mean-target padding, so Wine (3 classes) and Digits
  (10 classes) work; class/feature counts are sampled wider than the
  cookbook's fixed 3 features / 2-3 classes so the protocol datasets are in
  scope. Both variants share these choices.
- AdamW with warmup+cosine instead of schedule-free AdamW.
- Discarded first attempt and pilots (disclosed, not part of the results):
  the first full 6-run attempt (embedding 64, 2-layer MLP feature encoder,
  default N(0, 1) target-embedding init, 96-row context, 900 steps, batch
  8, lr 3e-3, loss over all 10 classes) collapsed to constant class-prior
  predictions: primary BA 0.3874 vs 0.3868, chance level on every dataset.
  Its results file is in this branch's git history (commit `5ec81ac`).
  Seed-99 pilots then isolated the fix: small target-embedding init
  (std 0.1), a single linear feature encoder, cookbook-scale tables, and
  loss restricted to present classes; a pilot reached Breast Cancer BA
  0.885 (split 0) by step 200. Pilot split-0 numbers informed only that
  the setup learns, not the choice of the one change, which was fixed a
  priori, and not any seed/split/dataset selection in the final protocol.
  Two VM restarts interrupted training; completed checkpoints were reused
  and only the interrupted run was retrained from scratch each time.

## Limitations

- Tiny scale: 19,200 synthetic tables per run and a 92k-parameter model;
  both variants are far from production TabPFN and probably undertrained.
- The realistic observation process is hand-designed; its 60/40
  informative/junk split and transform menu are guesses, and replacing
  columns destroys some label information, making the changed task partly
  noisier, not just more realistic.
- Training context is 64 rows while evaluation uses up to 256, and wide
  tables (25-64 features) are only 20% of pretraining batches; Digits and
  Credit-G at chance suggest wide/sparse tables are exactly where this
  scale fails. Feature counts above 64 and classes above 10 are out of
  scope.
- Five small datasets, three seeds: differences of a point or two are
  within plausible noise; per-seed numbers are in `results.json`.

## Next thing to try

Train longer on wider tables with larger contexts (the cookbook's 80k+
tables at batch 32), so Digits/Credit-G-like tables are in-distribution,
then re-test the same realistic-prior change; at the current scale both
variants are chance there and the comparison is mostly measuring the
three easier datasets.

## Video outline (Door 22 submission, ~2 minutes)

1. Hook (10s): "This model has never seen a real dataset. It only practiced
   on invented tables. Can changing what those tables look like make it
   better on real ones?"
2. The idea (30s): show a synthetic table being born: Gaussian features,
   random MLP, quantile cuts. Then the same table through the realistic
   observation process: correlated, skewed, redundant, binary, junk columns.
3. The model (30s): cell embeddings, attention across features and across
   rows, query rows only look at labeled rows. One forward pass predicts.
4. The experiment (30s): paired seeds, same everything, five real datasets,
   the results table/plot, honest verdict against the +0.02 bar.
5. Close (20s): what it teaches about priors, limitation, next knob.

## Sources and licenses

Design adapted (clean-room reimplementation, no code copied) from:

- Prior Labs cookbook, "Pretrain a Tabular Foundation Model from Scratch",
  https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn
- automl/nanoTabPFN, https://github.com/automl/nanoTabPFN (educational
  reimplementation of the TabPFN v2 architecture)
- DeepLearning.AI course "Tabular Foundation Models for Data Science
  Agents", https://www.deeplearning.ai/courses/tabular-foundation-models-for-data-science-agents
- Hollmann et al., TabPFN (Nature, 2025) for the architecture family.

Datasets: scikit-learn bundled datasets and OpenML 37 (Diabetes) / 31
(Credit-G), fetched at evaluation time, not committed. This branch's code
is MIT (see `LICENSE`).
