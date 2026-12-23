# nanoTabPFN: one change, honestly compared (iteration 2 + seed extension)

Branch `claude/nanotabpfn` for Door 22 of the Advent of TabPFN-4 (see
`MISSION.md`). A tiny TabPFN-style model is pretrained only on synthetic
tables, then evaluated zero-shot (in-context, no gradient steps) on five
small real datasets. The baseline and the changed model differ in exactly
one thing.

This branch contains **two iterations plus a seed extension**, all
reported in full below. Iteration 1 (`results-iteration1.json`,
`results-iteration1.svg`) tested a realistic prior at small scale and found
a near-zero effect (+0.0005). Iteration 2 is an adaptive second attempt
designed after seeing iteration 1: it removes a confound in the change and
scales the shared training setup so wide/sparse tables are in-distribution.
On the mission protocol (paired seeds 0-2, preserved in
`results-iteration2-3seed.json`) it clears the +0.02 bar (+0.0492), but
most of that gap was one baseline seed collapsing. Three more paired seeds
(3-5) were then trained at the identical iteration-2 configuration to test
that stability claim: over all six seeds (`results.json`, 300 evaluations)
the gap is **+0.0353** (0.5143 baseline vs 0.5496 realistic), still above
the bar, the realistic prior wins every paired seed, and it never collapses
(0/6 vs 1/6 for the baseline, collapse defined below). No seed, split, or
dataset was selected or dropped in any phase.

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
process of the synthetic prior, nothing else. Both variants share the same
latent tables: a signal block (65% of columns) of isotropic Gaussian
features feeds a random sparse MLP whose scalar output is cut at random
quantiles into classes with shuffled ids (following the Prior Labs
cookbook); the remaining columns are non-signal slots. Both variants get
the same per-table column shuffle, the same labels, shapes, and order
(paired RNG streams).

- Baseline: signal columns observed as clean Gaussians; non-signal slots
  are irrelevant Gaussian columns.
- Changed: **every signal column is still present**, observed through
  correlated mixing plus a mostly information-preserving monotone transform
  (identity, skewed, heavy-tailed, squashed, or quantized to 4/8/16
  levels); non-signal slots become noisy redundant copies, binary
  indicators, sparse one-hot-like columns (Bernoulli p from ~0.02 to 0.5),
  or irrelevant skewed/quantized columns.

### What changed vs iteration 1, and why

Iteration 1's realistic observation replaced ~40% of the label-generating
columns with junk, bundling realism with information loss, and shuffled
columns only for the changed model. Iteration 2 removes both confounds:
signal is preserved, extras only fill non-signal slots, and the baseline
gets the same signal/junk split and the same shuffle. The shared training
setup (identical for both variants, so not the experimental change) was
also scaled up where iteration 1 failed:

| Shared setup | Iteration 1 | Iteration 2 |
| --- | --- | --- |
| Context + query rows | 64 + 32 | 128 + 64 |
| Feature counts | 2-64, wide (25-64) 20% of batches | 4-12 (15%), 13-32 (35%), 33-64 (50%) |
| Class counts | {2,2,2,3,3,4,5,7,10,10} | {2,2,2,3,4,5,7,10,10,10} |
| Steps × batch | 1,200 × 16 (19,200 tables) | 600 × 8 (4,800 tables) |
| Signal/junk split | baseline all-signal; changed 60/40 replaced | both 65% signal / 35% non-signal slots |
| Column shuffle | changed only | both, identical permutation |

The step/batch reduction is the price of the larger context and wider
tables on CPU: timing probes (below) showed ~2.2 s/step at the iteration-2
shape, so 600 steps × batch 8 keeps each run near 22 minutes. Fewer, larger
tables is a real tradeoff, and it shows in the baseline numbers.

## Method

- Architecture (`src/nanotabpfn/model.py`, unchanged): cell-wise embeddings
  (every table cell is a vector, target appended as an extra column), 3
  blocks alternating attention between features of a row and attention
  between datapoints of a column, embedding size 48, 4 heads, MLP hidden
  96, 91,690 parameters. Query rows attend only to context rows, never to
  each other or to any query label. Decoder is a 2-layer MLP on the query
  target-cell embedding, up to 10 classes.
- Training: AdamW, lr 2e-3 with 50-step warmup and cosine decay to 10%,
  gradient clipping 1.0, cross-entropy on query rows only (restricted to
  the classes present in each table), 600 steps, batch 8 tables (4,800
  synthetic tables per run). Paired pretraining seeds 0, 1, 2 for both
  variants in iteration 2 (6 runs), plus extension seeds 3, 4, 5 at the
  identical configuration (6 more runs; seeds 0-2 checkpoints and numbers
  reused as-is, verified cell-identical after re-evaluation). Torch pinned to 1 thread (fastest on this VM in
  timing probes; 2-4 threads and bf16 autocast were slower).
- Evaluation: exact `MISSION.md` protocol, identical in both iterations.
  Breast Cancer, Wine, Digits (scikit-learn), Diabetes (OpenML 37),
  Credit-G (OpenML 31); five stratified 50/50 context/query splits (seeds
  0-4); context and query capped at 256 rows by stratified sampling;
  preprocessing fitted on context only (median imputation +
  standardization for numeric, most-frequent + one-hot for categorical);
  same rows and preprocessing for both models. Primary metric: balanced
  accuracy, averaged over seeds and splits per dataset, then unweighted
  mean over the five datasets. ROC AUC and log loss secondary. Every run
  is reported in `results.json` (300 evaluations over seeds 0-5, with
  per-dataset provenance and summaries for both the 3-seed mission protocol
  and the 6-seed extension); `results.svg` plots the 6-seed comparison.
  The original 3-seed file is preserved as
  `results-iteration2-3seed.json` / `.svg`.

## Iteration-2 results: mission protocol (seeds 0-2)

| Dataset | BA baseline | BA realistic | ΔBA | AUC baseline | AUC realistic | log loss baseline | log loss realistic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| breast_cancer | 0.7528 | 0.8848 | +0.1320 | 0.9452 | 0.9482 | 0.4407 | 0.3376 |
| wine | 0.5578 | 0.5916 | +0.0339 | 0.7308 | 0.7866 | 0.9225 | 0.8345 |
| digits | 0.0966 | 0.0984 | +0.0018 | 0.5162 | 0.5304 | 2.3096 | 2.3052 |
| diabetes | 0.5924 | 0.6705 | +0.0781 | 0.7656 | 0.7645 | 0.5831 | 0.5590 |
| credit_g | 0.5000 | 0.5000 | +0.0000 | 0.4984 | 0.5279 | 0.6123 | 0.6113 |
| **primary (mean BA)** | **0.4999** | **0.5491** | **+0.0492** | | | | |

![Balanced accuracy by dataset](results.svg)

**Verdict: iteration 2 clears the +0.02 decent-result bar** (primary
balanced accuracy 0.4999 baseline vs 0.5491 realistic prior, +0.0492).
But the honest reading is narrower than the headline. Per-seed primary
scores:

| Seed | BA baseline | BA realistic | Δ |
| ---: | ---: | ---: | ---: |
| 0 | 0.5416 | 0.5456 | +0.0040 |
| 1 | 0.5255 | 0.5500 | +0.0245 |
| 2 | 0.4326 | 0.5517 | +0.1191 |

Baseline seed 2 largely collapsed on the real datasets (Breast Cancer BA
0.5495, Diabetes 0.5000, despite Breast Cancer AUC staying high overall at
0.9452 — the ranking survived, the argmax threshold did not), while the
realistic-prior seeds are tightly clustered (0.5456-0.5517). A post-hoc
synthetic held-out check (25 fresh batches per checkpoint, seed 12345)
found all six checkpoints nearly identical on synthetic tables (accuracy
0.476-0.484, baseline seed 2 included), so the failure is specific to
real-data calibration, not a generally broken model. So at this scale the
realistic observation process looks less like a uniform accuracy boost and
more like insurance against a bad training outcome: the changed model
matches iteration 1's level on the easy datasets, the baseline sometimes
does not. Digits and Credit-G remain at chance balanced accuracy for both
variants even with wide tables in-distribution — the scale-up did not fix
them, and their AUCs (Digits 0.52-0.53, Credit-G 0.50-0.53) say the models
barely rank there either.

## Seed extension (seeds 3-5) and the 6-seed result

Collapse was defined before the extension runs: a seed counts as collapsed
when its per-seed primary balanced accuracy is below 0.50. Seeds 3-5 were
trained and evaluated exactly like seeds 0-2. Six-seed results
(`results.json`, `summary_extension_6_seed`; the 3-seed summary is kept in
the same file as `summary_mission_3_seed`):

| Dataset | BA baseline | BA realistic | ΔBA | AUC baseline | AUC realistic | log loss baseline | log loss realistic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| breast_cancer | 0.8140 | 0.8855 | +0.0714 | 0.9454 | 0.9481 | 0.4095 | 0.3371 |
| wine | 0.5707 | 0.5887 | +0.0180 | 0.7569 | 0.7830 | 0.8997 | 0.8283 |
| digits | 0.0986 | 0.1067 | +0.0081 | 0.5280 | 0.5333 | 2.3072 | 2.3071 |
| diabetes | 0.5882 | 0.6672 | +0.0790 | 0.7649 | 0.7643 | 0.5792 | 0.5606 |
| credit_g | 0.5000 | 0.5000 | +0.0000 | 0.5261 | 0.5433 | 0.6119 | 0.6112 |
| **primary (mean BA)** | **0.5143** | **0.5496** | **+0.0353** | | | | |

Per-seed primary scores, all six seeds:

| Seed | BA baseline | BA realistic | Δ |
| ---: | ---: | ---: | ---: |
| 0 | 0.5416 | 0.5456 | +0.0039 |
| 1 | 0.5255 | 0.5500 | +0.0244 |
| 2 | 0.4326 | 0.5517 | +0.1191 |
| 3 | 0.5104 | 0.5543 | +0.0440 |
| 4 | 0.5307 | 0.5476 | +0.0169 |
| 5 | 0.5450 | 0.5485 | +0.0035 |

**Updated verdict: the 6-seed gap (+0.0353) still clears the +0.02 bar**,
and the new seeds alone (3-5) give +0.0215 (0.5287 vs 0.5501), so the
headline no longer rests only on the collapsed seed 2. No new seed
collapsed in either variant (collapse count over six seeds: baseline 1/6,
realistic 0/6), so "prevents collapse" specifically still rests on that
single baseline event. What the extension does establish better is
stability plus a consistent edge: the realistic prior wins all six paired
seeds (deltas +0.0035 to +0.1191, median about +0.021) and its per-seed
primaries stay in a tight 0.5456-0.5543 band, while the baseline ranges
0.4326-0.5450. Digits and Credit-G remain at chance balanced accuracy for
both variants.

## Iteration-1 results (for the record)

Smaller shared setup (64+32 rows, wide tables 20%, 1,200 steps × batch 16),
confounded change (signal columns replaced, shuffle only for changed).
Full data in `results-iteration1.json`, plot in `results-iteration1.svg`.

| Dataset | BA baseline | BA realistic | ΔBA | AUC baseline | AUC realistic | log loss baseline | log loss realistic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| breast_cancer | 0.8847 | 0.8839 | -0.0008 | 0.9521 | 0.9503 | 0.2874 | 0.3193 |
| wine | 0.5861 | 0.5894 | +0.0033 | 0.7980 | 0.7828 | 0.7950 | 0.8235 |
| digits | 0.0955 | 0.0970 | +0.0015 | 0.5334 | 0.5231 | 2.3076 | 2.3108 |
| diabetes | 0.6732 | 0.6718 | -0.0014 | 0.7719 | 0.7679 | 0.5442 | 0.5570 |
| credit_g | 0.5000 | 0.5000 | +0.0000 | 0.5415 | 0.5032 | 0.6135 | 0.6142 |
| **primary (mean BA)** | **0.5479** | **0.5484** | **+0.0005** | | | | |

Iteration 1 did not clear the bar, and its per-seed primaries were flat
for both variants (baseline 0.5478/0.5481/0.5478; realistic
0.5490/0.5476/0.5486). Iteration 2's realistic model (0.5491) is
essentially at iteration 1's level; what moved is the baseline, down.
That is exactly why iteration 2 is reported as an adaptive second attempt
rather than a clean confirmation.

## Runtime and hardware

Iteration 2 per-run pretraining wall time: baseline seeds 0/1/2 took
22.6/22.2/22.7 minutes; realistic-prior seeds 0/1/2 took 22.4/22.0/22.7
minutes. Total 134.6 minutes (2.24 h), inside the mission limits for this
iteration's six runs (30 min/run, 3 h total). The seed extension's six
runs took 23.3/22.5/23.2 minutes (baseline seeds 3/4/5) and
22.8/22.5/23.0 minutes (realistic seeds 3/4/5), total 137.2 minutes,
also inside 30 min/run and 3 h for that phase. Iteration 1's six runs
took 134.7 minutes. **All phases together are 406.5 minutes (6.78 h) of
reported pretraining; the 3 h mission cap is met per phase (iteration 1,
iteration 2, extension), not combined.** One extension run
(realistic seed 4) was interrupted by a VM restart (SIGTERM) after
roughly 8 minutes and retrained from scratch; completed checkpoints were
reused and seeds 0-2 were not retrained. On top of that, disclosed exploratory compute: iteration
1's discarded collapsed attempt and seed-99 pilots (wall time not
recorded), and iteration 2's timing probes, a 120-step seed-99 pilot pair
(4.5 + 4.4 minutes), and one baseline-seed-2 run interrupted at step 300
by a VM restart and retrained from scratch (completed checkpoints were
reused via the code/config hash; the retrained run reproduced the same
loss trajectory). Evaluation of all 150 protocol cells took under a
minute.

CPU-only cloud VM with 4 vCPU available (AMD EPYC 9D25 host, recorded in
`results.json`; torch pinned to 1 thread because that was fastest on this
shared-CPU VM), no GPU, PyTorch 2.9.1+cpu, scikit-learn 1.10.0, Python
3.12.

## Reproduce

```bash
uv sync
uv run nanotabpfn all --steps 600 --batch-size 8 --seeds 0,1,2,3,4,5 \
    --checkpoint-dir checkpoints --cache-dir data/openml --out results.json
uv run ruff format --check
uv run ruff check
uv run ty check
uv run pytest
```

`all` trains the requested seeds (default 0,1,2; `--seeds` takes a
comma-separated list), reusing a checkpoint only when its recorded
code/config hash still matches the current source and config, or when
`--reuse-checkpoints` explicitly reuses existing checkpoints as-is
(verified against their recorded SHA-256; that is how seeds 0-2 stayed
untouched during the extension). It evaluates the full protocol and
writes `results.json` (with both 3-seed and 6-seed summaries) +
`results.svg`, including
per-dataset provenance (source, OpenML version and MD5 for
Diabetes/Credit-G, SHA-256 of the loaded frame). `evaluate` alone refuses
to overwrite a full results file; give it a different `--out`.
Checkpoints and the OpenML cache stay out of git (see `.gitignore`);
`results.json` records each checkpoint's SHA-256. Single runs:
`uv run nanotabpfn train --variant baseline --seed 0` (or
`--variant realistic_prior`). Iteration 1 is reproducible from commit
`71cf889` with `--steps 1200 --batch-size 16`; its results are committed
as `results-iteration1.json`.

## Adaptations and pilots disclosed (not the experimental change)

- Python `>=3.12,<3.14` instead of the skeleton's `>=3.15`, because
  torch/scikit-learn wheels target 3.12 here; CPU-only torch from the
  official PyTorch index.
- Learned unknown-target embedding and a 10-class label embedding instead
  of the cookbook's mean-target padding, so Wine (3 classes) and Digits
  (10 classes) work. AdamW with warmup+cosine instead of schedule-free
  AdamW. Both variants share these choices.
- Iteration 1's discarded first attempt (embedding 64, 2-layer MLP feature
  encoder, default N(0, 1) target-embedding init, 96-row context, 900
  steps, batch 8, lr 3e-3, loss over all 10 classes) collapsed to constant
  class-prior predictions: primary BA 0.3874 vs 0.3868. Its results file
  is in this branch's git history (commit `5ec81ac`). Seed-99 pilots then
  isolated the fix (small target-embedding init std 0.1, single linear
  feature encoder, cookbook-scale tables, loss restricted to present
  classes).
- Iteration 2 timing probes (synthetic shapes only, no eval datasets):
  at 128+64 rows, ~33 features, batch 8, median step time was 2.20 s
  (1 thread), 2.39 s (2 threads), 3.42 s (4 threads); bf16 autocast was
  slower (3.46-4.18 s). A 120-step seed-99 pilot pair at the final config
  took 270.7 s (baseline) and 266.2 s (realistic), and a synthetic
  held-out check confirmed learning (10-class accuracy ~0.19 vs 0.10
  chance, binary ~0.62) before the six runs were launched. Probes and
  pilot informed only timing and that training learns, not the choice of
  change or any seed/split/dataset selection.

## Limitations

- The 3-seed headline was driven by one collapsed baseline seed. The
  6-seed extension softens that (gap +0.0353, new seeds alone +0.0215,
  realistic wins all six paired seeds), but collapse prevention still
  rests on a single baseline collapse (1/6 vs 0/6); six seeds cannot
  estimate a collapse rate precisely.
- Iteration 2 is adaptive: its design was chosen after seeing iteration
  1. It is a second attempt at the same hypothesis, not independent
  confirmation, and the shared setup changed alongside the refined change
  (both variants equally, but cross-iteration comparisons are confounded
  by table count: 4,800 vs 19,200 tables per run).
- Tiny scale: 4,800 synthetic tables per run and a 92k-parameter model;
  Digits and Credit-G stay at chance for both variants in both
  iterations. Training context (128) is still half the evaluation cap
  (256). Feature counts above 64 and classes above 10 are out of scope.
- The realistic observation process is hand-designed; its 65/35
  signal/junk split and transform menu are guesses.
- Five small datasets, six seeds: differences of a point or two are
  within plausible noise; per-seed numbers are in `results.json`.

## Next thing to try

Longer training (the cookbook's 80k+ tables) to see whether
Digits/Credit-G ever leave chance at this model size, and an ablation
separating realism from duplicated signal in the extra columns.

## Video outline (Door 22 submission, ~2 minutes)

1. Hook (10s): "This model has never seen a real dataset. It only practiced
   on invented tables. Can changing what those tables look like make it
   better on real ones?"
2. The idea (30s): show a synthetic table being born: Gaussian signal
   columns, random MLP, quantile cuts. Then the same table through the
   realistic observation process: correlated, skewed, quantized, redundant,
   sparse, junk columns — with every signal column preserved.
3. The model (30s): cell embeddings, attention across features and across
   rows, query rows only look at labeled rows. One forward pass predicts.
4. The experiment (30s): iteration 1's honest tie, what was confounded,
   iteration 2's collapsed baseline seed, then three more paired seeds:
   the realistic prior wins all six and never collapses.
5. Close (20s): what it teaches about priors and training stability,
   limitation, next knob (longer training).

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
