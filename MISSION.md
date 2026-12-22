# Mission: Door 22, Train Your Own nanoTabPFN

## Goal

Build a credible entry for
[Door 22 of the Advent of TabPFN-4](https://platform.priorlabs.ai/advent/day/22):
train the nanoTabPFN baseline from the DeepLearning.AI course, change exactly
one thing, retrain, and compare both models on small real datasets.

The door closes on **12 January 2027 at 23:59 CET**. The prize is **€500**.
The final submission also needs a short explainer video, but recording and
submitting it are outside this branch race.

This is a race between two isolated attempts. Either attempt counts if it
reaches a decent, honest result. Both receive this same mission and evaluation
protocol, but each participant freely chooses the one change to test.

## Branches and isolation

- `main` is the frozen starting line. It contains only the skeleton, this
  mission, and the common rules.
- Muse works only on `claude/nanotabpfn`.
- Gemini Neon works only on `gemini-neon/nanotabpfn`.
- Do not read, fetch for inspection, copy from, merge, rebase onto, or push to
  the other participant's branch.
- Do not push to `main`, open a pull request, or merge anything.
- Commit and push only to your assigned branch.

## What to build

In one uninterrupted run:

1. Implement a faithful nanoTabPFN baseline, following the
   [DeepLearning.AI course](https://www.deeplearning.ai/courses/tabular-foundation-models-for-data-science-agents).
   The [Prior Labs cookbook](https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn)
   and the official [`automl/nanoTabPFN`](https://github.com/automl/nanoTabPFN)
   repository are the reference sources. Cite anything adapted and respect its
   license.
2. State one clear hypothesis before the final comparison.
3. Change exactly one thing in the prior, architecture, or training setup.
   Dependency, device, and bug-fix adaptations do not count as the change, but
   disclose them.
4. Train the baseline and the changed model under the compute limits below.
5. Evaluate both with the common protocol below.
6. Replace the branch README with the hypothesis, change, method, results,
   runtime, hardware, limitations, and reproduction commands.

Do not try to beat the production TabPFN. The point is to understand the
pieces and show something the baseline does not do.

## Common evaluation

Door 22 does not define one official metric, so this race uses the following
small, reproducible classification suite:

| Dataset | Source |
| --- | --- |
| Breast Cancer Wisconsin (Diagnostic) | `sklearn.datasets.load_breast_cancer` |
| Wine | `sklearn.datasets.load_wine` |
| Digits | `sklearn.datasets.load_digits` |
| Diabetes | OpenML dataset `37` |
| Credit-G | OpenML dataset `31` |

Protocol:

- Use three paired pretraining seeds: `0`, `1`, and `2`. For each seed, train
  one baseline and one changed model.
- For each dataset, use five stratified 50/50 context/query splits with seeds
  `0` through `4`.
- Cap each context and query set at 256 rows, selected by stratified sampling
  after the split. Use the same rows for the baseline and changed model.
- Fit preprocessing on the context rows only: median imputation and
  standardization for numeric features; most-frequent imputation and one-hot
  encoding for categorical features. Apply the same preprocessing to both
  models.
- Report balanced accuracy for every dataset, seed, and split. Also report
  ROC AUC (binary, or macro one-vs-rest for multiclass) and log loss as
  secondary metrics.
- The primary score is the unweighted mean balanced accuracy across the five
  datasets, after averaging seeds and splits within each dataset.
- A result is **decent** if the changed model's primary score is at least
  **0.02 higher** than the paired baseline's primary score. “Two points” means
  two absolute percentage points, for example `0.72` to `0.74`, not a 2%
  relative improvement.
- Report every completed run. Do not cherry-pick a seed, split, dataset, or
  checkpoint. If a run fails, say why.
- One extra targeted dataset or slice may support the hypothesis, but it cannot
  replace the common suite or the decent-result criterion.

## Compute limits

- Each pretraining run must finish within 30 minutes on a laptop or free Colab
  instance.
- Total pretraining across the three baseline and three changed runs must stay
  within three hours.
- Keep the baseline and changed model on the same steps, batch size, context
  size, and data budget unless the training setup itself is the one change. In
  that case, keep the same wall-clock cap and disclose the difference.
- Record hardware, device, wall-clock training time, steps, batch size, and
  parameter count for every run.
- Keep committed weights and artifacts small. Do not commit raw downloaded
  datasets or large checkpoints; provide hashes and reproduction commands
  instead.

## Branch deliverables

The finished branch must contain:

- Baseline and changed-model code, with the one change easy to locate.
- Training and evaluation commands that reproduce the reported result.
- A machine-readable results file, such as `results.json` or `results.csv`.
- A table or plot comparing baseline and changed model on every dataset.
- A README explaining the hypothesis, the one change, what happened, and the
  limitations in language a newcomer can follow.
- A short video outline or script for the eventual Door 22 submission.
- Passing `ruff format --check`, `ruff check`, `ty check`, and `pytest`, or an
  explicit explanation of any check that cannot pass in the environment.

## Final report

Report back briefly with:

- Branch and final commit.
- Hypothesis and the one change.
- Primary baseline and changed scores, plus the absolute difference.
- Whether the result clears the `+0.02` decent-result bar.
- Training time and hardware.
- Main limitation and the next thing you would try.
