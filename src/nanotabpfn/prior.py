"""Synthetic-table priors: the baseline and the single experimental change.

Iteration 2 (see README for iteration 1 and why it was redesigned). Both
variants share the same latent tables: a signal block of isotropic Gaussian
columns feeds a random sparse MLP whose scalar output is cut at random
quantiles into classes with shuffled ids (following the Prior Labs
cookbook), and the remaining columns are non-signal slots. Both variants
get the same per-table column shuffle.

The one change (``realistic=True``) is only the observation process.
Baseline: signal columns are observed as clean Gaussians and non-signal
slots as irrelevant Gaussian columns. Changed: every signal column is
still present, observed through correlated mixing plus a mostly
information-preserving monotone transform (skewed, heavy-tailed, squashed,
or quantized), and the non-signal slots become noisy redundant copies,
binary indicators, sparse one-hot-like columns, or irrelevant
skewed/quantized columns. No label-generating column is replaced, so
realism is not bundled with information loss. The base tables are drawn
from a separate RNG stream, so baseline and changed runs see the same
latent tables, labels, shapes, and column order in the same sequence.
"""

from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor

CONTEXT_SIZE = 128
QUERY_SIZE = 64
NUM_ROWS = CONTEXT_SIZE + QUERY_SIZE
# Iteration-2 shared scale: wide tables and many-class tables are routine,
# so Digits-like (64 features, 10 classes) and Credit-G-like (61 sparse
# features) tables are in-distribution for both variants.
CLASS_CHOICES = (2, 2, 2, 3, 4, 5, 7, 10, 10, 10)
FEATURE_RANGES = ((4, 12), (13, 32), (33, 64))
FEATURE_RANGE_WEIGHTS = (0.15, 0.35, 0.50)
SIGNAL_FRACTION = 0.65
_HIDDEN = 32
_BINARY = 2
_TRANSFORM_SKEWED = 1
_TRANSFORM_HEAVY = 2
_TRANSFORM_SQUASHED = 3
_TRANSFORM_QUANTIZED = 4
_NUM_TRANSFORMS = 5
_QUANTIZE_LEVELS = (4, 8, 16)
_EXTRA_SPARSE_BINARY = 2
_COIN_FLIP = 0.5


@dataclass(frozen=True)
class Batch:
    """One batch of synthetic tables."""

    x: Tensor
    y: Tensor
    context_size: int
    num_classes: int


def _sample_feature_count(generator: torch.Generator) -> int:
    draw = torch.rand((), generator=generator).item()
    cumulative = 0.0
    for (low, high), weight in zip(FEATURE_RANGES, FEATURE_RANGE_WEIGHTS, strict=True):
        cumulative += weight
        if draw < cumulative:
            span = high - low + 1
            return low + int(torch.randint(span, (), generator=generator).item())
    return FEATURE_RANGES[-1][1]


def signal_count(features: int) -> int:
    """Return the label-generating column count for ``features`` columns."""
    return min(features, max(2, round(SIGNAL_FRACTION * features)))


def _random_mlp_scores(x: Tensor, generator: torch.Generator) -> Tensor:
    """Scalar score per row from a per-table random sparse MLP."""
    batch, _, features = x.shape
    depth = int(torch.randint(1, 4, (), generator=generator).item())
    hidden = x
    width = features
    for _ in range(depth):
        weights = torch.randn(batch, width, _HIDDEN, generator=generator)
        sparsity = torch.rand(batch, width, 1, generator=generator)
        keep = (
            torch.rand(batch, width, _HIDDEN, generator=generator) < sparsity
        ).float()
        weights = weights * keep / max(width, 1) ** 0.5
        bias = 0.5 * torch.randn(batch, 1, _HIDDEN, generator=generator)
        hidden = torch.tanh(hidden @ weights + bias)
        width = _HIDDEN
    head = torch.randn(batch, width, 1, generator=generator) / width**0.5
    scores = (hidden @ head).squeeze(-1)
    noise = 0.1 * torch.randn(batch, x.shape[1], generator=generator)
    return cast("Tensor", scores + noise)


def _cut_into_classes(
    scores: Tensor, num_classes: int, generator: torch.Generator
) -> Tensor:
    """Cut scores at random quantiles into classes with shuffled ids."""
    batch = scores.shape[0]
    if num_classes == _BINARY:
        fractions = 0.25 + 0.5 * torch.rand(batch, 1, generator=generator)
    else:
        raw = torch.rand(batch, num_classes - 1, generator=generator)
        fractions = 0.05 + 0.9 * raw.sort(dim=1).values
    sorted_scores = scores.sort(dim=1).values
    rows = scores.shape[1]
    cut_indices = (fractions * (rows - 1)).long()
    cuts = torch.gather(sorted_scores, 1, cut_indices)
    labels = (scores.unsqueeze(2) > cuts.unsqueeze(1)).sum(dim=2)
    permutations = torch.argsort(
        torch.rand(batch, num_classes, generator=generator), dim=1
    )
    return torch.gather(permutations, 1, labels)


def _quantize(values: Tensor, levels: int) -> Tensor:
    """Monotone stepwise quantization to ``levels`` evenly spaced values."""
    scaled = (values.clamp(-2.0, 2.0) + 2.0) / 4.0
    steps = torch.round(scaled * (levels - 1))
    return steps / (levels - 1) * 4.0 - 2.0


def _extra_column(latent: Tensor, generator: torch.Generator) -> Tensor:
    """Draw one redundant, binary, sparse, or irrelevant extra column."""
    rows, num_signal = latent.shape
    kind = int(torch.randint(4, (), generator=generator).item())
    source = int(torch.randint(num_signal, (), generator=generator))
    if kind == 0:
        noise = 0.3 * torch.randn(rows, generator=generator)
        return latent[:, source] + noise
    if kind == 1:
        threshold = float(torch.randn((), generator=generator).item())
        return (latent[:, source] > threshold).float()
    if kind == _EXTRA_SPARSE_BINARY:
        # Sparse one-hot-like column, as in Credit-G after encoding.
        log_p = -3.9 + 3.2 * float(torch.rand((), generator=generator))
        probability = float(torch.exp(torch.tensor(log_p)))
        return (torch.rand(rows, generator=generator) < probability).float()
    fresh = torch.randn(rows, generator=generator)
    if torch.rand((), generator=generator).item() < _COIN_FLIP:
        return torch.sign(fresh) * fresh.abs() ** 2
    return _quantize(fresh, 8)


def _realistic_observation(
    signal: Tensor, features: int, generator: torch.Generator
) -> Tensor:
    """Observe latent signal columns realistically, preserving every one.

    ``signal`` is (batch, rows, signal_count); the output is
    (batch, rows, features) with the transformed signal columns first and
    redundant/binary/sparse/irrelevant extra columns filling the remaining
    non-signal slots. Column shuffling is applied by the caller, identically
    for both variants.
    """
    batch, rows, num_signal = signal.shape
    num_extra = features - num_signal
    observed = torch.empty(batch, rows, features)
    for table in range(batch):
        latent = signal[table]
        mixing = torch.randn(num_signal, num_signal, generator=generator)
        mixing = mixing / mixing.norm(dim=0, keepdim=True).clamp_min(1e-6)
        correlated = 0.8 * latent + 0.45 * (latent @ mixing)
        transforms = torch.randint(_NUM_TRANSFORMS, (num_signal,), generator=generator)
        transformed = correlated.clone()
        skewed = transforms == _TRANSFORM_SKEWED
        heavy = transforms == _TRANSFORM_HEAVY
        squashed = transforms == _TRANSFORM_SQUASHED
        quantized = transforms == _TRANSFORM_QUANTIZED
        if skewed.any():
            values = correlated[:, skewed]
            transformed[:, skewed] = torch.sign(values) * values.abs() ** 1.5
        if heavy.any():
            transformed[:, heavy] = torch.exp(
                0.6 * correlated[:, heavy].clamp(-3.0, 3.0)
            )
        if squashed.any():
            transformed[:, squashed] = torch.tanh(1.5 * correlated[:, squashed])
        for column in quantized.nonzero().flatten().tolist():
            levels = _QUANTIZE_LEVELS[
                int(torch.randint(len(_QUANTIZE_LEVELS), (), generator=generator))
            ]
            transformed[:, column] = _quantize(correlated[:, column], levels)
        observed[table, :, :num_signal] = transformed

        for extra in range(num_extra):
            observed[table, :, num_signal + extra] = _extra_column(latent, generator)
    return observed


class Prior:
    """Endless synthetic tables; ``realistic`` toggles the one change."""

    def __init__(self, seed: int, *, realistic: bool) -> None:
        """Create paired RNG streams for base tables and observation."""
        self.realistic = realistic
        self.base_generator = torch.Generator().manual_seed(seed)
        # Separate stream so the observation process never shifts the
        # paired base tables relative to the baseline run.
        self.observation_generator = torch.Generator().manual_seed(seed + 100_003)

    def sample(self, batch_size: int) -> Batch:
        """Draw one batch of tables with a shared feature/class count."""
        generator = self.base_generator
        features = _sample_feature_count(generator)
        class_index = int(
            torch.randint(len(CLASS_CHOICES), (), generator=generator).item()
        )
        num_classes = CLASS_CHOICES[class_index]
        num_signal = signal_count(features)
        signal = torch.randn(batch_size, NUM_ROWS, num_signal, generator=generator)
        scores = _random_mlp_scores(signal, generator)
        labels = _cut_into_classes(scores, num_classes, generator)
        # Same column shuffle for both variants, drawn from the base stream.
        shuffle = torch.argsort(
            torch.rand(batch_size, features, generator=generator), dim=1
        )
        # Drawn in both variants so the base stream stays paired; only the
        # baseline observes these clean Gaussian non-signal columns.
        junk = torch.randn(
            batch_size, NUM_ROWS, features - num_signal, generator=generator
        )
        if self.realistic:
            observed = _realistic_observation(
                signal, features, self.observation_generator
            )
        else:
            observed = torch.cat([signal, junk], dim=2)
        x = torch.gather(observed, 2, shuffle.unsqueeze(1).expand(-1, NUM_ROWS, -1))
        return Batch(x=x, y=labels, context_size=CONTEXT_SIZE, num_classes=num_classes)
