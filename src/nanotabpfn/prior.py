"""Synthetic-table priors: the baseline and the single experimental change.

Baseline (following the Prior Labs cookbook): features are isotropic
Gaussian, a random sparse MLP maps them to a scalar, and the scalar is cut
at random quantiles into classes with shuffled ids.

The one change (``realistic=True``): the same latent tables and labels are
observed through a realistic tabular observation process instead of clean
isotropic Gaussian features. Some columns become correlated mixtures,
skewed or heavy-tailed transforms, noisy redundant copies, binary or
quantized indicators, or pure irrelevant columns. Everything else (label
function, class counts, feature counts, rows, seeds) is identical and
paired: the base tables are drawn from a separate RNG stream, so baseline
and changed runs see the same latent tables in the same order.
"""

from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor

CONTEXT_SIZE = 96
QUERY_SIZE = 32
NUM_ROWS = CONTEXT_SIZE + QUERY_SIZE
_CLASS_CHOICES = (2, 2, 2, 2, 3, 3, 3, 4, 5, 7, 10)
_FEATURE_RANGES = ((2, 8), (9, 16), (17, 32), (33, 64))
_FEATURE_RANGE_WEIGHTS = (0.35, 0.35, 0.20, 0.10)
_HIDDEN = 32
_BINARY = 2
_TRANSFORM_SKEWED = 1
_TRANSFORM_HEAVY = 2
_TRANSFORM_SQUASHED = 3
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
    for (low, high), weight in zip(
        _FEATURE_RANGES, _FEATURE_RANGE_WEIGHTS, strict=True
    ):
        cumulative += weight
        if draw < cumulative:
            span = high - low + 1
            return low + int(torch.randint(span, (), generator=generator).item())
    return _FEATURE_RANGES[-1][1]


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


def _realistic_observation(x: Tensor, generator: torch.Generator) -> Tensor:
    """Observe latent Gaussian features through a realistic tabular process.

    Per table, roughly 60% of columns stay informative (correlated mixtures
    with skewed or heavy-tailed monotone transforms), and the rest become
    redundant noisy copies, binary/quantized indicators of informative
    columns, or irrelevant columns. Column order is shuffled per table.
    """
    batch, rows, features = x.shape
    observed = torch.empty_like(x)
    for table in range(batch):
        latent = x[table]
        order = torch.randperm(features, generator=generator)
        num_informative = max(1, round(0.6 * features))
        informative = order[:num_informative]
        rest = order[num_informative:]

        base = latent[:, informative]
        mixing = torch.randn(num_informative, num_informative, generator=generator)
        mixing = mixing / mixing.norm(dim=0, keepdim=True).clamp_min(1e-6)
        correlated = 0.75 * base + 0.45 * (base @ mixing)
        transforms = torch.randint(4, (num_informative,), generator=generator)
        transformed = correlated.clone()
        skewed = transforms == _TRANSFORM_SKEWED
        heavy = transforms == _TRANSFORM_HEAVY
        squashed = transforms == _TRANSFORM_SQUASHED
        if skewed.any():
            values = correlated[:, skewed]
            transformed[:, skewed] = torch.sign(values) * values.abs() ** 1.5
        if heavy.any():
            transformed[:, heavy] = torch.exp(
                0.6 * correlated[:, heavy].clamp(-3.0, 3.0)
            )
        if squashed.any():
            transformed[:, squashed] = torch.tanh(1.5 * correlated[:, squashed])
        observed[table, :, informative] = transformed

        for column in rest.tolist():
            kind = int(torch.randint(3, (), generator=generator).item())
            source = int(
                informative[torch.randint(num_informative, (), generator=generator)]
            )
            if kind == 0:
                noise = 0.3 * torch.randn(rows, generator=generator)
                observed[table, :, column] = latent[:, source] + noise
            elif kind == 1:
                threshold = float(torch.randn((), generator=generator).item())
                observed[table, :, column] = (latent[:, source] > threshold).float()
            else:
                fresh = torch.randn(rows, generator=generator)
                if torch.rand((), generator=generator).item() < _COIN_FLIP:
                    observed[table, :, column] = (fresh > 0).float()
                else:
                    observed[table, :, column] = torch.sign(fresh) * fresh.abs() ** 2
        shuffle = torch.randperm(features, generator=generator)
        observed[table] = observed[table, :, shuffle]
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
            torch.randint(len(_CLASS_CHOICES), (), generator=generator).item()
        )
        num_classes = _CLASS_CHOICES[class_index]
        latent = torch.randn(batch_size, NUM_ROWS, features, generator=generator)
        scores = _random_mlp_scores(latent, generator)
        labels = _cut_into_classes(scores, num_classes, generator)
        if self.realistic:
            x = _realistic_observation(latent, self.observation_generator)
        else:
            x = latent
        return Batch(x=x, y=labels, context_size=CONTEXT_SIZE, num_classes=num_classes)
