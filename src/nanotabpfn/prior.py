"""Synthetic random-MLP tabular classification prior for nanoTabPFN pretraining.

Adapted from the Prior Labs nanoTabPFN cookbook
(https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn and
https://github.com/PriorLabs/tabpfn-cookbook, Philipp Singer / Prior Labs; no separate
LICENSE file in repository as of Dec 2026) and sized to match the feature budget of
automl/nanoTabPFN (Apache-2.0, https://github.com/automl/nanoTabPFN) while supporting
up to 10 classes for benchmarks such as Digits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Iterator

_MIN_CLASSES = 2
_ACTIVATION_COUNT = 3
_BIAS_STD = 0.1
_STD_EPS = 1e-8
_QUANTILE_LOW = 0.05
_QUANTILE_SPAN = 0.90
_UNUSED_KEY_OFFSET = 2.0


@dataclass(frozen=True)
class PriorConfig:
    """Configuration for the on-the-fly random-MLP classification prior."""

    num_rows: int = 64
    num_features: int = 5
    max_classes: int = 10
    min_context_rows: int = 24
    max_context_rows: int = 54
    min_depth: int = 1
    max_depth: int = 3
    min_width: int = 8
    max_width: int = 32
    sparsity: float = 0.3
    max_noise_std: float = 0.3

    def __post_init__(self) -> None:
        """Validate prior hyperparameters."""
        if self.max_classes < _MIN_CLASSES:
            msg = f"max_classes must be >= {_MIN_CLASSES}, got {self.max_classes}"
            raise ValueError(msg)
        if not (1 <= self.min_context_rows <= self.max_context_rows < self.num_rows):
            msg = (
                "Context row bounds must satisfy "
                "1 <= min_context_rows <= max_context_rows < num_rows"
            )
            raise ValueError(msg)
        if not (1 <= self.min_depth <= self.max_depth):
            msg = "Depth bounds must satisfy 1 <= min_depth <= max_depth"
            raise ValueError(msg)
        if not (1 <= self.min_width <= self.max_width):
            msg = "Width bounds must satisfy 1 <= min_width <= max_width"
            raise ValueError(msg)
        if not (0.0 <= self.sparsity < 1.0):
            msg = f"sparsity must be in [0, 1), got {self.sparsity}"
            raise ValueError(msg)
        if self.max_noise_std < 0.0:
            msg = f"max_noise_std must be >= 0, got {self.max_noise_std}"
            raise ValueError(msg)


@dataclass(frozen=True)
class PriorBatch:
    """One batch of synthetic classification tables."""

    x: torch.Tensor
    y: torch.Tensor
    train_test_split_index: int


def _randint(
    low: int,
    high_inclusive: int,
    shape: tuple[int, ...],
    generator: torch.Generator,
) -> torch.Tensor:
    return torch.randint(low, high_inclusive + 1, shape, generator=generator)


def sample_prior_batch(
    batch_size: int,
    config: PriorConfig,
    generator: torch.Generator,
) -> PriorBatch:
    """Sample a batch of synthetic classification tables from a random-MLP prior.

    Each table draws standard normal features, applies a random sparse MLP with a
    table-specific activation and Gaussian noise, discretizes the standardized scalar
    output into ``num_classes ~ UniformInt(2, max_classes)`` bins via random quantile
    cuts, and randomly permutes active class IDs within ``{0, ..., num_classes - 1}``.
    """
    if batch_size < 1:
        msg = f"batch_size must be >= 1, got {batch_size}"
        raise ValueError(msg)

    x = torch.randn(
        batch_size,
        config.num_rows,
        config.num_features,
        generator=generator,
        dtype=torch.float32,
    )

    depth = int(_randint(config.min_depth, config.max_depth, (1,), generator).item())
    width = int(_randint(config.min_width, config.max_width, (1,), generator).item())
    activation = _randint(0, _ACTIVATION_COUNT - 1, (batch_size,), generator)
    act_view = activation.view(batch_size, 1, 1)

    hidden = x
    in_dim = config.num_features
    for _ in range(depth):
        weights = torch.randn(
            batch_size, in_dim, width, generator=generator
        ) / math.sqrt(in_dim)
        mask = (
            torch.rand(batch_size, in_dim, width, generator=generator) > config.sparsity
        )
        weights = weights * mask
        bias = _BIAS_STD * torch.randn(batch_size, 1, width, generator=generator)
        hidden = torch.bmm(hidden, weights) + bias
        hidden = torch.where(
            act_view == 0,
            torch.tanh(hidden),
            torch.where(act_view == 1, torch.relu(hidden), hidden),
        )
        in_dim = width

    w_out = torch.randn(batch_size, in_dim, 1, generator=generator) / math.sqrt(in_dim)
    latent = torch.bmm(hidden, w_out).squeeze(-1)
    noise_std = config.max_noise_std * torch.rand(batch_size, 1, generator=generator)
    latent = latent + noise_std * torch.randn(
        batch_size, config.num_rows, generator=generator
    )
    latent = (latent - latent.mean(dim=1, keepdim=True)) / (
        latent.std(dim=1, keepdim=True) + _STD_EPS
    )

    num_classes = _randint(_MIN_CLASSES, config.max_classes, (batch_size,), generator)
    quantiles = _QUANTILE_LOW + _QUANTILE_SPAN * torch.rand(
        batch_size,
        config.max_classes - 1,
        generator=generator,
    )
    cut_positions = (
        torch.arange(config.max_classes - 1).unsqueeze(0).expand(batch_size, -1)
    )
    unused_cuts = cut_positions >= (num_classes - 1).unsqueeze(1)
    quantiles = torch.where(unused_cuts, torch.ones_like(quantiles), quantiles)
    quantiles = quantiles.sort(dim=1).values
    cuts = (quantiles * config.num_rows).to(torch.long)
    cuts = torch.where(unused_cuts, torch.full_like(cuts, config.num_rows), cuts)

    ranks = latent.argsort(dim=1).argsort(dim=1)
    y_raw = (ranks.unsqueeze(-1) >= cuts.unsqueeze(1)).sum(dim=-1).to(torch.long)

    col_idx = torch.arange(config.max_classes).unsqueeze(0).expand(batch_size, -1)
    keys = torch.rand(batch_size, config.max_classes, generator=generator)
    keys = torch.where(
        col_idx < num_classes.unsqueeze(1),
        keys,
        _UNUSED_KEY_OFFSET + col_idx.to(torch.float32),
    )
    perm = keys.argsort(dim=1)
    y = torch.gather(perm, 1, y_raw).to(torch.long)

    split_index = int(
        _randint(
            config.min_context_rows, config.max_context_rows, (1,), generator
        ).item()
    )
    return PriorBatch(x=x, y=y, train_test_split_index=split_index)


def iter_prior_batches(
    num_steps: int,
    batch_size: int,
    seed: int,
    config: PriorConfig,
    device: torch.device,
) -> Iterator[PriorBatch]:
    """Yield deterministic synthetic prior batches using an isolated RNG stream."""
    generator = torch.Generator().manual_seed(seed)
    for _ in range(num_steps):
        batch = sample_prior_batch(
            batch_size=batch_size, config=config, generator=generator
        )
        yield PriorBatch(
            x=batch.x.to(device),
            y=batch.y.to(device),
            train_test_split_index=batch.train_test_split_index,
        )
