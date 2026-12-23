"""Unit tests for the synthetic random-MLP classification prior."""

from __future__ import annotations

import torch

from nanotabpfn.prior import PriorConfig, iter_prior_batches, sample_prior_batch


def test_sample_prior_batch_shapes_dtypes_and_bounds() -> None:
    """Prior batches have expected shapes, dtypes, split bounds, and label ranges."""
    config = PriorConfig(
        num_rows=64,
        num_features=5,
        max_classes=10,
        min_context_rows=24,
        max_context_rows=54,
    )
    gen = torch.Generator().manual_seed(123)
    batch = sample_prior_batch(batch_size=16, config=config, generator=gen)

    assert batch.x.shape == (16, 64, 5)
    assert batch.x.dtype == torch.float32
    assert torch.isfinite(batch.x).all()
    assert batch.y.shape == (16, 64)
    assert batch.y.dtype == torch.long
    assert int(batch.y.min().item()) >= 0
    assert int(batch.y.max().item()) < config.max_classes
    assert (
        config.min_context_rows
        <= batch.train_test_split_index
        <= config.max_context_rows
    )


def test_binary_prior_uses_contiguous_labels_and_random_permutation() -> None:
    """When max_classes=2, labels stay in {0, 1} and class IDs are randomly permuted."""
    config = PriorConfig(num_rows=64, num_features=5, max_classes=2)
    gen = torch.Generator().manual_seed(7)
    batch = sample_prior_batch(batch_size=64, config=config, generator=gen)

    assert set(batch.y.unique().tolist()).issubset({0, 1})
    class_zero_counts = (batch.y == 0).sum(dim=1)
    assert bool((class_zero_counts > 32).any())
    assert bool((class_zero_counts < 32).any())


def test_multiclass_prior_keeps_active_labels_below_table_class_count() -> None:
    """Each table uses only contiguous IDs starting at 0, never sparse high IDs."""
    config = PriorConfig(num_rows=80, num_features=5, max_classes=10)
    gen = torch.Generator().manual_seed(99)
    batch = sample_prior_batch(batch_size=128, config=config, generator=gen)

    # Every table has at least 2 classes; tables with 2 unique classes should not jump
    # to arbitrary high class IDs like {0, 9}.
    two_class_max_ids = [
        int(row.max().item()) for row in batch.y if len(row.unique().tolist()) == 2
    ]
    assert two_class_max_ids
    assert all(max_id <= 2 for max_id in two_class_max_ids)


def test_iter_prior_batches_is_deterministic_and_isolated_from_global_rng() -> None:
    """Same-seed iterators emit bit-identical batches despite global RNG draws."""
    config = PriorConfig()
    device = torch.device("cpu")

    stream_a = list(
        iter_prior_batches(
            num_steps=3, batch_size=8, seed=42, config=config, device=device
        )
    )
    _ = torch.randn(500, 500)
    stream_b = list(
        iter_prior_batches(
            num_steps=3, batch_size=8, seed=42, config=config, device=device
        )
    )

    assert len(stream_a) == len(stream_b) == 3
    for batch_a, batch_b in zip(stream_a, stream_b, strict=True):
        assert torch.equal(batch_a.x, batch_b.x)
        assert torch.equal(batch_a.y, batch_b.y)
        assert batch_a.train_test_split_index == batch_b.train_test_split_index


def test_binary_tables_in_multiclass_prior_have_unbiased_cut_distribution() -> None:
    """2-class tables under max_classes=10 must not suffer Beta(1, 9) cut skew."""
    config = PriorConfig(num_rows=64, num_features=5, max_classes=10)
    gen = torch.Generator().manual_seed(2026)
    batch = sample_prior_batch(batch_size=1024, config=config, generator=gen)

    two_class_rows = [row for row in batch.y if len(row.unique().tolist()) == 2]
    assert len(two_class_rows) >= 50

    class_zero_fracs = torch.tensor(
        [float((row == 0).to(torch.float32).mean().item()) for row in two_class_rows]
    )
    mean_frac = float(class_zero_fracs.mean().item())
    above_half = float((class_zero_fracs > 0.5).to(torch.float32).mean().item())
    assert 0.42 <= mean_frac <= 0.58
    assert above_half >= 0.35
