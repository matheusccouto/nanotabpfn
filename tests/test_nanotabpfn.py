"""Tests for the prior, model masking, and metric aggregation."""

import torch

from nanotabpfn.experiment import summarize
from nanotabpfn.model import NanoTabPFN
from nanotabpfn.prior import CONTEXT_SIZE, QUERY_SIZE, Prior


def test_prior_shapes_and_label_range() -> None:
    """Both priors produce paired shapes with labels inside the class range."""
    for realistic in (False, True):
        batch = Prior(seed=0, realistic=realistic).sample(batch_size=4)
        assert batch.x.shape[0] == 4
        assert batch.x.shape[1] == CONTEXT_SIZE + QUERY_SIZE
        assert batch.y.shape == (4, CONTEXT_SIZE + QUERY_SIZE)
        assert int(batch.y.min()) >= 0
        assert int(batch.y.max()) < batch.num_classes
        assert torch.isfinite(batch.x).all()


def test_priors_are_paired_and_deterministic() -> None:
    """Same seed gives same labels; only the observed features differ."""
    baseline = Prior(seed=1, realistic=False).sample(batch_size=4)
    changed = Prior(seed=1, realistic=True).sample(batch_size=4)
    repeat = Prior(seed=1, realistic=False).sample(batch_size=4)
    assert torch.equal(baseline.y, changed.y)
    assert baseline.x.shape == changed.x.shape
    assert not torch.allclose(baseline.x, changed.x)
    assert torch.equal(baseline.x, repeat.x)


def test_query_rows_do_not_influence_each_other() -> None:
    """Changing one query row must not change another query prediction."""
    torch.manual_seed(0)
    model = NanoTabPFN(embedding_size=32, num_heads=4, num_layers=2, mlp_hidden=64)
    model.eval()
    x = torch.randn(1, 40, 5)
    y_context = torch.randint(0, 3, (1, 32))
    with torch.no_grad():
        first = model(x, y_context, 32)
        x_changed = x.clone()
        x_changed[0, -1] = 5.0
        second = model(x_changed, y_context, 32)
    assert first.shape == (1, 8, 10)
    assert torch.allclose(first[0, :-1], second[0, :-1], atol=1e-6)


def test_summarize_primary_is_mean_over_datasets() -> None:
    """Primary score averages dataset means, not pooled rows."""
    evaluations = [
        {
            "variant": variant,
            "dataset": dataset,
            "balanced_accuracy": 0.7 + offset,
            "roc_auc": 0.8,
            "log_loss": 0.5,
        }
        for variant, offset in (("baseline", 0.0), ("realistic_prior", 0.03))
        for dataset in ("breast_cancer", "wine", "digits", "diabetes", "credit_g")
    ]
    summary = summarize(evaluations)
    assert abs(summary["primary_difference"] - 0.03) < 1e-9
    assert summary["clears_plus_0_02"] is True
