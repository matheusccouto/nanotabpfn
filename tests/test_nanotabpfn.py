"""Tests for the prior, model masking, and metric aggregation."""

import json
import os
from pathlib import Path

import pytest
import torch

from nanotabpfn.data import dataset_provenance
from nanotabpfn.experiment import (
    checkpoint_reusable,
    code_config_hash,
    hardware_info,
    parse_seeds,
    summarize,
    write_evaluation_results,
)
from nanotabpfn.model import NanoTabPFN
from nanotabpfn.prior import (
    CONTEXT_SIZE,
    QUERY_SIZE,
    Prior,
    _realistic_observation,
    signal_count,
)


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


def test_priors_stay_paired_across_batches() -> None:
    """Labels, shapes, and class counts match batch after batch."""
    baseline = Prior(seed=3, realistic=False)
    changed = Prior(seed=3, realistic=True)
    for _ in range(6):
        base_batch = baseline.sample(batch_size=4)
        changed_batch = changed.sample(batch_size=4)
        assert torch.equal(base_batch.y, changed_batch.y)
        assert base_batch.x.shape == changed_batch.x.shape
        assert base_batch.num_classes == changed_batch.num_classes


def test_realistic_observation_preserves_signal_columns() -> None:
    """Every signal column survives, strongly correlated with its latent."""
    generator = torch.Generator().manual_seed(0)
    signal = torch.randn(8, 192, 20, generator=generator)
    observed = _realistic_observation(signal, 31, generator)
    assert observed.shape == (8, 192, 31)
    assert torch.isfinite(observed).all()
    correlations = []
    for table in range(8):
        for column in range(20):
            latent = signal[table, :, column]
            seen = observed[table, :, column]
            corr = torch.corrcoef(torch.stack([latent, seen]))[0, 1]
            correlations.append(float(corr))
    assert sum(correlations) / len(correlations) > 0.6
    assert signal_count(64) == 42
    assert signal_count(4) == 3


def test_wide_tables_are_routine() -> None:
    """Iteration-2 feature distribution covers wide tables often."""
    prior = Prior(seed=5, realistic=False)
    widths = [prior.sample(batch_size=2).x.shape[2] for _ in range(120)]
    wide = sum(1 for width in widths if width >= 33)
    assert wide / len(widths) > 0.35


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


def test_checkpoint_reuse_requires_matching_code_config_hash() -> None:
    """Stale or unstamped checkpoints are never silently reused."""
    metadata = {
        "steps": 10,
        "batch_size": 4,
        "code_config_sha256": code_config_hash("baseline", 0, 10, 4),
    }
    assert checkpoint_reusable(metadata, "baseline", 0, 10, 4)
    assert not checkpoint_reusable(metadata, "baseline", 0, 11, 4)
    assert not checkpoint_reusable(
        {**metadata, "code_config_sha256": "stale"}, "baseline", 0, 10, 4
    )
    assert not checkpoint_reusable({"steps": 10, "batch_size": 4}, "baseline", 0, 10, 4)


def test_evaluate_refuses_to_overwrite_full_results(tmp_path: Path) -> None:
    """Evaluate-only output must not destroy hypothesis/runs/hardware."""
    out = tmp_path / "results.json"
    out.write_text(json.dumps({"hypothesis": "h", "runs": [], "evaluations": []}))
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        write_evaluation_results(out, [], {})
    assert json.loads(out.read_text())["hypothesis"] == "h"
    fresh = tmp_path / "eval.json"
    write_evaluation_results(fresh, [], {"primary_difference": 0.0})
    assert set(json.loads(fresh.read_text())) == {"evaluations", "summary"}


def test_hardware_info_records_real_cpu_count() -> None:
    """Hardware metadata comes from the machine, not a hardcoded value."""
    info = hardware_info()
    assert info["cpu_count"] == os.cpu_count()
    assert info["processor"]


def test_dataset_provenance_hashes_frame(tmp_path: Path) -> None:
    """Provenance records source, shape, and a stable frame hash."""
    first = dataset_provenance("wine", tmp_path)
    second = dataset_provenance("wine", tmp_path)
    assert first == second
    assert first["source"] == "sklearn.datasets.load_wine"
    assert first["n_rows"] == 178
    assert len(first["frame_sha256"]) == 64


def test_parse_seeds_and_summarize_seed_extension() -> None:
    """Seed lists parse; summaries filter seeds and count collapses."""
    assert parse_seeds("0,1,2,3,4,5") == (0, 1, 2, 3, 4, 5)
    evaluations = [
        {
            "variant": variant,
            "pretraining_seed": seed,
            "dataset": dataset,
            "balanced_accuracy": value,
            "roc_auc": 0.8,
            "log_loss": 0.5,
        }
        for variant, values in (
            ("baseline", (0.6, 0.4)),
            ("realistic_prior", (0.6, 0.6)),
        )
        for seed, value in enumerate(values)
        for dataset in ("breast_cancer", "wine", "digits", "diabetes", "credit_g")
    ]
    summary = summarize(evaluations)
    assert summary["baseline"]["collapse_count"] == 1
    assert summary["realistic_prior"]["collapse_count"] == 0
    assert summary["paired_seed_differences"]["0"] == 0.0
    assert abs(summary["paired_seed_differences"]["1"] - 0.2) < 1e-9
    mission = summarize(evaluations, (0,))
    assert mission["pretraining_seeds"] == [0]
    assert mission["primary_difference"] == 0.0
