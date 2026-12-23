"""Smoke tests for training, checkpoint round-trip, plotting, and CLI parsing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from nanotabpfn.cli import build_configs, build_parser, discover_checkpoint_paths
from nanotabpfn.evaluate import SplitEvalRecord, aggregate_results
from nanotabpfn.model import ModelConfig, NanoTabPFNClassifier, TargetEncoding
from nanotabpfn.plot import plot_comparison
from nanotabpfn.prior import PriorConfig
from nanotabpfn.train import (
    ResumeOptions,
    TrainConfig,
    compute_file_sha256,
    load_checkpoint,
    save_checkpoint,
    train_model,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_two_step_training_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Both variants train for 2 steps, switch to eval mode, and round-trip cleanly."""
    prior_config = PriorConfig(
        num_rows=32,
        num_features=5,
        max_classes=6,
        min_context_rows=12,
        max_context_rows=24,
    )
    train_config = TrainConfig(
        num_steps=2, batch_size=4, lr=2e-3, warmup_steps=5, log_every=1
    )
    device = torch.device("cpu")

    for target_encoding in ("scalar_mean", "categorical_mask"):
        model_config = ModelConfig(
            embedding_size=16,
            num_attention_heads=4,
            mlp_hidden_size=32,
            num_layers=1,
            num_outputs=6,
            target_encoding=target_encoding,
        )
        model, record = train_model(
            model_config=model_config,
            prior_config=prior_config,
            train_config=train_config,
            seed=0,
            device=device,
        )
        assert not model.training
        assert len(record.loss_curve) == 2
        assert record.num_steps == 2
        assert record.warmup_steps == 5

        ckpt_path = tmp_path / f"{record.variant}_seed0.pt"
        saved_record = save_checkpoint(model, record, train_config, ckpt_path)
        assert saved_record.checkpoint_sha256 == compute_file_sha256(ckpt_path)

        loaded_model, payload = load_checkpoint(ckpt_path, device=device)
        assert not loaded_model.training
        assert payload["seed"] == 0
        assert payload["record"]["warmup_steps"] == 5
        assert payload["train_config"]["warmup_steps"] == 5

        gen = torch.Generator().manual_seed(99)
        x = torch.randn(1, 16, 5, generator=gen)
        y_train = torch.randint(0, 4, (1, 10), generator=gen)
        with torch.no_grad():
            out_orig = model(x, y_train, train_test_split_index=10)
            out_loaded = loaded_model(x, y_train, train_test_split_index=10)
        assert torch.equal(out_orig, out_loaded)

        rng = np.random.default_rng(12)
        x_ctx = rng.normal(size=(10, 5)).astype(np.float32)
        y_ctx = np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1], dtype=np.int64)
        x_qry = rng.normal(size=(6, 5)).astype(np.float32)
        proba_orig = (
            NanoTabPFNClassifier(model, device).fit(x_ctx, y_ctx).predict_proba(x_qry)
        )
        proba_loaded = (
            NanoTabPFNClassifier(loaded_model, device)
            .fit(x_ctx, y_ctx)
            .predict_proba(x_qry)
        )
        assert np.array_equal(proba_orig, proba_loaded)


def test_plot_comparison_renders_valid_png(tmp_path: Path) -> None:
    """plot_comparison writes a valid PNG file headlessly."""
    records = [
        SplitEvalRecord(
            "baseline", 0, "breast_cancer", 0, 100, 100, 30, 0.85, 0.92, 0.35
        ),
        SplitEvalRecord("baseline", 0, "wine", 0, 80, 80, 13, 0.72, 0.85, 0.55),
        SplitEvalRecord(
            "changed", 0, "breast_cancer", 0, 100, 100, 30, 0.88, 0.94, 0.30
        ),
        SplitEvalRecord("changed", 0, "wine", 0, 80, 80, 13, 0.80, 0.90, 0.45),
    ]
    summary = aggregate_results(records)
    out_path = tmp_path / "comparison.png"
    rendered = plot_comparison(summary, out_path)

    assert rendered == out_path
    data = out_path.read_bytes()
    assert len(data) > 1000
    assert data.startswith(b"\x89PNG\r\n\x1a\n")


def test_cli_parser_accepts_all_subcommands() -> None:
    """All four CLI subcommands parse expected flags cleanly."""
    parser = build_parser()

    train_args = parser.parse_args(
        ["train", "--variant", "baseline", "--seed", "1", "--steps", "10"]
    )
    assert train_args.command == "train"
    assert train_args.variant == "baseline"
    assert train_args.steps == 10

    eval_args = parser.parse_args(
        ["evaluate", "--checkpoint-dir", "checkpoints", "--output-dir", "out"]
    )
    assert eval_args.command == "evaluate"

    plot_args = parser.parse_args(
        ["plot", "--results-json", "results.json", "--output-path", "comparison.png"]
    )
    assert plot_args.command == "plot"

    run_args = parser.parse_args(
        ["run-experiment", "--steps", "10", "--seeds", "0", "1", "2"]
    )
    assert run_args.command == "run-experiment"
    assert run_args.seeds == [0, 1, 2]


def test_cli_build_configs_scales_context_bounds_with_num_rows() -> None:
    """CLI train config building derives valid context bounds for arbitrary num_rows."""
    parser = build_parser()

    args_default = parser.parse_args(["train", "--variant", "baseline"])
    _, prior_64, _ = build_configs(args_default, variant="baseline")
    assert prior_64.num_rows == 64
    assert prior_64.min_context_rows == 24
    assert prior_64.max_context_rows == 54

    for num_rows in (50, 128):
        args = parser.parse_args(
            ["train", "--variant", "changed", "--num-rows", str(num_rows)]
        )
        model_cfg, prior_cfg, _ = build_configs(args, variant="changed")
        assert model_cfg.target_encoding == "categorical_mask"
        assert prior_cfg.num_rows == num_rows
        assert (
            1
            <= prior_cfg.min_context_rows
            <= prior_cfg.max_context_rows
            < prior_cfg.num_rows
        )

    args_explicit = parser.parse_args(
        [
            "train",
            "--variant",
            "baseline",
            "--num-rows",
            "100",
            "--min-context-rows",
            "30",
            "--max-context-rows",
            "80",
        ]
    )
    _, prior_explicit, _ = build_configs(args_explicit, variant="baseline")
    assert prior_explicit.min_context_rows == 30
    assert prior_explicit.max_context_rows == 80


def test_cli_warmup_steps_and_lr_defaults_and_validation() -> None:
    """CLI exposes lr=2e-3 and warmup_steps=100 defaults and passes custom overrides."""
    parser = build_parser()

    default_train = parser.parse_args(["train", "--variant", "baseline"])
    _, _, cfg_default = build_configs(default_train, variant="baseline")
    assert cfg_default.num_steps == 2000
    assert cfg_default.lr == pytest.approx(2e-3)
    assert cfg_default.warmup_steps == 100
    assert cfg_default.resume.resume_state_path is None
    assert cfg_default.resume.save_resume_state_path is None

    custom_train = parser.parse_args(
        [
            "train",
            "--variant",
            "changed",
            "--resume-from",
            "part1.resume.pt",
            "--save-resume-state",
            "part2.resume.pt",
        ]
    )
    _, _, cfg_resume = build_configs(custom_train, variant="changed")
    assert cfg_resume.resume.resume_state_path is not None
    assert cfg_resume.resume.resume_state_path.name == "part1.resume.pt"
    assert cfg_resume.resume.save_resume_state_path is not None
    assert cfg_resume.resume.save_resume_state_path.name == "part2.resume.pt"

    custom_run = parser.parse_args(
        ["run-experiment", "--lr", "1e-3", "--warmup-steps", "25"]
    )
    _, _, cfg_custom = build_configs(custom_run, variant="changed")
    assert cfg_custom.num_steps == 2000
    assert cfg_custom.lr == pytest.approx(1e-3)
    assert cfg_custom.warmup_steps == 25

    with pytest.raises(ValueError, match="warmup_steps"):
        TrainConfig(warmup_steps=-1)


@pytest.mark.parametrize("target_encoding", ["scalar_mean", "categorical_mask"])
def test_resume_training_is_bit_identical_to_uninterrupted_run(
    tmp_path: Path,
    target_encoding: TargetEncoding,
) -> None:
    """Running 6 steps + resuming to 12 steps matches an uninterrupted 12-step run."""
    model_config = ModelConfig(
        embedding_size=16,
        num_attention_heads=4,
        mlp_hidden_size=32,
        num_layers=1,
        num_outputs=6,
        target_encoding=target_encoding,
    )
    prior_config = PriorConfig(
        num_rows=32,
        num_features=5,
        max_classes=6,
        min_context_rows=12,
        max_context_rows=24,
    )
    device = torch.device("cpu")

    full_cfg = TrainConfig(
        num_steps=12, batch_size=4, lr=2e-3, warmup_steps=4, log_every=3
    )
    full_model, full_record = train_model(
        model_config=model_config,
        prior_config=prior_config,
        train_config=full_cfg,
        seed=7,
        device=device,
    )

    resume_path = tmp_path / f"{target_encoding}_step6.resume.pt"
    part1_cfg = TrainConfig(
        num_steps=6,
        batch_size=4,
        lr=2e-3,
        warmup_steps=4,
        log_every=3,
        resume=ResumeOptions(save_resume_state_path=resume_path),
    )
    _, _ = train_model(
        model_config=model_config,
        prior_config=prior_config,
        train_config=part1_cfg,
        seed=7,
        device=device,
    )

    # Perturb global RNG before resuming to prove RNG state is fully restored.
    _ = torch.randn(100, 100)

    part2_cfg = TrainConfig(
        num_steps=12,
        batch_size=4,
        lr=2e-3,
        warmup_steps=4,
        log_every=3,
        resume=ResumeOptions(resume_state_path=resume_path),
    )
    resumed_model, resumed_record = train_model(
        model_config=model_config,
        prior_config=prior_config,
        train_config=part2_cfg,
        seed=7,
        device=device,
    )

    assert not resumed_model.training
    assert resumed_record.initial_loss == full_record.initial_loss
    assert resumed_record.final_loss == full_record.final_loss
    assert [pt["step"] for pt in resumed_record.loss_curve] == [
        pt["step"] for pt in full_record.loss_curve
    ]
    assert [pt["loss"] for pt in resumed_record.loss_curve] == [
        pt["loss"] for pt in full_record.loss_curve
    ]

    full_state = full_model.state_dict()
    resumed_state = resumed_model.state_dict()
    assert full_state.keys() == resumed_state.keys()
    for name in full_state:
        assert torch.equal(full_state[name], resumed_state[name]), f"Mismatch in {name}"

    # Mismatched seed or hyperparameters must be rejected on resume.
    with pytest.raises(ValueError, match="seed"):
        train_model(
            model_config=model_config,
            prior_config=prior_config,
            train_config=part2_cfg,
            seed=8,
            device=device,
        )
    bad_lr_cfg = TrainConfig(
        num_steps=12,
        batch_size=4,
        lr=1e-3,
        warmup_steps=4,
        log_every=3,
        resume=ResumeOptions(resume_state_path=resume_path),
    )
    with pytest.raises(ValueError, match="lr"):
        train_model(
            model_config=model_config,
            prior_config=prior_config,
            train_config=bad_lr_cfg,
            seed=7,
            device=device,
        )


def test_resume_files_excluded_from_checkpoint_loading_and_discovery(
    tmp_path: Path,
) -> None:
    """load_checkpoint rejects resume states and discovery ignores resume files."""
    model_config = ModelConfig(
        embedding_size=16,
        num_attention_heads=4,
        mlp_hidden_size=32,
        num_layers=1,
        num_outputs=6,
        target_encoding="scalar_mean",
    )
    prior_config = PriorConfig(
        num_rows=32,
        num_features=5,
        max_classes=6,
        min_context_rows=12,
        max_context_rows=24,
    )
    resume_path = tmp_path / "baseline_seed0_step2.resume.pt"
    train_cfg = TrainConfig(
        num_steps=2,
        batch_size=4,
        lr=2e-3,
        warmup_steps=1,
        log_every=2,
        resume=ResumeOptions(save_resume_state_path=resume_path),
    )
    device = torch.device("cpu")
    model, record = train_model(
        model_config, prior_config, train_cfg, seed=0, device=device
    )
    eval_ckpt = tmp_path / "baseline_seed0.pt"
    save_checkpoint(model, record, train_cfg, eval_ckpt)

    prefixed_resume = tmp_path / "resume_baseline_seed0.pt"
    prefixed_resume.write_bytes(resume_path.read_bytes())

    with pytest.raises(ValueError, match="resume state"):
        load_checkpoint(resume_path, device=device)

    discovered = discover_checkpoint_paths(tmp_path)
    assert discovered == [eval_ckpt]
