"""CLI for training, evaluating, and plotting nanoTabPFN experiments."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from nanotabpfn.evaluate import (
    DEFAULT_MAX_ROWS_PER_SIDE,
    DEFAULT_SPLIT_SEEDS,
    SplitEvalRecord,
    aggregate_results,
    evaluate_checkpoint,
    load_benchmark_datasets,
    save_evaluation_outputs,
)
from nanotabpfn.model import ModelConfig
from nanotabpfn.plot import plot_comparison
from nanotabpfn.prior import PriorConfig
from nanotabpfn.train import (
    ResumeOptions,
    TrainConfig,
    get_default_device,
    save_checkpoint,
    target_encoding_for_variant,
    train_model,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)


_DEFAULT_NUM_ROWS = 64
_DEFAULT_MIN_CONTEXT_ROWS = 24
_DEFAULT_MAX_CONTEXT_ROWS = 54
_MIN_CONTEXT_RATIO = 0.375
_QUERY_MARGIN_RATIO = 0.15625
_MIN_SIDE_ROWS = 2


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return get_default_device()
    return torch.device(device_arg)


def _resolve_context_bounds(
    num_rows: int,
    min_context_rows: int | None,
    max_context_rows: int | None,
) -> tuple[int, int]:
    if min_context_rows is not None:
        min_ctx = min_context_rows
    elif num_rows == _DEFAULT_NUM_ROWS:
        min_ctx = _DEFAULT_MIN_CONTEXT_ROWS
    else:
        min_ctx = min(
            num_rows - 1, max(_MIN_SIDE_ROWS, round(num_rows * _MIN_CONTEXT_RATIO))
        )

    if max_context_rows is not None:
        max_ctx = max_context_rows
    elif num_rows == _DEFAULT_NUM_ROWS and min_ctx <= _DEFAULT_MAX_CONTEXT_ROWS:
        max_ctx = _DEFAULT_MAX_CONTEXT_ROWS
    else:
        query_margin = max(_MIN_SIDE_ROWS, round(num_rows * _QUERY_MARGIN_RATIO))
        max_ctx = min(num_rows - 1, max(min_ctx, num_rows - query_margin))
    return min_ctx, max_ctx


def _add_shared_train_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--steps", type=int, default=2000, help="Pretraining optimizer steps."
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Synthetic tables per step."
    )
    parser.add_argument(
        "--lr", type=float, default=2e-3, help="Schedule-Free AdamW learning rate."
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=100,
        help="Linear warmup steps for Schedule-Free AdamW.",
    )
    parser.add_argument(
        "--num-rows", type=int, default=64, help="Rows per synthetic table."
    )
    parser.add_argument(
        "--min-context-rows",
        type=int,
        default=None,
        help="Minimum context rows per table (auto-scaled from --num-rows if omitted).",
    )
    parser.add_argument(
        "--max-context-rows",
        type=int,
        default=None,
        help="Maximum context rows per table (auto-scaled from --num-rows if omitted).",
    )
    parser.add_argument(
        "--num-features", type=int, default=5, help="Features per synthetic table."
    )
    parser.add_argument(
        "--max-classes", type=int, default=10, help="Maximum synthetic classes."
    )
    parser.add_argument(
        "--embedding-size", type=int, default=96, help="Transformer embedding dim."
    )
    parser.add_argument(
        "--num-heads", type=int, default=4, help="Multi-head attention heads."
    )
    parser.add_argument(
        "--mlp-hidden-size", type=int, default=192, help="MLP hidden dimension."
    )
    parser.add_argument(
        "--num-layers", type=int, default=3, help="Number of transformer blocks."
    )
    parser.add_argument(
        "--log-every", type=int, default=100, help="Logging interval in steps."
    )
    parser.add_argument(
        "--device", type=str, default="auto", help="Device: auto, cpu, cuda, mps."
    )


def build_configs(
    args: argparse.Namespace, variant: str
) -> tuple[ModelConfig, PriorConfig, TrainConfig]:
    """Build model, prior, and training configs from parsed CLI arguments."""
    min_ctx, max_ctx = _resolve_context_bounds(
        num_rows=args.num_rows,
        min_context_rows=args.min_context_rows,
        max_context_rows=args.max_context_rows,
    )
    model_config = ModelConfig(
        embedding_size=args.embedding_size,
        num_attention_heads=args.num_heads,
        mlp_hidden_size=args.mlp_hidden_size,
        num_layers=args.num_layers,
        num_outputs=args.max_classes,
        target_encoding=target_encoding_for_variant(variant),
    )
    prior_config = PriorConfig(
        num_rows=args.num_rows,
        num_features=args.num_features,
        max_classes=args.max_classes,
        min_context_rows=min_ctx,
        max_context_rows=max_ctx,
    )
    resume_from_raw = getattr(args, "resume_from", None)
    save_resume_raw = getattr(args, "save_resume_state", None)
    resume = ResumeOptions(
        resume_state_path=Path(resume_from_raw) if resume_from_raw else None,
        save_resume_state_path=Path(save_resume_raw) if save_resume_raw else None,
    )
    train_config = TrainConfig(
        num_steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        log_every=args.log_every,
        resume=resume,
    )
    return model_config, prior_config, train_config


def _log_comparison_summary(summary: dict[str, Any]) -> None:
    comparison = summary.get("comparison")
    if comparison is not None:
        logger.info(
            "Primary balanced accuracy | baseline=%.4f | changed=%.4f | "
            "delta=%+.4f | decent=%s",
            comparison["baseline_primary_balanced_accuracy"],
            comparison["changed_primary_balanced_accuracy"],
            comparison["delta_primary_balanced_accuracy"],
            comparison["clears_decent_bar"],
        )


def _handle_train(args: argparse.Namespace) -> int:
    device = _resolve_device(args.device)
    model_config, prior_config, train_config = build_configs(args, variant=args.variant)
    model, record = train_model(
        model_config=model_config,
        prior_config=prior_config,
        train_config=train_config,
        seed=args.seed,
        device=device,
    )
    checkpoint_path = Path(args.checkpoint_dir) / f"{args.variant}_seed{args.seed}.pt"
    saved_record = save_checkpoint(
        model=model,
        record=record,
        train_config=train_config,
        checkpoint_path=checkpoint_path,
    )
    logger.info(
        "Saved %s (sha256=%s, time=%.1fs, final_loss=%.4f)",
        saved_record.checkpoint_path,
        saved_record.checkpoint_sha256,
        saved_record.wall_clock_seconds,
        saved_record.final_loss,
    )
    return 0


def discover_checkpoint_paths(checkpoint_dir: Path) -> list[Path]:
    """Return sorted evaluation checkpoint ``.pt`` files, excluding resume states."""
    return [
        path
        for path in sorted(checkpoint_dir.glob("*.pt"))
        if not path.name.endswith(".resume.pt") and not path.name.startswith("resume_")
    ]


def _handle_evaluate(args: argparse.Namespace) -> int:
    device = _resolve_device(args.device)
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoints = discover_checkpoint_paths(checkpoint_dir)
    if not checkpoints:
        msg = f"No evaluation .pt checkpoints found in {checkpoint_dir}"
        raise FileNotFoundError(msg)

    data_home = Path(args.data_home) if args.data_home else None
    datasets = load_benchmark_datasets(data_home=data_home)

    all_records: list[SplitEvalRecord] = []
    run_records: list[dict[str, Any]] = []
    for checkpoint_path in checkpoints:
        logger.info("Evaluating checkpoint %s", checkpoint_path)
        ckpt_records, run_meta = evaluate_checkpoint(
            checkpoint_path=checkpoint_path,
            datasets=datasets,
            device=device,
            split_seeds=args.split_seeds,
            max_rows_per_side=args.max_rows_per_side,
        )
        all_records.extend(ckpt_records)
        run_records.append(run_meta)

    summary = aggregate_results(all_records, run_records=run_records)
    json_path, csv_path = save_evaluation_outputs(
        summary=summary,
        records=all_records,
        output_dir=Path(args.output_dir),
    )
    logger.info("Wrote evaluation outputs to %s and %s", json_path, csv_path)
    _log_comparison_summary(summary)
    return 0


def _handle_plot(args: argparse.Namespace) -> int:
    results = json.loads(Path(args.results_json).read_text(encoding="utf-8"))
    output_path = plot_comparison(results=results, output_path=Path(args.output_path))
    logger.info("Saved comparison plot to %s", output_path)
    return 0


def _handle_run_experiment(args: argparse.Namespace) -> int:
    device = _resolve_device(args.device)
    checkpoint_dir = Path(args.checkpoint_dir)
    output_dir = Path(args.output_dir)
    data_home = Path(args.data_home) if args.data_home else None

    checkpoints: list[Path] = []
    for seed in args.seeds:
        for variant in ("baseline", "changed"):
            model_config, prior_config, train_config = build_configs(
                args, variant=variant
            )
            model, record = train_model(
                model_config=model_config,
                prior_config=prior_config,
                train_config=train_config,
                seed=seed,
                device=device,
            )
            ckpt_path = checkpoint_dir / f"{variant}_seed{seed}.pt"
            saved_record = save_checkpoint(
                model=model,
                record=record,
                train_config=train_config,
                checkpoint_path=ckpt_path,
            )
            logger.info(
                "Finished %s seed=%d | time=%.1fs | loss %.4f -> %.4f | sha256=%s",
                variant,
                seed,
                saved_record.wall_clock_seconds,
                saved_record.initial_loss,
                saved_record.final_loss,
                saved_record.checkpoint_sha256,
            )
            checkpoints.append(ckpt_path)

    datasets = load_benchmark_datasets(data_home=data_home)
    all_records: list[SplitEvalRecord] = []
    run_records: list[dict[str, Any]] = []
    for ckpt_path in checkpoints:
        ckpt_records, run_meta = evaluate_checkpoint(
            checkpoint_path=ckpt_path,
            datasets=datasets,
            device=device,
            split_seeds=args.split_seeds,
            max_rows_per_side=args.max_rows_per_side,
        )
        all_records.extend(ckpt_records)
        run_records.append(run_meta)

    summary = aggregate_results(all_records, run_records=run_records)
    json_path, csv_path = save_evaluation_outputs(
        summary=summary,
        records=all_records,
        output_dir=output_dir,
    )
    plot_path = (
        Path(args.plot_path) if args.plot_path else output_dir / "comparison.png"
    )
    plot_comparison(results=summary, output_path=plot_path)
    logger.info("Wrote %s, %s, and %s", json_path, csv_path, plot_path)
    _log_comparison_summary(summary)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser for ``nanotabpfn``."""
    parser = argparse.ArgumentParser(
        prog="nanotabpfn",
        description=(
            "Train, evaluate, and compare nanoTabPFN baseline vs "
            "categorical <MASK> encoder."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser(
        "train", help="Pretrain one nanoTabPFN checkpoint."
    )
    train_parser.add_argument(
        "--variant",
        choices=("baseline", "changed"),
        required=True,
        help="Model variant to train.",
    )
    train_parser.add_argument("--seed", type=int, default=0, help="Pretraining seed.")
    train_parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Directory to write checkpoint .pt file.",
    )
    train_parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Optional resume state .pt file to continue bit-identically.",
    )
    train_parser.add_argument(
        "--save-resume-state",
        type=str,
        default=None,
        help="Optional path to save training-mode resume state .pt file.",
    )
    _add_shared_train_args(train_parser)

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate saved checkpoints.")
    eval_parser.add_argument("--checkpoint-dir", type=str, required=True)
    eval_parser.add_argument("--output-dir", type=str, required=True)
    eval_parser.add_argument("--data-home", type=str, default="data_cache")
    eval_parser.add_argument("--device", type=str, default="auto")
    eval_parser.add_argument(
        "--split-seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SPLIT_SEEDS),
    )
    eval_parser.add_argument(
        "--max-rows-per-side",
        type=int,
        default=DEFAULT_MAX_ROWS_PER_SIDE,
    )

    plot_parser = subparsers.add_parser(
        "plot", help="Plot comparison figure from results.json."
    )
    plot_parser.add_argument("--results-json", type=str, required=True)
    plot_parser.add_argument("--output-path", type=str, required=True)

    run_parser = subparsers.add_parser(
        "run-experiment",
        help="Run paired baseline/changed pretraining, evaluation, and plotting.",
    )
    run_parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    run_parser.add_argument(
        "--split-seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SPLIT_SEEDS),
    )
    run_parser.add_argument(
        "--max-rows-per-side",
        type=int,
        default=DEFAULT_MAX_ROWS_PER_SIDE,
    )
    run_parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    run_parser.add_argument("--output-dir", type=str, default=".")
    run_parser.add_argument("--data-home", type=str, default="data_cache")
    run_parser.add_argument("--plot-path", type=str, default=None)
    _add_shared_train_args(run_parser)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``nanotabpfn`` CLI."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "train": _handle_train,
        "evaluate": _handle_evaluate,
        "plot": _handle_plot,
        "run-experiment": _handle_run_experiment,
    }
    return handlers[args.command](args)
