"""Train baseline and changed models and evaluate the common protocol."""

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score
from torch import nn

from nanotabpfn.data import DATASET_NAMES, Split, dataset_provenance, load_splits
from nanotabpfn.model import NanoTabPFN, predict_proba
from nanotabpfn.prior import (
    CLASS_CHOICES,
    CONTEXT_SIZE,
    FEATURE_RANGE_WEIGHTS,
    FEATURE_RANGES,
    QUERY_SIZE,
    SIGNAL_FRACTION,
    Prior,
)

VARIANTS = ("baseline", "realistic_prior")
PRETRAINING_SEEDS = (0, 1, 2)
DEFAULT_STEPS = 600
DEFAULT_BATCH_SIZE = 8
LEARNING_RATE = 2e-3
WARMUP_STEPS = 50
# Shared iteration-2 training setup (identical for both variants).
MODEL_EMBEDDING_SIZE = 48
MODEL_NUM_HEADS = 4
MODEL_NUM_LAYERS = 3
MODEL_MLP_HIDDEN = 96
TORCH_THREADS = 1
USE_BF16_AUTOCAST = False
_BINARY_CLASSES = 2
_DECENCY_BAR = 0.02


def _log(message: str) -> None:
    sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] {message}\n")
    sys.stdout.flush()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cpu_model() -> str:
    """Real CPU model from /proc/cpuinfo when available, else platform."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def hardware_info() -> dict[str, Any]:
    """Hardware metadata recorded with each full results file."""
    return {
        "platform": platform.platform(),
        "processor": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "device": "cpu",
        "torch_version": torch.__version__,
    }


def code_config_hash(variant: str, seed: int, steps: int, batch_size: int) -> str:
    """Hash of package source plus training config, keying checkpoint reuse."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    config = {
        "variant": variant,
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "context_size": CONTEXT_SIZE,
        "query_size": QUERY_SIZE,
        "learning_rate": LEARNING_RATE,
        "warmup_steps": WARMUP_STEPS,
        "model_embedding_size": MODEL_EMBEDDING_SIZE,
        "model_num_heads": MODEL_NUM_HEADS,
        "model_num_layers": MODEL_NUM_LAYERS,
        "model_mlp_hidden": MODEL_MLP_HIDDEN,
        "torch_threads": TORCH_THREADS,
        "bf16_autocast": USE_BF16_AUTOCAST,
    }
    digest.update(json.dumps(config, sort_keys=True).encode())
    return digest.hexdigest()


def checkpoint_reusable(
    metadata: dict[str, Any], variant: str, seed: int, steps: int, batch_size: int
) -> bool:
    """Reuse a checkpoint only if code and config are unchanged since training."""
    return bool(
        metadata.get("steps") == steps
        and metadata.get("batch_size") == batch_size
        and metadata.get("code_config_sha256")
        == code_config_hash(variant, seed, steps, batch_size)
    )


def write_evaluation_results(
    out: Path, evaluations: list[dict[str, Any]], summary: dict[str, Any]
) -> None:
    """Write evaluate-only results, refusing to clobber a full results file."""
    if out.exists():
        try:
            existing = json.loads(out.read_text())
        except json.JSONDecodeError:
            existing = None
        if isinstance(existing, dict) and set(existing) - {"evaluations", "summary"}:
            message = (
                f"refusing to overwrite full results file {out} with "
                "evaluate-only output; pass a different --out"
            )
            raise SystemExit(message)
    out.write_text(
        json.dumps({"evaluations": evaluations, "summary": summary}, indent=2) + "\n"
    )


def train_run(
    variant: str,
    seed: int,
    steps: int,
    batch_size: int,
    checkpoint_dir: Path,
) -> dict[str, Any]:
    """Pretrain one model on synthetic tables and save its checkpoint."""
    torch.set_num_threads(TORCH_THREADS)
    torch.manual_seed(seed)
    model = NanoTabPFN(
        embedding_size=MODEL_EMBEDDING_SIZE,
        num_heads=MODEL_NUM_HEADS,
        num_layers=MODEL_NUM_LAYERS,
        mlp_hidden=MODEL_MLP_HIDDEN,
    )
    prior = Prior(seed=seed, realistic=(variant == "realistic_prior"))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )

    def lr_at(step: int) -> float:
        if step < WARMUP_STEPS:
            return LEARNING_RATE * (step + 1) / WARMUP_STEPS
        progress = (step - WARMUP_STEPS) / max(1, steps - WARMUP_STEPS)
        return LEARNING_RATE * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{variant}-seed{seed}.pt"
    start = time.perf_counter()
    loss_sum = 0.0
    loss_count = 0
    model.train()
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step)
        batch = prior.sample(batch_size)
        targets = batch.y[:, batch.context_size :]
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=USE_BF16_AUTOCAST):
            logits = model(
                batch.x, batch.y[:, : batch.context_size], batch.context_size
            )
            # Loss only over classes present in this table.
            loss = nn.functional.cross_entropy(
                logits[:, :, : batch.num_classes].reshape(-1, batch.num_classes),
                targets.reshape(-1),
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_sum += float(loss.item())
        loss_count += 1
        if (step + 1) % 100 == 0 or step == 0:
            _log(
                f"{variant} seed={seed} step {step + 1}/{steps} "
                f"loss={loss_sum / loss_count:.4f} "
                f"elapsed={time.perf_counter() - start:.1f}s"
            )
            loss_sum = 0.0
            loss_count = 0
    train_seconds = time.perf_counter() - start
    torch.save(model.state_dict(), checkpoint_path)
    metadata: dict[str, Any] = {
        "variant": variant,
        "pretraining_seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "context_size": CONTEXT_SIZE,
        "query_size": QUERY_SIZE,
        "learning_rate": LEARNING_RATE,
        "parameter_count": model.parameter_count(),
        "torch_threads": TORCH_THREADS,
        "bf16_autocast": USE_BF16_AUTOCAST,
        "train_seconds": round(train_seconds, 2),
        "device": "cpu",
        "checkpoint_file": checkpoint_path.name,
        "checkpoint_sha256": _sha256(checkpoint_path),
        "code_config_sha256": code_config_hash(variant, seed, steps, batch_size),
    }
    (checkpoint_dir / f"{variant}-seed{seed}.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    _log(f"{variant} seed={seed} done in {train_seconds:.1f}s -> {checkpoint_path}")
    return metadata


def _evaluate_split(model: NanoTabPFN, split: Split) -> dict[str, float]:
    probabilities = predict_proba(
        model,
        torch.from_numpy(split.x_context),
        torch.from_numpy(split.y_context),
        torch.from_numpy(split.x_query),
        split.num_classes,
    ).numpy()
    probabilities = np.clip(probabilities, 1e-9, 1.0)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    predicted = probabilities.argmax(axis=1)
    if split.num_classes == _BINARY_CLASSES:
        auc = roc_auc_score(split.y_query, probabilities[:, 1])
    else:
        auc = roc_auc_score(
            split.y_query,
            probabilities,
            multi_class="ovr",
            average="macro",
            labels=list(range(split.num_classes)),
        )
    return {
        "balanced_accuracy": float(balanced_accuracy_score(split.y_query, predicted)),
        "roc_auc": float(auc),
        "log_loss": float(
            log_loss(
                split.y_query, probabilities, labels=list(range(split.num_classes))
            )
        ),
    }


def summarize(evaluations: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-dataset means and the primary score for each variant."""
    summary: dict[str, Any] = {}
    for variant in VARIANTS:
        per_dataset: dict[str, dict[str, float]] = {}
        for dataset in DATASET_NAMES:
            rows = [
                row
                for row in evaluations
                if row["variant"] == variant and row["dataset"] == dataset
            ]
            per_dataset[dataset] = {
                metric: float(np.mean([row[metric] for row in rows]))
                for metric in ("balanced_accuracy", "roc_auc", "log_loss")
            }
        primary = float(
            np.mean(
                [per_dataset[dataset]["balanced_accuracy"] for dataset in DATASET_NAMES]
            )
        )
        summary[variant] = {
            "per_dataset": per_dataset,
            "primary_balanced_accuracy": primary,
        }
    summary["primary_difference"] = (
        summary["realistic_prior"]["primary_balanced_accuracy"]
        - summary["baseline"]["primary_balanced_accuracy"]
    )
    summary["clears_plus_0_02"] = bool(summary["primary_difference"] >= _DECENCY_BAR)
    return summary


def evaluate_all(checkpoint_dir: Path, cache_dir: Path) -> list[dict[str, Any]]:
    """Evaluate every checkpoint on every dataset and split."""
    splits_by_dataset = {name: load_splits(name, cache_dir) for name in DATASET_NAMES}
    evaluations: list[dict[str, Any]] = []
    for variant in VARIANTS:
        for seed in PRETRAINING_SEEDS:
            model = NanoTabPFN(
                embedding_size=MODEL_EMBEDDING_SIZE,
                num_heads=MODEL_NUM_HEADS,
                num_layers=MODEL_NUM_LAYERS,
                mlp_hidden=MODEL_MLP_HIDDEN,
            )
            state = torch.load(
                checkpoint_dir / f"{variant}-seed{seed}.pt",
                map_location="cpu",
                weights_only=True,
            )
            model.load_state_dict(state)
            for dataset in DATASET_NAMES:
                for split in splits_by_dataset[dataset]:
                    metrics = _evaluate_split(model, split)
                    evaluations.append(
                        {
                            "variant": variant,
                            "pretraining_seed": seed,
                            "dataset": dataset,
                            "split_seed": split.split_seed,
                            "n_context": int(split.x_context.shape[0]),
                            "n_query": int(split.x_query.shape[0]),
                            "n_features": int(split.x_context.shape[1]),
                            "num_classes": split.num_classes,
                            **{key: round(value, 6) for key, value in metrics.items()},
                        }
                    )
            _log(f"evaluated {variant} seed={seed}")
    return evaluations


def write_plot(summary: dict[str, Any], path: Path) -> None:
    """Write a small grouped bar chart (SVG) of balanced accuracy."""
    labels = [*DATASET_NAMES, "primary"]
    width, height = 760, 360
    baseline = [
        summary["baseline"]["per_dataset"][name]["balanced_accuracy"]
        for name in DATASET_NAMES
    ] + [summary["baseline"]["primary_balanced_accuracy"]]
    changed = [
        summary["realistic_prior"]["per_dataset"][name]["balanced_accuracy"]
        for name in DATASET_NAMES
    ] + [summary["realistic_prior"]["primary_balanced_accuracy"]]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        (
            '<text x="20" y="24" font-family="sans-serif" font-size="15">'
            "Balanced accuracy: baseline (grey) vs realistic prior (teal)</text>"
        ),
    ]
    chart_height = 260.0
    for index, label in enumerate(labels):
        x = 30 + index * 120
        for offset, value, color in (
            (0, baseline[index], "#888888"),
            (42, changed[index], "#0f766e"),
        ):
            bar_height = value * chart_height
            y = 310 - bar_height
            parts.append(
                f'<rect x="{x + offset}" y="{y:.1f}" width="38" '
                f'height="{bar_height:.1f}" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{x + offset}" y="{y - 4:.1f}" font-family="sans-serif" '
                f'font-size="11">{value:.3f}</text>'
            )
        parts.append(
            f'<text x="{x}" y="330" font-family="sans-serif" '
            f'font-size="12">{label}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def run_all(
    steps: int, batch_size: int, checkpoint_dir: Path, out: Path, cache_dir: Path
) -> None:
    """Train all six runs (reusing unchanged checkpoints), then evaluate."""
    runs: list[dict[str, Any]] = []
    for variant in VARIANTS:
        for seed in PRETRAINING_SEEDS:
            metadata_path = checkpoint_dir / f"{variant}-seed{seed}.json"
            checkpoint_path = checkpoint_dir / f"{variant}-seed{seed}.pt"
            if metadata_path.exists() and checkpoint_path.exists():
                metadata = json.loads(metadata_path.read_text())
                if checkpoint_reusable(metadata, variant, seed, steps, batch_size):
                    _log(f"reusing checkpoint {checkpoint_path}")
                    runs.append(metadata)
                    continue
            runs.append(train_run(variant, seed, steps, batch_size, checkpoint_dir))
    evaluations = evaluate_all(checkpoint_dir, cache_dir)
    summary = summarize(evaluations)
    results = {
        "iteration": 2,
        "hypothesis": (
            "Observing synthetic tables through a realistic tabular process "
            "(correlated, skewed, quantized signal columns plus redundant, "
            "binary, sparse, and irrelevant extra columns), with every "
            "label-generating column preserved, instead of clean isotropic "
            "Gaussian features improves in-context prediction on real small "
            "tables."
        ),
        "one_change": "prior observation process only (Prior.realistic flag)",
        "config": {
            "steps": steps,
            "batch_size": batch_size,
            "context_size": CONTEXT_SIZE,
            "query_size": QUERY_SIZE,
            "feature_ranges": [list(pair) for pair in FEATURE_RANGES],
            "feature_range_weights": list(FEATURE_RANGE_WEIGHTS),
            "class_choices": list(CLASS_CHOICES),
            "signal_fraction": SIGNAL_FRACTION,
            "model": {
                "embedding_size": MODEL_EMBEDDING_SIZE,
                "num_heads": MODEL_NUM_HEADS,
                "num_layers": MODEL_NUM_LAYERS,
                "mlp_hidden": MODEL_MLP_HIDDEN,
            },
            "torch_threads": TORCH_THREADS,
            "bf16_autocast": USE_BF16_AUTOCAST,
            "pretraining_seeds": list(PRETRAINING_SEEDS),
            "split_seeds": [0, 1, 2, 3, 4],
            "datasets": list(DATASET_NAMES),
        },
        "hardware": hardware_info(),
        "datasets": {
            name: dataset_provenance(name, cache_dir) for name in DATASET_NAMES
        },
        "runs": runs,
        "evaluations": evaluations,
        "summary": summary,
    }
    out.write_text(json.dumps(results, indent=2) + "\n")
    write_plot(summary, out.with_name("results.svg"))
    _log(
        f"primary baseline={summary['baseline']['primary_balanced_accuracy']:.4f} "
        f"realistic={summary['realistic_prior']['primary_balanced_accuracy']:.4f} "
        f"diff={summary['primary_difference']:+.4f} -> {out}"
    )


def main() -> None:
    """CLI entry point: ``nanotabpfn all|train|evaluate``."""
    parser = argparse.ArgumentParser(prog="nanotabpfn")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("all", "train", "evaluate"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--steps", type=int, default=DEFAULT_STEPS)
        sub.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
        sub.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
        sub.add_argument("--cache-dir", type=Path, default=Path("data/openml"))
        sub.add_argument("--out", type=Path, default=Path("results.json"))
        sub.add_argument("--variant", choices=VARIANTS, default="baseline")
        sub.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "train":
        train_run(
            args.variant, args.seed, args.steps, args.batch_size, args.checkpoint_dir
        )
    elif args.command == "evaluate":
        evaluations = evaluate_all(args.checkpoint_dir, args.cache_dir)
        summary = summarize(evaluations)
        write_evaluation_results(args.out, evaluations, summary)
        write_plot(summary, args.out.with_name("results.svg"))
    else:
        run_all(
            args.steps, args.batch_size, args.checkpoint_dir, args.out, args.cache_dir
        )


if __name__ == "__main__":
    main()
