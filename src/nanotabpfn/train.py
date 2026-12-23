"""Training loop, deterministic seeding, bit-identical resume, and checkpointing.

Adapted from automl/nanoTabPFN (Apache-2.0 License, Pfefferle et al., 2025,
https://github.com/automl/nanoTabPFN) and the Prior Labs cookbook
(https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn and
https://github.com/PriorLabs/tabpfn-cookbook; no separate LICENSE file in repository
as of Dec 2026).
"""

from __future__ import annotations

import hashlib
import logging
import os
import platform
import random
import time
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any

import schedulefree
import torch
from torch import nn

from nanotabpfn.model import (
    ModelConfig,
    NanoTabPFNModel,
    TargetEncoding,
    count_parameters,
)
from nanotabpfn.prior import PriorConfig, sample_prior_batch

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

_HASH_CHUNK_SIZE = 65_536


@dataclass(frozen=True)
class ResumeOptions:
    """Optional paths for loading and saving bit-identical training resume state."""

    resume_state_path: Path | None = None
    save_resume_state_path: Path | None = None


@dataclass(frozen=True)
class TrainConfig:
    """Optimization hyperparameters for synthetic prior pretraining."""

    num_steps: int = 2000
    batch_size: int = 32
    lr: float = 2e-3
    warmup_steps: int = 100
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0
    log_every: int = 100
    resume: ResumeOptions = field(default_factory=ResumeOptions)

    def __post_init__(self) -> None:
        """Validate training hyperparameters."""
        if self.num_steps < 1:
            msg = f"num_steps must be >= 1, got {self.num_steps}"
            raise ValueError(msg)
        if self.batch_size < 1:
            msg = f"batch_size must be >= 1, got {self.batch_size}"
            raise ValueError(msg)
        if self.lr <= 0.0:
            msg = f"lr must be > 0, got {self.lr}"
            raise ValueError(msg)
        if self.warmup_steps < 0:
            msg = f"warmup_steps must be >= 0, got {self.warmup_steps}"
            raise ValueError(msg)
        if self.grad_clip_norm <= 0.0:
            msg = f"grad_clip_norm must be > 0, got {self.grad_clip_norm}"
            raise ValueError(msg)
        if self.log_every < 1:
            msg = f"log_every must be >= 1, got {self.log_every}"
            raise ValueError(msg)


@dataclass(frozen=True)
class TrainRunRecord:
    """Metadata and training diagnostics recorded for one pretraining run."""

    variant: str
    target_encoding: TargetEncoding
    seed: int
    device: str
    hardware: str
    torch_version: str
    python_version: str
    num_parameters: int
    num_steps: int
    batch_size: int
    lr: float
    warmup_steps: int
    prior_config: dict[str, Any]
    model_config: dict[str, Any]
    wall_clock_seconds: float
    initial_loss: float
    final_loss: float
    loss_curve: list[dict[str, float | int]]
    checkpoint_path: str | None = None
    checkpoint_sha256: str | None = None


@dataclass(frozen=True)
class _RunContext:
    model_config: ModelConfig
    prior_config: PriorConfig
    train_config: TrainConfig
    seed: int
    device: torch.device


@dataclass
class _TrainLoopObjects:
    model: NanoTabPFNModel
    optimizer: schedulefree.AdamWScheduleFree
    prior_generator: torch.Generator


@dataclass(frozen=True)
class _ResumeRuntimeState:
    completed_steps: int
    wall_clock_seconds: float
    initial_loss: float
    final_loss: float
    loss_curve: list[dict[str, float | int]]


def _serialize_train_config(train_config: TrainConfig) -> dict[str, Any]:
    return {
        "num_steps": train_config.num_steps,
        "batch_size": train_config.batch_size,
        "lr": train_config.lr,
        "warmup_steps": train_config.warmup_steps,
        "weight_decay": train_config.weight_decay,
        "grad_clip_norm": train_config.grad_clip_norm,
        "log_every": train_config.log_every,
    }


def variant_name(target_encoding: TargetEncoding) -> str:
    """Map target encoding mode to human-readable experiment variant name."""
    return "baseline" if target_encoding == "scalar_mean" else "changed"


def target_encoding_for_variant(variant: str) -> TargetEncoding:
    """Map CLI variant name (``baseline`` or ``changed``) to ``TargetEncoding``."""
    if variant == "baseline":
        return "scalar_mean"
    if variant == "changed":
        return "categorical_mask"
    msg = f"Unknown variant '{variant}'; expected 'baseline' or 'changed'"
    raise ValueError(msg)


def set_seed(seed: int) -> None:
    """Seed Python and PyTorch RNGs for reproducible initialization."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_default_device() -> torch.device:
    """Select the fastest available accelerator (CUDA, MPS, or CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_hardware(device: torch.device) -> str:
    """Return a concise description of the compute hardware used for training."""
    if device.type == "cuda" and torch.cuda.is_available():
        return f"CUDA ({torch.cuda.get_device_name(device)})"
    cpu_count = os.cpu_count() or 1
    processor = platform.processor() or platform.machine()
    return f"{platform.system()} {processor} ({cpu_count} logical CPUs)"


def compute_file_sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_resume_payload(payload: dict[str, Any], ctx: _RunContext) -> None:
    expected_model = asdict(ctx.model_config)
    expected_prior = asdict(ctx.prior_config)
    if payload.get("model_config") != expected_model:
        msg = "Resume state model_config does not match requested ModelConfig"
        raise ValueError(msg)
    if payload.get("prior_config") != expected_prior:
        msg = "Resume state prior_config does not match requested PriorConfig"
        raise ValueError(msg)
    if payload.get("seed") != ctx.seed:
        msg = f"Resume state seed {payload.get('seed')} != requested seed {ctx.seed}"
        raise ValueError(msg)

    saved_train = payload.get("train_config", {})
    for field_name in (
        "batch_size",
        "lr",
        "warmup_steps",
        "weight_decay",
        "grad_clip_norm",
    ):
        expected_val = getattr(ctx.train_config, field_name)
        if saved_train.get(field_name) != expected_val:
            msg = (
                f"Resume state {field_name}={saved_train.get(field_name)!r} "
                f"does not match requested {expected_val!r}"
            )
            raise ValueError(msg)

    completed_steps = int(payload["completed_steps"])
    if not (0 <= completed_steps < ctx.train_config.num_steps):
        msg = (
            f"Resume state completed_steps={completed_steps} must be in "
            f"[0, {ctx.train_config.num_steps - 1}]"
        )
        raise ValueError(msg)


def _restore_resume_state(
    path: Path,
    objects: _TrainLoopObjects,
    ctx: _RunContext,
) -> _ResumeRuntimeState:
    payload: dict[str, Any] = torch.load(
        path,
        map_location=ctx.device,
        weights_only=True,
    )
    _validate_resume_payload(payload, ctx)
    objects.model.load_state_dict(payload["model_state_dict"])
    objects.optimizer.load_state_dict(payload["optimizer_state_dict"])
    objects.prior_generator.set_state(payload["prior_generator_state"].cpu())
    torch.random.set_rng_state(payload["torch_rng_state"].cpu())
    if (
        ctx.device.type == "cuda"
        and torch.cuda.is_available()
        and payload.get("cuda_rng_state") is not None
    ):
        torch.cuda.set_rng_state(payload["cuda_rng_state"].cpu(), ctx.device)
    return _ResumeRuntimeState(
        completed_steps=int(payload["completed_steps"]),
        wall_clock_seconds=float(payload["wall_clock_seconds"]),
        initial_loss=float(payload["initial_loss"]),
        final_loss=float(payload["final_loss"]),
        loss_curve=list(payload["loss_curve"]),
    )


def _save_resume_state(
    path: Path,
    objects: _TrainLoopObjects,
    ctx: _RunContext,
    runtime: _ResumeRuntimeState,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cuda_rng_state = (
        torch.cuda.get_rng_state(ctx.device)
        if ctx.device.type == "cuda" and torch.cuda.is_available()
        else None
    )
    payload: dict[str, Any] = {
        "model_state_dict": objects.model.state_dict(),
        "optimizer_state_dict": objects.optimizer.state_dict(),
        "prior_generator_state": objects.prior_generator.get_state(),
        "torch_rng_state": torch.random.get_rng_state(),
        "cuda_rng_state": cuda_rng_state,
        "completed_steps": runtime.completed_steps,
        "wall_clock_seconds": runtime.wall_clock_seconds,
        "initial_loss": runtime.initial_loss,
        "final_loss": runtime.final_loss,
        "loss_curve": runtime.loss_curve,
        "model_config": asdict(ctx.model_config),
        "prior_config": asdict(ctx.prior_config),
        "train_config": _serialize_train_config(ctx.train_config),
        "seed": ctx.seed,
    }
    torch.save(payload, path)


def train_model(
    model_config: ModelConfig,
    prior_config: PriorConfig,
    train_config: TrainConfig,
    seed: int,
    device: torch.device,
) -> tuple[NanoTabPFNModel, TrainRunRecord]:
    """Pretrain a ``NanoTabPFNModel`` on synthetic tables with Schedule-Free AdamW.

    Supports bit-identical resume via ``train_config.resume``. Before returning, both
    ``model.eval()`` and ``optimizer.eval()`` are called so the returned model holds
    Schedule-Free's averaged evaluation weights.
    """
    set_seed(seed)
    ctx = _RunContext(
        model_config=model_config,
        prior_config=prior_config,
        train_config=train_config,
        seed=seed,
        device=device,
    )
    model = NanoTabPFNModel(model_config).to(device)
    objects = _TrainLoopObjects(
        model=model,
        optimizer=schedulefree.AdamWScheduleFree(
            model.parameters(),
            lr=train_config.lr,
            warmup_steps=train_config.warmup_steps,
            weight_decay=train_config.weight_decay,
        ),
        prior_generator=torch.Generator().manual_seed(seed),
    )
    criterion = nn.CrossEntropyLoss()

    if train_config.resume.resume_state_path is not None:
        resumed = _restore_resume_state(
            train_config.resume.resume_state_path,
            objects,
            ctx,
        )
        start_step = resumed.completed_steps + 1
        prior_wall_clock = resumed.wall_clock_seconds
        initial_loss = resumed.initial_loss
        final_loss = resumed.final_loss
        loss_curve = resumed.loss_curve
    else:
        start_step = 1
        prior_wall_clock = 0.0
        initial_loss = 0.0
        final_loss = 0.0
        loss_curve = []

    objects.model.train()
    objects.optimizer.train()
    start_time = time.perf_counter()

    for step in range(start_step, train_config.num_steps + 1):
        batch = sample_prior_batch(
            batch_size=train_config.batch_size,
            config=prior_config,
            generator=objects.prior_generator,
        )
        x_batch = batch.x.to(device)
        y_batch = batch.y.to(device)
        split = batch.train_test_split_index

        logits = objects.model(
            x_batch, y_batch[:, :split], train_test_split_index=split
        )
        targets = y_batch[:, split:].reshape(-1)
        loss = criterion(logits.reshape(-1, logits.shape[-1]), targets)

        objects.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            objects.model.parameters(), train_config.grad_clip_norm
        )
        objects.optimizer.step()

        loss_value = float(loss.item())
        if step == 1:
            initial_loss = loss_value
        final_loss = loss_value

        if (
            step == 1
            or step % train_config.log_every == 0
            or step == train_config.num_steps
        ):
            elapsed = prior_wall_clock + (time.perf_counter() - start_time)
            loss_curve.append(
                {"step": step, "loss": loss_value, "elapsed_seconds": elapsed}
            )
            logger.info(
                "[%s | seed=%d] step %d/%d | loss=%.4f | elapsed=%.1fs",
                variant_name(model_config.target_encoding),
                seed,
                step,
                train_config.num_steps,
                loss_value,
                elapsed,
            )

    wall_clock_seconds = prior_wall_clock + (time.perf_counter() - start_time)
    if train_config.resume.save_resume_state_path is not None:
        _save_resume_state(
            train_config.resume.save_resume_state_path,
            objects,
            ctx,
            _ResumeRuntimeState(
                completed_steps=train_config.num_steps,
                wall_clock_seconds=wall_clock_seconds,
                initial_loss=initial_loss,
                final_loss=final_loss,
                loss_curve=loss_curve,
            ),
        )

    objects.model.eval()
    objects.optimizer.eval()

    record = TrainRunRecord(
        variant=variant_name(model_config.target_encoding),
        target_encoding=model_config.target_encoding,
        seed=seed,
        device=str(device),
        hardware=describe_hardware(device),
        torch_version=str(torch.__version__),
        python_version=platform.python_version(),
        num_parameters=count_parameters(objects.model),
        num_steps=train_config.num_steps,
        batch_size=train_config.batch_size,
        lr=train_config.lr,
        warmup_steps=train_config.warmup_steps,
        prior_config=asdict(prior_config),
        model_config=asdict(model_config),
        wall_clock_seconds=wall_clock_seconds,
        initial_loss=initial_loss,
        final_loss=final_loss,
        loss_curve=loss_curve,
    )
    return objects.model, record


def save_checkpoint(
    model: NanoTabPFNModel,
    record: TrainRunRecord,
    train_config: TrainConfig,
    checkpoint_path: Path,
) -> TrainRunRecord:
    """Save model weights and metadata, returning an updated record with SHA-256."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    record_with_path = replace(record, checkpoint_path=str(checkpoint_path))
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_config": record.model_config,
        "prior_config": record.prior_config,
        "train_config": _serialize_train_config(train_config),
        "seed": record.seed,
        "record": asdict(record_with_path),
    }
    torch.save(payload, checkpoint_path)
    sha256 = compute_file_sha256(checkpoint_path)
    return replace(record_with_path, checkpoint_sha256=sha256)


def load_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[NanoTabPFNModel, dict[str, Any]]:
    """Load a saved nanoTabPFN checkpoint safely with ``weights_only=True``."""
    payload: dict[str, Any] = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    if "optimizer_state_dict" in payload or "completed_steps" in payload:
        msg = (
            f"{checkpoint_path} is a training-mode resume state, not an "
            "evaluation checkpoint; pass it via --resume-from instead"
        )
        raise ValueError(msg)
    model_config = ModelConfig(**payload["model_config"])
    model = NanoTabPFNModel(model_config).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload
