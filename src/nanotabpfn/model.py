"""nanoTabPFN architecture, target encoders, and scikit-learn style classifier wrapper.

Faithfully adapted from automl/nanoTabPFN (Apache-2.0 License, Pfefferle et al., 2025,
arXiv:2511.03634, https://github.com/automl/nanoTabPFN) and the Prior Labs cookbook
(https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn and
https://github.com/PriorLabs/tabpfn-cookbook; no separate LICENSE file in repository
as of Dec 2026).

The single experimental change lives in ``CategoricalTargetEncoder``: replacing the
baseline scalar-linear target encoder with mean padding (``TargetEncoder``) by a
categorical ``nn.Embedding`` table with a dedicated learned ``<MASK>`` token for unknown
query targets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Self, cast, override

import numpy as np
import torch
from torch import nn
from torch.nn import functional

if TYPE_CHECKING:
    from numpy.typing import NDArray

TargetEncoding = Literal["scalar_mean", "categorical_mask"]

_STD_EPS = 1e-8
_CLIP_VALUE = 100.0
_MIN_STD_ROWS = 2
_FEATURE_2D_NDIM = 2
_LABEL_1D_NDIM = 1
_TARGET_2D_NDIM = 2
_TARGET_3D_NDIM = 3


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters for ``NanoTabPFNModel``."""

    embedding_size: int = 96
    num_attention_heads: int = 4
    mlp_hidden_size: int = 192
    num_layers: int = 3
    num_outputs: int = 10
    target_encoding: TargetEncoding = "scalar_mean"


class FeatureEncoder(nn.Module):
    """Standardize features on context rows only, clip, and linearly embed cells."""

    def __init__(self, embedding_size: int) -> None:
        """Initialize the linear projection from scalar feature cells to embeddings."""
        super().__init__()
        self.linear_layer = nn.Linear(1, embedding_size)

    @override
    def forward(self, x: torch.Tensor, train_test_split_index: int) -> torch.Tensor:
        """Normalize and embed feature tensor ``(B, R, C)`` into ``(B, R, C, E)``."""
        num_rows = x.shape[1]
        if not (1 <= train_test_split_index <= num_rows):
            msg = (
                f"train_test_split_index must be in [1, {num_rows}], "
                f"got {train_test_split_index}"
            )
            raise ValueError(msg)
        x_expanded = x.unsqueeze(-1)
        train_x = x_expanded[:, :train_test_split_index]
        mean = train_x.mean(dim=1, keepdim=True)
        if train_test_split_index < _MIN_STD_ROWS:
            std = torch.ones_like(mean)
        else:
            std = train_x.std(dim=1, keepdim=True) + _STD_EPS
        normalized = torch.clip(
            (x_expanded - mean) / std, min=-_CLIP_VALUE, max=_CLIP_VALUE
        )
        return cast("torch.Tensor", self.linear_layer(normalized))


class TargetEncoder(nn.Module):
    """Baseline target encoder: pad queries with context mean and embed linearly."""

    def __init__(self, embedding_size: int) -> None:
        """Initialize the scalar linear target projection."""
        super().__init__()
        self.linear_layer = nn.Linear(1, embedding_size)

    @override
    def forward(self, y_train: torch.Tensor, num_rows: int) -> torch.Tensor:
        """Pad ``y_train`` to ``num_rows`` using its context mean and embed."""
        y_float = y_train.to(torch.float32)
        if y_float.ndim == _TARGET_2D_NDIM:
            y_float = y_float.unsqueeze(-1)
        mean = y_float.mean(dim=1, keepdim=True)
        padding = mean.repeat(1, num_rows - y_float.shape[1], 1)
        y_full = torch.cat([y_float, padding], dim=1).unsqueeze(-1)
        return cast("torch.Tensor", self.linear_layer(y_full))


class CategoricalTargetEncoder(nn.Module):
    """Experimental target encoder: class embeddings plus learned ``<MASK>`` token."""

    def __init__(self, num_outputs: int, embedding_size: int) -> None:
        """Initialize class embeddings ``0..num_outputs-1`` and mask token."""
        super().__init__()
        self.num_outputs = num_outputs
        self.mask_token_id = num_outputs
        self.embedding = nn.Embedding(num_outputs + 1, embedding_size)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=embedding_size**-0.5)

    @override
    def forward(self, y_train: torch.Tensor, num_rows: int) -> torch.Tensor:
        """Embed context class IDs and append learned ``<MASK>`` tokens for queries."""
        y_ids = y_train.squeeze(-1) if y_train.ndim == _TARGET_3D_NDIM else y_train
        y_ids = y_ids.to(torch.long)
        if y_ids.numel() > 0 and y_ids.device.type == "cpu":
            min_id = int(y_ids.min().item())
            max_id = int(y_ids.max().item())
            if min_id < 0 or max_id >= self.num_outputs:
                msg = (
                    f"Target class IDs must be in [0, {self.num_outputs - 1}], "
                    f"got [{min_id}, {max_id}]"
                )
                raise ValueError(msg)
        num_query = num_rows - y_ids.shape[1]
        mask_ids = torch.full(
            (y_ids.shape[0], num_query),
            self.mask_token_id,
            dtype=torch.long,
            device=y_ids.device,
        )
        full_ids = torch.cat([y_ids, mask_ids], dim=1)
        embedded = cast("torch.Tensor", self.embedding(full_ids))
        return embedded.unsqueeze(2)


class TransformerEncoderLayer(nn.Module):
    """Bi-attention tabular transformer block (features, then datapoints)."""

    def __init__(
        self,
        embedding_size: int,
        nhead: int,
        mlp_hidden_size: int,
        layer_norm_eps: float = 1e-5,
    ) -> None:
        """Initialize feature attention, datapoint attention, MLP, and layer norms."""
        super().__init__()
        self.self_attention_between_datapoints = nn.MultiheadAttention(
            embedding_size,
            nhead,
            batch_first=True,
        )
        self.self_attention_between_features = nn.MultiheadAttention(
            embedding_size,
            nhead,
            batch_first=True,
        )
        self.linear1 = nn.Linear(embedding_size, mlp_hidden_size)
        self.linear2 = nn.Linear(mlp_hidden_size, embedding_size)
        self.norm1 = nn.LayerNorm(embedding_size, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(embedding_size, eps=layer_norm_eps)
        self.norm3 = nn.LayerNorm(embedding_size, eps=layer_norm_eps)

    @override
    def forward(self, src: torch.Tensor, train_test_split_index: int) -> torch.Tensor:
        """Apply feature attention, context-only datapoint attention, and MLP."""
        batch_size, rows_size, col_size, embedding_size = src.shape

        src_feat = src.reshape(batch_size * rows_size, col_size, embedding_size)
        feat_out = self.self_attention_between_features(
            src_feat,
            src_feat,
            src_feat,
            need_weights=False,
        )[0]
        src = cast(
            "torch.Tensor",
            self.norm1(
                (feat_out + src_feat).reshape(
                    batch_size, rows_size, col_size, embedding_size
                )
            ),
        )

        src_dp = src.transpose(1, 2).reshape(
            batch_size * col_size, rows_size, embedding_size
        )
        train_slice = src_dp[:, :train_test_split_index]
        test_slice = src_dp[:, train_test_split_index:]
        train_out = self.self_attention_between_datapoints(
            train_slice,
            train_slice,
            train_slice,
            need_weights=False,
        )[0]
        if test_slice.shape[1] > 0:
            test_out = self.self_attention_between_datapoints(
                test_slice,
                train_slice,
                train_slice,
                need_weights=False,
            )[0]
            dp_out = torch.cat([train_out, test_out], dim=1)
        else:
            dp_out = train_out
        src = cast(
            "torch.Tensor",
            self.norm2(
                (dp_out + src_dp)
                .reshape(batch_size, col_size, rows_size, embedding_size)
                .transpose(2, 1)
            ),
        )

        mlp_out = self.linear2(functional.gelu(self.linear1(src)))
        return cast("torch.Tensor", self.norm3(mlp_out + src))


class Decoder(nn.Module):
    """Two-layer GELU MLP decoding query target-cell embeddings into class logits."""

    def __init__(
        self, embedding_size: int, mlp_hidden_size: int, num_outputs: int
    ) -> None:
        """Initialize the decoder linear layers."""
        super().__init__()
        self.linear1 = nn.Linear(embedding_size, mlp_hidden_size)
        self.linear2 = nn.Linear(mlp_hidden_size, num_outputs)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map query embeddings ``(B, Q, E)`` to logits ``(B, Q, num_outputs)``."""
        return cast("torch.Tensor", self.linear2(functional.gelu(self.linear1(x))))


class NanoTabPFNModel(nn.Module):
    """Minimal TabPFN v2 style tabular transformer with pluggable target encoding."""

    def __init__(self, config: ModelConfig) -> None:
        """Initialize shared backbone modules first, then the selected target encoder.

        Constructing ``target_encoder`` last ensures that under the same seed,
        ``feature_encoder``, ``transformer_blocks``, and ``decoder`` start from
        identical initial weights in paired baseline vs changed runs.
        """
        super().__init__()
        self.config = config
        self.feature_encoder = FeatureEncoder(config.embedding_size)
        self.transformer_blocks = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    embedding_size=config.embedding_size,
                    nhead=config.num_attention_heads,
                    mlp_hidden_size=config.mlp_hidden_size,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.decoder = Decoder(
            embedding_size=config.embedding_size,
            mlp_hidden_size=config.mlp_hidden_size,
            num_outputs=config.num_outputs,
        )
        self.target_encoder: TargetEncoder | CategoricalTargetEncoder
        if config.target_encoding == "scalar_mean":
            self.target_encoder = TargetEncoder(config.embedding_size)
        elif config.target_encoding == "categorical_mask":
            self.target_encoder = CategoricalTargetEncoder(
                num_outputs=config.num_outputs,
                embedding_size=config.embedding_size,
            )
        else:
            msg = f"Unsupported target_encoding: {config.target_encoding}"
            raise ValueError(msg)

    @override
    def forward(
        self,
        x: torch.Tensor,
        y_train: torch.Tensor,
        train_test_split_index: int,
    ) -> torch.Tensor:
        """Run one in-context forward pass and return logits for query rows."""
        num_rows = x.shape[1]
        if not (1 <= train_test_split_index <= num_rows):
            msg = (
                f"train_test_split_index must be in [1, {num_rows}], "
                f"got {train_test_split_index}"
            )
            raise ValueError(msg)
        if y_train.shape[1] != train_test_split_index:
            msg = (
                f"y_train must have {train_test_split_index} context rows to match "
                f"train_test_split_index, got {y_train.shape[1]}"
            )
            raise ValueError(msg)
        x_emb = self.feature_encoder(x, train_test_split_index)
        y_emb = self.target_encoder(y_train, num_rows)
        src = torch.cat([x_emb, y_emb], dim=2)
        for block in self.transformer_blocks:
            src = block(src, train_test_split_index)
        return cast(
            "torch.Tensor", self.decoder(src[:, train_test_split_index:, -1, :])
        )


def count_parameters(model: nn.Module) -> int:
    """Return total number of parameters in a PyTorch module."""
    return sum(parameter.numel() for parameter in model.parameters())


class NanoTabPFNClassifier:
    """Scikit-learn style in-context classifier wrapper around ``NanoTabPFNModel``."""

    def __init__(self, model: NanoTabPFNModel, device: torch.device) -> None:
        """Store the model on ``device`` for zero-shot in-context inference."""
        self.model = model.to(device)
        self.device = device
        self._x_train: NDArray[np.float32] | None = None
        self._y_train: NDArray[np.int64] | None = None
        self.num_classes: int = 0

    def fit(
        self,
        x_train: NDArray[np.floating[Any]],
        y_train: NDArray[np.integer[Any]],
    ) -> Self:
        """Store context rows and labels without performing gradient updates."""
        x_arr = np.asarray(x_train, dtype=np.float32)
        y_arr = np.asarray(y_train, dtype=np.int64)
        if x_arr.ndim != _FEATURE_2D_NDIM:
            msg = f"x_train must be 2D, got shape {x_arr.shape}"
            raise ValueError(msg)
        if y_arr.ndim != _LABEL_1D_NDIM:
            msg = f"y_train must be 1D, got shape {y_arr.shape}"
            raise ValueError(msg)
        if x_arr.shape[0] == 0:
            msg = "x_train must contain at least one context row"
            raise ValueError(msg)
        if x_arr.shape[0] != y_arr.shape[0]:
            msg = (
                f"x_train and y_train row counts must match, "
                f"got {x_arr.shape[0]} and {y_arr.shape[0]}"
            )
            raise ValueError(msg)
        min_label = int(y_arr.min())
        max_label = int(y_arr.max())
        if min_label < 0:
            msg = f"y_train class labels must be non-negative, got min={min_label}"
            raise ValueError(msg)
        num_classes = max_label + 1
        if num_classes > self.model.config.num_outputs:
            msg = (
                f"Dataset has {num_classes} classes, exceeding model num_outputs="
                f"{self.model.config.num_outputs}"
            )
            raise ValueError(msg)
        self._x_train = x_arr
        self._y_train = y_arr
        self.num_classes = num_classes
        return self

    def predict_proba(self, x_test: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
        """Run a single forward pass and return float64 class probabilities."""
        if self._x_train is None or self._y_train is None:
            msg = "Classifier must be fitted before calling predict_proba"
            raise RuntimeError(msg)
        x_query = np.asarray(x_test, dtype=np.float32)
        x_all = np.concatenate([self._x_train, x_query], axis=0)
        x_tensor = torch.from_numpy(x_all).unsqueeze(0).to(self.device)
        y_tensor = torch.from_numpy(self._y_train).unsqueeze(0).to(self.device)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(
                x_tensor,
                y_tensor,
                train_test_split_index=len(self._x_train),
            ).squeeze(0)
            active_logits = logits[:, : self.num_classes].to(torch.float64)
            probabilities = functional.softmax(active_logits, dim=1)
        return np.asarray(probabilities.cpu().numpy(), dtype=np.float64)

    def predict(self, x_test: NDArray[np.floating[Any]]) -> NDArray[np.int64]:
        """Return predicted class indices for ``x_test``."""
        return np.asarray(self.predict_proba(x_test).argmax(axis=1), dtype=np.int64)
