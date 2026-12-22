"""Cell-wise two-way-attention transformer, following nanoTabPFN (TabPFN v2 style).

Adapted in design (not copied) from automl/nanoTabPFN and the Prior Labs
cookbook "Pretrain a Tabular Foundation Model from Scratch": every table cell
is embedded, the target is appended as an extra column, and each block
alternates attention between features of a row and attention between
datapoints of a column. Query rows attend only to context rows, so no query
label (or other query row) can leak into a prediction.
"""

import math
from typing import cast, override

import torch
from torch import Tensor, nn

MAX_CLASSES = 10


class _Attention(nn.Module):
    """Multi-head attention where queries may come from a row subset."""

    def __init__(self, embedding_size: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embedding_size // num_heads
        self.query_proj = nn.Linear(embedding_size, embedding_size)
        self.key_value_proj = nn.Linear(embedding_size, 2 * embedding_size)
        self.out = nn.Linear(embedding_size, embedding_size)

    @override
    def forward(self, queries: Tensor, keys: Tensor) -> Tensor:
        """Attend from ``queries`` (B, Lq, E) to ``keys`` (B, Lk, E)."""
        batch, len_q, emb = queries.shape
        len_k = keys.shape[1]
        q = self.query_proj(queries)
        k, v = self.key_value_proj(keys).chunk(2, dim=-1)

        def split_heads(tensor: Tensor, length: int) -> Tensor:
            return tensor.view(batch, length, self.num_heads, self.head_dim).transpose(
                1, 2
            )

        attended = nn.functional.scaled_dot_product_attention(
            split_heads(q, len_q),
            split_heads(k, len_k),
            split_heads(v, len_k),
        )
        merged = attended.transpose(1, 2).reshape(batch, len_q, emb)
        return cast("Tensor", self.out(merged))


class _Block(nn.Module):
    """One feature-attention + datapoint-attention + MLP block."""

    def __init__(self, embedding_size: int, num_heads: int, mlp_hidden: int) -> None:
        super().__init__()
        self.feature_attention = _Attention(embedding_size, num_heads)
        self.datapoint_attention = _Attention(embedding_size, num_heads)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_size, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, embedding_size),
        )
        self.norms = nn.ModuleList([nn.LayerNorm(embedding_size) for _ in range(3)])

    @override
    def forward(self, cells: Tensor, context_size: int) -> Tensor:
        """Run one block on cells of shape (B, rows, columns, embedding)."""
        batch, rows, cols, emb = cells.shape
        by_row = cells.reshape(batch * rows, cols, emb)
        by_row = by_row + self.feature_attention(by_row, by_row)
        cells = cast("Tensor", self.norms[0](by_row.view(batch, rows, cols, emb)))

        by_col = cells.permute(0, 2, 1, 3).reshape(batch * cols, rows, emb)
        context = by_col[:, :context_size]
        updated_context = context + self.datapoint_attention(context, context)
        query = by_col[:, context_size:]
        updated_query = query + self.datapoint_attention(query, context)
        by_col = torch.cat([updated_context, updated_query], dim=1)
        cells = cast(
            "Tensor",
            self.norms[1](by_col.view(batch, cols, rows, emb).permute(0, 2, 1, 3)),
        )

        return cast("Tensor", self.norms[2](cells + self.mlp(cells)))


class NanoTabPFN(nn.Module):
    """Tiny TabPFN-style in-context classifier for up to ``MAX_CLASSES`` classes."""

    def __init__(
        self,
        embedding_size: int = 48,
        num_heads: int = 4,
        num_layers: int = 3,
        mlp_hidden: int = 96,
        max_classes: int = MAX_CLASSES,
    ) -> None:
        """Build encoders, two-way attention blocks, and decoder."""
        super().__init__()
        self.max_classes = max_classes
        self.feature_encoder = nn.Linear(1, embedding_size)
        # One embedding per class label, plus a learned "unknown" embedding
        # used for query rows (multiclass adaptation of the cookbook's
        # mean-target padding for binary/ternary tables).
        self.target_encoder = nn.Embedding(max_classes + 1, embedding_size)
        # Small init: the default N(0, 1) embedding swamps feature cells and
        # training collapses to constant class-prior predictions (pilot,
        # seed 99, disclosed in README).
        nn.init.normal_(self.target_encoder.weight, std=0.1)
        self.blocks = nn.ModuleList(
            [_Block(embedding_size, num_heads, mlp_hidden) for _ in range(num_layers)]
        )
        self.decoder = nn.Sequential(
            nn.Linear(embedding_size, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, max_classes),
        )

    @override
    def forward(self, x: Tensor, y_context: Tensor, context_size: int) -> Tensor:
        """Predict query logits.

        ``x`` is (B, rows, features) with context rows first, ``y_context``
        is (B, context_size). Returns (B, rows - context_size, max_classes).
        """
        context_x = x[:, :context_size]
        mean = context_x.mean(dim=1, keepdim=True)
        std = context_x.std(dim=1, keepdim=True).clamp_min(1e-6)
        normalized = ((x - mean) / std).clamp(-10.0, 10.0)
        feature_cells = self.feature_encoder(normalized.unsqueeze(-1))

        batch, rows, _ = x.shape
        unknown = torch.full(
            (batch, rows - context_size),
            self.max_classes,
            dtype=torch.long,
            device=x.device,
        )
        target_ids = torch.cat([y_context, unknown], dim=1)
        target_cells = self.target_encoder(target_ids).unsqueeze(2)
        cells = torch.cat([feature_cells, target_cells], dim=2)

        for block in self.blocks:
            cells = block(cells, context_size)
        return cast("Tensor", self.decoder(cells[:, context_size:, -1]))

    def parameter_count(self) -> int:
        """Return the number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def predict_proba(
    model: NanoTabPFN,
    x_context: Tensor,
    y_context: Tensor,
    x_query: Tensor,
    num_classes: int,
) -> Tensor:
    """In-context prediction: one forward pass, no gradient steps."""
    model.eval()
    with torch.no_grad():
        x = torch.cat([x_context, x_query], dim=0).unsqueeze(0)
        logits = model(x, y_context.unsqueeze(0), x_context.shape[0])
    return torch.softmax(logits[0, :, :num_classes], dim=-1)


def check_finite(value: float) -> bool:
    """Return True when ``value`` is finite (small helper for logging)."""
    return math.isfinite(value)
