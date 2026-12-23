"""Unit tests for nanoTabPFN architecture, target encoders, and classifier wrapper."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nanotabpfn.model import (
    CategoricalTargetEncoder,
    FeatureEncoder,
    ModelConfig,
    NanoTabPFNClassifier,
    NanoTabPFNModel,
    TargetEncoder,
    TargetEncoding,
    count_parameters,
)
from nanotabpfn.train import set_seed


@pytest.mark.parametrize("target_encoding", ["scalar_mean", "categorical_mask"])
def test_forward_shapes_and_query_row_independence(
    target_encoding: TargetEncoding,
) -> None:
    """Query row logits must be independent of perturbations to other query rows."""
    set_seed(0)
    config = ModelConfig(
        embedding_size=32,
        num_attention_heads=4,
        mlp_hidden_size=64,
        num_layers=2,
        num_outputs=10,
        target_encoding=target_encoding,
    )
    model = NanoTabPFNModel(config)
    model.eval()

    gen = torch.Generator().manual_seed(11)
    x = torch.randn(2, 20, 5, generator=gen)
    y_train = torch.randint(0, 4, (2, 12), generator=gen)

    with torch.no_grad():
        logits_base = model(x, y_train, train_test_split_index=12)

    assert logits_base.shape == (2, 8, 10)
    assert torch.isfinite(logits_base).all()

    x_perturbed = x.clone()
    x_perturbed[:, 12, :] = x_perturbed[:, 12, :] + 50.0
    with torch.no_grad():
        logits_perturbed = model(x_perturbed, y_train, train_test_split_index=12)

    # All other query rows (indices 1..7 of the query slice) must be unaffected.
    assert torch.allclose(logits_base[:, 1:, :], logits_perturbed[:, 1:, :], atol=1e-5)
    # The perturbed query row itself should change.
    assert not torch.allclose(
        logits_base[:, 0, :], logits_perturbed[:, 0, :], atol=1e-5
    )


@pytest.mark.parametrize("target_encoding", ["scalar_mean", "categorical_mask"])
def test_constant_features_and_single_context_row_are_numerically_stable(
    target_encoding: TargetEncoding,
) -> None:
    """Constant feature columns and single-row context must not produce NaN or Inf."""
    set_seed(1)
    config = ModelConfig(
        embedding_size=16,
        num_attention_heads=4,
        mlp_hidden_size=32,
        num_layers=1,
        num_outputs=5,
        target_encoding=target_encoding,
    )
    model = NanoTabPFNModel(config)
    model.eval()

    x = torch.ones(2, 10, 4)
    y_train_multi = torch.tensor([[0, 1, 2, 0, 1], [1, 1, 1, 1, 1]])
    y_train_single = torch.tensor([[0], [2]])

    with torch.no_grad():
        out_const = model(x, y_train_multi, train_test_split_index=5)
        out_single = model(x, y_train_single, train_test_split_index=1)

    assert torch.isfinite(out_const).all()
    assert torch.isfinite(out_single).all()


def test_target_encoder_mean_collision_vs_categorical_distinct_mask_token() -> None:
    """Baseline mean-padding collides with class 1; <MASK> stays distinct."""
    set_seed(2)
    y_train = torch.tensor([[0, 1, 2, 0, 1, 2]], dtype=torch.long)

    baseline_encoder = TargetEncoder(embedding_size=16)
    base_emb = baseline_encoder(y_train, num_rows=8)  # (1, 8, 1, 16)
    class_one_emb = base_emb[0, 1, 0]
    query_emb = base_emb[0, 6, 0]
    assert torch.allclose(query_emb, class_one_emb, atol=1e-7)

    cat_encoder = CategoricalTargetEncoder(num_outputs=10, embedding_size=16)
    cat_emb = cat_encoder(y_train, num_rows=8)
    cat_query_emb = cat_emb[0, 6, 0]
    for class_idx in range(3):
        assert not torch.allclose(cat_query_emb, cat_emb[0, class_idx, 0], atol=1e-5)

    with pytest.raises(ValueError, match="Target class IDs must be in"):
        cat_encoder(torch.tensor([[0, 10]]), num_rows=4)


def test_paired_models_share_identical_backbone_initialization() -> None:
    """Paired models initialized with the same seed share backbone weights."""
    set_seed(42)
    base_model = NanoTabPFNModel(ModelConfig(target_encoding="scalar_mean"))

    set_seed(42)
    changed_model = NanoTabPFNModel(ModelConfig(target_encoding="categorical_mask"))

    for (name_a, param_a), (name_b, param_b) in zip(
        base_model.named_parameters(),
        changed_model.named_parameters(),
        strict=False,
    ):
        if not name_a.startswith("target_encoder."):
            assert name_a == name_b
            assert torch.equal(param_a, param_b)

    assert count_parameters(changed_model) > count_parameters(base_model)


def test_classifier_wrapper_predict_proba_and_predict() -> None:
    """NanoTabPFNClassifier returns float64 probabilities summing to 1."""
    set_seed(5)
    model = NanoTabPFNModel(
        ModelConfig(
            embedding_size=16,
            num_attention_heads=4,
            mlp_hidden_size=32,
            num_layers=1,
            num_outputs=10,
            target_encoding="categorical_mask",
        )
    )
    clf = NanoTabPFNClassifier(model=model, device=torch.device("cpu"))
    rng = np.random.default_rng(0)
    x_train = rng.normal(size=(12, 4)).astype(np.float32)
    y_train = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2], dtype=np.int64)
    x_test = rng.normal(size=(7, 4)).astype(np.float32)

    clf.fit(x_train, y_train)
    proba = clf.predict_proba(x_test)
    preds = clf.predict(x_test)

    assert proba.shape == (7, 3)
    assert proba.dtype == np.float64
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-7)
    assert np.array_equal(preds, proba.argmax(axis=1))


@pytest.mark.parametrize("target_encoding", ["scalar_mean", "categorical_mask"])
def test_forward_rejects_query_label_leakage_and_invalid_splits(
    target_encoding: TargetEncoding,
) -> None:
    """Model and FeatureEncoder reject full y and out-of-range split indices."""
    set_seed(9)
    model = NanoTabPFNModel(
        ModelConfig(
            embedding_size=16,
            num_attention_heads=4,
            mlp_hidden_size=32,
            num_layers=1,
            num_outputs=5,
            target_encoding=target_encoding,
        )
    )
    x = torch.randn(2, 10, 4)
    y_full = torch.randint(0, 3, (2, 10))
    y_ctx = y_full[:, :6]

    with pytest.raises(ValueError, match="context rows"):
        model(x, y_full, train_test_split_index=6)

    with pytest.raises(ValueError, match="train_test_split_index"):
        model(x, y_ctx, train_test_split_index=0)

    with pytest.raises(ValueError, match="train_test_split_index"):
        model(x, y_ctx, train_test_split_index=11)

    feat_encoder = FeatureEncoder(embedding_size=16)
    with pytest.raises(ValueError, match="train_test_split_index"):
        feat_encoder(x, train_test_split_index=0)
    with pytest.raises(ValueError, match="train_test_split_index"):
        feat_encoder(x, train_test_split_index=11)


@pytest.mark.parametrize("target_encoding", ["scalar_mean", "categorical_mask"])
def test_classifier_fit_validates_inputs_for_both_encoders(
    target_encoding: TargetEncoding,
) -> None:
    """Fit rejects negative labels, row mismatches, and wrong ranks consistently."""
    set_seed(10)
    model = NanoTabPFNModel(
        ModelConfig(
            embedding_size=16,
            num_attention_heads=4,
            mlp_hidden_size=32,
            num_layers=1,
            num_outputs=5,
            target_encoding=target_encoding,
        )
    )
    clf = NanoTabPFNClassifier(model=model, device=torch.device("cpu"))
    x_ok = np.zeros((6, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="non-negative"):
        clf.fit(x_ok, np.array([-1, 0, 1, 0, 1, 0], dtype=np.int64))

    with pytest.raises(ValueError, match="row counts must match"):
        clf.fit(x_ok, np.array([0, 1, 0], dtype=np.int64))

    with pytest.raises(ValueError, match="exceeding model num_outputs"):
        clf.fit(x_ok, np.array([0, 1, 2, 3, 4, 5], dtype=np.int64))

    with pytest.raises(ValueError, match="must be 2D"):
        clf.fit(np.zeros((6,), dtype=np.float32), np.zeros(6, dtype=np.int64))

    with pytest.raises(ValueError, match="must be 1D"):
        clf.fit(x_ok, np.zeros((6, 1), dtype=np.int64))


@pytest.mark.parametrize("target_encoding", ["scalar_mean", "categorical_mask"])
def test_constant_context_feature_with_query_outlier_is_finite(
    target_encoding: TargetEncoding,
) -> None:
    """Constant 0.0 context feature with 5.0 query outlier yields finite probs."""
    set_seed(11)
    model = NanoTabPFNModel(
        ModelConfig(
            embedding_size=16,
            num_attention_heads=4,
            mlp_hidden_size=32,
            num_layers=1,
            num_outputs=5,
            target_encoding=target_encoding,
        )
    )
    clf = NanoTabPFNClassifier(model=model, device=torch.device("cpu"))
    x_train = np.zeros((8, 3), dtype=np.float32)
    y_train = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    x_test = np.full((4, 3), 5.0, dtype=np.float32)

    clf.fit(x_train, y_train)
    proba = clf.predict_proba(x_test)

    assert proba.shape == (4, 2)
    assert np.isfinite(proba).all()
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-7)


def test_categorical_target_encoder_uses_transformer_embedding_scale() -> None:
    """CategoricalTargetEncoder initializes weights near std = 1 / sqrt(E), not 1.0."""
    set_seed(0)
    embedding_size = 96
    encoder = CategoricalTargetEncoder(num_outputs=10, embedding_size=embedding_size)
    expected_std = embedding_size**-0.5
    observed_std = float(encoder.embedding.weight.detach().std().item())
    assert abs(observed_std - expected_std) < 0.03
    assert observed_std < 0.25
