"""Headless Matplotlib comparison figure for nanoTabPFN baseline vs changed model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from nanotabpfn.evaluate import DECENT_BAR_DELTA

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

_DATASET_LABELS: dict[str, str] = {
    "breast_cancer": "Breast\nCancer",
    "wine": "Wine",
    "digits": "Digits\n(10-class)",
    "diabetes": "Diabetes\n(OpenML 37)",
    "credit_g": "Credit-G\n(OpenML 31)",
}
_BASELINE_COLOR = "#64748b"
_CHANGED_COLOR = "#0f766e"
_BAR_WIDTH = 0.36
_FIGURE_DPI = 160


def plot_comparison(results: Mapping[str, Any], output_path: Path) -> Path:
    """Render grouped balanced-accuracy bars per dataset and overall primary score."""
    variants = results["variants"]
    if "baseline" not in variants or "changed" not in variants:
        msg = (
            "Results must contain both 'baseline' and 'changed' variants "
            "to plot a comparison"
        )
        raise ValueError(msg)

    base = variants["baseline"]
    changed = variants["changed"]
    datasets: list[str] = list(results["protocol"]["datasets"])
    missing_base = [name for name in datasets if name not in base["per_dataset"]]
    missing_changed = [name for name in datasets if name not in changed["per_dataset"]]
    if missing_base or missing_changed:
        msg = (
            f"Mismatched dataset coverage for plotting: missing in baseline="
            f"{missing_base}, missing in changed={missing_changed}"
        )
        raise ValueError(msg)

    labels = [_DATASET_LABELS.get(name, name) for name in datasets]
    labels.append("Primary\nMean")

    base_means = [
        float(base["per_dataset"][name]["balanced_accuracy_mean"]) for name in datasets
    ]
    base_stds = [
        float(base["per_dataset"][name]["balanced_accuracy_std"]) for name in datasets
    ]
    changed_means = [
        float(changed["per_dataset"][name]["balanced_accuracy_mean"])
        for name in datasets
    ]
    changed_stds = [
        float(changed["per_dataset"][name]["balanced_accuracy_std"])
        for name in datasets
    ]

    base_primary = float(base["primary_balanced_accuracy"])
    changed_primary = float(changed["primary_balanced_accuracy"])
    base_means.append(base_primary)
    base_stds.append(0.0)
    changed_means.append(changed_primary)
    changed_stds.append(0.0)

    x_pos = np.arange(len(labels), dtype=np.float64)
    fig = Figure(figsize=(10.5, 5.6), dpi=_FIGURE_DPI)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)

    base_bars = ax.bar(
        x_pos - _BAR_WIDTH / 2,
        base_means,
        width=_BAR_WIDTH,
        yerr=base_stds,
        capsize=3,
        color=_BASELINE_COLOR,
        label="Baseline (scalar target + mean pad)",
        error_kw={"elinewidth": 1.0, "ecolor": "#334155"},
    )
    changed_bars = ax.bar(
        x_pos + _BAR_WIDTH / 2,
        changed_means,
        width=_BAR_WIDTH,
        yerr=changed_stds,
        capsize=3,
        color=_CHANGED_COLOR,
        label="Changed (categorical embedding + <MASK>)",
        error_kw={"elinewidth": 1.0, "ecolor": "#134e4a"},
    )

    ax.axvline(len(datasets) - 0.5, color="#cbd5e1", linestyle="--", linewidth=1.2)
    ax.axvspan(len(datasets) - 0.5, len(labels) - 0.5, color="#f8fafc", zorder=0)

    for bar, std in zip(base_bars, base_stds, strict=True):
        height = float(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(height + std + 0.015, 1.06),
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#334155",
        )
    for bar, std in zip(changed_bars, changed_stds, strict=True):
        height = float(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(height + std + 0.015, 1.06),
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#0f766e",
        )

    delta = changed_primary - base_primary
    status = "clears" if delta >= DECENT_BAR_DELTA else "below"
    ax.set_title(
        "nanoTabPFN Balanced Accuracy: Baseline vs Categorical <MASK> Target Encoder\n"
        f"Primary delta = {delta:+.4f} "
        f"({status} +{DECENT_BAR_DELTA:.2f} decent-result bar)",
        fontsize=11.5,
        pad=32,
    )
    ax.set_ylabel("Balanced Accuracy (mean +/- std across seeds x splits)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.12)
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
    )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=_FIGURE_DPI)
    return output_path
