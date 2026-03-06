"""Visualization helpers — always uses Agg backend (Modal/headless safe)."""
import matplotlib

# CRITICAL: Must be set before any other matplotlib import.
# Modal containers have no display server; Agg is the headless raster backend.
matplotlib.use("Agg")

import os
from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def save_figure(fig: plt.Figure, path: Union[str, Path], dpi: int = 150) -> None:
    os.makedirs(Path(path).parent, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_importance_heatmap(
    matrix: np.ndarray,
    top_heads: Optional[List[Tuple[int, int, float]]] = None,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Attention Head Importance Matrix",
) -> plt.Figure:
    """Plot 12×12 importance heatmap with optional top-k head annotations."""
    fig, ax = plt.subplots(figsize=(14, 10))
    sns.heatmap(
        matrix,
        ax=ax,
        cmap="viridis",
        annot=True,
        fmt=".2f",
        linewidths=0.3,
        cbar_kws={"label": "Importance Score"},
    )
    ax.set_xlabel("Head Index", fontsize=12)
    ax.set_ylabel("Layer Index", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    if top_heads:
        for layer, head, _ in top_heads:
            ax.add_patch(
                plt.Rectangle((head, layer), 1, 1, fill=False, edgecolor="red", lw=2)
            )

    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_logit_lens_curve(
    layer_confidences: List[float],
    decision_layer: int,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot fake confidence emergence across ViT layers."""
    fig, ax = plt.subplots(figsize=(10, 5))
    layers = list(range(len(layer_confidences)))
    ax.plot(layers, layer_confidences, marker="o", linewidth=2, color="steelblue", label="Fake prob")
    ax.axvline(x=decision_layer, color="red", linestyle="--", label=f"Decision layer {decision_layer}")
    ax.set_xlabel("Layer Depth", fontsize=12)
    ax.set_ylabel("Fake Confidence", fontsize=12)
    ax.set_title("Logit Lens: Fake Confidence per Layer", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_auc_comparison_bar(
    results_dict: dict,
    datasets: List[str],
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Side-by-side bar chart comparing AUC across configs and datasets."""
    configs = list(results_dict.keys())
    x = np.arange(len(datasets))
    width = 0.8 / len(configs)
    colors = plt.cm.tab10(np.linspace(0, 1, len(configs)))

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (config, color) in enumerate(zip(configs, colors)):
        aucs = [results_dict[config].get(ds, {}).get("auc", 0.0) for ds in datasets]
        offset = (i - len(configs) / 2 + 0.5) * width
        bars = ax.bar(x + offset, aucs, width, label=config, color=color, alpha=0.85)

        if "random_control" in config.lower():
            for bar in bars:
                bar.set_hatch("///")
                bar.set_edgecolor("black")

    ax.set_xticks(x)
    ax.set_xticklabels([ds.upper() for ds in datasets], fontsize=11)
    ax.set_ylabel("AUC-ROC", fontsize=12)
    ax.set_title("OOD AUC Comparison Across Ablation Configs", fontsize=14, fontweight="bold")
    ax.set_ylim(0.5, 1.0)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)

    if save_path:
        save_figure(fig, save_path)
    return fig
