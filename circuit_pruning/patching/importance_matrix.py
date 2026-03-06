"""ImportanceMatrix — wraps the 12×12 numpy importance array with analysis utilities."""
import matplotlib

matplotlib.use("Agg")

from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from circuit_pruning.utils import get_logger, save_numpy, load_numpy, save_json

logger = get_logger(__name__)

NUM_LAYERS = 12
NUM_HEADS = 12


class ImportanceMatrix:
    """Analysis and persistence utilities for the 12×12 head importance array."""

    def __init__(self, matrix: np.ndarray) -> None:
        if matrix.shape != (NUM_LAYERS, NUM_HEADS):
            raise ValueError(f"Expected shape ({NUM_LAYERS}, {NUM_HEADS}), got {matrix.shape}")
        self.raw: np.ndarray = matrix.astype(np.float32)
        self._normalized: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------

    def normalize(self) -> np.ndarray:
        """Min-max normalize all 144 values to [0, 1]."""
        mn, mx = self.raw.min(), self.raw.max()
        if mx - mn < 1e-12:
            self._normalized = np.zeros_like(self.raw)
        else:
            self._normalized = (self.raw - mn) / (mx - mn)
        return self._normalized

    @property
    def normalized(self) -> np.ndarray:
        if self._normalized is None:
            self.normalize()
        return self._normalized  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------

    def get_top_k_heads(self, k: int = 20) -> List[Tuple[int, int, float]]:
        """Return top-k (layer, head, score) tuples sorted by normalized importance descending."""
        norm = self.normalized
        flat = [(int(l), int(h), float(norm[l, h])) for l in range(NUM_LAYERS) for h in range(NUM_HEADS)]
        flat.sort(key=lambda x: x[2], reverse=True)
        return flat[:k]

    def get_layer_importance(self) -> np.ndarray:
        """Return 12-element array of summed normalized importance per layer."""
        return self.normalized.sum(axis=1)

    def total_importance_fraction(self, top_k: int = 20) -> float:
        """Fraction of total summed importance captured by top-k heads."""
        top = self.get_top_k_heads(top_k)
        top_sum = sum(score for _, _, score in top)
        total = float(self.normalized.sum())
        return top_sum / total if total > 0 else 0.0

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Union[str, Path]) -> None:
        save_numpy(self.raw, path)
        logger.info(f"Importance matrix saved to {path}")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ImportanceMatrix":
        arr = load_numpy(path)
        return cls(arr)

    def save_top_heads_json(self, path: Union[str, Path], k: int = 20) -> None:
        top = self.get_top_k_heads(k)
        data = [{"layer": l, "head": h, "score": round(s, 6)} for l, h, s in top]
        save_json(data, path)
        logger.info(f"Top-{k} heads saved to {path}")

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def plot_heatmap(
        self,
        save_path: Optional[Union[str, Path]] = None,
        highlight_top_k: int = 20,
        title: str = "Attention Head Importance (Normalized)",
    ) -> plt.Figure:
        top_heads = self.get_top_k_heads(highlight_top_k)
        top_set = {(l, h) for l, h, _ in top_heads}

        fig, ax = plt.subplots(figsize=(14, 10))
        sns.heatmap(
            self.normalized,
            ax=ax,
            cmap="viridis",
            annot=True,
            fmt=".2f",
            linewidths=0.3,
            cbar_kws={"label": "Normalized Importance"},
        )
        for l, h in top_set:
            ax.add_patch(plt.Rectangle((h, l), 1, 1, fill=False, edgecolor="red", lw=2.5))

        ax.set_xlabel("Head Index", fontsize=12)
        ax.set_ylabel("Layer Index", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")

        if save_path:
            from pathlib import Path as _Path
            _Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            logger.info(f"Heatmap saved to {save_path}")

        return fig

    def summary(self) -> str:
        top = self.get_top_k_heads(20)
        frac = self.total_importance_fraction(20)
        lines = [
            f"ImportanceMatrix Summary:",
            f"  Raw range: [{self.raw.min():.4f}, {self.raw.max():.4f}]",
            f"  Top-20 heads account for {frac * 100:.1f}% of total importance",
            f"  Top-5 heads: {top[:5]}",
        ]
        return "\n".join(lines)
