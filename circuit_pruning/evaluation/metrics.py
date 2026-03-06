"""Evaluation metrics with bootstrap confidence intervals.

Key metrics:
  - AUC-ROC with 95% CI via bootstrap (n=1000)
  - Equal Error Rate (EER)
  - Average Precision (AP)
  - Delta table vs baseline with significance flag (p < 0.05)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    roc_curve,
)

from circuit_pruning.utils import get_logger

logger = get_logger(__name__)


@dataclass
class MetricsResult:
    auc_roc: float
    eer: float
    average_precision: float
    auc_ci_low: float
    auc_ci_high: float
    n_samples: int = 0
    dataset: str = ""
    config_name: str = ""

    def to_dict(self) -> dict:
        return {
            "auc_roc": round(self.auc_roc, 4),
            "eer": round(self.eer, 4),
            "average_precision": round(self.average_precision, 4),
            "auc_ci_low": round(self.auc_ci_low, 4),
            "auc_ci_high": round(self.auc_ci_high, 4),
            "n_samples": self.n_samples,
            "dataset": self.dataset,
            "config_name": self.config_name,
        }


@dataclass
class DeltaTable:
    baseline_name: str
    rows: List[Dict] = field(default_factory=list)

    def add_row(
        self,
        config_name: str,
        dataset: str,
        baseline_auc: float,
        pruned_auc: float,
        p_value: float,
    ) -> None:
        delta = pruned_auc - baseline_auc
        self.rows.append(
            {
                "config": config_name,
                "dataset": dataset,
                "baseline_auc": round(baseline_auc, 4),
                "pruned_auc": round(pruned_auc, 4),
                "delta": round(delta, 4),
                "p_value": round(p_value, 4),
                "significant": p_value < 0.05,
                "direction": "+" if delta > 0 else ("-" if delta < 0 else "="),
            }
        )

    def to_list(self) -> List[Dict]:
        return self.rows


# ------------------------------------------------------------------
# Core metric functions
# ------------------------------------------------------------------


def _compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute Equal Error Rate — where FAR == FRR."""
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """Bootstrap confidence interval for AUC-ROC.

    Uses n=1000 bootstrap resamples. Returns (ci_low, ci_high).
    """
    rng = np.random.RandomState(seed)
    n_samples = len(y_true)
    boot_aucs = []

    for _ in range(n):
        idx = rng.randint(0, n_samples, n_samples)
        y_t, y_s = y_true[idx], y_score[idx]
        if len(np.unique(y_t)) < 2:
            continue
        try:
            boot_aucs.append(roc_auc_score(y_t, y_s))
        except ValueError:
            continue

    if not boot_aucs:
        auc = roc_auc_score(y_true, y_score)
        return auc, auc

    alpha = (1.0 - confidence) / 2.0
    ci_low = float(np.percentile(boot_aucs, 100 * alpha))
    ci_high = float(np.percentile(boot_aucs, 100 * (1 - alpha)))
    return ci_low, ci_high


def _bootstrap_p_value(
    y_true: np.ndarray,
    baseline_scores: np.ndarray,
    pruned_scores: np.ndarray,
    n: int = 1000,
    seed: int = 42,
) -> float:
    """Bootstrap hypothesis test: H0 = pruned AUC <= baseline AUC.

    Returns p-value (fraction of bootstrap samples where baseline AUC >= pruned AUC).
    """
    rng = np.random.RandomState(seed)
    n_samples = len(y_true)
    count_null = 0

    for _ in range(n):
        idx = rng.randint(0, n_samples, n_samples)
        y_t = y_true[idx]
        if len(np.unique(y_t)) < 2:
            continue
        try:
            auc_b = roc_auc_score(y_t, baseline_scores[idx])
            auc_p = roc_auc_score(y_t, pruned_scores[idx])
            if auc_b >= auc_p:
                count_null += 1
        except ValueError:
            continue

    return count_null / n


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_bootstrap: int = 1000,
    dataset: str = "",
    config_name: str = "",
) -> MetricsResult:
    """Compute all metrics with bootstrap CI for AUC."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    if len(np.unique(y_true)) < 2:
        logger.warning("Only one class present — returning degenerate metrics.")
        return MetricsResult(
            auc_roc=0.5, eer=0.5, average_precision=0.5,
            auc_ci_low=0.5, auc_ci_high=0.5,
            n_samples=len(y_true), dataset=dataset, config_name=config_name,
        )

    auc = float(roc_auc_score(y_true, y_score))
    eer = _compute_eer(y_true, y_score)
    ap = float(average_precision_score(y_true, y_score))
    ci_low, ci_high = bootstrap_auc_ci(y_true, y_score, n=n_bootstrap)

    return MetricsResult(
        auc_roc=auc,
        eer=eer,
        average_precision=ap,
        auc_ci_low=ci_low,
        auc_ci_high=ci_high,
        n_samples=int(len(y_true)),
        dataset=dataset,
        config_name=config_name,
    )


def compute_delta_table(
    baseline_results: Dict[str, MetricsResult],
    pruned_results: Dict[str, Dict[str, MetricsResult]],
    y_true_per_dataset: Dict[str, np.ndarray],
    baseline_scores_per_dataset: Dict[str, np.ndarray],
    pruned_scores_per_dataset: Dict[str, Dict[str, np.ndarray]],
    baseline_name: str = "Unpruned Baseline",
) -> DeltaTable:
    """Build delta table showing AUC change per (config, dataset) pair."""
    table = DeltaTable(baseline_name=baseline_name)

    for config_name, dataset_results in pruned_results.items():
        for dataset, pruned_metric in dataset_results.items():
            if dataset not in baseline_results:
                continue
            baseline_metric = baseline_results[dataset]
            y_true = y_true_per_dataset.get(dataset, np.array([]))
            base_scores = baseline_scores_per_dataset.get(dataset, np.array([]))
            pruned_scores = pruned_scores_per_dataset.get(config_name, {}).get(dataset, np.array([]))

            if len(y_true) > 0 and len(base_scores) > 0 and len(pruned_scores) > 0:
                p_val = _bootstrap_p_value(y_true, base_scores, pruned_scores)
            else:
                p_val = 1.0

            table.add_row(
                config_name=config_name,
                dataset=dataset,
                baseline_auc=baseline_metric.auc_roc,
                pruned_auc=pruned_metric.auc_roc,
                p_value=p_val,
            )

    return table
