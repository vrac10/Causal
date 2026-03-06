"""Evaluator — runs inference across all model variants and all datasets.

Produces a ResultsTable: for each (config, dataset) pair, stores AUC/EER/AP.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import MetricsResult, compute_metrics
from circuit_pruning.pruning.pruner import ArtifactCircuitPruner
from circuit_pruning.utils import get_logger

logger = get_logger(__name__)

FAKE_CLASS_IDX = 1


class ResultsTable:
    """Structured container for all (config, dataset) evaluation results."""

    def __init__(self) -> None:
        # results[config_name][dataset_name] -> MetricsResult
        self.results: Dict[str, Dict[str, MetricsResult]] = {}
        # raw scores for statistical testing
        self.scores: Dict[str, Dict[str, np.ndarray]] = {}
        self.labels: Dict[str, np.ndarray] = {}

    def add(
        self,
        config_name: str,
        dataset_name: str,
        metrics: MetricsResult,
        y_score: np.ndarray,
        y_true: np.ndarray,
    ) -> None:
        if config_name not in self.results:
            self.results[config_name] = {}
            self.scores[config_name] = {}
        self.results[config_name][dataset_name] = metrics
        self.scores[config_name][dataset_name] = y_score
        if dataset_name not in self.labels:
            self.labels[dataset_name] = y_true

    def get_auc(self, config: str, dataset: str) -> float:
        return self.results.get(config, {}).get(dataset, MetricsResult(0.5, 0.5, 0.5, 0.5, 0.5)).auc_roc

    def summary_dict(self) -> Dict:
        return {
            cfg: {ds: m.to_dict() for ds, m in ds_results.items()}
            for cfg, ds_results in self.results.items()
        }


class Evaluator:
    """Orchestrates inference across all configs and all datasets."""

    def __init__(self, device: str = "cpu", batch_size: int = 32) -> None:
        self.device = device
        self.batch_size = batch_size

    # ------------------------------------------------------------------
    # Batch inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def run_batch_inference(
        self,
        model: nn.Module,
        dataloader: DataLoader,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Collect all logits and labels from dataloader.

        Returns (y_score, y_true) as numpy arrays.
        """
        model.eval()
        model.to(self.device)
        all_scores: List[float] = []
        all_labels: List[int] = []

        for batch in tqdm(dataloader, desc="  Inference", leave=False):
            images, labels = batch[0], batch[1]
            images = images.to(self.device)
            logits = model(images)
            probs = torch.softmax(logits, dim=-1)[:, FAKE_CLASS_IDX]
            all_scores.extend(probs.cpu().tolist())
            all_labels.extend(labels.tolist())

        return np.array(all_scores, dtype=np.float32), np.array(all_labels, dtype=np.int32)

    # ------------------------------------------------------------------
    # Single model + single dataset
    # ------------------------------------------------------------------

    def evaluate_single(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        dataset_name: str = "",
        config_name: str = "",
    ) -> Dict:
        y_score, y_true = self.run_batch_inference(model, dataloader)
        metrics = compute_metrics(
            y_true=y_true,
            y_score=y_score,
            dataset=dataset_name,
            config_name=config_name,
        )
        return {
            "auc": metrics.auc_roc,
            "eer": metrics.eer,
            "ap": metrics.average_precision,
            "auc_ci": (metrics.auc_ci_low, metrics.auc_ci_high),
            "predictions": y_score,
            "labels": y_true,
            "metrics": metrics,
        }

    # ------------------------------------------------------------------
    # Full evaluation across all configs and datasets
    # ------------------------------------------------------------------

    def evaluate_all(
        self,
        model: nn.Module,
        pruner: ArtifactCircuitPruner,
        dataloaders_dict: Dict[str, DataLoader],
    ) -> ResultsTable:
        """Run all (config, dataset) evaluations including unpruned baseline.

        Args:
            model: the base ViT model (weights unchanged throughout)
            pruner: ArtifactCircuitPruner with all 4 ablation configs
            dataloaders_dict: {"ffpp": DataLoader, "celebdf": ..., "dfdc": ...}

        Returns:
            ResultsTable with all metrics.
        """
        table = ResultsTable()
        configs = {"baseline": None, **pruner.build_all_configs()}

        for config_name, head_list in configs.items():
            logger.info(f"\n{'='*60}")
            logger.info(f"Evaluating config: {config_name}")
            if head_list:
                logger.info(f"  Ablating {len(head_list)} heads")

            ctx = (
                pruner.get_pruned_model(config_name)
                if config_name != "baseline" and head_list
                else _null_context(model)
            )

            with ctx as eval_model:
                for dataset_name, dataloader in dataloaders_dict.items():
                    logger.info(f"  Dataset: {dataset_name}")
                    y_score, y_true = self.run_batch_inference(eval_model, dataloader)
                    metrics = compute_metrics(
                        y_true=y_true,
                        y_score=y_score,
                        dataset=dataset_name,
                        config_name=config_name,
                    )
                    table.add(config_name, dataset_name, metrics, y_score, y_true)
                    logger.info(
                        f"    AUC={metrics.auc_roc:.4f} "
                        f"[{metrics.auc_ci_low:.4f}, {metrics.auc_ci_high:.4f}] "
                        f"EER={metrics.eer:.4f} AP={metrics.average_precision:.4f}"
                    )

        return table


# ------------------------------------------------------------------
# Null context manager for baseline (no hooks applied)
# ------------------------------------------------------------------

from contextlib import contextmanager


@contextmanager
def _null_context(model: nn.Module):
    """Yield model unchanged — used for the unpruned baseline."""
    yield model
