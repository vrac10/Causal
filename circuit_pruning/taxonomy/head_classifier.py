"""Head classifier — labels each attention head as FORENSIC, ARTIFACT, or MIXED.

Classification logic:
  artifact_score = mean activation magnitude across compression_set,
                   background_swap_set, resolution_set
  forensic_score = mean activation magnitude across blending_boundary_set,
                   lighting_set

  ARTIFACT  : artifact_score > 2.0 * forensic_score
  FORENSIC  : forensic_score > 2.0 * artifact_score
  MIXED     : neither

Activation magnitude = mean |head_output| over all tokens and stimuli.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor
from tqdm import tqdm

from circuit_pruning.patching.activation_cache import ActivationCache, HEAD_DIM
from circuit_pruning.utils import get_logger, save_json

logger = get_logger(__name__)

ARTIFACT_STIMULUS_KEYS = ["compression_set", "background_swap_set", "resolution_set"]
FORENSIC_STIMULUS_KEYS = ["blending_boundary_set", "lighting_set"]

LABEL_ARTIFACT = "ARTIFACT"
LABEL_FORENSIC = "FORENSIC"
LABEL_MIXED = "MIXED"


@dataclass
class HeadClassification:
    layer_idx: int
    head_idx: int
    label: str
    artifact_score: float
    forensic_score: float
    confidence: float
    attention_focus: str = "unknown"  # 'face', 'background', 'mixed', 'unknown'

    def to_dict(self) -> dict:
        return asdict(self)


class HeadClassifier:
    """Classify attention heads based on stimulus-set activation magnitudes."""

    def __init__(
        self,
        model: nn.Module,
        device: str = "cpu",
        artifact_threshold_ratio: float = 2.0,
    ) -> None:
        self.model = model
        self.device = device
        self.threshold = artifact_threshold_ratio
        self.model.eval()
        self.model.to(device)

    # ------------------------------------------------------------------
    # Activation magnitude extraction
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _mean_activation_magnitude(
        self,
        tensors: List[Tensor],
        layer_idx: int,
        head_idx: int,
        max_samples: int = 50,
    ) -> float:
        """Compute mean |head_output| across a list of stimulus tensors."""
        total, count = 0.0, 0
        sample_tensors = tensors[:max_samples]

        for img_tensor in sample_tensors:
            x = img_tensor.unsqueeze(0).to(self.device) if img_tensor.dim() == 3 else img_tensor.to(self.device)
            with ActivationCache(self.model) as cache:
                cache.capture(x)
            head_out = cache.get_head(layer_idx, head_idx)  # [seq_len, head_dim]
            total += head_out.abs().mean().item()
            count += 1

        return total / count if count > 0 else 0.0

    # ------------------------------------------------------------------
    # Single head classification
    # ------------------------------------------------------------------

    def classify_head(
        self,
        layer_idx: int,
        head_idx: int,
        stimulus_sets: Dict[str, List[Tensor]],
    ) -> HeadClassification:
        """Classify a single attention head as ARTIFACT / FORENSIC / MIXED."""
        artifact_scores = []
        for key in ARTIFACT_STIMULUS_KEYS:
            tensors = stimulus_sets.get(key, [])
            if tensors:
                score = self._mean_activation_magnitude(tensors, layer_idx, head_idx)
                artifact_scores.append(score)

        forensic_scores = []
        for key in FORENSIC_STIMULUS_KEYS:
            tensors = stimulus_sets.get(key, [])
            if tensors:
                score = self._mean_activation_magnitude(tensors, layer_idx, head_idx)
                forensic_scores.append(score)

        art_score = float(sum(artifact_scores) / len(artifact_scores)) if artifact_scores else 0.0
        for_score = float(sum(forensic_scores) / len(forensic_scores)) if forensic_scores else 0.0

        total = art_score + for_score
        if total < 1e-12:
            label = LABEL_MIXED
            confidence = 0.0
        elif art_score > self.threshold * for_score:
            label = LABEL_ARTIFACT
            confidence = min(1.0, art_score / (for_score + 1e-12) / self.threshold)
        elif for_score > self.threshold * art_score:
            label = LABEL_FORENSIC
            confidence = min(1.0, for_score / (art_score + 1e-12) / self.threshold)
        else:
            label = LABEL_MIXED
            ratio = max(art_score, for_score) / (min(art_score, for_score) + 1e-12)
            confidence = 1.0 - (ratio / self.threshold)

        return HeadClassification(
            layer_idx=layer_idx,
            head_idx=head_idx,
            label=label,
            artifact_score=round(art_score, 6),
            forensic_score=round(for_score, 6),
            confidence=round(float(confidence), 4),
        )

    # ------------------------------------------------------------------
    # Batch classification
    # ------------------------------------------------------------------

    def classify_all_top_heads(
        self,
        top_k_heads: List[Tuple[int, int, float]],
        stimulus_sets: Dict[str, List[Tensor]],
    ) -> List[HeadClassification]:
        """Classify all heads in top_k_heads list."""
        results = []
        for layer_idx, head_idx, importance_score in tqdm(top_k_heads, desc="Classifying heads"):
            classification = self.classify_head(layer_idx, head_idx, stimulus_sets)
            logger.info(
                f"  Layer {layer_idx:2d} Head {head_idx:2d}: {classification.label}"
                f" (art={classification.artifact_score:.4f}, for={classification.forensic_score:.4f},"
                f" conf={classification.confidence:.3f})"
            )
            results.append(classification)
        return results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    @staticmethod
    def save_taxonomy(
        classifications: List[HeadClassification],
        output_dir: Union[str, Path],
    ) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        all_data = [c.to_dict() for c in classifications]
        save_json(all_data, output_dir / "head_classifications.json")

        artifact_heads = [
            {"layer": c.layer_idx, "head": c.head_idx, "confidence": c.confidence}
            for c in classifications
            if c.label == LABEL_ARTIFACT
        ]
        save_json(artifact_heads, output_dir / "artifact_heads.json")

        forensic_heads = [
            {"layer": c.layer_idx, "head": c.head_idx, "confidence": c.confidence}
            for c in classifications
            if c.label == LABEL_FORENSIC
        ]
        save_json(forensic_heads, output_dir / "forensic_heads.json")

        logger.info(
            f"Taxonomy saved: {len(artifact_heads)} artifact, {len(forensic_heads)} forensic, "
            f"{len(all_data) - len(artifact_heads) - len(forensic_heads)} mixed"
        )

    @staticmethod
    def load_taxonomy(path: Union[str, Path]) -> List[HeadClassification]:
        with open(path, "r") as f:
            import json
            data = json.load(f)
        return [HeadClassification(**d) for d in data]
