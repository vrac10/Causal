"""Ablation configuration definitions and registry.

Four canonical configurations:
  1. full_surgical  — all ARTIFACT-labeled heads
  2. top3_only      — top 3 artifact heads by importance score
  3. layer_level    — all heads in every layer containing an artifact head
  4. random_control — random N heads (seed=42) — the negative control
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from circuit_pruning.utils import get_logger, save_json

logger = get_logger(__name__)

NUM_HEADS = 12
NUM_LAYERS = 12


@dataclass
class AblationConfig:
    name: str
    description: str
    head_list: List[Tuple[int, int]]
    rationale: str
    is_control: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["head_list"] = [list(h) for h in self.head_list]
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "AblationConfig":
        data = dict(data)
        data["head_list"] = [tuple(h) for h in data["head_list"]]
        return cls(**data)


class ConfigRegistry:
    """Serialize and restore ablation configurations."""

    @staticmethod
    def save_all(configs: List[AblationConfig], path: Union[str, Path]) -> None:
        data = [c.to_dict() for c in configs]
        save_json(data, path)
        logger.info(f"Saved {len(configs)} ablation configs to {path}")

    @staticmethod
    def load(path: Union[str, Path]) -> List[AblationConfig]:
        with open(path, "r") as f:
            data = json.load(f)
        configs = [AblationConfig.from_dict(d) for d in data]
        logger.info(f"Loaded {len(configs)} ablation configs from {path}")
        return configs


def build_standard_configs(
    artifact_heads: List[Dict],
    forensic_heads: List[Dict],
    importance_matrix: Optional[np.ndarray] = None,
    random_control_seed: int = 42,
) -> List[AblationConfig]:
    """Build the four standard ablation configurations deterministically.

    Args:
        artifact_heads: list of {"layer": int, "head": int, ...}
        forensic_heads: list of {"layer": int, "head": int, ...}
        importance_matrix: [12, 12] numpy array for ordering (optional)
        random_control_seed: seed for random control selection

    Returns:
        List of 4 AblationConfig objects in canonical order.
    """
    artifact_tuples = [(d["layer"], d["head"]) for d in artifact_heads]

    # Sort by importance if matrix provided
    if importance_matrix is not None and len(artifact_tuples) > 0:
        scored = sorted(
            artifact_tuples,
            key=lambda lh: float(importance_matrix[lh[0], lh[1]]),
            reverse=True,
        )
    else:
        scored = artifact_tuples

    # Config 1: full surgical — all artifact heads
    full_surgical = AblationConfig(
        name="full_surgical",
        description="Zero all attention heads classified as ARTIFACT",
        head_list=scored,
        rationale="Primary hypothesis: ablating all artifact heads should improve OOD generalization",
        is_control=False,
    )

    # Config 2: top-3 only
    top3_heads = scored[:3]
    top3_only = AblationConfig(
        name="top3_only",
        description="Zero only the top 3 artifact heads by importance score",
        head_list=top3_heads,
        rationale="Tests whether a minimal targeted intervention is sufficient",
        is_control=False,
    )

    # Config 3: layer-level — all heads in any layer containing an artifact head
    artifact_layers = sorted(set(l for l, _ in artifact_tuples))
    layer_level_heads = [
        (l, h) for l in artifact_layers for h in range(NUM_HEADS)
    ]
    layer_level = AblationConfig(
        name="layer_level",
        description="Zero all heads in every layer containing at least one artifact head",
        head_list=layer_level_heads,
        rationale="Coarse ablation baseline — tests if layer-level is sufficient vs surgical",
        is_control=False,
    )

    # Config 4: random control — N random heads (N = len(artifact_heads))
    n = len(artifact_tuples)
    rng = random.Random(random_control_seed)
    all_heads = [(l, h) for l in range(NUM_LAYERS) for h in range(NUM_HEADS)]
    non_artifact = [lh for lh in all_heads if lh not in set(artifact_tuples)]
    rng.shuffle(non_artifact)
    random_heads = non_artifact[:n]
    random_control = AblationConfig(
        name="random_control",
        description=f"Zero {n} randomly selected heads (seed={random_control_seed}) — negative control",
        head_list=random_heads,
        rationale=(
            "If this improves OOD AUC similarly to surgical pruning, our circuit "
            "discovery adds no value. It should NOT improve significantly."
        ),
        is_control=True,
    )

    configs = [full_surgical, top3_only, layer_level, random_control]
    logger.info(
        f"Configs built: full_surgical ({len(scored)} heads), top3 ({len(top3_heads)}), "
        f"layer_level ({len(layer_level_heads)}), random_control ({len(random_heads)})"
    )
    return configs
