"""ArtifactCircuitPruner — high-level pruning interface with context-managed configs.

IMPORTANT: This class NEVER modifies model parameters. All interventions are
hook-based and fully reversible. There is no training loop anywhere in this file.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Generator, List, Optional, Tuple

import numpy as np
import torch.nn as nn

from .ablation_configs import AblationConfig, ConfigRegistry, build_standard_configs
from .hook_manager import HookManager
from circuit_pruning.utils import get_logger

logger = get_logger(__name__)


class ArtifactCircuitPruner:
    """Context-managed ablation of artifact attention heads.

    Usage:
        pruner = ArtifactCircuitPruner(model, artifact_heads, forensic_heads)
        with pruner.get_pruned_model("full_surgical") as pruned_model:
            output = pruned_model(x)  # artifact heads zeroed
        output_clean = model(x)       # fully restored
    """

    def __init__(
        self,
        model: nn.Module,
        artifact_heads: List[Dict],
        forensic_heads: List[Dict],
        importance_matrix: Optional[np.ndarray] = None,
        random_control_seed: int = 42,
    ) -> None:
        self.model = model
        self.artifact_heads = artifact_heads
        self.forensic_heads = forensic_heads
        self.importance_matrix = importance_matrix

        self._configs: Dict[str, AblationConfig] = {}
        self._build_all_configs(random_control_seed)

    # ------------------------------------------------------------------
    # Config construction
    # ------------------------------------------------------------------

    def _build_all_configs(self, seed: int) -> None:
        configs = build_standard_configs(
            artifact_heads=self.artifact_heads,
            forensic_heads=self.forensic_heads,
            importance_matrix=self.importance_matrix,
            random_control_seed=seed,
        )
        self._configs = {c.name: c for c in configs}
        logger.info(f"Pruner ready with {len(self._configs)} ablation configurations.")

    def build_all_configs(self) -> Dict[str, List[Tuple[int, int]]]:
        """Return dict mapping config_name -> head_list."""
        return {name: cfg.head_list for name, cfg in self._configs.items()}

    def get_config_summary(self) -> Dict:
        return {
            name: {
                "n_heads": len(cfg.head_list),
                "is_control": cfg.is_control,
                "description": cfg.description,
            }
            for name, cfg in self._configs.items()
        }

    # ------------------------------------------------------------------
    # Context-managed pruning
    # ------------------------------------------------------------------

    @contextmanager
    def get_pruned_model(self, config_name: str) -> Generator[nn.Module, None, None]:
        """Context manager that yields model with specified ablation config active.

        Hooks are always removed on exit, even if an exception occurs.
        """
        if config_name not in self._configs:
            available = list(self._configs.keys())
            raise ValueError(f"Unknown config '{config_name}'. Available: {available}")

        config = self._configs[config_name]
        head_list = config.head_list

        logger.info(f"Activating ablation config '{config_name}' ({len(head_list)} heads)")

        with HookManager(self.model) as hm:
            hm.register_multiple(head_list)
            yield self.model

        logger.info(f"Config '{config_name}' removed — model fully restored.")

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_configs(self, path: str) -> None:
        ConfigRegistry.save_all(list(self._configs.values()), path)

    @classmethod
    def load_configs(cls, path: str) -> List[AblationConfig]:
        return ConfigRegistry.load(path)

    # ------------------------------------------------------------------
    # Hook verification
    # ------------------------------------------------------------------

    def verify_hooks(self, sample_input) -> Dict:
        """Run the full hook verification test for all non-trivial configs."""
        results = {}
        for name, config in self._configs.items():
            if not config.head_list:
                results[name] = {"skipped": True, "reason": "empty head list"}
                continue
            hm = HookManager(self.model)
            verification = hm.verify_hooks(sample_input, config.head_list)
            results[name] = verification
            status = "PASS" if verification["output_changed"] and verification["output_restored"] else "FAIL"
            logger.info(
                f"  [{status}] {name}: changed={verification['output_changed']}, "
                f"restored={verification['output_restored']}"
            )
        return results
