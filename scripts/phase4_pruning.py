"""Phase 4: Surgical Pruning — build configs and verify hooks locally."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
from circuit_pruning.utils import set_global_seed, get_logger, load_json, save_json
from circuit_pruning.models.checkpoint_loader import CheckpointLoader
from circuit_pruning.patching.importance_matrix import ImportanceMatrix
from circuit_pruning.pruning.pruner import ArtifactCircuitPruner

logger = get_logger("phase4_pruning")


def main():
    parser = argparse.ArgumentParser(description="Phase 4: Pruning Config + Hook Verification")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--importance-matrix", type=str, default="outputs/importance_matrices/importance_matrix.npy")
    parser.add_argument("--artifact-heads", type=str, default="outputs/circuit_taxonomy/artifact_heads.json")
    parser.add_argument("--forensic-heads", type=str, default="outputs/circuit_taxonomy/forensic_heads.json")
    parser.add_argument("--output-dir", type=str, default="outputs/pruned_models")
    args = parser.parse_args()

    set_global_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = CheckpointLoader(num_classes=2).load_timm_vit(checkpoint_path=args.checkpoint)
    model.to(device)

    importance_arr = np.load(args.importance_matrix)
    artifact_heads = load_json(args.artifact_heads)
    forensic_heads = load_json(args.forensic_heads)

    pruner = ArtifactCircuitPruner(
        model=model,
        artifact_heads=artifact_heads,
        forensic_heads=forensic_heads,
        importance_matrix=importance_arr,
    )

    logger.info("Config summary:")
    for name, info in pruner.get_config_summary().items():
        logger.info(f"  {name}: {info}")

    # Hook verification
    sample_x = torch.randn(1, 3, 224, 224).to(device)
    verification = pruner.verify_hooks(sample_x)
    save_json(verification, Path(args.output_dir) / "hook_verification_results.json")

    pruner.save_configs(Path(args.output_dir) / "ablation_configs.json")
    logger.info("Phase 4 complete.")


if __name__ == "__main__":
    main()
