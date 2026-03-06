"""Phase 5: Evaluation — local development version."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from circuit_pruning.utils import set_global_seed, get_logger, load_json
from circuit_pruning.models.checkpoint_loader import CheckpointLoader
from circuit_pruning.pruning.pruner import ArtifactCircuitPruner
from circuit_pruning.evaluation.evaluator import Evaluator
from circuit_pruning.evaluation.results_logger import ResultsLogger
from circuit_pruning.data.ffpp_loader import get_ffpp_dataloader

logger = get_logger("phase5_evaluation")


def main():
    parser = argparse.ArgumentParser(description="Phase 5: Full Evaluation")
    parser.add_argument("--ffpp-root", type=str, default="/data/ffpp")
    parser.add_argument("--celebdf-root", type=str, default="/data/celebdf")
    parser.add_argument("--dfdc-root", type=str, default="/data/dfdc")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--importance-matrix", type=str, default="outputs/importance_matrices/importance_matrix.npy")
    parser.add_argument("--artifact-heads", type=str, default="outputs/circuit_taxonomy/artifact_heads.json")
    parser.add_argument("--forensic-heads", type=str, default="outputs/circuit_taxonomy/forensic_heads.json")
    parser.add_argument("--output-dir", type=str, default="outputs")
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

    dataloaders = {}
    for name, root in [("ffpp", args.ffpp_root), ("celebdf", args.celebdf_root), ("dfdc", args.dfdc_root)]:
        if Path(root).exists():
            from circuit_pruning.data import get_ffpp_dataloader, get_celebdf_dataloader, get_dfdc_dataloader
            if name == "ffpp":
                dataloaders[name] = get_ffpp_dataloader(root, split="test", subset_size=500, batch_size=32)
            elif name == "celebdf":
                dataloaders[name] = get_celebdf_dataloader(root, subset_size=500, batch_size=32)
            elif name == "dfdc":
                dataloaders[name] = get_dfdc_dataloader(root, subset_size=500, batch_size=32)

    evaluator = Evaluator(device=device)
    results = evaluator.evaluate_all(model=model, pruner=pruner, dataloaders_dict=dataloaders)

    rl = ResultsLogger(output_dir=args.output_dir)
    rl.log_all(results)
    logger.info("Phase 5 complete.")


if __name__ == "__main__":
    main()
