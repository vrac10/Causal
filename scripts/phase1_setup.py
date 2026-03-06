"""Phase 1: Setup — verify model + dataloaders locally before Modal run.

Run with: python scripts/phase1_setup.py --ffpp-root /path/to/ffpp
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from circuit_pruning.utils import set_global_seed, get_logger
from circuit_pruning.models.checkpoint_loader import CheckpointLoader
from circuit_pruning.data.ffpp_loader import get_ffpp_dataloader

logger = get_logger("phase1_setup")


def main():
    parser = argparse.ArgumentParser(description="Phase 1: Model + Data Setup Verification")
    parser.add_argument("--ffpp-root", type=str, default="/data/ffpp")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    loader = CheckpointLoader(num_classes=2)
    model = loader.load_timm_vit(checkpoint_path=args.checkpoint)
    model.to(device)
    logger.info("Model loaded.")

    if Path(args.ffpp_root).exists():
        dataloader = get_ffpp_dataloader(
            root_dir=args.ffpp_root, split="test", subset_size=20, batch_size=10
        )
        auc = loader.verify_baseline_auc(model, dataloader, expected_min_auc=0.93, device=device)
        logger.info(f"Baseline AUC: {auc:.4f}")
    else:
        logger.warning(f"FF++ root not found at {args.ffpp_root}. Skipping AUC check.")

    logger.info("Phase 1 setup complete.")


if __name__ == "__main__":
    main()
