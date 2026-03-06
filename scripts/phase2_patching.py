"""Phase 2: Activation Patching — local development version (CPU/small scale).

For full-scale run use: modal run --detach modal_jobs/modal_app.py::run_patching
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from circuit_pruning.utils import set_global_seed, get_logger
from circuit_pruning.models.checkpoint_loader import CheckpointLoader
from circuit_pruning.data.ffpp_loader import get_ffpp_dataloader
from circuit_pruning.patching.patching_engine import PatchingEngine
from circuit_pruning.patching.logit_lens import LogitLens
from circuit_pruning.patching.importance_matrix import ImportanceMatrix
from circuit_pruning.utils import save_json

logger = get_logger("phase2_patching")


def main():
    parser = argparse.ArgumentParser(description="Phase 2: Activation Patching")
    parser.add_argument("--ffpp-root", type=str, default="/data/ffpp")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--num-pairs", type=int, default=10, help="Use small value for local dev")
    parser.add_argument("--output-dir", type=str, default="outputs/importance_matrices")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = CheckpointLoader(num_classes=2).load_timm_vit(checkpoint_path=args.checkpoint)
    model.to(device)

    dataloader = get_ffpp_dataloader(
        root_dir=args.ffpp_root, split="test", subset_size=args.num_pairs * 4, batch_size=8
    )

    engine = PatchingEngine(model=model, device=device)
    matrix = engine.run_full_dataset_patching(dataloader, num_pairs=args.num_pairs)

    im = ImportanceMatrix(matrix)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    im.save(out_dir / "importance_matrix.npy")
    im.plot_heatmap(save_path=out_dir.parent / "figures" / "importance_heatmap.png")
    im.save_top_heads_json(out_dir / "top_20_heads.json", k=20)

    logger.info(im.summary())

    lens = LogitLens(model=model, device=device)
    lens_results = lens.analyze_batch(dataloader, n_samples=5)
    save_json(lens_results, out_dir / "logit_lens_results.json")
    lens.plot_curve(lens_results, save_path=out_dir.parent / "figures" / "logit_lens_curve.png")

    logger.info("Phase 2 complete.")


if __name__ == "__main__":
    main()
