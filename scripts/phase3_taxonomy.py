"""Phase 3: Circuit Taxonomy — local development version."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from circuit_pruning.utils import set_global_seed, get_logger, load_json
from circuit_pruning.models.checkpoint_loader import CheckpointLoader
from circuit_pruning.data.stimulus_loader import StimulusImageLoader
from circuit_pruning.data.transforms import get_eval_transform
from circuit_pruning.taxonomy.stimulus_sets import StimulusSetGenerator
from circuit_pruning.taxonomy.head_classifier import HeadClassifier
from circuit_pruning.taxonomy.attention_visualizer import AttentionVisualizer

logger = get_logger("phase3_taxonomy")


def main():
    parser = argparse.ArgumentParser(description="Phase 3: Circuit Taxonomy")
    parser.add_argument("--ffpp-root", type=str, default="/data/ffpp")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--top-heads-json", type=str, default="outputs/importance_matrices/top_20_heads.json")
    parser.add_argument("--output-dir", type=str, default="outputs/circuit_taxonomy")
    parser.add_argument("--n-images", type=int, default=10)
    args = parser.parse_args()

    set_global_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = CheckpointLoader(num_classes=2).load_timm_vit(checkpoint_path=args.checkpoint)
    model.to(device)

    top20_data = load_json(args.top_heads_json)
    top20_heads = [(d["layer"], d["head"], d["score"]) for d in top20_data]

    stimulus_loader = StimulusImageLoader(ffpp_root=args.ffpp_root, n_images=args.n_images)
    images = stimulus_loader.get_images()
    bg_pool = stimulus_loader.get_background_pool(5)

    gen = StimulusSetGenerator()
    stimulus_sets = gen.generate_all_sets(images, background_pool=bg_pool)

    classifier = HeadClassifier(model=model, device=device)
    classifications = classifier.classify_all_top_heads(top_k_heads=top20_heads, stimulus_sets=stimulus_sets)
    classifier.save_taxonomy(classifications, args.output_dir)

    transform = get_eval_transform()
    image_tensors = [transform(img) for img in images[:3]]
    visualizer = AttentionVisualizer(model=model, device=device)
    visualizer.batch_visualize_top_heads(
        images=image_tensors,
        top_k_heads=top20_heads[:5],
        output_dir="outputs/attention_maps",
        max_images=2,
    )

    logger.info("Phase 3 complete.")


if __name__ == "__main__":
    main()
