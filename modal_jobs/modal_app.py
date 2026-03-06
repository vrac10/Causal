"""Modal.com GPU job definitions — the PRIMARY execution environment for this project.

Every heavy computation runs here as a Modal @app.function. The local machine
is only used to trigger jobs via `modal run modal_jobs/modal_app.py`.

Run order:
  1. (One-time) modal run modal_jobs/modal_app.py::upload_datasets
  2. modal run modal_jobs/modal_app.py::verify_setup
  3. modal run --detach modal_jobs/modal_app.py  (full pipeline)

GPU naming in Modal: 'T4', 'a10g', 'a100-40gb' (lowercase for A10G/A100).
"""
import modal

# ------------------------------------------------------------------
# Shared Modal Image — installed once, cached for all functions
# opencv-python-headless required (Modal containers have no display)
# ------------------------------------------------------------------
image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch==2.1.0",
        "torchvision==0.16.0",
        "timm==0.9.12",
        "transformers==4.36.0",
        "numpy==1.26.0",
        "scikit-learn==1.3.2",
        "Pillow==10.1.0",
        "opencv-python-headless==4.8.1.78",
        "wandb==0.16.0",
        "matplotlib==3.8.2",
        "seaborn==0.13.0",
        "einops==0.7.0",
        "scipy==1.11.4",
        "pandas==2.1.4",
        "rich==13.7.0",
        "pyyaml==6.0.1",
        "tqdm==4.66.1",
    )
    .add_local_python_source("circuit_pruning")
)

# ------------------------------------------------------------------
# Volumes — all state persists here across function invocations
# ------------------------------------------------------------------

# Output artifacts: importance matrices, taxonomy, eval results, figures
vol = modal.Volume.from_name("circuit-pruning-outputs", create_if_missing=True)

# Datasets: FF++, Celeb-DF, DFDC — uploaded once, mounted read-only
data_vol = modal.Volume.from_name("deepfake-datasets", create_if_missing=True)

# ------------------------------------------------------------------
# App definition
# ------------------------------------------------------------------
app = modal.App("circuit-pruning")

# Secret group containing WANDB_API_KEY and HF_TOKEN
# Create at: https://modal.com/secrets → "circuit-pruning-secrets"
_secrets = [modal.Secret.from_name("circuit-pruning-secrets")]

# ------------------------------------------------------------------
# Phase 1: verify_setup — smoke test (T4, ~30 min)
# ------------------------------------------------------------------


@app.function(
    image=image,
    gpu="T4",
    volumes={"/outputs": vol, "/data": data_vol},
    secrets=_secrets,
    timeout=1800,
)
def verify_setup():
    """Load ViT-B/16, run inference on 10 FF++ samples, verify AUC > 0.93."""
    import os
    import json
    from pathlib import Path

    import torch
    from circuit_pruning.utils import set_global_seed, get_logger
    from circuit_pruning.models.checkpoint_loader import CheckpointLoader
    from circuit_pruning.data.ffpp_loader import get_ffpp_dataloader

    logger = get_logger("verify_setup")
    set_global_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    # Load model — attempt HuggingFace via HF_TOKEN, fallback to timm pretrained
    loader = CheckpointLoader(num_classes=2)
    ckpt_path = "/outputs/checkpoints/vit_ffpp.pth"
    Path("/outputs/checkpoints").mkdir(parents=True, exist_ok=True)

    downloaded = loader.download_from_deepfakebench(save_path=ckpt_path)
    model = loader.load_timm_vit(checkpoint_path=downloaded if downloaded else None)
    model.to(device)

    # Print layer names for hook targeting
    logger.info("Layer structure (first 3 blocks):")
    for name, _ in list(model.named_modules())[:40]:
        if "blocks" in name and name.count(".") <= 2:
            logger.info(f"  {name}")

    # Quick AUC check on 10 samples from FF++ if data volume is mounted
    ffpp_root = "/data/ffpp"
    results = {"device": device, "checkpoint_loaded": True}

    if Path(ffpp_root).exists():
        try:
            dataloader = get_ffpp_dataloader(
                root_dir=ffpp_root, split="test", subset_size=20, batch_size=10
            )
            auc = loader.verify_baseline_auc(model, dataloader, expected_min_auc=0.93, device=device)
            results["baseline_auc"] = auc
            results["auc_verified"] = auc >= 0.93
            logger.info(f"Baseline AUC on FF++ micro-sample: {auc:.4f}")
        except Exception as exc:
            logger.warning(f"FF++ data not available or AUC check failed: {exc}")
            results["auc_verified"] = False
    else:
        logger.warning("FF++ dataset not found at /data/ffpp — skipping AUC verification.")
        results["auc_verified"] = False

    # Save verification results
    out_path = "/outputs/checkpoint_verification.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    vol.commit()
    logger.info(f"Verification results saved to {out_path}")
    return results


# ------------------------------------------------------------------
# Phase 2: run_patching — activation patching (A100-40GB, ~4 hours)
# ------------------------------------------------------------------


@app.function(
    image=image,
    gpu="a100-40gb",
    volumes={"/outputs": vol, "/data": data_vol},
    secrets=_secrets,
    timeout=18000,  # 5 hours buffer for a ~4 hour job
)
def run_patching():
    """Run full dataset activation patching and logit lens analysis."""
    import os
    import wandb
    from pathlib import Path

    import torch
    import numpy as np
    from circuit_pruning.utils import set_global_seed, get_logger, save_json
    from circuit_pruning.models.checkpoint_loader import CheckpointLoader
    from circuit_pruning.data.ffpp_loader import get_ffpp_dataloader
    from circuit_pruning.patching.patching_engine import PatchingEngine
    from circuit_pruning.patching.logit_lens import LogitLens
    from circuit_pruning.patching.importance_matrix import ImportanceMatrix

    logger = get_logger("run_patching")
    set_global_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # wandb.init must be called inside Modal function body — never at module level
    wandb.init(
        project=os.environ.get("WANDB_PROJECT", "circuit-guided-pruning"),
        name="phase2_patching",
        mode="online" if os.environ.get("WANDB_API_KEY") else "disabled",
    )

    # Load model
    loader = CheckpointLoader(num_classes=2)
    model = loader.load_timm_vit(checkpoint_path="/outputs/checkpoints/vit_ffpp.pth")
    model.to(device)

    # Load dataloader
    dataloader = get_ffpp_dataloader(
        root_dir="/data/ffpp", split="test", subset_size=1200, batch_size=16
    )

    # --- Activation patching ---
    logger.info("Starting activation patching (500 pairs)...")
    engine = PatchingEngine(model=model, device=device)
    importance_arr = engine.run_full_dataset_patching(
        dataloader=dataloader,
        num_pairs=500,
        progress_callback=lambda n: wandb.log({"pairs_completed": n}),
    )

    im = ImportanceMatrix(importance_arr)
    out_dir = Path("/outputs/importance_matrices")
    out_dir.mkdir(parents=True, exist_ok=True)
    im.save(out_dir / "importance_matrix.npy")
    logger.info(im.summary())

    top20 = im.get_top_k_heads(20)
    im.save_top_heads_json(out_dir / "top_20_heads.json", k=20)
    im.plot_heatmap(save_path="/outputs/figures/importance_heatmap.png")

    fraction = im.total_importance_fraction(20)
    logger.info(f"Top-20 heads account for {fraction * 100:.1f}% of importance.")
    wandb.log({"top20_importance_fraction": fraction})

    # --- Logit Lens ---
    logger.info("Running logit lens analysis...")
    lens = LogitLens(model=model, device=device)
    lens_results = lens.analyze_batch(dataloader, n_samples=50)
    save_json(lens_results, "/outputs/importance_matrices/logit_lens_results.json")
    lens.plot_curve(lens_results, save_path="/outputs/figures/logit_lens_curve.png")
    logger.info(f"Decision layer identified: {lens_results['decision_layer']}")
    wandb.log({"decision_layer": lens_results["decision_layer"]})

    vol.commit()
    wandb.finish()
    logger.info("Phase 2 complete — artifacts committed to volume.")
    return {"decision_layer": lens_results["decision_layer"], "top20_fraction": fraction}


# ------------------------------------------------------------------
# Phase 3: run_taxonomy — circuit classification (A10G, ~2 hours)
# ------------------------------------------------------------------


@app.function(
    image=image,
    gpu="a10g",
    volumes={"/outputs": vol, "/data": data_vol},
    secrets=_secrets,
    timeout=7200,
)
def run_taxonomy():
    """Generate stimulus sets, classify top-20 heads, visualize attention maps."""
    import json
    from pathlib import Path

    import torch
    from circuit_pruning.utils import set_global_seed, get_logger, load_json
    from circuit_pruning.models.checkpoint_loader import CheckpointLoader
    from circuit_pruning.data.stimulus_loader import StimulusImageLoader
    from circuit_pruning.taxonomy.stimulus_sets import StimulusSetGenerator
    from circuit_pruning.taxonomy.head_classifier import HeadClassifier
    from circuit_pruning.taxonomy.attention_visualizer import AttentionVisualizer

    logger = get_logger("run_taxonomy")
    set_global_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = CheckpointLoader(num_classes=2).load_timm_vit(
        checkpoint_path="/outputs/checkpoints/vit_ffpp.pth"
    )
    model.to(device)

    # Load top-20 heads from Phase 2
    top20_data = load_json("/outputs/importance_matrices/top_20_heads.json")
    top20_heads = [(d["layer"], d["head"], d["score"]) for d in top20_data]
    logger.info(f"Loaded {len(top20_heads)} top heads from Phase 2.")

    # Load stimulus images
    loader = StimulusImageLoader(ffpp_root="/data/ffpp", n_images=100)
    images = loader.get_images()
    bg_pool = loader.get_background_pool(50)
    logger.info(f"Loaded {len(images)} stimulus images.")

    # Generate stimulus sets
    gen = StimulusSetGenerator()
    stimulus_sets = gen.generate_all_sets(images, background_pool=bg_pool)

    # Classify heads
    classifier = HeadClassifier(model=model, device=device)
    classifications = classifier.classify_all_top_heads(
        top_k_heads=top20_heads, stimulus_sets=stimulus_sets
    )

    taxonomy_dir = Path("/outputs/circuit_taxonomy")
    classifier.save_taxonomy(classifications, taxonomy_dir)

    # Attention visualization
    import torch
    from circuit_pruning.data.transforms import get_eval_transform
    transform = get_eval_transform()
    image_tensors = [transform(img) for img in images[:5]]

    visualizer = AttentionVisualizer(model=model, device=device)
    visualizer.batch_visualize_top_heads(
        images=image_tensors,
        top_k_heads=top20_heads,
        output_dir="/outputs/attention_maps",
        max_images=3,
    )

    vol.commit()
    logger.info("Phase 3 complete — taxonomy and attention maps saved.")

    artifact_count = sum(1 for c in classifications if c.label == "ARTIFACT")
    forensic_count = sum(1 for c in classifications if c.label == "FORENSIC")
    return {"artifact_heads": artifact_count, "forensic_heads": forensic_count}


# ------------------------------------------------------------------
# Phase 4+5: run_pruning_eval — pruning + full evaluation (A10G, ~3 hours)
# ------------------------------------------------------------------


@app.function(
    image=image,
    gpu="a10g",
    volumes={"/outputs": vol, "/data": data_vol},
    secrets=_secrets,
    timeout=10800,
)
def run_pruning_eval():
    """Build ablation configs, evaluate all configs × all datasets, log results."""
    import os
    import wandb
    import numpy as np
    from pathlib import Path

    import torch
    from circuit_pruning.utils import set_global_seed, get_logger, load_json
    from circuit_pruning.models.checkpoint_loader import CheckpointLoader
    from circuit_pruning.patching.importance_matrix import ImportanceMatrix
    from circuit_pruning.pruning.pruner import ArtifactCircuitPruner
    from circuit_pruning.pruning.ablation_configs import build_standard_configs, ConfigRegistry
    from circuit_pruning.evaluation.evaluator import Evaluator
    from circuit_pruning.evaluation.results_logger import ResultsLogger
    from circuit_pruning.data.ffpp_loader import get_ffpp_dataloader
    from circuit_pruning.data.celebdf_loader import get_celebdf_dataloader
    from circuit_pruning.data.dfdc_loader import get_dfdc_dataloader

    logger = get_logger("run_pruning_eval")
    set_global_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    wandb.init(
        project=os.environ.get("WANDB_PROJECT", "circuit-guided-pruning"),
        name="phase4_5_pruning_eval",
        mode="online" if os.environ.get("WANDB_API_KEY") else "disabled",
    )

    model = CheckpointLoader(num_classes=2).load_timm_vit(
        checkpoint_path="/outputs/checkpoints/vit_ffpp.pth"
    )
    model.to(device)

    # Load Phase 2 + Phase 3 artifacts
    importance_arr = np.load("/outputs/importance_matrices/importance_matrix.npy")
    im = ImportanceMatrix(importance_arr)

    artifact_heads = load_json("/outputs/circuit_taxonomy/artifact_heads.json")
    forensic_heads = load_json("/outputs/circuit_taxonomy/forensic_heads.json")
    logger.info(f"Artifact heads: {len(artifact_heads)}, Forensic heads: {len(forensic_heads)}")

    # Build pruner
    pruner = ArtifactCircuitPruner(
        model=model,
        artifact_heads=artifact_heads,
        forensic_heads=forensic_heads,
        importance_matrix=importance_arr,
    )

    # Verify hooks before evaluation
    logger.info("Running hook verification...")
    sample_x = torch.randn(1, 3, 224, 224).to(device)
    verification = pruner.verify_hooks(sample_x)
    for cfg_name, v in verification.items():
        if not v.get("skipped"):
            assert v["output_changed"], f"Hook verification FAILED for {cfg_name}: no output change"
            assert v["output_restored"], f"Hook verification FAILED for {cfg_name}: not restored"
    logger.info("Hook verification passed.")

    # Save configs
    pruner.save_configs("/outputs/pruned_models/ablation_configs.json")

    # Build dataloaders
    dataloaders = {}
    if Path("/data/ffpp").exists():
        dataloaders["ffpp"] = get_ffpp_dataloader(
            root_dir="/data/ffpp", split="test", subset_size=1000, batch_size=32
        )
    if Path("/data/celebdf").exists():
        dataloaders["celebdf"] = get_celebdf_dataloader(
            root_dir="/data/celebdf", subset_size=1000, batch_size=32
        )
    if Path("/data/dfdc").exists():
        dataloaders["dfdc"] = get_dfdc_dataloader(
            root_dir="/data/dfdc", subset_size=1000, batch_size=32
        )

    if not dataloaders:
        raise RuntimeError("No datasets found in /data/. Run upload_datasets first.")

    # Evaluate all configs across all datasets
    evaluator = Evaluator(device=device, batch_size=32)
    results_table = evaluator.evaluate_all(model=model, pruner=pruner, dataloaders_dict=dataloaders)

    # Log and save everything
    results_logger = ResultsLogger(output_dir="/outputs")
    results_logger.log_all(results_table, run_name="pruning_eval")

    vol.commit()
    wandb.finish()
    logger.info("Phase 4+5 complete — all results committed.")

    summary = results_table.summary_dict()
    return summary


# ------------------------------------------------------------------
# Full pipeline — local entrypoint
# ------------------------------------------------------------------


@app.local_entrypoint()
def run_full_pipeline():
    """Trigger the complete pipeline sequentially from your local terminal.

    Usage: modal run --detach modal_jobs/modal_app.py
    """
    print("\n" + "="*60)
    print("Circuit-Guided Surgical Pruning — Full Pipeline")
    print("="*60 + "\n")

    try:
        print("[Phase 1] Verifying setup (T4, ~30 min)...")
        result = verify_setup.remote()
        print(f"  Setup verified: {result}")

        print("\n[Phase 2] Activation patching (A100-40GB, ~4 hours)...")
        result = run_patching.remote()
        print(f"  Patching complete: {result}")

        print("\n[Phase 3] Circuit taxonomy (A10G, ~2 hours)...")
        result = run_taxonomy.remote()
        print(f"  Taxonomy: {result}")

        print("\n[Phase 4+5] Pruning evaluation (A10G, ~3 hours)...")
        result = run_pruning_eval.remote()
        print(f"  Evaluation complete.")

        print("\n" + "="*60)
        print("Pipeline COMPLETE. Check outputs/ volume for all artifacts.")
        print("="*60 + "\n")

    except Exception as exc:
        print(f"\n[FAILED] Pipeline error: {exc}")
        import traceback
        traceback.print_exc()
        raise


# ------------------------------------------------------------------
# Dataset download — delegate to modal_dataset_downloader.py
# ------------------------------------------------------------------
# Datasets are downloaded directly into the Modal Volume from their
# official sources (FF++ server, Google Drive, Kaggle) — no local
# upload needed. Run:
#
#   modal run modal_jobs/modal_dataset_downloader.py::download_all \
#     --ffpp-password YOUR_PASSWORD
#
# See modal_jobs/modal_dataset_downloader.py for full options.


# ------------------------------------------------------------------
# Local smoke test — runs on CPU with 10 samples, writes to ./outputs_local/
# python modal_jobs/modal_app.py
# ------------------------------------------------------------------

if __name__ == "__main__":
    import os
    import sys
    import torch

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    print("Running local smoke test (CPU, 10 samples)...")

    from circuit_pruning.utils import set_global_seed, get_logger
    from circuit_pruning.models.checkpoint_loader import CheckpointLoader
    from circuit_pruning.patching.activation_cache import ActivationCache
    from circuit_pruning.patching.patching_engine import PatchingEngine
    from circuit_pruning.patching.importance_matrix import ImportanceMatrix
    from circuit_pruning.pruning.hook_manager import HookManager

    logger = get_logger("smoke_test")
    set_global_seed(42)
    os.makedirs("outputs_local/figures", exist_ok=True)

    # Load model (ImageNet weights for local test)
    import timm
    model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=2)
    model.eval()

    x_real = torch.randn(1, 3, 224, 224)
    x_fake = torch.randn(1, 3, 224, 224)

    # Test activation cache
    with ActivationCache(model) as cache:
        cache.capture(x_real)
    assert len(cache.head_outputs) == 12, "Cache missing layers"
    logger.info("[PASS] ActivationCache captures all 12 layers")

    # Test patching engine
    engine = PatchingEngine(model, device="cpu")
    mat = engine.run_patching_experiment(x_real, x_fake)
    assert mat.shape == (12, 12), f"Bad matrix shape: {mat.shape}"
    logger.info(f"[PASS] PatchingEngine returns (12,12) matrix. Range: [{mat.min():.4f}, {mat.max():.4f}]")

    # Test ImportanceMatrix
    im = ImportanceMatrix(mat)
    im.normalize()
    top5 = im.get_top_k_heads(5)
    im.plot_heatmap(save_path="outputs_local/figures/importance_heatmap.png")
    logger.info(f"[PASS] ImportanceMatrix. Top-5 heads: {top5}")

    # Test HookManager
    hm = HookManager(model)
    result = hm.verify_hooks(x_fake, [(0, 0), (5, 3)])
    assert result["output_changed"], "Hook had no effect"
    assert result["output_restored"], "Hook not removed cleanly"
    logger.info(f"[PASS] HookManager verification: {result}")

    print("\nLocal smoke test PASSED. Ready for modal run.")
