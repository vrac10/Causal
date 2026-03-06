"""ViT-B/16 checkpoint loading with DeepfakeBench + HuggingFace fallback.

Loading strategy:
  1. If checkpoint_path exists on disk, load it.
  2. Else attempt to download from DeepfakeBench (requires network).
  3. Final fallback: load timm pretrained weights from HuggingFace.
"""
import os
from pathlib import Path
from typing import Optional

import timm
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from circuit_pruning.utils import get_logger

logger = get_logger(__name__)

DEEPFAKEBENCH_CHECKPOINT_URL = (
    "https://huggingface.co/lonelyotter/DeepfakeBench-weights/resolve/main/"
    "vit/ffpp/best_model.pth"
)

TIMM_MODEL_NAME = "vit_base_patch16_224"


class CheckpointLoader:
    """Handles model instantiation and checkpoint resolution."""

    def __init__(self, num_classes: int = 2) -> None:
        self.num_classes = num_classes

    # ------------------------------------------------------------------
    # Model factory
    # ------------------------------------------------------------------

    def _create_base_model(self) -> nn.Module:
        model = timm.create_model(
            TIMM_MODEL_NAME,
            pretrained=False,
            num_classes=self.num_classes,
        )
        return model

    # ------------------------------------------------------------------
    # Checkpoint resolution
    # ------------------------------------------------------------------

    def load_timm_vit(
        self,
        checkpoint_path: Optional[str] = None,
        map_location: str = "cpu",
    ) -> nn.Module:
        """Load ViT-B/16 weights. Falls back to pretrained timm if no checkpoint."""
        model = self._create_base_model()

        if checkpoint_path and Path(checkpoint_path).exists():
            logger.info(f"Loading checkpoint from {checkpoint_path}")
            state = torch.load(checkpoint_path, map_location=map_location)
            state_dict = state.get("model", state.get("state_dict", state))
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            if missing:
                logger.warning(f"Missing keys ({len(missing)}): {missing[:5]} ...")
            if unexpected:
                logger.warning(f"Unexpected keys ({len(unexpected)}): {unexpected[:5]} ...")
        else:
            logger.warning("No valid checkpoint path provided — loading ImageNet pretrained weights from timm.")
            model = timm.create_model(
                TIMM_MODEL_NAME,
                pretrained=True,
                num_classes=self.num_classes,
            )

        model.eval()
        return model

    def download_from_deepfakebench(self, save_path: str) -> str:
        """Download pre-trained FF++ checkpoint from DeepfakeBench HuggingFace mirror."""
        import urllib.request

        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        if save_path.exists():
            logger.info(f"Checkpoint already exists at {save_path}")
            return str(save_path)

        logger.info(f"Downloading DeepfakeBench checkpoint to {save_path} ...")
        hf_token = os.environ.get("HF_TOKEN", "")
        headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}

        req = urllib.request.Request(DEEPFAKEBENCH_CHECKPOINT_URL, headers=headers)
        try:
            with urllib.request.urlopen(req) as resp, open(save_path, "wb") as out_f:
                out_f.write(resp.read())
            logger.info("Download complete.")
        except Exception as exc:
            logger.warning(f"DeepfakeBench download failed ({exc}). Will use timm pretrained fallback.")
            save_path.unlink(missing_ok=True)
            return ""

        return str(save_path)

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    @torch.no_grad()
    def verify_auc(self, model: nn.Module, dataloader: DataLoader, device: str = "cpu") -> float:
        """Compute AUC-ROC on provided dataloader."""
        model.eval()
        model.to(device)
        all_scores, all_labels = [], []

        for batch in dataloader:
            images, labels = batch[0], batch[1]
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=-1)[:, 1]
            all_scores.extend(probs.cpu().tolist())
            all_labels.extend(labels.tolist())

        auc = roc_auc_score(all_labels, all_scores)
        logger.info(f"Baseline AUC: {auc:.4f}")
        return auc

    def verify_baseline_auc(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        expected_min_auc: float = 0.93,
        device: str = "cpu",
    ) -> float:
        auc = self.verify_auc(model, dataloader, device=device)
        if auc < expected_min_auc:
            logger.warning(
                f"AUC {auc:.4f} is below expected minimum {expected_min_auc}. "
                "Model may not be the correct deepfake-trained checkpoint."
            )
        else:
            logger.info(f"AUC {auc:.4f} >= {expected_min_auc} — checkpoint verified.")
        return auc


def load_checkpoint(path: Optional[str] = None, num_classes: int = 2) -> nn.Module:
    """Convenience wrapper — returns an eval-mode ViT-B/16."""
    loader = CheckpointLoader(num_classes=num_classes)
    return loader.load_timm_vit(checkpoint_path=path)
