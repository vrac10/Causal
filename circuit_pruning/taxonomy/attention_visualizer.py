"""Attention map visualization for circuit taxonomy confirmation.

For each head, we:
  1. Extract the attention weight matrix (shape [num_heads, seq_len, seq_len]).
  2. Select the row corresponding to the CLS token (index 0).
  3. Reshape the 196 patch attention weights to a 14×14 spatial grid.
  4. Overlay as a heatmap on the original image.
  5. Compute face_attention_fraction vs background_attention_fraction.

timm ViT-B/16: 224px input, patch_size=16 → 14×14=196 patches + 1 CLS = 197 tokens.
"""
import matplotlib

matplotlib.use("Agg")

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch import Tensor
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from circuit_pruning.utils import get_logger

logger = get_logger(__name__)

PATCH_GRID = 14  # 224 / 16 = 14 patches per side
NUM_HEADS = 12
CLS_IDX = 0


class AttentionVisualizer:
    """Extract and visualize per-head attention maps from timm ViT-B/16."""

    def __init__(self, model: nn.Module, device: str = "cpu") -> None:
        self.model = model
        self.device = device
        self.model.eval()
        self.model.to(device)

    # ------------------------------------------------------------------
    # Attention weight extraction
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _extract_attention_weights(self, x: Tensor, layer_idx: int) -> Tensor:
        """Return attention weights for layer_idx — shape [batch, num_heads, seq_len, seq_len]."""
        attn_weights: Dict[int, Tensor] = {}
        hooks = []

        def make_hook(idx: int):
            def hook(module: nn.Module, inp, output):
                # timm ViT Attention.forward returns the output tensor; we need to capture
                # the attention weights by hooking into the softmax-ed scores.
                # We add a custom hook on the attn_drop module or capture via attn weights.
                # Since timm doesn't expose attn weights directly in the output, we use
                # a forward hook on the Attention module and re-compute weights from QKV.
                pass
            return hook

        # Approach: use register_forward_hook on attn module and capture its internal state
        # via a monkey-patch approach on the attention module's forward.
        block = self.model.blocks[layer_idx]
        attn_module = block.attn
        original_forward = attn_module.forward

        captured = {}

        def patched_forward(x_in):
            B, N, C = x_in.shape
            qkv = attn_module.qkv(x_in)
            qkv = qkv.reshape(B, N, 3, attn_module.num_heads, C // attn_module.num_heads)
            qkv = qkv.permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            scale = attn_module.scale
            attn = (q @ k.transpose(-2, -1)) * scale
            attn = attn.softmax(dim=-1)
            captured["attn_weights"] = attn.detach().cpu()
            attn = attn_module.attn_drop(attn)
            out = (attn @ v).transpose(1, 2).reshape(B, N, C)
            out = attn_module.proj(out)
            out = attn_module.proj_drop(out)
            return out

        attn_module.forward = patched_forward
        try:
            self.model(x.to(self.device))
        finally:
            attn_module.forward = original_forward

        return captured.get("attn_weights", torch.zeros(1, NUM_HEADS, 197, 197))

    # ------------------------------------------------------------------
    # Spatial attention fraction
    # ------------------------------------------------------------------

    def compute_spatial_attention_fraction(
        self,
        attn_weights: Tensor,
        head_idx: int,
        face_bbox: Optional[Tuple[int, int, int, int]] = None,
        image_size: int = 224,
        patch_size: int = 16,
    ) -> Tuple[float, float]:
        """Compute fraction of CLS attention on face vs background patches.

        face_bbox: (x1, y1, x2, y2) in pixel coordinates.
        Returns (face_fraction, background_fraction).
        """
        # CLS token attention row: [seq_len] (ignoring CLS-to-CLS)
        cls_attn = attn_weights[0, head_idx, CLS_IDX, 1:]  # [196]
        cls_attn = cls_attn / (cls_attn.sum() + 1e-12)
        spatial = cls_attn.reshape(PATCH_GRID, PATCH_GRID).numpy()

        if face_bbox is None:
            margin = int(PATCH_GRID * 0.3)
            face_mask = np.zeros((PATCH_GRID, PATCH_GRID), dtype=bool)
            face_mask[margin:-margin, margin:-margin] = True
        else:
            x1, y1, x2, y2 = [int(c / patch_size) for c in face_bbox]
            face_mask = np.zeros((PATCH_GRID, PATCH_GRID), dtype=bool)
            face_mask[y1:y2, x1:x2] = True

        face_fraction = float(spatial[face_mask].sum())
        bg_fraction = float(spatial[~face_mask].sum())
        return face_fraction, bg_fraction

    # ------------------------------------------------------------------
    # Single head visualization
    # ------------------------------------------------------------------

    def visualize_head(
        self,
        image: Tensor,
        layer_idx: int,
        head_idx: int,
        save_path: Optional[Union[str, Path]] = None,
        face_bbox: Optional[Tuple[int, int, int, int]] = None,
        original_pil: Optional[Image.Image] = None,
    ) -> Dict:
        """Extract attention map for head, overlay on image, optionally save."""
        x = image.unsqueeze(0) if image.dim() == 3 else image
        attn_weights = self._extract_attention_weights(x, layer_idx)

        face_frac, bg_frac = self.compute_spatial_attention_fraction(
            attn_weights, head_idx, face_bbox
        )

        cls_attn = attn_weights[0, head_idx, CLS_IDX, 1:].reshape(PATCH_GRID, PATCH_GRID).numpy()
        cls_attn = (cls_attn - cls_attn.min()) / (cls_attn.max() - cls_attn.min() + 1e-12)

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))

            if original_pil is not None:
                axes[0].imshow(original_pil)
            else:
                # Denormalize tensor for display
                img_np = image.cpu().permute(1, 2, 0).numpy()
                img_np = img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                img_np = np.clip(img_np, 0, 1)
                axes[0].imshow(img_np)
            axes[0].set_title(f"Original — L{layer_idx} H{head_idx}")
            axes[0].axis("off")

            axes[1].imshow(cls_attn, cmap="hot", interpolation="bilinear")
            axes[1].set_title(
                f"CLS Attention\nFace: {face_frac:.2f} | BG: {bg_frac:.2f}"
            )
            axes[1].axis("off")
            plt.tight_layout()
            fig.savefig(save_path, dpi=120, bbox_inches="tight")
            plt.close(fig)

        return {
            "layer": layer_idx,
            "head": head_idx,
            "face_attention_fraction": face_frac,
            "background_attention_fraction": bg_frac,
            "attention_map": cls_attn,
        }

    # ------------------------------------------------------------------
    # Batch visualization
    # ------------------------------------------------------------------

    def batch_visualize_top_heads(
        self,
        images: List[Tensor],
        top_k_heads: List[Tuple[int, int, float]],
        output_dir: Union[str, Path],
        face_bbox: Optional[Tuple[int, int, int, int]] = None,
        max_images: int = 5,
    ) -> None:
        """Save attention map visualizations for all top-k heads."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        sample_images = images[:max_images]

        for layer_idx, head_idx, score in top_k_heads:
            for img_idx, img in enumerate(sample_images):
                save_path = output_dir / f"head_L{layer_idx:02d}_H{head_idx:02d}_img{img_idx}.png"
                self.visualize_head(
                    image=img,
                    layer_idx=layer_idx,
                    head_idx=head_idx,
                    save_path=save_path,
                    face_bbox=face_bbox,
                )

        logger.info(f"Attention maps saved to {output_dir}")
