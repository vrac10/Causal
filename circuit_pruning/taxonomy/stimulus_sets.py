"""Controlled stimulus set generation for circuit taxonomy.

Each set varies EXACTLY ONE factor from a real face image, allowing us to
test whether a given attention head responds to forensic vs artifact signals.

Stimulus sets:
  1. compression_set  — JPEG re-encoding at different quality levels
  2. background_swap_set — replace background with other images
  3. resolution_set   — downsample/upsample to test low-res artifacts
  4. blending_boundary_set — synthetic blending seam at face boundary
  5. lighting_set     — directional illumination gradient
"""
import io
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from torch import Tensor
from torchvision import transforms

from circuit_pruning.data.transforms import get_eval_transform
from circuit_pruning.utils import get_logger

logger = get_logger(__name__)

_to_tensor = get_eval_transform()
_to_pil = transforms.ToPILImage()


def _pil_to_tensor(img: Image.Image) -> Tensor:
    return _to_tensor(img)


class StimulusSetGenerator:
    """Generate controlled stimulus image sets for head classification."""

    def __init__(
        self,
        quality_levels: List[int] = None,
        resolution_levels: List[int] = None,
        blending_sigmas: List[float] = None,
        seed: int = 42,
    ) -> None:
        self.quality_levels = quality_levels or [10, 20, 40, 60, 80, 95]
        self.resolution_levels = resolution_levels or [56, 112, 224]
        self.blending_sigmas = blending_sigmas or [1, 5, 15]
        self._rng = random.Random(seed)
        self._np_rng = np.random.RandomState(seed)

    # ------------------------------------------------------------------
    # 1. Compression artifact stimulus
    # ------------------------------------------------------------------

    def generate_compression_set(
        self, img: Image.Image, quality_levels: Optional[List[int]] = None
    ) -> List[Tensor]:
        """Re-encode image at different JPEG quality levels to simulate compression artifacts."""
        levels = quality_levels or self.quality_levels
        tensors = []
        for q in levels:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            compressed = Image.open(buf).convert("RGB")
            tensors.append(_pil_to_tensor(compressed))
        return tensors

    # ------------------------------------------------------------------
    # 2. Background swap stimulus
    # ------------------------------------------------------------------

    def generate_background_swap_set(
        self,
        imgs: List[Image.Image],
        background_pool: List[Image.Image],
        face_bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[Tensor]:
        """Replace background (outside face bbox) with backgrounds from other images.

        face_bbox: (x1, y1, x2, y2) in pixel coordinates. If None, use center 40%.
        """
        tensors = []
        for img in imgs:
            w, h = img.size
            if face_bbox is None:
                margin_x, margin_y = int(w * 0.3), int(h * 0.3)
                bbox = (margin_x, margin_y, w - margin_x, h - margin_y)
            else:
                bbox = face_bbox

            bg_img = self._rng.choice(background_pool).resize(img.size, Image.BICUBIC)
            composite = bg_img.copy()
            face_region = img.crop(bbox)
            composite.paste(face_region, bbox)
            tensors.append(_pil_to_tensor(composite))
        return tensors

    # ------------------------------------------------------------------
    # 3. Resolution downgrade/upgrade stimulus
    # ------------------------------------------------------------------

    def generate_resolution_set(
        self,
        img: Image.Image,
        resolution_levels: Optional[List[int]] = None,
    ) -> List[Tensor]:
        """Downsample then upsample back to 224×224 using bicubic interpolation."""
        levels = resolution_levels or self.resolution_levels
        tensors = []
        for res in levels:
            small = img.resize((res, res), Image.BICUBIC)
            restored = small.resize((224, 224), Image.BICUBIC)
            tensors.append(_pil_to_tensor(restored))
        return tensors

    # ------------------------------------------------------------------
    # 4. Blending boundary stimulus
    # ------------------------------------------------------------------

    def generate_blending_set(
        self,
        img: Image.Image,
        sigmas: Optional[List[float]] = None,
        face_bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[Tensor]:
        """Add synthetic blending artifact at face boundary using Gaussian feathering."""
        sigmas = sigmas or self.blending_sigmas
        w, h = img.size
        if face_bbox is None:
            margin_x, margin_y = int(w * 0.3), int(h * 0.3)
            face_bbox = (margin_x, margin_y, w - margin_x, h - margin_y)

        tensors = []
        img_arr = np.array(img, dtype=np.float32)

        for sigma in sigmas:
            # Create a boundary mask — white inside face, black outside
            mask = np.zeros((h, w), dtype=np.float32)
            x1, y1, x2, y2 = face_bbox
            mask[y1:y2, x1:x2] = 1.0

            # Blur the mask with given sigma to create soft feathering
            mask_img = Image.fromarray((mask * 255).astype(np.uint8))
            blurred_mask = mask_img.filter(ImageFilter.GaussianBlur(radius=sigma))
            blend_weights = np.array(blurred_mask, dtype=np.float32) / 255.0

            # Blend original with a slightly shifted version at boundary
            shifted = np.roll(img_arr, shift=2, axis=1)
            blended = img_arr * blend_weights[:, :, None] + shifted * (1 - blend_weights[:, :, None])
            blended = np.clip(blended, 0, 255).astype(np.uint8)
            result_img = Image.fromarray(blended).resize((224, 224), Image.BICUBIC)
            tensors.append(_pil_to_tensor(result_img))

        return tensors

    # ------------------------------------------------------------------
    # 5. Lighting gradient stimulus
    # ------------------------------------------------------------------

    def generate_lighting_set(self, img: Image.Image, n_directions: int = 4) -> List[Tensor]:
        """Apply directional illumination shifts using gradient overlays."""
        w, h = img.size
        img_arr = np.array(img, dtype=np.float32)
        tensors = []

        directions = [(1, 0), (-1, 0), (0, 1), (0, -1)][:n_directions]
        for dx, dy in directions:
            x_grad = np.linspace(0, 1, w) if dx > 0 else np.linspace(1, 0, w)
            y_grad = np.linspace(0, 1, h) if dy > 0 else np.linspace(1, 0, h)
            grad = np.outer(y_grad, x_grad)
            # Boost one side by up to 30% brightness
            lighting = 1.0 + 0.3 * grad[:, :, None]
            lit = np.clip(img_arr * lighting, 0, 255).astype(np.uint8)
            result_img = Image.fromarray(lit).resize((224, 224), Image.BICUBIC)
            tensors.append(_pil_to_tensor(result_img))

        return tensors

    # ------------------------------------------------------------------
    # Master generator
    # ------------------------------------------------------------------

    def generate_all_sets(
        self,
        images: List[Image.Image],
        background_pool: Optional[List[Image.Image]] = None,
        face_bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> Dict[str, List[Tensor]]:
        """Generate all 5 stimulus sets. Returns dict mapping name -> tensor list."""
        bg_pool = background_pool or images
        results: Dict[str, List[Tensor]] = {
            "compression_set": [],
            "background_swap_set": [],
            "resolution_set": [],
            "blending_boundary_set": [],
            "lighting_set": [],
        }

        for img in images:
            results["compression_set"].extend(self.generate_compression_set(img))
            results["resolution_set"].extend(self.generate_resolution_set(img))
            results["blending_boundary_set"].extend(self.generate_blending_set(img, face_bbox=face_bbox))
            results["lighting_set"].extend(self.generate_lighting_set(img))

        results["background_swap_set"].extend(
            self.generate_background_swap_set(images, bg_pool, face_bbox)
        )

        logger.info(
            "Stimulus sets generated: "
            + ", ".join(f"{k}={len(v)}" for k, v in results.items())
        )
        return results
