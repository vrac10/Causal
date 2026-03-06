"""Loader that yields raw PIL images and face bboxes for stimulus set generation.

This is intentionally lightweight — it returns PIL Images (not tensors) so that
StimulusSetGenerator can apply pixel-level manipulations before tensorization.
"""
import random
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image

from .ffpp_loader import FFPPDataset


class StimulusImageLoader:
    """Load raw PIL images from FF++ real split for stimulus generation."""

    def __init__(
        self,
        ffpp_root: str,
        n_images: int = 100,
        compression: str = "c23",
        seed: int = 42,
    ) -> None:
        self._rng = random.Random(seed)
        dataset = FFPPDataset(
            root_dir=ffpp_root,
            split="test",
            subset_size=n_images * 4,
            compression=compression,
            transform=None,
            seed=seed,
        )
        # Filter to real-only samples
        real_paths = [path for path, lbl, _ in dataset.samples if lbl == 0]
        self._rng.shuffle(real_paths)
        self.image_paths: List[str] = real_paths[:n_images]

    def __len__(self) -> int:
        return len(self.image_paths)

    def get_images(self) -> List[Image.Image]:
        """Return list of PIL images."""
        images = []
        for path in self.image_paths:
            try:
                img = Image.open(path).convert("RGB")
                images.append(img)
            except (OSError, IOError):
                continue
        return images

    def get_background_pool(self, n: int = 50) -> List[Image.Image]:
        """Return a pool of background images for background-swap stimulus."""
        pool_paths = self.image_paths[-n:] if len(self.image_paths) > n else self.image_paths
        images = []
        for path in pool_paths:
            try:
                img = Image.open(path).convert("RGB")
                images.append(img)
            except (OSError, IOError):
                continue
        return images
