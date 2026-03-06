"""FaceForensics++ dataloader.

Expected directory layout under root_dir:
  root_dir/
    original_sequences/actors/c23/frames/<video_id>/<frame>.png
    manipulated_sequences/<method>/c23/frames/<video_id>/<frame>.png

Supported forgery methods: Deepfakes, Face2Face, FaceSwap, NeuralTextures
Labels: 0 = real, 1 = fake
"""
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .transforms import get_eval_transform, get_train_transform

FORGERY_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
VALID_COMPRESSIONS = {"c23", "c40"}


class FFPPDataset(Dataset):
    """FaceForensics++ dataset with stratified forgery-method sampling."""

    def __init__(
        self,
        root_dir: str,
        split: str = "test",
        subset_size: int = 1000,
        compression: str = "c23",
        transform=None,
        seed: int = 42,
    ) -> None:
        if compression not in VALID_COMPRESSIONS:
            raise ValueError(f"compression must be one of {VALID_COMPRESSIONS}, got {compression}")
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be train/val/test, got {split}")

        self.root = Path(root_dir)
        self.split = split
        self.compression = compression
        self.transform = transform or get_eval_transform()
        self.subset_size = subset_size
        self._rng = random.Random(seed)

        self.samples: List[Tuple[str, int, dict]] = []
        self._build_sample_list(subset_size)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _frame_dir(self, is_real: bool, method: Optional[str] = None) -> Path:
        if is_real:
            return self.root / "original_sequences" / "actors" / self.compression / "frames"
        return self.root / "manipulated_sequences" / method / self.compression / "frames"

    def _gather_frames(self, frames_root: Path, label: int, method: str) -> List[Tuple[str, int, dict]]:
        items = []
        if not frames_root.exists():
            return items
        for video_dir in sorted(frames_root.iterdir()):
            if not video_dir.is_dir():
                continue
            for frame in sorted(video_dir.glob("*.png")):
                items.append(
                    (
                        str(frame),
                        label,
                        {"method": method, "video_id": video_dir.name, "compression": self.compression},
                    )
                )
        return items

    def _build_sample_list(self, subset_size: int) -> None:
        half = subset_size // 2

        real_frames = self._gather_frames(self._frame_dir(is_real=True), label=0, method="real")
        self._rng.shuffle(real_frames)
        self.samples.extend(real_frames[:half])

        per_method = max(1, half // len(FORGERY_METHODS))
        for method in FORGERY_METHODS:
            fake_frames = self._gather_frames(
                self._frame_dir(is_real=False, method=method), label=1, method=method
            )
            self._rng.shuffle(fake_frames)
            self.samples.extend(fake_frames[:per_method])

        self._rng.shuffle(self.samples)

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Tensor, int, dict]:
        path, label, meta = self.samples[idx]
        image = Image.open(path).convert("RGB")
        tensor = self.transform(image)
        return tensor, label, meta


def get_ffpp_dataloader(
    root_dir: str,
    split: str = "test",
    subset_size: int = 1000,
    batch_size: int = 32,
    compression: str = "c23",
    num_workers: int = 4,
    seed: int = 42,
) -> DataLoader:
    dataset = FFPPDataset(
        root_dir=root_dir,
        split=split,
        subset_size=subset_size,
        compression=compression,
        transform=get_train_transform() if split == "train" else get_eval_transform(),
        seed=seed,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
