"""Celeb-DF v2 dataloader.

Expected layout:
  root_dir/
    Celeb-real/<video_id>/<frame>.png  (label=0)
    Celeb-synthesis/<video_id>/<frame>.png  (label=1)
    YouTube-real/<video_id>/<frame>.png  (label=0)
    List_of_testing_videos.txt  (optional split file)
"""
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .transforms import get_eval_transform

REAL_DIRS = ["Celeb-real", "YouTube-real"]
FAKE_DIRS = ["Celeb-synthesis"]


class CelebDFDataset(Dataset):
    """Celeb-DF v2 dataset."""

    def __init__(
        self,
        root_dir: str,
        subset_size: int = 1000,
        transform=None,
        seed: int = 42,
    ) -> None:
        self.root = Path(root_dir)
        self.transform = transform or get_eval_transform()
        self._rng = random.Random(seed)
        self.samples: List[Tuple[str, int, dict]] = []
        self._build_sample_list(subset_size)

    def _gather_frames(self, dirs: List[str], label: int) -> List[Tuple[str, int, dict]]:
        items = []
        for d in dirs:
            folder = self.root / d
            if not folder.exists():
                continue
            for video_dir in sorted(folder.iterdir()):
                if not video_dir.is_dir():
                    continue
                for frame in sorted(video_dir.glob("*.png")):
                    items.append(
                        (str(frame), label, {"source_dir": d, "video_id": video_dir.name})
                    )
        return items

    def _build_sample_list(self, subset_size: int) -> None:
        half = subset_size // 2
        real = self._gather_frames(REAL_DIRS, label=0)
        fake = self._gather_frames(FAKE_DIRS, label=1)
        self._rng.shuffle(real)
        self._rng.shuffle(fake)
        self.samples = real[:half] + fake[:half]
        self._rng.shuffle(self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Tensor, int, dict]:
        path, label, meta = self.samples[idx]
        image = Image.open(path).convert("RGB")
        tensor = self.transform(image)
        return tensor, label, meta


def get_celebdf_dataloader(
    root_dir: str,
    subset_size: int = 1000,
    batch_size: int = 32,
    num_workers: int = 4,
    seed: int = 42,
) -> DataLoader:
    dataset = CelebDFDataset(
        root_dir=root_dir,
        subset_size=subset_size,
        transform=get_eval_transform(),
        seed=seed,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
