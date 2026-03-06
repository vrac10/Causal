"""DFDC (Deepfake Detection Challenge) dataloader.

Expected layout:
  root_dir/
    frames/<video_id>/<frame>.png
    metadata.json  -- official DFDC metadata: {video_id: {"label": "FAKE"|"REAL", ...}}
"""
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .transforms import get_eval_transform


class DFDCDataset(Dataset):
    """DFDC dataset loaded from official metadata JSON."""

    def __init__(
        self,
        root_dir: str,
        subset_size: int = 1000,
        transform=None,
        seed: int = 42,
    ) -> None:
        self.root = Path(root_dir)
        self.frames_dir = self.root / "frames"
        self.transform = transform or get_eval_transform()
        self._rng = random.Random(seed)
        self.samples: List[Tuple[str, int, dict]] = []
        self._build_sample_list(subset_size)

    def _load_metadata(self) -> Dict:
        meta_path = self.root / "metadata.json"
        if not meta_path.exists():
            return {}
        with open(meta_path, "r") as f:
            return json.load(f)

    def _build_sample_list(self, subset_size: int) -> None:
        half = subset_size // 2
        metadata = self._load_metadata()

        real_items: List[Tuple[str, int, dict]] = []
        fake_items: List[Tuple[str, int, dict]] = []

        for video_id, info in metadata.items():
            raw_label = info.get("label", "REAL").upper()
            label = 1 if raw_label == "FAKE" else 0
            video_dir = self.frames_dir / video_id
            if not video_dir.exists():
                continue
            for frame in sorted(video_dir.glob("*.png")):
                entry = (str(frame), label, {"video_id": video_id, "split": info.get("split", "test")})
                if label == 0:
                    real_items.append(entry)
                else:
                    fake_items.append(entry)

        self._rng.shuffle(real_items)
        self._rng.shuffle(fake_items)
        self.samples = real_items[:half] + fake_items[:half]
        self._rng.shuffle(self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Tensor, int, dict]:
        path, label, meta = self.samples[idx]
        image = Image.open(path).convert("RGB")
        tensor = self.transform(image)
        return tensor, label, meta


def get_dfdc_dataloader(
    root_dir: str,
    subset_size: int = 1000,
    batch_size: int = 32,
    num_workers: int = 4,
    seed: int = 42,
) -> DataLoader:
    dataset = DFDCDataset(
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
