"""Logit Lens — track fake confidence emergence layer by layer.

At each ViT block exit, project the residual stream through the model's
classification head (norm → head) to read out an intermediate fake probability.
The decision layer is where fake confidence increases most steeply.
"""
import matplotlib

matplotlib.use("Agg")

from typing import Dict, List, Optional, Union
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from circuit_pruning.utils import get_logger
from circuit_pruning.utils.visualize import plot_logit_lens_curve

logger = get_logger(__name__)

FAKE_CLASS_IDX = 1
NUM_LAYERS = 12


class LogitLens:
    """Projects intermediate residual streams through the classifier head."""

    def __init__(self, model: nn.Module, device: str = "cpu") -> None:
        self.model = model
        self.device = device
        self.model.eval()
        self.model.to(device)

    def _get_head_fn(self) -> nn.Module:
        """Return the classification head (norm + linear) from the timm ViT."""
        return self.model.head  # timm: Linear(768, num_classes)

    def _get_norm(self) -> nn.Module:
        return self.model.norm  # timm: LayerNorm(768)

    @torch.no_grad()
    def analyze(self, image_tensor: Tensor) -> Dict:
        """Run logit lens analysis on a single image.

        Returns:
            {
                'layer_confidences': [float × 12],
                'decision_layer': int,
                'raw_logits': [[float × num_classes] × 12],
            }
        """
        residuals: Dict[int, Tensor] = {}
        hooks = []

        for layer_idx in range(NUM_LAYERS):
            def make_hook(idx: int):
                def hook(module: nn.Module, inp, output: Tensor):
                    # output: [batch, seq_len, embed_dim]
                    # CLS token is at position 0
                    residuals[idx] = output.detach()[:, 0, :]  # [batch, embed_dim]
                return hook
            hooks.append(self.model.blocks[layer_idx].register_forward_hook(make_hook(layer_idx)))

        try:
            x = image_tensor.to(self.device)
            self.model(x)
        finally:
            for h in hooks:
                h.remove()

        norm = self._get_norm()
        head = self._get_head_fn()
        layer_confidences: List[float] = []
        raw_logits: List[List[float]] = []

        for layer_idx in range(NUM_LAYERS):
            cls_hidden = residuals[layer_idx]  # [batch, embed_dim]
            normed = norm(cls_hidden)
            logits = head(normed)  # [batch, num_classes]
            probs = torch.softmax(logits, dim=-1)
            fake_prob = probs[0, FAKE_CLASS_IDX].item()
            layer_confidences.append(fake_prob)
            raw_logits.append(logits[0].cpu().tolist())

        decision_layer = self.get_decision_layer({"layer_confidences": layer_confidences})

        return {
            "layer_confidences": layer_confidences,
            "decision_layer": decision_layer,
            "raw_logits": raw_logits,
        }

    @torch.no_grad()
    def analyze_batch(self, dataloader, n_samples: int = 50) -> Dict:
        """Average logit lens results over multiple images."""
        all_confidences = []
        count = 0

        for images, labels, _ in dataloader:
            for img, lbl in zip(images, labels):
                if count >= n_samples:
                    break
                result = self.analyze(img.unsqueeze(0))
                all_confidences.append(result["layer_confidences"])
                count += 1
            if count >= n_samples:
                break

        if not all_confidences:
            raise RuntimeError("No images processed in logit lens batch analysis.")

        mean_confidences = np.mean(all_confidences, axis=0).tolist()
        decision_layer = self.get_decision_layer({"layer_confidences": mean_confidences})

        return {
            "layer_confidences": mean_confidences,
            "decision_layer": decision_layer,
            "n_samples": count,
        }

    @staticmethod
    def get_decision_layer(results: Dict) -> int:
        """Return the layer index where fake confidence rises most steeply."""
        confidences = results["layer_confidences"]
        if len(confidences) < 2:
            return 0
        diffs = [abs(confidences[i + 1] - confidences[i]) for i in range(len(confidences) - 1)]
        return int(np.argmax(diffs))

    def plot_curve(
        self,
        results: Dict,
        save_path: Optional[Union[str, Path]] = None,
    ) -> None:
        plot_logit_lens_curve(
            layer_confidences=results["layer_confidences"],
            decision_layer=results["decision_layer"],
            save_path=save_path,
        )
        if save_path:
            logger.info(f"Logit lens curve saved to {save_path}")
