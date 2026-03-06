"""Activation patching engine — measures causal importance of each attention head.

Algorithm per image pair (real_img, fake_img):
  1. Cache all activations from real_img in one forward pass.
  2. Record baseline fake logit from fake_img forward pass.
  3. For each layer l in [0..11]:
     - For each head h in [0..11]:
         Run a patched forward pass where head h's input to attn.proj is replaced
         with the cached real activation. Measure logit change.
  4. importance[l][h] = |logit_patched - logit_baseline|

Performance optimization:
  The 12 heads within each layer are processed in a BATCHED forward pass by
  expanding the batch dimension — 12 copies of fake_img, each with a different
  head patched — reducing 144 sequential passes to 12 batched passes.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from tqdm import tqdm

from .activation_cache import ActivationCache, HEAD_DIM, NUM_HEADS, NUM_LAYERS

FAKE_CLASS_IDX = 1  # class index for "fake" in a binary classifier


class PatchingEngine:
    """Gradient-free activation patching for causal importance scoring."""

    def __init__(self, model: nn.Module, device: str = "cpu") -> None:
        self.model = model
        self.device = device
        self.model.eval()
        self.model.to(device)

    # ------------------------------------------------------------------
    # Core patch-and-measure primitive
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _get_fake_logit(self, x: Tensor) -> float:
        logits = self.model(x.to(self.device))
        probs = torch.softmax(logits, dim=-1)
        return probs[0, FAKE_CLASS_IDX].item()

    @torch.no_grad()
    def patch_single_head(
        self,
        fake_img: Tensor,
        cached_real: ActivationCache,
        layer: int,
        head: int,
    ) -> float:
        """Run one patched forward pass — returns fake probability after patching."""
        patch_tensor = cached_real.get_head(layer, head).to(self.device)  # [seq_len, head_dim]
        hooks = []

        def patching_hook(module: nn.Module, inputs: Tuple, output: Tensor):
            # Replace head h's slice in the input tensor with the real cache
            modified = inputs[0].clone()
            start, end = head * HEAD_DIM, (head + 1) * HEAD_DIM
            modified[:, :, start:end] = patch_tensor.unsqueeze(0)
            return module(modified)

        block = self.model.blocks[layer]
        hooks.append(block.attn.proj.register_forward_pre_hook(patching_hook))
        try:
            x = fake_img.to(self.device)
            logits = self.model(x)
            prob = torch.softmax(logits, dim=-1)[0, FAKE_CLASS_IDX].item()
        finally:
            for h in hooks:
                h.remove()

        return prob

    @torch.no_grad()
    def _patch_layer_batched(
        self,
        fake_img: Tensor,
        cached_real: ActivationCache,
        layer: int,
        baseline_logit: float,
    ) -> np.ndarray:
        """Patch all 12 heads of a layer in one batched forward pass.

        Returns array of shape [12] with importance scores.
        """
        # Build a batch of 12 fake images (all identical)
        batch = fake_img.repeat(NUM_HEADS, 1, 1, 1).to(self.device)  # [12, C, H, W]
        # Pre-load all 12 real head tensors
        real_heads = [cached_real.get_head(layer, h).to(self.device) for h in range(NUM_HEADS)]
        hooks = []

        def layer_batched_hook(module: nn.Module, inputs: Tuple, output: Tensor):
            modified = inputs[0].clone()  # [12, seq_len, embed_dim]
            for h_idx in range(NUM_HEADS):
                start, end = h_idx * HEAD_DIM, (h_idx + 1) * HEAD_DIM
                # Only patch batch element h_idx, only for head h_idx
                modified[h_idx, :, start:end] = real_heads[h_idx]
            return module(modified)

        block = self.model.blocks[layer]
        hooks.append(block.attn.proj.register_forward_pre_hook(layer_batched_hook))

        try:
            logits = self.model(batch)  # [12, num_classes]
            probs = torch.softmax(logits, dim=-1)[:, FAKE_CLASS_IDX].cpu().numpy()
        finally:
            for h in hooks:
                h.remove()

        importance = np.abs(probs - baseline_logit)
        return importance

    # ------------------------------------------------------------------
    # Main patching experiment
    # ------------------------------------------------------------------

    @torch.no_grad()
    def run_patching_experiment(
        self,
        real_img: Tensor,
        fake_img: Tensor,
    ) -> np.ndarray:
        """Compute 12×12 importance matrix for one (real, fake) image pair.

        Returns numpy array of shape [num_layers, num_heads].
        """
        importance = np.zeros((NUM_LAYERS, NUM_HEADS), dtype=np.float32)

        # Step 1: cache real activations
        with ActivationCache(self.model) as cache:
            cache.capture(real_img.to(self.device))

        # Step 2: baseline fake logit
        baseline_logit = self._get_fake_logit(fake_img)

        # Step 3: layer-wise batched patching
        for layer in range(NUM_LAYERS):
            importance[layer] = self._patch_layer_batched(
                fake_img=fake_img,
                cached_real=cache,
                layer=layer,
                baseline_logit=baseline_logit,
            )

        return importance

    def run_full_dataset_patching(
        self,
        dataloader,
        num_pairs: int = 500,
        progress_callback: Optional[Callable[[int], None]] = None,
    ) -> np.ndarray:
        """Average importance matrix over num_pairs (real, fake) pairs.

        Pairs are formed from consecutive real/fake samples in the dataloader.
        """
        accumulated = np.zeros((NUM_LAYERS, NUM_HEADS), dtype=np.float64)
        pair_count = 0

        real_buffer: List[Tensor] = []
        fake_buffer: List[Tensor] = []

        for images, labels, _ in tqdm(dataloader, desc="Collecting samples"):
            for img, lbl in zip(images, labels):
                if lbl.item() == 0:
                    real_buffer.append(img.unsqueeze(0))
                else:
                    fake_buffer.append(img.unsqueeze(0))

        n_pairs = min(num_pairs, len(real_buffer), len(fake_buffer))
        if n_pairs == 0:
            raise RuntimeError("No real/fake pairs found in dataloader.")

        for i in tqdm(range(n_pairs), desc="Patching pairs"):
            matrix = self.run_patching_experiment(real_buffer[i], fake_buffer[i])
            accumulated += matrix
            pair_count += 1
            if progress_callback:
                progress_callback(pair_count)

        return (accumulated / pair_count).astype(np.float32)
