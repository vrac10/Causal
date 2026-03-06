"""Single-pass activation cache for all 144 attention heads.

Context manager usage:
    with ActivationCache(model) as cache:
        logits = cache.capture(image_tensor)
    head_output = cache.get_head(layer=3, head=5)  # [seq_len, head_dim]

Key architectural constraint:
    timm ViT-B/16 uses a fused QKV projection. Head outputs are extracted by
    hooking attn.proj (the output projection, 768→768) and slicing the input
    tensor into 12 chunks of 64 dims each. We hook the INPUT to attn.proj
    (which equals the concatenated head outputs before mixing).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch import Tensor

NUM_LAYERS = 12
NUM_HEADS = 12
HEAD_DIM = 64  # embed_dim // num_heads = 768 // 12


class ActivationCache:
    """Captures all 144 head outputs + residual streams in a single forward pass."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        # head_outputs[layer_idx][head_idx] -> Tensor[seq_len, head_dim] on CPU
        self.head_outputs: Dict[int, Dict[int, Tensor]] = {}
        # residual_stream[layer_idx] -> Tensor[seq_len, embed_dim] on CPU
        self.residual_stream: Dict[int, Tensor] = {}
        self.final_logits: Optional[Tensor] = None
        self._hooks: List[torch.utils.hooks.RemovableHook] = []

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "ActivationCache":
        self._register_hooks()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._remove_hooks()
        return False  # do not suppress exceptions

    def _register_hooks(self) -> None:
        """Register one hook per layer — each hook slices 12 heads at once."""
        for layer_idx in range(NUM_LAYERS):
            block = self.model.blocks[layer_idx]

            # Hook on the INPUT of attn.proj — this is the concatenated multi-head output
            # before the output linear projection, shape: [batch, seq_len, embed_dim].
            def make_attn_hook(idx: int):
                def hook(module: nn.Module, inputs: tuple, output: Tensor):
                    # inputs[0]: [batch, seq_len, embed_dim] — concatenated head outputs
                    concat = inputs[0].detach().cpu()  # move off GPU immediately
                    if idx not in self.head_outputs:
                        self.head_outputs[idx] = {}
                    for h in range(NUM_HEADS):
                        start, end = h * HEAD_DIM, (h + 1) * HEAD_DIM
                        # Average over batch dimension; keep seq_len
                        self.head_outputs[idx][h] = concat[0, :, start:end]  # [seq_len, head_dim]
                return hook

            self._hooks.append(block.attn.proj.register_forward_hook(make_attn_hook(layer_idx)))

            # Hook on block output to capture residual stream
            def make_residual_hook(idx: int):
                def hook(module: nn.Module, inp, output: Tensor):
                    self.residual_stream[idx] = output.detach().cpu()[0]  # [seq_len, embed_dim]
                return hook

            self._hooks.append(block.register_forward_hook(make_residual_hook(layer_idx)))

    def _remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    # ------------------------------------------------------------------
    # Capture
    # ------------------------------------------------------------------

    @torch.no_grad()
    def capture(self, x: Tensor) -> Tensor:
        """Run forward pass; populate head_outputs and residual_stream. Returns logits."""
        logits = self.model(x)
        self.final_logits = logits.detach().cpu()
        return logits

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_head(self, layer: int, head: int) -> Tensor:
        """Return cached output for a single head — [seq_len, head_dim]."""
        return self.head_outputs[layer][head]

    def get_all_heads_flat(self) -> Dict[tuple, Tensor]:
        """Return {(layer, head): tensor} for all 144 heads."""
        result = {}
        for layer_idx, heads in self.head_outputs.items():
            for head_idx, tensor in heads.items():
                result[(layer_idx, head_idx)] = tensor
        return result
