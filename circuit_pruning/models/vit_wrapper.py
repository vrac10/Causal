"""ViTWrapper — exposes internals of timm ViT-B/16 without changing predictions.

Key architectural detail:
  timm ViT-B/16 uses a FUSED QKV projection: attn.qkv (768 → 2304).
  Head outputs after attn.proj (768 → 768) are NOT separate modules.
  To isolate head h's contribution, we hook attn.proj and slice along the
  last dimension: head h occupies positions [h*64 : (h+1)*64] where head_dim=64.
"""
from contextlib import contextmanager
from typing import Dict, Generator, List, Optional

import torch
import torch.nn as nn
from torch import Tensor

NUM_LAYERS = 12
NUM_HEADS = 12
HEAD_DIM = 64  # 768 / 12
EMBED_DIM = 768


class ViTWrapper(nn.Module):
    """Thin wrapper around a timm ViT-B/16 that exposes per-head/per-layer internals."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self._hooks: List[torch.utils.hooks.RemovableHook] = []
        self._layer_outputs: Dict[int, Tensor] = {}
        self._residual_streams: Dict[int, Tensor] = {}

    # ------------------------------------------------------------------
    # Forward — delegates to the underlying model unchanged
    # ------------------------------------------------------------------

    def forward(self, x: Tensor) -> Tensor:
        return self.model(x)

    # ------------------------------------------------------------------
    # Single-image internal access helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def get_all_layer_outputs(self, x: Tensor) -> Dict[int, Tensor]:
        """Run forward pass, return dict[layer_idx → attn_proj output tensor]."""
        outputs: Dict[int, Tensor] = {}
        hooks = []

        for layer_idx in range(NUM_LAYERS):
            block = self.model.blocks[layer_idx]

            def make_hook(idx: int):
                def hook(module: nn.Module, inp, out: Tensor):
                    outputs[idx] = out.detach().cpu()
                return hook

            hooks.append(block.attn.proj.register_forward_hook(make_hook(layer_idx)))

        try:
            self.model(x)
        finally:
            for h in hooks:
                h.remove()

        return outputs

    @torch.no_grad()
    def get_head_output(self, x: Tensor, layer_idx: int, head_idx: int) -> Tensor:
        """Return output tensor for a single attention head — shape [batch, seq_len, head_dim]."""
        layer_outputs = self.get_all_layer_outputs(x)
        attn_proj_out = layer_outputs[layer_idx]  # [batch, seq_len, 768]
        start = head_idx * HEAD_DIM
        end = start + HEAD_DIM
        return attn_proj_out[..., start:end]

    @torch.no_grad()
    def get_residual_stream(self, x: Tensor, layer_idx: int) -> Tensor:
        """Return the residual stream (block output) at a given layer — [batch, seq_len, 768]."""
        residuals: Dict[int, Tensor] = {}
        hooks = []

        for i in range(NUM_LAYERS):
            block = self.model.blocks[i]

            def make_hook(idx: int):
                def hook(module: nn.Module, inp, out: Tensor):
                    residuals[idx] = out.detach().cpu()
                return hook

            hooks.append(block.register_forward_hook(make_hook(i)))

        try:
            self.model(x)
        finally:
            for h in hooks:
                h.remove()

        return residuals.get(layer_idx, torch.zeros(1))

    # ------------------------------------------------------------------
    # Sanity check
    # ------------------------------------------------------------------

    def verify_no_output_change(self, x: Tensor) -> bool:
        """Verify wrapper forward() produces identical logits to model forward()."""
        with torch.no_grad():
            out_wrapper = self.forward(x)
            out_model = self.model(x)
        return torch.allclose(out_wrapper, out_model, atol=1e-6)
