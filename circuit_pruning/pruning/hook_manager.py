"""HookManager — forward_pre_hook-based non-destructive head ablation.

Implementation detail:
  timm ViT-B/16 uses a fused QKV projection (attn.qkv: 768→2304).
  Head outputs are NOT separate modules. We ablate head h by registering a
  forward_pre_hook on model.blocks[layer].attn.proj (the output projection).
  The hook intercepts the INPUT to attn.proj (shape [batch, seq_len, 768]),
  which is the concatenated per-head output before mixing. We zero positions
  [h*64 : (h+1)*64] along the last dimension.

Correctness guarantees:
  - Zeroing head h's contribution to attn.proj input is equivalent to setting
    that head's value-weighted output to zero.
  - All other heads remain completely unaffected.
  - Model weights are never modified.
  - Hook removal is guaranteed via context manager __exit__.

Usage:
    with HookManager(model) as hm:
        hm.register_multiple([(0, 3), (2, 7)])
        output = model(x)  # heads (0,3) and (2,7) are zeroed
    output_clean = model(x)  # fully restored — bit-identical to no-hook baseline
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

HEAD_DIM = 64  # embed_dim // num_heads = 768 // 12


class HookManager:
    """Manages forward_pre_hooks for zeroing specific attention head outputs."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._hooks: List[torch.utils.hooks.RemovableHook] = []
        self._registered_heads: List[Tuple[int, int]] = []

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "HookManager":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove_all()
        return False

    # ------------------------------------------------------------------
    # Hook registration
    # ------------------------------------------------------------------

    def register_ablation_hook(self, layer: int, head: int) -> None:
        """Register a pre-hook that zeros head h's slice in attn.proj input."""
        block = self.model.blocks[layer]
        start = head * HEAD_DIM
        end = start + HEAD_DIM

        def ablation_pre_hook(module: nn.Module, inputs: tuple) -> tuple:
            # inputs[0]: [batch, seq_len, embed_dim]
            x = inputs[0].clone()
            x[..., start:end] = 0.0
            return (x,) + inputs[1:]

        hook = block.attn.proj.register_forward_pre_hook(ablation_pre_hook)
        self._hooks.append(hook)
        self._registered_heads.append((layer, head))

    def register_multiple(self, heads: List[Tuple[int, int]]) -> None:
        """Register ablation hooks for a list of (layer, head) pairs."""
        for layer, head in heads:
            self.register_ablation_hook(layer, head)

    def remove_all(self) -> None:
        """Remove all registered hooks, fully restoring model behavior."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self._registered_heads.clear()

    @property
    def active_heads(self) -> List[Tuple[int, int]]:
        return list(self._registered_heads)

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    @torch.no_grad()
    def verify_hooks(
        self,
        x: Tensor,
        head_list: List[Tuple[int, int]],
    ) -> dict:
        """Verify hook correctness:
          (a) Output changes when hooks active.
          (b) Output is bit-identical to baseline after hook removal.
        Returns dict with 'output_changed' and 'output_restored' booleans.
        """
        self.model.eval()

        # Baseline (no hooks)
        baseline_out = self.model(x).detach()

        # With hooks
        self.register_multiple(head_list)
        hooked_out = self.model(x).detach()
        self.remove_all()

        # After removal
        restored_out = self.model(x).detach()

        output_changed = not torch.allclose(baseline_out, hooked_out, atol=1e-7)
        output_restored = torch.allclose(baseline_out, restored_out, atol=1e-7)

        return {
            "output_changed": output_changed,
            "output_restored": output_restored,
            "max_diff_hooked": float((hooked_out - baseline_out).abs().max()),
            "max_diff_restored": float((restored_out - baseline_out).abs().max()),
        }
