# SPDX-License-Identifier: Apache-2.0
"""Metal-specific helpers for exposing vLLM forward context during MLX forwards."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import torch
from vllm.config import VllmConfig
from vllm.forward_context import create_forward_context, override_forward_context


@dataclass
class MetalHookAttentionMetadata:
    """Minimal attention metadata for hook consumers that only need seq_lens."""

    seq_lens: torch.Tensor


@contextmanager
def set_metal_forward_context(
    vllm_config: VllmConfig,
    seq_lens: list[int] | None,
) -> Iterator[None]:
    """Expose Metal per-forward request lengths through ``vllm.forward_context``."""
    if seq_lens is None:
        yield
        return

    metadata = MetalHookAttentionMetadata(
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32)
    )
    forward_context = create_forward_context(
        attn_metadata=metadata,
        vllm_config=vllm_config,
    )
    with override_forward_context(forward_context):
        yield
