# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pluggable student attention for H3 QAD: grill Sol, VSA, BSA, SSA, with a dense / sparse step schedule.

Every backend is installed the same way: one attention-grill kernel per student attention module, reached through
the Diffusers dispatch by ``processor._attention_backend``. Switching a step between sparse and dense only swaps
that attribute (``grill.replace`` keeps the original value in ``processor._grill_saved_backend``), so the schedule
costs nothing and works for every backend, grill included.

Backends (``attention.backend``):

* ``grill`` - attention-grill's recipe backend (Sol sparse, NVFP4 Q/K, FP8 P/V), unchanged.
* ``vsa``   - Video Sparse Attention (arXiv 2505.13389): fine attention on each query block's top-k key blocks
  by the coarse (block-mean) scores (``density``); ``coarse: true`` also adds the coarse attention output,
  ungated (VSA learns gates for it while training from scratch, so leave it off for a pretrained model).
* ``bsa``   - Bidirectional Sparse Attention (arXiv 2509.01085): key blocks kept per query block until their
  coarse attention mass reaches ``kv_mass`` (capped by ``max_density``); optionally only ``query_keep`` of each
  query block's tokens attend and the pruned ones copy the output of their most similar kept query.
* ``ssa``   - SSA training (arXiv 2511.20102): each training step runs sparse (top-k) or full attention with
  probability ``ssa_sparse_probability`` and every layer adds the alignment loss between both outputs
  (``ssa_sparsity_weight * |full - sg(sparse)|^2 + ssa_commit_weight * |sparse - sg(full)|^2``, relative); it
  runs sparse at inference.

The block-sparse backends run on a token order that keeps 3D video tiles contiguous (VSA's tile partition,
``tile`` latent frames x rows x columns) and puts the forced-exact rows (text, audio, keyframe rows and the
forced frames of :class:`~.forced_dense.ForcedDenseRouting`) in front; forced query blocks attend everything and
forced key blocks are attended by every query, the same policy the grill backend applies. The fine attention
runs on one of the executors (``attention.executor``), all with a backward:

* ``flex``      - ``torch.nn.attention.flex_attention`` with a ``BlockMask`` (any GPU; eager on CPU for tests)
* ``fa4``       - FlashAttention-4 CuTe block sparse (``flash_attn.cute``; sm100 / sm103)
* ``cudnn``     - cuDNN frontend block-sparse attention (``cudnn.BSA``; sm90 blk64, sm100 / sm103 blk64 / blk128)
* ``bsa_nvfp4`` - NVFP4 Q/K + Sage FP8 P/V BSA forward (sm100 / sm103 blk128 via cuDNN FE or ``block_sparse_attention``;
  sm120 blk64 via ``block_sparse_attention``) with BF16 block-sparse STE backward recomputation
* ``sdpa``      - dense SDPA with the expanded token mask (reference, short sequences only)
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import fnmatch
import math
import os
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import attention_grill
import torch
import torch.nn.functional as F
from attention_grill._registry import register_kernel
from attention_grill.integrations.diffusers import install as install_diffusers_backends

from .forced_dense import layout_from_transformer_kwargs
from .grill import H3_GRILL_IGNORE, grill_metadata, replace_student_attention

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from torch import nn

    from .forced_dense import ForcedDenseRouting
    from .layout import H3Layout

BACKENDS = ("dense", "grill", "vsa", "bsa", "ssa")
# Debug switch: raise at the first sparse layer whose output is not finite.
_CHECK_FINITE = os.environ.get("H3QAD_CHECK_FINITE", "0") == "1"
BLOCK_SPARSE_BACKENDS = ("vsa", "bsa", "ssa")
EXECUTORS = ("flex", "fa4", "cudnn", "bsa_nvfp4", "sdpa")


# =================================================================================================== config
@dataclasses.dataclass
class AttentionConfig:
    """The ``attention:`` section of a QAD config (also stored with every exported adapter)."""

    backend: str = "grill"
    ignore: list[str] = dataclasses.field(default_factory=lambda: list(H3_GRILL_IGNORE))
    expected_replaced: int | None = 44
    expected_ignored: int | None = 8
    # ---- schedule: which student forwards run dense
    dense_evaluations: list[int] = dataclasses.field(
        default_factory=list
    )  # PDD sampler evaluations
    dense_until_step: int = 0  # training steps [0, dense_until_step) run dense
    train_dense_evaluations: bool = False  # sample dense_evaluations as training examples
    dense_backend: str | None = None  # Diffusers backend of dense forwards; None = the model's own
    # ---- grill
    recipe: str | None = None
    calibration: str | None = None
    # ---- block-sparse backends
    executor: str = "flex"
    block_size: int = 64  # query block tokens
    kv_block_size: int | None = None  # key block tokens (default: block_size)
    tile: list[int] = dataclasses.field(default_factory=lambda: [4, 4, 4])  # frames, rows, columns
    density: float = 0.125  # vsa / ssa: top-k fraction of key blocks per query block
    # vsa: add the coarse (block-mean) attention output. VSA gates it with projections trained from scratch
    # together with the model; added ungated to a pretrained model it breaks the output (measured on H3).
    coarse: bool = False
    kv_mass: float = 0.9  # bsa: coarse attention mass to keep per query block
    max_density: float = 0.5  # bsa: cap of the kept key-block fraction
    query_keep: float = 1.0  # bsa: fraction of each query block that attends (flex / sdpa below 1)
    ssa_sparse_probability: float = 0.5
    ssa_sparsity_weight: float = 0.1
    ssa_commit_weight: float = 0.1

    @classmethod
    def from_dict(cls, raw: dict | None, **defaults: Any) -> AttentionConfig:
        raw = {**{k: v for k, v in defaults.items() if v is not None}, **(raw or {})}
        unknown = sorted(set(raw) - {field.name for field in dataclasses.fields(cls)})
        if unknown:
            raise ValueError(f"Unknown attention keys: {unknown}")
        config = cls(**raw)
        config.validate()
        return config

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @property
    def kv_block(self) -> int:
        return int(self.kv_block_size or self.block_size)

    def validate(self) -> None:
        if self.backend not in BACKENDS:
            raise ValueError(f"attention.backend must be one of {BACKENDS}, got {self.backend!r}.")
        if self.backend == "grill" and not self.recipe:
            raise ValueError("attention.backend 'grill' needs a recipe.")
        if self.backend in BLOCK_SPARSE_BACKENDS:
            if self.executor not in EXECUTORS:
                raise ValueError(f"attention.executor must be one of {EXECUTORS}.")
            if len(self.tile) != 3 or min(self.tile) < 1:
                raise ValueError("attention.tile is (frames, rows, columns).")
            if not 0.0 < self.density <= 1.0 or not 0.0 < self.max_density <= 1.0:
                raise ValueError("attention.density / max_density must be in (0, 1].")
            if not 0.0 < self.kv_mass <= 1.0 or not 0.0 < self.query_keep <= 1.0:
                raise ValueError("attention.kv_mass / query_keep must be in (0, 1].")
            if self.query_keep < 1.0 and (
                self.backend != "bsa" or self.executor not in ("flex", "sdpa")
            ):
                raise ValueError(
                    "query_keep < 1 is BSA query pruning, on the flex (or sdpa) executor."
                )
            if self.executor == "cudnn" and self.kv_block != self.block_size:
                raise ValueError("cuDNN block-sparse attention uses one block size for Q and KV.")
            if self.executor == "bsa_nvfp4":
                if self.kv_block != self.block_size:
                    raise ValueError("bsa_nvfp4 uses one block size for Q and KV.")
                if self.block_size not in (64, 128):
                    raise ValueError(
                        "bsa_nvfp4 supports block_size 64 (SM120) or 128 (SM100/SM103)."
                    )
        if any(index < 0 for index in self.dense_evaluations):
            raise ValueError("attention.dense_evaluations are 0-based sampler evaluation indices.")


# ============================================================================================== token order
@dataclasses.dataclass
class SparseLayout:
    """Token order and forced blocks of one packed sequence, shared by every block-sparse layer of a forward."""

    order: torch.Tensor  # new position -> original position
    inverse: torch.Tensor  # original position -> new position
    num_tokens: int
    block_q: int
    block_kv: int
    forced_q_blocks: torch.Tensor  # bool [num_q_blocks]
    forced_kv_blocks: torch.Tensor  # bool [num_kv_blocks]

    @property
    def num_q_blocks(self) -> int:
        return math.ceil(self.num_tokens / self.block_q)

    @property
    def num_kv_blocks(self) -> int:
        return math.ceil(self.num_tokens / self.block_kv)


def _blocks_of(positions: torch.Tensor, block: int, num_blocks: int) -> torch.Tensor:
    mask = torch.zeros(num_blocks, dtype=torch.bool, device=positions.device)
    if positions.numel():
        mask[torch.div(positions, block, rounding_mode="floor")] = True
    return mask


def build_sparse_layout(
    layout: H3Layout,
    forced_query: torch.Tensor,
    forced_kv: torch.Tensor,
    tile: Sequence[int] = (4, 4, 4),
    block_q: int = 64,
    block_kv: int = 64,
) -> SparseLayout:
    """Order ``[forced / non-video rows (original order) | remaining video rows by 3D tile]``.

    The prefix holds text, keyframe and audio rows and the video rows of forced frames, so the forced positions
    occupy few blocks; the other target frames are walked tile by tile (``tile`` = latent frames x rows x
    columns), raster order inside a tile, as VSA partitions a video.
    """
    device = layout.position_ids.device
    num_tokens = layout.sequence_length
    rows = layout.rows_per_frame
    target = layout.video_indices[layout.num_condition_video_rows :]
    num_frames = target.numel() // rows
    forced = torch.zeros(num_tokens, dtype=torch.bool, device=device)
    forced[forced_query.to(device)] = True
    forced[forced_kv.to(device)] = True
    is_target = torch.zeros(num_tokens, dtype=torch.bool, device=device)
    is_target[target] = True
    frame_of = torch.full((num_tokens,), -1, dtype=torch.long, device=device)
    frame_of[target] = torch.arange(num_frames, device=device).repeat_interleave(rows)
    # A frame with any forced row goes to the prefix whole.
    forced_frames = torch.unique(frame_of[forced & is_target])
    in_forced_frame = is_target & torch.isin(frame_of, forced_frames)
    prefix = torch.nonzero(~is_target | in_forced_frame).flatten()

    rest = target[
        ~torch.isin(torch.arange(num_frames, device=device).repeat_interleave(rows), forced_frames)
    ]
    if rest.numel():
        coords = layout.position_ids[rest][:, 1:].double()
        h_index = torch.unique(coords[:, 0], return_inverse=True)[1]
        w_index = torch.unique(coords[:, 1], return_inverse=True)[1]
        kept_frames = torch.unique(frame_of[rest], return_inverse=True)[1]
        tt, th, tw = (int(x) for x in tile)
        width_tiles = int(w_index.max()) // tw + 1
        height_tiles = int(h_index.max()) // th + 1
        tile_id = (kept_frames // tt * height_tiles + h_index // th) * width_tiles + w_index // tw
        inner = (kept_frames % tt * th + h_index % th) * tw + w_index % tw
        rest = rest[torch.argsort(tile_id * (tt * th * tw) + inner, stable=True)]
    order = torch.cat([prefix, rest])
    if order.numel() != num_tokens or torch.unique(order).numel() != num_tokens:
        raise RuntimeError("Sparse token order is not a permutation of the packed sequence.")
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(num_tokens, device=device)
    num_q, num_kv = math.ceil(num_tokens / block_q), math.ceil(num_tokens / block_kv)
    return SparseLayout(
        order=order,
        inverse=inverse,
        num_tokens=num_tokens,
        block_q=block_q,
        block_kv=block_kv,
        forced_q_blocks=_blocks_of(inverse[forced_query.to(device)], block_q, num_q),
        forced_kv_blocks=_blocks_of(inverse[forced_kv.to(device)], block_kv, num_kv),
    )


# ================================================================================================ executors
def _block_means(x: torch.Tensor, block: int) -> torch.Tensor:
    """[B, S, H, D] -> fp32 [B, H, ceil(S / block), D]; the last block averages its valid tokens only."""
    batch, tokens, heads, dim = x.shape
    pad = (-tokens) % block
    summed = F.pad(x.float(), (0, 0, 0, 0, 0, pad)).view(batch, -1, block, heads, dim).sum(2)
    counts = torch.full((summed.shape[1],), float(block), device=x.device)
    counts[-1] = tokens - block * (summed.shape[1] - 1)
    return (summed / counts[None, :, None, None]).transpose(1, 2)


def mask_to_lists(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of a bool ``[B, H, R, C]`` block mask -> (counts ``[B, H, R]``, indices ``[B, H, R, C]``, valid first)."""
    counts = mask.sum(-1, dtype=torch.int32).contiguous()
    order = torch.argsort((~mask).to(torch.int8), dim=-1, stable=True).to(torch.int32).contiguous()
    return counts, order


def _token_mask(
    selection, block_q: int, block_kv: int, tokens_q: int, tokens_kv: int
) -> torch.Tensor:
    rows = selection.repeat_interleave(block_q, dim=2)[:, :, :tokens_q]
    return rows.repeat_interleave(block_kv, dim=3)[..., :tokens_kv]


def _run_sdpa(q, k, v, selection, block_q, block_kv, scale):
    mask = _token_mask(selection, block_q, block_kv, q.shape[1], k.shape[1])
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, scale=scale
    )
    return out.transpose(1, 2)


_FLEX = {}


def _flex_attention():
    from torch.nn.attention.flex_attention import flex_attention

    if "fn" not in _FLEX:
        # Compiled on GPU (eager flex materialises the scores); eager on CPU, where it serves the tests. Dynamic
        # shapes: every example has its own length, and a per-length recompile would soon hit dynamo's recompile
        # limit and fall back to the eager kernel, i.e. O(heads * tokens^2) memory.
        _FLEX["fn"] = torch.compile(flex_attention, dynamic=True)
        _FLEX["eager"] = flex_attention
    return _FLEX


def _run_flex(q, k, v, selection, block_q, block_kv, scale):
    from torch.nn.attention.flex_attention import BlockMask

    tokens, tokens_kv = q.shape[1], k.shape[1]
    pad_q, pad_kv = (-tokens) % block_q, (-tokens_kv) % block_kv
    q = F.pad(q, (0, 0, 0, 0, 0, pad_q))
    k, v = (F.pad(t, (0, 0, 0, 0, 0, pad_kv)) for t in (k, v))
    partial = torch.zeros_like(selection)
    if pad_kv:
        partial[..., -1] = selection[..., -1]
    full_count, full_index = mask_to_lists(selection & ~partial)
    part_count, part_index = mask_to_lists(partial)

    # The block lists drive the compiled kernel (full blocks skip mask_mod); mask_mod repeats the selection so
    # that every flex path, including the eager one, computes the same attention.
    limit = torch.tensor(
        tokens_kv, device=q.device
    )  # a tensor, so the length is not baked into the graph

    def valid_keys(b, h, q_index, kv):
        return (kv < limit) & selection[b, h, q_index // block_q, kv // block_kv]

    block_mask = BlockMask.from_kv_blocks(
        part_count,
        part_index,
        full_count,
        full_index,
        BLOCK_SIZE=(block_q, block_kv),
        mask_mod=valid_keys,
        seq_lengths=(q.shape[1], k.shape[1]),
    )
    flex = _flex_attention()
    fn = flex["fn"] if q.is_cuda else flex["eager"]
    out = fn(
        q.transpose(1, 2).contiguous(),
        k.transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        block_mask=block_mask,
        scale=scale,
    )
    return out.transpose(1, 2)[:, :tokens]


def _run_fa4(q, k, v, selection, block_q, block_kv, scale):
    from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
    from flash_attn.cute.interface import flash_attn_func

    def tensors(rows):
        count, index = mask_to_lists(rows)
        return BlockSparseTensorsTorch(
            mask_block_cnt=torch.zeros_like(count),
            mask_block_idx=torch.zeros_like(index[..., :1]),
            full_block_cnt=count,
            full_block_idx=index,
            block_size=(block_q, block_kv),
        )

    out = flash_attn_func(
        q,
        k,
        v,
        softmax_scale=scale,
        block_sparse_tensors=tensors(selection),
        block_sparse_tensors_bwd=tensors(selection.transpose(-1, -2).contiguous()),
    )
    return out[0] if isinstance(out, tuple) else out


class _CudnnBlockSparse(torch.autograd.Function):
    """cuDNN frontend ``BSA`` forward + explicit backward on BSHD tensors zero-padded to whole blocks.

    cuDNN frontend 1.28 with a partial last KV block has known edge cases: the blk64 forward reads the last
    block's values past the sequence end (masked by ``block_sizes``, but a NaN there still gives ``0 * NaN``),
    and the blk64 backward with ``block_sizes`` is wrong (dQ/dK/dV off by 10-100 %); the blk128 backward
    rejects ``block_sizes``. So both run on zero-padded tensors: the forward still masks the padded keys with
    ``block_sizes``; the backward runs on whole blocks, which is exact for zero padding (a zero key adds
    ``dS * 0`` to dQ, a zero value gives ``dP = 0``, a padded query row has ``dO = 0``).
    """

    @staticmethod
    def forward(ctx, q, k, v, index, count, block_sizes, block, scale):
        from cudnn import BSA

        kwargs = {
            "block_sparse_num": int(index.shape[-1]),
            "q2k_block_nums": count,
            "block_sizes": block_sizes,
            "sparse_block_size": block,
            "softmax_scale": scale,
            "layout": "bshd",
        }
        out, lse = BSA.block_sparse_attention_forward(q, k, v, index, **kwargs)
        ctx.save_for_backward(q, k, v, out, lse, index, count)
        ctx.block, ctx.scale = block, scale
        return out

    @staticmethod
    def backward(ctx, grad_out):
        from cudnn import BSA

        q, k, v, out, lse, index, count = ctx.saved_tensors
        dq, dk, dv = BSA.block_sparse_attention_backward(
            grad_out.contiguous(), q, k, v, out, lse, index,
            block_sparse_num=int(index.shape[-1]), q2k_block_nums=count, block_sizes=None,
            softmax_scale=ctx.scale, sparse_block_size=ctx.block, layout="bshd",
        )  # fmt: skip
        return dq, dk, dv, None, None, None, None, None


def _run_cudnn(q, k, v, selection, block_q, block_kv, scale):
    count, index = mask_to_lists(selection)
    index = index[..., : max(1, int(count.max()))].contiguous()
    tokens = q.shape[1]
    if k.shape[1] != tokens or block_q != block_kv:
        raise NotImplementedError("The cuDNN executor runs self-attention with one block size.")
    pad = (-tokens) % block_q
    q, k, v = (F.pad(t, (0, 0, 0, 0, 0, pad)).contiguous() for t in (q, k, v))
    sizes = torch.full((q.shape[1] // block_kv,), block_kv, dtype=torch.int32, device=q.device)
    sizes[-1] = tokens - block_kv * (sizes.numel() - 1)
    out = _CudnnBlockSparse.apply(q, k, v, index, count, sizes, block_q, scale)
    return out[:, :tokens]


def _cudnn_has_nvfp4_bsa() -> bool:
    try:
        import cudnn
    except ImportError:
        return False
    return hasattr(cudnn, "block_sparse_attention_nvfp4_forward")


def _cudnn_has_bf16_bsa() -> bool:
    try:
        import cudnn
    except ImportError:
        return False
    return hasattr(cudnn, "BSA")


def _default_nvfp4_bwd_executor(q: torch.Tensor, k: torch.Tensor, block: int) -> str:
    if not q.is_cuda:
        return "sdpa"
    arch = torch.cuda.get_device_capability(q.device)
    if (
        arch in ((10, 0), (10, 3))
        and block in (64, 128)
        and q.shape[1] == k.shape[1]
        and _cudnn_has_bf16_bsa()
    ):
        return "cudnn"
    return "flex"


def _bsa_nvfp4_forward_bhsd(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    index: torch.Tensor,
    count: torch.Tensor,
    block_sizes: torch.Tensor,
    block: int,
    scale: float,
) -> torch.Tensor:
    """Run hardware NVFP4 Q/K + Sage FP8 P/V BSA forward on contiguous BF16 BHSD inputs."""
    if not q_bhsd.is_cuda:
        raise NotImplementedError("bsa_nvfp4 requires a CUDA Blackwell GPU (SM100/SM103 or SM120).")
    if (
        q_bhsd.dtype != torch.bfloat16
        or k_bhsd.dtype != torch.bfloat16
        or v_bhsd.dtype != torch.bfloat16
    ):
        raise TypeError("bsa_nvfp4 requires BF16 Q, K, and V inputs.")
    if q_bhsd.shape[-1] != 128 or k_bhsd.shape[-1] != 128 or v_bhsd.shape[-1] != 128:
        raise ValueError("bsa_nvfp4 requires head_dim == 128.")
    cc = torch.cuda.get_device_capability(q_bhsd.device)
    arch = cc[0] * 10 + cc[1]
    topk = int(index.shape[-1])

    if arch in (100, 103):
        if block != 128:
            raise NotImplementedError(
                f"bsa_nvfp4 on SM{arch} requires block_size=128, got {block}."
            )
        if _cudnn_has_nvfp4_bsa():
            import cudnn

            return cudnn.block_sparse_attention_nvfp4_forward(
                q_bhsd,
                k_bhsd,
                v_bhsd,
                index,
                block_sparse_num=topk,
                block_sizes=block_sizes,
                q2k_block_nums=count,
                softmax_scale=scale,
                sparse_block_size=128,
            )["o_tensor"]
        from block_sparse_attention.bsa_nvfp4_blk128 import bsa_nvfp4_blk128_fwd
        from block_sparse_attention.bsa_nvfp4_quant import quantize_nvfp4_qk_sage_v_bhsd

        q_fp4, q_sf, k_fp4, k_sf, v_fp8, v_scale = quantize_nvfp4_qk_sage_v_bhsd(
            q_bhsd, k_bhsd, v_bhsd, sf_layout="sm100"
        )
        return bsa_nvfp4_blk128_fwd(
            q_fp4,
            k_fp4,
            v_fp8,
            q_sf,
            k_sf,
            v_scale,
            index,
            topk,
            scale,
            block_sizes=block_sizes,
            q2k_block_nums=count,
        )

    if cc[0] == 12:
        if block != 64:
            raise NotImplementedError(f"bsa_nvfp4 on SM{arch} requires block_size=64, got {block}.")
        from block_sparse_attention.bsa_attn_interface import _bsa_attn_fwd_sm120_nvfp4_blk64
        from block_sparse_attention.bsa_nvfp4_quant import quantize_nvfp4_qk_sage_v_bhsd

        q_fp4, q_sf, k_fp4, k_sf, v_fp8, v_scale = quantize_nvfp4_qk_sage_v_bhsd(
            q_bhsd, k_bhsd, v_bhsd, sf_layout="rows"
        )
        out_bhsd, _ = _bsa_attn_fwd_sm120_nvfp4_blk64(
            q_fp4,
            k_fp4,
            v_fp8,
            q_sf,
            k_sf,
            v_scale,
            index,
            topk,
            scale,
            block_sizes=block_sizes,
            q2k_block_nums=count,
        )
        return out_bhsd

    raise NotImplementedError(
        f"bsa_nvfp4 requires SM100/SM103 (blk128) or SM120 (blk64), got SM{arch}."
    )


class _BsaNvfp4BlockSparse(torch.autograd.Function):
    """NVFP4 Q/K + FP8 P/V BSA forward with BF16 block-sparse STE backward recomputation."""

    @staticmethod
    def forward(ctx, q, k, v, selection, block, scale, bwd_executor):
        count, index = mask_to_lists(selection)
        index = index[..., : max(1, int(count.max()))].contiguous()
        tokens_k = k.shape[1]
        num_kv_blocks = math.ceil(tokens_k / block)
        sizes = torch.full((num_kv_blocks,), block, dtype=torch.int32, device=q.device)
        sizes[-1] = tokens_k - block * (num_kv_blocks - 1)
        q_bhsd = q.transpose(1, 2).contiguous()
        k_bhsd = k.transpose(1, 2).contiguous()
        v_bhsd = v.transpose(1, 2).contiguous()
        out_bhsd = _bsa_nvfp4_forward_bhsd(
            q_bhsd, k_bhsd, v_bhsd, index, count, sizes, block, scale
        )
        ctx.save_for_backward(q, k, v, selection)
        ctx.block = block
        ctx.scale = scale
        ctx.bwd_executor = bwd_executor
        return out_bhsd.transpose(1, 2).contiguous()

    @staticmethod
    def backward(ctx, grad_out):
        if torch.is_grad_enabled():
            raise NotImplementedError("bsa_nvfp4 STE backward does not support double backward.")
        q, k, v, selection = ctx.saved_tensors
        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        if not (need_q or need_k or need_v):
            return None, None, None, None, None, None, None
        with torch.enable_grad():
            q_req = q.detach().requires_grad_(need_q)
            k_req = k.detach().requires_grad_(need_k)
            v_req = v.detach().requires_grad_(need_v)
            recomputed = block_sparse_attention(
                q_req, k_req, v_req, selection, ctx.block, ctx.block, ctx.scale, ctx.bwd_executor
            )
            inputs = [t for t, need in zip((q_req, k_req, v_req), (need_q, need_k, need_v)) if need]
            grads = torch.autograd.grad(
                recomputed, inputs, grad_out.to(recomputed.dtype).contiguous()
            )
        grad_iter = iter(grads)
        dq = next(grad_iter) if need_q else None
        dk = next(grad_iter) if need_k else None
        dv = next(grad_iter) if need_v else None
        return dq, dk, dv, None, None, None, None


def _run_bsa_nvfp4(q, k, v, selection, block_q, block_kv, scale):
    if block_q != block_kv:
        raise NotImplementedError("bsa_nvfp4 uses one block size for Q and KV.")
    if block_q not in (64, 128):
        raise ValueError(f"bsa_nvfp4 supports block_size 64 or 128, got {block_q}.")
    bwd_executor = _default_nvfp4_bwd_executor(q, k, block_q)
    return _BsaNvfp4BlockSparse.apply(q, k, v, selection, block_q, scale, bwd_executor)


_EXECUTORS = {
    "sdpa": _run_sdpa,
    "flex": _run_flex,
    "fa4": _run_fa4,
    "cudnn": _run_cudnn,
    "bsa_nvfp4": _run_bsa_nvfp4,
}


def block_sparse_attention(q, k, v, selection, block_q, block_kv, scale, executor="flex"):
    """Attention of BSHD ``q, k, v`` restricted to the key blocks ``selection[b, h, q_block]`` selects."""
    return _EXECUTORS[executor](q, k, v, selection, block_q, block_kv, scale)


# ================================================================================================= routing
def _topk_selection(scores: torch.Tensor, fraction: float) -> torch.Tensor:
    keep = max(1, math.floor(fraction * scores.shape[-1]))
    index = scores.topk(keep, dim=-1).indices
    return torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, index, True)


def _mass_selection(scores: torch.Tensor, mass: float, max_fraction: float) -> torch.Tensor:
    probs = scores.softmax(-1)
    sorted_probs, order = probs.sort(dim=-1, descending=True)
    before = sorted_probs.cumsum(-1) - sorted_probs  # mass of the strictly better blocks
    keep_sorted = before < mass
    cap = max(1, math.floor(max_fraction * scores.shape[-1]))
    keep_sorted[..., cap:] = False
    keep_sorted[..., 0] = True
    return torch.zeros_like(keep_sorted).scatter_(-1, order, keep_sorted)


# ================================================================================================= backends
_STATE: contextvars.ContextVar[_ForwardState | None] = contextvars.ContextVar(
    "h3_qad_sparse_attention_state", default=None
)


@dataclasses.dataclass
class _ForwardState:
    layout: SparseLayout | None
    ssa_sparse: bool = True
    training: bool = False


def _in_backward() -> bool:
    return torch._C._current_graph_task_id() != -1


class _SparseKernel:
    """The attention-grill kernel of one student module for a block-sparse backend."""

    def __init__(self, controller: AttentionController, name: str):
        self.controller, self.name = controller, name

    def __call__(
        self, query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None
    ):
        if attn_mask is not None or dropout_p or is_causal:
            raise NotImplementedError("Sparse H3 attention expects unmasked, non-causal attention.")
        state = _STATE.get()
        if state is None or state.layout is None:
            raise RuntimeError(
                f"{self.name}: sparse attention ran outside AttentionController.scope()."
            )
        cfg, layout = self.controller.config, state.layout
        if query.shape[1] != layout.num_tokens:
            raise RuntimeError(
                f"{self.name}: {query.shape[1]} tokens, layout has {layout.num_tokens}."
            )
        scale = query.shape[-1] ** -0.5 if scale is None else scale
        order = layout.order
        q, k, v = (t.index_select(1, order) for t in (query, key, value))
        q_mean, k_mean = _block_means(q, layout.block_q), _block_means(k, layout.block_kv)
        scores = (q_mean @ k_mean.transpose(-1, -2)) * scale  # [B, H, nQ, nKV] fp32
        if cfg.backend == "bsa":
            selection = _mass_selection(scores, cfg.kv_mass, cfg.max_density)
        else:
            selection = _topk_selection(scores, cfg.density)
        selection = selection | layout.forced_kv_blocks
        selection[:, :, layout.forced_q_blocks] = True
        self.controller.record_density(self.name, selection)

        if cfg.backend == "bsa" and cfg.query_keep < 1.0:
            out = self._pruned_queries(q, k, v, selection, layout, scale)
        else:
            out = block_sparse_attention(
                q, k, v, selection, layout.block_q, layout.block_kv, scale, cfg.executor
            )
        if cfg.backend == "vsa" and cfg.coarse:
            coarse = scores.softmax(-1) @ _block_means(v, layout.block_kv)  # [B, H, nQ, D]
            coarse = coarse.masked_fill(
                layout.forced_q_blocks[:, None], 0.0
            )  # forced rows stay exact
            coarse = coarse.transpose(1, 2).repeat_interleave(layout.block_q, dim=1)[
                :, : q.shape[1]
            ]
            out = out + coarse.to(out.dtype)
        if cfg.backend == "ssa" and state.training:
            out = self._ssa(q, k, v, out, scale, state)
        if _CHECK_FINITE and not bool(torch.isfinite(out).all()):
            counts = selection.sum(-1)
            raise FloatingPointError(
                f"{self.name}: non-finite {cfg.backend}/{cfg.executor} output; inputs finite "
                f"{[bool(torch.isfinite(t).all()) for t in (q, k, v)]}, tokens {q.shape[1]}, key blocks per "
                f"query block {int(counts.min())}-{int(counts.max())}, grad {torch.is_grad_enabled()}"
            )
        return out.index_select(1, layout.inverse)

    def _ssa(self, q, k, v, sparse, scale, state):
        full = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale
        ).transpose(1, 2)
        cfg = self.controller.config
        norm = full.detach().float().pow(2).mean().clamp_min(1e-12)
        sparsity = (full.float() - sparse.detach().float()).pow(2).mean() / norm
        commit = (sparse.float() - full.detach().float()).pow(2).mean() / norm
        loss = cfg.ssa_sparsity_weight * sparsity + cfg.ssa_commit_weight * commit
        # A checkpoint recompute runs the same ops (it must save the same tensors) but adds no second loss.
        if not _in_backward():
            self.controller.add_aux_loss(self.name, loss)
        return sparse if state.ssa_sparse else full

    def _pruned_queries(self, q, k, v, selection, layout, scale):
        """BSA query pruning: per block, the ``query_keep`` least redundant queries attend; the rest copy."""
        cfg = self.controller.config
        block = layout.block_q
        kept = round(block * cfg.query_keep)
        if kept < 16 or kept % 16:
            raise ValueError(f"query_keep * block_size = {kept} must be a multiple of 16.")
        batch, tokens, heads, dim = q.shape
        pad = (-tokens) % block
        blocks = F.pad(q, (0, 0, 0, 0, 0, pad)).view(batch, -1, block, heads, dim)
        unit = F.normalize(blocks.float(), dim=-1)
        redundancy = (unit * F.normalize(unit.mean(2, keepdim=True), dim=-1)).sum(
            -1
        )  # [B, nQ, b, H]
        keep = redundancy.topk(kept, dim=2, largest=False).indices.sort(dim=2).values
        gather = keep[..., None].expand(-1, -1, -1, -1, dim)
        compact = blocks.gather(2, gather).reshape(batch, -1, heads, dim)
        out = block_sparse_attention(
            compact, k, v, selection, kept, layout.block_kv, scale, cfg.executor
        )
        out = out.view(batch, -1, kept, heads, dim)
        kept_unit = unit.gather(2, gather)
        nearest = torch.einsum("bnihd,bnjhd->bnhij", unit, kept_unit).argmax(-1)  # [B, nQ, H, b]
        nearest = nearest.permute(0, 1, 3, 2)[..., None].expand(-1, -1, -1, -1, dim)
        return out.gather(2, nearest).reshape(batch, -1, heads, dim)[:, :tokens]


# =============================================================================================== controller
class AttentionController:
    """Installs one backend on the student, keeps its dense / sparse switch and its per-forward state."""

    def __init__(
        self, transformer: nn.Module, config: AttentionConfig, routing: ForcedDenseRouting
    ):
        self.transformer, self.config, self.routing = transformer, config, routing
        self.modules: OrderedDict[str, Any] = OrderedDict()  # name -> processor
        self.sparse_backends: dict[str, Any] = {}
        self.dense_backends: dict[str, Any] = {}
        self.ignored: list[str] = []
        self.grill_report = None
        self.sparse = True
        self._state = _ForwardState(layout=None)
        self._aux: list[torch.Tensor] = []
        self._density: dict[str, list[torch.Tensor]] = {}
        self.collect_density = False

    # --------------------------------------------------------------------------------------------- install
    def install(self) -> dict:
        cfg = self.config
        if cfg.backend == "dense":
            return self.metadata()
        if cfg.backend == "grill":
            assert cfg.recipe is not None  # validate() requires it
            self.grill_report = replace_student_attention(
                self.transformer, cfg.recipe, cfg.calibration, cfg.ignore,
                cfg.expected_replaced, cfg.expected_ignored,
            )  # fmt: skip
            replaced, self.ignored = (
                list(self.grill_report.replaced),
                list(self.grill_report.ignored),
            )
        else:
            replaced = self._install_block_sparse()
        for name in replaced:
            processor = self.transformer.get_submodule(name).processor
            self.modules[name] = processor
            self.sparse_backends[name] = processor._attention_backend
            saved = getattr(processor, "_grill_saved_backend", None)
            self.dense_backends[name] = cfg.dense_backend or saved
        return self.metadata()

    def _install_block_sparse(self) -> list[str]:
        cfg = self.config
        names, ignored = [], []
        for name, module in self.transformer.named_modules():
            if not hasattr(getattr(module, "processor", None), "_attention_backend"):
                continue
            (ignored if any(fnmatch.fnmatchcase(name, p) for p in cfg.ignore) else names).append(
                name
            )
        counts = (len(names), len(ignored))
        if (cfg.expected_replaced is not None and counts[0] != cfg.expected_replaced) or (
            cfg.expected_ignored is not None and counts[1] != cfg.expected_ignored
        ):
            raise RuntimeError(
                f"{cfg.backend}: {counts[0]} attention modules to replace and {counts[1]} ignored; expected "
                f"{cfg.expected_replaced} / {cfg.expected_ignored}."
            )
        kernels = {}
        for index, name in enumerate(names):
            kernel = f"h3-qad-{cfg.backend}-{os.getpid()}-{id(self)}-{index}"
            register_kernel(kernel)(_SparseKernel(self, name))
            kernels[name] = kernel
        installed = install_diffusers_backends()
        for name, kernel in kernels.items():
            if installed.get(kernel) != f"grill-{kernel}":
                raise RuntimeError(
                    f"attention-grill did not install a Diffusers backend for {kernel}."
                )
            report = attention_grill.replace(self.transformer.get_submodule(name), type=kernel)
            if report.replaced != [""]:
                attention_grill.restore(self.transformer)
                raise RuntimeError(f"{cfg.backend} backend not installed on {name}: {report}")
        self.ignored = ignored
        return names

    def remove(self) -> None:
        if self.modules:
            attention_grill.restore(self.transformer)
            self.modules.clear()

    # -------------------------------------------------------------------------------------------- schedule
    def sparse_for(self, *, evaluation_index: int | None = None, step: int | None = None) -> bool:
        """Whether a student forward at this sampler evaluation / training step runs the sparse backend."""
        cfg = self.config
        if cfg.backend == "dense":
            return False
        if step is not None and step < cfg.dense_until_step:
            return False
        return not (evaluation_index is not None and evaluation_index in cfg.dense_evaluations)

    def training_evaluations(self, num_evaluations: int) -> list[int] | None:
        """Evaluations to draw training examples from (dense ones are dropped unless asked for)."""
        cfg = self.config
        outside = [i for i in cfg.dense_evaluations if i >= num_evaluations]
        if outside:
            raise ValueError(
                f"dense_evaluations {outside} >= the sampler's {num_evaluations} evaluations."
            )
        if cfg.train_dense_evaluations or not cfg.dense_evaluations:
            return None
        kept = [i for i in range(num_evaluations) if i not in cfg.dense_evaluations]
        if not kept:
            raise ValueError("Every evaluation is dense: nothing to train.")
        return kept

    def set_sparse(self, sparse: bool) -> None:
        self.sparse = bool(sparse)
        backends = self.sparse_backends if self.sparse else self.dense_backends
        for name, processor in self.modules.items():
            processor._attention_backend = backends[name]

    def select(self, *, evaluation_index: int | None = None, step: int | None = None) -> bool:
        sparse = self.sparse_for(evaluation_index=evaluation_index, step=step)
        self.set_sparse(sparse)
        return sparse

    # ------------------------------------------------------------------------------------- per forward state
    def prepare(self, layout: H3Layout, *, training: bool = False, generator=None) -> None:
        """Bind one packed sequence: the forced selection, the token order and SSA's mode of this step."""
        query, kv = self.routing.select(layout)
        cfg = self.config
        sparse_layout = None
        if cfg.backend in BLOCK_SPARSE_BACKENDS:
            sparse_layout = build_sparse_layout(
                layout, query, kv, cfg.tile, cfg.block_size, cfg.kv_block
            )
        ssa_sparse = True
        if cfg.backend == "ssa" and training:
            draw = torch.rand((), generator=generator) if generator is not None else torch.rand(())
            ssa_sparse = bool(draw < cfg.ssa_sparse_probability)
        self._state = _ForwardState(layout=sparse_layout, ssa_sparse=ssa_sparse, training=training)

    @contextlib.contextmanager
    def _enter(self, state: _ForwardState) -> Iterator[None]:
        token = _STATE.set(state)
        try:
            yield
        finally:
            _STATE.reset(token)

    @contextlib.contextmanager
    def _both(self, routing_context, state: _ForwardState) -> Iterator[None]:
        with routing_context, self._enter(state):
            yield

    def scope(self) -> contextlib.AbstractContextManager:
        """Context of a student forward (grill's forced rows + this controller's state)."""
        return self._both(self.routing.scope(), self._state)

    def checkpoint_context_fn(self):
        """``context_fn`` for non-reentrant checkpointing: forward and recompute see the same state."""
        forward_routing, recompute_routing = self.routing.checkpoint_context_fn()
        state = self._state
        return self._both(forward_routing, state), self._both(recompute_routing, state)

    # -------------------------------------------------------------------------------------- losses / stats
    def add_aux_loss(self, name: str, loss: torch.Tensor) -> None:
        self._aux.append(loss)

    def aux_loss(self) -> torch.Tensor | None:
        """Sum of the per-layer auxiliary losses of the last forward (SSA alignment), or None."""
        if not self._aux:
            return None
        return torch.stack(self._aux).sum()

    def clear(self) -> None:
        self._aux.clear()

    def record_density(self, name: str, selection: torch.Tensor) -> None:
        if self.collect_density and not _in_backward():
            self._density.setdefault(name, []).append(selection.float().mean().detach())

    def density_report(self, reset: bool = True) -> dict | None:
        if not self._density:
            return None
        per_module = {name: float(torch.stack(v).mean()) for name, v in self._density.items()}
        report = {
            "modules": len(per_module),
            "block_density": sum(per_module.values()) / len(per_module),
        }
        if reset:
            self._density.clear()
        return report

    # -------------------------------------------------------------------------------------------- metadata
    def metadata(self) -> dict:
        cfg = self.config
        metadata = {
            "backend": cfg.backend,
            "config": cfg.to_dict(),
            "replaced": list(self.modules),
            "ignored": list(self.ignored),
            "forced_dense": self.routing.describe(),
            "schedule": {
                "dense_evaluations": list(cfg.dense_evaluations),
                "dense_until_step": cfg.dense_until_step,
                "dense_backend": cfg.dense_backend,
            },
        }
        if self.grill_report is not None:
            metadata["grill"] = grill_metadata(
                self.grill_report, cfg.recipe, cfg.calibration, self.routing.describe()
            )
        return metadata


class EvaluationSchedule:
    """Applies the dense / sparse schedule at every sampler call (inference): ``PDDSamplerArm`` listener."""

    def __init__(self, controller: AttentionController):
        self.controller = controller

    def __call__(self, evaluation_index: int) -> None:
        self.controller.select(evaluation_index=evaluation_index)


class AttentionHook:
    """Binds every pipeline transformer call to its layout and the controller's state (inference)."""

    def __init__(self, transformer: nn.Module, controller: AttentionController):
        self.controller = controller
        self._stack: contextlib.ExitStack | None = None
        self._handles = (
            transformer.register_forward_pre_hook(self._enter, with_kwargs=True),
            transformer.register_forward_hook(self._exit, always_call=True),
        )

    def _enter(self, _module, _args, kwargs):
        self.controller.prepare(layout_from_transformer_kwargs(kwargs))
        self._stack = contextlib.ExitStack()
        self._stack.enter_context(self.controller.scope())

    def _exit(self, _module, _args, _output):
        if self._stack is not None:
            self._stack.close()
            self._stack = None

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()


def checkpoint_transformer_blocks(transformer: nn.Module, context_fn) -> None:
    """Wrap every ``transformer_blocks`` entry in a non-reentrant checkpoint whose recompute re-enters ``context_fn``.

    Apply after the backend is installed (ignore patterns match unwrapped names) and before ``fully_shard``.
    """
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        checkpoint_wrapper,
    )

    blocks = transformer.transformer_blocks
    for index, block in enumerate(blocks):
        blocks[index] = checkpoint_wrapper(
            block, checkpoint_impl=CheckpointImpl.NO_REENTRANT, context_fn=context_fn
        )


# ================================================================================================ export
ATTENTION_JSON = "attention/attention.json"


def write_attention_metadata(directory, metadata: dict):
    """``<adapter>/attention/attention.json``: backend, its config, scope, forced policy and schedule."""
    import json
    from pathlib import Path

    path = Path(directory) / ATTENTION_JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def config_from_metadata(metadata: dict, **overrides: Any) -> AttentionConfig:
    """The trained attention config of an ``attention.json``; the replaced / ignored scope is pinned."""
    raw = dict(metadata["config"])
    raw["ignore"] = list(metadata["ignored"])
    raw["expected_replaced"] = len(metadata["replaced"])
    raw["expected_ignored"] = len(metadata["ignored"])
    raw.update({k: v for k, v in overrides.items() if v is not None})
    return AttentionConfig.from_dict(raw)
