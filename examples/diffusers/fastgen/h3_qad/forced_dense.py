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

"""Forced-exact Sol rows and columns on the MiniMax-H3 packed layout.

attention-grill routes Sol blocks with its router and then unions in the blocks of any token positions forced
exact: ``force_dense_sol_query_tokens`` makes whole query rows exact, ``force_dense_sol_kv_tokens`` makes key
columns exact for every query. Positions are mapped to Q64 / KV64 blocks by ``index // 64``.

Every QAD recipe here forces the text and audio query rows; a recipe may add whole video frames on the KV side
(``kv_frames``, e.g. ``(0, -1)`` for first + last frame) and, optionally, on the query side (``q_frames``). Keyframe
rows of I2V / FL2V follow the frame they are anchored to.

The contexts are ContextVars, which a non-reentrant activation-checkpoint recompute does not see. The attention
backward restores its own route from a snapshot, but the recomputed attention output that feeds the rest of the
block would come from a different route, so the recompute must re-enter the same selection: pass
:meth:`ForcedDenseRouting.checkpoint_context_fn` as the checkpoint ``context_fn``.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import attention_grill
import torch

from .layout import H3Layout, build_layout

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence


def frame_token_indices(layout: H3Layout, frame: int) -> list[torch.Tensor]:
    """Sequence positions of one target latent frame (negative counts from the end) and of its keyframe rows."""
    rows = layout.rows_per_frame
    num_condition = layout.num_condition_video_rows
    condition, target = layout.video_indices[:num_condition], layout.video_indices[num_condition:]
    num_frames = target.numel() // rows
    if not -num_frames <= frame < num_frames:
        raise IndexError(f"Frame {frame} is outside a {num_frames}-frame video.")
    frame %= num_frames
    parts = [target[frame * rows : (frame + 1) * rows]]
    for slot, anchor in enumerate(layout.keyframe_anchors):
        if (anchor == "first" and frame == 0) or (anchor == "last" and frame == num_frames - 1):
            parts.append(condition[slot * rows : (slot + 1) * rows])
    return parts


def forced_indices(
    layout: H3Layout, kv_frames: Sequence[int] = (), q_frames: Sequence[int] = ()
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(query_positions, kv_positions)`` to force exact: text + audio query rows, plus the requested frames."""
    query = [layout.text_indices, layout.audio_indices]
    query += [part for frame in q_frames for part in frame_token_indices(layout, frame)]
    kv = [part for frame in kv_frames for part in frame_token_indices(layout, frame)]
    kv_indices = torch.cat(kv) if kv else layout.video_indices.new_empty(0)
    return torch.cat(query), kv_indices


@contextlib.contextmanager
def _forced(query: torch.Tensor, kv: torch.Tensor) -> Iterator[None]:
    with (
        attention_grill.force_dense_sol_query_tokens(query),
        attention_grill.force_dense_sol_kv_tokens(kv),
    ):
        yield


class ForcedDenseRouting:
    """The forced selection of the current example, for the student forward and its checkpoint recompute."""

    def __init__(self, kv_frames: Sequence[int] = (), q_frames: Sequence[int] = ()):
        self.kv_frames = tuple(int(frame) for frame in kv_frames)
        self.q_frames = tuple(int(frame) for frame in q_frames)
        self._selection: tuple[torch.Tensor, torch.Tensor] | None = None

    def select(self, layout: H3Layout) -> tuple[torch.Tensor, torch.Tensor]:
        self._selection = forced_indices(layout, self.kv_frames, self.q_frames)
        return self._selection

    def _current(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._selection is None:
            raise RuntimeError(
                "ForcedDenseRouting.select(layout) must run before the student forward."
            )
        return self._selection

    def scope(self) -> contextlib.AbstractContextManager:
        """Context to run the student forward in."""
        return _forced(*self._current())

    def checkpoint_context_fn(self):
        """``context_fn`` for non-reentrant checkpointing: the same selection for forward and recompute.

        It is called during the original forward, so the selection it binds is that of the example being
        trained even when the recompute runs after :meth:`select` moved on.
        """
        query, kv = self._current()
        return _forced(query, kv), _forced(query, kv)

    def describe(self) -> dict:
        return {
            "query": ["text", "audio"],
            "q_frames": list(self.q_frames),
            "kv_frames": list(self.kv_frames),
        }


def _keyframe_anchor_times(num_text_tokens: int, num_latent_frames: int) -> dict[str, float]:
    """Rotary times the pipeline's layout gives a ``first`` / ``last`` keyframe block, from the layout itself.

    The last keyframe is the last *pixel* frame: it sits past the last latent frame's time, not on it.
    """
    layout = build_layout(
        torch.ones(num_text_tokens, dtype=torch.long), num_latent_frames, 2, 2, 1, ("first", "last")
    )
    first, last = layout.video_indices[:2].tolist()  # one row per frame on a 2 x 2 latent
    return {
        "first": float(layout.position_ids[first, 0]),
        "last": float(layout.position_ids[last, 0]),
    }


def layout_from_transformer_kwargs(kwargs: dict) -> H3Layout:
    """Recover the :class:`H3Layout` of one pipeline transformer call from its keyword arguments.

    Keyframe rows lead ``video_indices`` and are pinned at the keyframe noise level, so they are the video rows
    whose timestep differs from the generated rows'; every frame shares one ``(h, w)`` grid, which gives the rows
    per frame; each keyframe block's anchor is read back from its rotary time.
    """
    position_ids, video_indices = kwargs["position_ids"], kwargs["video_indices"]
    row_timesteps = kwargs["timestep"][kwargs["timestep_indices"]][video_indices]
    is_condition = row_timesteps != row_timesteps[-1]
    num_condition = int(is_condition.sum())
    if not bool(is_condition[:num_condition].all()):
        raise ValueError("Keyframe rows must lead the video rows.")
    coordinates = position_ids[video_indices].double()
    rows_per_frame = torch.unique(coordinates[:, 1:], dim=0).shape[0]
    num_target = video_indices.numel() - num_condition
    if num_target % rows_per_frame or num_condition % rows_per_frame:
        raise ValueError(
            f"{video_indices.numel()} video rows do not split into {rows_per_frame}-row frames."
        )
    expected = _keyframe_anchor_times(kwargs["text_indices"].numel(), num_target // rows_per_frame)
    anchors = []
    for block in range(num_condition // rows_per_frame):
        time = float(coordinates[block * rows_per_frame, 0])
        # The pipeline sums the last anchor's time in its own order: compare to 1e-6, first match wins.
        matches = [name for name, value in expected.items() if abs(time - value) < 1e-6]
        if not matches:
            raise ValueError(
                f"Keyframe block {block} at time {time} is neither a first nor a last keyframe."
            )
        anchors.append(matches[0])
    return H3Layout(
        position_ids=position_ids,
        token_tags=kwargs["token_tags"],
        video_indices=video_indices,
        audio_indices=kwargs["audio_indices"],
        text_indices=kwargs["text_indices"],
        num_condition_video_rows=num_condition,
        num_condition_audio_rows=0,
        rows_per_frame=rows_per_frame,
        keyframe_anchors=tuple(anchors),
    )


class ForcedDenseHook:
    """Enters the forced-exact selection around every call of a pipeline's transformer (inference)."""

    def __init__(self, transformer: torch.nn.Module, routing: ForcedDenseRouting):
        self.routing = routing
        self._stack: contextlib.ExitStack | None = None
        self._handles = (
            transformer.register_forward_pre_hook(self._enter, with_kwargs=True),
            transformer.register_forward_hook(self._exit, always_call=True),
        )

    def _enter(self, _module, _args, kwargs):
        self.routing.select(layout_from_transformer_kwargs(kwargs))
        self._stack = contextlib.ExitStack()
        self._stack.enter_context(self.routing.scope())

    def _exit(self, _module, _args, _output):
        if self._stack is not None:
            self._stack.close()
            self._stack = None

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()


def checkpoint_transformer_blocks(
    transformer: torch.nn.Module, routing: ForcedDenseRouting
) -> None:
    """Wrap every ``transformer_blocks`` entry in a non-reentrant checkpoint that re-enters ``routing``.

    Apply after ``attention_grill.replace`` (its ignore patterns match unwrapped names) and before
    ``fully_shard``, the checkpoint-then-shard order FSDP2 is used with. The KD hooks on
    ``transformer_blocks.<i>`` then sit on the wrapper, which a recompute does not re-enter.
    """
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        checkpoint_wrapper,
    )

    blocks = transformer.transformer_blocks
    for index, block in enumerate(blocks):
        blocks[index] = checkpoint_wrapper(
            block,
            checkpoint_impl=CheckpointImpl.NO_REENTRANT,
            context_fn=routing.checkpoint_context_fn,
        )
