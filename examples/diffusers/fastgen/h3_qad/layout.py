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

"""Packed MiniMax-H3 transformer inputs for one PDD evaluation.

Training must feed the transformer exactly what the Diffusers modular pipeline feeds it at inference, so the
layout, the per-row timesteps, the patchify order and the keyframe noising all call the pipeline's own helpers
instead of re-implementing them. MiniMax-H3 uses ``t = 1 - sigma`` (``t = 1`` is clean) and the forward process
``x_t = t * x_0 + (1 - t) * noise``.
"""

from __future__ import annotations

import dataclasses

import torch
from diffusers import MiniMaxH3Scheduler
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareLayoutStep,
    MiniMaxH3SetTimestepsStep,
    patchify_video_latents,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_AUDIO_TAG,
    MINIMAX_H3_VIDEO_TAG,
)

H3_PATCH_SIZE = (1, 2, 2)
H3_AUDIO_LATENT_CHANNELS = 32
# `MiniMaxH3ModularPipeline.keyframe_noise_aug`: keyframe rows are pinned at t = 0.999, not at 1.0.
H3_KEYFRAME_NOISE_AUG = 0.999


@dataclasses.dataclass(frozen=True)
class H3Layout:
    """Structure of one packed sequence: ``[text | keyframe rows | audio rows | video rows]``."""

    position_ids: torch.Tensor
    token_tags: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor
    num_condition_video_rows: int
    num_condition_audio_rows: int
    rows_per_frame: int
    keyframe_anchors: tuple[str, ...]

    @property
    def sequence_length(self) -> int:
        return int(self.position_ids.shape[0])

    def to(self, device: torch.device | str) -> H3Layout:
        tensors = {
            field.name: getattr(self, field.name).to(device)
            for field in dataclasses.fields(self)
            if torch.is_tensor(getattr(self, field.name))
        }
        return dataclasses.replace(self, **tensors)

    def transformer_kwargs(self) -> dict[str, torch.Tensor]:
        """The structural transformer arguments, named as ``MiniMaxH3Transformer3DModel.forward`` names them."""
        return {
            "token_tags": self.token_tags,
            "position_ids": self.position_ids,
            "video_indices": self.video_indices,
            "audio_indices": self.audio_indices,
            "text_indices": self.text_indices,
        }


def build_layout(
    text_token_tags: torch.Tensor,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int,
    keyframe_anchors: tuple[str, ...] = (),
) -> H3Layout:
    """Build the t2va / fl2va layout with the pipeline's ``MiniMaxH3PrepareLayoutStep.build_packed_sequence``."""
    keyframe_anchors = tuple(keyframe_anchors)
    (
        position_ids,
        token_tags,
        video_indices,
        audio_indices,
        text_indices,
        num_condition_video_rows,
        num_condition_audio_rows,
    ) = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        text_token_tags.cpu(),
        num_latent_frames,
        latent_height,
        latent_width,
        num_audio_latents,
        H3_PATCH_SIZE,
        MINIMAX_H3_AUDIO_CHANNELS,
        MINIMAX_H3_AUDIO_TAG,
        MINIMAX_H3_VIDEO_TAG,
        keyframe_anchors,
    )
    return H3Layout(
        position_ids=position_ids,
        token_tags=token_tags,
        video_indices=video_indices,
        audio_indices=audio_indices,
        text_indices=text_indices,
        num_condition_video_rows=int(num_condition_video_rows),
        num_condition_audio_rows=int(num_condition_audio_rows),
        rows_per_frame=(latent_height // H3_PATCH_SIZE[1]) * (latent_width // H3_PATCH_SIZE[2]),
        keyframe_anchors=keyframe_anchors,
    )


def pdd_evaluation_timesteps(
    num_evaluations: int, video_shift: float, audio_shift: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Video and audio timesteps of the ``num_evaluations`` transformer calls of the sampler.

    The pipeline runs ``num_inference_steps = num_evaluations + 1`` (the scheduler counts the terminal sigma), so
    the timesteps come from the same scheduler class and float32 arithmetic it uses.
    """
    timesteps = []
    for shift in (video_shift, audio_shift):
        scheduler = MiniMaxH3Scheduler(shift=float(shift))
        scheduler.set_timesteps(num_evaluations + 1)
        if scheduler.timesteps.numel() != num_evaluations:
            raise ValueError(
                f"shift={shift} collapses the {num_evaluations + 1}-point grid to "
                f"{scheduler.timesteps.numel()} evaluations."
            )
        timesteps.append(scheduler.timesteps.cpu())
    return timesteps[0], timesteps[1]


def row_timesteps(
    layout: H3Layout, video_timestep: float, audio_timestep: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(timestep, timestep_indices)`` exactly as ``MiniMaxH3SetTimestepsStep`` stages them for one step."""
    return MiniMaxH3SetTimestepsStep.build_row_timesteps(
        layout.video_indices,
        layout.audio_indices,
        layout.num_condition_video_rows,
        layout.num_condition_audio_rows,
        layout.text_indices.numel(),
        float(video_timestep),
        float(audio_timestep),
        max(float(video_timestep), H3_KEYFRAME_NOISE_AUG),
        1.0,
    )


def video_rows(latents: torch.Tensor) -> torch.Tensor:
    """``(C, F, H, W)`` or ``(1, C, F, H, W)`` video latents -> ``(rows, C * 4)`` rows, frame-major."""
    if latents.ndim == 4:
        latents = latents[None]
    return patchify_video_latents(latents.float(), H3_PATCH_SIZE)


def audio_rows(latents: torch.Tensor) -> torch.Tensor:
    """``(2, 32, N)`` audio latents -> ``(2 * N, 32)`` channel-major rows, as ``MiniMaxH3PrepareLatentsStep``."""
    return latents.float().permute(0, 2, 1).reshape(-1, H3_AUDIO_LATENT_CHANNELS)


def noise_to(
    clean: torch.Tensor, timestep: float, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Forward process ``x_t = t * x_0 + (1 - t) * noise`` in float32; ``1 - t`` stays in double precision."""
    noise = torch.randn(clean.shape, generator=generator, dtype=torch.float32, device=clean.device)
    return float(timestep) * clean.float() + (1.0 - float(timestep)) * noise


def keyframe_rows(
    condition_latents: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Noise ``(K, C, 1, H, W)`` keyframe latents to ``keyframe_noise_aug`` and patchify them, in packed order.

    Mirrors ``MiniMaxH3PrepareConditionLatentsStep``: ``scheduler.scale_noise`` with a float32 tensor timestep.
    """
    packed = []
    for condition in condition_latents:
        noise = torch.randn(
            condition.shape, generator=generator, dtype=torch.float32, device=condition.device
        )
        noised = MiniMaxH3Scheduler().scale_noise(
            condition.float(), torch.tensor(H3_KEYFRAME_NOISE_AUG), noise
        )
        packed.append(patchify_video_latents(noised[None], H3_PATCH_SIZE))
    return torch.cat(packed)


@dataclasses.dataclass
class H3Inputs:
    """One training / validation example at one PDD evaluation, ready for teacher and student."""

    transformer_kwargs: dict[str, torch.Tensor | bool]
    layout: H3Layout
    evaluation_index: int
    video_timestep: float
    audio_timestep: float


def make_inputs(
    *,
    video_latents: torch.Tensor,
    audio_latents: torch.Tensor,
    prompt_embeds: torch.Tensor,
    text_token_tags: torch.Tensor,
    evaluation_index: int,
    video_timesteps: torch.Tensor,
    audio_timesteps: torch.Tensor,
    generator: torch.Generator | None = None,
    condition_latents: torch.Tensor | None = None,
    keyframe_anchors: tuple[str, ...] = (),
    device: torch.device | str = "cpu",
) -> H3Inputs:
    """Noise one clean example to PDD evaluation ``evaluation_index`` and pack it.

    Args:
        video_latents: Clean ``(24, F, H, W)`` video latents.
        audio_latents: Clean ``(2, 32, N)`` audio latents.
        prompt_embeds: ``(T, 5120)`` text-encoder rows; ``text_token_tags`` is their ``(T,)`` modality tag.
        evaluation_index: Which of the sampler's transformer calls to reproduce, ``0 <= index < len(timesteps)``.
        condition_latents: Optional clean ``(K, 24, 1, H, W)`` keyframes, one per entry of ``keyframe_anchors``.
    """
    if not 0 <= evaluation_index < video_timesteps.numel():
        raise ValueError(
            f"evaluation_index {evaluation_index} is outside [0, {video_timesteps.numel()})."
        )
    num_keyframes = 0 if condition_latents is None else condition_latents.shape[0]
    if num_keyframes != len(keyframe_anchors):
        raise ValueError(f"{num_keyframes} keyframe latents for anchors {tuple(keyframe_anchors)}.")

    _, num_frames, latent_height, latent_width = video_latents.shape
    layout = build_layout(
        text_token_tags,
        num_frames,
        latent_height,
        latent_width,
        audio_latents.shape[-1],
        keyframe_anchors,
    )
    video_t = float(video_timesteps[evaluation_index])
    audio_t = float(audio_timesteps[evaluation_index])

    # Noise is drawn where the latents live (CPU from the data loader, so one CPU generator reproduces a run on
    # any device), in the pipeline's order: keyframes, then video, then audio.
    keyframes = None if condition_latents is None else keyframe_rows(condition_latents, generator)
    target_video = noise_to(video_rows(video_latents), video_t, generator)
    if keyframes is not None:
        target_video = torch.cat([keyframes, target_video])
    target_audio = noise_to(audio_rows(audio_latents), audio_t, generator)

    timestep, timestep_indices = row_timesteps(layout, video_t, audio_t)
    device = torch.device(device)
    layout = layout.to(device)
    kwargs: dict[str, torch.Tensor | bool] = {
        "hidden_states": target_video[None].to(device),
        "audio_hidden_states": target_audio[None].to(device),
        "encoder_hidden_states": prompt_embeds.to(device)[None],
        "timestep": timestep.to(device),
        "timestep_indices": timestep_indices.to(device),
        **layout.transformer_kwargs(),
        "return_dict": False,
    }
    return H3Inputs(kwargs, layout, evaluation_index, video_t, audio_t)
