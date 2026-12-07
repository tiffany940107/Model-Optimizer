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

"""ModelOpt knowledge-distillation controller for MiniMax-H3 QAD.

Objective (as in the reference H3 PAI QAD config): the relative MSE of the student's video and audio velocities
against the BF16 teacher's, plus the cosine distance of selected transformer-block outputs.

The controller is ``mtd.convert`` applied to a parameter-free delegate rather than to the transformer, so the
(FSDP-sharded) student and teacher keep their own module trees and state dicts; the delegate only routes
``get_submodule`` to the live models for the layerwise hooks.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

import modelopt.torch.distill as mtd
from modelopt.torch.distill.loss_balancers import STUDENT_LOSS_KEY

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class H3OutputDelegate(nn.Module):
    """Calls a MiniMax-H3 transformer and returns ``(video_velocity, audio_velocity)``.

    The wrapped model is stored outside ``nn.Module._modules`` so the controller holds no parameters and its
    ``state_dict`` duplicates neither model; ``get_submodule`` still resolves layer paths on the live model.
    """

    def __init__(self, target: nn.Module):
        super().__init__()
        self.__dict__["_h3_target"] = target

    @property
    def target(self) -> nn.Module:
        return self.__dict__["_h3_target"]

    def forward(self, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        kwargs["return_dict"] = False
        video, audio = self.target(**kwargs)
        return video, audio

    def get_submodule(self, target: str) -> nn.Module:
        return self if target == "" else self.target.get_submodule(target)


def relative_mse(student: torch.Tensor, teacher: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """``|s - t|^2 / |t|^2`` per batch item, in float32, averaged over the batch."""
    student, teacher = student.float(), teacher.float()
    error = (student - teacher).square().flatten(1).sum(1)
    scale = teacher.square().flatten(1).sum(1).clamp_min(eps)
    return (error / scale).mean()


class H3JointRelativeMSE(nn.modules.loss._Loss):
    """Weighted video + audio relative MSE of the transformer outputs; keeps the detached terms for logging."""

    def __init__(self, video_weight: float = 1.0, audio_weight: float = 1.0):
        super().__init__()
        self.video_weight = float(video_weight)
        self.audio_weight = float(audio_weight)
        self.last_terms: dict[str, float] = {}

    def forward(self, student_output, teacher_output) -> torch.Tensor:
        (student_video, student_audio), (teacher_video, teacher_audio) = (
            student_output,
            teacher_output,
        )
        video = relative_mse(student_video, teacher_video)
        audio = relative_mse(student_audio, teacher_audio)
        self.last_terms = {"video_rel_mse": video.detach(), "audio_rel_mse": audio.detach()}
        return self.video_weight * video + self.audio_weight * audio


def _cosine_distance(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    return (1.0 - F.cosine_similarity(student.float(), teacher.float(), dim=-1)).mean()


class HiddenCosineDistance(nn.modules.loss._Loss):
    """``1 - cos`` over channels, averaged over every row of the packed sequence, in float32.

    The float32 copies of a ``(1, 83K, 5376)`` block output are ~1.8 GB each; under autograd they are
    recomputed in backward instead of being saved.
    """

    def forward(self, student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and student.requires_grad:
            return checkpoint(_cosine_distance, student, teacher.detach(), use_reentrant=False)
        return _cosine_distance(student, teacher)


class WeightedSumBalancer(mtd.DistillationLossBalancer):
    """Fixed weights over the KD terms in criterion order; a zero weight skips its term entirely."""

    def __init__(self, weights: Sequence[float]):
        super().__init__()
        self.weights = tuple(float(weight) for weight in weights)

    def forward(self, loss: dict[str, torch.Tensor]) -> torch.Tensor:
        terms = [value for key, value in loss.items() if key != STUDENT_LOSS_KEY]
        if STUDENT_LOSS_KEY in loss or len(terms) != len(self.weights):
            raise RuntimeError(
                f"Expected {len(self.weights)} KD terms and no task loss, got {list(loss)}."
            )
        total = None
        for weight, term in zip(self.weights, terms):
            if weight != 0.0:
                total = weight * term if total is None else total + weight * term
        if total is None:
            raise RuntimeError("Every KD term has weight zero.")
        return total


@dataclasses.dataclass
class H3KDController:
    """The converted ModelOpt model plus the bookkeeping the trainer logs."""

    model: nn.Module
    names: tuple[str, ...]
    balancer: WeightedSumBalancer
    output_loss: H3JointRelativeMSE

    def __call__(self, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Teacher forward (no grad), then student forward, capturing every configured output."""
        return self.model(**kwargs)

    def loss(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Total loss and its detached terms; consumes (and clears) the captured outputs."""
        terms = self.model.compute_kd_loss(skip_balancer=True)
        total = self.balancer(terms)
        logged = {name: value.detach() for name, value in zip(self.names, terms.values())}
        logged.update(self.output_loss.last_terms)
        return total, logged

    def clear(self) -> None:
        """Drop captures; needed after backward because checkpoint recompute re-fires the student hooks."""
        for student_layer, teacher_layer in self.model._layers_to_loss:
            student_layer._intermediate_output = None
            teacher_layer._intermediate_output = None


def build_kd_controller(
    student: nn.Module,
    teacher: nn.Module,
    *,
    video_weight: float = 1.0,
    audio_weight: float = 1.0,
    layer_indices: Sequence[int] = (0, 24, 49),
    layer_weight: float = 3.0,
) -> H3KDController:
    """KD controller: output relative MSE + block-output cosine distance.

    ``layer_weight`` multiplies the *mean* cosine distance over ``layer_indices`` (each block gets
    ``layer_weight / len(layer_indices)``), the convention of the Qwen-Image QAD example's blockwise loss.
    """
    num_blocks = len(student.transformer_blocks)
    if len(teacher.transformer_blocks) != num_blocks:
        raise ValueError("Student and teacher have different block counts.")
    bad = [index for index in layer_indices if not 0 <= index < num_blocks]
    if bad:
        raise ValueError(f"Layer indices {bad} are outside [0, {num_blocks}).")

    output_loss = H3JointRelativeMSE(video_weight, audio_weight)
    criterion: dict[tuple[str, str], nn.Module] = {("", ""): output_loss}
    names = ["output_rel_mse"]
    weights = [1.0]
    for index in layer_indices:
        layer = f"transformer_blocks.{index}"
        criterion[(layer, layer)] = HiddenCosineDistance()
        names.append(f"block{index}_cosine")
        weights.append(float(layer_weight) / len(layer_indices))

    balancer = WeightedSumBalancer(weights)
    model = mtd.convert(
        H3OutputDelegate(student),
        mode=[
            (
                "kd_loss",
                {
                    "teacher_model": H3OutputDelegate(teacher),
                    "criterion": criterion,
                    "loss_balancer": balancer,
                    "expose_minimal_state_dict": True,
                },
            )
        ],
    )
    return H3KDController(
        model=model, names=tuple(names), balancer=balancer, output_loss=output_loss
    )


def mean_across_ranks(
    values: Mapping[str, torch.Tensor | float], device: torch.device
) -> dict[str, float]:
    """All-reduce-mean a dict of scalars (identity without ``torch.distributed``); every rank must call it
    with the same keys. ``device`` is where the collective runs (the CUDA device under NCCL)."""
    keys = sorted(values)
    stacked = torch.stack(
        [torch.as_tensor(values[key], dtype=torch.float32).to(device) for key in keys]
    )
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(stacked)
        stacked /= torch.distributed.get_world_size()
    return dict(zip(keys, stacked.tolist()))
