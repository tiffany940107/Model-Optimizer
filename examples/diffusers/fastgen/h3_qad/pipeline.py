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

"""Shared plumbing of the calibration, data-generation and inference scripts.

Each script runs the Diffusers MiniMax-H3 modular pipeline with the PAI PDD adapter, one full pipeline per GPU,
and splits its prompts across ranks when launched with ``torchrun``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch

from .pdd_lora import (
    PDDEvaluationPlans,
    PDDSamplerArm,
    inject_pdd_adapter,
    load_pdd_checkpoint,
    load_pdd_weights,
)


@dataclass(frozen=True)
class Rank:
    rank: int
    world_size: int
    device: torch.device

    @property
    def distributed(self) -> bool:
        return self.world_size > 1


def init_rank() -> Rank:
    """One GPU per process; ``torch.distributed`` only under ``torchrun`` with more than one process."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if world_size > 1:
        torch.distributed.init_process_group("nccl", device_id=device)
    return Rank(int(os.environ.get("RANK", "0")), world_size, device)


@dataclass(frozen=True)
class Request:
    """One generation request: ``image`` / ``last_image`` make it a first-last-frame (fl2va) request."""

    id: str
    prompt: str
    seed: int
    image: str | None = None
    last_image: str | None = None

    @property
    def keyframe_anchors(self) -> tuple[str, ...]:
        return tuple(
            anchor for anchor, path in (("first", self.image), ("last", self.last_image)) if path
        )


def load_requests(path: str | Path, base_seed: int, limit: int | None = None) -> list[Request]:
    """``.jsonl`` rows ``{"id"?, "prompt", "seed"?, "image"?, "last_image"?}``, or ``.txt`` with one prompt per line."""
    path = Path(path)
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [
        json.loads(line) if path.suffix == ".jsonl" else {"prompt": line.strip()} for line in lines
    ]
    requests = [
        Request(
            id=str(row.get("id", f"{index:06d}")),
            prompt=row["prompt"],
            seed=int(row.get("seed", base_seed + index)),
            image=row.get("image"),
            last_image=row.get("last_image"),
        )
        for index, row in enumerate(rows[:limit])
    ]
    if len({request.id for request in requests}) != len(requests):
        raise ValueError(f"Duplicate ids in {path}.")
    return requests


def load_h3_pipeline(
    model_path: str, workflow: str, *, decode: bool, device: torch.device, reserve: str = "12GB"
):
    """The workflow's blocks (without the VAE decode when ``decode=False``) on bf16 components.

    Components are CPU-offloaded automatically (as in PAI's reference script) so the text encoder and the
    transformer share one GPU.
    """
    from diffusers import ComponentsManager
    from diffusers.modular_pipelines import MiniMaxH3Blocks

    blocks = MiniMaxH3Blocks().get_workflow(workflow)
    if not decode:
        for name in [name for name in blocks.sub_blocks if name.startswith("decode.")]:
            blocks.sub_blocks.pop(name)
    manager = ComponentsManager()
    manager.enable_auto_cpu_offload(device=str(device), memory_reserve_margin=reserve)
    pipeline = blocks.init_pipeline(model_path, components_manager=manager)
    pipeline.load_components(dtype=torch.bfloat16, pretrained_model_name_or_path=model_path)
    # Diffusers only logs a component that fails to load (e.g. the Qwen3-VL processor without torchvision).
    missing = sorted(
        spec.name
        for spec in blocks.expected_components
        if getattr(pipeline, spec.name, None) is None
    )
    if missing:
        raise RuntimeError(f"Pipeline components failed to load: {missing} (see the log above).")
    return pipeline


def attach_pdd(pipeline, checkpoint: str) -> PDDSamplerArm:
    """Inject + load the PDD adapter on ``pipeline.transformer`` and arm its heads on every sampler call."""
    state_dict, config = load_pdd_checkpoint(checkpoint)
    inject_pdd_adapter(pipeline.transformer, config)
    load_pdd_weights(pipeline.transformer, state_dict)
    pipeline.transformer.requires_grad_(False).eval()
    plans = PDDEvaluationPlans(config, pipeline.scheduler.shift, pipeline.audio_scheduler.shift)
    return PDDSamplerArm(pipeline.transformer, plans)


def load_image(path: str | None):
    if path is None:
        return None
    from PIL import Image

    return Image.open(path).convert("RGB")


def run_sampler(
    pipeline,
    arm: PDDSamplerArm,
    request: Request,
    *,
    height: int,
    width: int,
    num_frames: int,
    output,
):
    """One PDD generation; checks that the transformer ran exactly once per evaluation."""
    arm.reset()
    kwargs = {"prompt": request.prompt, "height": height, "width": width, "num_frames": num_frames}
    if request.image:
        kwargs["image"] = load_image(request.image)
    if request.last_image:
        kwargs["last_image"] = load_image(request.last_image)
    result = pipeline(
        **kwargs,
        num_inference_steps=len(arm.plans) + 1,
        generator=torch.Generator().manual_seed(request.seed),
        output=output,
    )
    if arm.calls != len(arm.plans):
        raise RuntimeError(
            f"The transformer ran {arm.calls} times; the PDD adapter expects {len(arm.plans)}."
        )
    return result
