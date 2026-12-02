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

"""Trainable PAI Parallel Decoding Distillation (PDD) adapter for MiniMax-H3.

PAI's PDD checkpoints (``alibaba-pai/MiniMax-H3-Acc-LoRAs``, arXiv 2607.26004) are a low-rank update of the
backbone plus the two output heads repeated once per interval of an ``N``-point time grid. Each sampler step fuses
one block of ``L`` heads into a single Euler velocity, so ``N / L`` transformer evaluations cover the trajectory.

This module keeps PAI's module names, parameter names, LoRA scaling and fused-head arithmetic, so a PAI checkpoint
loads here and an exported student loads back into PAI's inference ``apply_pdd_lora`` unchanged. Unlike PAI's
inference adapter it arms nothing with a forward hook: the caller selects the evaluation explicitly with
:func:`set_pdd_evaluation`, which is what training at a sampled evaluation needs.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

PDD_WEIGHTS_FILENAME = "pdd.safetensors"
PDD_CONFIG_FILENAME = "pdd_config.json"
_HEAD_NAMES = ("proj_out", "audio_proj_out")


@dataclasses.dataclass(frozen=True)
class PDDConfig:
    """``pdd_config.json``; the defaults are those of PAI's released 8-step adapters."""

    num_steps: int = 32
    block_size: int = 4
    rank: int = 64
    alpha: float = 64.0
    targets: tuple[str, ...] = (
        "to_q",
        "to_k",
        "to_v",
        "to_out.0",
        "ff.net.0.proj",
        "ff.net.2",
        "adaln_proj.linear",
    )

    def __post_init__(self):
        if self.block_size < 1 or self.num_steps % self.block_size:
            raise ValueError(
                f"pdd_num_steps={self.num_steps} must be divisible by pdd_block_size={self.block_size}."
            )

    @property
    def num_evaluations(self) -> int:
        return self.num_steps // self.block_size

    @classmethod
    def from_json(cls, path: str | Path | None) -> PDDConfig:
        """Read PAI's ``pdd_config.json``; a missing file means PAI's defaults, as in ``apply_pdd_lora``."""
        if path is None or not Path(path).is_file():
            return cls()
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
        targets = saved.get("lora_targets", ",".join(cls.targets))
        if isinstance(targets, str):
            targets = targets.split(",")
        return cls(
            num_steps=int(saved.get("pdd_num_steps", cls.num_steps)),
            block_size=int(saved.get("pdd_block_size", cls.block_size)),
            rank=int(saved.get("lora_rank", cls.rank)),
            alpha=float(saved.get("lora_alpha", cls.alpha)),
            targets=tuple(targets),
        )

    def to_json(self) -> dict:
        return {
            "pdd_num_steps": self.num_steps,
            "pdd_block_size": self.block_size,
            "lora_rank": self.rank,
            "lora_alpha": self.alpha,
            "lora_targets": ",".join(self.targets),
        }


def shifted_sigma(shift: float, sigma: torch.Tensor) -> torch.Tensor:
    return shift * sigma / (1 + (shift - 1) * sigma)


def pdd_time_grid(shift: float, num_steps: int) -> torch.Tensor:
    """Ascending grid ``0 = t_0 < ... < t_N = 1`` of one MiniMax-H3 schedule (float64, as PAI computes it)."""
    sigma = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float64)
    return 1.0 - shifted_sigma(shift, sigma)


def pdd_sampling_plan(step_sizes: torch.Tensor, start: int, block_size: int) -> torch.Tensor:
    """Weights of the heads whose mean velocity one Euler step over a block consumes."""
    plan = torch.zeros(1, step_sizes.shape[0], dtype=step_sizes.dtype, device=step_sizes.device)
    span = step_sizes[start : start + block_size].sum()
    plan[0, start : start + block_size] = step_sizes[start : start + block_size] / span
    return plan


class PDDParallelHead(nn.Module):
    """``N`` per-interval output heads in place of one final linear layer (PAI's ``MiniMaxH3ParallelHead``)."""

    def __init__(self, source: nn.Linear, num_steps: int):
        super().__init__()
        self.num_steps = num_steps
        self.in_features = source.in_features
        self.out_features = source.out_features
        self.weight = nn.Parameter(
            source.weight.detach()[None].repeat(num_steps, 1, 1).clone(), requires_grad=False
        )
        self.bias = (
            None
            if source.bias is None
            else nn.Parameter(
                source.bias.detach()[None].repeat(num_steps, 1).clone(), requires_grad=False
            )
        )
        plan = torch.zeros(1, num_steps)
        plan[0, 0] = 1.0
        self.register_buffer("plan", plan, persistent=False)

    def set_plan(self, plan: torch.Tensor) -> None:
        if plan.ndim != 2 or plan.shape[1] != self.num_steps:
            raise ValueError(
                f"A PDD plan must be `(num_directions, {self.num_steps})`, got {list(plan.shape)}."
            )
        self.plan = plan.to(device=self.plan.device, dtype=torch.float32)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        plan = self.plan.to(device=self.weight.device, dtype=self.weight.dtype)
        weight = torch.einsum("pn,noi->poi", plan, self.weight).flatten(0, 1)
        bias = None if self.bias is None else torch.einsum("pn,no->po", plan, self.bias).flatten()
        return F.linear(hidden_states, weight, bias)


class PDDLoRALinear(nn.Module):
    """Frozen ``nn.Linear`` plus ``y += (alpha / rank) * B A x`` with float32 factors (PAI's ``LoRALinear``)."""

    # Diffusers' AdaLN casts activations with `get_parameter_dtype(linear)`, which returns the first floating
    # parameter not listed here: the frozen base weight, not the float32 factors.
    _keep_in_fp32_modules = ["lora_down", "lora_up"]

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.scaling = alpha / rank
        self.lora_down = nn.Parameter(
            torch.empty(rank, base.in_features, dtype=torch.float32, device=base.weight.device)
        )
        self.lora_up = nn.Parameter(
            torch.zeros(base.out_features, rank, dtype=torch.float32, device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.lora_down, a=5**0.5)

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out = self.base(hidden_states)
        update = F.linear(
            F.linear(
                hidden_states,
                self.lora_down.to(device=hidden_states.device, dtype=hidden_states.dtype),
            ),
            self.lora_up.to(device=hidden_states.device, dtype=hidden_states.dtype),
        )
        return out + self.scaling * update.to(out.dtype)


def inject_pdd_adapter(transformer: nn.Module, config: PDDConfig) -> list[str]:
    """Wrap every target ``nn.Linear`` in :class:`PDDLoRALinear` and replace the two output heads, in place.

    Matching is by name suffix over every ``nn.Linear``, exactly as PAI's ``add_lora`` (so the token-refiner
    blocks are adapted too). Returns the qualified names of the adapted linears.
    """
    if any(
        isinstance(module, (PDDLoRALinear, PDDParallelHead)) for module in transformer.modules()
    ):
        raise RuntimeError("The transformer already carries a PDD adapter.")
    targets = [
        (name, child)
        for name, child in transformer.named_modules()
        if isinstance(child, nn.Linear) and any(name.endswith(suffix) for suffix in config.targets)
    ]
    if not targets:
        raise RuntimeError(f"No nn.Linear matches the PDD LoRA targets {config.targets}.")
    for head in _HEAD_NAMES:
        if not isinstance(getattr(transformer, head, None), nn.Linear):
            raise RuntimeError(f"The transformer has no nn.Linear `{head}` to turn into PDD heads.")
    for name, child in targets:
        parent_name, _, attribute = name.rpartition(".")
        parent = transformer.get_submodule(parent_name) if parent_name else transformer
        setattr(parent, attribute, PDDLoRALinear(child, config.rank, config.alpha))
    for head in _HEAD_NAMES:
        setattr(transformer, head, PDDParallelHead(getattr(transformer, head), config.num_steps))
    return [name for name, _ in targets]


def pdd_adapter_parameter_names(transformer: nn.Module) -> list[str]:
    """Names of every parameter a PDD checkpoint holds: LoRA factors and the parallel heads."""
    names = []
    for name, _ in transformer.named_parameters():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("lora_down", "lora_up") or name.split(".", 1)[0] in _HEAD_NAMES:
            names.append(name)
    return names


def lora_parameters(transformer: nn.Module) -> Iterator[tuple[str, nn.Parameter]]:
    for name, param in transformer.named_parameters():
        if name.rsplit(".", 1)[-1] in ("lora_down", "lora_up"):
            yield name, param


def freeze_all_but_lora(transformer: nn.Module) -> int:
    """``requires_grad`` only on the LoRA factors (PDD heads and backbone frozen). Returns the trainable count."""
    transformer.requires_grad_(False)
    count = 0
    for _, param in lora_parameters(transformer):
        param.requires_grad_(True)
        count += param.numel()
    if count == 0:
        raise RuntimeError("No LoRA factors to train; call inject_pdd_adapter first.")
    return count


def resolve_pdd_checkpoint(path: str | Path) -> tuple[Path, Path | None]:
    """``(weights, config)`` of a local ``pdd.safetensors`` / ``pdd.pt`` file or a folder holding one."""
    local = Path(path).expanduser()
    if local.is_file():
        return local.resolve(), local.resolve().parent / PDD_CONFIG_FILENAME
    if local.is_dir():
        for name in (PDD_WEIGHTS_FILENAME, "pdd.pt"):
            if (local / name).is_file():
                return (local / name).resolve(), (local / PDD_CONFIG_FILENAME).resolve()
    raise FileNotFoundError(
        f"No PDD checkpoint (pdd.safetensors / pdd.pt or a weights file) at {local}."
    )


def load_pdd_checkpoint(path: str | Path) -> tuple[dict[str, torch.Tensor], PDDConfig]:
    weights, config_path = resolve_pdd_checkpoint(path)
    if weights.suffix == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(str(weights), device="cpu")
    else:
        state_dict = torch.load(weights, map_location="cpu", weights_only=True)
        if isinstance(state_dict.get("state_dict"), dict):
            state_dict = state_dict["state_dict"]
    return state_dict, PDDConfig.from_json(config_path)


@torch.no_grad()
def load_pdd_weights(transformer: nn.Module, state_dict: Mapping[str, torch.Tensor]) -> int:
    """Copy a PDD checkpoint into an injected adapter; every adapter tensor must be present, nothing else.

    PAI's loader uses ``load_state_dict(strict=False)``, which would leave a misnamed factor at its random
    initialisation without complaint; here the key sets must match exactly and shapes are checked.
    """
    expected = pdd_adapter_parameter_names(transformer)
    missing = sorted(set(expected) - set(state_dict))
    unexpected = sorted(set(state_dict) - set(expected))
    if missing or unexpected:
        raise RuntimeError(
            f"PDD checkpoint does not match the adapter: {len(missing)} missing (e.g. {missing[:3]}), "
            f"{len(unexpected)} unexpected (e.g. {unexpected[:3]})."
        )
    params = dict(transformer.named_parameters())
    for name in expected:
        source = state_dict[name]
        if tuple(source.shape) != tuple(params[name].shape):
            raise RuntimeError(
                f"{name}: checkpoint shape {tuple(source.shape)} != {tuple(params[name].shape)}."
            )
        params[name].copy_(source.to(device=params[name].device, dtype=params[name].dtype))
    return len(expected)


class PDDEvaluationPlans:
    """The fused-head plans of every sampler evaluation, per modality (video and audio use their own shift)."""

    def __init__(self, config: PDDConfig, video_shift: float, audio_shift: float):
        self.config = config
        video_steps = pdd_time_grid(float(video_shift), config.num_steps).diff()
        audio_steps = pdd_time_grid(float(audio_shift), config.num_steps).diff()
        self._plans = [
            (
                pdd_sampling_plan(
                    video_steps, index * config.block_size, config.block_size
                ).float(),
                pdd_sampling_plan(
                    audio_steps, index * config.block_size, config.block_size
                ).float(),
            )
            for index in range(config.num_evaluations)
        ]

    def __len__(self) -> int:
        return len(self._plans)

    def apply(self, transformer: nn.Module, evaluation_index: int) -> None:
        """Arm both heads for sampler evaluation ``evaluation_index`` (PAI's ``_PDDStepArm.arm``)."""
        video_plan, audio_plan = self._plans[evaluation_index]
        transformer.proj_out.set_plan(video_plan)
        transformer.audio_proj_out.set_plan(audio_plan)


class PDDSamplerArm:
    """Arm the heads before every transformer call of a sampler run (PAI's ``_PDDStepArm``, as a pre-hook).

    Call :meth:`reset` before each generation; after it, :attr:`calls` must equal ``len(plans)``.
    """

    def __init__(self, transformer: nn.Module, plans: PDDEvaluationPlans, listeners=()):
        self.plans = plans
        self.calls = 0
        # Called with the evaluation index before each transformer call (e.g. the attention schedule).
        self.listeners = list(listeners)
        self._handle = transformer.register_forward_pre_hook(self._arm)

    def _arm(self, module: nn.Module, _args) -> None:
        index = self.calls % len(self.plans)
        self.plans.apply(module, index)
        for listener in self.listeners:
            listener(index)
        self.calls += 1

    def reset(self) -> None:
        self.calls = 0

    def remove(self) -> None:
        self._handle.remove()


def export_pdd_state_dict(
    transformer_state: Mapping[str, torch.Tensor], lora_dtype: torch.dtype = torch.float32
) -> dict[str, torch.Tensor]:
    """Select and cast the PDD tensors of a full (unsharded) state dict for :func:`save_pdd_checkpoint`.

    Heads are frozen and were loaded from a bf16 checkpoint, so casting them back is exact; the trained factors
    keep ``lora_dtype``.
    """
    exported = {}
    for name, tensor in transformer_state.items():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("lora_down", "lora_up"):
            exported[name] = tensor.detach().to("cpu", lora_dtype).contiguous()
        elif name.split(".", 1)[0] in _HEAD_NAMES:
            exported[name] = tensor.detach().to("cpu", torch.bfloat16).contiguous()
    return exported


def save_pdd_checkpoint(
    directory: str | Path, state_dict: Mapping[str, torch.Tensor], config: PDDConfig
) -> Path:
    """Write ``pdd.safetensors`` + ``pdd_config.json``, the folder layout PAI's ``apply_pdd_lora`` resolves."""
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_file(dict(state_dict), str(directory / PDD_WEIGHTS_FILENAME), metadata={"format": "pt"})
    (directory / PDD_CONFIG_FILENAME).write_text(
        json.dumps(config.to_json(), indent=2) + "\n", encoding="utf-8"
    )
    return directory
