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

"""Static SmoothQK anchors for attention-grill's static-anchor backends.

An anchor is, per attention module, head and channel, the mean of the post-QK-norm, post-RoPE query (and key)
over every token of every sampler call of one prompt, averaged over prompts
(``sample_balanced_global_token_mean``), the aggregation the artifact format defines. The capture routes each
target module through a registered grill kernel that records Q / K and then runs native SDPA, so the sampler
trajectory is the dense BF16 one. With ``torch.distributed`` initialised every rank calibrates its own prompts
and the per-prompt means are summed across ranks.
"""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import attention_grill
import torch
import torch.nn.functional as F
from attention_grill._calibration import (
    ACTIVATION_POINT,
    AGGREGATION,
    ANCHORS_FILENAME,
    ARTIFACT_FORMAT,
    GRANULARITY,
    MANIFEST_FILENAME,
    SCHEMA_VERSION,
)
from attention_grill._registry import register_kernel
from attention_grill.integrations.diffusers import install as install_diffusers_backends

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from torch import nn


def attention_module_names(transformer: nn.Module, ignore: Sequence[str] = ()) -> list[str]:
    """Modules ``attention_grill.replace`` would target (a processor with ``_attention_backend``), minus ``ignore``."""
    return [
        name
        for name, module in transformer.named_modules()
        if hasattr(getattr(module, "processor", None), "_attention_backend")
        and not any(fnmatch.fnmatchcase(name, pattern) for pattern in ignore)
    ]


class _ModuleState:
    def __init__(self) -> None:
        self.q_sum: torch.Tensor | None = None
        self.k_sum: torch.Tensor | None = None
        self.q_mean_sum: torch.Tensor | None = None
        self.k_mean_sum: torch.Tensor | None = None
        self.calls = self.tokens = 0
        self.total_calls = self.total_tokens = 0

    def observe(self, query: torch.Tensor, key: torch.Tensor) -> None:
        if query.ndim != 4 or query.shape != key.shape:
            raise RuntimeError(
                f"Expected matching [batch, tokens, heads, dim] Q/K, got {query.shape} / {key.shape}."
            )
        if self.q_sum is None:
            zeros = torch.zeros(query.shape[2:], dtype=torch.float32, device=query.device)
            self.q_sum, self.k_sum = zeros.clone(), zeros.clone()
            self.q_mean_sum, self.k_mean_sum = zeros.clone(), zeros.clone()
        elif tuple(query.shape[2:]) != tuple(self.q_sum.shape):
            raise RuntimeError(
                f"Head shape changed to {tuple(query.shape[2:])} from {tuple(self.q_sum.shape)}."
            )
        assert self.q_sum is not None and self.k_sum is not None
        self.q_sum.add_(query.sum(dim=(0, 1), dtype=torch.float32))
        self.k_sum.add_(key.sum(dim=(0, 1), dtype=torch.float32))
        self.calls += 1
        self.tokens += int(query.shape[0]) * int(query.shape[1])

    def finish_prompt(self) -> None:
        assert self.q_sum is not None and self.k_sum is not None
        assert self.q_mean_sum is not None and self.k_mean_sum is not None
        self.q_mean_sum.add_(self.q_sum, alpha=1.0 / self.tokens)
        self.k_mean_sum.add_(self.k_sum, alpha=1.0 / self.tokens)
        self.total_calls += self.calls
        self.total_tokens += self.tokens
        self.q_sum.zero_()
        self.k_sum.zero_()
        self.calls = self.tokens = 0


class SmoothQKCalibrator:
    """Collects the anchors of ``module_names`` while the dense model runs."""

    def __init__(self, transformer: nn.Module, module_names: Sequence[str], calls_per_prompt: int):
        if not module_names:
            raise ValueError("No attention modules to calibrate.")
        self.transformer = transformer
        self.calls_per_prompt = int(calls_per_prompt)
        self.states: OrderedDict[str, _ModuleState] = OrderedDict(
            (name, _ModuleState()) for name in module_names
        )
        self.prompts = 0
        self._active = False
        self._installed = False

    # --------------------------------------------------------------------------------------------- capture
    def _kernel(self, state: _ModuleState):
        def capture_then_sdpa(
            query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None
        ):
            if attn_mask is not None or dropout_p != 0.0 or is_causal:
                raise NotImplementedError(
                    "SmoothQK calibration expects dense, unmasked, non-causal attention."
                )
            if self._active:
                state.observe(query, key)
            out = F.scaled_dot_product_attention(
                query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), scale=scale
            )
            return out.transpose(1, 2)

        return capture_then_sdpa

    def install(self) -> None:
        """Route every target module through its capture kernel (``attention_grill.restore`` reverts)."""
        kernels = {}
        for index, (name, state) in enumerate(self.states.items()):
            kernel = f"h3-qad-smooth-qk-calibration-{os.getpid()}-{index}"
            register_kernel(kernel)(self._kernel(state))
            kernels[name] = kernel
        installed = install_diffusers_backends()
        for name, kernel in kernels.items():
            if installed.get(kernel) != f"grill-{kernel}":
                raise RuntimeError(
                    f"attention-grill did not install a Diffusers backend for {kernel}."
                )
            report = attention_grill.replace(self.transformer.get_submodule(name), type=kernel)
            if report.replaced != [""]:
                raise RuntimeError(f"Capture backend not installed on {name}: {report}")
        self._installed = True

    def remove(self) -> None:
        if self._installed:
            attention_grill.restore(self.transformer)
            self._installed = False

    @contextlib.contextmanager
    def prompt(self) -> Iterator[None]:
        """Scope of one prompt's sampler run; every module must see exactly ``calls_per_prompt`` calls."""
        if self._active:
            raise RuntimeError("Nested calibration prompts.")
        self._active = True
        try:
            yield
        finally:
            self._active = False
        bad = {
            name: state.calls
            for name, state in self.states.items()
            if state.calls != self.calls_per_prompt
        }
        if bad:
            raise RuntimeError(
                f"Expected {self.calls_per_prompt} calls per module and prompt, got {bad}."
            )
        for state in self.states.values():
            state.finish_prompt()
        self.prompts += 1

    # -------------------------------------------------------------------------------------------- results
    def finalize(self) -> tuple[OrderedDict[str, torch.Tensor], dict[str, Any]]:
        """Anchors over every rank's prompts (a collective when ``torch.distributed`` is initialised)."""
        if any(state.q_mean_sum is None for state in self.states.values()):
            raise RuntimeError("Some modules never ran; nothing to finalize.")
        first = next(iter(self.states.values())).q_mean_sum
        assert first is not None
        sums = torch.stack(
            [s for state in self.states.values() for s in (state.q_mean_sum, state.k_mean_sum)]
        )
        counts = torch.tensor(
            [self.prompts]
            + [
                c for state in self.states.values() for c in (state.total_calls, state.total_tokens)
            ],
            dtype=torch.float64,
            device=first.device,
        )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(sums)
            torch.distributed.all_reduce(counts)
        prompts = int(counts[0].item())
        anchors: OrderedDict[str, torch.Tensor] = OrderedDict()
        statistics: dict[str, Any] = {"prompts": prompts, "modules": {}}
        for index, name in enumerate(self.states):
            q_anchor = (sums[2 * index] / prompts).float().cpu().contiguous()
            k_anchor = (sums[2 * index + 1] / prompts).float().cpu().contiguous()
            if not bool(torch.isfinite(q_anchor).all() and torch.isfinite(k_anchor).all()):
                raise FloatingPointError(f"Non-finite anchors for {name}.")
            anchors[f"{name}.q_anchor"], anchors[f"{name}.k_anchor"] = q_anchor, k_anchor
            statistics["modules"][name] = {
                "calls": int(counts[1 + 2 * index].item()),
                "tokens": int(counts[2 + 2 * index].item()),
            }
        return anchors, statistics


def save_calibration(
    directory: str | Path, anchors: OrderedDict[str, torch.Tensor], metadata: dict[str, Any]
) -> Path:
    """Write ``manifest.json`` + ``anchors.safetensors`` and validate them with attention-grill's loader."""
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    anchors_path = directory / ANCHORS_FILENAME
    save_file(dict(anchors), str(anchors_path), metadata={"format": ARTIFACT_FORMAT})
    digest = hashlib.sha256(anchors_path.read_bytes()).hexdigest()
    modules = OrderedDict()
    for key, tensor in anchors.items():
        module, _, which = key.rpartition(".")
        modules.setdefault(module, {})[which] = {"shape": list(tensor.shape)}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "format": ARTIFACT_FORMAT,
        "activation_point": ACTIVATION_POINT,
        "granularity": GRANULARITY,
        "aggregation": AGGREGATION,
        "anchors_file": ANCHORS_FILENAME,
        "anchors_sha256": digest,
        "modules": modules,
        **metadata,
    }
    (directory / MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    attention_grill.load_calibration(directory)
    return directory
