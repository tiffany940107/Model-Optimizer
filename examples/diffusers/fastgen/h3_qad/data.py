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

"""Pre-encoded MiniMax-H3 examples and the stateless sampling of the QAD run.

A dataset directory holds ``index.jsonl`` (one JSON object per example) and one safetensors file per example::

    {"id": "...", "file": "samples/<id>.safetensors", "keyframe_anchors": []}

with tensors ``video_latents`` ``(24, F, H, W)``, ``audio_latents`` ``(2, 32, N)``, ``prompt_embeds``
``(T, 5120)``, ``text_token_tags`` ``(T,)`` and, for keyframe-conditioned examples, ``condition_latents``
``(K, 24, 1, H, W)``. Latents are clean (``t = 1``) and already in the transformer's latent space.

Sampling is a pure function of ``(seed, step, rank)``, so a resumed run continues exactly where it stopped
without saving any data-loader state. The *source* (e.g. 5 s vs 12 s clips) is drawn from ``(seed, step)`` only,
so all ranks of a step train on the same clip length and none waits at the FSDP collectives for a longer one.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclasses.dataclass(frozen=True)
class H3Example:
    id: str
    video_latents: torch.Tensor
    audio_latents: torch.Tensor
    prompt_embeds: torch.Tensor
    text_token_tags: torch.Tensor
    condition_latents: torch.Tensor | None = None
    keyframe_anchors: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class _Row:
    source: int
    id: str
    file: Path
    keyframe_anchors: tuple[str, ...]


def _stable_fraction(text: str) -> float:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") / 2.0**64


def _generator(*keys: int) -> torch.Generator:
    # Hash the keys: seeds in arithmetic progression (step, step + 1, ...) give correlated first draws
    # from the Mersenne Twister, e.g. almost always the same evaluation index.
    digest = hashlib.sha256(",".join(str(int(key)) for key in keys).encode()).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:8], "big") >> 1)


def load_example(row: _Row) -> H3Example:
    from safetensors.torch import load_file

    tensors = load_file(str(row.file), device="cpu")
    required = ("video_latents", "audio_latents", "prompt_embeds", "text_token_tags")
    missing = [key for key in required if key not in tensors]
    if missing:
        raise KeyError(f"{row.file} lacks {missing}.")
    condition = tensors.get("condition_latents")
    if (0 if condition is None else condition.shape[0]) != len(row.keyframe_anchors):
        raise ValueError(
            f"{row.file}: condition_latents do not match keyframe_anchors {row.keyframe_anchors}."
        )
    return H3Example(
        id=row.id,
        video_latents=tensors["video_latents"],
        audio_latents=tensors["audio_latents"],
        prompt_embeds=tensors["prompt_embeds"],
        text_token_tags=tensors["text_token_tags"].long(),
        condition_latents=condition,
        keyframe_anchors=row.keyframe_anchors,
    )


class H3QADData:
    """Weighted mixture of pre-encoded sources with a deterministic validation hold-out."""

    def __init__(
        self,
        sources: Sequence[dict],
        *,
        seed: int,
        num_evaluations: int,
        validation_fraction: float = 0.01,
        validation_max: int = 64,
        evaluations: Sequence[int] | None = None,
    ):
        self.seed = int(seed)
        self.num_evaluations = int(num_evaluations)
        # Evaluation indices examples are drawn at (all by default; a dense / sparse schedule may drop some).
        self.evaluations = (
            list(range(self.num_evaluations)) if evaluations is None else list(evaluations)
        )
        if not self.evaluations or any(not 0 <= i < self.num_evaluations for i in self.evaluations):
            raise ValueError(f"evaluations {evaluations} outside [0, {self.num_evaluations}).")
        self.weights = torch.tensor(
            [float(source.get("weight", 1.0)) for source in sources], dtype=torch.float64
        )
        if not len(sources) or bool((self.weights <= 0).any()):
            raise ValueError("Need at least one data source, each with a positive weight.")
        self.train_rows: list[list[_Row]] = []
        validation: list[_Row] = []
        for index, source in enumerate(sources):
            root = Path(source["path"])
            rows = []
            with (root / "index.jsonl").open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        record = json.loads(line)
                        rows.append(
                            _Row(
                                index,
                                str(record["id"]),
                                root / record["file"],
                                tuple(record.get("keyframe_anchors", ())),
                            )
                        )
            held_out = [
                row for row in rows if _stable_fraction(f"{index}:{row.id}") < validation_fraction
            ]
            self.train_rows.append([row for row in rows if row not in held_out])
            validation += held_out
            if not self.train_rows[-1]:
                raise ValueError(f"Data source {root} has no training examples.")
        validation.sort(key=lambda row: _stable_fraction(f"order:{row.source}:{row.id}"))
        self.validation_rows = validation[:validation_max]

    def train_example(self, step: int, rank: int) -> tuple[H3Example, int, torch.Generator]:
        """Example, PDD evaluation index and noise generator of ``(step, rank)``."""
        source = int(
            torch.multinomial(self.weights, 1, generator=_generator(self.seed, step)).item()
        )
        generator = _generator(self.seed, step, rank)
        rows = self.train_rows[source]
        row = rows[int(torch.randint(len(rows), (), generator=generator))]
        evaluation_index = self.evaluations[
            int(torch.randint(len(self.evaluations), (), generator=generator))
        ]
        return load_example(row), evaluation_index, generator

    def validation_plan(self) -> list[tuple[_Row, int, int]]:
        """Fixed ``(row, evaluation_index, noise_seed)`` triples: every example at a rotating evaluation."""
        return [
            (
                row,
                self.evaluations[position % len(self.evaluations)],
                self.seed + 7919 * (position + 1),
            )
            for position, row in enumerate(self.validation_rows)
        ]
