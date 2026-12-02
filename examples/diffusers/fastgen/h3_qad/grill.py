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

"""attention-grill on the MiniMax-H3 student: Sol sparse attention with NVFP4 Q/K and FP8 P/V.

``attention_grill.replace`` must run on a materialised (non-meta) model before FSDP wrapping; the calibrated
SmoothQK anchors become non-persistent module buffers, so they are not in any checkpoint and the recipe plus
calibration directory have to travel with every adapter (:func:`grill_metadata`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import attention_grill

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import nn

# Blocks 0-2 and 47-49 and both token-refiner blocks keep the dense BF16 attention (44 of 52 replaced).
H3_GRILL_IGNORE = tuple(
    f"transformer_blocks.{index}.attn" for index in (0, 1, 2, 47, 48, 49)
) + tuple(f"token_refiner.refiner_blocks.{index}.attn" for index in (0, 1))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def replace_student_attention(
    student: nn.Module,
    recipe: str | Path,
    calibration: str | Path | None,
    ignore: Sequence[str] = H3_GRILL_IGNORE,
    expected_replaced: int | None = 44,
    expected_ignored: int | None = 8,
) -> attention_grill.ReplaceReport:
    """Install the recipe's grill backend on every non-ignored attention module and check the counts."""
    report = attention_grill.replace(
        student,
        recipe=str(recipe),
        calibration=None if calibration is None else str(calibration),
        ignore=list(ignore),
    )
    counts = (len(report.replaced), len(report.ignored))
    if (expected_replaced is not None and counts[0] != expected_replaced) or (
        expected_ignored is not None and counts[1] != expected_ignored
    ):
        attention_grill.restore(student)
        raise RuntimeError(
            f"attention-grill replaced {counts[0]} and ignored {counts[1]} attention modules; expected "
            f"{expected_replaced} / {expected_ignored}."
        )
    return report


def grill_metadata(
    report: attention_grill.ReplaceReport,
    recipe: str | Path,
    calibration: str | Path | None,
    forced_dense: dict,
) -> dict:
    """What inference needs to rebuild the student's attention: recipe, calibration identity, scope, policy."""
    recipe = Path(recipe)
    metadata = {
        "attention_grill_version": attention_grill.__version__,
        "kernel": report.type,
        "recipe_path": str(recipe.resolve()),
        "recipe_sha256": _sha256(recipe),
        "recipe": report.recipe,
        "replaced": list(report.replaced),
        "ignored": list(report.ignored),
        "forced_dense": forced_dense,
        "calibration": None,
    }
    if calibration is not None:
        manifest_path = Path(calibration) / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        metadata["calibration"] = {
            "path": str(Path(calibration).resolve()),
            "manifest_sha256": _sha256(manifest_path),
            "anchors_sha256": manifest["anchors_sha256"],
            "num_modules": len(manifest["modules"]),
        }
    return metadata


def write_grill_metadata(directory: str | Path, metadata: dict) -> Path:
    """Store the metadata and a copy of the recipe next to an exported adapter."""
    directory = Path(directory) / "attention_grill"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "grill.json").write_text(
        json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8"
    )
    recipe_copy = directory / Path(metadata["recipe_path"]).name
    recipe_copy.write_bytes(Path(metadata["recipe_path"]).read_bytes())
    return directory
