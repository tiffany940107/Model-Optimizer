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

"""Generate videos with a PDD adapter, optionally on the trained student's sparse attention.

``--adapter`` is PAI's original checkpoint (dense baseline) or an exported ``checkpoints/step_<N>/adapter``
directory. With ``--attention auto`` an adapter directory's ``attention/attention.json`` (or, for older
adapters, ``attention_grill/grill.json``) rebuilds the student's attention exactly as trained: same backend and
settings (grill recipe and calibration checked by hash), same replaced modules, the same forced-exact policy and
the same dense / sparse schedule over the sampler's evaluations (``--dense-evaluations`` overrides it). Run from
``examples/diffusers/fastgen``::

    torchrun --nproc-per-node 4 -m h3_qad.infer --model-path MiniMax-H3 \
        --adapter out/pai8_first_last_kv/checkpoints/step_000672/adapter --prompts eval.jsonl --output-dir videos
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import time
from pathlib import Path

import attention_grill
import torch
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import align_num_frames

from .forced_dense import ForcedDenseRouting
from .pipeline import attach_pdd, init_rank, load_h3_pipeline, load_requests, run_sampler
from .sparse_attention import (
    ATTENTION_JSON,
    AttentionController,
    AttentionHook,
    EvaluationSchedule,
    config_from_metadata,
)


def _checked_grill_files(adapter: Path, grill: dict) -> dict:
    """The adapter's recipe copy and the calibration directory, both checked against the training hashes."""
    recipe = adapter / "attention_grill" / Path(grill["recipe_path"]).name
    if hashlib.sha256(recipe.read_bytes()).hexdigest() != grill["recipe_sha256"]:
        raise RuntimeError(f"{recipe} differs from the recipe the adapter was trained with.")
    calibration = None
    if grill["calibration"] is not None:
        calibration = Path(grill["calibration"]["path"])
        manifest = (calibration / "manifest.json").read_bytes()
        if hashlib.sha256(manifest).hexdigest() != grill["calibration"]["manifest_sha256"]:
            raise RuntimeError(
                f"{calibration} is not the calibration the adapter was trained with."
            )
    return {"recipe": str(recipe), "calibration": None if calibration is None else str(calibration)}


def install_trained_attention(
    transformer, metadata_path: Path, *, dense_evaluations: list[int] | None = None
) -> tuple[AttentionController, AttentionHook, dict]:
    """Rebuild a trained student's attention from ``attention/attention.json`` or a legacy ``grill.json``.

    Returns the controller (its schedule still has to be armed per sampler call, see :class:`EvaluationSchedule`),
    the hook binding every transformer call to its layout, and the metadata.
    """
    metadata_path = Path(metadata_path)
    raw = json.loads(metadata_path.read_text(encoding="utf-8"))
    adapter = metadata_path.parent.parent
    if metadata_path.name == "grill.json":
        metadata = {
            "backend": "grill",
            "config": {"backend": "grill"},
            "replaced": raw["replaced"],
            "ignored": raw["ignored"],
            "forced_dense": raw["forced_dense"],
            "grill": raw,
        }
    else:
        metadata = raw
    files = _checked_grill_files(adapter, metadata["grill"]) if "grill" in metadata else {}
    config = config_from_metadata(metadata, dense_evaluations=dense_evaluations, **files)
    policy = metadata["forced_dense"]
    controller = AttentionController(
        transformer, config, ForcedDenseRouting(policy["kv_frames"], policy.get("q_frames", ()))
    )
    controller.install()
    return controller, AttentionHook(transformer, controller), metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-path", required=True)
    parser.add_argument(
        "--adapter", required=True, help="PAI PDD file or an exported adapter directory"
    )
    parser.add_argument(
        "--attention",
        "--grill",
        dest="attention",
        default="auto",
        help="'auto', 'none', or an attention.json / grill.json path",
    )
    parser.add_argument(
        "--dense-evaluations",
        type=lambda text: [int(x) for x in text.split(",") if x.strip()],
        default=None,
        help="override the trained schedule: comma-separated evaluation indices run dense ('' = none)",
    )
    parser.add_argument(
        "--prompts", required=True, help="jsonl: prompt, optional id / seed / image / last_image"
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--workflow", default="t2va", choices=["t2va", "fl2va"])
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=1344)
    parser.add_argument("--num-frames", type=int, default=294)
    parser.add_argument("--seed", type=int, default=20260909)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--routing-stats", action="store_true", help="record routing density per video"
    )
    args = parser.parse_args()

    from diffusers.utils.export_utils import encode_video

    rank = init_rank()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline = load_h3_pipeline(args.model_path, args.workflow, decode=True, device=rank.device)
    arm = attach_pdd(pipeline, args.adapter)

    metadata_path = None
    if args.attention == "auto":
        for candidate in (ATTENTION_JSON, "attention_grill/grill.json"):
            if (Path(args.adapter) / candidate).is_file():
                metadata_path = Path(args.adapter) / candidate
                break
    elif args.attention != "none":
        metadata_path = Path(args.attention)
    controller, metadata = None, None
    if metadata_path is not None:
        controller, _hook, metadata = install_trained_attention(
            pipeline.transformer, metadata_path, dense_evaluations=args.dense_evaluations
        )
        arm.listeners.append(EvaluationSchedule(controller))
    grill = controller is not None and controller.config.backend == "grill"

    num_frames = align_num_frames(args.num_frames, 17, 5)  # the VAE's 17 n + 5 grid
    for request in load_requests(args.prompts, args.seed, args.limit)[rank.rank :: rank.world_size]:
        collector_scope = (
            attention_grill.collect_sol_routing()
            if args.routing_stats and grill
            else contextlib.nullcontext()
        )
        if controller is not None:
            controller.collect_density = args.routing_stats and not grill
        started = time.monotonic()
        with collector_scope as collector:
            result = run_sampler(
                pipeline, arm, request, height=args.height, width=args.width, num_frames=num_frames,
                output=["videos", "audio", "sampling_rate"],
            )  # fmt: skip
        seconds = time.monotonic() - started
        video_path = output_dir / f"{request.id}.mp4"
        encode_video(
            result["videos"][0],
            fps=24,
            output_path=str(video_path),
            audio=result["audio"][0],
            audio_sample_rate=int(result["sampling_rate"]),
        )
        record = {
            "id": request.id,
            "prompt": request.prompt,
            "seed": request.seed,
            "image": request.image,
            "last_image": request.last_image,
            "adapter": args.adapter,
            "attention": "dense" if controller is None else controller.config.backend,
            "attention_config": None if controller is None else controller.config.to_dict(),
            "forced_dense": None if metadata is None else metadata["forced_dense"],
            "height": args.height,
            "width": args.width,
            "num_frames": num_frames,
            "evaluations": len(arm.plans),
            "seconds": seconds,
        }
        if collector is not None:
            record["routing"] = collector.report().overall.to_dict()
        if controller is not None and controller.collect_density:
            record["routing"] = controller.density_report()
        (output_dir / f"{request.id}.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[rank {rank.rank}] {video_path} ({seconds:.0f}s)", flush=True)
    if rank.distributed:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
