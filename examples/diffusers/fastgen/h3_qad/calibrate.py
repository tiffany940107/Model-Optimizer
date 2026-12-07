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

"""SmoothQK calibration of the 44 student attention layers along the PAI 8-step sampler.

The dense BF16 model (H3 + PAI PDD adapter) generates every prompt; each target layer's post-RoPE Q / K is
averaged over all tokens of the prompt's eight transformer calls, then over prompts. Run from
``examples/diffusers/fastgen`` (prompts are split across ranks)::

    torchrun --nproc-per-node 4 -m h3_qad.calibrate --model-path MiniMax-H3 \
        --pdd-checkpoint MiniMax-H3-FL2VA-Acc-8Step.safetensors --prompts prompts.txt --num-prompts 32 \
        --output-dir calibration/h3_static_smooth_qk_736x1312_192f_32prompts
"""

from __future__ import annotations

import argparse
import json
import time

import attention_grill
import torch

from .grill import H3_GRILL_IGNORE
from .pipeline import attach_pdd, init_rank, load_h3_pipeline, load_requests, run_sampler
from .smooth_qk import SmoothQKCalibrator, attention_module_names, save_calibration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--pdd-checkpoint", required=True)
    parser.add_argument(
        "--prompts", required=True, help=".txt (one per line) or .jsonl with a `prompt` field"
    )
    parser.add_argument("--num-prompts", type=int, default=32)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--workflow", default="t2va", choices=["t2va", "fl2va"])
    parser.add_argument("--height", type=int, default=736)
    parser.add_argument("--width", type=int, default=1312)
    parser.add_argument("--num-frames", type=int, default=192)
    parser.add_argument("--seed", type=int, default=20260907)
    parser.add_argument("--ignore", nargs="*", default=list(H3_GRILL_IGNORE))
    parser.add_argument("--expected-modules", type=int, default=44)
    args = parser.parse_args()

    rank = init_rank()
    requests = load_requests(args.prompts, args.seed, args.num_prompts)
    if len(requests) < args.num_prompts:
        raise ValueError(
            f"{args.prompts} has {len(requests)} prompts; --num-prompts is {args.num_prompts}."
        )
    if len(requests) < rank.world_size:
        raise ValueError(
            f"{len(requests)} prompts cannot keep {rank.world_size} ranks busy; use fewer ranks."
        )

    pipeline = load_h3_pipeline(args.model_path, args.workflow, decode=False, device=rank.device)
    arm = attach_pdd(pipeline, args.pdd_checkpoint)
    targets = attention_module_names(pipeline.transformer, args.ignore)
    if len(targets) != args.expected_modules:
        raise RuntimeError(
            f"{len(targets)} target attention modules; expected {args.expected_modules}."
        )
    calibrator = SmoothQKCalibrator(pipeline.transformer, targets, calls_per_prompt=len(arm.plans))
    calibrator.install()

    started = time.monotonic()
    for request in requests[rank.rank :: rank.world_size]:
        with calibrator.prompt():
            run_sampler(
                pipeline, arm, request, height=args.height, width=args.width, num_frames=args.num_frames,
                output="latents",
            )  # fmt: skip
        print(
            f"[rank {rank.rank}] calibrated {request.id} ({time.monotonic() - started:.0f}s)",
            flush=True,
        )

    anchors, statistics = calibrator.finalize()
    calibrator.remove()
    if rank.rank == 0:
        if statistics["prompts"] != len(requests):
            raise RuntimeError(
                f"Calibrated {statistics['prompts']} prompts; expected {len(requests)}."
            )
        metadata = {
            "producer": "ModelOpt examples/diffusers/fastgen/h3_qad/calibrate.py",
            "attention_grill_version": attention_grill.__version__,
            "model_path": args.model_path,
            "pdd_checkpoint": args.pdd_checkpoint,
            "workflow": args.workflow,
            "resolution": [args.height, args.width],
            "num_frames": args.num_frames,
            "sampler_evaluations": len(arm.plans),
            "prompts": {"source": args.prompts, "count": len(requests), "seed": args.seed},
            "ignored_modules": args.ignore,
            "module_statistics": statistics["modules"],
        }
        path = save_calibration(args.output_dir, anchors, metadata)
        print(
            json.dumps(
                {"calibration": str(path), "modules": len(targets), "prompts": len(requests)}
            )
        )
    if rank.distributed:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
