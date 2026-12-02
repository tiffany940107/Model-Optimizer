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

"""Generate QAD training examples with the PAI 8-step teacher, in the ``data.py`` format.

Each prompt is sampled by the dense BF16 model (H3 + PAI PDD adapter) and the final clean latents are kept
directly, without a VAE decode / encode round trip, together with the text-encoder rows and their tags (and, for
fl2va requests, the clean keyframe latents). Prompts are split across ranks; existing examples are skipped, so
an interrupted run is resumed by running it again. Run from ``examples/diffusers/fastgen``::

    torchrun --nproc-per-node 4 -m h3_qad.generate_data --model-path MiniMax-H3 \
        --pdd-checkpoint MiniMax-H3-FL2VA-Acc-8Step.safetensors --prompts prompts.jsonl \
        --output-dir data/h3_latents_736x1312_124f --num-frames 124
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from .pipeline import attach_pdd, init_rank, load_h3_pipeline, load_requests, run_sampler

_OUTPUTS = ["latents", "audio_latents", "prompt_embeds", "text_token_tags", "keyframe_anchors"]


def _tensors(result: dict, latent_dtype: torch.dtype) -> dict[str, torch.Tensor]:
    video = result["latents"]
    if video.ndim != 5 or video.shape[0] != 1:
        raise RuntimeError(f"Expected (1, 24, F, H, W) video latents, got {tuple(video.shape)}.")
    tensors = {
        "video_latents": video[0].to("cpu", latent_dtype).contiguous(),
        "audio_latents": result["audio_latents"].to("cpu", latent_dtype).contiguous(),
        "prompt_embeds": result["prompt_embeds"][0].to("cpu", torch.bfloat16).contiguous(),
        "text_token_tags": result["text_token_tags"].to("cpu", torch.long).contiguous(),
    }
    if tuple(result.get("keyframe_anchors") or ()):
        # One (1, 24, 1, H, W) tensor per keyframe, in packed order -> (K, 24, 1, H, W).
        condition = torch.cat(list(result["condition_latents"]))
        tensors["condition_latents"] = condition.to("cpu", latent_dtype).contiguous()
    return tensors


def merge_index(output_dir: Path) -> int:
    """Concatenate the per-rank index shards into ``index.jsonl`` (sorted by id)."""
    rows = {}
    for shard in sorted(output_dir.glob("index.rank*.jsonl")):
        for line in shard.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if (output_dir / row["file"]).is_file():
                    rows[row["id"]] = row
    temporary = output_dir / "index.jsonl.tmp"
    temporary.write_text(
        "".join(json.dumps(rows[key]) + "\n" for key in sorted(rows)), encoding="utf-8"
    )
    os.replace(temporary, output_dir / "index.jsonl")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--pdd-checkpoint", required=True)
    parser.add_argument(
        "--prompts", required=True, help="jsonl: prompt, optional id / seed / image / last_image"
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--workflow", default="t2va", choices=["t2va", "fl2va"])
    parser.add_argument("--height", type=int, default=736)
    parser.add_argument("--width", type=int, default=1312)
    parser.add_argument("--num-frames", type=int, default=124)
    parser.add_argument("--seed", type=int, default=20260907)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--latent-dtype", default="bfloat16", choices=["bfloat16", "float32"])
    args = parser.parse_args()

    rank = init_rank()
    output_dir = Path(args.output_dir)
    (output_dir / "samples").mkdir(parents=True, exist_ok=True)
    requests = load_requests(args.prompts, args.seed, args.limit)
    keyframed = sum(bool(request.keyframe_anchors) for request in requests)
    if keyframed != (len(requests) if args.workflow == "fl2va" else 0):
        raise ValueError(
            "--workflow fl2va needs an image / last_image on every request, t2va on none."
        )

    pipeline = load_h3_pipeline(args.model_path, args.workflow, decode=False, device=rank.device)
    arm = attach_pdd(pipeline, args.pdd_checkpoint)
    latent_dtype = getattr(torch, args.latent_dtype)
    # Only the fl2va blocks produce keyframe latents.
    outputs = _OUTPUTS + (["condition_latents"] if args.workflow == "fl2va" else [])
    shard = output_dir / f"index.rank{rank.rank:05d}.jsonl"
    started, done = time.monotonic(), 0
    for request in requests[rank.rank :: rank.world_size]:
        relative = f"samples/{request.id}.safetensors"
        if (output_dir / relative).is_file():
            continue
        result = run_sampler(
            pipeline, arm, request, height=args.height, width=args.width, num_frames=args.num_frames,
            output=outputs,
        )  # fmt: skip
        temporary = output_dir / f"{relative}.tmp"
        save_file(_tensors(result, latent_dtype), str(temporary))
        os.replace(temporary, output_dir / relative)
        row = {
            "id": request.id,
            "file": relative,
            "keyframe_anchors": list(result.get("keyframe_anchors") or ()),
            "prompt": request.prompt,
            "seed": request.seed,
            "height": args.height,
            "width": args.width,
            "num_frames": args.num_frames,
            "workflow": args.workflow,
        }
        with shard.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        done += 1
        print(
            f"[rank {rank.rank}] {request.id}: {done} done, {time.monotonic() - started:.0f}s",
            flush=True,
        )

    if rank.distributed:
        torch.distributed.barrier()
    if rank.rank == 0:
        print(json.dumps({"output_dir": str(output_dir), "examples": merge_index(output_dir)}))
    if rank.distributed:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
