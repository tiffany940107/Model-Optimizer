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

"""GPU check of the block-sparse executors (flex, fa4, cudnn, bsa_nvfp4) against the dense SDPA reference.

For each executor and block size: forward output and dQ / dK / dV on random BF16 Q/K/V with a partial last block
(B=1, H=4, 4000 tokens), compared to the fp32 expanded-mask SDPA reference; the same comparison repeated three times
after filling freed GPU memory with NaN (a kernel that reads past its tensors shows up there); and the forward /
forward + backward time at H3 shapes (H=56, ``--timing-tokens``, ~12.5 % block density). Run from
``examples/diffusers/fastgen``::

    python -m h3_qad.tools.check_executors
"""

import argparse
import json
import traceback
from pathlib import Path

import torch

from ..sparse_attention import block_sparse_attention

BLOCKS = {
    "flex": [(64, 64), (128, 128)],
    "fa4": [(256, 128)],
    "cudnn": [(64, 64), (128, 128)],
    "bsa_nvfp4": [(64, 64), (128, 128)],
}
SCALE = 128**-0.5


def _inputs(tokens, heads, block_q, block_kv, density, seed=0):
    generator = torch.Generator("cuda").manual_seed(seed)
    q, k, v = (
        torch.randn(1, tokens, heads, 128, device="cuda", generator=generator, dtype=torch.bfloat16)
        for _ in range(3)
    )
    num_q, num_kv = -(-tokens // block_q), -(-tokens // block_kv)
    selection = torch.rand(1, heads, num_q, num_kv, device="cuda", generator=generator) < density
    diagonal = (torch.arange(num_q, device="cuda") * block_q // block_kv).clamp_max(num_kv - 1)
    selection[..., torch.arange(num_q, device="cuda"), diagonal] = True
    return q, k, v, selection


def _fwd_bwd(executor, q, k, v, selection, block_q, block_kv, grad):
    q, k, v = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    out = block_sparse_attention(q, k, v, selection, block_q, block_kv, SCALE, executor)
    out.backward(grad)
    return out.detach(), [t.grad for t in (q, k, v)]


def _relative(actual, expected):
    actual, expected = actual.float(), expected.float()
    if not bool(torch.isfinite(actual).all()):
        return float("inf")
    return (torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected)).item()


def _time_ms(fn, iters=5):
    fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", default=None, help="optional path to write JSON results")
    parser.add_argument("--timing-tokens", type=int, default=35476, help="5 s at 736 x 1312")
    args = parser.parse_args()
    rows = []
    for executor, blocks in BLOCKS.items():
        for block_q, block_kv in blocks:
            row = {"executor": executor, "block": [block_q, block_kv]}
            try:
                q, k, v, sel = _inputs(4000, 4, block_q, block_kv, 0.3)
                grad = torch.randn_like(q)
                ref_out, ref_grads = _fwd_bwd(
                    "sdpa", q.float(), k.float(), v.float(), sel, block_q, block_kv, grad.float()
                )
                out, grads = _fwd_bwd(executor, q, k, v, sel, block_q, block_kv, grad)
                row["rel_out"] = _relative(out, ref_out)
                row.update(
                    {f"rel_d{n}": _relative(g, r) for n, g, r in zip("qkv", grads, ref_grads)}
                )
                worst = 0.0
                for _ in range(3):
                    junk = [torch.full((1 << 22,), float("nan"), device="cuda") for _ in range(64)]
                    del junk
                    out, grads = _fwd_bwd(executor, q, k, v, sel, block_q, block_kv, grad)
                    worst = max(
                        [worst, _relative(out, ref_out)]
                        + [_relative(g, r) for g, r in zip(grads, ref_grads)]
                    )
                row["rel_worst_dirty_memory"] = worst
                tq, tk, tv, tsel = _inputs(args.timing_tokens, 56, block_q, block_kv, 0.125, seed=1)
                tgrad = torch.randn_like(tq)
                with torch.no_grad():
                    row["fwd_ms"] = _time_ms(
                        lambda: block_sparse_attention(
                            tq, tk, tv, tsel, block_q, block_kv, SCALE, executor
                        )
                    )
                row["fwd_bwd_ms"] = _time_ms(
                    lambda: _fwd_bwd(executor, tq, tk, tv, tsel, block_q, block_kv, tgrad), 3
                )
                row["density"] = float(tsel.float().mean())
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"[:500]
                row["traceback"] = traceback.format_exc()[-1500:]
            print(json.dumps({k: v for k, v in row.items() if k != "traceback"}), flush=True)
            rows.append(row)
            torch.cuda.empty_cache()
    if args.output is not None:
        Path(args.output).write_text(json.dumps({"rows": rows}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
