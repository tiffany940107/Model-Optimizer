# MiniMax-H3 QAD with sparse NVFP4 / FP8 attention

Quantization-aware distillation (QAD) of the MiniMax-H3 PAI 8-step model
(`alibaba-pai/MiniMax-H3-Acc-LoRAs`, `MiniMax-H3-FL2VA-Acc-8Step`, a Parallel Decoding Distillation
adapter) for a student whose attention runs on attention-grill's Sol block-sparse kernel with NVFP4
Q/K and FP8 P/V. The BF16 dense model is the teacher; only the student's PDD LoRA factors train.

| | Teacher | Student |
|---|---|---|
| Weights | H3 + PAI PDD adapter (LoRA rank 64, 32 heads in blocks of 4) | same, LoRA trainable, heads frozen |
| Attention | BF16 dense, all 52 layers | 44 layers on `nvfp4-q4over6-static-smooth-qk-fp8-pv-sol-attn`; blocks 0-2, 47-49 and the token refiner stay dense |
| Forced exact | — | text + audio query rows, plus chosen video frames (`kv_frames`, `q_frames`) |

Each step noises one clean example to one of the sampler's eight evaluations (video shift 12,
audio shift 3), arms both models' PDD heads for that evaluation, runs teacher and student on the
identical packed sequence through a `modelopt.torch.distill` controller and minimises

`loss = relmse(video) + relmse(audio) + layer_weight * mean_i(1 - cos(block_i))`, blocks 0 / 24 / 49.

## Files

| File | Contents |
|---|---|
| `calibrate.py` | SmoothQK anchors of the 44 student layers along the dense PAI 8-step sampler (`smooth_qk.py`) |
| `generate_data.py` | Training examples from the PAI 8-step teacher: final clean latents, text rows and tags, no VAE round trip |
| `train.py` | FSDP2 QAD trainer: validation, time-based DCP checkpoints, auto-resume, adapter export |
| `infer.py` | Videos from PAI's adapter or an exported student, the latter on its trained sparse attention |
| `layout.py` | Packed transformer inputs built with the Diffusers H3 pipeline's own helpers (layout, per-row timesteps, patchify, keyframe noising) |
| `pdd_lora.py` | Trainable PAI PDD adapter: same module and tensor names as PAI's `minimax_h3_pdd.py`, so PAI checkpoints load here and exported students load back into PAI's `apply_pdd_lora` |
| `forced_dense.py` | Forced-exact query / KV positions; checkpoint recompute re-enters them; the inference hook reads the layout from each transformer call |
| `distill.py` | ModelOpt KD controller: output relative MSE + block cosine distance |
| `sparse_attention.py` | Student attention backends (grill, VSA, BSA, SSA), block-sparse executors (flex, FA4, cuDNN, BSA NVFP4, SDPA) and the dense / sparse schedule |
| `grill.py` | `attention_grill.replace` with the 44 / 8 check, and the metadata inference rebuilds it from |
| `data.py` | Pre-encoded example format and stateless `(seed, step, rank)` sampling |
| `pipeline.py` | Script plumbing: the Diffusers modular pipeline (optionally without the VAE decode), PDD arming, prompts |
| `tools/check_executors.py` | GPU check of the block-sparse executors against dense SDPA (forward, gradients, dirty memory) and their timing at H3 shapes |
| `tools/e2e_smoke.sh` | One-GPU end-to-end smoke run of every script with real weights at a small size |

## Requirements

- Blackwell GPUs. The grill recipe's `nvfp4_cute` forward runs on sm100 / sm103 (B200, GB200, B300).
  On other GPUs set `ATTENTION_GRILL_ENGINE_FORWARD=fused_triton` (same arithmetic, slower).
- PyTorch with FSDP2, Diffusers >= 0.40 (MiniMax-H3), `pip install -r requirements.txt` (torchvision
  is needed by the H3 text encoder's Qwen3-VL processor), ModelOpt, and attention-grill
  (`pip install --no-deps -e <attention-grill checkout>`; its CuTe engine also needs
  `nvidia-cutlass-dsl` and `cuda-bindings`).
- Optional, for the block-sparse executors: `nvidia-cudnn-frontend[cutedsl]` (`cudnn`, and
  `bsa_nvfp4` on sm100 / sm103 when `block_sparse_attention_nvfp4_forward` is available),
  `block_sparse_attention` (fallback for `bsa_nvfp4` sm100 / sm103 blk128 and sm120 blk64), and
  FlashAttention-4 (`flash-attn-4`, `fa4`).

## Workflow

All commands run from `examples/diffusers/fastgen` under `torchrun` (also on one GPU). The
calibration, data and inference scripts hold one full pipeline per GPU and split their prompts over
the ranks; the trainer shards teacher and student with FSDP2.

```bash
H3=/path/to/MiniMax-H3 PDD=/path/to/MiniMax-H3-FL2VA-Acc-8Step.safetensors
# 1. SmoothQK anchors (reference run: 736x1312, 192 frames, 32 prompts)
torchrun --nproc-per-node 4 -m h3_qad.calibrate --model-path $H3 --pdd-checkpoint $PDD \
    --prompts prompts.txt --num-prompts 32 --output-dir calib/h3_smooth_qk_736x1312_192f
# 2. Teacher latents, one source per clip length (5 s = 124 frames, 12 s = 294 frames)
torchrun --nproc-per-node 4 -m h3_qad.generate_data --model-path $H3 --pdd-checkpoint $PDD \
    --prompts train.jsonl --num-frames 124 --output-dir data/h3_736x1312_124f
# 3. QAD (edit the paths in the config first)
torchrun --nnodes 8 --nproc-per-node 4 --rdzv-backend c10d --rdzv-endpoint $MASTER:29500 \
    -m h3_qad.train --config h3_qad/configs/pai8_qad.yaml
# 4. Evaluation videos: PAI baseline, then a trained student on its sparse attention
torchrun --nproc-per-node 4 -m h3_qad.infer --model-path $H3 --adapter $PDD --prompts eval.jsonl --output-dir videos/a0
torchrun --nproc-per-node 4 -m h3_qad.infer --model-path $H3 --prompts eval.jsonl --output-dir videos/a3 \
    --adapter out/pai8_first_last_kv/checkpoints/step_001000/adapter --routing-stats
```

Prompt files are `.txt` (one prompt per line) or `.jsonl` rows with `prompt` and optional `id`,
`seed`, `image`, `last_image`; requests with keyframes need `--workflow fl2va`.

### Data format

Each source directory holds `index.jsonl` and one safetensors file per example:

```json
{"id": "000123", "file": "samples/000123.safetensors", "keyframe_anchors": []}
```

Tensors: `video_latents` `(24, F, H/16, W/16)`, `audio_latents` `(2, 32, N)`, `prompt_embeds`
`(T, 5120)` and `text_token_tags` `(T,)` from the H3 text encoder, plus `condition_latents`
`(K, 24, 1, H/16, W/16)` when `keyframe_anchors` is not empty. Latents are clean (`t = 1`).
`generate_data.py` writes this format; latents encoded from real videos work the same way.

### Training recipes and outputs

Trailing `key=value` arguments override the YAML, e.g. the four recipes:

| Recipe | Overrides |
|---|---|
| A1 Q-dense | `kv_frames=[] output_dir=...` |
| A2 first-frame KV | `kv_frames=[0] output_dir=...` |
| A3 first + last frame KV | (config default) |
| A4 first + last frame Q and KV | `q_frames=[0,-1] output_dir=...` |

`output_dir/checkpoints/step_<N>/` holds the DCP training state (LoRA factors and optimizer) and
`adapter/`: `pdd.safetensors` + `pdd_config.json` in PAI's layout, `attention/attention.json`
(backend and its settings, replaced / ignored modules, forced-exact policy, dense / sparse schedule)
and, for the grill backend, `attention_grill/` (recipe copy, calibration hashes), which `infer.py`
rebuilds the student's attention from. A rerun with the same `output_dir` resumes from `checkpoints/latest`;
changing a training setting refuses to resume. SIGTERM / SIGUSR1 or `time_limit_minutes` checkpoint
and stop cleanly.

### Student attention backends and the dense / sparse schedule

The `attention` section of the config picks the student's attention; the teacher stays dense.

| `backend` | Method | Main settings |
|---|---|---|
| `grill` (default) | attention-grill Sol sparse + NVFP4 Q/K + FP8 P/V (top-level `recipe`, `calibration`) | the recipe |
| `vsa` | VSA: fine attention on the top-k key blocks by block-mean scores (`coarse: true` adds VSA's coarse output ungated: off by default, it breaks a model not trained with VSA's gates) | `density`, `coarse` |
| `bsa` | BSA: key blocks kept until `kv_mass` of the coarse attention, optional query pruning | `kv_mass`, `max_density`, `query_keep` |
| `ssa` | SSA: each training step sparse (top-k) or full at random, per-layer alignment loss between both | `density`, `ssa_sparse_probability`, `ssa_sparsity_weight`, `ssa_commit_weight` |
| `dense` | no replacement (LoRA-only baseline) | |

VSA / BSA / SSA reorder the packed tokens so 3D video tiles (`tile`, latent frames x rows x columns)
are contiguous and the forced-exact rows (text, audio, keyframe rows, `kv_frames` / `q_frames`) come
first; forced query blocks attend everything and forced key blocks are attended by every query, as
with grill. Their block-sparse attention runs on `executor` (all with a backward):

| `executor` | Kernel | Use |
|---|---|---|
| `flex` (default) | `torch.nn.attention.flex_attention` + `BlockMask` | any GPU; the only one with BSA query pruning |
| `fa4` | FlashAttention-4 CuTe block sparse (`flash_attn.cute`) | sm100 / sm103; blocks (256, 128) |
| `cudnn` | cuDNN frontend `cudnn.BSA` forward + backward (`pip install nvidia-cudnn-frontend[cutedsl]`) | sm90 blk64, sm100 / sm103 blk64 or 128; backward on zero-padded whole blocks (cuDNN FE 1.28's partial-tail backward is wrong) |
| `bsa_nvfp4` | NVFP4 Q/K + Sage FP8 P/V BSA forward (sm100 / sm103 blk128 via `cudnn.block_sparse_attention_nvfp4_forward` or `block_sparse_attention`; sm120 blk64 via `block_sparse_attention`) + BF16 block-sparse STE backward recomputation (`cudnn` on sm100 / sm103, `flex` on sm120) | Blackwell QAD with quantized block-sparse forward; `block_size` 128 (sm100 / sm103) or 64 (sm120) |
| `sdpa` | dense SDPA with the expanded token mask | reference for short sequences |

Schedule: `dense_evaluations` lists PDD sampler evaluations (0-based, 8 per video) on which the
student runs dense, in training and in `infer.py` (where `--dense-evaluations` overrides it);
`dense_until_step` keeps the first training steps dense. Dense evaluations are not drawn as training
examples unless `train_dense_evaluations: true`. Switching only swaps each processor's
`_attention_backend`, so a dense step costs the same as the unreplaced model; `dense_backend` picks
its Diffusers backend (e.g. `_native_cudnn`).

```bash
# VSA at 1/8 density on cuDNN, first and last sampler evaluations dense
... -m h3_qad.train --config h3_qad/configs/pai8_qad.yaml output_dir=out/vsa \
    'attention={backend: vsa, density: 0.125, executor: cudnn, dense_evaluations: [0, 7]}'
# BSA, 90 % coarse mass, half the queries of each block; SSA at 1/8
    'attention={backend: bsa, kv_mass: 0.9, query_keep: 0.5}'
    'attention={backend: ssa, density: 0.125, ssa_sparse_probability: 0.5}'
```

## Status

Checked on CPU with a reduced-size H3 (`tests/examples/diffusers/fastgen/test_h3_qad.py`, 12 tests):
input construction against the Diffusers scheduler; PDD checkpoint round trip; forced-exact
positions for t2va / I2V / first-last-frame layouts, and the inference hook recovering the same
positions from the transformer's arguments; recompute re-entering the forced selection; gradients
reaching only the LoRA factors; calibration capture leaving the dense outputs bit-identical, its
artifact installing with the real H3 recipe through `attention_grill.replace`, and the training
metadata rebuilding that attention for inference. A stubbed run of the trainer (no FSDP, no grill
kernels) went through validation, checkpoint, adapter export and resume. On the full-size
architecture the adapter matches PAI's 8-step checkpoint tensor for tensor (728 tensors) and the
default ignore list leaves 44 of 52 attention layers to replace. The Diffusers H3 workflow without
its decode blocks loads no VAE for t2va and exposes the final latents, text rows and tags.

Attention backends (`tests/examples/diffusers/fastgen/test_h3_qad_sparse_attention.py`, 15 tests,
27 in total with the above): the tiled token order is a permutation with every forced row in the
prefix; VSA / BSA / SSA with every block selected reproduce dense attention on both CPU executors
(`sdpa`, `flex`); the schedule runs dense evaluations / warm-up steps exactly like the unreplaced
model and the sampler arm switches it call by call; dense evaluations are not drawn for training;
SSA adds one alignment term per layer also under activation checkpointing; BSA query pruning runs
forward and backward; `attention.json` rebuilds the trained backend and the inference hook gives the
training output; `bsa_nvfp4` config validation and stubbed STE forward / backward pass on CPU also
under activation checkpointing. The stubbed trainer ran with real VSA (schedule on) and SSA
backends through validation, checkpoint, export and resume.

Executors on one B300 (`tools/check_executors.py`, 2026-11-28 / 2026-12-03): forward and dQ / dK /
dV of `flex` (64, 128), `fa4` (256 x 128) and `cudnn` (64, 128) agree with the fp32 SDPA reference
to 2.2-2.4e-3 relative (bf16 level) with a partial last block, also on NaN-filled freed memory; at
T = 35476, H = 56 and ~12.7 % block density forward / forward + backward take flex-64 20.7 / 58.1 ms,
flex-128 10.7 / 35.8 ms, fa4 3.4 / 13.1 ms, cudnn-64 8.2 / 25.9 ms, cudnn-128 4.7 / 15.0 ms.
`bsa_nvfp4` (blk128 on B300 with `cudnn.block_sparse_attention_nvfp4_forward` and `cudnn` BF16 STE
backward; blk64 on RTX PRO 6000 SM120 with `block_sparse_attention` and `flex` BF16 STE backward):
relative forward error ~0.142 (NVFP4 Q/K + FP8 P/V quantization), STE dQ / dK / dV relative error
2.34-2.37e-3 (also after NaN-filled freed memory); at T = 35476, H = 56, ~12.8 % density forward /
forward + backward take 5.05 / 19.96 ms on B300 (blk128) and 12.40 / 164.23 ms on SM120 (blk64).

End to end on one B300 with the real MiniMax-H3 weights and PAI's 8-step adapter (2026-11-28;
256 x 448, 124 frames, ~4.6k tokens; `tools/e2e_smoke.sh`): `calibrate.py` (2 prompts, 44
modules), `generate_data.py` (6 examples), `train.py` under torchrun + FSDP2 for the grill, VSA
(cudnn blk128, evaluation 0 dense), SSA (cudnn blk64) and BSA (fa4) backends, each 3 steps,
validation, checkpoint, resume and a 4th step (~140 GiB peak), and `infer.py` from PAI's adapter and
from the grill and VSA students with routing statistics. Fixed on the way: the Qwen3-VL processor
needs torchvision (a missing pipeline component now raises); VSA's ungated coarse output breaks the
pretrained model (now off by default); cuDNN FE 1.28's blk64 forward reads past a partial last block
(NaN when that memory holds NaN), so the cuDNN executor zero-pads to whole blocks
(`H3QAD_CHECK_FINITE=1` raises at the first non-finite sparse layer).

Not yet run: multi-GPU / multi-node FSDP2, full-resolution sequences (35k-83k tokens), and enough
steps to say anything about quality.
