# MiniMax-H3 QAD with sparse NVFP4 / FP8 attention

Quantization-aware distillation (QAD) of the MiniMax-H3 PAI 8-step model
(`alibaba-pai/MiniMax-H3-Acc-LoRAs`, `MiniMax-H3-FL2VA-Acc-8Step`, a Parallel Decoding Distillation
adapter) for a student whose attention runs on a sparse NVFP4 Q/K + FP8 P/V backend (either
attention-grill's Sol sparse kernel or hardware `bsa_nvfp4` block-sparse attention). The BF16 dense
model is the teacher; only the student's PDD LoRA factors train.

| | Teacher | Student |
|---|---|---|
| Weights | H3 + PAI PDD adapter (LoRA rank 64, 32 heads in blocks of 4) | same, LoRA trainable, heads frozen |
| Attention | BF16 dense, all 52 layers | 44 middle layers on sparse NVFP4 / FP8 attention; blocks 0-2, 47-49 and the token refiner stay dense |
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
| `train.py` | FSDP2 QAD trainer: warmup + cosine / constant LR schedule, gradient accumulation, validation, step / time-based DCP checkpoints, auto-resume, adapter export |
| `infer.py` | Videos from PAI's adapter or an exported student, the latter on its trained sparse attention |
| `configs/pai8_qad.yaml` | Long-run QAD config for the attention-grill Sol sparse NVFP4 Q/K + FP8 P/V backend |
| `configs/pai8_bsa_nvfp4_qad.yaml` | Long-run QAD config for VSA with the hardware `bsa_nvfp4` (NVFP4 Q/K + Sage FP8 P/V) executor |
| `layout.py` | Packed transformer inputs built with the Diffusers H3 pipeline's own helpers (layout, per-row timesteps, patchify, keyframe noising) |
| `pdd_lora.py` | Trainable PAI PDD adapter: same module and tensor names as PAI's `minimax_h3_pdd.py`, so PAI checkpoints load here and exported students load back into PAI's `apply_pdd_lora` |
| `forced_dense.py` | Forced-exact query / KV positions; checkpoint recompute re-enters them; the inference hook reads the layout from each transformer call |
| `distill.py` | ModelOpt KD controller: output relative MSE + block cosine distance |
| `sparse_attention.py` | Student attention backends (grill, VSA, BSA, SSA), block-sparse executors (flex, FA4, cuDNN, BSA NVFP4, SDPA) and the dense / sparse schedule |
| `grill.py` | `attention_grill.replace` with the 44 / 8 check, and the metadata inference rebuilds it from |
| `data.py` | Pre-encoded example format and stateless `(seed, step, rank)` sampling |
| `pipeline.py` | Script plumbing: the Diffusers modular pipeline (optionally without the VAE decode), PDD arming, prompts |
| `tools/check_executors.py` | GPU numerical and timing check of the block-sparse executors against dense SDPA |

## Requirements

- Blackwell GPUs. The grill recipe's `nvfp4_cute` forward and `bsa_nvfp4` blk128 forward target
  SM100 / SM103; `bsa_nvfp4` blk64 targets SM120. On other GPUs set
  `ATTENTION_GRILL_ENGINE_FORWARD=fused_triton` for grill (same arithmetic, slower).
- PyTorch with FSDP2, Diffusers >= 0.40 (MiniMax-H3), `pip install -r requirements.txt` (torchvision
  is needed by the H3 text encoder's Qwen3-VL processor), ModelOpt, and attention-grill
  (`pip install --no-deps -e <attention-grill checkout>`; its CuTe engine also needs
  `nvidia-cutlass-dsl` and `cuda-bindings`).
- Optional, for the block-sparse executors: `nvidia-cudnn-frontend[cutedsl]` (`cudnn`, and
  `bsa_nvfp4` on SM100 / SM103 when `block_sparse_attention_nvfp4_forward` is available),
  `block_sparse_attention` (fallback for `bsa_nvfp4` SM100 / SM103 blk128 and SM120 blk64), and
  FlashAttention-4 (`flash-attn-4`, `fa4`).

## Workflow

All commands run from `examples/diffusers/fastgen` under `torchrun` (also on one GPU). The
calibration, data and inference scripts hold one full pipeline per GPU and split their prompts over
the ranks; the trainer shards teacher and student with FSDP2.

```bash
H3=/path/to/MiniMax-H3 PDD=/path/to/MiniMax-H3-FL2VA-Acc-8Step.safetensors
# 1. SmoothQK anchors (for the grill backend; e.g. 736x1312, 192 frames, 32 prompts)
torchrun --nproc-per-node 4 -m h3_qad.calibrate --model-path $H3 --pdd-checkpoint $PDD \
    --prompts prompts.txt --num-prompts 32 --output-dir calib/h3_smooth_qk_736x1312_192f
# 2. Teacher latents, one source per clip length (5 s = 124 frames, 12 s = 294 frames)
torchrun --nproc-per-node 4 -m h3_qad.generate_data --model-path $H3 --pdd-checkpoint $PDD \
    --prompts train.jsonl --num-frames 124 --output-dir data/h3_736x1312_124f
# 3. Long-run QAD (edit the /path/to entries in the YAML first)
torchrun --nnodes 8 --nproc-per-node 4 --rdzv-backend c10d --rdzv-endpoint $MASTER:29500 \
    -m h3_qad.train --config h3_qad/configs/pai8_qad.yaml
#    Or with the hardware NVFP4 Q/K + Sage FP8 P/V block-sparse executor:
torchrun --nnodes 8 --nproc-per-node 4 --rdzv-backend c10d --rdzv-endpoint $MASTER:29500 \
    -m h3_qad.train --config h3_qad/configs/pai8_bsa_nvfp4_qad.yaml
# 4. Evaluation videos: PAI baseline, then a trained student on its sparse attention
torchrun --nproc-per-node 4 -m h3_qad.infer --model-path $H3 --adapter $PDD --prompts eval.jsonl --output-dir videos/a0
torchrun --nproc-per-node 4 -m h3_qad.infer --model-path $H3 --prompts eval.jsonl --output-dir videos/a3 \
    --adapter out/pai8_first_last_kv/checkpoints/step_005000/adapter --routing-stats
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

### Training schedule, recipes and outputs

Both configs in `configs/` target multi-epoch long-run QAD rather than short smoke runs:

- `max_steps: 5000` optimizer steps with `learning_rate: 1.0e-5`, `warmup_steps: 200`,
  `lr_scheduler: cosine`, `min_lr_ratio: 0.1` (decays smoothly to `1.0e-6`; set
  `lr_scheduler: constant` if you prefer a flat schedule).
- `gradient_accumulation_steps` (default `1`) lets smaller GPU counts keep a larger effective batch
  size (`world_size * gradient_accumulation_steps` clips per optimizer step).
- `validate_every: 250`, `checkpoint_every_steps: 500`, and `checkpoint_every_minutes: 90` provide
  periodic validation and checkpoints; set `time_limit_minutes` below your scheduler limit for
  graceful stop and auto-resume.

Trailing `key=value` arguments override the YAML, e.g. the forced-exact recipes:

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
| `grill` (default in `pai8_qad.yaml`) | attention-grill Sol sparse + NVFP4 Q/K + FP8 P/V (top-level `recipe`, `calibration`) | the recipe |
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
| `fa4` | FlashAttention-4 CuTe block sparse (`flash_attn.cute`) | SM100 / SM103; blocks (256, 128) |
| `cudnn` | cuDNN frontend `cudnn.BSA` forward + backward (`pip install nvidia-cudnn-frontend[cutedsl]`) | SM90 blk64, SM100 / SM103 blk64 or 128; backward on zero-padded whole blocks |
| `bsa_nvfp4` | NVFP4 Q/K + Sage FP8 P/V BSA forward (SM100 / SM103 blk128 via `cudnn.block_sparse_attention_nvfp4_forward` or `block_sparse_attention`; SM120 blk64 via `block_sparse_attention`) + BF16 block-sparse STE backward recomputation (`cudnn` on SM100 / SM103, `flex` on SM120) | Blackwell QAD with quantized block-sparse forward; `block_size` 128 (SM100 / SM103) or 64 (SM120) |
| `sdpa` | dense SDPA with the expanded token mask | reference for short sequences |

Schedule: `dense_evaluations` lists PDD sampler evaluations (0-based, 8 per video) on which the
student runs dense, in training and in `infer.py` (where `--dense-evaluations` overrides it);
`dense_until_step` keeps the first training steps dense. Dense evaluations are not drawn as training
examples unless `train_dense_evaluations: true`. Switching only swaps each processor's
`_attention_backend`, so a dense step costs the same as the unreplaced model; `dense_backend` picks
its Diffusers backend (e.g. `_native_cudnn`).

```bash
# VSA at 1/8 density with hardware NVFP4 Q/K + FP8 P/V forward, first and last evaluations dense
... -m h3_qad.train --config h3_qad/configs/pai8_bsa_nvfp4_qad.yaml output_dir=out/vsa_nvfp4
# VSA at 1/8 density on BF16 cuDNN
... -m h3_qad.train --config h3_qad/configs/pai8_qad.yaml output_dir=out/vsa \
    'attention={backend: vsa, density: 0.125, executor: cudnn, dense_evaluations: [0, 7]}'
# BSA, 90 % coarse mass, half the queries of each block; SSA at 1/8
    'attention={backend: bsa, kv_mass: 0.9, query_keep: 0.5}'
    'attention={backend: ssa, density: 0.125, ssa_sparse_probability: 0.5}'
```

## Testing and publication boundary

No prompts, datasets, calibration caches, checkpoints, generated videos, or measured run results are
distributed with this example, and no quality or throughput claims are made here. Prepare your own
datasets and evaluate quality and latency independently in your target environment before any
deployment decision.

CPU unit tests (reduced-size H3 transformer, no GPU kernels required):

```bash
pytest tests/examples/diffusers/fastgen/test_h3_qad.py \
       tests/examples/diffusers/fastgen/test_h3_qad_sparse_attention.py
```

For GPU numerical and timing verification of the block-sparse executors on your hardware, run:

```bash
cd examples/diffusers/fastgen
python -m h3_qad.tools.check_executors
```
