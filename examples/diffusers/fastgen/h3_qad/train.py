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

"""FSDP2 QAD of the MiniMax-H3 PAI 8-step model with attention-grill sparse NVFP4 / FP8 attention.

Teacher: H3 + PAI PDD adapter, BF16 dense attention, frozen. Student: the same weights with the 44 middle attention
layers on attention-grill's Sol sparse + Q/K NVFP4 + P/V FP8 backend; only the PDD LoRA factors train. Every step
noises one clean example to one of the sampler's evaluations, runs teacher and student on identical packed inputs
through a ModelOpt KD controller, and minimises the output relative MSE plus a block-output cosine distance.

Run from ``examples/diffusers/fastgen``::

    torchrun --nnodes 8 --nproc-per-node 4 ... -m h3_qad.train --config h3_qad/configs/pai8_qad.yaml
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import signal
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import attention_grill
import torch
import torch.distributed as dist
import yaml

from .data import H3QADData, load_example
from .distill import H3KDController, build_kd_controller, mean_across_ranks
from .forced_dense import ForcedDenseRouting
from .grill import H3_GRILL_IGNORE, write_grill_metadata
from .layout import H3Inputs, make_inputs, pdd_evaluation_timesteps
from .pdd_lora import (
    PDDConfig,
    PDDEvaluationPlans,
    export_pdd_state_dict,
    freeze_all_but_lora,
    inject_pdd_adapter,
    load_pdd_checkpoint,
    load_pdd_weights,
    lora_parameters,
    save_pdd_checkpoint,
)
from .sparse_attention import (
    AttentionConfig,
    AttentionController,
    checkpoint_transformer_blocks,
    write_attention_metadata,
)

_LR_SCHEDULERS = ("constant", "cosine")

# Settings a resumed run must share with the checkpoint it continues.
_RESUME_KEYS = (
    "model_path",
    "pdd_checkpoint",
    "recipe",
    "calibration",
    "data",
    "kv_frames",
    "q_frames",
    "grill_ignore",
    "attention",
    "video_shift",
    "audio_shift",
    "video_weight",
    "audio_weight",
    "layer_indices",
    "layer_weight",
    "learning_rate",
    "lr_scheduler",
    "warmup_steps",
    "min_lr_ratio",
    "gradient_accumulation_steps",
    "weight_decay",
    "adam_eps",
    "seed",
)


def _lr_multiplier(
    step: int,
    *,
    max_steps: int,
    warmup_steps: int,
    lr_scheduler: str,
    min_lr_ratio: float,
) -> float:
    """Learning-rate multiplier at optimizer ``step`` (0-based): linear warmup + constant/cosine."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    if lr_scheduler == "constant":
        return 1.0
    decay_steps = max(1, max_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))


@dataclasses.dataclass
class QADConfig:
    model_path: str
    pdd_checkpoint: str
    data: list[dict]
    output_dir: str
    # attention-grill recipe / calibration (backend "grill"; also accepted inside `attention`).
    recipe: str | None = None
    calibration: str | None = None
    # Student attention backend and its dense / sparse schedule: see sparse_attention.AttentionConfig.
    attention: dict = dataclasses.field(default_factory=dict)
    model_subfolder: str | None = "transformer"
    # Forced-exact blocks: text + audio query rows always; these video frames on the KV / query side.
    kv_frames: list[int] = dataclasses.field(default_factory=list)
    q_frames: list[int] = dataclasses.field(default_factory=list)
    grill_ignore: list[str] = dataclasses.field(default_factory=lambda: list(H3_GRILL_IGNORE))
    expected_replaced: int = 44
    expected_ignored: int = 8
    video_shift: float = 12.0
    audio_shift: float = 3.0
    # Objective: output relative MSE (video, audio) + layer_weight * mean cosine distance of the listed blocks.
    video_weight: float = 1.0
    audio_weight: float = 1.0
    layer_indices: list[int] = dataclasses.field(default_factory=lambda: [0, 24, 49])
    layer_weight: float = 3.0
    max_steps: int = 5000
    learning_rate: float = 1e-5
    lr_scheduler: str = "cosine"
    warmup_steps: int = 200
    min_lr_ratio: float = 0.1
    gradient_accumulation_steps: int = 1
    weight_decay: float = 0.0
    adam_eps: float = 1e-8
    grad_clip: float = 1.0
    divergence_patience: int = 5
    seed: int = 20260907
    validation_fraction: float = 0.01
    validation_max: int = 64
    validate_every: int = 250
    log_every: int = 10
    routing_stats_every: int = 50
    checkpoint_every_steps: int | None = 500
    checkpoint_every_minutes: float = 90.0
    # Save and stop this many minutes after start (set below the scheduler's job limit); null = no limit.
    time_limit_minutes: float | None = None
    activation_checkpointing: bool = True

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}.")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}.")
        if self.lr_scheduler not in _LR_SCHEDULERS:
            raise ValueError(
                f"Unknown lr_scheduler {self.lr_scheduler!r}; expected one of {_LR_SCHEDULERS}."
            )
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}.")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {self.min_lr_ratio}.")
        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                f"gradient_accumulation_steps must be >= 1, got {self.gradient_accumulation_steps}."
            )
        if self.checkpoint_every_steps is not None and self.checkpoint_every_steps < 1:
            raise ValueError(
                f"checkpoint_every_steps must be >= 1 or null, got {self.checkpoint_every_steps}."
            )

    @classmethod
    def load(cls, path: str | Path, overrides: list[str]) -> QADConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        for override in overrides:
            key, _, value = override.partition("=")
            raw[key] = yaml.safe_load(value)
        unknown = sorted(set(raw) - {field.name for field in dataclasses.fields(cls)})
        if unknown:
            raise ValueError(f"Unknown config keys: {unknown}")
        return cls(**raw)

    def resume_signature(self) -> dict:
        return {key: getattr(self, key) for key in _RESUME_KEYS}

    def attention_config(self) -> AttentionConfig:
        """``attention`` merged over the top-level grill keys (older configs set only those)."""
        return AttentionConfig.from_dict(
            self.attention,
            recipe=self.recipe,
            calibration=self.calibration,
            ignore=self.grill_ignore,
            expected_replaced=self.expected_replaced,
            expected_ignored=self.expected_ignored,
        )


class _Distributed:
    """One process per GPU under ``torchrun`` (also for a single GPU) and one data-parallel FSDP mesh."""

    def __init__(self):
        if "LOCAL_RANK" not in os.environ:
            raise RuntimeError("Launch the trainer with torchrun, also on a single GPU.")
        from torch.distributed.device_mesh import init_device_mesh

        self.enabled = True
        self.device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(self.device)
        dist.init_process_group("nccl", device_id=self.device)
        self.rank, self.world_size = dist.get_rank(), dist.get_world_size()
        self.mesh = init_device_mesh("cuda", (self.world_size,))

    def agree(self, flag: bool, op=dist.ReduceOp.MAX) -> bool:
        """Every rank gets the same answer (MAX: any rank says yes; MIN: all ranks say yes)."""
        if not self.enabled:
            return flag
        value = torch.tensor([int(flag)], device=self.device)
        dist.all_reduce(value, op=op)
        return bool(value.item())

    def barrier(self) -> None:
        if self.enabled:
            dist.barrier()


def _log(env: _Distributed, path: Path, record: dict) -> None:
    if env.rank == 0:
        line = json.dumps(record, default=float)
        print(line, flush=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def build_transformer(cfg: QADConfig, pdd_state: dict, pdd_config: PDDConfig) -> torch.nn.Module:
    """H3 transformer + PAI PDD adapter on CPU (the checkpoint's bf16 / fp32 module split is kept)."""
    from diffusers import MiniMaxH3Transformer3DModel

    model = MiniMaxH3Transformer3DModel.from_pretrained(
        cfg.model_path, subfolder=cfg.model_subfolder, torch_dtype=torch.bfloat16
    )
    inject_pdd_adapter(model, pdd_config)
    load_pdd_weights(model, pdd_state)
    return model


def shard(model: torch.nn.Module, env: _Distributed) -> None:
    """FSDP2 per block; the float32 modules of the checkpoint keep float32 compute."""
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mesh = env.mesh
    # Forward inputs must not be cast: the timesteps, the fp64 rotary grid and the fp32 rows are consumed at
    # their own precision, exactly as at inference.
    bf16 = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
    )
    fp32 = MixedPrecisionPolicy(
        param_dtype=torch.float32, reduce_dtype=torch.float32, cast_forward_inputs=False
    )
    for block in (*model.token_refiner.refiner_blocks, *model.transformer_blocks):
        fully_shard(block, mesh=mesh, mp_policy=bf16)
    for name in ("proj_in", "audio_proj_in", "time_embedder", "proj_out", "audio_proj_out"):
        fully_shard(getattr(model, name), mesh=mesh, mp_policy=fp32)
    fully_shard(model, mesh=mesh, mp_policy=bf16)


class Trainer:
    def __init__(self, cfg: QADConfig, env: _Distributed):
        self.cfg, self.env = cfg, env
        self.output = Path(cfg.output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output / "train_log.jsonl"
        self.started = time.monotonic()

        pdd_state, self.pdd_config = load_pdd_checkpoint(cfg.pdd_checkpoint)
        # The heads stay frozen: export them from the source checkpoint instead of gathering them.
        self.source_heads = {
            k: v
            for k, v in pdd_state.items()
            if k.split(".", 1)[0] in ("proj_out", "audio_proj_out")
        }
        self.plans = PDDEvaluationPlans(self.pdd_config, cfg.video_shift, cfg.audio_shift)
        self.video_timesteps, self.audio_timesteps = pdd_evaluation_timesteps(
            self.pdd_config.num_evaluations, cfg.video_shift, cfg.audio_shift
        )

        # Shard the teacher before the student is loaded: H3 is ~62 GB in bf16, so holding both unsharded
        # copies on every rank's CPU would need ~0.5 TB per 4-GPU node.
        self.teacher = build_transformer(cfg, pdd_state, self.pdd_config)
        self.teacher.requires_grad_(False)
        shard(self.teacher, env)
        self.student = build_transformer(cfg, pdd_state, self.pdd_config)
        del pdd_state
        self.num_trainable = freeze_all_but_lora(self.student)

        self.routing = ForcedDenseRouting(cfg.kv_frames, cfg.q_frames)
        self.attention = AttentionController(self.student, cfg.attention_config(), self.routing)
        self.attention_metadata = self.attention.install()
        if cfg.activation_checkpointing:
            checkpoint_transformer_blocks(self.student, self.attention.checkpoint_context_fn)
        shard(self.student, env)
        self.teacher.eval()
        self.student.train()

        self.trainable = [param for _, param in lora_parameters(self.student)]
        self.optimizer = torch.optim.AdamW(
            self.trainable, lr=cfg.learning_rate, weight_decay=cfg.weight_decay, eps=cfg.adam_eps
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda s: _lr_multiplier(
                s,
                max_steps=cfg.max_steps,
                warmup_steps=cfg.warmup_steps,
                lr_scheduler=cfg.lr_scheduler,
                min_lr_ratio=cfg.min_lr_ratio,
            ),
        )
        self.kd: H3KDController = build_kd_controller(
            self.student,
            self.teacher,
            video_weight=cfg.video_weight,
            audio_weight=cfg.audio_weight,
            layer_indices=cfg.layer_indices,
            layer_weight=cfg.layer_weight,
        )
        self.data = H3QADData(
            cfg.data,
            seed=cfg.seed,
            num_evaluations=self.pdd_config.num_evaluations,
            validation_fraction=cfg.validation_fraction,
            validation_max=cfg.validation_max,
            evaluations=self.attention.training_evaluations(self.pdd_config.num_evaluations),
        )
        self.step = 0
        self.bad_steps = 0
        self.last_checkpoint = time.monotonic()
        self.stop_requested = False
        signal.signal(signal.SIGTERM, self._on_sigterm)
        signal.signal(signal.SIGUSR1, self._on_sigterm)

    def _on_sigterm(self, *_):
        self.stop_requested = True

    # ----------------------------------------------------------------------------------------------- inputs
    def _inputs(
        self,
        example,
        evaluation_index: int,
        generator: torch.Generator,
        *,
        step: int | None = None,
        training: bool = False,
    ) -> H3Inputs:
        inputs = make_inputs(
            video_latents=example.video_latents,
            audio_latents=example.audio_latents,
            prompt_embeds=example.prompt_embeds,
            text_token_tags=example.text_token_tags,
            evaluation_index=evaluation_index,
            video_timesteps=self.video_timesteps,
            audio_timesteps=self.audio_timesteps,
            generator=generator,
            condition_latents=example.condition_latents,
            keyframe_anchors=example.keyframe_anchors,
            device=self.env.device,
        )
        for model in (self.teacher, self.student):
            self.plans.apply(model, evaluation_index)
        self.attention.select(evaluation_index=evaluation_index, step=step)
        mode = (
            None
            if step is None
            else torch.Generator().manual_seed(self.cfg.seed * 1_000_003 + step)
        )
        self.attention.prepare(inputs.layout, training=training, generator=mode)
        return inputs

    # ------------------------------------------------------------------------------------------------- step
    def train_step(self) -> dict:
        cfg, env = self.cfg, self.env
        tic = time.perf_counter()
        accum = cfg.gradient_accumulation_steps
        current_lr = float(self.optimizer.param_groups[0]["lr"])
        loss_sums: dict[str, torch.Tensor] = {}
        micro_finite = True
        collector = None
        density = None
        last_inputs: H3Inputs | None = None
        last_eval_index = 0
        last_sparse = False

        self.optimizer.zero_grad(set_to_none=True)
        for micro in range(accum):
            sample_step = self.step * accum + micro
            example, evaluation_index, generator = self.data.train_example(sample_step, env.rank)
            inputs = self._inputs(
                example, evaluation_index, generator, step=self.step, training=True
            )
            sparse = self.attention.sparse
            collect = (
                sparse
                and micro == 0
                and (
                    self.step == 0
                    or (cfg.routing_stats_every and self.step % cfg.routing_stats_every == 0)
                )
            )
            grill = self.attention.config.backend == "grill"
            collector_scope = (
                attention_grill.collect_sol_routing()
                if collect and grill
                else contextlib.nullcontext()
            )
            self.attention.collect_density = collect and not grill
            with self.attention.scope(), collector_scope as micro_collector:
                self.kd(**inputs.transformer_kwargs)
            total, terms = self.kd.loss()
            aux = self.attention.aux_loss()
            if aux is not None:
                total = total + aux
                terms = {**terms, "attention_aux": aux.detach()}
            (total / accum).backward()
            self.kd.clear()
            self.attention.clear()
            micro_density = self.attention.density_report() if collect and not grill else None
            if self.step == 0 and micro == 0:
                self._check_first_step(micro_collector, micro_density)
            if collect:
                collector = micro_collector
                density = micro_density

            micro_finite = micro_finite and bool(torch.isfinite(total.detach()).item())
            for name, value in {"loss": total.detach(), **terms}.items():
                val = value.detach().float()
                loss_sums[name] = val if name not in loss_sums else loss_sums[name] + val
            last_inputs = inputs
            last_eval_index = evaluation_index
            last_sparse = sparse

        grad_norm = torch.nn.utils.clip_grad_norm_(self.trainable, cfg.grad_clip)
        grad_norm = grad_norm.full_tensor() if hasattr(grad_norm, "full_tensor") else grad_norm
        finite = env.agree(
            bool(micro_finite and torch.isfinite(grad_norm).item()),
            dist.ReduceOp.MIN,
        )
        if finite:
            self.optimizer.step()
            self.scheduler.step()
            self.bad_steps = 0
        else:
            self.bad_steps += 1
        self.optimizer.zero_grad(set_to_none=True)

        mean_losses = {name: val / accum for name, val in loss_sums.items()}
        if last_inputs is None:
            raise RuntimeError("No micro-steps ran in train_step.")
        record: dict[str, Any] = dict(mean_across_ranks(mean_losses, env.device))
        record.update(
            step=self.step,
            lr=current_lr,
            evaluation_index=last_eval_index,
            attention="sparse" if last_sparse else "dense",
            video_t=last_inputs.video_timestep,
            audio_t=last_inputs.audio_timestep,
            tokens=last_inputs.layout.sequence_length,
            grad_norm=float(grad_norm),
            skipped=not finite,
            step_seconds=time.perf_counter() - tic,
            max_memory_gib=(
                torch.cuda.max_memory_allocated(env.device) / 2**30
                if env.device.type == "cuda"
                else 0.0
            ),
        )
        if collector is not None:
            record["routing"] = collector.report().overall.to_dict()
        if density is not None:
            record["routing"] = density
        return record

    def _check_first_step(self, collector, density) -> None:
        """Only LoRA factors carry gradients, all of them do, and every replaced layer ran its backend."""
        trainable = {id(param) for param in self.trainable}
        frozen_with_grad = [
            n
            for n, p in self.student.named_parameters()
            if id(p) not in trainable and p.grad is not None
        ]
        lora_without_grad = [n for n, p in lora_parameters(self.student) if p.grad is None]
        if frozen_with_grad or lora_without_grad:
            raise RuntimeError(
                f"First-step gradient check failed: frozen with grad {frozen_with_grad[:3]}, "
                f"LoRA without grad {lora_without_grad[:3]}."
            )
        if not self.attention.sparse:
            return  # a dense first step (schedule warm-up) runs no sparse layer
        if collector is not None:
            modules = len(collector.report().by_module)
        else:
            modules = density["modules"] if density is not None else 0
        if modules != len(self.attention.modules):
            raise RuntimeError(
                f"{modules} modules ran the {self.attention.config.backend} backend; "
                f"{len(self.attention.modules)} replaced."
            )

    # ------------------------------------------------------------------------------------------- validation
    @torch.no_grad()
    def validate(self) -> dict | None:
        plan = self.data.validation_plan()
        if not plan:
            return None
        env = self.env
        self.student.eval()
        sums: dict[str, torch.Tensor] = defaultdict(lambda: torch.zeros((), device=env.device))
        count = torch.zeros((), device=env.device)
        # Every rank runs the same number of forwards (FSDP collectives) and so sees the same keys; padded
        # repeats get weight zero.
        for position in range(
            env.rank, math.ceil(len(plan) / env.world_size) * env.world_size, env.world_size
        ):
            row, evaluation_index, noise_seed = plan[position % len(plan)]
            inputs = self._inputs(
                load_example(row),
                evaluation_index,
                torch.Generator().manual_seed(noise_seed),
                step=self.step,
            )
            with self.attention.scope():
                self.kd(**inputs.transformer_kwargs)
                total, terms = self.kd.loss()
            self.attention.clear()
            weight = 1.0 if position < len(plan) else 0.0
            for name, value in {"loss": total, **terms}.items():
                sums[name] += weight * value.float()
            count += weight
        self.student.train()
        keys = sorted(sums)
        stacked = torch.stack([sums[key] for key in keys] + [count])
        if env.enabled:
            dist.all_reduce(stacked)
        return {f"val_{key}": (stacked[i] / stacked[-1]).item() for i, key in enumerate(keys)}

    # ------------------------------------------------------------------------------------------ checkpoints
    def save_checkpoint(self) -> Path:
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_model_state_dict,
            get_state_dict,
        )

        env = self.env
        directory = self.output / "checkpoints" / f"step_{self.step:06d}"
        options = StateDictOptions(ignore_frozen_params=True)
        model_state, optim_state = get_state_dict(self.student, self.optimizer, options=options)
        dcp.save({"model": model_state, "optim": optim_state}, checkpoint_id=str(directory / "dcp"))
        full = get_model_state_dict(
            self.student,
            options=StateDictOptions(
                full_state_dict=True, cpu_offload=True, ignore_frozen_params=True
            ),
        )
        if env.rank == 0:
            adapter = directory / "adapter"
            save_pdd_checkpoint(
                adapter, export_pdd_state_dict({**self.source_heads, **full}), self.pdd_config
            )
            write_attention_metadata(adapter, self.attention_metadata)
            if "grill" in self.attention_metadata:
                write_grill_metadata(adapter, self.attention_metadata["grill"])
            state = {
                "step": self.step,
                "config": self.cfg.resume_signature(),
                "world_size": env.world_size,
            }
            (directory / "trainer_state.json").write_text(
                json.dumps(state, indent=2) + "\n", encoding="utf-8"
            )
            (directory / "COMPLETE").touch()
            (self.output / "checkpoints" / "latest").write_text(
                directory.name + "\n", encoding="utf-8"
            )
        env.barrier()
        self.last_checkpoint = time.monotonic()
        return directory

    def maybe_resume(self) -> None:
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_state_dict,
            set_state_dict,
        )

        latest = self.output / "checkpoints" / "latest"
        if not latest.is_file():
            return
        directory = self.output / "checkpoints" / latest.read_text(encoding="utf-8").strip()
        if not (directory / "COMPLETE").is_file():
            raise RuntimeError(f"{directory} is not a complete checkpoint.")
        state = json.loads((directory / "trainer_state.json").read_text(encoding="utf-8"))
        current = json.loads(json.dumps(self.cfg.resume_signature()))
        changed = sorted(key for key in current if state["config"].get(key) != current[key])
        if changed:
            raise RuntimeError(f"Cannot resume {directory}: settings changed {changed}.")
        model_state, optim_state = get_state_dict(
            self.student, self.optimizer, options=StateDictOptions(ignore_frozen_params=True)
        )
        loaded = {"model": model_state, "optim": optim_state}
        dcp.load(loaded, checkpoint_id=str(directory / "dcp"))
        set_state_dict(
            self.student,
            self.optimizer,
            model_state_dict=loaded["model"],
            optim_state_dict=loaded["optim"],
            options=StateDictOptions(ignore_frozen_params=True, strict=False),
        )
        self.step = int(state["step"])
        self.scheduler.last_epoch = self.step
        for group, lr in zip(self.optimizer.param_groups, self.scheduler.get_lr()):
            group["lr"] = lr
        _log(
            self.env,
            self.log_path,
            {"event": "resumed", "checkpoint": str(directory), "step": self.step},
        )

    # ------------------------------------------------------------------------------------------------- loop
    def run(self) -> None:
        cfg, env = self.cfg, self.env
        self.maybe_resume()
        _log(
            env,
            self.log_path,
            {
                "event": "start",
                "step": self.step,
                "world_size": env.world_size,
                "trainable_parameters": self.num_trainable,
                "attention": self.attention.config.backend,
                "attention_replaced": len(self.attention.modules),
                "attention_ignored": len(self.attention.ignored),
                "attention_schedule": self.attention_metadata["schedule"],
                "forced_dense": self.routing.describe(),
                "train_examples": [len(rows) for rows in self.data.train_rows],
                "validation_examples": len(self.data.validation_rows),
            },
        )
        while self.step < cfg.max_steps:
            record = self.train_step()
            self.step += 1
            if self.step % cfg.log_every == 0 or record["skipped"] or "routing" in record:
                _log(env, self.log_path, record)
            if self.bad_steps >= cfg.divergence_patience:
                _log(
                    env,
                    self.log_path,
                    {"event": "diverged", "step": self.step, "bad_steps": self.bad_steps},
                )
                raise RuntimeError(
                    f"{self.bad_steps} consecutive non-finite steps; stopping without a checkpoint."
                )
            if cfg.validate_every and self.step % cfg.validate_every == 0:
                metrics = self.validate()
                if metrics is not None:
                    _log(env, self.log_path, {"step": self.step, **metrics})

            elapsed = (time.monotonic() - self.started) / 60
            out_of_time = cfg.time_limit_minutes is not None and elapsed >= cfg.time_limit_minutes
            stop = env.agree(self.stop_requested or out_of_time)
            step_due = bool(
                cfg.checkpoint_every_steps and self.step % cfg.checkpoint_every_steps == 0
            )
            time_due = (
                time.monotonic() - self.last_checkpoint
            ) / 60 >= cfg.checkpoint_every_minutes
            if (
                step_due
                or env.agree(time_due and env.rank == 0)
                or stop
                or self.step == cfg.max_steps
            ):
                path = self.save_checkpoint()
                _log(
                    env,
                    self.log_path,
                    {"event": "checkpoint", "step": self.step, "path": str(path)},
                )
            if stop:
                _log(
                    env,
                    self.log_path,
                    {"event": "stopped", "step": self.step, "reason": "signal or time limit"},
                )
                return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*", help="key=value YAML overrides")
    args = parser.parse_args()
    cfg = QADConfig.load(args.config, args.overrides)
    env = _Distributed()
    torch.manual_seed(cfg.seed)
    try:
        Trainer(cfg, env).run()
    finally:
        if env.enabled:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
