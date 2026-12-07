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

"""CPU checks of the MiniMax-H3 QAD example on a tiny transformer (no attention-grill kernels run here)."""

import copy
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")
attention_grill = pytest.importorskip("attention_grill")

# Put examples/diffusers/fastgen on sys.path, as the other fastgen example tests do.
_FASTGEN_DIR = Path(__file__).resolve().parents[4] / "examples" / "diffusers" / "fastgen"
if str(_FASTGEN_DIR) not in sys.path:
    sys.path.insert(0, str(_FASTGEN_DIR))

from diffusers import MiniMaxH3Transformer3DModel
from h3_qad.distill import build_kd_controller
from h3_qad.forced_dense import (
    ForcedDenseRouting,
    checkpoint_transformer_blocks,
    forced_indices,
    layout_from_transformer_kwargs,
)
from h3_qad.grill import grill_metadata, replace_student_attention, write_grill_metadata
from h3_qad.infer import install_trained_attention
from h3_qad.layout import build_layout, make_inputs, pdd_evaluation_timesteps
from h3_qad.pdd_lora import (
    PDDConfig,
    PDDEvaluationPlans,
    export_pdd_state_dict,
    freeze_all_but_lora,
    inject_pdd_adapter,
    load_pdd_checkpoint,
    load_pdd_weights,
    lora_parameters,
    pdd_adapter_parameter_names,
    save_pdd_checkpoint,
)
from h3_qad.smooth_qk import SmoothQKCalibrator, attention_module_names, save_calibration

PDD = PDDConfig(num_steps=8, block_size=2, rank=4, alpha=4.0)


def _tiny_h3(num_layers: int = 4) -> MiniMaxH3Transformer3DModel:
    torch.manual_seed(0)
    return MiniMaxH3Transformer3DModel(
        num_attention_heads=2,
        attention_head_dim=128,
        hidden_size=64,
        num_layers=num_layers,
        num_refiner_layers=1,
        ffn_dim=96,
        text_dim=48,
        freq_dim=32,
        time_embed_hidden_dim=64,
        time_embed_dim=32,
    )


def _random_adapter(model) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    return {
        name: 0.05 * torch.randn(param.shape, generator=generator).to(torch.bfloat16)
        for name, param in model.named_parameters()
        if name in set(pdd_adapter_parameter_names(model))
    }


def _example(frames: int = 3, text: int = 5, audio: int = 4, keyframes: int = 0) -> dict:
    generator = torch.Generator().manual_seed(2)
    example = {
        "video_latents": torch.randn(24, frames, 4, 6, generator=generator),
        "audio_latents": torch.randn(2, 32, audio, generator=generator),
        "prompt_embeds": torch.randn(text, 48, generator=generator),
        "text_token_tags": torch.ones(text, dtype=torch.long),
    }
    if keyframes:
        example["condition_latents"] = torch.randn(keyframes, 24, 1, 4, 6, generator=generator)
    return example


@pytest.mark.parametrize(
    ("anchors", "kv_frames", "q_frames", "kv_parts"),
    [
        ((), (0, -1), (), ["t0", "t2"]),
        (("first",), (0,), (), ["t0", "k0"]),
        (("first", "last"), (0,), (), ["t0", "k0"]),
        (("first", "last"), (0, -1), (-1,), ["t0", "k0", "t2", "k1"]),
    ],
)
def test_forced_indices_follow_keyframe_anchors(anchors, kv_frames, q_frames, kv_parts):
    layout = build_layout(torch.ones(5, dtype=torch.long), 3, 8, 12, 4, anchors)
    rows = layout.rows_per_frame
    condition = layout.video_indices[: layout.num_condition_video_rows]
    target = layout.video_indices[layout.num_condition_video_rows :]
    part = {f"t{f}": target[f * rows : (f + 1) * rows] for f in range(3)}
    part.update({f"k{k}": condition[k * rows : (k + 1) * rows] for k in range(len(anchors))})

    query, kv = forced_indices(layout, kv_frames, q_frames)

    assert set(kv.tolist()) == {int(i) for name in kv_parts for i in part[name]}
    expected_query = set(layout.text_indices.tolist()) | set(layout.audio_indices.tolist())
    for frame in q_frames:
        expected_query |= set(part[f"t{frame % 3}"].tolist())
        if anchors and frame % 3 == 2:
            expected_query |= set(part["k1"].tolist())
    assert set(query.tolist()) == expected_query


def test_checkpoint_recompute_reenters_forced_selection():
    """Without the context_fn the recompute would run with no forced selection (and so a different route)."""
    from attention_grill._sol_routing import _ACTIVE_FORCED_DENSE_SOL_KV_TOKENS

    seen = []

    class Probe(torch.nn.Module):
        def forward(self, x):
            active = _ACTIVE_FORCED_DENSE_SOL_KV_TOKENS.get()
            seen.append(None if active is None else torch.cat(active.sources).tolist())
            return x.sin()  # saves x, so backward has to recompute this forward

    holder = torch.nn.Module()
    holder.transformer_blocks = torch.nn.ModuleList([Probe()])
    routing = ForcedDenseRouting(kv_frames=(0,))
    layout = build_layout(torch.ones(2, dtype=torch.long), 2, 4, 4, 1)
    routing.select(layout)
    checkpoint_transformer_blocks(holder, routing)

    x = torch.ones(3, requires_grad=True)
    with routing.scope():
        y = holder.transformer_blocks[0](x)
    routing.select(
        build_layout(torch.ones(7, dtype=torch.long), 2, 4, 4, 1)
    )  # the next example moves on
    y.sum().backward()

    assert len(seen) == 2 and seen[1] is not None
    assert set(seen[1]) == set(seen[0])


def test_pdd_checkpoint_round_trip(tmp_path):
    model = _tiny_h3()
    names = inject_pdd_adapter(model, PDD)
    assert (
        len(names) == 4 * 7 + 1 * 6
    )  # blocks x (attn q/k/v/out, ff x2, adaln) + refiner x (attn, ff)
    state = _random_adapter(model)
    load_pdd_weights(model, state)

    save_pdd_checkpoint(tmp_path, export_pdd_state_dict(model.state_dict()), PDD)
    reloaded_state, reloaded_config = load_pdd_checkpoint(tmp_path)
    assert reloaded_config == PDD
    fresh = _tiny_h3()
    inject_pdd_adapter(fresh, reloaded_config)
    load_pdd_weights(fresh, reloaded_state)

    timesteps = pdd_evaluation_timesteps(PDD.num_evaluations, 12.0, 3.0)
    inputs = make_inputs(
        **_example(),
        evaluation_index=1,
        video_timesteps=timesteps[0],
        audio_timesteps=timesteps[1],
        generator=torch.Generator().manual_seed(3),
    )
    plans = PDDEvaluationPlans(PDD, 12.0, 3.0)
    outputs = []
    for transformer in (model, fresh):
        plans.apply(transformer, 1)
        with torch.no_grad():
            outputs.append(transformer(**inputs.transformer_kwargs))
    for a, b in zip(*outputs):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    plans.apply(model, 2)
    with torch.no_grad():
        other = model(**inputs.transformer_kwargs)
    assert not torch.equal(other[0], outputs[0][0])

    with pytest.raises(RuntimeError, match="missing"):
        load_pdd_weights(fresh, {k: v for k, v in reloaded_state.items() if "lora_up" not in k})


def test_make_inputs_uses_pipeline_schedule_and_layout():
    video_t, audio_t = pdd_evaluation_timesteps(8, 12.0, 3.0)
    from diffusers import MiniMaxH3Scheduler

    scheduler = MiniMaxH3Scheduler(shift=12.0)
    scheduler.set_timesteps(9)
    torch.testing.assert_close(video_t, scheduler.timesteps.cpu(), rtol=0, atol=0)
    assert bool((video_t[1:] > video_t[:-1]).all()) and bool((audio_t > video_t)[1:].all())

    example = _example(keyframes=1)
    inputs = make_inputs(
        **example,
        evaluation_index=3,
        video_timesteps=video_t,
        audio_timesteps=audio_t,
        keyframe_anchors=("first",),
        generator=torch.Generator().manual_seed(0),
    )
    kwargs, layout = inputs.transformer_kwargs, inputs.layout
    assert kwargs["hidden_states"].shape == (1, layout.video_indices.numel(), 96)
    assert kwargs["audio_hidden_states"].shape == (1, 2 * 4, 32)
    row_t = kwargs["timestep"][kwargs["timestep_indices"]]
    assert torch.allclose(row_t[layout.video_indices[layout.rows_per_frame :]], video_t[3])
    assert torch.allclose(row_t[layout.video_indices[: layout.rows_per_frame]], torch.tensor(0.999))
    assert torch.allclose(row_t[layout.audio_indices], audio_t[3])

    model = _tiny_h3()
    inject_pdd_adapter(model, PDD)
    with torch.no_grad():
        video, audio = model(**kwargs)
    assert (
        video.shape == kwargs["hidden_states"].shape
        and audio.shape == kwargs["audio_hidden_states"].shape
    )


def test_kd_controller_trains_only_lora():
    teacher = _tiny_h3()
    inject_pdd_adapter(teacher, PDD)
    load_pdd_weights(teacher, _random_adapter(teacher))
    student = copy.deepcopy(teacher)
    teacher.requires_grad_(False)
    freeze_all_but_lora(student)
    routing = ForcedDenseRouting(kv_frames=(0, -1))
    checkpoint_transformer_blocks(student, routing)
    controller = build_kd_controller(student, teacher, layer_indices=(0, 3), layer_weight=3.0)

    timesteps = pdd_evaluation_timesteps(PDD.num_evaluations, 12.0, 3.0)
    inputs = make_inputs(
        **_example(),
        evaluation_index=0,
        video_timesteps=timesteps[0],
        audio_timesteps=timesteps[1],
        generator=torch.Generator().manual_seed(4),
    )
    plans = PDDEvaluationPlans(PDD, 12.0, 3.0)
    for transformer in (teacher, student):
        plans.apply(transformer, 0)
    routing.select(inputs.layout)

    def step():
        with routing.scope():
            controller(**inputs.transformer_kwargs)
        total, terms = controller.loss()
        return total, terms

    total, terms = step()
    assert set(terms) == {
        "output_rel_mse",
        "block0_cosine",
        "block3_cosine",
        "video_rel_mse",
        "audio_rel_mse",
    }
    assert total.item() == pytest.approx(0.0, abs=1e-6)

    with torch.no_grad():
        for _, param in lora_parameters(student):
            param.add_(0.05 * torch.randn_like(param))
    total, terms = step()
    assert total.item() > 0 and terms["block3_cosine"].item() > 0
    total.backward()
    controller.clear()
    lora = {id(param) for _, param in lora_parameters(student)}
    for name, param in student.named_parameters():
        assert (param.grad is not None) == (id(param) in lora), name


@pytest.mark.parametrize("anchors", [(), ("first",), ("first", "last")])
def test_inference_recovers_training_layout(anchors):
    """The inference hook must force the same positions training forced, read from the transformer's kwargs."""
    timesteps = pdd_evaluation_timesteps(8, 12.0, 3.0)
    example = _example(frames=4, keyframes=len(anchors))
    inputs = make_inputs(
        **example,
        evaluation_index=2,
        video_timesteps=timesteps[0],
        audio_timesteps=timesteps[1],
        keyframe_anchors=anchors,
    )
    recovered = layout_from_transformer_kwargs(inputs.transformer_kwargs)
    assert recovered.keyframe_anchors == anchors
    assert recovered.rows_per_frame == inputs.layout.rows_per_frame
    assert recovered.num_condition_video_rows == inputs.layout.num_condition_video_rows
    for got, want in zip(
        forced_indices(recovered, (0, -1), (-1,)), forced_indices(inputs.layout, (0, -1), (-1,))
    ):
        assert torch.equal(got, want)


def test_calibration_and_trained_attention_round_trip(tmp_path):
    """Capture leaves the dense outputs unchanged, the artifact installs with the H3 training recipe, and the
    metadata training writes rebuilds that attention for inference."""
    model, reference = _tiny_h3(), _tiny_h3()
    ignore = ["transformer_blocks.0.attn", "token_refiner.*"]
    targets = attention_module_names(model, ignore)
    calibrator = SmoothQKCalibrator(model, targets, calls_per_prompt=2)
    calibrator.install()
    timesteps = pdd_evaluation_timesteps(8, 12.0, 3.0)
    for prompt in range(2):
        with calibrator.prompt():
            for evaluation in (0, 5):
                inputs = make_inputs(
                    **_example(),
                    evaluation_index=evaluation,
                    video_timesteps=timesteps[0],
                    audio_timesteps=timesteps[1],
                    generator=torch.Generator().manual_seed(prompt),
                )
                with torch.no_grad():
                    for got, want in zip(
                        model(**inputs.transformer_kwargs), reference(**inputs.transformer_kwargs)
                    ):
                        assert torch.equal(got, want)
    with pytest.raises(RuntimeError, match="calls per module"), calibrator.prompt():
        model(**inputs.transformer_kwargs)
    anchors, statistics = calibrator.finalize()
    calibrator.remove()
    assert statistics["prompts"] == 2 and len(anchors) == 2 * len(targets)

    save_calibration(tmp_path / "calibration", anchors, {"producer": "test"})
    pytest.importorskip("triton")  # grill's static backend imports its kernels at install time
    recipe = (
        Path(attention_grill.__file__).parent
        / "recipes"
        / (
            "nvfp4-q4over6-static-smooth-qk-fp8-pv-sol-attention-q64-kv64-tau1p5-order0-quantized-ste-tail-compressed-bps8.yaml"
        )
    )
    report = replace_student_attention(
        reference, recipe, tmp_path / "calibration", ignore, len(targets), 2
    )
    assert report.replaced == targets

    # What training records next to the adapter rebuilds the same attention for inference.
    policy = ForcedDenseRouting(kv_frames=(0, -1), q_frames=(-1,)).describe()
    write_grill_metadata(
        tmp_path / "adapter", grill_metadata(report, recipe, tmp_path / "calibration", policy)
    )
    controller, hook, _ = install_trained_attention(
        _tiny_h3(), tmp_path / "adapter" / "attention_grill" / "grill.json"
    )
    assert (controller.routing.kv_frames, controller.routing.q_frames) == ((0, -1), (-1,))
    assert controller.config.backend == "grill" and list(controller.modules) == targets
    hook.remove()


def test_long_run_configs_and_lr_schedule():
    """Shipped YAML configs load cleanly with long-run settings and valid LR warmup / decay."""
    from h3_qad.train import QADConfig, _lr_multiplier

    configs_dir = (
        Path(__file__).parents[4] / "examples" / "diffusers" / "fastgen" / "h3_qad" / "configs"
    )
    for name in ("pai8_qad.yaml", "pai8_bsa_nvfp4_qad.yaml"):
        cfg = QADConfig.load(configs_dir / name, [])
        assert cfg.max_steps >= 5000
        assert cfg.warmup_steps > 0 and cfg.warmup_steps < cfg.max_steps
        assert cfg.lr_scheduler == "cosine" and 0.0 < cfg.min_lr_ratio < 1.0
        assert cfg.gradient_accumulation_steps >= 1
        assert cfg.checkpoint_every_steps is not None and cfg.checkpoint_every_steps >= 100
        assert cfg.time_limit_minutes is None
        cfg.attention_config()

    # Linear warmup -> peak -> cosine decay -> floor at min_lr_ratio (never rebounds past max_steps).
    assert _lr_multiplier(
        0, max_steps=1000, warmup_steps=100, lr_scheduler="cosine", min_lr_ratio=0.1
    ) == pytest.approx(0.01)
    assert _lr_multiplier(
        99, max_steps=1000, warmup_steps=100, lr_scheduler="cosine", min_lr_ratio=0.1
    ) == pytest.approx(1.0)
    assert _lr_multiplier(
        100, max_steps=1000, warmup_steps=100, lr_scheduler="cosine", min_lr_ratio=0.1
    ) == pytest.approx(1.0)
    assert _lr_multiplier(
        550, max_steps=1000, warmup_steps=100, lr_scheduler="cosine", min_lr_ratio=0.1
    ) == pytest.approx(0.55)
    assert _lr_multiplier(
        1000, max_steps=1000, warmup_steps=100, lr_scheduler="cosine", min_lr_ratio=0.1
    ) == pytest.approx(0.1)
    assert _lr_multiplier(
        1500, max_steps=1000, warmup_steps=100, lr_scheduler="cosine", min_lr_ratio=0.1
    ) == pytest.approx(0.1)

    # Constant schedule holds 1.0 after warmup.
    assert _lr_multiplier(
        50, max_steps=1000, warmup_steps=100, lr_scheduler="constant", min_lr_ratio=0.1
    ) == pytest.approx(0.51)
    assert _lr_multiplier(
        800, max_steps=1000, warmup_steps=100, lr_scheduler="constant", min_lr_ratio=0.1
    ) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="lr_scheduler"):
        QADConfig(
            model_path="m", pdd_checkpoint="p", data=[], output_dir="o", lr_scheduler="linear"
        )
    with pytest.raises(ValueError, match="gradient_accumulation_steps"):
        QADConfig(
            model_path="m",
            pdd_checkpoint="p",
            data=[],
            output_dir="o",
            gradient_accumulation_steps=0,
        )


def test_trainer_grad_accum_and_lr_schedule_step(tmp_path, monkeypatch):
    """Stubbed CPU Trainer runs gradient accumulation + warmup/cosine LR + resume LR sync."""
    import json

    import h3_qad.train as train_mod
    from h3_qad.train import QADConfig, Trainer, _lr_multiplier
    from safetensors.torch import save_file

    # Prepare a tiny 2-example safetensors dataset and PDD checkpoint.
    data_dir = tmp_path / "data"
    (data_dir / "samples").mkdir(parents=True)
    rows = []
    for idx in range(2):
        ex = _example()
        save_file(ex, str(data_dir / "samples" / f"{idx:02d}.safetensors"))
        rows.append({"id": f"{idx:02d}", "file": f"samples/{idx:02d}.safetensors"})
    (data_dir / "index.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )

    base = _tiny_h3()
    inject_pdd_adapter(base, PDD)
    pdd_dir = tmp_path / "pdd"
    save_pdd_checkpoint(pdd_dir, _random_adapter(base), PDD)

    class _FakeEnv:
        enabled = False
        device = torch.device("cpu")
        rank = 0
        world_size = 1

        def agree(self, flag: bool, op=None) -> bool:
            return flag

        def barrier(self) -> None:
            return None

    monkeypatch.setattr(
        train_mod, "build_transformer", lambda cfg, state, pcfg: copy.deepcopy(base)
    )
    monkeypatch.setattr(train_mod, "shard", lambda model, env: None)

    cfg = QADConfig(
        model_path="unused",
        pdd_checkpoint=str(pdd_dir),
        data=[{"path": str(data_dir), "weight": 1.0}],
        output_dir=str(tmp_path / "out"),
        attention={"backend": "vsa", "density": 0.5, "executor": "sdpa", "block_size": 16},
        grill_ignore=["transformer_blocks.0.attn", "token_refiner.*"],
        expected_replaced=3,
        expected_ignored=2,
        layer_indices=[0, 3],
        max_steps=4,
        learning_rate=1e-4,
        lr_scheduler="cosine",
        warmup_steps=2,
        min_lr_ratio=0.1,
        gradient_accumulation_steps=2,
        validation_fraction=0.0,
        activation_checkpointing=False,
    )
    trainer = Trainer(cfg, _FakeEnv())  # type: ignore[arg-type]
    # Perturb student LoRA so losses and gradients are non-zero.
    with torch.no_grad():
        for p in trainer.trainable:
            p.add_(0.05 * torch.randn_like(p))

    lrs = []
    for step in range(3):
        rec = trainer.train_step()
        assert not rec["skipped"]
        lrs.append(rec["lr"])
        trainer.step += 1

    expected = [
        cfg.learning_rate
        * _lr_multiplier(
            s,
            max_steps=cfg.max_steps,
            warmup_steps=cfg.warmup_steps,
            lr_scheduler=cfg.lr_scheduler,
            min_lr_ratio=cfg.min_lr_ratio,
        )
        for s in range(3)
    ]
    assert lrs == pytest.approx(expected)
    # Next step LR matches step 3 after scheduler.step().
    expected_step3 = cfg.learning_rate * _lr_multiplier(
        3,
        max_steps=cfg.max_steps,
        warmup_steps=cfg.warmup_steps,
        lr_scheduler=cfg.lr_scheduler,
        min_lr_ratio=cfg.min_lr_ratio,
    )
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(expected_step3)
