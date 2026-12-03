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

"""CPU checks of the H3 QAD student attention backends (VSA / BSA / SSA) and the dense / sparse schedule.

The block-sparse kernels run on the ``sdpa`` (expanded mask) and ``flex`` (eager flex_attention) executors; the
GPU executors (``fa4``, ``cudnn``) share the routing and are checked on GPU.
"""

import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")
pytest.importorskip("attention_grill")

_FASTGEN_DIR = Path(__file__).resolve().parents[4] / "examples" / "diffusers" / "fastgen"
if str(_FASTGEN_DIR) not in sys.path:
    sys.path.insert(0, str(_FASTGEN_DIR))

from diffusers import MiniMaxH3Transformer3DModel
from h3_qad.data import H3QADData
from h3_qad.forced_dense import ForcedDenseRouting, forced_indices
from h3_qad.infer import install_trained_attention
from h3_qad.layout import build_layout, make_inputs, pdd_evaluation_timesteps
from h3_qad.pdd_lora import PDDConfig, PDDEvaluationPlans, PDDSamplerArm, inject_pdd_adapter
from h3_qad.sparse_attention import (
    AttentionConfig,
    AttentionController,
    EvaluationSchedule,
    block_sparse_attention,
    build_sparse_layout,
    checkpoint_transformer_blocks,
    write_attention_metadata,
)

PDD = PDDConfig(num_steps=8, block_size=2, rank=4, alpha=4.0)
TIMESTEPS = pdd_evaluation_timesteps(8, 12.0, 3.0)
# The tiny model has 4 blocks + 1 refiner; the refiner stays dense here.
SCOPE = {"ignore": ["token_refiner.*"], "expected_replaced": 4, "expected_ignored": 1}
GEOMETRY = {"block_size": 16, "tile": [2, 2, 2]}


def _tiny_h3() -> MiniMaxH3Transformer3DModel:
    torch.manual_seed(0)
    model = MiniMaxH3Transformer3DModel(
        num_attention_heads=2,
        attention_head_dim=128,
        hidden_size=64,
        num_layers=4,
        num_refiner_layers=1,
        ffn_dim=96,
        text_dim=48,
        freq_dim=32,
        time_embed_hidden_dim=64,
        time_embed_dim=32,
    )
    inject_pdd_adapter(model, PDD)
    return model


def _inputs(evaluation_index=1, seed=0, keyframes=0):
    generator = torch.Generator().manual_seed(seed)
    example = {
        "video_latents": torch.randn(24, 4, 8, 12, generator=generator),  # 4 frames of 4 x 6 tokens
        "audio_latents": torch.randn(2, 32, 4, generator=generator),
        "prompt_embeds": torch.randn(5, 48, generator=generator),
        "text_token_tags": torch.ones(5, dtype=torch.long),
    }
    anchors = ()
    if keyframes:
        example["condition_latents"] = torch.randn(1, 24, 1, 8, 12, generator=generator)
        anchors = ("first",)
    inputs = make_inputs(
        **example,
        evaluation_index=evaluation_index,
        video_timesteps=TIMESTEPS[0],
        audio_timesteps=TIMESTEPS[1],
        keyframe_anchors=anchors,
        generator=generator,
    )
    return inputs


def _controller(model, **config):
    cfg = AttentionConfig.from_dict({**SCOPE, **GEOMETRY, **config})
    controller = AttentionController(model, cfg, ForcedDenseRouting(kv_frames=(0, -1)))
    controller.install()
    return controller


def _run(model, controller, inputs, evaluation_index=1, training=False, generator=None):
    PDDEvaluationPlans(PDD, 12.0, 3.0).apply(model, evaluation_index)
    if controller is None:
        return model(**inputs.transformer_kwargs)
    controller.prepare(inputs.layout, training=training, generator=generator)
    with controller.scope():
        return model(**inputs.transformer_kwargs)


def test_sparse_layout_orders_tiles_after_the_forced_prefix():
    layout = build_layout(torch.ones(5, dtype=torch.long), 4, 8, 12, 4, ("first",))
    query, kv = forced_indices(layout, (0, -1), ())
    sparse = build_sparse_layout(layout, query, kv, tile=(2, 2, 2), block_q=16, block_kv=16)

    assert torch.equal(torch.sort(sparse.order).values, torch.arange(layout.sequence_length))
    assert torch.equal(sparse.order[sparse.inverse], torch.arange(layout.sequence_length))
    rows = layout.rows_per_frame
    target = layout.video_indices[layout.num_condition_video_rows :]
    middle = target[rows : 3 * rows]  # frames 1 and 2: the only non-forced frames
    prefix = layout.sequence_length - middle.numel()
    # Everything forced (text, audio, keyframe rows, frames 0 and 3) precedes the tiled frames ...
    assert set(sparse.order[:prefix].tolist()) == set(range(layout.sequence_length)) - set(
        middle.tolist()
    )
    # ... which are walked one 2 x 2 x 2 tile (8 tokens: both frames, 2 rows, 2 columns) at a time.
    coords = layout.position_ids[sparse.order[prefix:]]
    for tile in coords.view(-1, 8, 3):
        assert torch.unique(tile[:, 0]).numel() == 2
        assert torch.unique(tile[:, 1]).numel() == 2 and torch.unique(tile[:, 2]).numel() == 2
    # Forced query rows and key columns only touch prefix blocks.
    assert not bool(sparse.forced_q_blocks[prefix // 16 + 1 :].any())
    assert not bool(sparse.forced_kv_blocks[prefix // 16 + 1 :].any())
    assert bool(sparse.forced_q_blocks[0]) and bool(sparse.forced_kv_blocks.any())


def test_flex_executor_matches_the_masked_reference():
    """Forward on CPU (flex has no CPU backward); the GPU executors' gradients: bench/check_executors.py."""
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 75, 2, 128) for _ in range(3))  # partial last block
    selection = torch.rand(1, 2, 5, 5) < 0.5
    selection[..., 0] = True
    want = block_sparse_attention(q, k, v, selection, 16, 16, 128**-0.5, "sdpa")
    got = block_sparse_attention(q, k, v, selection, 16, 16, 128**-0.5, "flex")
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    # Different query / key block sizes (BSA's compacted queries).
    want = block_sparse_attention(q[:, :40], k, v, selection, 8, 16, 128**-0.5, "sdpa")
    got = block_sparse_attention(q[:, :40], k, v, selection, 8, 16, 128**-0.5, "flex")
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("executor", ["sdpa", "flex"])
@pytest.mark.parametrize(
    "config",
    [
        {"backend": "vsa", "density": 1.0, "coarse": False},
        {"backend": "bsa", "kv_mass": 1.0, "max_density": 1.0},
        {"backend": "ssa", "density": 1.0},
    ],
    ids=["vsa", "bsa", "ssa"],
)
def test_every_block_selected_reproduces_dense_attention(config, executor):
    """With all key blocks selected the reordered block-sparse path is exactly dense attention."""
    dense, model = _tiny_h3(), _tiny_h3()
    controller = _controller(model, executor=executor, **config)
    inputs = _inputs(keyframes=1)
    with torch.no_grad():
        want, got = _run(dense, None, inputs), _run(model, controller, inputs)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)


def test_schedule_runs_dense_evaluations_and_warmup_dense():
    dense, model = _tiny_h3(), _tiny_h3()
    controller = _controller(
        model, backend="vsa", density=0.25, dense_evaluations=[0, 3], dense_until_step=10,
        executor="sdpa",
    )  # fmt: skip
    assert controller.sparse_for(evaluation_index=0) is False
    assert controller.sparse_for(evaluation_index=2, step=5) is False
    assert controller.sparse_for(evaluation_index=2, step=10) is True
    assert controller.training_evaluations(PDD.num_evaluations) == [1, 2]  # 4 evaluations
    with pytest.raises(ValueError, match="dense_evaluations"):
        controller.training_evaluations(3)

    inputs = _inputs()
    with torch.no_grad():
        want = _run(dense, None, inputs, evaluation_index=0)
        controller.select(evaluation_index=0)
        same = _run(model, controller, inputs, evaluation_index=0)
        controller.select(evaluation_index=2, step=10)
        sparse = _run(model, controller, inputs, evaluation_index=0)
    for a, b in zip(same, want):
        assert torch.equal(a, b)
    assert not torch.allclose(sparse[0], want[0], atol=1e-4)

    # Inference: the sampler arm drives the schedule call by call.
    arm = PDDSamplerArm(model, PDDEvaluationPlans(PDD, 12.0, 3.0), [EvaluationSchedule(controller)])
    seen = []
    model.register_forward_pre_hook(lambda *_: seen.append(controller.sparse))
    controller.prepare(inputs.layout)
    with torch.no_grad(), controller.scope():
        for _ in range(8):
            model(**inputs.transformer_kwargs)
    arm.remove()
    assert seen == [False, True, True, False] * 2


def test_training_draws_only_sparse_evaluations(tmp_path):
    (tmp_path / "index.jsonl").write_text(
        "".join(f'{{"id": "{i}", "file": "samples/{i}.safetensors"}}\n' for i in range(4))
    )
    data = H3QADData(
        [{"path": str(tmp_path)}], seed=1, num_evaluations=8, validation_fraction=0.0,
        evaluations=[1, 2, 3, 4, 5, 6],
    )  # fmt: skip
    import h3_qad.data as data_module

    original = data_module.load_example
    data_module.load_example = lambda row: row
    try:
        drawn = {data.train_example(step, 0)[1] for step in range(200)}
    finally:
        data_module.load_example = original
    assert drawn == {1, 2, 3, 4, 5, 6}


def test_ssa_alignment_loss_counts_each_layer_once_under_checkpointing():
    model = _tiny_h3()
    controller = _controller(model, backend="ssa", density=0.25, executor="sdpa")
    checkpoint_transformer_blocks(model, controller.checkpoint_context_fn)
    for param in model.parameters():
        param.requires_grad_(False)
    hidden = model.proj_in.weight
    hidden.requires_grad_(True)
    inputs = _inputs()
    video, audio = _run(
        model, controller, inputs, training=True, generator=torch.Generator().manual_seed(3)
    )
    aux = controller.aux_loss()
    assert len(controller._aux) == 4 and aux.item() > 0
    (video.float().square().mean() + aux).backward()
    assert len(controller._aux) == 4  # the recompute in backward did not add terms
    assert hidden.grad is not None and bool(torch.isfinite(hidden.grad).all())
    controller.clear()
    with torch.no_grad():
        _run(model, controller, inputs, training=False)
    assert controller.aux_loss() is None  # inference runs sparse only


def test_bsa_query_pruning_runs_forward_and_backward():
    flex_model = _tiny_h3()
    flex_controller = _controller(
        flex_model, backend="bsa", kv_mass=0.8, query_keep=0.5, executor="flex", block_size=32
    )
    with torch.no_grad():  # flex: forward only on CPU
        flex = _run(flex_model, flex_controller, _inputs())
    model = _tiny_h3()
    controller = _controller(
        model, backend="bsa", kv_mass=0.8, query_keep=0.5, executor="sdpa", block_size=32
    )
    for param in model.parameters():
        param.requires_grad_(False)
    model.proj_in.weight.requires_grad_(True)
    controller.collect_density = True
    video, _ = _run(model, controller, _inputs())
    video.float().square().mean().backward()
    report = controller.density_report()
    assert report["modules"] == 4 and 0 < report["block_density"] <= 1
    torch.testing.assert_close(video.detach(), flex[0], rtol=1e-4, atol=1e-4)
    assert bool(torch.isfinite(model.proj_in.weight.grad).all())


def test_attention_metadata_rebuilds_the_trained_backend(tmp_path):
    model = _tiny_h3()
    controller = _controller(
        model, backend="vsa", density=0.5, executor="sdpa", dense_evaluations=[0]
    )
    write_attention_metadata(tmp_path / "adapter", controller.metadata())
    fresh = _tiny_h3()
    rebuilt, hook, metadata = install_trained_attention(
        fresh, tmp_path / "adapter" / "attention" / "attention.json"
    )
    # The scope is pinned to the exact module names (and counts) training replaced and ignored.
    want = {**controller.config.to_dict(), "ignore": ["token_refiner.refiner_blocks.0.attn"]}
    assert rebuilt.config.to_dict() == want
    assert list(rebuilt.modules) == list(controller.modules) and metadata["backend"] == "vsa"
    assert (rebuilt.routing.kv_frames, rebuilt.routing.q_frames) == ((0, -1), ())

    # The inference hook recovers the layout from the transformer call: same output as training's path.
    inputs = _inputs(keyframes=1)
    with torch.no_grad():
        trained = _run(model, controller, inputs)
        PDDEvaluationPlans(PDD, 12.0, 3.0).apply(fresh, 1)
        inferred = fresh(**inputs.transformer_kwargs)
    for a, b in zip(inferred, trained):
        assert torch.equal(a, b)
    hook.remove()

    rebuilt_dense, _, _ = install_trained_attention(
        _tiny_h3(), tmp_path / "adapter" / "attention" / "attention.json", dense_evaluations=[]
    )
    assert rebuilt_dense.config.dense_evaluations == []


def test_bsa_nvfp4_config_validation():
    for block_size in (64, 128):
        cfg = AttentionConfig.from_dict(
            {**SCOPE, "backend": "vsa", "executor": "bsa_nvfp4", "block_size": block_size}
        )
        assert cfg.executor == "bsa_nvfp4" and cfg.block_size == block_size

    with pytest.raises(ValueError, match="block_size 64"):
        AttentionConfig.from_dict(
            {**SCOPE, "backend": "vsa", "executor": "bsa_nvfp4", "block_size": 32}
        )
    with pytest.raises(ValueError, match="one block size"):
        AttentionConfig.from_dict(
            {
                **SCOPE,
                "backend": "vsa",
                "executor": "bsa_nvfp4",
                "block_size": 128,
                "kv_block_size": 64,
            }
        )
    with pytest.raises(ValueError, match="query_keep"):
        AttentionConfig.from_dict(
            {
                **SCOPE,
                "backend": "bsa",
                "executor": "bsa_nvfp4",
                "block_size": 128,
                "query_keep": 0.5,
            }
        )


def test_bsa_nvfp4_ste_forward_and_backward_on_cpu(monkeypatch):
    """Stubbed NVFP4 forward + BF16 block-sparse STE backward recomputation, including checkpointing."""
    import h3_qad.sparse_attention as sa

    captured_calls = []

    def fake_nvfp4_fwd(q_bhsd, k_bhsd, v_bhsd, index, count, block_sizes, block, scale):
        captured_calls.append((tuple(q_bhsd.shape), block_sizes.tolist(), block))
        # Simulate quantized forward output by adding a small deterministic perturbation to SDPA.
        out = sa._run_sdpa(
            q_bhsd.transpose(1, 2),
            k_bhsd.transpose(1, 2),
            v_bhsd.transpose(1, 2),
            selection_ref,
            block,
            block,
            scale,
        )
        return (out + 0.05).transpose(1, 2).contiguous()

    monkeypatch.setattr(sa, "_bsa_nvfp4_forward_bhsd", fake_nvfp4_fwd)

    torch.manual_seed(7)
    tokens, block = 75, 64  # partial last block: 64 + 11
    q = torch.randn(1, tokens, 2, 128, requires_grad=True)
    k = torch.randn(1, tokens, 2, 128, requires_grad=True)
    v = torch.randn(1, tokens, 2, 128, requires_grad=True)
    selection_ref = torch.tensor([[[[True, True], [False, True]], [[True, False], [True, True]]]])
    grad = torch.randn(1, tokens, 2, 128)
    scale = 128**-0.5

    ref_q, ref_k, ref_v = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    ref_out = block_sparse_attention(
        ref_q, ref_k, ref_v, selection_ref, block, block, scale, "sdpa"
    )
    ref_out.backward(grad)

    out = block_sparse_attention(q, k, v, selection_ref, block, block, scale, "bsa_nvfp4")
    # Forward comes from the NVFP4 path (includes +0.05 perturbation); tail block_sizes is [64, 11].
    assert captured_calls == [((1, 2, tokens, 128), [64, 11], 64)]
    torch.testing.assert_close(out.detach(), ref_out.detach() + 0.05, rtol=1e-4, atol=1e-5)

    # Backward uses exact BF16/FP32 block-sparse recomputation (STE), matching ref gradients exactly.
    out.backward(grad)
    for got_g, want_g in zip((q.grad, k.grad, v.grad), (ref_q.grad, ref_k.grad, ref_v.grad)):
        torch.testing.assert_close(got_g, want_g, rtol=1e-4, atol=1e-5)

    # Subset requires_grad (only Q) works cleanly.
    q_only = q.detach().clone().requires_grad_(True)
    out_q = block_sparse_attention(
        q_only, k.detach(), v.detach(), selection_ref, block, block, scale, "bsa_nvfp4"
    )
    out_q.backward(grad)
    torch.testing.assert_close(q_only.grad, ref_q.grad, rtol=1e-4, atol=1e-5)

    # Double backward is explicitly rejected.
    q_db = q.detach().clone().requires_grad_(True)
    out_db = block_sparse_attention(
        q_db, k.detach(), v.detach(), selection_ref, block, block, scale, "bsa_nvfp4"
    )
    with pytest.raises(NotImplementedError, match="double backward"):
        torch.autograd.grad(out_db, q_db, grad, create_graph=True)

    # End-to-end inside AttentionController + non-reentrant checkpointing on tiny H3.
    def fake_nvfp4_fwd_generic(q_bhsd, k_bhsd, v_bhsd, index, count, block_sizes, blk, sc):
        # Compute exact sparse output from index/count/block_sizes to verify controller integration.
        batch, heads = q_bhsd.shape[:2]
        n_q, n_kv = index.shape[2], block_sizes.numel()
        sel = torch.zeros((batch, heads, n_q, n_kv), dtype=torch.bool)
        for b in range(batch):
            for h in range(heads):
                for qb in range(n_q):
                    sel[b, h, qb, index[b, h, qb, : int(count[b, h, qb])]] = True
        return (
            sa._run_sdpa(
                q_bhsd.transpose(1, 2),
                k_bhsd.transpose(1, 2),
                v_bhsd.transpose(1, 2),
                sel,
                blk,
                blk,
                sc,
            )
            .transpose(1, 2)
            .contiguous()
        )

    monkeypatch.setattr(sa, "_bsa_nvfp4_forward_bhsd", fake_nvfp4_fwd_generic)
    model = _tiny_h3()
    controller = _controller(model, backend="vsa", density=0.5, executor="bsa_nvfp4", block_size=64)
    checkpoint_transformer_blocks(model, controller.checkpoint_context_fn)
    for param in model.parameters():
        param.requires_grad_(False)
    model.proj_in.weight.requires_grad_(True)
    video, _ = _run(model, controller, _inputs(), training=True)
    video.float().square().mean().backward()
    assert model.proj_in.weight.grad is not None and bool(
        torch.isfinite(model.proj_in.weight.grad).all()
    )
