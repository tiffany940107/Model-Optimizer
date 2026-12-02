#!/bin/bash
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

# End-to-end smoke run of the example on one GPU at a small size (256 x 448, 124 frames): calibration, teacher
# data, a few QAD steps (with validation, checkpoint and resume) per student attention backend, and inference.
#
#   H3=/path/to/MiniMax-H3 PDD=/path/to/MiniMax-H3-FL2VA-Acc-8Step.safetensors \
#   GRILL_RECIPE=/path/to/attention-grill/src/attention_grill/recipes/<recipe>.yaml OUT=/path/to/out \
#   bash h3_qad/tools/e2e_smoke.sh
#
# STAGES selects the steps (default: all): calibrate data train_grill train_vsa train_ssa train_bsa infer.
# H3QAD_CHECK_FINITE=1 makes the first non-finite sparse attention layer raise.
set -euo pipefail
: "${H3:?MiniMax-H3 Diffusers repo}" "${PDD:?PAI 8-step PDD checkpoint}" "${GRILL_RECIPE:?grill recipe}"
: "${OUT:?output directory}"
TOOLS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROMPTS=$TOOLS/e2e_prompts
RES=(--height 256 --width 448 --num-frames 124)
STAGES=${STAGES:-"calibrate data train_grill train_vsa train_ssa train_bsa infer"}
RUN="${TORCHRUN:-torchrun} --standalone --nproc-per-node 1 -m"
cd "$TOOLS/../.."  # examples/diffusers/fastgen
mkdir -p "$OUT"

stage() { echo; echo "=================== $1  $(date +%T)"; }
has() { [[ " $STAGES " == *" $1 "* ]]; }

if has calibrate; then
    stage calibrate
    rm -rf "$OUT/calibration"
    $RUN h3_qad.calibrate --model-path "$H3" --pdd-checkpoint "$PDD" --prompts "$PROMPTS/calib.txt" \
        --num-prompts 2 --output-dir "$OUT/calibration" "${RES[@]}"
fi

if has data; then
    stage data
    $RUN h3_qad.generate_data --model-path "$H3" --pdd-checkpoint "$PDD" --prompts "$PROMPTS/train.jsonl" \
        --output-dir "$OUT/data" "${RES[@]}"
fi

cat > "$OUT/qad.yaml" <<EOF
model_path: $H3
pdd_checkpoint: $PDD
recipe: $GRILL_RECIPE
calibration: $OUT/calibration
data:
  - {path: $OUT/data, weight: 1.0}
output_dir: $OUT/train_grill
kv_frames: [0, -1]
max_steps: 4
log_every: 1
validate_every: 2
validation_fraction: 0.34
validation_max: 2
routing_stats_every: 2
checkpoint_every_minutes: 1000
EOF

train() {  # name, extra overrides...
    local name=$1; shift
    stage "train_$name"
    rm -rf "$OUT/train_$name"
    $RUN h3_qad.train --config "$OUT/qad.yaml" output_dir="$OUT/train_$name" max_steps=3 "$@"
    # Resume from the step-3 checkpoint for one more step.
    $RUN h3_qad.train --config "$OUT/qad.yaml" output_dir="$OUT/train_$name" max_steps=4 "$@"
}
if has train_grill; then train grill; fi
if has train_vsa; then
    train vsa 'attention={backend: vsa, density: 0.25, executor: cudnn, block_size: 128, dense_evaluations: [0]}'
fi
if has train_ssa; then train ssa 'attention={backend: ssa, density: 0.25, executor: cudnn, block_size: 64}'; fi
if has train_bsa; then
    train bsa 'attention={backend: bsa, kv_mass: 0.9, max_density: 0.5, executor: fa4, block_size: 256, kv_block_size: 128}'
fi

if has infer; then
    stage infer_pai
    $RUN h3_qad.infer --model-path "$H3" --adapter "$PDD" --prompts "$PROMPTS/eval.jsonl" \
        --output-dir "$OUT/videos/pai" "${RES[@]}"
    for name in grill vsa; do
        stage "infer_$name"
        $RUN h3_qad.infer --model-path "$H3" --adapter "$OUT/train_$name/checkpoints/step_000004/adapter" \
            --prompts "$PROMPTS/eval.jsonl" --output-dir "$OUT/videos/$name" --routing-stats "${RES[@]}"
    done
fi
stage done
