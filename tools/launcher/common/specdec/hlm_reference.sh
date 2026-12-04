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

# Validation only (not for merge): import Jiaji Huang's reference router
# (jhuang/n3.5-lightning-HLM, step_010000.pt) as a vLLM draft, then score it and
# ours on the same held-out hidden states.
#
# Runs hlm_train.sh first; takes the same environment and args.

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
source ${SCRIPT_DIR}/../service_utils.sh
trap 'error_handler $0 $LINENO' ERR
trap 'exit_handler' EXIT

# Train first (args pass through), then compare against the reference.
bash "${SCRIPT_DIR}/hlm_train.sh" "$@" || exit 1

export PYTHONPATH=${PWD}/modules/Model-Optimizer:${PYTHONPATH:-}
export HF_HOME=${OUTPUT_DIR}/hf_home
cd modules/Model-Optimizer/examples/speculative_decoding/hlm

python3 - <<'PY'
import os

import torch
from huggingface_hub import hf_hub_download

from modelopt.torch.speculative.hlm import HierarchicalRouter, export_hlm_draft

path = hf_hub_download(
    "jhuang/n3.5-lightning-HLM",
    "step_010000.pt",
    revision="e9fa4a3cb9769bbab2c213ed5385d7a97e1ed524",
)
state = torch.load(path, map_location="cpu", weights_only=True)
centroids = state["masked_embedding.centroids.weight"]
router = HierarchicalRouter(
    state["masked_embedding.token_ordering"], centroids.shape[0], centroids.shape[1]
)
router.centroids.weight.data.copy_(centroids)
out = export_hlm_draft(
    router,
    os.environ["HF_MODEL_CKPT"],
    os.path.join(os.environ["OUTPUT_DIR"], "reference_draft"),
    top_k=32,
    weight_prefixes=("mtp.",),
)
print(f"reference draft at {out}")
PY

python3 evaluate_router.py \
    --model "${HF_MODEL_CKPT}" \
    --draft "${OUTPUT_DIR}/draft" \
    --draft "${OUTPUT_DIR}/reference_draft" \
    --data "${DATA_DIR}" \
    --top-ks 8,16,32,64 \
    --output "${OUTPUT_DIR}/router_comparison.json"

report_result "PASS: hlm_reference"
