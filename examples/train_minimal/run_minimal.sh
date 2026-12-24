#!/usr/bin/env bash
set -euo pipefail

# Minimal runnable Tool Tree corpus generation -> split-tree -> inspect example.
# Runs 100% on CPU with zero API keys and zero GPU usage.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_DIR="${1:-${SCRIPT_DIR}/out}"
RAW_DIR="${OUT_DIR}/raw"
SPLIT_DIR="${OUT_DIR}/split"

mkdir -p "${RAW_DIR}" "${SPLIT_DIR}"

echo "=== [1/4] Generating offline synthetic corpus (train + disjoint eval) ==="
python3 "${REPO_ROOT}/tools/train/gen_corpus.py" \
  --tools-schema "${SCRIPT_DIR}/tools_schema.json" \
  --tree-spec "${SCRIPT_DIR}/tree_spec.json" \
  --output "${RAW_DIR}/train.jsonl" \
  --eval-out "${RAW_DIR}/eval.jsonl" \
  --eval-ratio 0.20 \
  --language en \
  --offline-template \
  --per-tool 24 \
  --missing-per-tool 5 \
  --grounding-missing-ratio 0.15 \
  --escalate-count 20 \
  --prose-count 40 \
  --missing-param-fn ask_clarification \
  --escalate-fn escalate \
  --dedup-threshold 0.85 \
  --seed 42

echo ""
echo "=== [2/4] Partitioning corpus by tree_spec.json (0 data leakage) ==="
python3 "${REPO_ROOT}/tools/train/codi_train.py" split-tree \
  --train "${RAW_DIR}/train.jsonl" \
  --eval "${RAW_DIR}/eval.jsonl" \
  --tree-spec "${SCRIPT_DIR}/tree_spec.json" \
  --output "${SPLIT_DIR}" \
  --prose-neg-max 400 \
  --router-cal-per-branch 100 \
  --missing-param-fn ask_clarification \
  --missing-param-max-ratio 0.15 \
  --seed 42

echo ""
echo "=== [3/4] Inspecting partitioned branch corpora ==="
for f in audio.jsonl calendar.jsonl escalate.jsonl router_cal.jsonl eval_holdout.jsonl; do
  echo "--- ${f} ---"
  python3 "${REPO_ROOT}/tools/train/codi_train.py" inspect --data "${SPLIT_DIR}/${f}" --bake-tools
done

echo ""
echo "=== [4/4] Ready-to-run v2 GPU training, CDNV v2 audit, server & Hub commands ==="
cat <<EOF

# 0. Prepare frozen base .bacodi with universal atomic tool tokens (run once per base model):
python3 tools/train/codi_train.py prepare-base \\
  --base Qwen/Qwen3.5-4B \\
  --output ./runs/minimal/base \\
  --model-prefix base \\
  --profiles w4_lm8_g32 \\
  --codi-steps 4 \\
  --atomic-tool-tokens \\
  --vocab-corpus "${SPLIT_DIR}/router_cal.jsonl" \\
  --device cuda:0

# 1. Audit branch separation via CDNV v2 (LOO-CODIRT03, D_eff, rho_codi) before GPU LoRAs:
python3 tools/train/codi_train.py cdnv \\
  --base Qwen/Qwen3.5-4B \\
  --bacodi ./runs/minimal/base/base-w4_lm8_g32.bacodi \\
  --data "${SPLIT_DIR}/router_cal.jsonl" \\
  --cdnv-warn 0.03 --cdnv-high 0.15 \\
  --save-latents "${OUT_DIR}/router_cal_latents.npz" \\
  --out-json "${OUT_DIR}/cdnv_report.json" \\
  --device cuda:0

# 1b. Optional: Distill a fast Model-Coupled Mini-Encoder & re-run CDNV in seconds:
python3 tools/train/codi_train.py mini-encoder \\
  --bacodi ./runs/minimal/base/base-w4_lm8_g32.bacodi \\
  --base Qwen/Qwen3.5-4B \\
  --latents "${OUT_DIR}/router_cal_latents.npz" \\
  --data "${SPLIT_DIR}/router_cal.jsonl" \\
  --output ./runs/minimal/mini_encoder.pt \\
  --device cuda:0

python3 tools/train/codi_train.py cdnv \\
  --mini-encoder ./runs/minimal/mini_encoder.pt \\
  --data "${SPLIT_DIR}/router_cal.jsonl" \\
  --out-json "${OUT_DIR}/cdnv_mini_report.json"

# 2. Train all modular .toolpack branches + CODIRT03 router (v2 recipe, multi-GPU ready):
python3 tools/train/codi_train.py train-tree \\
  --base Qwen/Qwen3.5-4B \\
  --bacodi ./runs/minimal/base/base-w4_lm8_g32.bacodi \\
  --tree-spec "${SCRIPT_DIR}/tree_spec.json" \\
  --tools-schema "${SCRIPT_DIR}/tools_schema.json" \\
  --split-dir "${SPLIT_DIR}" \\
  --toolpacks-dir ./runs/minimal/toolpacks \\
  --routers-dir ./runs/minimal/routers \\
  --profile toolpack_std \\
  --lora-r 16 --lora-alpha 16 --epochs 4 \\
  --asvd-energy 0.98 \\
  --readout-adapter \\
  --codi-distill-weight 0.15 \\
  --permute-state-lists \\
  --devices 0,1

# (Or train a single branch individually with: codi_train.py toolpack --asvd-energy 0.98 --readout-adapter ...)

# 3. Serve with Anytime Banach CODIRT03 halting:
codi_server \\
  --model ./runs/minimal/base/base-w4_lm8_g32.bacodi \\
  --toolpacks-dir ./runs/minimal/toolpacks \\
  --router ./runs/minimal/routers/root.codirouter \\
  --banach-tau 0.70

# 4. Evaluate on unseen eval_holdout.jsonl:
python3 tools/eval_tooltree_detailed.py \\
  --base-bacodi ./runs/minimal/base/base-w4_lm8_g32.bacodi \\
  --toolpacks ./runs/minimal/toolpacks \\
  --eval-jsonl "${SPLIT_DIR}/eval_holdout.jsonl" \\
  --backend cuda --device 0

# 5. Generate codi-manifest.json + HF Model Card README.md:
python3 tools/train/codi_train.py manifest \\
  --bacodi ./runs/minimal/base \\
  --toolpacks ./runs/minimal/toolpacks \\
  --routers ./runs/minimal/routers \\
  --output-dir ./runs/minimal/release \\
  --stage-files \\
  --repo-id org/qwen3.5-4b-minimal-tooltree \\
  --version v1.0.0 \\
  --base Qwen/Qwen3.5-4B \\
  --language en
EOF
