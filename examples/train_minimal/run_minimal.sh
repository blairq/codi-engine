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
  --output "${RAW_DIR}/train.jsonl" \
  --eval-out "${RAW_DIR}/eval.jsonl" \
  --eval-ratio 0.20 \
  --language en \
  --offline-template \
  --per-tool 24 \
  --missing-per-tool 5 \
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
echo "=== [4/4] Ready-to-run GPU training, CDNV audit & Hub packaging commands ==="
cat <<EOF

# 0. Prepare frozen base .bacodi (run once per base model):
python3 tools/train/codi_train.py prepare-base \\
  --base Qwen/Qwen3.5-4B \\
  --output ./runs/minimal/base \\
  --model-prefix base \\
  --profiles w4_lm8_g32 \\
  --codi-steps 4 \\
  --vocab-corpus "${SPLIT_DIR}/router_cal.jsonl" \\
  --device cuda:0

# 1. Audit branch separation via directional CDNV before spending GPU time on LoRAs:
python3 tools/train/codi_train.py cdnv \\
  --base Qwen/Qwen3.5-4B \\
  --bacodi ./runs/minimal/base/base-w4_lm8_g32.bacodi \\
  --data "${SPLIT_DIR}/router_cal.jsonl" \\
  --cdnv-warn 0.03 --cdnv-high 0.15 \\
  --save-latents "${OUT_DIR}/router_cal_latents.npz" \\
  --out-json "${OUT_DIR}/cdnv_report.json" \\
  --device cuda:0

# 2. Train each modular .toolpack branch independently:
for branch in audio calendar escalate; do
  python3 tools/train/codi_train.py toolpack \\
    --base Qwen/Qwen3.5-4B \\
    --bacodi ./runs/minimal/base/base-w4_lm8_g32.bacodi \\
    --branch "\${branch}" \\
    --data "${SPLIT_DIR}/\${branch}.jsonl" \\
    --negatives "${SPLIT_DIR}/prosa_neg.jsonl" \\
    --output "./runs/minimal/toolpacks/\${branch}.toolpack" \\
    --profile toolpack_std \\
    --lora-r 16 --lora-alpha 16 --epochs 4 --device cuda:0
done

# 3. Calibrate the joint Tool Tree router (~10 s, strictly on router_cal.jsonl):
python3 tools/train/codi_train.py router \\
  --base Qwen/Qwen3.5-4B \\
  --bacodi ./runs/minimal/base/base-w4_lm8_g32.bacodi \\
  --toolpacks ./runs/minimal/toolpacks \\
  --data "${SPLIT_DIR}/router_cal.jsonl" \\
  --device cuda:0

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
  --output-dir ./runs/minimal/release \\
  --stage-files \\
  --repo-id org/qwen3.5-4b-minimal-tooltree \\
  --version v1.0.0 \\
  --base Qwen/Qwen3.5-4B \\
  --language en
EOF
