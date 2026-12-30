#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/AgenticArxiv:$PWD"
export STORE_BACKEND=memory TOKENIZERS_PARALLELISM=false
BASE=${BASE:-"$PWD/local_run/Qwen3-VL-4B-Instruct"}
if [[ "${1:-}" == help || "${1:-}" == --help || -z "${1:-}" ]]; then
  echo 'Usage: bash expansion/autodl_4b.sh all|download|prepare|smoke|eval_base|sft|probe|grpo|eval_sft|eval_grpo|benchmark|report'
  exit 0
fi
if [[ "${1:-}" == download ]]; then
  python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download("Qwen/Qwen3-VL-4B-Instruct", local_dir=sys.argv[1])' "$BASE"
  exit 0
fi
if [[ "${1:-}" == all && ! -s "$BASE/config.json" ]]; then
  bash expansion/autodl_4b.sh download
fi
if [[ "${1:-prepare}" != prepare && "${1:-report}" != report && ! -s "$BASE/config.json" ]]; then
  echo 'Download the base model first with bash expansion/autodl_4b.sh download'
  exit 1
fi
DATA=local_run/release_4b_v2
SFT=outputs/paper_4b_v2_sft/final
GRPO=outputs/paper_4b_v2_grpo/final
sft() {
  python -m AgenticArxiv.rl.train_vlm_sft --model "$BASE" --data "$DATA/mixed.jsonl" --image-root . --output_dir "$1" --epochs 2 --batch_size 1 --grad_accum 8 --max_length 4096 --lr 3e-5 --lora_alpha 64 --settle_seconds 0 --report_to tensorboard "${@:2}"
}
grpo() {
  python -m AgenticArxiv.rl.train_grpo --model "$1" --split "$2" --task_set paper --output_dir "$3" --no-qlora --batch_size 4 --grad_accum 4 --num_generations 4 --max_turns 9 --max_completion_length 2048 --lr 5e-6 --beta 0.1 --temperature 1.0 --reward_curriculum_steps 0 --canary_steps 0 --no-verify --report_to tensorboard "${@:4}"
}
evaluate_stage() {
  local stage=$1 model=$2
  export VLM_ADAPTER_PATH=""
  if [[ "$stage" != base ]]; then
    export VLM_ADAPTER_PATH="$PWD/$model"
  fi
  python -m expansion.evaluate "$stage" --model "$model" --data "$DATA"
  python -m expansion.evaluate "$stage" --model "$model" --data "$DATA" --repeat-eval
  local adapter=()
  if [[ "$stage" != base ]]; then adapter=(--adapter "$model"); fi
  for split in val test; do
    python -m expansion.chart_eval --base "$BASE" "${adapter[@]}" --data "$DATA/chart_$split.jsonl" --output "$DATA/chart_${split}_$stage.json"
  done
}
case "${1:-help}" in
  all)
    bash expansion/autodl_4b.sh prepare
    bash expansion/autodl_4b.sh smoke
    bash expansion/autodl_4b.sh eval_base
    bash expansion/autodl_4b.sh sft
    bash expansion/autodl_4b.sh eval_sft
    bash expansion/autodl_4b.sh probe
    bash expansion/autodl_4b.sh grpo
    bash expansion/autodl_4b.sh eval_grpo
    bash expansion/autodl_4b.sh benchmark
    bash expansion/autodl_4b.sh report
    if [[ "${AUTO_SHUTDOWN:-1}" == 1 ]]; then
      echo '✅ 全流程完成，60 秒后关闭云端实例；按 Ctrl+C 可取消。'
      sleep 60
      if (( EUID == 0 )); then
        shutdown -h now
      else
        sudo -n shutdown -h now
      fi
    else
      echo '✅ 全流程完成；AUTO_SHUTDOWN=0，实例保持运行。'
    fi ;;
  benchmark)
    if [[ ! -s data/mock_arxiv_snapshot.json ]]; then
      python -m AgenticArxiv.rl.build_snapshot
    fi
    export AA_EVAL_GREEDY=1
    for stage in base sft grpo; do
      export VLM_ADAPTER_PATH=""
      if [[ "$stage" == sft ]]; then export VLM_ADAPTER_PATH="$PWD/$SFT"; fi
      if [[ "$stage" == grpo ]]; then export VLM_ADAPTER_PATH="$PWD/$GRPO"; fi
      for trial in 1 2; do
        mkdir -p "$DATA/bench_${stage}_$trial"
        if [[ -f data/mock_arxiv_snapshot.json.manifest.json ]]; then
          cp data/mock_arxiv_snapshot.json.manifest.json "$DATA/bench_${stage}_$trial/snapshot_manifest.json"
        fi
        python -m AgenticArxiv.benchmark.run_benchmark --model "$BASE" --task-set expanded --offline --backend transformers --agents regex --repeat 1 --output "$DATA/bench_${stage}_$trial"
      done
    done ;;
  prepare) python -m expansion.prepare_4b ;;
  smoke)
    nvidia-smi --query-gpu=timestamp,memory.used,memory.total --format=csv -l 1 > "$DATA/smoke_memory.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
    sft outputs/paper_4b_v2_smoke_sft --data "$DATA/smoke.jsonl" --max_steps 2 --grad_accum 1
    grpo outputs/paper_4b_v2_smoke_sft/final "$DATA/long.jsonl" outputs/paper_4b_v2_smoke_grpo --max_steps 2 --allow_zero_variance ;;
  eval_base) evaluate_stage base "$BASE" ;;
  sft) sft outputs/paper_4b_v2_sft "${@:2}" ;;
  eval_sft) evaluate_stage sft "$SFT" ;;
  probe) python -m expansion.evaluate probe --model "$SFT" --data "$DATA" ;;
  grpo) grpo "$SFT" "$DATA/selected.jsonl" outputs/paper_4b_v2_grpo --epochs 3 --save_steps 10 "${@:2}" ;;
  eval_grpo) evaluate_stage grpo "$GRPO" ;;
  report) python -m expansion.evaluate report --data "$DATA" ;;
  *) echo 'Usage: bash expansion/autodl_4b.sh download|benchmark|prepare|smoke|eval_base|sft|eval_sft|probe|grpo|eval_grpo|report'; exit 2 ;;
esac
