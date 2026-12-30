#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/AgenticArxiv:$PWD"
export STORE_BACKEND=memory
export TOKENIZERS_PARALLELISM=false
DATA=local_run/release
BASE=${BASE:-Qwen/Qwen2.5-1.5B-Instruct}
SFT=outputs/paper_sft/final
RL=outputs/paper_grpo/final
run_sft() {
    python -m AgenticArxiv.rl.train_sft --model "$BASE" --data "$DATA/expert.jsonl" \
      --output_dir "$1" --no-qlora --epochs 2 --batch_size 1 --grad_accum 8 --lr 1e-5 --no-verify "${@:2}"
}
run_grpo() {
    python -m AgenticArxiv.rl.train_grpo --model "$1" --split "$2" --task_set paper \
      --output_dir "$3" --no-qlora --batch_size 4 --grad_accum 4 --num_generations 4 \
      --max_turns 9 --max_completion_length 2048 --lr 5e-6 --beta 0.1 --temperature 1.0 \
      --reward_curriculum_steps 0 --canary_steps 0 --no-verify "${@:4}"
}
case "${1:-help}" in
  prepare)
    python -m expansion.library
    if [[ -n "${LOCAL_QWEN:-}" ]]; then
      python -m expansion.batch_pages
      python -m expansion.wording_server
    else
      python -m expansion.enrich
    fi
    python -m expansion.generate --api
    python -m expansion.audit
    ;;
  all)
    for stage in smoke sft probe grpo eval; do
      bash expansion/autodl.sh "$stage"
    done
    ;;
  smoke)
    python -m expansion.audit --tokenizer "$BASE"
    run_sft outputs/paper_smoke_sft --max_steps 2 --grad_accum 1
    run_grpo outputs/paper_smoke_sft/final "$DATA/long.jsonl" outputs/paper_smoke_grpo --max_steps 2 --allow_zero_variance
    ;;
  sft) run_sft outputs/paper_sft ;;
  probe) python -m expansion.evaluate probe --model "$SFT" ;;
  grpo) run_grpo "$SFT" "$DATA/selected.jsonl" outputs/paper_grpo --epochs 3 ;;
  eval)
    python -m expansion.evaluate base --model "$BASE"
    python -m expansion.evaluate sft --model "$SFT"
    python -m expansion.evaluate grpo --model "$RL"
    python -m expansion.evaluate report
    ;;
  *) echo 'bash expansion/autodl.sh prepare|smoke|sft|probe|grpo|eval|all'; exit 2 ;;
esac
