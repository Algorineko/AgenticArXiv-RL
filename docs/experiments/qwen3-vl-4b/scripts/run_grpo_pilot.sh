#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -x "$PWD/runtime/bin/python3.11" ]]; then
  export PATH="$PWD/runtime/bin:$PATH" PYTHONNOUSERSITE=1
  unset PYTHONHOME VIRTUAL_ENV
fi
export PYTHONPATH="$PWD/AgenticArxiv:$PWD" STORE_BACKEND=memory TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

BASE=${BASE:-"$PWD/local_run/Qwen3-VL-4B-Instruct"}
START=${START:-"$PWD/outputs/paper_4b_v2_sft/final"}
PILOT_STEPS=${PILOT_STEPS:-2}
PILOT_OUTPUT=${PILOT_OUTPUT:-"$PWD/outputs/grpo_pilot_$(date +%Y%m%d_%H%M%S)"}
DATA="$PWD/local_run/grpo_local/pilot"

if [[ ! -f "$BASE/config.json" || ! -f "$START/adapter_config.json" ]]; then
  echo '缺少基础模型或 SFT adapter，请检查 BASE 和 START。' >&2
  exit 1
fi
for file in "$DATA/chart_grpo_40.jsonl" "$DATA/fault_grpo_22.jsonl" "$DATA/mock_arxiv_snapshot.json"; do
  if [[ ! -s "$file" ]]; then echo "缺少文件: $file" >&2; exit 1; fi
done
if [[ -e "$PILOT_OUTPUT" ]]; then
  echo "输出目录已存在，请使用新的 PILOT_OUTPUT: $PILOT_OUTPUT" >&2
  exit 1
fi
mkdir -p "$PILOT_OUTPUT"
echo "试训练结果目录: $PILOT_OUTPUT"
echo '阶段 1/3：原项目 33 道工具任务'
python -m AgenticArxiv.rl.train_grpo \
  --model "$START" --base_model "$BASE" --task_set expanded \
  --split data/splits/v6_grpo_train.json:rl_train \
  --snapshot "$DATA/mock_arxiv_snapshot.json" \
  --output_dir "$PILOT_OUTPUT/original" --no-qlora --batch_size 4 \
  --grad_accum 1 --num_generations 4 --max_turns 9 --max_completion_length 2048 \
  --lr 5e-6 --beta 0.1 --reward_curriculum_steps 0 --canary_steps 0 \
  --no-verify --allow_zero_variance --save_steps 1 --max_steps "$PILOT_STEPS" \
  --report_to tensorboard

echo '阶段 2/3：7 道已筛选故障题和 15 道候选题'
python -m AgenticArxiv.rl.train_grpo \
  --model "$PILOT_OUTPUT/original/final" --base_model "$BASE" --task_set paper \
  --split "$DATA/fault_grpo_22.jsonl" --output_dir "$PILOT_OUTPUT/fault" \
  --no-qlora --batch_size 4 --grad_accum 1 --num_generations 4 --max_turns 9 \
  --max_completion_length 2048 --lr 5e-6 --beta 0.1 --reward_curriculum_steps 0 \
  --canary_steps 0 --no-verify --allow_zero_variance --save_steps 1 \
  --max_steps "$PILOT_STEPS" --report_to tensorboard

echo '阶段 3/3：40 道图片问答任务'
python -m expansion.train_chart_grpo \
  --model "$PILOT_OUTPUT/fault/final" --base-model "$BASE" \
  --data "$DATA/chart_grpo_40.jsonl" --output-dir "$PILOT_OUTPUT/chart" \
  --max-steps "$PILOT_STEPS" --report-to tensorboard

echo "试训练完成，日志中搜索 frac_reward_zero_std；结果目录: $PILOT_OUTPUT"
if [[ "${AUTO_SHUTDOWN:-1}" == 1 ]]; then
  echo '全部阶段成功，60 秒后关闭实例。'
  sleep 60
  if (( EUID == 0 )); then
    shutdown -h now
  else
    sudo -n shutdown -h now
  fi
else
  echo 'AUTO_SHUTDOWN=0，实例保持运行。'
fi
