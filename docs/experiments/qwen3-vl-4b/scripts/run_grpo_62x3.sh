#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/.probe_deps:$PWD/AgenticArxiv:$PWD"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export STORE_BACKEND=memory PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
unset PYTHONHOME VIRTUAL_ENV
py="$PWD/runtime/bin/python3.11"
if [[ ! -x "$py" ]]; then
  py=python
fi
echo "GRPO 62 题使用 $py"
mkdir -p outputs/grpo_62x3
"$py" -u -m expansion.after_grpo_62x3 "$@" 2>&1 | tee -a outputs/grpo_62x3/run.log
