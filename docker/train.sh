#!/usr/bin/env bash
# AgenticArXiv-RL 训练主线启动器(海光 DCU;无 compose,镜像内 vendor torch 勿动)。
# 用法: docker/train.sh build|shell|test|smoke|sft|dpo|grpo|run|export [args...]
#   build          构建镜像
#   shell          进入带 DCU 的交互 shell
#   test           容器内跑测试套件(CPU)
#   sft|dpo|grpo   对应训练入口,自动前置 --no-qlora(sft 另默认 adamw_torch)
#   run CMD...     容器内执行任意命令
#   export         显示 outputs 的宿主位置(.dcu-run/outputs,直接可读)
# 卡选择: HIP_VISIBLE_DEVICES(默认 0);LLM_API_KEY 等已设环境变量自动透传。
# 数据/输出/HF 缓存都在宿主 .dcu-run/ 下,容器以 root 写入(宿主有 sudo 可清理)。
set -euo pipefail

IMG="${IMG:-agenticarxiv-rl-train:latest}"
# 宿主侧运行时目录(部分平台守护进程禁命名卷,一律用工作区 bind mount)
RUNROOT="${AA_DCU_RUNROOT:-$PWD/.dcu-run}"
mkdir -p "$RUNROOT/hf" "$RUNROOT/outputs" "$RUNROOT/data"

dcu_flags=(
  -v "$RUNROOT/hf":/hf-cache -v "$RUNROOT/outputs":/app/outputs -v "$RUNROOT/data":/app/data
  -e HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}" -e HF_HOME=/hf-cache
  -e HF_ENDPOINT=https://hf-mirror.com -e HF_HUB_ENABLE_HF_TRANSFER=0
  -e STORE_BACKEND=memory -e PYTHONUNBUFFERED=1
  -w /app --entrypoint bash
)

# 探测守护进程允许哪些 GPU 相关参数(受限平台如 tione 会禁 --device /
# --ipc=host / seccomp;被禁的参数自动剔除并降级为 CPU),结果缓存。
cap_cache=".run/docker-capabilities"
if [[ ! -f "$cap_cache" ]]; then
  mkdir -p .run
  probe=""
  if docker run --rm --device /dev/kfd alpine:3.19 true 2>/dev/null; then
    probe="$probe --device /dev/kfd --device /dev/dri --group-add video"
    echo "dcu: --device 直通可用" >&2
  else
    echo "⚠️  守护进程禁用 --device,容器无法访问 DCU,训练将退化为 CPU" >&2
  fi
  if docker run --rm --ipc=host alpine:3.19 true 2>/dev/null; then
    probe="$probe --ipc=host"
  fi
  if docker run --rm --security-opt seccomp=unconfined alpine:3.19 true 2>/dev/null; then
    probe="$probe --security-opt seccomp=unconfined"
  fi
  printf 'DCU_EXTRA_FLAGS=(%s)\n' "$probe" > "$cap_cache"
fi
# shellcheck disable=SC1090
source "$cap_cache"
if [[ ${#DCU_EXTRA_FLAGS[@]} -gt 0 ]]; then
  dcu_flags+=("${DCU_EXTRA_FLAGS[@]}")
fi
# 无 GPU 降级模式下,厂商 torch 的 CPU 内核可能含宿主 CPU 不支持的指令
# (镜像按海光 CPU 编译),降级 ATen 派发避免 Illegal instruction
if [[ "${DCU_EXTRA_FLAGS[*]:-}" != *"--device"* ]]; then
  dcu_flags+=(-e ATEN_CPU_CAPABILITY=default)
fi

# 透传已设置的密钥类环境变量
for v in LLM_API_KEY LLM_BASE_URL MODEL TYPESAFE_API_KEY; do
  [[ -n "${!v:-}" ]] && dcu_flags+=(-e "$v")
done

seed_data() {
  docker run --rm "${dcu_flags[@]}" "$IMG" -c \
    '[ -z "$(ls -A /app/data 2>/dev/null)" ] && cp -a /app/.data-seed/. /app/data/ && echo "data 目录已播种" || true'
}

case "${1:-}" in
  build)
    rm -f .run/docker-capabilities
    docker build -t "$IMG" "${2:-.}" ;;
  shell)
    seed_data
    exec docker run -it "${dcu_flags[@]}" "$IMG" ;;
  test)
    docker run --rm "${dcu_flags[@]}" "$IMG" -c \
      'python3 -m pytest AgenticArxiv/tests/ -q --tb=short' ;;
  sft)
    shift; seed_data
    exec docker run "${dcu_flags[@]}" "$IMG" \
      -c 'exec python3 -m AgenticArxiv.rl.train_sft --no-qlora --optim adamw_torch "$@"' _ "$@" ;;
  dpo)
    shift; seed_data
    exec docker run "${dcu_flags[@]}" "$IMG" \
      -c 'exec python3 -m AgenticArxiv.rl.train_dpo --no-qlora "$@"' _ "$@" ;;
  grpo)
    shift; seed_data
    exec docker run "${dcu_flags[@]}" "$IMG" \
      -c 'exec python3 -m AgenticArxiv.rl.train_grpo --no-qlora "$@"' _ "$@" ;;
  run)
    shift; seed_data
    exec docker run "${dcu_flags[@]}" "$IMG" -c 'exec "$@"' _ "$@" ;;
  smoke)
    shift; seed_data
    # 端到端冒烟:快照 → 参数化 SFT 数据 → SFT(30步) → 判定输出存在
    docker run --rm "${dcu_flags[@]}" "$IMG" -c '
      set -euo pipefail
      echo "== [1/4] build_snapshot(离线快照,~分钟级) =="
      python3 -m AgenticArxiv.rl.build_snapshot --translate-max-ref 0 --prefetch-budget 240
      echo "== [2/4] generate_parametric_sft_data =="
      python3 scripts/generate_parametric_sft_data.py
      echo "== [3/4] train_sft --no-qlora --max_steps 30 =="
      python3 -m AgenticArxiv.rl.train_sft --no-qlora --optim adamw_torch \
        --model Qwen/Qwen2.5-0.5B-Instruct \
        --data data/sft/sft_v2_parametric_seed.jsonl --skip_data_manifest_check \
        --max_steps 30 --no-verify
      echo "== [4/4] check outputs =="
      test -f outputs/sft_qlora/final/training_manifest.json
      echo "SMOKE_OK"
    ' ;;
  export)
    # outputs 直接 bind mount 在宿主 .dcu-run/outputs,无需导出;保留子命令以兼容脚本
    echo "outputs 在宿主目录: ${AA_DCU_RUNROOT:-$PWD/.dcu-run}/outputs" ;;
  *)
    grep '^#   ' "$0" | sed 's/^# *//'
    exit 1 ;;
esac
