#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
cache="$HOME/.cache/agenticarxiv-snapshot"
mkdir -p "$cache/pdf_raw" "$cache/pdf_figures" "$cache/pdf_translated" "$cache/pdf_translated_log"
if [[ -d AgenticArxiv/output/pdf_raw ]]; then
  echo '复用已有 PDF 缓存到 WSL 磁盘，首次复制可能需要几分钟。'
  cp -rn AgenticArxiv/output/pdf_raw/. "$cache/pdf_raw/"
fi
export PDF_RAW_PATH="$cache/pdf_raw" PDF_FIGURES_PATH="$cache/pdf_figures"
export PDF_CACHE_PATH="$cache/pdf_cache.json" TRANSLATE_CACHE_PATH="$cache/translate_cache.json"
export PDF_TRANSLATED_PATH="$cache/pdf_translated" PDF_TRANSLATED_LOG_PATH="$cache/pdf_translated_log"
export PYTHONPATH="$root/AgenticArxiv:$root" STORE_BACKEND=memory PYTHONUNBUFFERED=1
if [[ -z "${HTTPS_PROXY:-}" ]]; then
  host=$(ip route show default | awk '{print $3}')
  export HTTPS_PROXY="http://${host}:17890"
  export HTTP_PROXY="$HTTPS_PROXY" ALL_PROXY="$HTTPS_PROXY"
fi
"$root/local_run/autodl_venv/bin/python" -m AgenticArxiv.rl.build_snapshot "$@" 2>&1 | tee -a "$root/local_run/snapshot.log"
