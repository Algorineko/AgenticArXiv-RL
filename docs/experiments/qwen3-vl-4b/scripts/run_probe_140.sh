#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/.probe_deps:$PWD/AgenticArxiv:$PWD"
export PYTHONNOUSERSITE=1
unset PYTHONHOME VIRTUAL_ENV
py="$PWD/runtime/bin/python3.11"
if [[ ! -x "$py" ]]; then
  py=python
fi
echo "第二轮筛选使用 $py"
exec "$py" -u -m expansion.probe_140 "$@"
