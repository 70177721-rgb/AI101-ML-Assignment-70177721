#!/usr/bin/env bash
# Usage: tools/run_task.sh A1_Breast_Cancer [timeout_seconds]
# Builds <ID>_notebook.ipynb from the percent-format source and executes it top-to-bottom, saving outputs.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; T="$1"; ID="${T%%_*}"; TO="${2:-7200}"
PY="$ROOT/.venv/Scripts/python.exe"
cd "$ROOT/$T"
"$PY" "$ROOT/tools/build_nb.py" "${ID}_notebook.py" "${ID}_notebook.ipynb"
PYTHONIOENCODING=utf-8 "$PY" -m jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout="$TO" --ExecutePreprocessor.kernel_name=python3 "${ID}_notebook.ipynb"
echo "DONE $T"
