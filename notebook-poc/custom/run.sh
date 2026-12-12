#!/usr/bin/env bash
# Start the notebook PoC: install dependencies on first run, build the UI,
# then serve it on http://127.0.0.1:8765.
#
#   ./run.sh                       # open a working copy of the demo exercise
#   ./run.sh path/to/notebook.py   # open your own `# %%` notebook
#   PORT=9000 ./run.sh             # use another port
#
# Requirements: Python 3.11+, Node 20+, and Claude Code logged in on this
# machine (the assistant runs through your local Claude Code credentials).
set -euo pipefail
cd "$(dirname "$0")"

# 1. Python environment (uses uv when available, plain venv otherwise).
if [ ! -d .venv ]; then
  if command -v uv >/dev/null; then
    uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
  else
    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
  fi
fi

# 2. Frontend bundle (rebuilt only when the sources are newer than the build).
if [ ! -d frontend/dist ] || [ -n "$(find frontend/src frontend/index.html -newer frontend/dist -print -quit)" ]; then
  (cd frontend && npm install --no-fund --no-audit && npm run build)
fi

# 3. Pick the notebook. Without an argument, copy the demo exercise into
#    workspace/ so that edits never touch the pristine example. The reference
#    solutions stay outside the workspace, out of reach of the agent's file tools.
if [ $# -ge 1 ]; then
  exec .venv/bin/python -m backend.server --notebook "$1" --port "${PORT:-8765}" "${@:2}"
fi
mkdir -p workspace
for file in ../examples/*.py; do
  [ -e "workspace/$(basename "$file")" ] || cp "$file" workspace/
done
exec .venv/bin/python -m backend.server \
  --notebook workspace/monitoring_exercise.py \
  --solutions ../examples/.solutions/monitoring_exercise.py \
  --port "${PORT:-8765}"
