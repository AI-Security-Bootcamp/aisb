#!/usr/bin/env bash
# Launch the JupyterLab notebook-agent PoC.
#
# Usage: ./run.sh [NOTEBOOK_DIR]
#
# NOTEBOOK_DIR defaults to ../examples. Everything the PoC installs or writes
# stays inside this directory (.venv, node_modules, .state); the user's global
# Jupyter configuration is neither read for settings nor modified.
set -euo pipefail

POC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NOTEBOOK_DIR="$(cd "${1:-$POC_DIR/../examples}" && pwd)"
VENV_DIR="$POC_DIR/.venv"
STATE_DIR="$POC_DIR/.state"

for tool in uv npm; do
  command -v "$tool" >/dev/null || { echo "error: '$tool' is required but not installed" >&2; exit 1; }
done

# --- Install (idempotent) -----------------------------------------------------
# Python: JupyterLab, Jupyter AI, jupytext, the language server.
[ -d "$VENV_DIR" ] || uv venv --quiet --python 3.13 "$VENV_DIR"
uv pip install --quiet --python "$VENV_DIR/bin/python" -r "$POC_DIR/requirements.txt"

# Register the venv's kernel with an absolute interpreter path. Jupytext needs
# that to pick a kernel for .py notebooks without asking the user.
"$VENV_DIR/bin/python" -m ipykernel install --sys-prefix --name python3 \
  --display-name "Python 3" >/dev/null

# Node: the ACP adapter through which Jupyter AI talks to Claude Code.
[ -x "$POC_DIR/node_modules/.bin/claude-agent-acp" ] ||
  (cd "$POC_DIR" && npm install --silent --no-fund --no-audit)

# --- Configuration ------------------------------------------------------------
# All Jupyter configuration and state is redirected into this directory.
export JUPYTER_CONFIG_DIR="$POC_DIR/config"
export JUPYTER_DATA_DIR="$STATE_DIR/data"
export JUPYTERLAB_SETTINGS_DIR="$STATE_DIR/user-settings"
export JUPYTERLAB_WORKSPACES_DIR="$STATE_DIR/workspaces"
export AISB_POC_STATE_DIR="$STATE_DIR"

# Jupyter AI finds the adapter (`claude-agent-acp`) on PATH.
export PATH="$POC_DIR/node_modules/.bin:$VENV_DIR/bin:$PATH"

# Use the locally installed, already authenticated Claude Code. Without it the
# adapter falls back to the copy bundled with its SDK.
if [ -z "${CLAUDE_CODE_EXECUTABLE:-}" ] && command -v claude >/dev/null; then
  export CLAUDE_CODE_EXECUTABLE="$(command -v claude)"
fi

# Restrict the agent to the notebook tools: no shell, no direct file edits, and
# no reading the reference solutions. Claude Code reads these project settings
# from its working directory, which is the notebook directory. An existing
# settings file is left alone.
if [ ! -e "$NOTEBOOK_DIR/.claude/settings.json" ]; then
  mkdir -p "$NOTEBOOK_DIR/.claude"
  cp "$POC_DIR/config/claude-code-settings.json" "$NOTEBOOK_DIR/.claude/settings.json"
fi

# --- Launch -------------------------------------------------------------------
# Jupyter refuses to run as root (e.g. in a container) unless told otherwise.
EXTRA_ARGS=()
[ "$(id -u)" -ne 0 ] || EXTRA_ARGS+=(--allow-root)

# Open the first exercise notebook directly, if the directory has one.
DEFAULT_URL="/lab"
FIRST_NOTEBOOK="$(cd "$NOTEBOOK_DIR" && ls -- *_exercise.py *.ipynb 2>/dev/null | head -n 1 || true)"
[ -z "$FIRST_NOTEBOOK" ] || DEFAULT_URL="/lab/tree/$FIRST_NOTEBOOK"

echo "Notebook directory: $NOTEBOOK_DIR"
cd "$NOTEBOOK_DIR"
exec "$VENV_DIR/bin/jupyter" lab \
  --notebook-dir="$NOTEBOOK_DIR" \
  --LabApp.default_url="$DEFAULT_URL" \
  "${EXTRA_ARGS[@]}"
