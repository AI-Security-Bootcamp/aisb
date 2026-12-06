#!/bin/bash
# Pre-install the VS Code extensions the labs need, on the pod side.
#
# Under Remote-SSH an extension runs in one of two places:
#
#   * "UI" extensions -- including whatever the participant uses to open the
#     remote connection -- run in the VS Code window on their own laptop. They
#     cannot be installed from here; the pod is the thing being connected *to*.
#     deploy_runpod.py prints the client-side install commands for those.
#   * "Workspace" extensions -- Python, Pylance, Jupyter -- run in the VS Code
#     *server* that Remote-SSH starts on the pod, under ~/.vscode-server.
#     Those are what this script pre-seeds, so a participant who connects is
#     not left waiting on (or dismissing) the "Install in SSH" prompt, and the
#     `# %%` cell runner works on first open.
#
# It also makes the lab's virtual environment the default Python interpreter
# (see set_default_interpreter below), so participants do not have to run
# "Python: Select Interpreter" before their first cell.
#
# Best effort by design: a failure here costs a click, not a lab, so every
# error path warns and the script still exits 0.

set -uo pipefail

# Remote-SSH always reads this directory, whatever server version the client
# happens to spawn, so extensions installed here survive a client upgrade.
EXT_DIR="$HOME/.vscode-server/extensions"

# The VS Code server build installs extensions headlessly and resolves the
# linux-x64 builds of Pylance and debugpy. (The standalone `code` CLI cannot: it
# requires a desktop VS Code installation.) It is ~650 MB unpacked, so it goes in
# a temporary directory deleted on exit; Remote-SSH fetches its own copy anyway.
SERVER_URL="https://update.code.visualstudio.com/latest/server-linux-x64/stable"

# Workspace-side extensions only.
EXTENSIONS=(
    ms-python.python
    ms-python.vscode-pylance
    ms-python.debugpy
    ms-toolsai.jupyter
    ms-toolsai.jupyter-renderers
)

# The repo checkout this script lives in: <repo>/3.1-tokenization/setup/.
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

# Settings the VS Code server applies to every window opened on this machine.
MACHINE_SETTINGS="$HOME/.vscode-server/data/Machine/settings.json"

warn() { echo "  WARNING: $*" >&2; }

# Point VS Code at the lab's virtual environment, so the Python extension and
# the `# %%` cell runner use it without a "Python: Select Interpreter" step.
#
# The environment is the one in the repo root, such as the per-day `.venv-day2`
# on the GCP VMs. VS Code only auto-detects the name `.venv`, hence this
# setting. It is a *default*: an interpreter a participant selects later still
# wins. Machines with no virtual environment in the repo (the RunPod pods use
# the system Python) or with several are left alone, and so is a default that
# is already configured.
set_default_interpreter() {
    local interpreters=() candidate
    for candidate in "$REPO_DIR"/.venv*/bin/python; do
        [ -x "$candidate" ] && interpreters+=("$candidate")
    done
    if [ ${#interpreters[@]} -ne 1 ]; then
        echo "  Found ${#interpreters[@]} virtual environments in $REPO_DIR;" \
            "not setting a default interpreter."
        return 0
    fi

    mkdir -p "$(dirname "$MACHINE_SETTINGS")"
    # Merge into the settings file rather than overwrite it.
    if python3 - "$MACHINE_SETTINGS" "${interpreters[0]}" <<'PYTHON'
import json
import sys
from pathlib import Path

settings_file, interpreter = Path(sys.argv[1]), sys.argv[2]
settings = json.loads(settings_file.read_text()) if settings_file.exists() else {}
settings.setdefault("python.defaultInterpreterPath", interpreter)
settings_file.write_text(json.dumps(settings, indent=4) + "\n")
PYTHON
    then
        echo "  Default interpreter: ${interpreters[0]}"
    else
        warn "could not write $MACHINE_SETTINGS."
        warn "Participants can still pick the interpreter with \"Python: Select Interpreter\"."
    fi
}

echo ""
echo "=== Setting the default Python interpreter for VS Code ==="
set_default_interpreter

echo ""
echo "=== Pre-installing VS Code server extensions ==="

mkdir -p "$EXT_DIR"
SERVER_DIR=$(mktemp -d)
trap 'rm -rf "$SERVER_DIR"' EXIT

echo "  Downloading the VS Code server..."
if ! curl -fsSL "$SERVER_URL" | tar -xz -C "$SERVER_DIR" --strip-components=1; then
    warn "could not download the VS Code server."
    warn "Participants can still accept VS Code's \"Install in SSH\" prompt."
    exit 0
fi

# Installing an extension that is already present is a no-op.
failed=()
for ext in "${EXTENSIONS[@]}"; do
    echo "  - $ext"
    if ! "$SERVER_DIR/bin/code-server" --extensions-dir "$EXT_DIR" --install-extension "$ext"; then
        failed+=("$ext")
    fi
done

if [ ${#failed[@]} -gt 0 ]; then
    warn "failed to install: ${failed[*]}"
    warn "Participants can install these from VS Code once connected."
else
    echo ""
    echo "VS Code server extensions ready in $EXT_DIR"
fi

echo ""
echo "Participants still install Python (ms-python.python) and Jupyter"
echo "(ms-toolsai.jupyter) in VS Code on their own machine: client-side"
echo "extensions cannot be installed from the pod."

exit 0
