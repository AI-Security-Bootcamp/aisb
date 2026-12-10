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

warn() { echo "  WARNING: $*" >&2; }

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

# The Marketplace sometimes answers "Server returned 503" for a few seconds,
# so retry each extension with a growing pause before giving up on it.
# Installing an extension that is already present is a no-op.
install_extension() {
    local ext=$1 attempt
    for attempt in 1 2 3; do
        if "$SERVER_DIR/bin/code-server" --extensions-dir "$EXT_DIR" --install-extension "$ext"; then
            return 0
        fi
        if [ "$attempt" -lt 3 ]; then
            echo "    retrying $ext in $((attempt * 15))s..."
            sleep $((attempt * 15))
        fi
    done
    return 1
}

failed=()
for ext in "${EXTENSIONS[@]}"; do
    echo "  - $ext"
    install_extension "$ext" || failed+=("$ext")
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
