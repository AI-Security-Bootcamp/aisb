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
#
# Shared by every host a participant connects to: RunPod pods run it from
# 3.1-tokenization/setup/setup_pod.sh or instructor_setup/deploy_runpod.py, GCP
# VMs from instructor_setup/gcp_vm_setup.sh, and the Day 6 server from
# 6.1-side-channel-monitoring/setup/provision_participants.py.
#
# Usage:
#   install_vscode_extensions.sh            install for the user running it
#   install_vscode_extensions.sh USER...    as root, on a host with one account
#                                           per participant: install for each
#                                           named account, with one download

set -uo pipefail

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

SERVER_DIR=$(mktemp -d)
trap 'rm -rf "$SERVER_DIR"' EXIT
# With accounts named, each one runs the server as itself.
[ $# -gt 0 ] && chmod 755 "$SERVER_DIR"

echo "  Downloading the VS Code server..."
if ! curl -fsSL "$SERVER_URL" | tar -xz -C "$SERVER_DIR" --strip-components=1; then
    warn "could not download the VS Code server."
    warn "Participants can still accept VS Code's \"Install in SSH\" prompt."
    exit 0
fi

# install_into HOME_DIR [USER]: install EXTENSIONS under HOME_DIR/.vscode-server,
# as USER if one is given, so that the files belong to that account.
install_into() {
    local home=$1 user=${2:-}
    # Remote-SSH always reads this directory, whatever server version the client
    # happens to spawn, so extensions installed here survive a client upgrade.
    local ext_dir="$home/.vscode-server/extensions"
    local as_user=(env "HOME=$home")
    [ -n "$user" ] && as_user=(runuser -u "$user" -- "${as_user[@]}")
    "${as_user[@]}" mkdir -p "$ext_dir"

    # Installing an extension that is already present is a no-op.
    local ext attempt failed=()
    for ext in "${EXTENSIONS[@]}"; do
        echo "  - $ext"
        # The Marketplace sometimes answers "Server returned 503" for a few seconds,
        # so retry each extension with a growing pause before giving up on it.
        # Run from the home directory: another account may not be able to read ours.
        for attempt in 1 2 3; do
            (cd "$home" && "${as_user[@]}" "$SERVER_DIR/bin/code-server" \
                --extensions-dir "$ext_dir" --install-extension "$ext") && continue 2
            if [ "$attempt" -lt 3 ]; then
                echo "    retrying $ext in $((attempt * 15))s..."
                sleep $((attempt * 15))
            fi
        done
        failed+=("$ext")
    done

    if [ ${#failed[@]} -gt 0 ]; then
        warn "failed to install${user:+ for $user}: ${failed[*]}"
        warn "Participants can install these from VS Code once connected."
    else
        echo ""
        echo "VS Code server extensions ready in $ext_dir"
    fi
}

if [ $# -eq 0 ]; then
    install_into "$HOME"
fi
for user in "$@"; do
    echo ""
    echo "  Account $user"
    home=$(getent passwd "$user" | cut -d: -f6)
    if [ -z "$home" ]; then
        warn "no account named $user; skipped."
        continue
    fi
    install_into "$home" "$user"
done

echo ""
echo "Participants still install Python (ms-python.python) and Jupyter"
echo "(ms-toolsai.jupyter) in VS Code on their own machine: client-side"
echo "extensions cannot be installed from here."

exit 0
