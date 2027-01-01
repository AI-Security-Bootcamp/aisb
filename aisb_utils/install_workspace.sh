#!/bin/bash
# Install AISB Workspace on a lab machine (a RunPod pod, a GCP VM, or your own).
#
# AISB Workspace is the browser interface for the labs: see WORKSPACE.md. This
# script installs it for the current user, in its own virtual environment, and
# puts an `aisb-workspace` command on the PATH. It is safe to run again: a
# second run updates the installation.
#
#   bash aisb_utils/install_workspace.sh
#
# Where Workspace comes from, in order of preference:
#
#   AISB_WORKSPACE_WHEEL  a prebuilt wheel: a path, or an https URL to download.
#                         Nothing else is needed on the machine. Build one with
#                         `scripts/build.sh` in the aisb-workspace repository.
#   AISB_WORKSPACE_REPO   otherwise the repository is cloned and built here.
#   AISB_WORKSPACE_REF    Default: the public aisb-workspace repository on
#                         GitHub, at `main`, over HTTPS (no GitHub key needed).
#                         Node is downloaded if it is missing.
#
# The built-in assistant is Claude Code. When an OpenRouter key is available
# (OPENROUTER_API_KEY, or the repository's .env file), the `aisb-workspace`
# command is set up to use it. Without one, Workspace still runs and the
# assistant needs a Claude Code login on the machine.
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
INSTALL_DIR=${AISB_WORKSPACE_HOME:-$HOME/.local/share/aisb-workspace}
CONFIG_DIR=$HOME/.config/aisb-workspace
WORKSPACE_REPO=${AISB_WORKSPACE_REPO:-https://github.com/AI-Security-Bootcamp/aisb-workspace.git}
WORKSPACE_REF=${AISB_WORKSPACE_REF:-main}
# The interface is built with Node. Any version from 20 works; this one is
# downloaded when the machine has none.
NODE_VERSION=22.12.0

# Claude Code's model names, as OpenRouter knows them. Workspace asks for
# "opus" by default; the others are used for small background tasks.
OPENROUTER_OPUS=anthropic/claude-opus-5.5
OPENROUTER_SONNET=anthropic/claude-sonnet-5.5
OPENROUTER_HAIKU=anthropic/claude-haiku-5.5

say() { echo "[aisb-workspace] $*"; }
fail() { echo "[aisb-workspace] ERROR: $*" >&2; exit 1; }

# ── Python ───────────────────────────────────────────────────────────────────

# Workspace itself needs Python 3.11 or newer. (The labs' own code runs in
# whichever environment each lab names; that can be an older Python.)
find_python() {
    local candidate
    for candidate in python3.13 python3.12 python3.11 python3; do
        if command -v "$candidate" >/dev/null &&
            "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
            command -v "$candidate"
            return
        fi
    done
    fail "Workspace needs Python 3.11 or newer; none found on this machine."
}

create_environment() {
    local python=$1
    if [ ! -x "$INSTALL_DIR/venv/bin/python" ]; then
        say "Creating its environment in $INSTALL_DIR/venv"
        mkdir -p "$INSTALL_DIR"
        "$python" -m venv "$INSTALL_DIR/venv" ||
            fail "Could not create a virtual environment. On Debian or Ubuntu: apt-get install python3-venv"
    fi
    "$INSTALL_DIR/venv/bin/python" -m pip install -q --upgrade pip
}

# ── Getting Workspace ────────────────────────────────────────────────────────

# Prints the path of the wheel named by AISB_WORKSPACE_WHEEL, downloading it first if it is a URL.
fetch_wheel() {
    local source=$1
    if [[ $source != http*://* ]]; then
        [ -f "$source" ] || fail "AISB_WORKSPACE_WHEEL names a file that does not exist: $source"
        echo "$source"
        return
    fi
    # pip reads the version from the file name, so keep the name the URL gives it.
    local name=${source%%\?*}
    name=${name##*/}
    mkdir -p "$INSTALL_DIR/download"
    say "Downloading $name" >&2
    curl -fsSL "$source" -o "$INSTALL_DIR/download/$name" || fail "Could not download $source"
    echo "$INSTALL_DIR/download/$name"
}

# Makes `node` and `npm` available, downloading Node into the install folder if needed.
ensure_node() {
    if command -v node >/dev/null && [ "$(node -p 'process.versions.node.split(".")[0]')" -ge 20 ]; then
        return
    fi
    local arch
    case $(uname -m) in
        x86_64) arch=x64 ;;
        aarch64 | arm64) arch=arm64 ;;
        *) fail "No Node download for $(uname -m); install Node 20 or newer, or give a wheel." ;;
    esac
    local node_dir=$INSTALL_DIR/node-v$NODE_VERSION-linux-$arch
    if [ ! -x "$node_dir/bin/node" ]; then
        say "Downloading Node $NODE_VERSION to build the interface"
        mkdir -p "$INSTALL_DIR"
        curl -fsSL "https://nodejs.org/dist/v$NODE_VERSION/node-v$NODE_VERSION-linux-$arch.tar.gz" |
            tar -xz -C "$INSTALL_DIR" || fail "Could not download Node."
    fi
    PATH=$node_dir/bin:$PATH
}

# Clones (or updates) the repository and builds its interface. Prints the checkout's path.
build_from_source() {
    local source=$INSTALL_DIR/src
    say "Fetching $WORKSPACE_REPO at $WORKSPACE_REF" >&2
    if [ ! -d "$source/.git" ]; then
        rm -rf "$source"
        git clone -q "$WORKSPACE_REPO" "$source" >&2 ||
            fail "Could not clone $WORKSPACE_REPO. Can this machine reach GitHub? Otherwise give a wheel."
    fi
    # A checkout from an earlier install may point elsewhere (the SSH address used while the
    # repository was private): fetch from the one asked for now.
    git -C "$source" remote set-url origin "$WORKSPACE_REPO"
    git -C "$source" fetch -q origin "$WORKSPACE_REF" >&2 || fail "Could not fetch $WORKSPACE_REF."
    git -C "$source" checkout -q --detach FETCH_HEAD >&2
    ensure_node
    say "Building the interface (about a minute)" >&2
    (cd "$source/ui" && npm ci --no-audit --no-fund --silent && npm run build --silent) >&2 ||
        fail "Building the interface failed."
    echo "$source"
}

install_workspace() {
    local package
    if [ -n "${AISB_WORKSPACE_WHEEL:-}" ]; then
        package=$(fetch_wheel "$AISB_WORKSPACE_WHEEL")
    else
        package=$(build_from_source)
    fi
    say "Installing Workspace and its dependencies (the first time, a few hundred MB)"
    local pip=("$INSTALL_DIR/venv/bin/python" -m pip install -q)
    "${pip[@]}" "$package"
    # While the version number stays the same, pip would keep an older copy; replace it.
    "${pip[@]}" --force-reinstall --no-deps "$package"
}

# ── The assistant ────────────────────────────────────────────────────────────

openrouter_key() {
    if [ -n "${OPENROUTER_API_KEY:-}" ]; then
        echo "$OPENROUTER_API_KEY"
    elif [ -f "$REPO_DIR/.env" ]; then
        # python-dotenv, which the labs read .env with, also accepts `export KEY=...`.
        sed -nE 's/^[[:space:]]*(export[[:space:]]+)?OPENROUTER_API_KEY=//p' "$REPO_DIR/.env" |
            tr -d "\"'" | head -n 1
    fi
}

# Writes the environment that points Claude Code at OpenRouter. The launcher reads it.
configure_assistant() {
    local key
    key=$(openrouter_key)
    if [ -z "$key" ]; then
        say "No OpenRouter key found: the assistant will need a Claude Code login on this machine."
        return
    fi
    mkdir -p "$CONFIG_DIR"
    (
        umask 077
        cat > "$CONFIG_DIR/assistant.env" <<ENV
# Written by install_workspace.sh: the assistant (Claude Code) through OpenRouter.
export ANTHROPIC_BASE_URL=https://openrouter.ai/api
export ANTHROPIC_AUTH_TOKEN=$key
export ANTHROPIC_API_KEY=
export ANTHROPIC_DEFAULT_OPUS_MODEL=$OPENROUTER_OPUS
export ANTHROPIC_DEFAULT_SONNET_MODEL=$OPENROUTER_SONNET
export ANTHROPIC_DEFAULT_HAIKU_MODEL=$OPENROUTER_HAIKU
ENV
    )
    say "The assistant is set up to use OpenRouter."
}

# ── The command ──────────────────────────────────────────────────────────────

# A small launcher rather than a link, so that the assistant's settings apply
# however Workspace is started (a login shell, a VS Code terminal, a service).
install_command() {
    local bin_dir=$HOME/.local/bin
    [ -w /usr/local/bin ] && bin_dir=/usr/local/bin
    mkdir -p "$bin_dir"
    cat > "$bin_dir/aisb-workspace" <<LAUNCHER
#!/bin/sh
# Starts AISB Workspace (installed by aisb_utils/install_workspace.sh).
[ -f "$CONFIG_DIR/assistant.env" ] && . "$CONFIG_DIR/assistant.env"
exec "$INSTALL_DIR/venv/bin/aisb-workspace" "\$@"
LAUNCHER
    chmod +x "$bin_dir/aisb-workspace"
    "$bin_dir/aisb-workspace" --help >/dev/null || fail "Workspace was installed but does not start."
    say "Installed: $bin_dir/aisb-workspace"
    case ":$PATH:" in
        *":$bin_dir:"*) ;;
        *) say "Note: $bin_dir is not on your PATH; add it, or call the command by its full path." ;;
    esac
}

# Assigned on its own line so that a failure in find_python stops the script
# (a command substitution used as an argument does not trigger `set -e`).
python=$(find_python)
create_environment "$python"
install_workspace
configure_assistant
install_command
say "To start it:  cd $REPO_DIR && aisb-workspace   (it runs in the background; choose a lab in the page)"
