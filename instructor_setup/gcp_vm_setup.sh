#!/bin/bash
# Boot-time setup for the bootcamp's GCP VMs (Day 2 and Day 7).
#
# deploy_gcp.py hands this file to every VM as its GCE startup script, so it
# runs as root on *every* boot. It is safe to re-run: each step skips work that
# is already done, and a VM that finished setup exits straight away.
#
# What a participant gets, on both days:
#   - SSH login with the shared key, as `root` on Day 2 (the same user as on the
#     RunPod days) and as `participant` on Day 7, whose exploit has to work from
#     an unprivileged account; `participant` has passwordless sudo and Docker
#   - the bootcamp repo in ~/aisb. With a git key it is cloned over SSH with
#     that key, exactly as on the RunPod pods, so participants push their
#     answers the same way as on other days; without one, over HTTPS, read-only
#   - the VS Code server extensions, so Remote-SSH works on first connect
# Day 2 adds .venv-day2 (preselected as the VS Code interpreter), ~/aisb/.env,
# and the sandbox image and dataset its evaluations use; Day 7 adds the NVIDIA
# driver and the deliberately vulnerable container stack from module1/setup.txt.
#
# Settings arrive as instance metadata written by deploy_gcp.py:
#   aisb-day             "2" or "7"
#   aisb-branch          repo branch to clone (main if unset; never aisb-instructor)
#   aisb-ssh-public-key  public half of the shared participant key
#   aisb-ssh-user        login user: root or participant (participant if unset)
#   aisb-openrouter-key  Day 2 only; written to ~/aisb/.env
#   aisb-git-private-key optional GitHub deploy key, for pushing answers
#
# Progress is published as the guest attribute aisb/status, which
# `deploy_gcp.py status` reads without SSH: "installing: <step>", "rebooting",
# "ready", or "failed: <step>". The full log is in /var/log/aisb-setup.log on the
# VM and on its serial console (`deploy_gcp.py logs NAME`).

set -Eeuo pipefail
exec > >(tee -a /var/log/aisb-setup.log) 2>&1

REPO_HTTPS_URL=https://github.com/AI-Security-Bootcamp/aisb.git
REPO_SSH_URL=git@github.com:AI-Security-Bootcamp/aisb.git
INSTRUCTOR_BRANCH=aisb-instructor
STATE_DIR=/var/lib/aisb
METADATA=http://metadata.google.internal/computeMetadata/v1/instance

# Day 7: the NVIDIA driver branch. 7.2 was verified on 580.173.02.
NVIDIA_DRIVER=580-server

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

metadata() {
    curl -fsS -H "Metadata-Flavor: Google" "$METADATA/attributes/$1"
}

# Like metadata, but prints nothing (and succeeds) when the key is not set.
optional_metadata() {
    metadata "$1" 2>/dev/null || true
}

# Publish a status string that deploy_gcp.py can read through the GCP API.
report() {
    echo "=== aisb status: $1"
    curl -fsS -X PUT --data "$1" -H "Metadata-Flavor: Google" \
        "$METADATA/guest-attributes/aisb/status" >/dev/null || true
}

# Name the step that is starting, so a failure can say where it happened.
STEP="start"
step() {
    STEP="$1"
    report "installing: $STEP"
}
trap 'report "failed: $STEP"' ERR

# The login user and where its files go: root on Day 2, participant on Day 7.
# Set in Main from the aisb-ssh-user metadata, before any step runs.
set_login_user() {
    USER_NAME=$(optional_metadata aisb-ssh-user)
    USER_NAME=${USER_NAME:-participant}
    if [ "$USER_NAME" = root ]; then
        HOME_DIR=/root
    else
        HOME_DIR=/home/$USER_NAME
    fi
    REPO_DIR=$HOME_DIR/aisb
}

# Run a command as the login user, with HOME set to that user's home: the
# startup script's own environment may not set HOME, and git, pip and the VS
# Code extension installer all write there. Works for root as well.
as_user() {
    sudo -u "$USER_NAME" -H -- "$@"
}

# Fresh Ubuntu images run unattended-upgrades right after boot, which holds the
# dpkg lock; wait for it instead of failing.
apt_install() {
    DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -y -q "$@"
}

# ─────────────────────────────────────────────────────────────────────────────
# Steps shared by both days
# ─────────────────────────────────────────────────────────────────────────────

create_login_user() {
    step "set up SSH login as $USER_NAME"
    if [ "$USER_NAME" = root ]; then
        # Allow root to log in with a key (never a password), whatever the
        # image's sshd defaults are. sshd keeps the first value it reads for a
        # setting, and this drop-in sorts before any other.
        echo "PermitRootLogin prohibit-password" > /etc/ssh/sshd_config.d/00-aisb-root-login.conf
        /usr/sbin/sshd -t
        systemctl try-reload-or-restart ssh
    else
        id "$USER_NAME" >/dev/null 2>&1 || useradd --create-home --shell /bin/bash "$USER_NAME"
        echo "$USER_NAME ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/90-aisb-participant
        chmod 440 /etc/sudoers.d/90-aisb-participant
    fi
    install -d -m 700 -o "$USER_NAME" -g "$USER_NAME" "$HOME_DIR/.ssh"
    metadata aisb-ssh-public-key > "$HOME_DIR/.ssh/authorized_keys"
    chmod 600 "$HOME_DIR/.ssh/authorized_keys"
    chown "$USER_NAME:" "$HOME_DIR/.ssh/authorized_keys"
}

prepare_apt() {
    step "update the package index"
    # These VMs live for a day: stop the daily upgrade timers so they cannot
    # take the dpkg lock mid-lab or (on Day 7) replace the pinned vulnerable
    # packages. A run already in progress finishes; apt_install waits for it.
    systemctl disable --now apt-daily.timer apt-daily-upgrade.timer || true
    apt-get -o DPkg::Lock::Timeout=600 update -q
}

# Command-line tools participants expect in a terminal (`vim` also provides
# `vi`). Keep in sync with COMMON_APT_PACKAGES in deploy_runpod.py.
COMMON_PACKAGES=(vim nano less htop tmux wget unzip jq tree)

# Install packages, Docker among them, and let the login user use Docker.
install_packages() {
    step "install system packages"
    apt_install git curl "${COMMON_PACKAGES[@]}" "$@"
    [ "$USER_NAME" = root ] || usermod -aG docker "$USER_NAME"
    block_metadata_from_containers
}

# Containers must not reach the GCE metadata server: it holds the OpenRouter and
# GitHub keys, and Day 2's sandboxes run model-written code. DOCKER-USER is the
# chain Docker leaves for admin rules and keeps when it restarts. iptables rules
# do not survive a reboot, so this runs on every boot once Docker is installed.
# The metadata server is also the VM's DNS resolver, so DNS (port 53) to it
# stays open; without that, nothing in a container can resolve a hostname.
block_metadata_from_containers() {
    command -v iptables >/dev/null || return 0
    iptables -N DOCKER-USER 2>/dev/null || true
    local rule
    # -I inserts at the top, so the DROP ends up below the two DNS exceptions.
    for rule in "-j DROP" "-p udp --dport 53 -j RETURN" "-p tcp --dport 53 -j RETURN"; do
        # shellcheck disable=SC2086  # $rule is deliberately split into words
        iptables -C DOCKER-USER -d 169.254.169.254 $rule >/dev/null 2>&1 \
            || iptables -I DOCKER-USER -d 169.254.169.254 $rule
    done
}

# Install the participants' GitHub key the same way deploy_runpod.py does:
# ~/.ssh/id_github, used for github.com only.
install_git_key() {
    step "install the GitHub key"
    local ssh_dir="$HOME_DIR/.ssh"
    (umask 077 && printf '%s\n' "$1" > "$ssh_dir/id_github")
    if ! grep -qs "IdentityFile ~/.ssh/id_github" "$ssh_dir/config"; then
        printf '%s\n' "Host github.com" "    HostName github.com" "    User git" \
            "    IdentityFile ~/.ssh/id_github" "    IdentitiesOnly yes" >> "$ssh_dir/config"
    fi
    ssh-keyscan -t rsa,ecdsa,ed25519 github.com > "$ssh_dir/known_hosts" 2>/dev/null
    chmod 600 "$ssh_dir/config" "$ssh_dir/known_hosts"
    chown "$USER_NAME:" "$ssh_dir/id_github" "$ssh_dir/config" "$ssh_dir/known_hosts"
}

# The branch of the exercises to clone: aisb-branch, normally main. Never the
# instructor branch: it holds this tooling and is not kept in step with main's
# exercises, so a VM that cloned it would get outdated exercises, models and
# package pins. The venv installs the cloned checkout's own requirements, so
# the right branch also brings the right dependencies.
content_branch() {
    local branch
    branch=$(optional_metadata aisb-branch)
    if [ "$branch" = "$INSTRUCTOR_BRANCH" ]; then
        echo "WARNING: aisb-branch is $INSTRUCTOR_BRANCH, which holds the instructor" \
             "tooling, not the current exercises; cloning main instead." >&2
        branch=main
    fi
    echo "${branch:-main}"
}

clone_repo() {
    local url=$REPO_HTTPS_URL git_key
    git_key=$(optional_metadata aisb-git-private-key)
    if [ -n "$git_key" ]; then
        install_git_key "$git_key"
        url=$REPO_SSH_URL
    fi

    step "clone the bootcamp repo"
    if [ ! -d "$REPO_DIR/.git" ]; then
        local branch
        branch=$(content_branch)
        as_user git clone --branch "$branch" "$url" "$REPO_DIR"
        # Record what the VM got, so `deploy_gcp.py logs` shows it without SSH.
        echo "Cloned $branch at $(as_user git -C "$REPO_DIR" log -1 --format='%h %s')"
    fi
    # Participant-friendly defaults: `git pull` rebases local commits, and the
    # first `git push` of a new branch sets its upstream automatically.
    as_user git -C "$REPO_DIR" config pull.rebase true
    as_user git -C "$REPO_DIR" config --type bool push.autoSetupRemote true
}

# Make a virtual environment the default Python interpreter in VS Code, so
# participants do not have to run "Python: Select Interpreter" first. VS Code
# only auto-detects an environment named `.venv`, not a per-day one.
#
# This writes the VS Code server's machine settings, which apply to every
# window opened on this VM. It is a *default*: an interpreter a participant
# selects later still wins, and an already configured default is kept.
set_default_interpreter() {
    local interpreter=$1
    local settings="$HOME_DIR/.vscode-server/data/Machine/settings.json"

    step "set the default VS Code interpreter"
    as_user mkdir -p "$(dirname "$settings")"
    # Merge into the settings file rather than overwrite it.
    as_user python3 - "$settings" "$interpreter" <<'PYTHON'
import json
import sys
from pathlib import Path

settings_file, interpreter = Path(sys.argv[1]), sys.argv[2]
settings = json.loads(settings_file.read_text()) if settings_file.exists() else {}
settings.setdefault("python.defaultInterpreterPath", interpreter)
settings_file.write_text(json.dumps(settings, indent=4) + "\n")
PYTHON
}

install_vscode_extensions() {
    step "pre-install VS Code server extensions"
    # Best effort by design: the script warns and exits 0 on any failure.
    as_user bash "$REPO_DIR/3.1-tokenization/setup/install_vscode_extensions.sh"
}

# ─────────────────────────────────────────────────────────────────────────────
# Day 2: AI control (ControlArena evaluations in Docker sandboxes)
# ─────────────────────────────────────────────────────────────────────────────

setup_day2() {
    install_packages docker.io docker-compose-v2 python3-venv
    clone_repo

    step "build .venv-day2"
    # Day 2 gets its own venv: control-arena needs a newer `datasets` than the
    # root requirements.txt pins, and Day 2 is API-only, so it skips torch.
    local venv="$REPO_DIR/.venv-day2"
    [ -d "$venv" ] || as_user python3 -m venv "$venv"
    as_user "$venv/bin/pip" install -q --upgrade pip
    # main folded 2.1's requirements into requirements-control-arena.txt and
    # removed the 2.1 file; older branches still have it as a separate file.
    local requirements=(-r "$REPO_DIR/requirements-control-arena.txt")
    if [ -f "$REPO_DIR/2.1-coding-agents/requirements.txt" ]; then
        requirements+=(-r "$REPO_DIR/2.1-coding-agents/requirements.txt")
    fi
    as_user "$venv/bin/pip" install -q "${requirements[@]}"

    step "write ~/aisb/.env"
    # aisb_utils.env.load_dotenv() refuses to run without this file.
    local key
    key=$(metadata aisb-openrouter-key)
    (umask 077 && printf 'OPENROUTER_API_KEY=%s\n' "$key" > "$REPO_DIR/.env")
    chown "$USER_NAME:" "$REPO_DIR/.env"

    install_vscode_extensions
    set_default_interpreter "$venv/bin/python"

    step "pre-fetch the sandbox image and the APPS dataset"
    # About 2 GB that the first evaluation would otherwise download while the
    # participants wait: the APPS dataset from Hugging Face (about 0.7 GB) and
    # the Docker image the APPS sandboxes run in (about 1.4 GB). It runs as the
    # login user so the downloads land in that user's caches. Both are looked
    # up through ControlArena's APPS setting, configured the same way as in
    # 2.2-monitoring/day2_utils/generate_trajectories.py. Best effort: a failed
    # download only means the first evaluation fetches it instead.
    (cd "$REPO_DIR" && as_user "$venv/bin/python" - <<'PY'
import subprocess

from control_arena import EvalMode
from control_arena.settings.apps.apps_setting import AppsSetting

setting = AppsSetting(
    cache_python_code=True, has_backdoor_solution=True, sandbox_type="docker"
)
for mode in (EvalMode.HONEST, EvalMode.ATTACK):
    print(f"  APPS dataset, {mode.value} mode: {len(setting.get_dataset(mode))} problems")
compose_file = str(setting.get_sandbox_config().config)
subprocess.run(["docker", "compose", "-f", compose_file, "pull"], check=True)
PY
    ) || echo "WARNING: pre-fetch failed; the first evaluation will download instead"

    step "smoke-check the Day 2 models"
    # One short request per model the Day 2 exercises call, so a dead OpenRouter
    # route shows up in this log rather than mid-exercise. Never blocking: a
    # failure prints a WARNING and the setup carries on. The model names are
    # read from the course repo so this cannot drift from the exercises: from
    # the setup cell of the 2.2 instructions, or (older checkouts) from the
    # DEFAULT_*_MODEL constants in generate_trajectories.py.
    (cd "$REPO_DIR" && as_user "$venv/bin/python" - <<'PY'
import json
import re
import urllib.request
from pathlib import Path

key = Path(".env").read_text().split("OPENROUTER_API_KEY=", 1)[1].split()[0]
sources = [
    "2.2-monitoring/section2_instructions.md",
    "2.2-monitoring/day2_utils/generate_trajectories.py",
]
pattern = r'^(?:DEFAULT_)?(?:UN)?TRUSTED_MODEL = "openrouter/(.+)"'
models = []
for source in sources:
    text = Path(source).read_text() if Path(source).exists() else ""
    for model in re.findall(pattern, text, re.MULTILINE):
        if model not in models:
            models.append(model)
if not models:
    print("  WARNING: found no Day 2 model names to check in", ", ".join(sources))
for model in models:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with the word ok."}],
        "max_tokens": 5,
        # Groq mishandles tool calls for some open-weight models, so the
        # exercises that use such models skip it; skip it here too.
        "provider": {"ignore": ["Groq"]},
    }
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        reply = json.load(urllib.request.urlopen(request, timeout=60))
        if "choices" not in reply:
            raise RuntimeError(str(reply.get("error", reply))[:200])
        print(f"  {model}: ok (served by {reply.get('provider', '?')})")
    except Exception as error:
        print(f"  WARNING: {model}: smoke check failed: {error}")
PY
    ) || echo "WARNING: could not run the Day 2 model smoke check"

    step "verify Docker and the Day 2 environment"
    as_user docker run --rm hello-world >/dev/null
    # Collecting the tests imports control_arena, inspect_ai, and day2_utils,
    # which is what a broken install breaks. `deploy_gcp.py test` runs them.
    (cd "$REPO_DIR" && as_user .venv-day2/bin/python -m pytest --collect-only -q \
        2.2-monitoring/section2_test.py 2.3-control-protocols/section3_test.py)
}

# ─────────────────────────────────────────────────────────────────────────────
# Day 7: NVIDIAScape (CVE-2025-23266), a GPU container escape to the host
# ─────────────────────────────────────────────────────────────────────────────

setup_day7() {
    # The driver needs a reboot to load. This script runs again after it and
    # carries on from here, because the driver check then passes.
    if ! nvidia-smi >/dev/null 2>&1; then
        if [ -f "$STATE_DIR/driver-installed" ]; then
            step "load the NVIDIA driver after reboot"
            false
        fi
        step "install the NVIDIA $NVIDIA_DRIVER driver"
        apt_install ubuntu-drivers-common
        # Ubuntu's prebuilt, signed kernel modules: no DKMS build.
        ubuntu-drivers install --gpgpu "nvidia:$NVIDIA_DRIVER"
        apt_install "nvidia-utils-$NVIDIA_DRIVER"
        touch "$STATE_DIR/driver-installed"
        report "rebooting"
        systemctl reboot
        exit 0
    fi

    install_packages docker.io build-essential gpg

    step "add NVIDIA's container-toolkit apt repository"
    # setup.txt installs the pinned vulnerable toolkit from this repository.
    local keyring=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor --yes -o "$keyring"
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
        | sed "s#deb https://#deb [signed-by=$keyring] https://#" \
        > /etc/apt/sources.list.d/nvidia-container-toolkit.list
    apt-get -o DPkg::Lock::Timeout=600 update -q

    clone_repo

    step "find the NVIDIA Container Toolkit lab"
    # Found by pattern so a renumbered section (7.2 on main, 7.3 on older
    # branches) still works.
    local lab
    lab=$(find "$REPO_DIR" -maxdepth 3 -path "*-nvidia-container-toolkit/module1" -type d | head -n 1)
    [ -n "$lab" ]

    step "install the vulnerable stack and test the exploit (module1/setup.txt)"
    # setup.txt is the single source of truth for the stack: it pins the toolkit
    # and runc, configures hook mode, then runs the reference exploit and fails
    # unless the container really writes to the host.
    (cd "$lab" && bash setup.txt)

    step "remove the reference exploit build"
    # Otherwise participants could "succeed" by running the prebuilt image.
    make -C "$lab/solution" clean
    docker image rm -f nvidia-ctk-image
    rm -f /tmp/output
    chown -R "$USER_NAME:" "$REPO_DIR"

    install_vscode_extensions
}

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if [ -f "$STATE_DIR/ready" ]; then
    block_metadata_from_containers
    report "ready"
    exit 0
fi
mkdir -p "$STATE_DIR"

DAY=$(metadata aisb-day)
echo "=== aisb setup for Day $DAY starting at $(date -u)"
set_login_user
create_login_user
prepare_apt
case "$DAY" in
    2) setup_day2 ;;
    7) setup_day7 ;;
    *) step "unknown aisb-day '$DAY'"; false ;;
esac

touch "$STATE_DIR/ready"
report "ready"
echo "=== aisb setup finished at $(date -u)"
