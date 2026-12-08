#!/bin/bash
# Hand a used RunPod pod over to a new day or a new pair.
#
# deploy_runpod.py --provision --reset sends this file to each pod over SSH and
# runs it there as root, before the normal setup. It can also be run by hand on
# a pod. Nothing is deleted: uncommitted work is moved aside and commits stay on
# a branch. The Hugging Face token is deliberately left alone.
#
# Usage: runpod_reset_pod.sh REPO_DIR BACKUP_ROOT MAIN_BRANCH
#   REPO_DIR      the pod's clone of the bootcamp repo, e.g. /workspace/aisb
#   BACKUP_ROOT   where uncommitted work goes, in a timestamped subfolder
#   MAIN_BRANCH   the branch to return the clone to, e.g. main
#
# Safe to re-run: a clean pod has nothing to stop or move. Do not run it on a
# pod a pair is working on -- it stops every Python process.
set -euo pipefail

repo=${1:?usage: runpod_reset_pod.sh REPO_DIR BACKUP_ROOT MAIN_BRANCH}
backup_root=${2:?usage: runpod_reset_pod.sh REPO_DIR BACKUP_ROOT MAIN_BRANCH}
main=${3:?usage: runpod_reset_pod.sh REPO_DIR BACKUP_ROOT MAIN_BRANCH}
stamp=$(date -u +%Y%m%d-%H%M%S)

have_repo=false
if [ -d "$repo/.git" ] && git -C "$repo" rev-parse HEAD >/dev/null 2>&1; then
    have_repo=true
    # Fetch first, so an unreachable GitHub fails the reset before it has
    # stopped or moved anything.
    git -C "$repo" fetch -q origin "$main"
fi

# 1. Stop leftover Python processes (notebook kernels, training runs): they
#    keep their GPU memory until they exit. Match on the executable, because
#    PyTorch renames its process. Spare the Jupyter server: the browser
#    fallback needs it and nothing restarts it.
pids=()
for exe in /proc/[0-9]*/exe; do
    pid=${exe#/proc/}
    pid=${pid%/exe}
    case "$(readlink "$exe" 2>/dev/null || true)" in
        */python*) ;;
        *) continue ;;
    esac
    cmdline=$(tr '\0' ' ' 2>/dev/null < "/proc/$pid/cmdline" || true)
    if [[ "$cmdline" =~ jupyter[-_\ ]?(lab|server|notebook) ]]; then
        continue
    fi
    pids+=("$pid")
done
if [ "${#pids[@]}" -gt 0 ]; then
    kill "${pids[@]}" 2>/dev/null || true
    sleep 5
    kill -9 "${pids[@]}" 2>/dev/null || true
fi
echo "    Stopped ${#pids[@]} leftover Python process(es)"
if command -v nvidia-smi >/dev/null 2>&1; then
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader | paste -sd, - || true)
    echo "    GPU memory still in use: ${used:-unknown}"
fi

if ! $have_repo; then
    echo "    No clone at $repo yet; nothing to reset there"
    exit 0
fi
cd "$repo"

# 2. Move uncommitted work out of the clone. Untracked files and folders
#    (answer files, saved models) are moved; edited or staged tracked files
#    are copied, and step 4 restores the originals. Ignored files stay put.
backup="$backup_root/$stamp"
saved=0
while IFS= read -r -d '' path; do
    path=${path%/}
    mkdir -p "$backup/$(dirname "$path")"
    mv "$path" "$backup/$path"
    saved=$((saved + 1))
done < <(git ls-files --others --exclude-standard --directory --no-empty-directory -z)
while IFS= read -r -d '' path; do
    [ -e "$path" ] || continue
    mkdir -p "$backup/$(dirname "$path")"
    cp -p "$path" "$backup/$path"
    saved=$((saved + 1))
done < <(git diff --name-only -z HEAD)
if [ "$saved" -gt 0 ]; then
    echo "    Moved $saved uncommitted item(s) to $backup"
fi

# 3. Keep local commits reachable. A branch of their own already does that;
#    commits made on main, or on a detached HEAD, get a branch here.
branch=$(git symbolic-ref -q --short HEAD || true)
if ! git merge-base --is-ancestor HEAD "origin/$main" 2>/dev/null; then
    if [ -z "$branch" ] || [ "$branch" = "$main" ]; then
        branch="previous-work-$stamp"
        git branch "$branch" HEAD
    fi
    echo "    Local commits kept on branch '$branch'"
fi

# 4. Return the clone to the latest main, with no author identity, so the
#    next pair's commits are not made under the previous pair's names.
git reset -q --hard
git checkout -q -B "$main" "origin/$main"
git config --unset-all user.name || true
git config --unset-all user.email || true
git config --global --unset-all user.name 2>/dev/null || true
git config --global --unset-all user.email 2>/dev/null || true
echo "    Clone is on $main at $(git rev-parse --short HEAD); git identity cleared"
