#!/usr/bin/env python3
"""
Deploy Day 3 bootcamp pods on RunPod.

Creates GPU pods and (when a git deploy key is provided) clones the bootcamp
repo into /workspace/aisb. Participants connect with VS Code Remote-SSH, or
with Jupyter in the browser as a fallback.

Usage:
    python deploy_runpod.py --git-private-key KEY           # Deploy 1 pod
    python deploy_runpod.py --count 15 --git-private-key KEY
    python deploy_runpod.py --list                          # List running pods
    python deploy_runpod.py --stop-all                      # Terminate all bootcamp pods
    python deploy_runpod.py --stop <pod_id>                 # Terminate one pod

Verifying content on a provisioned fleet:
    python deploy_runpod.py --test-solutions --day 3        # every 3.x section
    python deploy_runpod.py --test-solutions --all          # every section
    python deploy_runpod.py --test-solutions --day 3 --pod <pod_id>
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import sys
import threading
import time
from typing import NamedTuple

from dotenv import dotenv_values

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

# Our own prints go through Python's stdout, but the pod-side commands we drive
# (git, pip, model downloads) inherit the raw fd and write to it directly. When
# output is redirected to a file or a pipe -- `... | tee deploy.log`, or a nohup
# background run -- Python block-buffers its half while the subprocesses do not,
# so progress messages arrive minutes late and interleaved out of order. Line
# buffering keeps the two streams in sync.
sys.stdout.reconfigure(line_buffering=True)

# This script lives at <repo>/instructor_setup/deploy_runpod.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # repo root
DOTENV_PATH = PROJECT_ROOT / ".env"

env_values = dotenv_values(DOTENV_PATH)
if env_values.get("RUNPOD_API_KEY"):
    os.environ["RUNPOD_API_KEY"] = env_values["RUNPOD_API_KEY"]

API_KEY = os.environ.get("RUNPOD_API_KEY", "")
API_URL = "https://api.runpod.io/graphql"

POD_NAME_PREFIX = "aisb-bootcamp"
GPU_TYPE_IDS = [
    # Mid-price, strong price/performance
    "NVIDIA RTX 6000 Ada Generation",
    # "NVIDIA L40S", 
    "NVIDIA L40",
    "NVIDIA A100 80GB PCIe",
    "NVIDIA A100-SXM4-80GB",
    "NVIDIA GeForce RTX 4090",
    "NVIDIA A100-SXM4-40GB",

    # Expensive, high-performance
    "NVIDIA H100 PCIe",
    "NVIDIA H100 NVL",
    "NVIDIA H100 80GB HBM3",
    "NVIDIA H200 NVL",

    # Cheap fallbacks
    "NVIDIA RTX A6000",
    "NVIDIA A40",
    "NVIDIA RTX 5000 Ada Generation",
    "NVIDIA L4",
    "NVIDIA GeForce RTX 3090",
    "NVIDIA GeForce RTX 3090 Ti",
    "NVIDIA RTX A5000",
]
DOCKER_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
CONTAINER_DISK_GB = 100
VOLUME_GB = 100
VOLUME_MOUNT = "/workspace"
PORTS = "8888/http,22/tcp"
# Jupyter is public through RunPod's HTTP proxy, so every pod gets its own
# random password (create_pod). Provisioning saves it on the pod, outside the
# repo, so participants can read it over SSH.
JUPYTER_PASSWORD_FILE = "/workspace/jupyter-password.txt"

# Shared model cache on the persistent volume. setup_pod.sh downloads the
# models straight into it (cache_dir=MODEL_CACHE, so models--* sit at its top
# level), and both variables point the Hugging Face libraries at it: HF_HOME
# for code that reads it as a cache dir, HF_HUB_CACHE for code that loads a
# model without passing cache_dir (3.5 does), which then finds the downloaded
# copy. HF_HUB_CACHE rather than TRANSFORMERS_CACHE, which does the same but
# makes transformers print a deprecation warning at the top of every run.
MODEL_CACHE = "/workspace/model-cache"
MODEL_CACHE_ENV = {"HF_HOME": MODEL_CACHE, "HF_HUB_CACHE": MODEL_CACHE}
# Set by earlier versions of this script; removed again from /etc/environment.
RETIRED_ENV = ["TRANSFORMERS_CACHE"]


class ModelEntry(NamedTuple):
    """One model an exercise loads, mirrored from the exercise code on main."""

    section: str
    model_id: str
    # The cache_dir the exercise passes; None means it passes none and relies on HF_HUB_CACHE.
    cache_dir: str | None
    # Tokenizer or processor class; None means the exercise loads none separately
    # (a diffusers pipeline brings its own).
    tokenizer_class: str | None
    # A name without a module is looked up in transformers;
    # "diffusers.StableDiffusionPipeline" names a class from another module.
    model_class: str


def models_literal(models: list[ModelEntry]) -> str:
    """`models` as a Python literal of plain tuples, for the pod-side MODEL_LOADER."""
    return repr([tuple(entry) for entry in models])


# Every model the Day 3 exercises load. setup_pod.sh (download_models.py)
# fetches most of them; finalize_pod fetches whatever it missed, and check_pods
# loads every one with downloads switched off. Keep this in step with the
# exercises.
DAY3_MODELS: list[ModelEntry] = [
    # Main's 3.1 loads from its own cache dir on the container disk, so the
    # copies download_models.py puts in MODEL_CACHE are not found there. Drop
    # these two once 3.1 uses MODEL_CACHE.
    ModelEntry("3.1", "Qwen/Qwen3-0.6B", "/tmp/cache-tokenizer", "AutoTokenizer", "AutoModelForCausalLM"),
    ModelEntry("3.1", "Qwen/Qwen2.5-0.5B", "/tmp/cache-tokenizer", "AutoTokenizer", "AutoModelForCausalLM"),
    # download_models.py fetches Qwen3-4B's weights but not its tokenizer.
    ModelEntry("3.3", "Qwen/Qwen3-4B", MODEL_CACHE, "AutoTokenizer", "AutoModelForCausalLM"),
    ModelEntry("3.4", "openai-community/gpt2-xl", MODEL_CACHE, "GPT2Tokenizer", "GPT2LMHeadModel"),
    ModelEntry("3.5", "openai-community/gpt2", None, "GPT2Tokenizer", "GPT2LMHeadModel"),
]

# Every model the Day 5 exercises load. None of them passes a cache_dir, so all
# land in HF_HUB_CACHE. setup_pod.sh caches only Qwen3-0.6B (for Day 3), so
# without this pre-fetch the other two download in the middle of an exercise.
DAY5_MODELS: list[ModelEntry] = [
    ModelEntry("5.1", "google/vit-base-patch16-224", None, "ViTImageProcessor", "ViTForImageClassification"),
    # 5.3 loads the same model the same way.
    ModelEntry("5.2", "Qwen/Qwen3-0.6B", None, "AutoTokenizer", "AutoModelForCausalLM"),
    # The DDIM scheduler 5.4 swaps in is built from this pipeline's config.
    ModelEntry("5.4", "nota-ai/bk-sdm-v2-tiny", None, None, "diffusers.StableDiffusionPipeline"),
]

# The model tables by day: the deploy pre-fetches and checks those of the
# selected days (see models_for_days).
DAY_MODELS: dict[str, list[ModelEntry]] = {"3": DAY3_MODELS, "5": DAY5_MODELS}


def selects_day(days: list[str] | None, day: str) -> bool:
    """Whether a --day selection includes `day`. No --day (or --all) means every day.

    Day-specific setup steps, such as the DAY_MODELS pre-fetch and check, run
    only when this is true, so a --day 5 fleet does not fetch Day 3's models.
    """
    return not days or day in days


def model_days(days: list[str] | None) -> list[str]:
    """The selected days that have a DAY_MODELS table."""
    return [day for day in DAY_MODELS if selects_day(days, day)]


def models_for_days(days: list[str] | None) -> list[ModelEntry]:
    """Every DAY_MODELS entry of the selected days, for the pre-fetch and check."""
    return [entry for day in model_days(days) for entry in DAY_MODELS[day]]


# Pod-side Python that loads every MODELS entry the way the exercises do.
# MODE "fetch" downloads whatever is missing; MODE "check" sets HF_HUB_OFFLINE
# first, so a model that is not fully cached fails instead of downloading.
# Prints one MODELS_FAILED= line for the caller to parse.
MODEL_LOADER = """
import os, sys
if MODE == "check":
    os.environ["HF_HUB_OFFLINE"] = "1"  # must be set before transformers is imported
import importlib, torch

def load_class(path):
    # "ViTImageProcessor" -> transformers.ViTImageProcessor;
    # "diffusers.StableDiffusionPipeline" -> that class from diffusers.
    module, _, name = path.rpartition(".")
    return getattr(importlib.import_module(module or "transformers"), name)

failed = []
for section, name, cache_dir, tokenizer_class, model_class in MODELS:
    try:
        if tokenizer_class:
            load_class(tokenizer_class).from_pretrained(name, cache_dir=cache_dir)
        load_class(model_class).from_pretrained(
            name, cache_dir=cache_dir, torch_dtype=torch.bfloat16)
    except Exception as error:
        # A missing package (diffusers, on a pod not set up with a single --day 5)
        # is not a cache problem: name it, so the status says what to fix.
        reason = f" ({error.name} not installed)" if isinstance(error, ModuleNotFoundError) else ""
        failed.append(f"{section}:{name}{reason}")
        print(f"  {name}: {type(error).__name__}: {str(error)[:200]}", file=sys.stderr)
print("MODELS_FAILED=" + ",".join(failed))
"""

# Repo cloned on each pod when --git-private-key is supplied
GIT_REPO_URL = "git@github.com:AI-Security-Bootcamp/aisb.git"
GIT_CLONE_DIR = "/workspace/aisb"

# Section folder holding setup/setup_pod.sh inside the cloned repo. This is the
# full setup used for every GPU day (3+): it installs Day 3's requirements,
# verifies the GPU, and pre-downloads the model cache.
SETUP_SECTION_DIR = "3.1-tokenization"

# Notebook/test tooling every day needs, regardless of its other deps.
NOTEBOOK_TOOLING = "jupyterlab ipywidgets ipykernel ipytest"

# Pod-side script that pre-installs the VS Code *server* extensions
# (Python/Pylance/Jupyter) into ~/.vscode-server, so Remote-SSH participants do
# not have to sit through the "Install in SSH" prompt. Repo-relative: the full
# profile runs it from inside setup_pod.sh, so only the lightweight profile
# below has to invoke it itself.
VSCODE_EXT_SCRIPT = "aisb_utils/install_vscode_extensions.sh"

# Pod-side script that installs AISB Workspace, the browser interface for the
# labs. Only branches that use Workspace ship it, and there the full profile
# runs it from inside setup_pod.sh, like the script above.
WORKSPACE_SCRIPT = "aisb_utils/install_workspace.sh"
# What the setup prints when that script fails. It never stops the setup (the
# labs also run in VS Code), so the deploy summary lists the pods that print it.
WORKSPACE_WARNING = "WARNING: AISB Workspace was not installed"
# Settings that script reads (where to get Workspace from; see its header).
# Set them in your own shell before deploying and they reach every pod.
WORKSPACE_SETTINGS = ("AISB_WORKSPACE_WHEEL", "AISB_WORKSPACE_REF")

# The extensions that script installs (keep in sync with its EXTENSIONS list).
# It exits 0 even when an install fails -- the pod is usable without them -- so
# finalize_pod checks for each one and re-runs the script while any is missing:
# the failures seen in practice are transient marketplace download errors.
VSCODE_SERVER_EXTENSIONS = [
    "ms-python.python",
    "ms-python.vscode-pylance",
    "ms-python.debugpy",
    "ms-toolsai.jupyter",
    "ms-toolsai.jupyter-renderers",
]
VSCODE_EXT_ATTEMPTS = 3

# The interpreter with the pinned torch and transformers, made the VS Code
# default by finalize_pod. The image also ships /usr/bin/python3.10 without
# them, and VS Code may otherwise pick that one.
POD_PYTHON = "/usr/bin/python3"

# Lightweight, API-only setup profiles for the days that need neither a GPU nor
# any pre-downloaded model weights. Each entry lists the pip commands to run on
# the pod (relative paths resolve inside the cloned repo). Days not listed here
# fall through to the full setup_pod.sh above.
#
# Day 1 is genuinely light (OpenRouter + small tokenizers). Day 2 is not here:
# its ControlArena sandboxes need Docker, which a pod (itself a container)
# cannot run, so it uses GCP VMs via deploy_gcp.py.
LIGHT_SETUP_DAYS: dict[str, list[str]] = {
    "1": [
        "pip install --upgrade pip",
        "pip install -r 1.1-llm-internals/requirements.txt",
        f"pip install {NOTEBOOK_TOOLING}",
    ],
}


def light_setup_commands(days: list[str] | None) -> list[str] | None:
    """Return the pip commands for a lightweight day, or None for full setup.

    Only a request for a *single* light day (exactly `--day 1`) takes the
    lightweight path. Anything else -- no day given, `--all`, any GPU day, or a
    mix of days -- returns None so the caller runs the full setup.
    """
    if not days or len(days) != 1:
        return None
    return LIGHT_SETUP_DAYS.get(days[0])


# GPU days whose sections need packages beyond the base setup_pod.sh install (it
# covers only 3.1-tokenization/requirements.txt + the model cache). Keyed by day;
# each value is that day's own requirements.txt (repo-relative), which is the
# source of truth for its deps -- new packages are picked up automatically, no
# hand-maintained list to fall out of date. Installed on top of the base setup
# at provision time and by --test-solutions -- the GPU-day analogue of
# LIGHT_SETUP_DAYS. The per-day file is comprehensive (it re-lists torch etc.,
# already satisfied on the pod, so those are no-ops).
#
# NOTE on Day 4: its file pins datasets==3.6.0 (the fine-tuning pin, which
# CONFLICTS with the datasets>=4.4.2 control-arena wants -- never co-locate day 4
# with day 2) and vllm==0.6.3. vLLM has no wheel on some hosts and must never
# abort provisioning, so gpu_extra_setup_commands installs everything EXCEPT the
# vllm line normally, then vllm best-effort (see requirements-vllm.txt).
GPU_DAY_REQUIREMENTS: dict[str, str] = {
    "4": "4.1-model-editing/requirements.txt",
    "5": "5.1-adversarial-vision/requirements.txt",
}

# Modules a GPU day's exercises import, checked once its requirements are in.
# Two separate pip runs (the hard install, then vllm best-effort) can leave an
# environment that installs cleanly but fails to import: vllm==0.6.3 downgrades
# numpy below 2, which breaks any pyarrow built for NumPy 2 and with it
# `import datasets`. Failing here makes the provision report the pod as FAILED
# instead of the participants finding out at their first cell.
GPU_DAY_IMPORT_CHECK: dict[str, str] = {
    "4": "datasets, peft, inspect_ai",
    "5": "diffusers, jaxtyping, scipy, tqdm, matplotlib, PIL, requests",
}


def gpu_extra_setup_commands(days: list[str] | None) -> list[str] | None:
    """Install a single GPU day's requirements.txt on top of the base setup.

    Returns the pip commands, or None for anything but exactly one day that has
    a requirements file in GPU_DAY_REQUIREMENTS. Any `vllm` line is installed
    best-effort (it can fail to build on some hosts and must not abort the run);
    everything else in the file is a hard install, followed by a hard import
    check of the day's GPU_DAY_IMPORT_CHECK modules.
    """
    if not days or len(days) != 1:
        return None
    req = GPU_DAY_REQUIREMENTS.get(days[0])
    if req is None:
        return None
    commands = [
        # Everything except any vllm line -- a hard install (aborts on failure).
        f"grep -ivE '^[[:space:]]*vllm' {req} | pip install -r /dev/stdin",
        # The vllm line, if present, best-effort so a missing wheel never fails
        # provisioning (only the optional Section 4.4 needs it). Pass on the
        # file's own --index-url/--extra-index-url lines: without the CUDA wheel
        # index, pip replaces the pod's cu124 torchvision with a PyPI build.
        f"vllm_req=$(grep -iE '^[[:space:]]*vllm' {req} || true); "
        f"index_opts=$(grep -E '^--(extra-)?index-url' {req} | tr '\\n' ' '); "
        f"[ -n \"$vllm_req\" ] && (pip install $index_opts \"$vllm_req\" || "
        f"echo 'WARNING: vllm install failed (optional; only Section 4.4 needs it)') || true",
    ]
    modules = GPU_DAY_IMPORT_CHECK.get(days[0])
    if modules:
        # A hard check: the scripts run under `set -e`, so a failed import stops
        # them and fails the pod. Keep the import on a line of its own: `set -e`
        # ignores a failure on the left of `&&`, and --test-solutions runs more
        # lines after this one. Note this also fails a pod whose (best-effort)
        # vllm install succeeded but broke the environment -- intended, since
        # the day cannot run either way.
        commands.append(f"python3 -c 'import {modules}'")
        commands.append(f"echo 'Day {days[0]} imports OK: {modules}'")
    return commands

# How long to wait for sshd inside a pod. A host that already has DOCKER_IMAGE
# cached is reachable in well under a minute; one that has to pull the ~20GB
# devel image can take the better part of ten. Budget for the cold case --
# giving up early skips the clone and setup phases on an otherwise fine pod.
SSH_WAIT_TIMEOUT = 900

# Set when the operator presses Ctrl-C while phase 1 runs on several pods at
# once. The worker threads check it between steps and while they wait, so they
# stop within seconds instead of polling a pod for up to SSH_WAIT_TIMEOUT and
# then cloning onto it after the run was meant to be over.
STOP_REQUESTED = threading.Event()

# How long to allow for the repo clone/pull. The repo is small (~50 MB .git) and
# clones in seconds on a healthy host, but a degraded network path to GitHub can
# stall; give some headroom, then fail that pod gracefully rather than hang.
CLONE_TIMEOUT = 300

# ─────────────────────────────────────────────────────────────────────────────
# GraphQL helpers
# ─────────────────────────────────────────────────────────────────────────────

# The RunPod API intermittently returns an empty body, an HTML error page, or
# a 5xx -- especially while a large fleet is being scheduled. Those are
# transient: retrying the same request a few seconds later almost always
# succeeds. Treat them separately from GraphQL-level errors (a bad query or an
# unavailable GPU type), which will fail identically no matter how often we ask.
API_RETRIES = 5
API_RETRY_DELAY = 5


class GraphQLError(Exception):
    """The API understood the request and refused it, e.g. a GPU type is sold out."""


def graphql(query: str, variables: dict | None = None, raise_errors: bool = False) -> dict:
    """Send one GraphQL request, retrying transient transport failures.

    A GraphQL-level error is printed and ends the program, unless raise_errors
    is set: then it is raised as GraphQLError for the caller to handle.
    """
    import subprocess, tempfile

    payload = {"query": query}
    if variables:
        payload["variables"] = variables

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(payload, f)
        tmp = f.name
    # The URL carries the API key, so curl reads it from a config file (created
    # with mode 600) rather than its command line, where `ps` would show it.
    with tempfile.NamedTemporaryFile(mode="w", suffix=".curlrc", delete=False) as f:
        f.write(f'url = "{API_URL}?api_key={API_KEY}"\n')
        curl_config = f.name

    try:
        for attempt in range(1, API_RETRIES + 1):
            body = err = ""
            try:
                result = subprocess.run(
                    ["curl", "-s", "--show-error", "-X", "POST", "-K", curl_config,
                     "-H", "Content-Type: application/json",
                     "-d", f"@{tmp}"],
                    capture_output=True, text=True, timeout=30,
                )
                body, err = result.stdout.strip(), result.stderr.strip()
                resp = json.loads(body)
            except Exception as e:
                # Empty body, HTML error page, curl transport failure, timeout.
                # Echo whatever we did get -- an HTML 502, a rate-limit message,
                # or curl's own "Could not resolve host" is far more diagnostic
                # than the bare "Expecting value: line 1 column 1" decode error.
                if body:
                    detail = f" (body: {body[:200]!r})"
                elif err:
                    detail = f" (curl: {err[:200]})"
                else:
                    detail = " (empty response)"
                if attempt == API_RETRIES:
                    print(f"API error after {API_RETRIES} attempts: {e}{detail}", file=sys.stderr)
                    sys.exit(1)
                print(
                    f"    API error ({e}){detail}; retrying in {API_RETRY_DELAY}s "
                    f"[{attempt}/{API_RETRIES}]",
                    file=sys.stderr, flush=True,
                )
                time.sleep(API_RETRY_DELAY)
                continue

            if "errors" in resp:
                # A real GraphQL error: retrying will not help. create_pod()
                # asks for it as an exception so it can try the next GPU type.
                if raise_errors:
                    messages = "; ".join(e.get("message", "?") for e in resp["errors"])
                    raise GraphQLError(messages)
                print(f"GraphQL errors: {json.dumps(resp['errors'], indent=2)}", file=sys.stderr)
                sys.exit(1)

            if "data" not in resp:
                # Not a GraphQL answer at all. A rejected API key gets HTTP 401
                # with {"error": {}}, which used to surface as KeyError: 'data'.
                # Retrying will not help, so say what came back and stop.
                print(
                    f"RunPod API refused the request: {body[:200]}. "
                    "Check that RUNPOD_API_KEY is set and valid.",
                    file=sys.stderr,
                )
                sys.exit(1)
            return resp["data"]
    finally:
        os.unlink(tmp)
        os.unlink(curl_config)

    raise AssertionError("unreachable")  # pragma: no cover


# ─────────────────────────────────────────────────────────────────────────────
# Pod operations
# ─────────────────────────────────────────────────────────────────────────────

def create_pod(name: str, gpu_type_id: str, ssh_public_key: str | None = None) -> dict:
    jupyter_password = secrets.token_urlsafe(12)
    mutation = """
    mutation createPod($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id
        name
        desiredStatus
        imageName
        machine { podHostId maintenanceStart maintenanceEnd maintenanceNote }
      }
    }
    """
    variables = {
        "input": {
            "cloudType": "ALL",
            "gpuCount": 1,
            "volumeInGb": VOLUME_GB,
            "containerDiskInGb": CONTAINER_DISK_GB,
            "minVcpuCount": 4,
            "minMemoryInGb": 16,
            "gpuTypeId": gpu_type_id,
            "name": name,
            "imageName": DOCKER_IMAGE,
            "ports": PORTS,
            "volumeMountPath": VOLUME_MOUNT,
            "env": [
                {"key": "JUPYTER_PASSWORD", "value": jupyter_password},
                {"key": "JUPYTER_TOKEN", "value": jupyter_password},
                *({"key": key, "value": value} for key, value in MODEL_CACHE_ENV.items()),
                # Injected by the RunPod image into root's authorized_keys.
                *([{"key": "PUBLIC_KEY", "value": ssh_public_key}] if ssh_public_key else []),
            ],
        }
    }
    data = graphql(mutation, variables, raise_errors=True)
    return data["podFindAndDeployOnDemand"]


def pod_maintenance(pod: dict) -> tuple[str, str] | None:
    """Return (start, note) if the pod's host has a maintenance window, else None."""
    machine = pod.get("machine") or {}
    start = machine.get("maintenanceStart")
    if not start:
        return None
    return start, (machine.get("maintenanceNote") or "").strip()


# What RunPod answers when a GPU type has no free capacity right now.
NO_CAPACITY_MESSAGE = "no longer any instances available"

# How long to wait for a pod's public port-22 mapping to appear. Hosts that
# publish one do so within seconds of the pod being scheduled; hosts that never
# will (see wait_for_public_ssh_port) stay empty indefinitely, so this only has
# to outlast normal scheduling jitter.
SSH_PORT_PUBLISH_TIMEOUT = 120


def wait_for_public_ssh_port(pod_id: str, timeout: int = SSH_PORT_PUBLISH_TIMEOUT) -> tuple[str, int] | None:
    """Poll until the pod publishes a public port-22 mapping.

    Distinct from wait_for_ssh, which waits for sshd *inside* a reachable pod.
    Some hosts never publish a public TCP mapping for port 22 at all -- the pod
    runs fine and Jupyter works over the HTTP proxy, but there is no address to
    SSH to, so the clone and setup phases can never run. Waiting on sshd in that
    state burns the full SSH_WAIT_TIMEOUT and still fails, so detect it here.
    """
    start = time.time()
    while time.time() - start < timeout:
        info = get_ssh_info(pod_id)
        if info:
            return info
        time.sleep(10)
    return None


def create_pod_on_healthy_host(
    name: str,
    gpu_type_ids: list[str],
    ssh_public_key: str | None = None,
    attempts: int = 3,
    allow_maintenance: bool = False,
    require_ssh: bool = False,
) -> dict | None:
    """Create a pod, rejecting any that lands on an unusable host.

    Two host-level problems are caught here: a scheduled maintenance window, and
    a host that never publishes a public port-22 mapping (require_ssh).

    RunPod schedules onto whichever machine has free capacity -- and a machine
    being drained for maintenance has plenty, so a naive retry lands on the very
    host you are trying to escape. There is no API to exclude a host, so instead
    we check the machine's maintenance window on arrival, terminate the pod if it
    is flagged, and try again. Cycling through gpu_type_ids is what actually
    moves us: different GPU models live on different machines, so changing the
    request is more likely to change the host than repeating it.

    Returns the pod, or None if every attempt landed on a flagged host or no GPU
    was available at all.
    """
    flagged_hosts: set[str] = set()
    for attempt in range(1, attempts + 1):
        for gpu in gpu_type_ids:
            try:
                pod = create_pod(name, gpu, ssh_public_key=ssh_public_key)
            except GraphQLError as e:
                # A sold-out GPU type is the normal case while falling back
                # through the list, so keep it to one line. Print any other
                # refusal in full: an empty balance, for instance, fails every
                # type, and that message is what tells you why.
                if NO_CAPACITY_MESSAGE in str(e):
                    print(f"    {gpu} unavailable, trying next...", file=sys.stderr)
                else:
                    print(f"    {gpu} refused: {e}", file=sys.stderr)
                continue

            maint = pod_maintenance(pod)
            if maint and not allow_maintenance:
                start, note = maint
                host = (pod.get("machine") or {}).get("podHostId", "?")
                flagged_hosts.add(host)
                print(
                    f"    {gpu} landed on host {host} with maintenance from {start}"
                    f" -- discarding [attempt {attempt}/{attempts}]\n"
                    f"      {note[:100]}",
                    file=sys.stderr,
                )
                stop_pod(pod["id"])
                continue

            # The pod is on an acceptable host; make sure we can actually reach
            # it before accepting it, otherwise clone and setup can never run.
            if require_ssh and not wait_for_public_ssh_port(pod["id"]):
                host = (pod.get("machine") or {}).get("podHostId", "?")
                flagged_hosts.add(host)
                print(
                    f"    {gpu} landed on host {host}, which published no public "
                    f"port 22 within {SSH_PORT_PUBLISH_TIMEOUT}s -- discarding "
                    f"[attempt {attempt}/{attempts}]",
                    file=sys.stderr,
                )
                stop_pod(pod["id"])
                continue

            suffix = ""
            if maint:
                suffix = f" (WARNING: host has maintenance scheduled from {maint[0]})"
            print(f"    Got {gpu}: {pod['id']}{suffix}")
            return pod

    if flagged_hosts:
        print(
            f"    Every attempt for '{name}' landed on an unusable host "
            f"({', '.join(sorted(flagged_hosts))}). Try again later, or create it "
            f"with --gpu <type> to target a different machine.",
            file=sys.stderr,
        )
    return None


def list_pods() -> list[dict]:
    query = """
    query {
      myself {
        pods {
          id
          name
          desiredStatus
          costPerHr
          machine { podHostId maintenanceStart maintenanceEnd maintenanceNote gpuDisplayName }
          runtime {
            uptimeInSeconds
            ports { ip isIpPublic privatePort publicPort type }
          }
        }
      }
    }
    """
    return graphql(query)["myself"]["pods"]


def new_pod_names(count: int, existing_names: list[str]) -> list[str]:
    """Names for `count` new pods, continuing the fleet's numbering.

    With aisb-bootcamp-01 .. -12 running, two new pods become -13 and -14:
    numbering starts after the highest number in use, so a gap left by a
    terminated pod is never refilled (the highest number is reused once its pod
    is gone, though). RunPod accepts duplicate names, so starting again at
    -01 would silently create a second -01. A single pod on an account with no
    bootcamp pods keeps the bare prefix as its name.
    """
    numbers = [
        int(match.group(1))
        for name in existing_names
        if (match := re.fullmatch(rf"{POD_NAME_PREFIX}-(\d+)", name))
    ]
    has_fleet = any(name.startswith(POD_NAME_PREFIX) for name in existing_names)
    if count == 1 and not has_fleet:
        return [POD_NAME_PREFIX]
    start = max(numbers, default=0) + 1
    return [f"{POD_NAME_PREFIX}-{n:02d}" for n in range(start, start + count)]


def stop_pod(pod_id: str) -> None:
    mutation = """
    mutation terminatePod($input: PodTerminateInput!) {
      podTerminate(input: $input)
    }
    """
    graphql(mutation, {"input": {"podId": pod_id}})
    print(f"  Terminated pod {pod_id}")


def get_pod(pod_id: str) -> dict:
    query = """
    query getPod($input: PodFilter!) {
      pod(input: $input) {
        id
        name
        desiredStatus
        costPerHr
        machine { gpuDisplayName }
        runtime {
          uptimeInSeconds
          ports { ip isIpPublic privatePort publicPort type }
        }
      }
    }
    """
    return graphql(query, {"input": {"podId": pod_id}})["pod"]


def get_ssh_info(pod_id: str) -> tuple[str, int] | None:
    """Get (ip, port) for SSH from a pod's runtime info."""
    pod = get_pod(pod_id)
    if not pod or not pod.get("runtime"):
        return None
    for p in pod["runtime"].get("ports", []):
        if p["privatePort"] == 22 and p["isIpPublic"]:
            return p["ip"], p["publicPort"]
    return None


# Shared ssh options. Kept as a list of (option, value) pairs so we can render
# them both as argv (for subprocess) and as a flag string (for user-facing
# "here's how to SSH in" messages).
_SSH_BASE_OPTS: list[tuple[str, str]] = [
    ("StrictHostKeyChecking", "no"),
    ("PasswordAuthentication", "no"),
]
# IdentitiesOnly prevents ssh-agent from offering other keys first. Only
# relevant when an explicit -i key is passed.
_SSH_KEY_OPT: tuple[str, str] = ("IdentitiesOnly", "yes")


def _ssh_opts_argv(ssh_key: str | None, extra: list[tuple[str, str]] | None = None) -> list[str]:
    opts = list(_SSH_BASE_OPTS)
    if extra:
        opts += extra
    argv: list[str] = []
    for k, v in opts:
        argv += ["-o", f"{k}={v}"]
    if ssh_key:
        argv += ["-i", ssh_key, "-o", f"{_SSH_KEY_OPT[0]}={_SSH_KEY_OPT[1]}"]
    return argv


def _ssh_opts_flagstr(ssh_key_arg: str) -> str:
    """Render shared ssh options as a flag string for display to the user."""
    parts = [f"-o {k}={v}" for k, v in _SSH_BASE_OPTS]
    parts = [f"-i {ssh_key_arg}"] + parts + [f"-o {_SSH_KEY_OPT[0]}={_SSH_KEY_OPT[1]}"]
    return " ".join(parts)


def build_ssh_cmd(pod_id: str, ssh_key: str | None = None) -> list[str] | None:
    """Build the ssh command prefix (without the remote command) for a pod.

    Returns None if the pod's SSH endpoint is not yet available. Callers
    append the remote command before invoking subprocess.
    """
    info = get_ssh_info(pod_id)
    if not info:
        return None
    ip, port = info
    cmd = ["ssh"] + _ssh_opts_argv(ssh_key, extra=[("ConnectTimeout", "10")])
    cmd += [f"root@{ip}", "-p", str(port)]
    return cmd


def pod_exec(
    pod_id: str,
    command: str,
    timeout: int | None = 120,
    ssh_key: str | None = None,
    quiet: bool = False,
    out_file: str | None = None,
    stdin: str | None = None,
) -> int:
    """Execute a command on a pod via SSH.

    By default stdout/stderr are inherited from the parent so the caller sees
    progress in real time. Returns the remote command's exit code, or -1 if we
    couldn't reach the pod over SSH.

    Pass quiet=True to swallow both streams -- used by the boot-polling loop,
    where a failed connection is the expected case and printing every refusal
    just buries the real output.

    Pass out_file to redirect both streams (append) to a file instead of the
    console -- used by the parallel test runner, where interleaving several
    pods' live output into one terminal would be unreadable.

    Pass stdin to send text to the command's standard input: a way to hand it a
    secret that must not appear on a command line, as the command itself does
    (here in the ssh process's arguments, and on the pod in the shell's).
    """
    input_bytes = stdin.encode() if stdin is not None else None
    import subprocess
    ssh_cmd = build_ssh_cmd(pod_id, ssh_key=ssh_key)
    if ssh_cmd is None:
        msg = "    Could not find SSH connection info\n"
        if out_file:
            with open(out_file, "a") as fh:
                fh.write(msg)
        elif not quiet:
            print(msg, end="", file=sys.stderr)
        return -1
    if out_file is not None:
        with open(out_file, "ab") as fh:
            result = subprocess.run(
                ssh_cmd + [command], timeout=timeout, input=input_bytes,
                stdout=fh, stderr=subprocess.STDOUT,
            )
        return result.returncode
    result = subprocess.run(
        ssh_cmd + [command], timeout=timeout, input=input_bytes, capture_output=quiet
    )
    return result.returncode


def wait_for_ssh(
    pod_id: str,
    timeout: int = SSH_WAIT_TIMEOUT,
    ssh_key: str | None = None,
    out_file: str | None = None,
) -> bool:
    """Poll until sshd inside the pod accepts a connection.

    A pod publishes its port mappings as soon as it is *scheduled*, which is
    what wait_for_pod keys off -- but sshd only starts once the container image
    has been pulled and the container is actually running. On a host with no
    cached copy of DOCKER_IMAGE that pull takes several minutes, and every
    connection until then is refused. Those refusals are the normal boot path,
    not a failure, so poll quietly and give the pull enough room to finish.
    """
    start = time.time()
    attempt = 0
    while time.time() - start < timeout and not STOP_REQUESTED.is_set():
        if pod_exec(pod_id, "true", timeout=15, ssh_key=ssh_key, quiet=True) == 0:
            return True
        attempt += 1
        # Report every ~60s so a long image pull looks like progress, not a hang.
        if attempt % 6 == 0:
            say(f"    still booting ({int(time.time() - start)}s elapsed)...", out_file)
        STOP_REQUESTED.wait(10)  # a sleep that ends early on Ctrl-C
    return False


def save_jupyter_password(
    pod_id: str, ssh_key: str | None = None, out_file: str | None = None
) -> None:
    """Save the pod's Jupyter password in JUPYTER_PASSWORD_FILE and print it.

    RunPod passes it to the container as an environment variable, so PID 1's
    environment holds it. Best effort: Jupyter is only a fallback to SSH.
    """
    script = (
        "set -e\n"
        f"tr '\\0' '\\n' < /proc/1/environ | sed -n 's/^JUPYTER_PASSWORD=//p' > {JUPYTER_PASSWORD_FILE}\n"
        f"chmod 600 {JUPYTER_PASSWORD_FILE}\n"
        f'echo "    Jupyter password (saved in {JUPYTER_PASSWORD_FILE}): $(cat {JUPYTER_PASSWORD_FILE})"\n'
    )
    if pod_exec(pod_id, script, timeout=30, ssh_key=ssh_key, out_file=out_file) != 0:
        say("    WARNING: could not save the Jupyter password on the pod", out_file, error=True)


def install_git_key(
    pod_id: str, key_path: str, ssh_key: str | None = None, out_file: str | None = None
) -> bool:
    """Install a private SSH key on the pod and configure it for github.com.

    Writes the key to ~/.ssh/id_github, adds an SSH config entry binding it
    to github.com (IdentitiesOnly yes), and seeds known_hosts via ssh-keyscan
    to avoid interactive host-verification prompts.
    """
    with open(key_path, "r", encoding="utf-8") as f:
        key_content = f.read()
    if not key_content.endswith("\n"):
        key_content += "\n"

    # A single shell script executed on the pod. The key is passed via a
    # quoted heredoc ('GIT_KEY_EOF') so $-expansion and backslashes in the
    # key material are preserved literally.
    script = (
        "set -e\n"
        "mkdir -p ~/.ssh && chmod 700 ~/.ssh\n"
        "cat > ~/.ssh/id_github <<'GIT_KEY_EOF'\n"
        f"{key_content}"
        "GIT_KEY_EOF\n"
        "chmod 600 ~/.ssh/id_github\n"
        # Replace any prior github.com block, then append a fresh one, so a
        # re-run (--provision) does not stack duplicate blocks. awk drops the
        # lines from "Host github.com" up to the next Host line.
        "touch ~/.ssh/config && chmod 600 ~/.ssh/config\n"
        "awk '/^Host /{skip = ($2 == \"github.com\")} !skip' ~/.ssh/config > ~/.ssh/config.new\n"
        "mv ~/.ssh/config.new ~/.ssh/config && chmod 600 ~/.ssh/config\n"
        "cat >> ~/.ssh/config <<'SSH_CFG_EOF'\n"
        "Host github.com\n"
        "    HostName github.com\n"
        "    User git\n"
        "    IdentityFile ~/.ssh/id_github\n"
        "    IdentitiesOnly yes\n"
        "SSH_CFG_EOF\n"
        "ssh-keyscan -t rsa,ecdsa,ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null || true\n"
        "chmod 600 ~/.ssh/known_hosts\n"
    )
    if pod_exec(pod_id, script, timeout=60, ssh_key=ssh_key, out_file=out_file) != 0:
        say("    FAILED to install git key", out_file, error=True)
        return False
    say("    Installed git SSH key for github.com", out_file)
    return True


def clone_repo(
    pod_id: str,
    repo_url: str = GIT_REPO_URL,
    dest: str = GIT_CLONE_DIR,
    ssh_key: str | None = None,
    out_file: str | None = None,
) -> bool:
    """Clone (or pull) the bootcamp repo on the pod using the configured git key."""
    import subprocess
    # If the repo already exists from a prior run, pull instead of clone so
    # re-running the deploy is idempotent. `--depth 1` keeps the clone to the
    # latest commit only: the pods never need history, and a shallow clone is a
    # fraction of the transfer, so a slow host is far less likely to time out.
    # Treat the repo as "present" only if it has a valid HEAD -- a clone that was
    # interrupted (e.g. a timed-out earlier run) leaves a partial .git with no
    # HEAD, and blindly pulling that fails. In that case wipe it and clone fresh,
    # so --provision self-heals a broken clone instead of erroring on pull.
    script = (
        "set -e\n"
        f"if [ -d {dest}/.git ] && git -C {dest} rev-parse HEAD >/dev/null 2>&1; then\n"
        f"  echo 'Repo already present at {dest}, pulling latest...'\n"
        f"  git -C {dest} pull --ff-only\n"
        "else\n"
        f"  echo 'No valid clone at {dest}; cloning fresh...'\n"
        f"  rm -rf {dest}\n"
        f"  git clone --depth 1 {repo_url} {dest}\n"
        "fi\n"
        # Participant-friendly defaults: `git pull` merges (rebasing a day branch
        # that is already pushed would make the next push fail), and the first
        # `git push` of a new branch sets its upstream automatically.
        f"git -C {dest} config pull.rebase false\n"
        f"git -C {dest} config --type bool push.autoSetupRemote true\n"
    )
    # A slow or stalled network path to GitHub can exceed the timeout. Catch it
    # here so one unlucky pod fails gracefully (and prints the resume hint via
    # provision_pods) instead of crashing the whole deploy with a traceback.
    try:
        rc = pod_exec(pod_id, script, timeout=CLONE_TIMEOUT, ssh_key=ssh_key, out_file=out_file)
    except subprocess.TimeoutExpired:
        say(
            f"    TIMED OUT cloning after {CLONE_TIMEOUT}s (slow network to "
            f"GitHub?). The pod is fine; retry with --provision, or terminate "
            f"and recreate to land on a different host.",
            out_file, error=True,
        )
        return False
    if rc != 0:
        say("    FAILED to clone repo", out_file, error=True)
        return False
    say(f"    Cloned {repo_url} -> {dest}", out_file)
    return True


# Where --reset moves the uncommitted work it finds in a pod's clone. On the
# volume, next to the clone, so it survives a pod restart.
RESET_BACKUP_DIR = "/workspace/previous-work"
GIT_MAIN_BRANCH = "main"

# The pod-side half of --reset, kept in its own file so it can be read, linted
# and run by hand.
RESET_POD_SCRIPT = Path(__file__).resolve().parent / "runpod_reset_pod.sh"

# Checks that a pod got the GPU, driver and disks it was created with.
HARDWARE_CHECK_SCRIPT = Path(__file__).resolve().parent / "runpod_check_hardware.sh"


def pod_script_command(script: Path, *args: object) -> str:
    """The shell command that copies a local script file to a pod and runs it.

    The pods clone `main`, which does not carry instructor_setup/, so these
    scripts are not on the pod. The file's contents travel in the SSH command
    as a heredoc and are written to /tmp first, so that nothing the script runs
    can swallow the rest of it from stdin. The quoted delimiter stops the pod's
    login shell from expanding anything in it.
    """
    pod_copy = f"/tmp/{script.name}"
    return (
        f"cat > {pod_copy} <<'POD_SCRIPT_EOF'\n"
        f"{script.read_text(encoding='utf-8').rstrip()}\n"
        "POD_SCRIPT_EOF\n"
        f"bash {pod_copy} {' '.join(str(arg) for arg in args)}\n"
    )


def hardware_check_command(need_gpu: bool) -> str:
    """The command that runs HARDWARE_CHECK_SCRIPT against what create_pod asked for."""
    return pod_script_command(
        HARDWARE_CHECK_SCRIPT, CONTAINER_DISK_GB, VOLUME_MOUNT, VOLUME_GB, int(need_gpu)
    )


def reset_pod_script(repo_dir: str = GIT_CLONE_DIR) -> str:
    """The command that runs RESET_POD_SCRIPT on a pod's clone."""
    return pod_script_command(RESET_POD_SCRIPT, repo_dir, RESET_BACKUP_DIR, GIT_MAIN_BRANCH)


def reset_pod(
    pod_id: str,
    repo_dir: str = GIT_CLONE_DIR,
    ssh_key: str | None = None,
    out_file: str | None = None,
) -> bool:
    """Hand a used pod over to a new day or a new pair (--provision --reset).

    Stops leftover Python processes, moves uncommitted work in the clone to
    RESET_BACKUP_DIR, and returns the clone to the latest main with no git
    identity. Needs the git key on the pod (it fetches), so call it after
    install_git_key. Safe to re-run: a clean pod has nothing to stop or move.
    """
    import subprocess
    try:
        rc = pod_exec(pod_id, reset_pod_script(repo_dir), timeout=CLONE_TIMEOUT,
                      ssh_key=ssh_key, out_file=out_file)
    except subprocess.TimeoutExpired:
        say(f"    TIMED OUT resetting the pod after {CLONE_TIMEOUT}s", out_file, error=True)
        return False
    if rc != 0:
        say(f"    FAILED to reset the pod (exit {rc})", out_file, error=True)
        return False
    return True


def say(message: str, out_file: str | None = None, error: bool = False) -> None:
    """Print a progress line, or append it to out_file when output is captured."""
    if out_file is not None:
        with open(out_file, "a") as fh:
            fh.write(message + "\n")
    else:
        print(message, file=sys.stderr if error else sys.stdout, flush=True)


def check_workspace_wheel() -> None:
    """Stop before any pod is touched if $AISB_WORKSPACE_WHEEL is not an https URL.

    The installer also takes a local path, but a path on this computer does not exist
    on the pods, and a failed install there would only print a warning. The same
    check as `deploy_gcp.py create --workspace-wheel`.
    """
    wheel = os.environ.get("AISB_WORKSPACE_WHEEL")
    if wheel and not wheel.startswith("https://"):
        sys.exit("$AISB_WORKSPACE_WHEEL must be an https URL the pods can download without "
                 "signing in, not a local path.")


def workspace_settings_command() -> str:
    """Shell lines that hand this shell's AISB Workspace settings to the pod's setup."""
    return "".join(
        f"export {name}={shlex.quote(os.environ[name])}\n"
        for name in WORKSPACE_SETTINGS
        if os.environ.get(name)
    )


def run_setup_pod(
    pod_id: str,
    repo_dir: str = GIT_CLONE_DIR,
    ssh_key: str | None = None,
    days: list[str] | None = None,
    out_file: str | None = None,
    openrouter_key: str | None = None,
) -> bool:
    """Set up the pod after the repo is cloned.

    For the API-only day (`--day 1`) this installs just that
    day's Python deps -- no GPU check, no model downloads -- which finishes in
    about a minute. For every other request (a GPU day, `--all`, no `--day`, or
    a mix of days) it runs the full setup_pod.sh, which installs Day 3's deps,
    verifies the GPU, and downloads the model cache -- several minutes.

    Either way the pod's hardware is checked first (disk sizes, and for a GPU
    profile the GPU and its driver), so a pod RunPod handed out short fails
    here with a clear message instead of part-way through a pip install.

    pod_exec streams output so the user sees progress live, or appends it to
    out_file when several pods are set up at once.

    With openrouter_key, the AISB Workspace installer (on branches that ship it)
    sets up Workspace's assistant with that key, which then stays on the pod as
    on the Day 2 VMs. The key goes in on standard input, never on a command line.
    """
    light = light_setup_commands(days)
    # Read the key from standard input into the environment the installer sees.
    key_command = "IFS= read -r OPENROUTER_API_KEY\nexport OPENROUTER_API_KEY\n" if openrouter_key else ""
    if light is not None:
        label = f"lightweight setup (day {days[0]}, API-only)"
        script = (
            "set -e\n"
            + key_command
            + workspace_settings_command()
            + hardware_check_command(need_gpu=False)
            + f"cd {repo_dir}\n"
            + "\n".join(light)
            + "\n"
            # setup_pod.sh does not run on this path, so seed the VS Code
            # extensions here. Never fatal -- a pod is fully usable without them.
            + f"bash {VSCODE_EXT_SCRIPT} || true\n"
            # The same goes for AISB Workspace, on branches that ship it.
            + f"if [ -f {WORKSPACE_SCRIPT} ]; then bash {WORKSPACE_SCRIPT} || "
            + f"echo '{WORKSPACE_WARNING}; see the messages above.'; fi\n"
        )
    else:
        # Base GPU setup (Day 3 deps, GPU check, model cache), plus any extra
        # requirements a specific GPU day needs on top of it (e.g. Day 4).
        extra = gpu_extra_setup_commands(days) or []
        extra_lines = "".join(f"{c}\n" for c in extra)
        label = "setup/setup_pod.sh"
        if extra:
            label += f" + day {days[0]} extra deps"
        script = (
            "set -e\n"
            + key_command
            + workspace_settings_command()
            + hardware_check_command(need_gpu=True)
            + f"cd {repo_dir}/{SETUP_SECTION_DIR}\n"
            "bash setup/setup_pod.sh\n"
            f"cd {repo_dir}\n"
            f"{extra_lines}"
        )
    rc = pod_exec(
        pod_id, script, timeout=1800, ssh_key=ssh_key, out_file=out_file,
        stdin=f"{openrouter_key}\n" if openrouter_key else None,
    )
    if rc != 0:
        say(f"    FAILED to run {label} (exit {rc})", out_file, error=True)
        return False
    say(f"    Ran {label}", out_file)
    models = models_for_days(days) if light is None else []
    return finalize_pod(pod_id, ssh_key=ssh_key, models=models, out_file=out_file)


# Command-line tools participants expect in a terminal. The RunPod image is a
# slim Ubuntu without an editor or pager, so `git commit`, `git log` and
# `man`-style output fail or fall back badly until these are installed. `vim`
# also provides `vi`. Keep in sync with COMMON_PACKAGES in gcp_vm_setup.sh.
COMMON_APT_PACKAGES = ["vim", "nano", "less", "htop", "tmux", "wget", "unzip", "jq", "tree"]


def common_packages_script() -> str:
    """Shell lines that apt-install COMMON_APT_PACKAGES (pods run as root).

    `apt-get install` skips packages that are already present, so this is a
    quick no-op when --provision re-runs it on a provisioned pod.
    """
    packages = " ".join(COMMON_APT_PACKAGES)
    return (
        "export DEBIAN_FRONTEND=noninteractive\n"
        "apt-get update -q\n"
        f"apt-get install -y -q --no-install-recommends {packages}\n"
    )


# Room for up to three VS Code extension attempts and a few GB of model
# downloads on a slow host.
FINALIZE_TIMEOUT = 1200


def model_cache_env_script() -> str:
    """Shell lines that export MODEL_CACHE_ENV to every SSH session.

    RunPod passes the pod's env vars (create_pod) to the container's PID 1, so
    Jupyter sees them, but an SSH login starts from sshd's environment instead:
    participants' terminals and VS Code notebook kernels had no HF_HOME, and an
    exercise that loads a model without cache_dir downloaded it again into
    ~/.cache. sshd reads /etc/environment through pam_env for every session,
    interactive or not, which also covers the VS Code server.
    """
    lines = [f"sed -i '/^{key}=/d' /etc/environment" for key in RETIRED_ENV]
    for key, value in MODEL_CACHE_ENV.items():
        lines.append(f"sed -i '/^{key}=/d' /etc/environment")
        lines.append(f"echo '{key}=\"{value}\"' >> /etc/environment")
        # This session started before the file changed; match a fresh login.
        lines.append(f"export {key}={value}")
    return "\n".join(lines) + "\n"


def default_interpreter_script() -> str:
    """Shell lines that make POD_PYTHON the default interpreter in VS Code and AISB Workspace.

    The same settings gcp_vm_setup.sh writes on the Day 2 VMs: the VS Code
    server's machine settings apply to every window opened on the pod, and
    Workspace reads `python` from its user config file. Both are only
    defaults -- an interpreter a participant selects still wins, and an
    already configured default is kept.
    """
    settings = "~/.vscode-server/data/Machine/settings.json"
    workspace_config = "~/.config/aisb-workspace/config.toml"
    return (
        f"mkdir -p $(dirname {settings})\n"
        f"python3 - {settings} {POD_PYTHON} <<'PYTHON'\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "settings_file, interpreter = Path(sys.argv[1]), sys.argv[2]\n"
        "settings = json.loads(settings_file.read_text()) if settings_file.exists() else {}\n"
        "settings.setdefault('python.defaultInterpreterPath', interpreter)\n"
        "settings_file.write_text(json.dumps(settings, indent=4) + '\\n')\n"
        "PYTHON\n"
        # Workspace's config is TOML: the setting goes at the top, since a key after
        # a [table] would belong to that table, and the file may lack a final newline.
        f"mkdir -p $(dirname {workspace_config})\n"
        f"if ! grep -qs '^python *=' {workspace_config}; then\n"
        f"    {{ echo 'python = \"{POD_PYTHON}\"'; if [ -f {workspace_config} ]; then cat {workspace_config}; fi; }}"
        f" > {workspace_config}.new && mv {workspace_config}.new {workspace_config}\n"
        "fi\n"
    )


def missing_extensions_function() -> str:
    """Shell function `missing_extensions`: print each absent VS Code extension.

    The server installs an extension as ~/.vscode-server/extensions/<id>-<version>.
    """
    return (
        "missing_extensions() {\n"
        f"    for ext in {' '.join(VSCODE_SERVER_EXTENSIONS)}; do\n"
        '        ls ~/.vscode-server/extensions 2>/dev/null | grep -q "^$ext-[0-9]" || echo "$ext"\n'
        "    done\n"
        "}\n"
    )


def vscode_extensions_script(repo_dir: str = GIT_CLONE_DIR) -> str:
    """Shell lines that re-run the extension installer while any is missing.

    Never fails: a pod works without the server extensions (VS Code then offers
    "Install in SSH"), so a final failure is a warning, and the post-setup
    check reports it.
    """
    attempts = VSCODE_EXT_ATTEMPTS
    return (
        missing_extensions_function()
        + f"for attempt in $(seq 1 {attempts}); do\n"
        '    missing=$(missing_extensions | xargs)\n'
        '    [ -z "$missing" ] && break\n'
        f'    echo "VS Code server extensions missing: $missing -- installing (attempt $attempt/{attempts})"\n'
        f"    bash {repo_dir}/{VSCODE_EXT_SCRIPT} >/tmp/vscode-extensions.log 2>&1 || true\n"
        f'    [ "$attempt" -lt {attempts} ] && sleep $((attempt * 15))\n'
        "done\n"
        'missing=$(missing_extensions | xargs)\n'
        'if [ -n "$missing" ]; then\n'
        '    echo "WARNING: VS Code server extensions still missing: $missing (see /tmp/vscode-extensions.log)"\n'
        "else\n"
        '    echo "VS Code server extensions present"\n'
        "fi\n"
    )


def model_loader_script(mode: str, models: list[ModelEntry]) -> str:
    """Shell lines that run MODEL_LOADER on the pod over `models` in the given mode."""
    return (
        "python3 - <<'PYTHON'\n"
        f"MODE = {mode!r}\n"
        f"MODELS = {models_literal(models)}\n"
        f"{MODEL_LOADER}"
        "PYTHON\n"
    )


def fetch_models_script(models: list[ModelEntry]) -> str:
    """Shell lines that download any of `models` that setup_pod.sh did not cache.

    Never fails: an exercise downloads a missing model on first use anyway, so
    a failed fetch is a warning, and the post-setup check reports it.
    """
    return (
        "echo 'Fetching any model of the selected days the setup did not cache...'\n"
        f"result=$({model_loader_script('fetch', models)}) || true\n"
        'case "$result" in\n'
        '    *"MODELS_FAILED=") echo "Every model is now cached where its exercise looks" ;;\n'
        '    *) echo "WARNING: could not fetch: ${result##*MODELS_FAILED=}" ;;\n'
        "esac\n"
    )


def finalize_pod(
    pod_id: str,
    ssh_key: str | None = None,
    models: list[ModelEntry] | None = None,
    out_file: str | None = None,
) -> bool:
    """Post-setup steps that the pod-side setup scripts on main do not cover.

    Run after every setup profile; `models` adds the pre-fetch of those models
    (the selected days' DAY_MODELS, for the full GPU profile). Idempotent, so
    --provision can re-run it on a pod that already has it.
    """
    script = (
        "set -e\n"
        + common_packages_script()
        + model_cache_env_script()
        + default_interpreter_script()
        + vscode_extensions_script()
        + (fetch_models_script(models) if models else "")
    )
    rc = pod_exec(pod_id, script, timeout=FINALIZE_TIMEOUT, ssh_key=ssh_key, out_file=out_file)
    if rc != 0:
        say(f"    FAILED to finalize the pod (exit {rc})", out_file, error=True)
        return False
    say(f"    Installed {', '.join(COMMON_APT_PACKAGES)}; "
        f"exported {', '.join(MODEL_CACHE_ENV)} to SSH sessions; "
        f"VS Code default interpreter: {POD_PYTHON}", out_file)
    return True


# Pod-side Python for check_pod. It runs in its own SSH session, so it sees the
# environment a participant's terminal gets, and prints CHECK_<name>= lines.
# MODEL_LOADER (in "check" mode) is appended for the full profile.
CHECK_PRELUDE = """
import json, os, re
from pathlib import Path
print("CHECK_HF_HOME=" + os.environ.get("HF_HOME", ""))
settings = Path.home() / ".vscode-server/data/Machine/settings.json"
interpreter = ""
if settings.exists():
    interpreter = json.loads(settings.read_text()).get("python.defaultInterpreterPath", "")
print("CHECK_INTERPRETER=" + interpreter)
extensions_dir = Path.home() / ".vscode-server/extensions"
installed = [d.name for d in extensions_dir.iterdir()] if extensions_dir.is_dir() else []
missing = [e for e in EXTENSIONS if not any(re.match(re.escape(e) + r"-[0-9]", d) for d in installed)]
print("CHECK_EXTENSIONS_MISSING=" + ",".join(missing))
"""

# Loading every Day 3 and Day 5 model from disk takes about a minute; allow for slow disks.
CHECK_TIMEOUT = 600

# pod_output's exit code for a command that hit its timeout (-1 means unreachable).
POD_OUTPUT_TIMED_OUT = -2


def pod_output(pod_id: str, command: str, timeout: int, ssh_key: str | None = None) -> tuple[int, str]:
    """Run a command on a pod and return (exit code, stdout).

    The exit code is -1 if the pod could not be reached, and POD_OUTPUT_TIMED_OUT
    if the command did not finish within `timeout` seconds.
    """
    import subprocess
    ssh_cmd = build_ssh_cmd(pod_id, ssh_key=ssh_key)
    if ssh_cmd is None:
        return -1, ""
    try:
        result = subprocess.run(
            ssh_cmd + [command], timeout=timeout, capture_output=True, text=True
        )
    except subprocess.TimeoutExpired:
        return POD_OUTPUT_TIMED_OUT, ""
    return result.returncode, result.stdout


def check_pod_script(full: bool, models: list[ModelEntry]) -> str:
    """The pod-side check: hardware, CHECK_PRELUDE, and the offline load of `models`."""
    return (
        # The hardware script exits 1 on a problem; carry on regardless, so the
        # rest of the check still runs and check_pod reports everything at once.
        hardware_check_command(need_gpu=full).rstrip("\n") + " 2>/dev/null || true\n"
        + "python3 - <<'PYTHON'\n"
        f"EXTENSIONS = {VSCODE_SERVER_EXTENSIONS!r}\n"
        "MODE = 'check'\n"
        f"MODELS = {models_literal(models)}\n"
        + CHECK_PRELUDE
        + (MODEL_LOADER if models else "")
        + "PYTHON\n"
    )


def check_pod(
    pod_id: str, ssh_key: str | None = None, full: bool = True,
    models: list[ModelEntry] | None = None,
) -> str:
    """Check what a participant will find on the pod, without changing anything.

    Returns "ready", or a "; "-separated list of problems. Disk sizes are
    always checked; `full` is the GPU profile, which adds the GPU and its
    driver. `models` (the selected days' DAY_MODELS) adds the offline load of
    each of them.
    """
    script = check_pod_script(full, models or [])
    rc, out = pod_output(pod_id, script, timeout=CHECK_TIMEOUT, ssh_key=ssh_key)
    values = dict(
        line.split("=", 1) for line in out.splitlines()
        if line.startswith(("CHECK_", "MODELS_FAILED="))
    )
    if rc == -1 and not values:
        return "unreachable"
    if rc == POD_OUTPUT_TIMED_OUT:
        return f"check timed out after {CHECK_TIMEOUT}s"
    # Every check's line must be there: a missing one means the check crashed
    # part-way, and must not count as "no problem".
    expected = ["CHECK_HARDWARE", "CHECK_HF_HOME", "CHECK_INTERPRETER", "CHECK_EXTENSIONS_MISSING"]
    if any(key not in values for key in expected):
        return f"check failed (exit {rc})"

    problems = []
    if values["CHECK_HARDWARE"]:
        # Already a "; "-separated list: no GPU, a driver problem, a short disk.
        problems.append(values["CHECK_HARDWARE"])
    if values["CHECK_HF_HOME"] != MODEL_CACHE:
        problems.append("HF_HOME not set over SSH")
    interpreter = values["CHECK_INTERPRETER"]
    if not interpreter:
        problems.append("no default interpreter")
    elif interpreter != POD_PYTHON:
        # default_interpreter_script() never overwrites a user's choice, so
        # --provision cannot fix this one; say what is set instead.
        problems.append(f"default interpreter is {interpreter}")
    if values.get("CHECK_EXTENSIONS_MISSING"):
        problems.append(f"extensions missing: {values['CHECK_EXTENSIONS_MISSING']}")
    if models:
        if "MODELS_FAILED" not in values:
            problems.append("model check did not finish")
        elif values["MODELS_FAILED"]:
            problems.append(f"not cached: {values['MODELS_FAILED']}")
    return "; ".join(problems) or "ready"


def check_pods(
    pods: list[dict], ssh_key: str | None = None, full: bool = True,
    models: list[ModelEntry] | None = None,
) -> dict[str, str]:
    """check_pod on every pod at once. Returns {pod id: status}."""
    import concurrent.futures

    statuses: dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(len(pods), 1)) as executor:
        futures = {executor.submit(check_pod, p["id"], ssh_key, full, models): p for p in pods}
        for future in concurrent.futures.as_completed(futures):
            pod = futures[future]
            try:
                statuses[pod["id"]] = future.result()
            except (Exception, SystemExit) as e:  # SystemExit: see _setup_pods_parallel
                statuses[pod["id"]] = f"check failed ({type(e).__name__})"
            print(f"  checked {pod['name']}: {statuses[pod['id']]}", flush=True)
    return statuses


def report_check(statuses: dict[str, str]) -> int:
    """Print the fleet table with each checked pod's status; return how many are not ready."""
    bootcamp_pods = [p for p in list_pods() if p["name"].startswith(POD_NAME_PREFIX)]
    print_pod_table(bootcamp_pods, statuses=statuses)
    not_ready = [p["name"] for p in bootcamp_pods if statuses.get(p["id"], "ready") != "ready"]
    if not_ready:
        print(
            f"\n  WARNING: {len(not_ready)} pod(s) not ready: {', '.join(not_ready)}. "
            f"--provision --pod <pod_id> re-runs setup and fixes what it can.",
            file=sys.stderr,
        )
    return len(not_ready)


# Running the full solution suite means model downloads and fine-tuning runs, so
# it needs far more headroom than setup_pod.sh gets.
TEST_SOLUTIONS_TIMEOUT = 14400

# Build tooling that test_solutions.py itself needs (via aisb_utils/solution_parsing.py)
# to turn a *_solution.py into the filled-in answers file. These live only in the
# top-level requirements.txt build-tooling section, which no pod setup profile
# installs -- participants never run test_solutions.py -- so --test-solutions
# installs them itself, on whatever pod it targets. Pins match requirements.txt.
TEST_SOLUTIONS_BUILD_TOOLING = "libcst~=1.8.0 black~=25.1.0 termcolor~=3.1.0"


def write_pod_env(
    pod_id: str,
    repo_dir: str,
    ssh_key: str | None,
    openrouter_key: str | None = None,
    hf_token: str | None = None,
) -> bool:
    """Write a temporary {repo_dir}/.env with the secrets a test run needs.

    OpenRouter key: the API-only Day 1 calls aisb_utils/env.load_dotenv(),
    which reads this .env. HF token: gated-model days (e.g. 4.4) need it in the
    environment for huggingface_hub -- run_test_solutions sources this .env
    before the run so HF_TOKEN is exported, not merely present on disk.

    We create the file just for the run and delete it afterwards (remove_pod_env)
    so no secret persists on the pod. Values pass through a quoted heredoc so the
    shell does not expand them; they travel inside the SSH command over the
    encrypted channel, acceptable for an instructor's own throwaway testing pod.
    """
    lines, names = [], []
    if openrouter_key:
        lines.append(f"OPENROUTER_API_KEY={openrouter_key}")
        names.append("OpenRouter key")
    if hf_token:
        lines.append(f"HF_TOKEN={hf_token}")
        names.append("HF token")
    if not lines:
        return True
    body = "".join(f"{line}\n" for line in lines)
    # A quoted delimiter ('EOF') means no shell/parameter expansion in the body.
    script = (
        f"cat > {repo_dir}/.env <<'AISB_ENV_EOF'\n"
        f"{body}"
        "AISB_ENV_EOF\n"
    )
    rc = pod_exec(pod_id, script, timeout=30, ssh_key=ssh_key, quiet=True)
    if rc != 0:
        print(f"    FAILED to write .env on pod (exit {rc})", file=sys.stderr)
        return False
    print(f"    Wrote temporary .env ({', '.join(names)})")
    return True


def remove_pod_env(pod_id: str, repo_dir: str, ssh_key: str | None) -> None:
    """Delete the temporary {repo_dir}/.env written by write_pod_env.

    Best-effort and always run in a finally, so the key does not outlive the
    test run even if it failed or timed out.
    """
    rc = pod_exec(pod_id, f"rm -f {repo_dir}/.env\n", timeout=30, ssh_key=ssh_key, quiet=True)
    if rc == 0:
        print("    Removed temporary .env")
    else:
        print(f"    WARNING: could not remove {repo_dir}/.env (exit {rc})", file=sys.stderr)


def run_test_solutions(
    pod_id: str,
    day_flags: list[str],
    repo_dir: str = GIT_CLONE_DIR,
    ssh_key: str | None = None,
    timeout: int = TEST_SOLUTIONS_TIMEOUT,
    openrouter_key: str | None = None,
    hf_token: str | None = None,
    days: list[str] | None = None,
    out_file: str | None = None,
    section_timeout: int | None = None,
) -> int:
    """Run aisb_utils/test_solutions.py on one pod; return its exit code.

    That script fills in every solution, executes it against the pod's real
    GPU and installed dependencies, and deletes the generated answers file
    whether the run passes or fails. Output streams back through pod_exec, so
    tracebacks appear in this console as they happen, and the exit code is 0
    only if every section it was asked to test ran clean.

    If openrouter_key is given, a temporary .env holding it is written before
    the run and removed afterwards (the API-only days need it).

    When `days` names a single API-only day (1 or 2), that day's lightweight
    dependencies are installed first, so --test-solutions works on any cloned
    pod without having been provisioned for that day. GPU days (3+) install
    heavy deps + model weights, so those are assumed already provisioned.

    Returns -1 if the pod was unreachable or the run exceeded `timeout`.
    """
    import subprocess

    secrets = bool(openrouter_key or hf_token)
    if secrets and not write_pod_env(
        pod_id, repo_dir, ssh_key, openrouter_key=openrouter_key, hf_token=hf_token
    ):
        return -1

    # Install the day's own deps so --test-solutions works on any cloned pod:
    # the API-only day (1) gets its lightweight stack; a single GPU day
    # with extras (e.g. 5) gets those on top of whatever setup_pod.sh installed.
    # These lists are mutually exclusive per day, so concatenating is safe.
    setup_cmds = (light_setup_commands(days) or []) + (gpu_extra_setup_commands(days) or [])
    setup_lines = "".join(f"{cmd}\n" for cmd in setup_cmds)

    # Per-section timeout inside test_solutions.py (its own DEFAULT_TIMEOUT is
    # 1800s). The long fine-tuning sections (e.g. 4.4) can exceed that, so allow
    # overriding it. When raised, also widen the whole-run SSH cap below so the
    # outer pod_exec does not kill the run before the per-section budget is spent.
    timeout_flag = f" --timeout {section_timeout}" if section_timeout else ""
    if section_timeout:
        # Room for several sections at the raised budget, plus setup overhead.
        timeout = max(timeout, section_timeout * 6 + 600)

    script = (
        "set -e\n"
        f"cd {repo_dir}\n"
        f"{setup_lines}"
        # Ensure the build tooling test_solutions.py imports is present. Quiet and
        # idempotent: a no-op once installed, so it costs only a few seconds on
        # reruns and makes --test-solutions work regardless of the pod's setup profile.
        f"pip install -q {TEST_SOLUTIONS_BUILD_TOOLING}\n"
        # Export any secrets from the temporary .env (HF_TOKEN for gated models,
        # OpenRouter key) into the environment for the run. `set -a` marks all
        # subsequently-sourced vars for export; huggingface_hub reads HF_TOKEN.
        f"set -a; [ -f {repo_dir}/.env ] && . {repo_dir}/.env; set +a\n"
        f"python3 aisb_utils/test_solutions.py {' '.join(day_flags)}{timeout_flag}\n"
    )
    try:
        return pod_exec(pod_id, script, timeout=timeout, ssh_key=ssh_key, out_file=out_file)
    except subprocess.TimeoutExpired:
        msg = f"    TIMED OUT after {timeout}s\n"
        if out_file:
            with open(out_file, "a") as fh:
                fh.write(msg)
        else:
            print(msg, end="", file=sys.stderr)
        return -1
    finally:
        # Always clean up the .env, whether the run passed, failed, or timed out.
        if secrets:
            remove_pod_env(pod_id, repo_dir, ssh_key)


# Lines of a failing pod's captured log to replay in the parallel summary, so a
# failure is visible without opening the log file.
PARALLEL_FAIL_TAIL_LINES = 40


def _result_label(returncode: int) -> str:
    """Human-readable status for a run_test_solutions exit code."""
    if returncode == 0:
        return "PASS"
    if returncode == -1:
        return "unreachable/timeout"
    return f"FAIL (exit {returncode})"


def _tail(path: str, n: int) -> list[str]:
    """Return the last n lines of a text file (best effort)."""
    try:
        with open(path, errors="replace") as fh:
            return fh.readlines()[-n:]
    except OSError:
        return []


def test_solutions_on_pods(
    pods: list[dict],
    day_flags: list[str],
    ssh_key: str | None = None,
    openrouter_key: str | None = None,
    hf_token: str | None = None,
    days: list[str] | None = None,
    parallel: bool = False,
    section_timeout: int | None = None,
) -> int:
    """Run the solution suite across a fleet; return how many pods failed.

    Sequential by default: pods run one at a time so their long, verbose output
    streams live and every traceback is attributable to the pod above it.

    With parallel=True the pods run concurrently instead. Live streaming would
    be unreadable interleaved, so each pod's output is captured to its own log
    file and only a PASS/FAIL summary table (plus the tail of each failing log)
    is printed at the end. Best for the long GPU days, where the wall-clock
    saving is large and you mostly care about the per-pod verdict.
    """
    print(f"\n{'='*70}")
    mode = "concurrently" if parallel and len(pods) > 1 else "one at a time"
    print(f"  Running test_solutions.py {' '.join(day_flags)} on {len(pods)} pod(s) ({mode})")
    print(f"{'='*70}")

    if parallel and len(pods) > 1:
        return _test_solutions_parallel(pods, day_flags, ssh_key, openrouter_key, hf_token, days, section_timeout)

    failed: list[tuple[dict, int]] = []
    for pod in sorted(pods, key=lambda p: p["name"]):
        print(f"\n  --- {pod['name']} ({pod['id']})")
        returncode = run_test_solutions(
            pod["id"], day_flags, ssh_key=ssh_key, openrouter_key=openrouter_key,
            hf_token=hf_token, days=days, section_timeout=section_timeout,
        )
        if returncode != 0:
            failed.append((pod, returncode))

    print(f"\n{'='*70}")
    if failed:
        print(f"  test_solutions.py FAILED on {len(failed)}/{len(pods)} pod(s):")
        for pod, returncode in failed:
            reason = "unreachable or timed out" if returncode == -1 else f"exit {returncode}"
            print(f"    {pod['name']} ({pod['id']}) -- {reason}")
        print("\n  Each pod's per-section summary is above; scroll up for tracebacks.")
    else:
        print(f"  test_solutions.py passed on all {len(pods)} pod(s).")
    print(f"{'='*70}", flush=True)
    return len(failed)


def _test_solutions_parallel(
    pods: list[dict],
    day_flags: list[str],
    ssh_key: str | None,
    openrouter_key: str | None,
    hf_token: str | None,
    days: list[str] | None,
    section_timeout: int | None = None,
) -> int:
    """Run test_solutions.py on every pod at once, capturing per-pod logs.

    Returns how many pods failed. Each pod's stdout/stderr goes to its own file
    under a temp directory; when they all finish we print a summary table and
    replay the tail of every failing log.
    """
    import concurrent.futures
    import tempfile

    log_dir = tempfile.mkdtemp(prefix="aisb_test_solutions_")
    ordered = sorted(pods, key=lambda p: p["name"])
    log_paths = {p["id"]: os.path.join(log_dir, f"{p['name']}_{p['id']}.log") for p in ordered}

    print(f"  Per-pod logs (streaming live to disk):")
    for pod in ordered:
        print(f"    {pod['name']:<18} {log_paths[pod['id']]}")
    print(f"  Tail any of them, e.g.  tail -f {log_paths[ordered[0]['id']]}", flush=True)

    def _run(pod: dict) -> tuple[dict, int]:
        rc = run_test_solutions(
            pod["id"], day_flags, ssh_key=ssh_key, openrouter_key=openrouter_key,
            hf_token=hf_token, days=days, out_file=log_paths[pod["id"]],
            section_timeout=section_timeout,
        )
        return pod, rc

    results: dict[str, int] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ordered)) as executor:
        futures = [executor.submit(_run, pod) for pod in ordered]
        for future in concurrent.futures.as_completed(futures):
            pod, returncode = future.result()
            results[pod["id"]] = returncode
            print(f"  finished: {pod['name']} ({pod['id']}) -- {_result_label(returncode)}",
                  flush=True)

    failed = [(pod, results[pod["id"]]) for pod in ordered if results[pod["id"]] != 0]

    # Summary table.
    print(f"\n{'='*70}")
    print("  SUMMARY")
    print(f"{'='*70}")
    print(f"  {'NAME':<18} {'ID':<16} {'RESULT':<20} LOG")
    for pod in ordered:
        rc = results[pod["id"]]
        print(f"  {pod['name']:<18} {pod['id']:<16} {_result_label(rc):<20} {log_paths[pod['id']]}")

    # Replay the tail of each failing log so failures are visible inline.
    for pod, _ in failed:
        print(f"\n{'-'*70}")
        print(f"  tail of {pod['name']} ({pod['id']}):")
        print(f"{'-'*70}")
        for line in _tail(log_paths[pod["id"]], PARALLEL_FAIL_TAIL_LINES):
            print(f"  {line}", end="")

    print(f"\n{'='*70}")
    if failed:
        print(f"  test_solutions.py FAILED on {len(failed)}/{len(ordered)} pod(s). "
              f"Full logs in {log_dir}")
    else:
        print(f"  test_solutions.py passed on all {len(ordered)} pod(s). "
              f"Logs in {log_dir}")
    print(f"{'='*70}", flush=True)
    return len(failed)


def _setup_pods_parallel(
    pods: list[dict],
    ssh_key: str | None,
    days: list[str] | None,
    openrouter_key: str | None = None,
) -> list[dict]:
    """Run run_setup_pod on every pod at once; return the pods whose setup failed.

    Each pod's output goes to its own log file, as in _test_solutions_parallel;
    the tail of a failing pod's log is replayed when it finishes.
    """
    import concurrent.futures
    import tempfile

    log_dir = tempfile.mkdtemp(prefix="aisb_setup_")
    log_paths = {p["id"]: os.path.join(log_dir, f"{p['name']}_{p['id']}.log") for p in pods}
    print("  Per-pod logs (streaming live to disk):")
    for pod in pods:
        print(f"    {pod['name']:<18} {log_paths[pod['id']]}")
    print(f"  Tail any of them, e.g.  tail -f {log_paths[pods[0]['id']]}", flush=True)

    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(pods)) as executor:
        futures = {
            executor.submit(run_setup_pod, p["id"], ssh_key=ssh_key, days=days,
                            out_file=log_paths[p["id"]], openrouter_key=openrouter_key): p
            for p in pods
        }
        for future in concurrent.futures.as_completed(futures):
            pod = futures[future]
            try:
                ok = future.result()
            # Exception: e.g. the setup command timed out. SystemExit: graphql()
            # gave up on the RunPod API (it has printed why). Neither may take
            # the other pods' results down with it.
            except (Exception, SystemExit) as e:
                say(f"    FAILED: {type(e).__name__}: {e}", log_paths[pod["id"]], error=True)
                ok = False
            print(f"  finished: {pod['name']} ({pod['id']}) -- {'ok' if ok else 'FAILED'}",
                  flush=True)
            if not ok:
                failed.append(pod)
                for line in _tail(log_paths[pod["id"]], PARALLEL_FAIL_TAIL_LINES):
                    print(f"    {line}", end="")
            elif WORKSPACE_WARNING in Path(log_paths[pod["id"]]).read_text(errors="replace"):
                # Set up, but without Workspace: only its log would say so.
                print(f"    {WORKSPACE_WARNING} on {pod['name']}; see its log.", flush=True)
    print(f"  Logs in {log_dir}")
    return sorted(failed, key=lambda p: p["name"])


def wait_and_clone_pod(
    pod: dict,
    git_private_key: str | None,
    ssh_key: str | None = None,
    reset: bool = False,
    out_file: str | None = None,
) -> str | None:
    """Phase 1 for one pod: wait for it, install the git key, clone the repo.

    Returns None on success, otherwise a short reason the pod was not cloned.
    Without git_private_key the pod is only waited for and its connection
    details printed. With reset=True, reset_pod runs before the clone.
    Progress goes to the console, or to out_file when several pods run at once.
    """
    pod_id = pod["id"]
    ready_pod = wait_for_pod(pod_id, out_file=out_file)
    print_connection_info(ready_pod, ssh_key=ssh_key, out_file=out_file)

    if not git_private_key:
        return None

    say(f"\n  Waiting for sshd on {pod_id} (image pull can take minutes)...", out_file)
    ssh_up = wait_for_ssh(pod_id, ssh_key=ssh_key, out_file=out_file)
    if STOP_REQUESTED.is_set():
        # Ctrl-C: change nothing more on the pod, whether or not sshd came up.
        return "interrupted"
    if not ssh_up:
        say(f"    SSH never came up within {SSH_WAIT_TIMEOUT}s; skipping clone/setup.",
            out_file, error=True)
        return "SSH never came up"
    say("    SSH ready!", out_file)

    save_jupyter_password(pod_id, ssh_key=ssh_key, out_file=out_file)
    if not install_git_key(pod_id, git_private_key, ssh_key=ssh_key, out_file=out_file):
        return "git key install failed"
    if reset and not reset_pod(pod_id, ssh_key=ssh_key, out_file=out_file):
        return "reset failed"
    if not clone_repo(pod_id, ssh_key=ssh_key, out_file=out_file):
        return "clone failed"
    return None


# Lines of a pod's phase 1 log that the operator needs even when the pod
# succeeded: its Jupyter password, and any warning.
PHASE1_NOTABLE = ("Jupyter password", "WARNING")

# How often the parallel phase 1 reports which pods it is still waiting for.
PHASE1_HEARTBEAT = 60


def _clone_pods_parallel(
    pods: list[dict],
    git_private_key: str | None,
    ssh_key: str | None,
    reset: bool,
) -> dict[str, str]:
    """Run wait_and_clone_pod on every pod at once.

    Returns {pod id: why it was not cloned} for the pods that failed. Each
    pod's output goes to its own log file, as in _setup_pods_parallel, so one
    pod on a host that is still pulling the image no longer holds up the rest.
    The console gets one line per finished pod, followed by that pod's Jupyter
    password and warnings, or by the tail of its log if it failed.
    """
    import concurrent.futures
    import tempfile

    log_dir = tempfile.mkdtemp(prefix="aisb_clone_")
    log_paths = {p["id"]: os.path.join(log_dir, f"{p['name']}_{p['id']}.log") for p in pods}
    print("  Per-pod logs (streaming live to disk):")
    for pod in pods:
        print(f"    {pod['name']:<18} {log_paths[pod['id']]}")
    print(f"  Tail any of them, e.g.  tail -f {log_paths[pods[0]['id']]}", flush=True)

    problems: dict[str, str] = {}
    STOP_REQUESTED.clear()
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(pods)) as executor:
        futures = {
            executor.submit(wait_and_clone_pod, p, git_private_key, ssh_key=ssh_key,
                            reset=reset, out_file=log_paths[p["id"]]): p
            for p in pods
        }
        pending = set(futures)
        try:
            while pending:
                done, pending = concurrent.futures.wait(
                    pending, timeout=PHASE1_HEARTBEAT,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                if not done:
                    # Nothing finished for a while (a host pulling the image
                    # takes minutes): show that the run is alive.
                    names = ", ".join(sorted(futures[f]["name"] for f in pending))
                    print(f"  still waiting ({int(time.time() - start)}s elapsed): {names}",
                          flush=True)
                for future in done:
                    pod = futures[future]
                    log_path = log_paths[pod["id"]]
                    try:
                        problem = future.result()
                    # Exception: e.g. an SSH command timed out. SystemExit:
                    # graphql() gave up on the RunPod API (it has printed
                    # why). Neither may take the other pods' results down.
                    except (Exception, SystemExit) as e:
                        say(f"    FAILED: {type(e).__name__}: {e}", log_path, error=True)
                        problem = f"phase 1 failed ({type(e).__name__})"
                    print(f"  finished: {pod['name']} ({pod['id']}) -- {problem or 'ok'}",
                          flush=True)
                    if problem:
                        problems[pod["id"]] = problem
                        lines = _tail(log_path, PARALLEL_FAIL_TAIL_LINES)
                    else:
                        lines = [line for line in _tail(log_path, 10**6)
                                 if any(mark in line for mark in PHASE1_NOTABLE)]
                    for line in lines:
                        print(f"    {line}", end="")
        except KeyboardInterrupt:
            # Tell the workers to stop; leaving the `with` block then waits for
            # them, which takes seconds: each one checks the flag between steps.
            STOP_REQUESTED.set()
            print("\n  Interrupted -- stopping phase 1 on the remaining pods...",
                  file=sys.stderr, flush=True)
            raise
    print(f"  Logs in {log_dir}")
    return problems


def workspace_assistant_key(args: argparse.Namespace) -> str | None:
    """The OpenRouter key for the AISB Workspace assistant, looked up as for the Day 2 VMs.

    --openrouter-key, else $OPENROUTER_API_KEY, else the repo-root .env; None if
    there is none, and Workspace's assistant then needs a Claude Code login.
    """
    import deploy_gcp  # stdlib only; it holds the lookup the Day 2 VMs use

    key = deploy_gcp.openrouter_key_if_any(args.openrouter_key)
    if key:
        print("  Passing the OpenRouter key to the AISB Workspace installer (branches that ship it).")
    return key


def provision_pods(
    pods: list[dict],
    git_private_key: str | None,
    ssh_key: str | None = None,
    days: list[str] | None = None,
    parallel: bool = True,
    reset: bool = False,
    openrouter_key: str | None = None,
) -> None:
    """Clone the repo onto every pod, then run setup_pod.sh on every pod.

    openrouter_key, if given, is for the AISB Workspace assistant (run_setup_pod).

    Provisioning runs in two fleet-wide phases rather than pod-by-pod. Cloning
    is quick and is what makes a pod usable at all, so getting it done
    everywhere first means a failure or interruption during the slow phase 2
    leaves the whole fleet in the same recoverable state -- repo present, deps
    pending -- instead of some pods fully provisioned and the rest bare.

    Safe to re-run against pods that are already partly provisioned: the clone
    step pulls instead of cloning, and setup_pod.sh is itself idempotent.

    Both phases run on every pod at once when there is more than one
    (parallel), which keeps a 12-pod fleet to a few minutes instead of about an
    hour, and stops one slow-booting pod from delaying the clone on the others.

    With reset=True, phase 1 first runs reset_pod on each pod, for a fleet that
    is being handed over to a new day or a new pair.
    """
    import subprocess

    print(f"\n{'='*70}")
    print(f"  PHASE 1/2: waiting for {len(pods)} pod(s) and cloning the repo")
    if parallel and len(pods) > 1:
        print("  (all pods at once)")
    print(f"{'='*70}")

    # {pod id: why it was not cloned}, for the pods phase 1 failed on.
    if parallel and len(pods) > 1:
        phase1_status = _clone_pods_parallel(pods, git_private_key, ssh_key, reset)
    else:
        phase1_status = {}
        for pod in pods:
            try:
                problem = wait_and_clone_pod(pod, git_private_key, ssh_key=ssh_key, reset=reset)
            except subprocess.TimeoutExpired as e:  # an SSH step on this pod hung
                print(f"    FAILED: timed out after {e.timeout:.0f}s", file=sys.stderr)
                problem = "phase 1 timed out"
            if problem:
                phase1_status[pod["id"]] = problem
    # Every pod listed here goes into the resume command.
    unreachable_pods = [p for p in pods if p["id"] in phase1_status]
    # Without a git key the pods are only waited for and listed, never cloned.
    cloned_pods = [p for p in pods if git_private_key and p["id"] not in phase1_status]

    # Every reachable pod is now cloned, so re-fetch and print the same listing
    # that --list produces, sorted by pod name. Doing it here means the
    # instructor has the full handout table before the slow phase 2 output
    # scrolls it off the screen.
    print(f"\n{'='*70}")
    print("  Cloning complete -- pod list (same as --list)")
    print(f"{'='*70}")
    bootcamp_pods = [p for p in list_pods() if p["name"].startswith(POD_NAME_PREFIX)]
    print_pod_list(bootcamp_pods, ssh_key=ssh_key)

    if cloned_pods:
        light = light_setup_commands(days)
        print(f"\n{'='*70}")
        print(f"  PHASE 2/2: setting up {len(cloned_pods)} pod(s)")
        if light is not None:
            print(f"  (day {days[0]} API-only: pip installs, no GPU check or models; ~1 min per pod)")
        else:
            print("  (full setup: pip installs + model downloads; several minutes per pod)")
        if parallel and len(cloned_pods) > 1:
            print("  (all pods at once)")
        print(f"{'='*70}")

        if parallel and len(cloned_pods) > 1:
            failed_setup = _setup_pods_parallel(cloned_pods, ssh_key, days, openrouter_key)
        else:
            failed_setup = []
            for pod in cloned_pods:
                print(f"\n  --- {pod['name']} ({pod['id']})")
                try:
                    ok = run_setup_pod(pod["id"], ssh_key=ssh_key, days=days, openrouter_key=openrouter_key)
                except subprocess.TimeoutExpired as e:  # setup or finalize ran too long
                    print(f"    FAILED: timed out after {e.timeout:.0f}s", file=sys.stderr)
                    ok = False
                if not ok:
                    failed_setup.append(pod)

        # Check every pod that was set up, from a fresh SSH session, the way a
        # participant will meet it, and close with the fleet table.
        set_up = [p for p in cloned_pods if p not in failed_setup]
        print(f"\n{'='*70}")
        print(f"  Checking {len(set_up)} pod(s)")
        print(f"{'='*70}")
        statuses = check_pods(set_up, ssh_key=ssh_key, full=light is None,
                              models=models_for_days(days) if light is None else [])
        statuses.update({p["id"]: "setup failed" for p in failed_setup})
        statuses.update(phase1_status)
        report_check(statuses)

        if failed_setup:
            names = ", ".join(p["name"] for p in failed_setup)
            # Point at the --provision command printed below rather than a
            # manual ssh line: setup is the pod-side script *and* finalize_pod,
            # and --provision re-runs both (each is idempotent).
            print(
                f"\n  WARNING: setup failed on {len(failed_setup)} pod(s): {names}. "
                "Their repo clone is intact; the --provision command below "
                "re-runs setup on them.",
                file=sys.stderr,
            )
            unreachable_pods += failed_setup

    if unreachable_pods:
        # These pods exist and are billing, they just are not provisioned yet.
        # Hand back the exact command that finishes them without creating new
        # ones -- re-running the plain deploy would double the fleet.
        ids = " ".join(f"--pod {p['id']}" for p in unreachable_pods)
        key_flags = f" --ssh-key {ssh_key}" if ssh_key else ""
        git_flags = f" --git-private-key {git_private_key}" if git_private_key else ""
        day_flags = "".join(f" --day {d}" for d in days) if days else ""
        # Repeat --reset: a pod whose reset failed still needs one, and
        # re-running it on a pod that was already reset changes nothing.
        reset_flag = " --reset" if reset else ""
        print(f"\n{'='*70}")
        print(f"  {len(unreachable_pods)} pod(s) still need provisioning. Resume with:")
        print(f"\n    python {Path(__file__).name} --provision {ids}{key_flags}{git_flags}{day_flags}{reset_flag}\n")
        print(f"{'='*70}", flush=True)


def wait_for_pod(pod_id: str, timeout: int = 300, out_file: str | None = None) -> dict:
    """Poll until RunPod reports the pod's port mappings, and return the pod.

    On the console this draws a line of progress dots. With out_file (several
    pods waited for at once) it writes whole lines to that file instead.
    """
    live = out_file is None
    if live:
        print(f"  Waiting for pod {pod_id}...", end="", flush=True)
    start = time.time()
    while time.time() - start < timeout and not STOP_REQUESTED.is_set():
        pod = get_pod(pod_id)
        if pod and pod.get("runtime") and pod["runtime"].get("ports"):
            if any(p["privatePort"] == 8888 for p in pod["runtime"]["ports"]):
                say(" running!" if live else f"  Pod {pod_id} is running", out_file)
                return pod
        if live:
            print(".", end="", flush=True)
        STOP_REQUESTED.wait(5)  # a sleep that ends early on Ctrl-C
    say(" timeout!" if live else f"  WARNING: timed out waiting for pod {pod_id}", out_file)
    return get_pod(pod_id)


def derive_public_key(private_key_path: str) -> str:
    """Return the OpenSSH-format public key matching a private key on disk.

    Prefers a sibling `<path>.pub` file (common convention), falling back to
    `ssh-keygen -y -f <path>`. The result is what we inject as PUBLIC_KEY on
    each pod so that our local ssh (using the private key) can authenticate.
    """

    import subprocess
    import shutil
    import stat
    import tempfile

    pub_path = private_key_path + ".pub"
    if os.path.isfile(pub_path):
        return Path(pub_path).read_text(encoding="utf-8").strip()

    # ssh-keygen refuses to read keys with "too open" permissions (common on
    # Windows where files inherit an "Authenticated Users" ACL). Copy the key
    # into a tempfile that inherits the user's restrictive %TEMP% ACL, and on
    # POSIX tighten it to 0600, so ssh-keygen accepts it.
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp_path = tmp.name
    try:
        shutil.copyfile(private_key_path, tmp_path)
        if os.name == "posix":
            os.chmod(tmp_path, stat.S_IRUSR | stat.S_IWUSR)
        result = subprocess.run(
            ["ssh-keygen", "-y", "-f", tmp_path],
            capture_output=True, text=True, timeout=10,
        )
    finally:
        os.unlink(tmp_path)

    if result.returncode != 0:
        raise RuntimeError(f"ssh-keygen failed: {result.stderr.strip()}")
    return result.stdout.strip()


def print_connection_info(
    pod: dict, ssh_key: str | None = None, out_file: str | None = None
) -> None:
    """Print a pod's Jupyter, terminal and SSH details (to out_file, if given)."""
    say("\n".join(connection_info_lines(pod, ssh_key=ssh_key)), out_file)


def connection_info_lines(pod: dict, ssh_key: str | None = None) -> list[str]:
    """The lines print_connection_info prints for one pod."""
    pod_id = pod["id"]
    # A pod that is still booting has runtime: null (not an empty object), so
    # `.get("runtime", {})` still hands back None -- guard explicitly or --list
    # crashes whenever any pod in the fleet is starting up.
    ports = (pod.get("runtime") or {}).get("ports") or []
    ssh_flags = _ssh_opts_flagstr(ssh_key or "<path-to-key>")

    jupyter_url = f"https://{pod_id}-8888.proxy.runpod.net"
    lines = [
        f"\n  Pod: {pod['name']} ({pod_id})",
        f"  Status: {pod.get('desiredStatus', 'unknown')}",
        f"  Jupyter:  {jupyter_url}",
        f"  Password: on the pod, in {JUPYTER_PASSWORD_FILE}",
        f"  Terminal: https://www.runpod.io/console/pods/{pod_id}/terminal",
    ]
    # A flagged host will go down and take the pod with it, so make that
    # impossible to miss in the handout listing.
    maint = pod_maintenance(pod)
    if maint:
        start, note = maint
        end = (pod.get("machine") or {}).get("maintenanceEnd") or "?"
        lines.append(f"  *** MAINTENANCE: host down {start} -> {end}")
        if note:
            lines.append(f"      {note[:100]}")
    for p in ports:
        if p["privatePort"] == 22 and p["isIpPublic"]:
            lines.append(f"  SSH:      ssh root@{p['ip']} -p {p['publicPort']} {ssh_flags}")
            break
    return lines


def pod_ssh_endpoint(pod: dict) -> tuple[str, int] | None:
    """Return (ip, public_port) for a pod's SSH mapping, from its dict.

    Reads the ports already present on the pod dict rather than re-querying the
    API (get_ssh_info does that), so a whole listing costs no extra calls. A pod
    that is still booting has no public port-22 mapping yet and returns None.
    """
    ports = (pod.get("runtime") or {}).get("ports") or []
    for p in ports:
        if p["privatePort"] == 22 and p["isIpPublic"]:
            return p["ip"], p["publicPort"]
    return None


def print_pod_table(pods: list[dict], statuses: dict[str, str] | None = None) -> None:
    """Print an aligned Name / ID / IP / Port / GPU table for a set of pods.

    Compact, copy-friendly summary to close out a listing; the GPU column tells
    you which pairs got the smaller cards when the preferred type ran out. Pods
    still booting (no public SSH mapping yet) show "-" for IP and Port. The
    fleet's total hourly cost follows the table, outside it, so the table itself
    can go straight into a handout. With `statuses` ({pod id: status}, from
    check_pods) a STATUS column is added; pods not in it show "-".
    """
    rows = []
    for pod in sorted(pods, key=lambda p: p["name"]):
        endpoint = pod_ssh_endpoint(pod)
        ip, port = (endpoint[0], str(endpoint[1])) if endpoint else ("-", "-")
        gpu = (pod.get("machine") or {}).get("gpuDisplayName") or "-"
        row = (pod["name"], pod["id"], ip, port, gpu)
        if statuses is not None:
            row += (statuses.get(pod["id"], "-"),)
        rows.append(row)

    headers = ("NAME", "ID", "IP", "PORT", "GPU")
    if statuses is not None:
        headers += ("STATUS",)
    # Column width = widest cell (header included) in that column. The header
    # goes in the same list so an empty fleet still gets a valid width.
    widths = [max([len(h)] + [len(r[i]) for r in rows]) for i, h in enumerate(headers)]

    def fmt(cells: tuple[str, ...]) -> str:
        return "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells)).rstrip()

    print(f"\n{'='*70}")
    print("  Pod summary")
    print(f"{'='*70}")
    print(f"  {fmt(headers)}")
    print(f"  {fmt(tuple('-' * w for w in widths))}")
    for row in rows:
        print(f"  {fmt(row)}")

    # A fleet that fell back to pricier GPUs costs noticeably more per hour than
    # the first choice suggests; show the total so the budget is checked early.
    total = sum(pod.get("costPerHr") or 0 for pod in pods)
    print(f"\n  Fleet cost: ${total:.2f}/h for {len(pods)} pod(s)")


def print_pod_list(pods: list[dict], ssh_key: str | None = None) -> None:
    """Print connection info for a set of pods, ordered by pod name.

    The RunPod API returns pods in arbitrary order, so sort by name to get
    aisb-bootcamp-01, -02, ... That makes the output directly usable as the
    handout table mapping each participant pair to a pod. A compact
    Name/ID/IP/Port table is printed at the end for quick copy/paste.
    """
    print(f"\n{'='*70}")
    print(f"  Bootcamp Pods ({len(pods)})")
    print(f"{'='*70}")
    for pod in sorted(pods, key=lambda p: p["name"]):
        print_connection_info(pod, ssh_key=ssh_key)
    if pods:
        print_pod_table(pods)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Deploy Day 3 bootcamp pods on RunPod")
    parser.add_argument("--count", type=int, default=1, help="Number of pods to create")
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help=f"Explicit pod name. Only valid with --count 1. Must start with "
             f"'{POD_NAME_PREFIX}' so --list/--stop-all still find it, and must "
             f"not be in use. Without it, new pods continue the fleet's numbering.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all bootcamp pods, ending with a Name/ID/IP/Port table.",
    )
    parser.add_argument("--stop-all", action="store_true", help="Stop all bootcamp pods")
    parser.add_argument("--stop", type=str, help="Stop a specific pod by ID")
    parser.add_argument(
        "--provision",
        action="store_true",
        help="Provision pods that already exist instead of creating new ones. "
             "Targets the pods given with --pod, or every bootcamp pod if none "
             "are given. Idempotent: clones are pulled, setup re-runs. Honors "
             "--day 1 for the lightweight API-only setup.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="With --provision: hand used pods over to a new day or a new pair "
             "before setting them up. Stops leftover Python processes (they "
             "hold GPU memory), moves uncommitted work in the clone to "
             f"{RESET_BACKUP_DIR}/<timestamp>/, and returns the clone to the "
             "latest main with no git identity; local commits stay on a "
             "branch. Do not use it on a pod a pair is working on.",
    )
    parser.add_argument(
        "--pod",
        type=str,
        action="append",
        default=[],
        dest="pods",
        metavar="POD_ID",
        help="Pod ID to act on. Repeatable. Used with --provision.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check existing pods without changing them: disk sizes, the GPU "
             "and its driver, VS Code server extensions and default interpreter, "
             "HF_HOME in SSH sessions, and every model of the selected days (Day 3 "
             "and Day 5 have them) loadable with downloads switched off "
             "(with --day 1: no GPU or models). Targets "
             "the pods given with --pod, or "
             "every bootcamp pod. Prints the pod table with a STATUS column and "
             "exits 1 if any pod is not ready.",
    )
    parser.add_argument(
        "--test-solutions",
        action="store_true",
        help="Run aisb_utils/test_solutions.py on existing pods: fill in every "
             "solution, execute it, delete the generated answers file, and "
             "report failures here. Requires --day N or --all. Targets the "
             "pods given with --pod, or every bootcamp pod if none are given.",
    )
    parser.add_argument(
        "--day",
        action="append",
        dest="days",
        metavar="N",
        help="With --test-solutions: the day to test, e.g. --day 3 covers every "
             "3.x folder (repeatable). When creating or provisioning pods, a "
             "single --day 1 runs the lightweight API-only setup (no GPU check, "
             "no model downloads); any other value or mix runs the full setup. "
             "Day-specific steps (the Day 3 and Day 5 model pre-fetch and check, "
             "Day 4 and 5 requirements and import checks) run only "
             "if that day is selected, or with no --day / --all. "
             "Day 2 runs on GCP VMs (deploy_gcp.py), not here.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="With --test-solutions: test every section in the repo.",
    )
    parser.add_argument(
        "--skip",
        action="append",
        default=[],
        metavar="ID",
        help="With --test-solutions: leave out a section (--skip 3.3) or a "
             "single exercise (--skip 3.3.5) on every target pod, and still "
             "count the rest as a pass. Repeatable. Passed straight through to "
             "test_solutions.py.",
    )
    parser.add_argument(
        "--remain",
        action="store_true",
        help="With --test-solutions: keep the *_generated_answers.py files on "
             "the pod instead of deleting them, so a failing section can be "
             "edited and re-run by hand over SSH. Passed straight through to "
             "test_solutions.py. Those files contain every solution for the "
             "section, so do not leave them on a pod participants can reach.",
    )
    parser.add_argument(
        "--section-timeout",
        type=int,
        default=None,
        metavar="SECONDS",
        help="With --test-solutions: per-section timeout passed to "
             "test_solutions.py (its default is 1800s). Raise it for the long "
             "fine-tuning sections, e.g. --section-timeout 5400. The overall "
             "SSH cap is widened to match.",
    )
    parser.add_argument(
        "--parallel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="With more than one pod, run the clone and the setup (phases 1 and "
             "2 of creating or --provision) and --test-solutions on all pods "
             "concurrently (the "
             "default). Each pod's output is captured to its own log file and a "
             "summary is printed at the end (live streaming is off, since "
             "interleaved output is unreadable). Pass --no-parallel to run pods "
             "one at a time with live output. A single-pod run always streams "
             "live regardless.",
    )
    parser.add_argument("--gpu", type=str, default=GPU_TYPE_IDS[0], help="GPU type")
    parser.add_argument(
        "--allow-maintenance-host",
        action="store_true",
        help="Accept a pod even if its host has a maintenance window scheduled. "
             "By default such pods are discarded and creation is retried, since "
             "the host will go down and take the pod with it.",
    )
    parser.add_argument("--api-key", type=str, help="RunPod API key (or RUNPOD_API_KEY env)")
    parser.add_argument(
        "--openrouter-key",
        type=str,
        default=None,
        help="OpenRouter API key. Setting up a pod passes it to the AISB Workspace "
             "installer (on branches that ship Workspace), which configures the "
             "assistant with it; it stays on the pod. --test-solutions on the "
             "API-only Day 1 writes it to a temporary .env, deleted after the run. "
             "Falls back to the OPENROUTER_API_KEY env var (and, for Workspace, "
             "the repo-root .env).",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="HuggingFace token for --test-solutions on days that load a gated "
             "model (e.g. Section 4.4). Written to the same temporary .env, "
             "sourced into the run so HF_TOKEN reaches huggingface_hub, and "
             "deleted afterwards. Falls back to the HF_TOKEN env var. The token's "
             "account must have accepted the gated model's license.",
    )
    parser.add_argument(
        "--ssh-key",
        type=str,
        default=None,
        help="Path to an SSH private key used for all pod SSH operations. The "
             "matching public key (from <path>.pub or ssh-keygen -y) is "
             "injected as PUBLIC_KEY into each pod at startup.",
    )
    parser.add_argument(
        "--git-private-key",
        type=str,
        default=None,
        help="Path to an SSH private key. Installed on each pod and used to "
             f"clone {GIT_REPO_URL} into {GIT_CLONE_DIR}.",
    )
    args = parser.parse_args()

    # Day 2's ControlArena sandboxes need Docker, which a pod cannot run.
    if "2" in (args.days or []):
        print("Error: Day 2 runs on GCP VMs, not RunPod pods (its sandboxes need Docker). "
              "Use instructor_setup/deploy_gcp.py --day 2.", file=sys.stderr)
        sys.exit(1)

    # --reset only makes sense on pods that exist, and it fetches from GitHub.
    if args.reset and not (args.provision and args.git_private_key):
        print("Error: --reset needs --provision and --git-private-key.", file=sys.stderr)
        sys.exit(1)

    if args.git_private_key:
        if not os.path.isfile(args.git_private_key):
            print(f"Error: --git-private-key file not found: {args.git_private_key}", file=sys.stderr)
            sys.exit(1)

    ssh_key: str | None = None
    ssh_public_key: str | None = None
    if args.ssh_key:
        if not os.path.isfile(args.ssh_key):
            print(f"Error: --ssh-key file not found: {args.ssh_key}", file=sys.stderr)
            sys.exit(1)
        ssh_key = args.ssh_key
        try:
            ssh_public_key = derive_public_key(args.ssh_key)
        except Exception as e:
            print(f"Error: could not derive public key from {args.ssh_key}: {e}", file=sys.stderr)
            sys.exit(1)

    global API_KEY
    if args.api_key:
        API_KEY = args.api_key
    if not API_KEY:
        print("Error: Set RUNPOD_API_KEY env var or pass --api-key", file=sys.stderr)
        sys.exit(1)

    # ── List ──
    if args.list:
        pods = list_pods()
        bootcamp_pods = [p for p in pods if p["name"].startswith(POD_NAME_PREFIX)]
        if not bootcamp_pods:
            print("No bootcamp pods found.")
            return
        print_pod_list(bootcamp_pods, ssh_key=ssh_key)
        return

    # ── Stop ──
    if args.stop:
        stop_pod(args.stop)
        return

    if args.stop_all:
        pods = list_pods()
        bootcamp_pods = [p for p in pods if p["name"].startswith(POD_NAME_PREFIX)]
        if not bootcamp_pods:
            print("No bootcamp pods to stop.")
            return
        for pod in bootcamp_pods:
            stop_pod(pod["id"])
        print(f"Stopped {len(bootcamp_pods)} pods.")
        return

    # ── Test solutions on existing pods ──
    #
    # Run by hand once the fleet is provisioned, to confirm the content still
    # executes on the pods participants will actually get.
    if args.test_solutions:
        if bool(args.days) == bool(args.all):
            print(
                "Error: --test-solutions needs exactly one of --day N or --all",
                file=sys.stderr,
            )
            sys.exit(1)
        for day in args.days or []:
            # These are interpolated into a remote shell command.
            if not day.isdigit():
                print(f"Error: --day expects a number, got {day!r}", file=sys.stderr)
                sys.exit(1)
        for skip_id in args.skip:
            # Also interpolated into the remote command, so keep it to digits and dots.
            parts = skip_id.split(".")
            if len(parts) not in (2, 3) or not all(part.isdigit() for part in parts):
                print(
                    f"Error: --skip expects a section or exercise id like 3.3 or "
                    f"3.3.5, got {skip_id!r}",
                    file=sys.stderr,
                )
                sys.exit(1)
        day_flags = ["--all"] if args.all else [f"--day {day}" for day in args.days]
        day_flags += [f"--skip {skip_id}" for skip_id in args.skip]
        if args.remain:
            day_flags.append("--remain")

        if args.pods:
            target_pods = [get_pod(pod_id) for pod_id in args.pods]
            missing = [pid for pid, pod in zip(args.pods, target_pods) if not pod]
            if missing:
                print(f"Error: pod(s) not found: {', '.join(missing)}", file=sys.stderr)
                sys.exit(1)
        else:
            target_pods = [p for p in list_pods() if p["name"].startswith(POD_NAME_PREFIX)]
            if not target_pods:
                print("No bootcamp pods found to test.")
                return

        # The API-only days need an OpenRouter key; take it from the flag or env.
        openrouter_key = args.openrouter_key or os.environ.get("OPENROUTER_API_KEY")
        # HF token for gated-model days (e.g. 4.4). Flag first, then env var.
        hf_token = args.hf_token or os.environ.get("HF_TOKEN")
        # --all tests everything, so it can't map to a single day's light deps.
        setup_days = None if args.all else args.days
        failures = test_solutions_on_pods(
            target_pods, day_flags, ssh_key=ssh_key,
            openrouter_key=openrouter_key, hf_token=hf_token, days=setup_days,
            parallel=args.parallel, section_timeout=args.section_timeout,
        )
        sys.exit(1 if failures else 0)

    # ── Check existing pods ──
    if args.check:
        if args.pods:
            target_pods = [get_pod(pod_id) for pod_id in args.pods]
            missing = [pid for pid, p in zip(args.pods, target_pods) if not p]
            if missing:
                print(f"Error: pod(s) not found: {', '.join(missing)}", file=sys.stderr)
                sys.exit(1)
        else:
            target_pods = [p for p in list_pods() if p["name"].startswith(POD_NAME_PREFIX)]
            if not target_pods:
                print("No bootcamp pods found to check.")
                return
        target_pods.sort(key=lambda p: p["name"])
        check_days = None if args.all else args.days
        full = light_setup_commands(check_days) is None
        models = models_for_days(check_days) if full else []
        profile = "GPU profile" if full else "API-only profile"
        if models:
            profile += f" + Day {', '.join(model_days(check_days))} models"
        print(f"\n  Checking {len(target_pods)} pod(s) ({profile})...")
        statuses = check_pods(target_pods, ssh_key=ssh_key, full=full, models=models)
        sys.exit(1 if report_check(statuses) else 0)

    # ── Provision existing pods ──
    #
    # The resume path: pods were already created (by an earlier run that was
    # interrupted, or whose sshd was not up in time), so skip creation and go
    # straight to cloning + setup.
    if args.provision:
        check_workspace_wheel()
        if args.pods:
            target_pods = [get_pod(pod_id) for pod_id in args.pods]
            missing = [pid for pid, p in zip(args.pods, target_pods) if not p]
            if missing:
                print(f"Error: pod(s) not found: {', '.join(missing)}", file=sys.stderr)
                sys.exit(1)
        else:
            target_pods = [p for p in list_pods() if p["name"].startswith(POD_NAME_PREFIX)]
            if not target_pods:
                print("No bootcamp pods found to provision.")
                return
        target_pods.sort(key=lambda p: p["name"])

        names = ", ".join(p["name"] for p in target_pods)
        print(f"\n{'='*70}")
        print(f"  Provisioning {len(target_pods)} existing pod(s): {names}")
        print(f"{'='*70}")
        if not args.git_private_key:
            print(
                "  Note: --git-private-key not given, so pods will only be waited "
                "for and listed, not cloned or set up.",
                file=sys.stderr,
            )
        if args.reset:
            print(
                "  --reset: stopping leftover Python processes and returning "
                f"each clone to {GIT_MAIN_BRANCH}; uncommitted work goes to "
                f"{RESET_BACKUP_DIR}/."
            )
        # --all (only meaningful for --test-solutions) forces full setup here.
        setup_days = None if args.all else args.days
        provision_pods(target_pods, args.git_private_key, ssh_key=ssh_key, days=setup_days,
                       parallel=args.parallel, reset=args.reset,
                       openrouter_key=workspace_assistant_key(args))
        return

    # ── Create ──
    check_workspace_wheel()
    print(f"\n{'='*70}")
    print(f"  Deploying {args.count} pod(s)")
    print(f"  Image: {DOCKER_IMAGE}")
    print(f"{'='*70}\n")

    existing_names = [p["name"] for p in list_pods()]
    if args.name is not None:
        if args.count != 1:
            print("Error: --name only valid with --count 1", file=sys.stderr)
            sys.exit(1)
        if not args.name.startswith(POD_NAME_PREFIX):
            print(f"Error: --name must start with '{POD_NAME_PREFIX}'", file=sys.stderr)
            sys.exit(1)
        if args.name in existing_names:
            print(f"Error: a pod named '{args.name}' already exists. Terminate it "
                  f"first (--stop <pod_id>), or leave out --name to continue the "
                  f"fleet's numbering.", file=sys.stderr)
            sys.exit(1)
        names = [args.name]
    else:
        names = new_pod_names(args.count, existing_names)

    created_pods = []
    for name in names:
        print(f"  Creating pod '{name}'...")

        gpus = [args.gpu] if args.gpu != GPU_TYPE_IDS[0] else GPU_TYPE_IDS
        pod = create_pod_on_healthy_host(
            name,
            gpus,
            ssh_public_key=ssh_public_key,
            allow_maintenance=args.allow_maintenance_host,
            # Only meaningful when we intend to SSH in; without a key we never
            # connect, so a missing port-22 mapping does not matter.
            require_ssh=ssh_public_key is not None,
        )
        if pod is None:
            print(f"    FAILED -- no usable GPU available", file=sys.stderr)
            continue
        created_pods.append(pod)

    if not created_pods:
        print("\nNo pods created.", file=sys.stderr)
        sys.exit(1)

    # --all (only meaningful for --test-solutions) forces full setup here.
    setup_days = None if args.all else args.days
    provision_pods(created_pods, args.git_private_key, ssh_key=ssh_key, days=setup_days,
                   parallel=args.parallel, openrouter_key=workspace_assistant_key(args))

    print(f"""
{'='*70}
  PARTICIPANT INSTRUCTIONS
{'='*70}

  METHOD 1 -- Jupyter in the browser
  ----------------------------------------------------------------------
  1. Open Jupyter in your browser (URL above)
  2. Password: run `cat {JUPYTER_PASSWORD_FILE}` on the pod over SSH,
     or ask an instructor (provisioning prints each pod's password)
  3. The bootcamp repo is at {GIT_CLONE_DIR}

  METHOD 2 -- VS Code Remote-SSH
  ----------------------------------------------------------------------
  1. Install the client-side extensions in VS Code ON YOUR OWN MACHINE.
     These run in your local window, not on the pod, so they cannot be
     pre-installed for you:

       code --install-extension ms-python.python
       code --install-extension ms-toolsai.jupyter

     (Or use the Extensions view; opening this repo also offers them as
     workspace recommendations.)

  2. chmod 600 the key
       Unix:    chmod 600 <path_to_key>
       Windows: icacls <path_to_key> /reset
                icacls <path_to_key> /inheritance:r /grant:r "your_username:(R,W)"

  3. Ctrl+Shift+P -> "Remote-SSH: Add New SSH Host" -> paste the ssh line
     with this syntax:
       ssh root@<ip> -p <port> -i <path_to_key> -o StrictHostKeyChecking=no -o PasswordAuthentication=no -o IdentitiesOnly=yes

  4. "Remote-SSH: Connect to Host" -> platform Linux

  5. Open folder {GIT_CLONE_DIR}

  6. The Python, Pylance and Jupyter extensions are already installed on the
     pod, so no "Install in SSH" prompt should appear. If one does, accept it.

  7. Use {POD_PYTHON} (Python 3.11). It is already the default interpreter,
     and `python` in the terminal points to it. The /usr/bin/python3.10 that
     "Python: Select Interpreter" may also list is the OS's own copy, without
     torch: ignore it. On "No module named torch", select {POD_PYTHON}.

  8. Edit with .py and # %%
{'='*70}
""")


if __name__ == "__main__":
    main()
