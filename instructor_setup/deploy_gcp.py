#!/usr/bin/env python3
"""
Provision and manage the bootcamp's GCP VMs for Day 2.

Day 2 cannot run in a RunPod pod, because a pod is itself a container:

    Day 2  AI control. ControlArena runs the agent's code in Docker sandboxes.
           -> CPU VM, Ubuntu 24.04: Docker, ~/aisb, .venv-day2, ~/aisb/.env

Each pair gets its own VM and logs in with the shared key as `root`, as on the
RunPod days.
With --git-private-key, participants push their answers as on the RunPod days.
Every VM deletes itself after 5 days of running, in case nobody deletes it.

This script only drives the GCP API, through `gcloud`. Everything that happens
on a VM lives in gcp_vm_setup.sh, which each VM runs at boot. The VM reports its
progress back, so `status` can show it without SSH.

Usage:
    # Create one VM per pair and wait until every one is ready (10-15 minutes).
    python instructor_setup/deploy_gcp.py create --day 2 --count 10 \
        --ssh-key ~/.ssh/aisb_key --git-private-key ~/.ssh/aisb_key

    # Setup progress, IPs, and the SSH line to hand each pair.
    python instructor_setup/deploy_gcp.py status --ssh-key ~/.ssh/aisb_key

    # A VM failed or broke mid-lab.
    python instructor_setup/deploy_gcp.py logs aisb-day2-03
    python instructor_setup/deploy_gcp.py replace aisb-day2-03

    # Run every reference solution on one VM before participants arrive.
    python instructor_setup/deploy_gcp.py test aisb-day2-01 --ssh-key ~/.ssh/aisb_key

    # After the session.
    python instructor_setup/deploy_gcp.py delete --day 2
    python instructor_setup/deploy_gcp.py delete --all     # every VM, plus the network

Requirements: Python 3.10+ and the Google Cloud CLI, signed in to an account
with Compute Admin on the project.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parent.parent
VM_SETUP_SCRIPT = Path(__file__).resolve().parent / "gcp_vm_setup.sh"

DEFAULT_BRANCH = "main"
# The branch that holds this tooling. It is not kept in step with main's
# exercises, so a VM that cloned it would get outdated exercises and packages.
# gcp_vm_setup.sh refuses it too, as a safety net.
INSTRUCTOR_BRANCH = "aisb-instructor"

# Every bootcamp VM sits on its own network, so the only way in is SSH and the
# VMs cannot reach anything else in the project.
NETWORK = "aisb"
FIREWALL_RULE = "aisb-allow-ssh"
NETWORK_TAG = "aisb"
DAY_LABEL = "aisb-day"

# A forgotten VM deletes itself after running this long (gcloud duration
# syntax), so nobody pays for, or leaves exposed, a lab VM for weeks. DELETE
# rather than STOP: a stopped VM still bills its disk and keeps its keys.
MAX_RUN_DURATION = "5d"

# How long `create` and `status --wait` wait for the VMs to finish setup.
SETUP_TIMEOUT_SECONDS = 45 * 60
POLL_SECONDS = 30


@dataclass(frozen=True)
class DayConfig:
    machine_type: str
    image_family: str  # in the ubuntu-os-cloud image project
    disk_gb: int
    # The user participants log in as. root matches the RunPod days, so the
    # Day 0 SSH config works with only the IP and port changed.
    ssh_user: str


# VMs default to Oregon, close to the SF venue: VS Code over SSH feels every
# millisecond of latency, and one region means one set of quota. The zones are
# tried in order, because a single zone can run out of a machine type.
# London cohorts pass --zone (see README.md).
DEFAULT_ZONES = ["us-west1-b", "us-west1-a", "us-west1-c"]

DAYS = {
    # Up to 8 Docker sandboxes run in parallel (2.3 sets max_sandboxes=8), but
    # model calls go to OpenRouter, so a 4-vCPU / 16 GB VM is plenty.
    "2": DayConfig("e2-standard-4", "ubuntu-2404-lts-amd64", 50, ssh_user="root"),
}

# How gcloud reports a zone that has no capacity left for the machine type.
STOCKOUT_ERRORS = ("ZONE_RESOURCE_POOL_EXHAUSTED", "STOCKOUT", "does not have enough resources")

SSH_OPTIONS = [
    # Throwaway VMs whose IPs get recycled: do not pin their host keys.
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "LogLevel=ERROR",
    "-o", "IdentitiesOnly=yes",
]

# test_solutions.py builds each answers file with libcst and black, which the
# participants' .venv-day2 does not need. 2.3 runs longer than its default
# 30-minute per-section timeout.
TEST_TOOLING = "'libcst~=1.8.0' 'black~=25.1.0'"
TEST_SECTION_TIMEOUT = 3600


# ─────────────────────────────────────────────────────────────────────────────
# gcloud helpers
# ─────────────────────────────────────────────────────────────────────────────

def gcloud(*args: str, show_output: bool = False, failure_hint: str = "") -> str:
    """Run a gcloud command and return its stdout; exit with its error on failure.

    show_output streams gcloud's output instead of capturing it, for long
    operations whose progress is worth watching. failure_hint is added to the
    error message, to say what state things were left in.
    """
    cmd = ["gcloud", *args, "--quiet"]
    if show_output:
        if subprocess.run(cmd, check=False).returncode != 0:
            sys.exit(f"\ngcloud {' '.join(args[:3])} failed (see above). {failure_hint}".rstrip())
        return ""
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        sys.exit(f"gcloud {' '.join(args[:3])} failed:\n{result.stderr.strip()}")
    return result.stdout


def gcloud_succeeds(*args: str) -> bool:
    """Whether a gcloud command succeeds (used for "does this exist?" checks)."""
    cmd = ["gcloud", *args, "--quiet"]
    return subprocess.run(cmd, capture_output=True, check=False).returncode == 0


@dataclass
class VM:
    name: str
    zone: str
    day: str
    status: str  # GCE state: PROVISIONING, STAGING, RUNNING, TERMINATED, ...
    ip: str
    machine_type: str


def list_vms(day: str | None = None) -> list[VM]:
    """The bootcamp VMs (those with the aisb-day label), sorted by name."""
    label_filter = f"labels.{DAY_LABEL}={day}" if day else f"labels.{DAY_LABEL}:*"
    instances = json.loads(gcloud("compute", "instances", "list",
                                  f"--filter={label_filter}", "--format=json"))
    vms = []
    for inst in instances:
        access = inst["networkInterfaces"][0].get("accessConfigs") or [{}]
        vms.append(VM(
            name=inst["name"],
            zone=inst["zone"].rsplit("/", 1)[-1],
            day=inst["labels"][DAY_LABEL],
            status=inst["status"],
            ip=access[0].get("natIP", "-"),
            machine_type=inst["machineType"].rsplit("/", 1)[-1],
        ))
    return sorted(vms, key=lambda vm: vm.name)


def find_vm(name: str) -> VM:
    for vm in list_vms():
        if vm.name == name:
            return vm
    sys.exit(f"No bootcamp VM named {name!r}. `status` lists them.")


def guest_attributes(vm: VM) -> dict[str, str]:
    """The aisb/* guest attributes gcp_vm_setup.sh has published, by name.

    `status` is one of "installing: <step>", "ready" or "failed: <step>";
    `workspace`, on branches that ship AISB Workspace, "installed" or "failed".
    """
    result = subprocess.run(
        ["gcloud", "compute", "instances", "get-guest-attributes", vm.name,
         f"--zone={vm.zone}", "--query-path=aisb/", "--format=value(key,value)"],
        capture_output=True, text=True, check=False,
    )
    # Until the VM writes an attribute, the query fails with "not found".
    if result.returncode != 0:
        return {}
    return dict(line.split("\t", 1) for line in result.stdout.splitlines() if "\t" in line)


def setup_details(vm: VM) -> dict[str, str]:
    """The VM's guest attributes, with `status` always set.

    A VM that is not running has its GCE state as status (e.g. "stopped"), and
    one whose setup has not reported anything yet has "booting".
    """
    if vm.status != "RUNNING":
        return {"status": vm.status.lower()}
    details = guest_attributes(vm)
    details.setdefault("status", "booting")
    return details


def setup_statuses(vms: list[VM]) -> dict[str, str]:
    """The setup status of many VMs at once (one API call each, run in parallel)."""
    return {name: details["status"] for name, details in all_setup_details(vms).items()}


def all_setup_details(vms: list[VM]) -> dict[str, dict[str, str]]:
    """setup_details for many VMs at once (one API call each, run in parallel)."""
    with ThreadPoolExecutor(max_workers=16) as pool:
        return dict(zip((vm.name for vm in vms), pool.map(setup_details, vms)))


# Statuses of a VM that is still on its way to `ready`. Anything else (ready,
# failed, or a GCE state such as stopped, suspended, or terminated) is final.
UNFINISHED = {"provisioning", "staging", "repairing", "booting", "installing"}


def is_finished(status: str) -> bool:
    return status.split(":")[0] not in UNFINISHED


# ─────────────────────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────────────────────

def confirm(question: str, assume_yes: bool) -> None:
    if assume_yes:
        return
    if input(f"{question} [y/N] ").strip().lower() not in ("y", "yes"):
        sys.exit("Aborted.")


def read_public_key(private_key: str) -> str:
    """The public half of the shared participant key."""
    path = Path(private_key).expanduser()
    # An agent may only be given the public key (setup guide §0.4).
    if path.suffix == ".pub":
        return path.read_text().strip()
    pub = path.with_name(path.name + ".pub")
    if pub.exists():
        return pub.read_text().strip()
    result = subprocess.run(["ssh-keygen", "-y", "-f", str(path)],
                            capture_output=True, text=True, check=False)
    if result.returncode != 0:
        sys.exit(f"Cannot read SSH key {path}: {result.stderr.strip()}")
    return result.stdout.strip()


def read_git_key(path: str) -> str:
    """The private key participants push with (a GitHub deploy key)."""
    key_file = Path(path).expanduser()
    if not key_file.is_file():
        sys.exit(f"--git-private-key: no such file {key_file}")
    return key_file.read_text()


def find_openrouter_key(explicit: str | None) -> str:
    """--openrouter-key, else $OPENROUTER_API_KEY, else the repo-root .env."""
    key = openrouter_key_if_any(explicit)
    if key:
        return key
    sys.exit("Day 2 needs an OpenRouter key: pass --openrouter-key, set "
             "OPENROUTER_API_KEY, or add it to the repo-root .env.")


def openrouter_key_if_any(explicit: str | None) -> str | None:
    """--openrouter-key, else $OPENROUTER_API_KEY, else the repo-root .env; None if none."""
    if explicit:
        return explicit
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            key, _, value = line.strip().removeprefix("export ").partition("=")
            if key.strip() != "OPENROUTER_API_KEY":
                continue
            value = value.strip()
            if value[:1] in ("'", '"'):
                value = value[1:].split(value[0], 1)[0]  # quoted: inside the quotes
            else:
                value = value.split(" #", 1)[0].strip()  # unquoted: drop a comment
            if value:
                return value
    return None


def ensure_network(ssh_source_ranges: str | None) -> None:
    """Create the bootcamp network and its SSH firewall rule if missing.

    The network has no rule allowing traffic between VMs, so pairs cannot reach
    each other's VMs except over SSH from the internet like anyone else.
    """
    if not gcloud_succeeds("compute", "networks", "describe", NETWORK):
        print(f"Creating network {NETWORK}...")
        gcloud("compute", "networks", "create", NETWORK, "--subnet-mode=auto")
    if not gcloud_succeeds("compute", "firewall-rules", "describe", FIREWALL_RULE):
        print(f"Creating firewall rule {FIREWALL_RULE} (SSH only)...")
        gcloud("compute", "firewall-rules", "create", FIREWALL_RULE,
               f"--network={NETWORK}", "--allow=tcp:22", f"--target-tags={NETWORK_TAG}",
               f"--source-ranges={ssh_source_ranges or '0.0.0.0/0'}")
    elif ssh_source_ranges:
        gcloud("compute", "firewall-rules", "update", FIREWALL_RULE,
               f"--source-ranges={ssh_source_ranges}")


def zones_offering(machine_type: str, region: str) -> list[str]:
    """The zones in a region that offer a machine type, sorted."""
    output = gcloud("compute", "machine-types", "list",
                    f"--filter=name={machine_type} AND zone~^{region}-", "--format=value(zone)")
    return sorted(set(output.split()))


def next_vm_names(day: str, count: int) -> list[str]:
    """Continue the day's numbering: with -01..-10 running, the next is -11."""
    taken = [int(m.group(1)) for vm in list_vms(day)
             if (m := re.fullmatch(rf"aisb-day{day}-(\d+)", vm.name))]
    start = max(taken, default=0) + 1
    return [f"aisb-day{day}-{n:02d}" for n in range(start, start + count)]


def create_vms(names: list[str], day: str, zones: list[str], machine_type: str,
               public_key: str, branch: str, openrouter_key: str | None,
               git_private_key: str | None, workspace: dict[str, str],
               failure_hint: str = "") -> None:
    """Create VMs, each of which then sets itself up at boot.

    The zones are tried in order: whichever VMs a zone has no capacity for move
    on to the next zone. Any other error stops here.

    `workspace` holds the optional aisb-workspace-* settings (see
    gcp_vm_setup.sh), passed to the VMs as they are.
    """
    config = DAYS[day]
    with tempfile.TemporaryDirectory() as tmp:
        # Settings travel as metadata files, so the keys never appear on a
        # command line (where `ps` or shell history could show them).
        values = {"aisb-day": day, "aisb-branch": branch, "aisb-ssh-public-key": public_key,
                  "aisb-ssh-user": config.ssh_user, **workspace}
        if openrouter_key:
            values["aisb-openrouter-key"] = openrouter_key
        if git_private_key:
            values["aisb-git-private-key"] = git_private_key
        files = {"startup-script": str(VM_SETUP_SCRIPT)}
        for key, value in values.items():
            path = Path(tmp) / key
            path.write_text(value)
            files[key] = str(path)

        args = [
            "compute", "instances", "create",
            f"--machine-type={machine_type}",
            f"--image-family={config.image_family}", "--image-project=ubuntu-os-cloud",
            f"--boot-disk-size={config.disk_gb}GB", "--boot-disk-type=pd-balanced",
            f"--network={NETWORK}", f"--tags={NETWORK_TAG}", f"--labels={DAY_LABEL}={day}",
            # Participants get root on these VMs, so the VMs must hold no GCP
            # credentials at all: with the default service account, root could
            # act on the project.
            "--no-service-account", "--no-scopes",
            # Lets gcp_vm_setup.sh publish its progress for `status`.
            "--metadata=enable-guest-attributes=TRUE",
            f"--max-run-duration={MAX_RUN_DURATION}", "--instance-termination-action=DELETE",
            "--metadata-from-file=" + ",".join(f"{k}={v}" for k, v in files.items()),
        ]

        remaining = list(names)
        for zone in zones:
            print(f"Creating {len(remaining)} VM(s) in {zone}...")
            result = subprocess.run(["gcloud", *args, *remaining, f"--zone={zone}", "--quiet"],
                                    capture_output=True, text=True, check=False)
            print(result.stdout, end="")
            if result.returncode == 0:
                return
            if not any(error in result.stderr for error in STOCKOUT_ERRORS):
                sys.exit(f"{result.stderr.strip()}\n\ngcloud compute instances create failed. "
                         f"{failure_hint}".rstrip())
            # gcloud creates each VM separately, so some may exist already.
            created = {vm.name for vm in list_vms(day)}
            remaining = [name for name in remaining if name not in created]
            if not remaining:
                return
            print(f"  {zone} is out of capacity for {machine_type}.")
        sys.exit(f"No capacity left in {', '.join(zones)} for {len(remaining)} VM(s): "
                 f"{', '.join(remaining)}. Retry later or pass other zones with --zone. "
                 f"{failure_hint}".rstrip())


def wait_for_setup(names: list[str]) -> None:
    """Poll the VMs until every one is ready or failed, printing progress."""
    deadline = time.monotonic() + SETUP_TIMEOUT_SECONDS
    print(f"\nWaiting for {len(names)} VM(s) to finish setup "
          "(Ctrl-C stops waiting; setup carries on).")
    try:
        while True:
            vms = [vm for vm in list_vms() if vm.name in names]
            statuses = setup_statuses(vms)
            counts: dict[str, int] = {}
            for status in statuses.values():
                state = status.split(":")[0]
                counts[state] = counts.get(state, 0) + 1
            summary = ", ".join(f"{n} {state}" for state, n in sorted(counts.items()))
            print(f"  {time.strftime('%H:%M:%S')}  {summary}")
            if all(is_finished(s) for s in statuses.values()):
                return
            if time.monotonic() > deadline:
                print("  Timed out waiting; `status` shows where each VM got to.")
                return
            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        print("\n  Stopped waiting. `status --wait` resumes.")


def print_status(vms: list[VM], ssh_key: str | None) -> None:
    """A table of VMs, then the SSH line to hand each pair.

    The WORKSPACE column appears once a VM has installed AISB Workspace or
    tried to, which only VMs on a branch that ships it do.
    """
    details = all_setup_details(vms)
    statuses = {name: vm_details["status"] for name, vm_details in details.items()}
    workspace = {name: vm_details.get("workspace", "-") for name, vm_details in details.items()}
    show_workspace = any(value != "-" for value in workspace.values())
    print(f"\n{'NAME':<16} {'ZONE':<16} {'IP':<16} "
          + (f"{'WORKSPACE':<10} " if show_workspace else "") + "SETUP")
    for vm in vms:
        print(f"{vm.name:<16} {vm.zone:<16} {vm.ip:<16} "
              + (f"{workspace[vm.name]:<10} " if show_workspace else "") + statuses[vm.name])

    failed = [vm.name for vm in vms if statuses[vm.name].startswith("failed")]
    if failed:
        print(f"\nFailed: {', '.join(failed)}. See `logs NAME`, then `replace NAME`.")
    no_workspace = [vm.name for vm in vms if workspace[vm.name] == "failed"]
    if no_workspace:
        print(f"\nAISB Workspace was not installed on {', '.join(no_workspace)}; the labs still "
              "run in VS Code. See `logs NAME` for why. To retry on a VM, run "
              "`bash ~/aisb/aisb_utils/install_workspace.sh` there as the login user.")

    key = ssh_key or "<path to aisb_key>"
    ready = [vm for vm in vms if statuses[vm.name] == "ready"]
    if ready:
        print("\nSSH lines to hand out (participants put the IP in a copy of the "
              "Day 0 SSH config entry, with `Port 22` and the user shown here):")
        # Only days this script still supports; `delete --all` removes others.
        for vm in (vm for vm in ready if vm.day in DAYS):
            print(f"  {vm.name}: ssh -i {key} {DAYS[vm.day].ssh_user}@{vm.ip}")


# ─────────────────────────────────────────────────────────────────────────────
# Commands
# ─────────────────────────────────────────────────────────────────────────────

def cmd_create(args: argparse.Namespace) -> None:
    if args.branch == INSTRUCTOR_BRANCH:
        sys.exit(f"--branch {INSTRUCTOR_BRANCH} holds the instructor tooling, not the current "
                 "exercises. VMs clone main by default; use --branch only to try a content "
                 "branch before it is merged.")
    config = DAYS[args.day]
    machine_type = args.machine_type or config.machine_type
    public_key = read_public_key(args.ssh_key)
    openrouter_key = find_openrouter_key(args.openrouter_key) if args.day == "2" else None
    git_private_key = read_git_key(args.git_private_key) if args.git_private_key else None
    workspace = {}
    if args.workspace_wheel:
        if not args.workspace_wheel.startswith("https://"):
            sys.exit("--workspace-wheel takes an https URL the VMs can download without "
                     "signing in, not a local path.")
        workspace["aisb-workspace-wheel"] = args.workspace_wheel
    if args.workspace_ref:
        workspace["aisb-workspace-ref"] = args.workspace_ref
    if args.count < 1:
        sys.exit("--count must be at least 1.")
    names = next_vm_names(args.day, args.count)

    zones = args.zone.split(",") if args.zone else DEFAULT_ZONES
    print(f"Day {args.day}: {len(names)} x {machine_type} in {zones[0]}, branch {args.branch}")
    if len(zones) > 1:
        print(f"  If {zones[0]} runs out of capacity: {', '.join(zones[1:])}")
    print(f"  {names[0]} .. {names[-1]}")
    print(f"  Each VM deletes itself after {MAX_RUN_DURATION} of running, if not deleted first.")
    if not git_private_key:
        print("  No --git-private-key: participants can pull but not push their answers.")
    confirm("Create these VMs? They are billed until deleted.", args.yes)

    ensure_network(args.ssh_source_ranges)
    create_vms(names, args.day, zones, machine_type, public_key, args.branch,
               openrouter_key, git_private_key, workspace)
    if args.no_wait:
        print("\nCreated. `status --wait` follows the setup.")
        return
    wait_for_setup(names)
    print_status([vm for vm in list_vms(args.day) if vm.name in names], args.ssh_key)


def cmd_status(args: argparse.Namespace) -> None:
    vms = list_vms(args.day)
    if not vms:
        print("No bootcamp VMs." if not args.day else f"No Day {args.day} VMs.")
        return
    if args.wait:
        wait_for_setup([vm.name for vm in vms])
    print_status(vms, args.ssh_key)


def cmd_logs(args: argparse.Namespace) -> None:
    """The setup log from the VM's serial console, which works without SSH."""
    vm = find_vm(args.name)
    output = gcloud("compute", "instances", "get-serial-port-output", vm.name, f"--zone={vm.zone}")
    lines = [line for line in output.splitlines() if "startup-script" in line]
    print("\n".join(lines[-args.lines:]) or "No setup output yet.")
    print("\n(Full log on the VM: /var/log/aisb-setup.log)")


def cmd_replace(args: argparse.Namespace) -> None:
    """Replace a broken VM with a fresh one that has the same settings.

    The new VM is created and set up first, and the old one is deleted only once
    the new one is ready, so a stockout, a quota error, or a failed setup
    never leaves the pair without a VM. The settings are read back from the old
    VM, so no flags are needed. The new VM takes the day's next number and a new
    IP, which the pair puts in their SSH config.
    """
    old = find_vm(args.name)
    if old.day not in DAYS:
        sys.exit(f"{old.name} is a Day {old.day} VM, which this script no longer supports; "
                 f"delete it with `delete --all`.")
    inst = json.loads(gcloud("compute", "instances", "describe", old.name,
                             f"--zone={old.zone}", "--format=json"))
    meta = {item["key"]: item["value"] for item in inst["metadata"].get("items", [])}
    if "aisb-ssh-public-key" not in meta:
        sys.exit(f"{old.name} was not created by this script; delete it and use `create`.")
    # Default: the old VM's zone, then the other zones in its region (they
    # share its quota) that offer its machine type.
    region = old.zone.rsplit("-", 1)[0]
    zones = (args.zone.split(",") if args.zone else
             [old.zone] + [z for z in zones_offering(old.machine_type, region) if z != old.zone])
    new_name = next_vm_names(old.day, 1)[0]
    branch = meta.get("aisb-branch", DEFAULT_BRANCH)
    if branch == INSTRUCTOR_BRANCH:
        print(f"{old.name} was created with --branch {INSTRUCTOR_BRANCH}, which holds the "
              f"instructor tooling; {new_name} clones {DEFAULT_BRANCH} instead.")
        branch = DEFAULT_BRANCH

    confirm(f"Create {new_name} in {zones[0]} to replace {old.name} ({old.ip}), "
            f"then delete {old.name} once {new_name} is ready?", args.yes)
    create_vms([new_name], old.day, zones, old.machine_type, meta["aisb-ssh-public-key"],
               branch, meta.get("aisb-openrouter-key"),
               meta.get("aisb-git-private-key"),
               {key: value for key, value in meta.items() if key.startswith("aisb-workspace-")},
               failure_hint=f"{old.name} is untouched. If quota is the limit, "
                            f"`delete {old.name}` first, then `create --count 1`.")
    wait_for_setup([new_name])

    new = [vm for vm in list_vms() if vm.name == new_name]
    if new and setup_details(new[0])["status"] == "ready":
        gcloud("compute", "instances", "delete", old.name, f"--zone={old.zone}", show_output=True)
        print(f"Deleted {old.name}.")
    else:
        print(f"{new_name} is not ready, so {old.name} was kept. Check `logs {new_name}`; "
              f"delete whichever VM you do not need.")
    print_status(new, None)


def cmd_test(args: argparse.Namespace) -> None:
    """Run every Day 2 reference solution on one VM, end to end.

    Uses the same check as aisb_utils/test_solutions.py: it fills in each
    solution, runs the section, and deletes the filled-in answers file whether
    or not it passed, because participants can read the VM. Expect the best
    part of an hour; it makes real OpenRouter calls.
    """
    vm = find_vm(args.name)
    if vm.day != "2":
        sys.exit("`test` runs the Day 2 reference solutions, so it needs a Day 2 VM.")
    remote = (
        "cd ~/aisb || exit 1\n"
        # test_solutions.py deletes each answers file itself, but a killed run
        # (Ctrl-C, or a dropped connection, which `ssh -t` turns into SIGHUP)
        # could leave one behind, holding every solution, on a VM participants
        # use. This shell removes them however the run ends. Only the generated
        # section*_answers.py: participants keep their work in day2_answers.py.
        "trap 'rm -f 2.*/section*_answers.py' EXIT\n"
        "trap 'exit 130' HUP INT TERM\n"
        f".venv-day2/bin/pip install -q {TEST_TOOLING} || exit 1\n"
        f".venv-day2/bin/python aisb_utils/test_solutions.py --day 2 --timeout {TEST_SECTION_TIMEOUT}\n"
        # An explicit exit keeps bash from replacing itself with Python (and
        # dropping the traps) when Python is the last command.
        "exit $?\n"
    )
    cmd = ["ssh", "-t", *SSH_OPTIONS, "-i", str(Path(args.ssh_key).expanduser()),
           f"{DAYS[vm.day].ssh_user}@{vm.ip}", remote]
    sys.exit(subprocess.run(cmd, check=False).returncode)


def cmd_delete(args: argparse.Namespace) -> None:
    if args.all:
        vms = list_vms()
    elif args.day:
        vms = list_vms(args.day)
    elif args.names:
        vms = [find_vm(name) for name in args.names]
    else:
        sys.exit("Say what to delete: VM names, --day N, or --all.")

    if vms:
        print("\n".join(f"  {vm.name} ({vm.ip})" for vm in vms))
        confirm(f"Delete these {len(vms)} VM(s)?", args.yes)
        for zone in sorted({vm.zone for vm in vms}):
            names = [vm.name for vm in vms if vm.zone == zone]
            gcloud("compute", "instances", "delete", *names, f"--zone={zone}", show_output=True)
    else:
        print("No matching VMs.")

    if args.all:
        # The network and rule cost nothing, but --all means nothing is left.
        if gcloud_succeeds("compute", "firewall-rules", "describe", FIREWALL_RULE):
            gcloud("compute", "firewall-rules", "delete", FIREWALL_RULE)
        if gcloud_succeeds("compute", "networks", "describe", NETWORK):
            gcloud("compute", "networks", "delete", NETWORK)
        print("Deleted the network and firewall rule.")


# ─────────────────────────────────────────────────────────────────────────────
# Command line
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Provision and manage the bootcamp's GCP VMs (Day 2).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Run `deploy_gcp.py COMMAND --help` for each command's options.",
    )
    parser.add_argument("--project", help="GCP project ID (default: gcloud's configured project)")
    commands = parser.add_subparsers(dest="command", required=True)

    create = commands.add_parser("create", help="create VMs for a day and wait for setup")
    create.add_argument("--day", required=True, choices=sorted(DAYS))
    create.add_argument("--count", type=int, required=True, help="number of VMs (one per pair)")
    create.add_argument("--ssh-key", required=True,
                        help="shared participant private key; its .pub goes on the VMs")
    create.add_argument("--openrouter-key",
                        help="Day 2 only (default: $OPENROUTER_API_KEY or the repo-root .env)")
    create.add_argument("--git-private-key",
                        help="GitHub deploy key installed on each VM so participants can push "
                             "their answers, as with deploy_runpod.py (default: read-only clone)")
    create.add_argument("--branch", default=DEFAULT_BRANCH,
                        help="repo branch to clone (default: main); a content branch to try "
                             f"before it is merged, never {INSTRUCTOR_BRANCH}")
    create.add_argument("--workspace-wheel", default=os.environ.get("AISB_WORKSPACE_WHEEL"),
                        help="https URL of an AISB Workspace wheel to install on each VM. "
                             "Only branches that ship aisb_utils/install_workspace.sh "
                             "install Workspace (default: build the aisb-workspace "
                             "repository on the VM, which needs a git key that can read it; "
                             "or $AISB_WORKSPACE_WHEEL)")
    create.add_argument("--workspace-ref", default=os.environ.get("AISB_WORKSPACE_REF"),
                        help="branch or tag of the aisb-workspace repository to build when "
                             "no wheel is given (default: main, or $AISB_WORKSPACE_REF)")
    create.add_argument("--zone",
                        help="zones to try in order, comma-separated (default: "
                             f"{','.join(DEFAULT_ZONES)}, near SF; for London: "
                             "europe-west2-b,europe-west2-a)")
    create.add_argument("--machine-type", help="override the day's default machine type")
    create.add_argument("--ssh-source-ranges",
                        help="comma-separated CIDRs allowed to SSH in, e.g. the venue's "
                             "(default: anywhere, key-only)")
    create.add_argument("--no-wait", action="store_true", help="return once the VMs exist")
    create.add_argument("--yes", "-y", action="store_true", help="skip the confirmation")
    create.set_defaults(func=cmd_create)

    status = commands.add_parser("status", help="list VMs, their setup progress, and SSH lines")
    status.add_argument("--day", choices=sorted(DAYS))
    status.add_argument("--ssh-key", help="key path to show in the SSH lines")
    status.add_argument("--wait", action="store_true", help="wait until setup finishes first")
    status.set_defaults(func=cmd_status)

    logs = commands.add_parser("logs", help="show a VM's setup log (no SSH needed)")
    logs.add_argument("name")
    logs.add_argument("--lines", type=int, default=60, help="how many lines (default: 60)")
    logs.set_defaults(func=cmd_logs)

    replace = commands.add_parser("replace", help="swap a broken VM for a fresh one, same settings")
    replace.add_argument("name")
    replace.add_argument("--zone", help="zones to try in order, comma-separated (default: the "
                                        "old VM's zone, then the others in its region that "
                                        "offer its machine type)")
    replace.add_argument("--yes", "-y", action="store_true", help="skip the confirmation")
    replace.set_defaults(func=cmd_replace)

    test = commands.add_parser("test", help="run the Day 2 reference solutions on a VM")
    test.add_argument("name")
    test.add_argument("--ssh-key", required=True, help="shared participant private key")
    test.set_defaults(func=cmd_test)

    delete = commands.add_parser("delete", help="delete VMs (by name, by day, or all)")
    delete.add_argument("names", nargs="*", help="VM names")
    delete.add_argument("--day", choices=sorted(DAYS), help="every VM of this day")
    delete.add_argument("--all", action="store_true",
                        help="every bootcamp VM, plus the network and firewall rule")
    delete.add_argument("--yes", "-y", action="store_true", help="skip the confirmation")
    delete.set_defaults(func=cmd_delete)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if shutil.which("gcloud") is None:
        sys.exit("gcloud not found. Install the Google Cloud CLI: "
                 "https://cloud.google.com/sdk/docs/install")
    project = args.project or gcloud("config", "get-value", "project").strip()
    if not project:
        sys.exit("No GCP project: pass --project or run `gcloud config set project PROJECT_ID`.")
    # Every gcloud call below inherits the project from the environment.
    os.environ["CLOUDSDK_CORE_PROJECT"] = project
    args.func(args)


if __name__ == "__main__":
    main()
