#!/usr/bin/env python3
"""Collect what AISB Workspace records on the lab machines, and report it to instructors.

Workspace writes an event log on every machine it runs on
(`~/.local/state/aisb-workspace/events.jsonl`; the events are listed in the
Workspace repository's docs/TELEMETRY.md). This script copies the logs over
SSH, the way the deploy scripts reach the machines, and turns them into two
HTML pages:

- the **daily report** (`report-<date>.html`): for each exercise, how long it
  took, how many finished it, the tests that failed most and why, errors,
  solutions and hints used, and what participants asked the assistant; then a
  table of seats and the problems seen (Python failures, assistant errors,
  Workspace's own errors);
- the **live board** (`live.html`): one row per seat, with its exercise, how long
  it has been on it compared with everyone else, its last test, and flags for
  pairs that look stuck. It reloads itself every minute.

A "seat" is one Workspace user: a machine, a system user and a repository
(pairs sharing an account each have their own checkout).

Usage:

    # Copy the logs from the Day 2 GCP VMs (or --runpod, or --host root@1.2.3.4:22, or --host local)
    python instructor_setup/telemetry.py collect --gcp --ssh-key ~/.ssh/aisb_key

    # The daily report from what was collected (today, or --date 2026-12-14, or --all)
    python instructor_setup/telemetry.py report

    # Collect every 3 minutes and keep the live board and today's report up to date
    python instructor_setup/telemetry.py live --gcp --ssh-key ~/.ssh/aisb_key

Everything is kept in `~/aisb-telemetry/` (`--data` to change it), outside the
repository: the logs hold participants' prompts to the assistant.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shlex
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

DEFAULT_DATA = Path.home() / "aisb-telemetry"
# Where Workspace's logs are on a lab machine: root's, and every other user's.
REMOTE_LOGS = [
    "/root/.local/state/aisb-workspace/events*.jsonl",
    "/home/*/.local/state/aisb-workspace/events*.jsonl",
]
SSH_TIMEOUT_SECONDS = 120

# Events that show someone working on an exercise.
ACTIVITY = {
    "cell_edited",
    "cell_run",
    "assistant_prompt",
    "solution_viewed",
    "solution_applied",
    "cell_reset",
    "hint_opened",
}
# A pause longer than this is not counted as time on the exercise (a break, a lecture, lunch).
ACTIVE_GAP = timedelta(minutes=5)
# A run counts as work for as long as it took, up to this (a longer one was likely left running).
LONGEST_RUN = timedelta(minutes=60)

# The live board's flags.
STUCK_FAILURES = 3  # the same test failing this many times in a row…
STUCK_FOR = timedelta(minutes=15)  # …over at least this long
SLOW_FACTOR = 2  # on an exercise this many times longer than the cohort's median…
SLOW_MINIMUM = timedelta(minutes=20)  # …and at least this long
SLOW_COHORT = 3  # with a median from at least this many seats
IDLE_AFTER = timedelta(minutes=30)
# Events dated outside these years are skipped as malformed.
EARLIEST_YEAR, LATEST_YEAR = 2000, 2999
RECENT_PROBLEM = timedelta(minutes=15)
LIVE_REFRESH_SECONDS = 60


# ─────────────────────────────────────────────────────────────────────────────
# Machines
# ─────────────────────────────────────────────────────────────────────────────

SSH_OPTIONS = [
    # Throwaway machines whose addresses get recycled: do not pin their host keys.
    "-o",
    "StrictHostKeyChecking=no",
    "-o",
    "UserKnownHostsFile=/dev/null",
    "-o",
    "LogLevel=ERROR",
    "-o",
    "ConnectTimeout=15",
    "-o",
    "BatchMode=yes",
]


@dataclass(frozen=True)
class Machine:
    """A lab machine, by the name its deploy script gave it, and how to run a command there."""

    name: str
    # The ssh command up to the remote command; empty for this computer (`--host local`).
    ssh: tuple[str, ...]
    # Where it is (`34.1.2.3`, or `ip:port` for a pod), shown next to its name. Only for
    # display: addresses are reused and change when a VM restarts, so the name is what
    # identifies the machine and its logs.
    address: str = ""


def machines_from(args: argparse.Namespace) -> list[Machine]:
    """The machines named on the command line: the GCP VMs, the RunPod pods, and each --host."""
    key = ["-i", str(Path(args.ssh_key).expanduser()), "-o", "IdentitiesOnly=yes"] if args.ssh_key else []
    machines: list[Machine] = []
    if args.gcp:
        import deploy_gcp  # the Day 2 VMs; needs gcloud

        for vm in deploy_gcp.list_vms():
            if vm.status == "RUNNING" and vm.ip != "-":
                user = deploy_gcp.DAYS[vm.day].ssh_user if vm.day in deploy_gcp.DAYS else "root"
                machines.append(Machine(vm.name, ("ssh", *SSH_OPTIONS, *key, f"{user}@{vm.ip}"), vm.ip))
    if args.runpod:
        import deploy_runpod  # the RunPod pods; needs RUNPOD_API_KEY

        for pod in deploy_runpod.list_pods():
            endpoint = deploy_runpod.pod_ssh_endpoint(pod)
            # Only the bootcamp's pods, as every deploy_runpod command does: the account may hold others.
            if endpoint and pod["name"].startswith(deploy_runpod.POD_NAME_PREFIX):
                ip, port = endpoint
                machines.append(
                    Machine(
                        pod["name"],
                        ("ssh", *SSH_OPTIONS, *key, "-p", str(port), f"root@{ip}"),
                        f"{ip}:{port}",
                    )
                )
    for host in args.host or []:
        machines.append(host_machine(host, key))
    if not machines:
        sys.exit("No machines: pass --gcp, --runpod or --host (see --help).")
    return machines


def host_machine(host: str, key: list[str]) -> Machine:
    """`local`, `user@host`, `user@host:port`, or a Host from ~/.ssh/config.

    The machine is named by its host, plus the port if given (`1.2.3.4-2222`): pods can share
    one IP address and differ only by port, and the name is also the folder its logs go to.
    """
    if host == "local":
        return Machine("local", ())
    destination, _, port = host.rpartition(":") if re.search(r":\d+$", host) else (host, "", "")
    port_option = ["-p", port] if port else []
    address = destination.split("@")[-1]
    name = address + (f"-{port}" if port else "")
    address += f":{port}" if port else ""
    return Machine(name, ("ssh", *SSH_OPTIONS, *key, *port_option, destination), address)


# ─────────────────────────────────────────────────────────────────────────────
# Collecting
# ─────────────────────────────────────────────────────────────────────────────

# Runs on the lab machine (any Python 3). For each log it prints a header line,
# then the log's bytes from where the last collection stopped. Logs are known by
# inode, so a log Workspace renamed when it grew full is not fetched again, and
# only whole lines are sent: one being written comes next time.
#
# An inode alone does not tell two logs apart: a deleted log's inode is reused,
# and a new machine can take an old one's name (and so its folder here). So each
# log also has a fingerprint, a hash of its first line (the first event, timed to
# the millisecond; at most 4 KiB of it), and a log whose fingerprint is not the
# one stored is read from its start.
REMOTE_PROGRAM = r"""
import glob, hashlib, json, os, sys
patterns, known = json.loads(sys.argv[1])
out = sys.stdout.buffer
for path in sorted({p for pattern in patterns for p in glob.glob(pattern)}):
    try:
        info = os.stat(path)
        with open(path, "rb") as log:
            first = log.readline(4096)
            complete = first.endswith(b"\n") or len(first) == 4096
            fingerprint = hashlib.sha256(first).hexdigest()[:16] if complete else ""
            seen = known.get(str(info.st_ino), {})
            start = seen.get("offset", 0) if seen.get("fingerprint") == fingerprint else 0
            if start > info.st_size:
                start = 0
            log.seek(start)
            data = log.read(info.st_size - start)
    except OSError:
        continue
    data = data[: data.rfind(b"\n") + 1]
    header = {
        "path": path, "inode": str(info.st_ino), "fingerprint": fingerprint,
        "start": start, "length": len(data),
    }
    out.write((json.dumps(header) + "\n").encode())
    out.write(data)
"""


def collect(machines: list[Machine], data: Path, patterns: list[str] = REMOTE_LOGS) -> dict[str, str | None]:
    """Copy what is new in every machine's logs; returns each machine's error, or None."""
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = pool.map(lambda machine: collect_machine(machine, data, patterns), machines)
        errors = dict(zip([machine.name for machine in machines], results, strict=True))
    addresses = {machine.name: machine.address for machine in machines}
    status_file = data / "status.json"
    status = _read_json(status_file, {})
    now = datetime.now(timezone.utc).isoformat()
    for name, error in errors.items():
        previous = status.get(name, {})
        status[name] = {
            "address": addresses[name],
            "ok": error is None,
            "at": now,
            "error": error,
            "last_ok": now if error is None else previous.get("last_ok"),
        }
    _write_json(status_file, status)
    return errors


def collect_machine(machine: Machine, data: Path, patterns: list[str]) -> str | None:
    """Fetch one machine's new log lines into `data/<machine>/<inode>.jsonl`; the error, or None."""
    folder = data / _safe_name(machine.name)
    folder.mkdir(parents=True, exist_ok=True)
    offsets_file = folder / "offsets.json"
    # Where the last collection stopped in each log, by inode: {"offset": …, "fingerprint": …}.
    offsets: dict[str, dict[str, Any]] = {
        inode: seen for inode, seen in _read_json(offsets_file, {}).items() if isinstance(seen, dict)
    }
    command = "python3 - " + shlex.quote(json.dumps([patterns, offsets]))
    argv = [*machine.ssh, command] if machine.ssh else ["sh", "-c", command]
    try:
        done = subprocess.run(
            argv, input=REMOTE_PROGRAM.encode(), capture_output=True, timeout=SSH_TIMEOUT_SECONDS
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return str(error)
    if done.returncode != 0:
        return done.stderr.decode(errors="replace").strip()[-300:] or f"exit status {done.returncode}"
    try:
        transfers = parse_transfer(done.stdout)
    except ValueError as error:  # a login script that prints, say: this machine's problem only
        return f"unexpected output: {error}"[:300]
    for header, chunk in transfers:
        target = folder / f"{header['inode']}.jsonl"
        if header["start"] == 0 and target.exists() and target.stat().st_size:
            # The log is new to us, or was replaced: keep what we had (reading drops repeated lines).
            target.rename(folder / f"{header['inode']}-{int(time.time())}.jsonl")
        with open(target, "ab") as local:
            local.write(chunk)
        offsets[header["inode"]] = {
            "offset": header["start"] + header["length"],
            "fingerprint": header["fingerprint"],
        }
    _write_json(offsets_file, offsets)
    return None


def parse_transfer(stream: bytes) -> list[tuple[dict[str, Any], bytes]]:
    """Split what REMOTE_PROGRAM printed into (header, bytes) pairs.

    The participants are root on their machines, so what one sends is checked like
    their log lines are: the inode names a file here and must be a number, and the
    lengths must fit. ValueError if the output is not what REMOTE_PROGRAM prints.
    """
    transfers = []
    position = 0
    while position < len(stream):
        end = stream.find(b"\n", position)
        line = stream[position:end]
        header = json.loads(line) if end >= 0 else None  # json.loads raises ValueError
        start = end + 1
        if not _valid_header(header, len(stream) - start):
            raise ValueError(f"not a log header: {line[:80]!r}")
        transfers.append((header, stream[start : start + header["length"]]))
        position = start + header["length"]
    return transfers


def _valid_header(header: Any, remaining: int) -> bool:
    """Whether `header` is one REMOTE_PROGRAM prints, with at most `remaining` bytes after it."""

    def count(value: Any) -> bool:
        return type(value) is int and value >= 0  # not a bool, which is an int too

    return (
        isinstance(header, dict)
        and isinstance(header.get("inode"), str)
        and re.fullmatch(r"[0-9]+", header["inode"]) is not None
        and isinstance(header.get("fingerprint"), str)
        and re.fullmatch(r"[0-9a-f]{0,64}", header["fingerprint"]) is not None
        and count(header.get("start"))
        and count(header.get("length"))
        and header["length"] <= remaining
    )


# ─────────────────────────────────────────────────────────────────────────────
# Reading
# ─────────────────────────────────────────────────────────────────────────────


def load_events(data: Path) -> list[dict[str, Any]]:
    """Every event collected, oldest first, with `machine` (where it came from) and `time` (a datetime).

    The logs are written by participants' machines: lines that are not well-formed events are skipped.
    """
    # A machine's folder can hold older copies of the same log, so a line it already
    # gave is dropped; but two machines can log the very same line (one user and
    # repository, the same millisecond, on machines built from one image), so lines
    # are only compared within a machine.
    seen: set[tuple[str, bytes]] = set()
    events = []
    for log in sorted(data.glob("*/*.jsonl")):
        for line in log.read_bytes().splitlines():
            if (log.parent.name, line) in seen:
                continue
            seen.add((log.parent.name, line))
            if event := parse_event(line):
                event["machine"] = log.parent.name
                events.append(event)
    return sorted(events, key=lambda event: event["time"])


def parse_event(line: bytes) -> dict[str, Any] | None:
    """The event on a log line, with `time` added; None if the line is not a well-formed event.

    Only the fields the analysis relies on are checked, so that one bad line cannot stop
    the report: `ts` a time with a time zone, and the types of the fields below.
    """
    try:
        event = json.loads(line)
        ts = event["ts"]
        # A trailing Z means UTC (Python before 3.11 does not read it).
        event["time"] = datetime.fromisoformat(ts[:-1] + "+00:00" if ts.endswith("Z") else ts)
    except (ValueError, KeyError, TypeError, AttributeError):  # not JSON, not an object, no time
        return None

    def number_or_none(value: object) -> bool:
        return value is None or (isinstance(value, (int, float)) and value >= 0)

    tests = event.get("tests") or []
    well_formed = (
        event["time"].tzinfo is not None  # naive and aware times cannot be sorted together
        # Workspace wrote none outside these years, and near year 1 or 9999 converting to
        # local time overflows.
        and EARLIEST_YEAR <= event["time"].year <= LATEST_YEAR
        and isinstance(event.get("type"), str)
        and isinstance(event.get("exercise"), (str, type(None)))
        and isinstance(tests, list)
        and all(
            isinstance(test, dict)
            and isinstance(test.get("name"), str)
            and isinstance(test.get("passed"), bool)
            for test in tests
        )
        and number_or_none(event.get("cost_usd"))
        and number_or_none(event.get("duration_s"))
        and isinstance(event.get("error"), (dict, type(None)))
    )
    return event if well_formed else None


Seat = tuple  # (machine, user, repo)
Key = tuple  # (lab, exercise): an exercise in a lab


def seat_of(event: dict[str, Any]) -> Seat:
    return (event["machine"], str(event.get("user", "?")), str(event.get("repo", "?")))


def key_of(event: dict[str, Any]) -> Key:
    return (str(event.get("lab", "")), event.get("exercise"))


def seat_labels(seats: Iterable[Seat]) -> dict[Seat, str]:
    """Short names: the machine, plus the user if not root, plus the repository where one account has several."""
    seats = sorted(set(seats))
    repos = Counter((machine, user) for machine, user, _ in seats)
    labels = {}
    for machine, user, repo in seats:
        label = machine if user == "root" else f"{machine} · {user}"
        if repos[(machine, user)] > 1:
            label += f" · {repo}"
        labels[(machine, user, repo)] = label
    return labels


def on_day(events: list[dict[str, Any]], day: date) -> list[dict[str, Any]]:
    """The events of one day, in this computer's time zone."""
    return [event for event in events if event["time"].astimezone().date() == day]


def exercise_order(key: Key) -> tuple:
    """Labs by path, then exercises by number (2.2.9 before 2.2.10, 2.2.1 before 2.2.1a)."""
    lab, exercise = key
    parts = re.findall(r"\d+|[a-z]+", exercise or "")
    return (lab, exercise is not None, [(0, int(p), "") if p.isdigit() else (1, 0, p) for p in parts])


# ─────────────────────────────────────────────────────────────────────────────
# Analysis
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class Exercise:
    """What happened in one exercise, across all seats."""

    key: Key
    time: dict[Seat, timedelta] = field(default_factory=dict)  # active time per seat
    latest: dict = field(default_factory=lambda: defaultdict(dict))  # seat -> test name -> latest passed
    failures: Counter = field(default_factory=Counter)  # test name -> failed runs
    failing_seats: dict = field(default_factory=lambda: defaultdict(set))  # test name -> seats
    messages: dict = field(default_factory=lambda: defaultdict(Counter))  # test name -> assertion messages
    errors: Counter = field(default_factory=Counter)  # "ModuleNotFoundError: peft" -> runs
    solutions_viewed: set = field(default_factory=set)
    solutions_applied: set = field(default_factory=set)
    resets: int = 0
    hints: Counter = field(default_factory=Counter)  # hint title -> times opened
    prompts: list = field(default_factory=list)  # (time, seat, text)
    cost: float = 0.0  # assistant cost, of turns answering prompts from here

    @property
    def tested(self) -> bool:
        """Some run reported a test."""
        return bool(self.latest)

    @property
    def finished(self) -> set:
        """Seats whose latest result of every test seen here passed (a cell can run several tests)."""
        return {seat for seat, results in self.latest.items() if all(results.values())}

    @property
    def seats(self) -> set:
        return {seat for seat, spent in self.time.items() if spent} | self.finished | self.solutions_applied


def active_time(events: list[dict[str, Any]]) -> dict[tuple[Seat, Key], timedelta]:
    """Time each seat spent on each exercise.

    Between two events of a seat's work less than ACTIVE_GAP apart, the time goes to the
    exercise of the later one; a longer pause is not counted. A run is logged when it
    finishes, so it starts `duration_s` earlier: waiting for it counts too, and so does the
    pause before its start if that is short.
    """
    spent: dict[tuple[Seat, Key], timedelta] = defaultdict(timedelta)
    last: dict[Seat, datetime] = {}
    for event in events:
        if event["type"] not in ACTIVITY:
            continue
        seat, end = seat_of(event), event["time"]
        start = end - run_length(event)
        previous = last.get(seat)
        # Count from the previous event after a short pause (or while it overlaps the run),
        # otherwise only the run itself.
        counted_from = previous if previous is not None and start - previous <= ACTIVE_GAP else start
        if event.get("exercise"):
            spent[(seat, key_of(event))] += end - counted_from
        last[seat] = end
    return dict(spent)


def run_length(event: dict[str, Any]) -> timedelta:
    """How long a cell run took (at most LONGEST_RUN); nothing for other events."""
    if event["type"] != "cell_run":
        return timedelta()
    return timedelta(seconds=min(event.get("duration_s") or 0, LONGEST_RUN.total_seconds()))


def exercises(events: list[dict[str, Any]]) -> list[Exercise]:
    """Every exercise someone worked on, in lab order."""
    found: dict[Key, Exercise] = {}

    def exercise(key: Key) -> Exercise:
        return found.setdefault(key, Exercise(key))

    for (seat, key), spent in active_time(events).items():
        exercise(key).time[seat] = spent
    # Where each seat's latest prompt went: the cost of the assistant's answer goes there too.
    last_prompt: dict[Seat, Key] = {}
    # (seat, day, lab) -> the exercise the seat last worked on, for prompts sent with no cell focused.
    current: dict[tuple[Seat, date, str], str] = {}
    for event in events:
        kind, seat = event["type"], seat_of(event)
        if kind == "assistant_turn":
            if seat in last_prompt:
                exercise(last_prompt[seat]).cost += float(event.get("cost_usd") or 0)
            continue
        if kind not in ACTIVITY:
            continue
        lab, number = key_of(event)
        day = event["time"].astimezone().date()
        if number is not None:
            current[(seat, day, lab)] = number
        elif kind == "assistant_prompt":
            # Sent with no cell focused: most likely about the exercise the seat was on.
            number = current.get((seat, day, lab))
        here = exercise((lab, number))
        if kind == "cell_run":
            for test in event.get("tests") or []:
                name = test["name"]
                here.latest[seat][name] = test["passed"]
                if not test["passed"]:
                    here.failures[name] += 1
                    here.failing_seats[name].add(seat)
                    if test.get("message"):
                        here.messages[name][str(test["message"])] += 1
            if error := event.get("error"):
                here.errors[error_label(error)] += 1
        elif kind == "solution_viewed":
            here.solutions_viewed.add(seat)
        elif kind == "solution_applied":
            here.solutions_applied.add(seat)
        elif kind == "cell_reset":
            here.resets += 1
        elif kind == "hint_opened":
            here.hints[str(event.get("summary") or "hint")] += 1
        elif kind == "assistant_prompt":
            here.prompts.append((event["time"], seat, str(event.get("text", ""))))
            last_prompt[seat] = here.key
    return sorted(found.values(), key=lambda exercise: exercise_order(exercise.key))


def error_label(error: dict[str, Any]) -> str:
    detail = error.get("module") or error.get("message")
    return f"{error.get('type')}: {detail}" if detail else str(error.get("type"))


def minutes(spent: timedelta) -> float:
    return spent.total_seconds() / 60


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(int(fraction * len(ordered)), len(ordered) - 1)] if ordered else 0.0


@dataclass
class Flag:
    level: str  # "red", "amber" or "grey"
    text: str


@dataclass
class SeatNow:
    """A seat as the live board shows it."""

    seat: Seat
    lab: str = ""
    exercise: str | None = None
    on_it: timedelta = timedelta()
    median: timedelta | None = None
    last_test: str = ""
    last_activity: datetime | None = None
    prompts: int = 0
    flags: list[Flag] = field(default_factory=list)


def seats_now(events: list[dict[str, Any]], now: datetime) -> list[SeatNow]:
    """Each seat's current exercise and flags, from today's events."""
    spent = active_time(events)
    cohort: dict[Key, list[timedelta]] = defaultdict(list)
    for (_seat, key), time_spent in spent.items():
        cohort[key].append(time_spent)
    by_seat: dict[Seat, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        by_seat[seat_of(event)].append(event)

    board = []
    for seat, own in by_seat.items():
        row = SeatNow(seat)
        work = [event for event in own if event["type"] in ACTIVITY]
        row.prompts = sum(event["type"] == "assistant_prompt" for event in own)
        if work:
            latest = work[-1]
            row.lab, row.exercise, row.last_activity = (
                latest.get("lab", ""),
                latest.get("exercise"),
                latest["time"],
            )
            key = key_of(latest)
            row.on_it = spent.get((seat, key), timedelta())
            others = cohort.get(key, [])
            if len(others) >= SLOW_COHORT:
                row.median = statistics.median_low(others)
            row.last_test, stuck = stuck_tests(
                [event for event in work if key_of(event) == key and event["type"] == "cell_run"], now
            )
            row.flags += [Flag("red", text) for text in stuck]
            if row.median and row.on_it > max(SLOW_FACTOR * row.median, SLOW_MINIMUM):
                row.flags.append(
                    Flag(
                        "amber",
                        f"{minutes(row.on_it):.0f} min on this exercise; most take {minutes(row.median):.0f} min",
                    )
                )
        row.flags += problems_now(own, now)
        board.append(row)
    return sorted(board, key=lambda row: (not any(f.level == "red" for f in row.flags), row.seat))


def stuck_tests(runs: list[dict[str, Any]], now: datetime) -> tuple[str, list[str]]:
    """The last test result of an exercise, and a flag for each test that keeps failing.

    A cell can run several tests, so each test name has its own streak: the failures since
    its last pass. A test is flagged if it has failed STUCK_FAILURES times in a row over
    at least STUCK_FOR, whatever the other tests of the cell did.
    """
    results = [(run["time"], test) for run in runs for test in run.get("tests") or []]
    if not results:
        return "", []
    _, last = results[-1]
    summary = f"{last['name']} {'passed' if last['passed'] else 'failed'}"

    streaks: dict[str, list[tuple[datetime, dict[str, Any]]]] = defaultdict(list)
    for when, test in results:
        if test["passed"]:
            streaks[test["name"]] = []  # a pass ends the streak
        else:
            streaks[test["name"]].append((when, test))
    flags = []
    for name, streak in streaks.items():
        if len(streak) >= STUCK_FAILURES and now - streak[0][0] >= STUCK_FOR:
            latest = streak[-1][1]
            message = f": {latest['message']}" if latest.get("message") else ""
            flags.append(
                f"{name} failed {len(streak)} times in {minutes(now - streak[0][0]):.0f} min{message}"
            )
    return summary, flags


def problems_now(own: list[dict[str, Any]], now: datetime) -> list[Flag]:
    """Flags for trouble a seat is in now: Python down, the assistant failing, Workspace erring, idling."""
    flags = []
    kernel = [e for e in own if e["type"] in ("kernel_failed", "kernel_restarted", "lab_opened", "cell_run")]
    if kernel and kernel[-1]["type"] == "kernel_failed":
        flags.append(Flag("red", f"Python failed: {kernel[-1].get('message', '')}"))
    recent = [event for event in own if now - event["time"] <= RECENT_PROBLEM]
    if errors := [event for event in recent if event["type"] == "assistant_error"]:
        flags.append(Flag("red", f"Assistant failing: {errors[-1].get('message', '')}"))
    if errors := [event for event in recent if event["type"] == "workspace_error"]:
        flags.append(Flag("red", f"Workspace error: {errors[-1].get('message', '')}"))
    tabs = [event for event in own if event["type"] == "tabs"]
    work = [event for event in own if event["type"] in ACTIVITY]
    if tabs and tabs[-1].get("count") and work and now - work[-1]["time"] >= IDLE_AFTER:
        flags.append(Flag("grey", f"Page open, idle {minutes(now - work[-1]['time']):.0f} min"))
    return flags


# ─────────────────────────────────────────────────────────────────────────────
# HTML. Everything from the logs is escaped: participants write the logs.
# ─────────────────────────────────────────────────────────────────────────────

e = html.escape

STYLE = """
body { font: 14px/1.45 system-ui, sans-serif; margin: 24px; color: #1d1b18; }
h1 { font-size: 20px; } h2 { font-size: 16px; margin-top: 28px; }
table { border-collapse: collapse; margin: 8px 0; }
th, td { padding: 4px 10px; border-bottom: 1px solid #e6e2db; text-align: left; vertical-align: top; }
th { font-weight: 600; color: #6f6a62; }
td.n { text-align: right; font-variant-numeric: tabular-nums; }
.muted { color: #6f6a62; } code { font-size: 12.5px; }
pre { white-space: pre-wrap; max-width: 900px; background: #f3f1ed; padding: 6px 8px; margin: 4px 0; }
details { margin: 4px 0; } summary { cursor: pointer; }
.red { color: #b42318; font-weight: 600; } .amber { color: #b45309; } .grey { color: #6f6a62; }
"""


def page(title: str, body: str, refresh: int | None = None) -> str:
    meta = f'<meta http-equiv="refresh" content="{refresh}">' if refresh else ""
    return f'<!doctype html><meta charset="utf-8">{meta}<title>{e(title)}</title><style>{STYLE}</style>\n{body}\n'


def table(headers: list[str], rows: list[list[str]]) -> str:
    """Cells are HTML already: escape what goes in them."""
    head = "".join(f"<th>{e(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(row) + "</tr>" for row in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def td(value: object, numeric: bool = False) -> str:
    return f'<td class="n">{e(str(value))}</td>' if numeric else f"<td>{e(str(value))}</td>"


def top(counter: Counter, count: int = 3) -> str:
    return "; ".join(f"{name} ×{times}" for name, times in counter.most_common(count))


def exercise_name(key: Key) -> str:
    return key[1] or "(outside exercises)"


def render_report(events: list[dict[str, Any]], title: str, status: dict[str, Any]) -> str:
    """The daily report: exercises, seats, problems, collection."""
    labels = seat_labels(seat_of(event) for event in events)
    found = exercises(events)
    parts = [
        f"<h1>{e(title)}</h1>",
        f'<p class="muted">{len(labels)} seats, {len(events)} events. '
        f"Generated {e(datetime.now().strftime('%Y-%m-%d %H:%M'))}.</p>",
    ]

    parts.append("<h2>Exercises</h2>")
    rows = []
    for exercise in found:
        times = [minutes(spent) for spent in exercise.time.values() if spent]
        seats = len(exercise.seats)
        finished = f"{len(exercise.finished)} of {seats}" if exercise.tested else "no tests"
        rows.append(
            [
                td(exercise.key[0]),
                td(exercise_name(exercise.key)),
                td(seats, True),
                td(f"{statistics.median(times):.0f}" if times else "–", True),
                td(f"{percentile(times, 0.9):.0f}" if times else "–", True),
                td(finished),
                td(top(exercise.failures)),
                td(top(exercise.errors)),
                td(f"{len(exercise.solutions_viewed)} / {len(exercise.solutions_applied)}"),
                td(sum(exercise.hints.values()), True),
                td(len(exercise.prompts), True),
                td(f"${exercise.cost:.2f}", True),
            ]
        )
    parts.append(
        table(
            [
                "Lab",
                "Exercise",
                "Seats",
                "Median min",
                "90% min",
                "Finished",
                "Tests failing most",
                "Errors",
                "Solution viewed / applied",
                "Hints",
                "Prompts",
                "Assistant cost",
            ],
            rows,
        )
    )

    for exercise in found:
        detail = []
        for name, times in exercise.failures.most_common():
            messages = "".join(
                f"<li><code>{e(m)}</code> ×{n}</li>" for m, n in exercise.messages[name].most_common(5)
            )
            detail.append(
                f"<p><code>{e(name)}</code> failed {times} times, in {len(exercise.failing_seats[name])} "
                f"seats.</p><ul>{messages}</ul>"
            )
        if exercise.hints:
            detail.append(f"<p>Hints opened: {e(top(exercise.hints, 10))}</p>")
        if exercise.prompts:
            prompts = "".join(
                f'<p class="muted">{e(labels[seat])}, {e(when.astimezone().strftime("%H:%M"))}</p><pre>{e(text)}</pre>'
                for when, seat, text in exercise.prompts
            )
            detail.append(
                f"<details><summary>Prompts to the assistant ({len(exercise.prompts)})</summary>{prompts}</details>"
            )
        if detail:
            parts.append(
                f"<details><summary>{e(exercise.key[0])} {e(exercise_name(exercise.key))}</summary>"
                + "".join(detail)
                + "</details>"
            )

    parts.append("<h2>Seats</h2>")
    addresses = machine_addresses(status)
    spent = active_time(events)
    rows = []
    for seat, label in labels.items():
        own = [event for event in events if seat_of(event) == seat]
        work = [event for event in own if event["type"] in ACTIVITY]
        total = sum((time_spent for (s, _), time_spent in spent.items() if s == seat), timedelta())
        finished = [exercise_name(x.key) for x in found if seat in x.finished]
        rows.append(
            [
                td(label),
                td(addresses.get(seat[0]) or "–"),
                td(", ".join(sorted({str(event.get("lab")) for event in own if event.get("lab")}))),
                td(f"{minutes(total):.0f}", True),
                td(", ".join(finished)),
                td(sum(event["type"] == "assistant_prompt" for event in own), True),
                td(
                    f"${sum(float(event.get('cost_usd') or 0) for event in own if event['type'] == 'assistant_turn'):.2f}",
                    True,
                ),
                td(sum(event["type"] == "solution_applied" for event in own), True),
                td(work[-1]["time"].astimezone().strftime("%H:%M") if work else "–"),
            ]
        )
    parts.append(
        table(
            [
                "Seat",
                "Address",
                "Labs",
                "Active min",
                "Exercises finished",
                "Prompts",
                "Assistant cost",
                "Solutions applied",
                "Last activity",
            ],
            rows,
        )
    )

    parts.append("<h2>Problems</h2>")
    rows = []
    for event in events:
        kind = event["type"]
        if kind in ("kernel_failed", "save_failed", "assistant_error", "workspace_error"):
            detail = e(str(event.get("message", "")))
            if event.get("traceback"):
                detail += (
                    f"<details><summary>Traceback</summary><pre>{e(str(event['traceback']))}</pre></details>"
                )
            rows.append(
                [
                    td(event["time"].astimezone().strftime("%H:%M")),
                    td(labels.get(seat_of(event), "?")),
                    td(kind),
                    f"<td>{detail}</td>",
                ]
            )
        elif kind == "assistant_turn" and event.get("denials"):
            rows.append(
                [
                    td(event["time"].astimezone().strftime("%H:%M")),
                    td(labels.get(seat_of(event), "?")),
                    td("auto mode denials"),
                    td(event["denials"]),
                ]
            )
    parts.append(table(["Time", "Seat", "What", "Detail"], rows) if rows else "<p>None.</p>")

    parts.append(collection_status(status))
    return page(title, "\n".join(parts))


def render_live(events: list[dict[str, Any]], status: dict[str, Any], now: datetime) -> str:
    """The live board: one row per seat, stuck ones first."""
    board = seats_now(events, now)
    labels = seat_labels(row.seat for row in board)
    addresses = machine_addresses(status)
    rows = []
    for row in board:
        compared = f" (most: {minutes(row.median):.0f})" if row.median else ""
        ago = f"{minutes(now - row.last_activity):.0f} min ago" if row.last_activity else "–"
        flags = "<br>".join(f'<span class="{e(flag.level)}">{e(flag.text)}</span>' for flag in row.flags)
        rows.append(
            [
                td(labels[row.seat]),
                td(addresses.get(row.seat[0]) or "–"),
                td(row.lab),
                td(row.exercise or "–"),
                td(f"{minutes(row.on_it):.0f} min{compared}"),
                td(row.last_test or "–"),
                td(ago),
                td(row.prompts, True),
                f"<td>{flags}</td>",
            ]
        )
    body = [
        f"<h1>Live board, {e(now.astimezone().strftime('%H:%M'))}</h1>",
        '<p class="muted">Reloads every minute. Time is active time today; "most" is the median of '
        "seats that worked on the exercise.</p>",
        table(
            ["Seat", "Address", "Lab", "Exercise", "On it", "Last test", "Last activity", "Prompts", "Flags"],
            rows,
        ),
        collection_status(status),
    ]
    return page("AISB live board", "\n".join(body), refresh=LIVE_REFRESH_SECONDS)


def machine_addresses(status: dict[str, Any]) -> dict[str, str]:
    """Each machine's address as last collected, by the name its events carry (its folder)."""
    return {_safe_name(name): str(s.get("address") or "") for name, s in status.items()}


def collection_status(status: dict[str, Any]) -> str:
    failing = {name: s for name, s in status.items() if not s.get("ok")}
    if not failing:
        return f'<p class="muted">Collected from {len(status)} machines.</p>'
    rows = [
        [td(name), td(s.get("last_ok") or "never"), td(s.get("error") or "")]
        for name, s in sorted(failing.items())
    ]
    return '<h2 class="red">Machines not reached</h2>' + table(["Machine", "Last reached", "Error"], rows)


# ─────────────────────────────────────────────────────────────────────────────
# Commands
# ─────────────────────────────────────────────────────────────────────────────


def cmd_collect(args: argparse.Namespace) -> None:
    errors = collect(machines_from(args), args.data)
    for name, error in sorted(errors.items()):
        print(f"  {name}: {'ok' if error is None else 'FAILED: ' + error}")


def cmd_report(args: argparse.Namespace) -> None:
    events = load_events(args.data)
    if args.all:
        title, chosen, out = "AISB Workspace: all days", events, args.data / "report-all.html"
    else:
        day = date.fromisoformat(args.date) if args.date else date.today()
        title, chosen = f"AISB Workspace: {day.isoformat()}", on_day(events, day)
        out = args.data / f"report-{day.isoformat()}.html"
    out.write_text(render_report(chosen, title, _read_json(args.data / "status.json", {})))
    print(f"Wrote {out}")


def cmd_live(args: argparse.Namespace) -> None:
    print(
        f"Collecting every {args.every} min. "
        f"Open {args.data / 'live.html'} and {args.data / 'report-today.html'}. Ctrl+C to stop."
    )
    machines: list[Machine] = []
    while True:
        # Machines come and go during the day: list them again each time. If that fails
        # (gcloud or RunPod unreachable, say), keep collecting from the last list.
        try:
            machines = machines_from(args)
        except (Exception, SystemExit) as error:
            if not machines:
                raise
            print(f"  Could not list the machines ({error}); using the last list.")
        failed = [name for name, error in collect(machines, args.data).items() if error]
        today = on_day(load_events(args.data), date.today())
        status = _read_json(args.data / "status.json", {})
        now = datetime.now(timezone.utc)
        (args.data / "live.html").write_text(render_live(today, status, now))
        (args.data / "report-today.html").write_text(
            render_report(today, f"AISB Workspace: {date.today()}", status)
        )
        print(
            f"  {datetime.now():%H:%M} collected from {len(machines)} machines"
            + (f"; not reached: {', '.join(failed)}" if failed else "")
        )
        time.sleep(args.every * 60)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def machine_options(command: argparse.ArgumentParser) -> None:
        command.add_argument("--gcp", action="store_true", help="the running GCP VMs (deploy_gcp.py)")
        command.add_argument("--runpod", action="store_true", help="the RunPod pods (deploy_runpod.py)")
        command.add_argument(
            "--host",
            action="append",
            metavar="HOST",
            help="user@host[:port], an ssh config Host, or `local`; repeatable",
        )
        command.add_argument("--ssh-key", help="the private key that reaches the machines")

    collect_command = commands.add_parser("collect", help="copy what is new in every machine's logs")
    machine_options(collect_command)
    report = commands.add_parser("report", help="write the daily report from what was collected")
    report.add_argument("--date", help="the day, YYYY-MM-DD (default: today)")
    report.add_argument("--all", action="store_true", help="every day collected, in one report")
    live = commands.add_parser("live", help="collect every few minutes; keep the live board up to date")
    machine_options(live)
    live.add_argument("--every", type=float, default=3, help="minutes between collections (default 3)")
    for command in (collect_command, report, live):
        command.add_argument(
            "--data", type=Path, default=DEFAULT_DATA, help=f"where to keep it (default {DEFAULT_DATA})"
        )
    return parser.parse_args(argv)


def main() -> None:
    # The deploy scripts sit next to this one.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    args = parse_args()
    args.data = args.data.expanduser()
    args.data.mkdir(parents=True, exist_ok=True)
    {"collect": cmd_collect, "report": cmd_report, "live": cmd_live}[args.command](args)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "machine"


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=1))
    temporary.replace(path)


if __name__ == "__main__":
    main()
