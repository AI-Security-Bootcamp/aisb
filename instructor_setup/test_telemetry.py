"""Tests for telemetry.py: collecting the logs, the analysis, and the HTML.

Run with: python -m pytest instructor_setup/test_telemetry.py
"""

import json
from datetime import datetime, timedelta, timezone

import pytest

import telemetry
from telemetry import Machine

START = datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)


def event(kind: str, minute: float, machine: str = "vm-01", user: str = "root", **fields) -> dict:
    """An event as load_events gives it: `minute` minutes after START."""
    when = START + timedelta(minutes=minute)
    return {
        "type": kind,
        "time": when,
        "ts": when.isoformat(),
        "machine": machine,
        "user": user,
        "repo": "/root/aisb",
        "lab": "2.2-monitoring/section2_workspace.py",
        **fields,
    }


def run(minute: float, exercise: str, tests=(), error=None, **seat) -> dict:
    return event(
        "cell_run", minute, exercise=exercise, ok=error is None, tests=list(tests), error=error, **seat
    )


# ---- collecting ----


def lines(*events: dict) -> str:
    return "".join(json.dumps(e) + "\n" for e in events)


def test_collection_fetches_only_whole_new_lines_and_follows_a_renamed_log(tmp_path):
    remote, data = tmp_path / "remote", tmp_path / "data"
    remote.mkdir()
    log = remote / "events.jsonl"
    log.write_text(lines({"n": 1}, {"n": 2}) + '{"n": 3')  # the third is still being written
    machine, patterns = Machine("vm-01", ()), [str(remote / "events*.jsonl")]

    def collected() -> list[int]:
        return sorted(
            json.loads(line)["n"] for path in (data / "vm-01").glob("*.jsonl") for line in path.open()
        )

    assert telemetry.collect_machine(machine, data, patterns) is None
    assert collected() == [1, 2]

    with log.open("a") as file:
        file.write("}\n" + lines({"n": 4}))
    telemetry.collect_machine(machine, data, patterns)
    assert collected() == [1, 2, 3, 4], "each line once"

    log.rename(remote / "events-20261214T120000.jsonl")  # Workspace moves a full log aside…
    log.write_text(lines({"n": 5}))  # …and starts a new one
    telemetry.collect_machine(machine, data, patterns)
    assert collected() == [1, 2, 3, 4, 5], "the renamed log is not fetched again"


def test_a_machine_that_cannot_be_reached_is_reported(tmp_path):
    error = telemetry.collect_machine(Machine("gone", ("false",)), tmp_path, ["/nowhere/*.jsonl"])
    assert error


def test_a_new_log_with_an_old_ones_inode_is_read_from_its_start(tmp_path):
    # A reused machine name (its folder here) or a deleted log's inode: the new log is
    # longer than where the old one stopped, so only its first line can tell them apart.
    remote, data = tmp_path / "remote", tmp_path / "data"
    remote.mkdir()
    log = remote / "events.jsonl"
    log.write_text(lines({"old": 1}, {"old": 2}))
    machine, patterns = Machine("vm-01", ()), [str(log)]
    telemetry.collect_machine(machine, data, patterns)

    with log.open("w") as file:  # the same inode, new content
        file.write(lines(*({"new": n} for n in range(5))))
    telemetry.collect_machine(machine, data, patterns)
    new = [json.loads(line) for path in (data / "vm-01").glob("*.jsonl") for line in path.open()]
    assert [e["new"] for e in new if "new" in e] == [0, 1, 2, 3, 4]


def test_unexpected_output_is_that_machines_error_and_the_others_are_collected(tmp_path):
    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / "events.jsonl").write_text(lines({"n": 1}))
    # A login script that prints something before the collector's output.
    chatty = Machine("chatty", ("sh", "-c", 'echo "Welcome!"; eval "$1"', "--"))
    errors = telemetry.collect([chatty, Machine("quiet", ())], tmp_path / "data", [str(remote / "*.jsonl")])
    assert errors["chatty"] and "unexpected output" in errors["chatty"]
    assert errors["quiet"] is None and list((tmp_path / "data" / "quiet").glob("*.jsonl"))


@pytest.mark.parametrize(
    "header",
    [
        {"inode": "../../outside/pwned"},  # a path, not an inode
        {"inode": "/tmp/pwned"},
        {"fingerprint": "../x"},
        {"start": -1},
        {"start": True},
        {"length": 1000},  # more than was sent
    ],
)
def test_a_forged_header_is_that_machines_error_and_writes_nothing(tmp_path, header):
    good = {"path": "x", "inode": "12", "fingerprint": "ab", "start": 0, "length": 3}
    sent = tmp_path / "sent"
    sent.write_text(json.dumps({**good, **header}) + "\nhi\n")
    forger = Machine("forger", ("sh", "-c", f"cat >/dev/null; cat {sent}", "--"))
    data = tmp_path / "data"

    error = telemetry.collect_machine(forger, data, ["/nowhere"])
    assert error and "not a log header" in error
    assert [path.name for path in tmp_path.rglob("*.jsonl")] == []


def test_reading_skips_what_is_not_an_event_and_repeated_lines(tmp_path):
    folder = tmp_path / "vm-01"
    folder.mkdir()
    good = {"v": 1, "ts": "2026-12-14T09:00:00.000Z", "type": "tabs", "count": 1}
    (folder / "1.jsonl").write_text(lines(good) + "not json\n" + lines({"type": "no time"}, [1, 2]))
    (folder / "1-1700000000.jsonl").write_text(lines(good))  # an older copy of the same log

    [only] = telemetry.load_events(tmp_path)
    assert only["machine"] == "vm-01" and only["time"] == START


def test_the_same_line_from_two_machines_counts_for_each(tmp_path):
    line = lines({"ts": "2026-12-14T09:00:00.000Z", "type": "workspace_started", "user": "root"})
    for machine in ("vm-01", "vm-02"):
        (tmp_path / machine).mkdir()
        (tmp_path / machine / "1.jsonl").write_text(line)
    assert [e["machine"] for e in telemetry.load_events(tmp_path)] == ["vm-01", "vm-02"]


@pytest.mark.parametrize(
    "bad",
    [
        {"ts": "2026-12-14T09:00:00"},  # no time zone: cannot be sorted with the others
        {"ts": "0001-01-01T00:00:00+00:00"},  # local time overflows west of UTC
        {"ts": "9999-12-31T23:59:59-12:00"},  # and east of it
        {"ts": 5},
        {"type": 5},
        {"exercise": 5},
        {"tests": ["test_monitor"]},
        {"tests": [{"name": "test_monitor", "passed": "no"}]},
        {"tests": "test_monitor"},
        {"cost_usd": "a lot"},
        {"duration_s": -1},
        {"error": "boom"},
    ],
)
def test_a_malformed_event_is_skipped_and_does_not_stop_the_report(tmp_path, bad):
    folder = tmp_path / "vm-01"
    folder.mkdir()
    good = {"ts": "2026-12-14T09:00:00Z", "type": "cell_run", "exercise": "2.2.1", "tests": []}
    (folder / "1.jsonl").write_text(lines(good, {**good, **bad}))

    events = telemetry.load_events(tmp_path)
    assert len(events) == 1 and events[0]["time"] == START
    telemetry.render_report(events, "today", {})
    telemetry.render_live(events, {}, START)


@pytest.mark.parametrize(
    ("host", "name", "address", "tail"),
    [
        ("root@10.0.0.5", "10.0.0.5", "10.0.0.5", ["root@10.0.0.5"]),
        ("root@10.0.0.5:2222", "10.0.0.5-2222", "10.0.0.5:2222", ["-p", "2222", "root@10.0.0.5"]),
        ("aisb-day2", "aisb-day2", "aisb-day2", ["aisb-day2"]),
    ],
)
def test_hosts_are_reached_with_ssh(host, name, address, tail):
    machine = telemetry.host_machine(host, [])
    assert machine.name == name and machine.address == address
    assert machine.ssh[0] == "ssh" and list(machine.ssh[-len(tail) :]) == tail


def test_reports_show_each_machines_address(tmp_path):
    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / "events.jsonl").write_text(
        lines({"ts": START.isoformat(), "type": "cell_run", "exercise": "2.2.1"})
    )
    data = tmp_path / "data"
    telemetry.collect([Machine("vm-01", (), "34.1.2.3")], data, [str(remote / "*.jsonl")])
    events = telemetry.load_events(data)
    status = json.loads((data / "status.json").read_text())
    assert "34.1.2.3" in telemetry.render_report(events, "today", status)
    assert "34.1.2.3" in telemetry.render_live(events, status, START)


def test_pods_behind_one_address_are_kept_apart():
    names = {telemetry.host_machine(f"root@10.0.0.5:{port}", []).name for port in (22, 2222, 2223)}
    assert len({telemetry._safe_name(name) for name in names}) == 3, "each needs its own folder"


# ---- analysis ----


def test_time_counts_only_short_pauses_and_goes_to_the_exercise_worked_on():
    events = [
        event("cell_edited", 0, exercise="2.2.1"),
        event("cell_edited", 2, exercise="2.2.1"),
        event("cell_run", 4, exercise="2.2.2"),
        event("cell_edited", 40, exercise="2.2.2"),  # after lunch: the pause is not counted
        event("tabs", 41, count=1),  # not work
        event("cell_edited", 43, exercise="2.2.2"),
    ]
    spent = telemetry.active_time(events)
    seat = ("vm-01", "root", "/root/aisb")
    lab = "2.2-monitoring/section2_workspace.py"
    assert spent[(seat, (lab, "2.2.1"))] == timedelta(minutes=2)
    assert spent[(seat, (lab, "2.2.2"))] == timedelta(minutes=5)


def test_time_waiting_for_a_run_counts():
    events = [
        event("cell_edited", 0, exercise="2.2.1"),
        event("cell_edited", 2, exercise="2.2.1"),
        run(14, "2.2.1", duration_s=12 * 60),  # started at minute 2, logged when it finished
        event("cell_edited", 60, exercise="2.2.2"),
        run(80, "2.2.2", duration_s=10 * 60),  # started 20 minutes after the edit: only the run counts
        run(300, "2.2.3", duration_s=10 * 3600),  # left running for hours: at most an hour counts
    ]
    spent = telemetry.active_time(events)
    seat = ("vm-01", "root", "/root/aisb")
    lab = "2.2-monitoring/section2_workspace.py"
    assert spent[(seat, (lab, "2.2.1"))] == timedelta(minutes=14)
    assert spent[(seat, (lab, "2.2.2"))] == timedelta(minutes=10)
    assert spent[(seat, (lab, "2.2.3"))] == timedelta(minutes=60)


def test_exercises_sum_up_tests_errors_help_and_prompts():
    events = [
        event("assistant_prompt", 0, text="Where do I start?"),  # no cell focused, no exercise yet
        event("assistant_prompt", 0, exercise="2.2.1", text="Why 0?"),
        event("assistant_turn", 1, cost_usd=0.25),
        run(
            2,
            "2.2.1",
            [{"name": "test_monitor", "passed": False, "message": "Expected 0.9"}],
            {"type": "AssertionError", "message": "Expected 0.9"},
        ),
        run(3, "2.2.1", [{"name": "test_monitor", "passed": True}]),
        run(3, "2.2.1", [{"name": "test_monitor", "passed": False}], machine="vm-02"),
        run(4, "2.2.1", error={"type": "ModuleNotFoundError", "module": "peft"}, machine="vm-02"),
        event("solution_applied", 5, exercise="2.2.1", machine="vm-02"),
        event("hint_opened", 5, exercise="2.2.1", summary="Hint 1"),
    ]
    outside, first = telemetry.exercises(events)  # outside exercises: the part of the lab before them

    assert first.key[1] == "2.2.1" and outside.key[1] is None
    assert len(first.finished) == 1 and first.tested
    assert first.failures["test_monitor"] == 2 and len(first.failing_seats["test_monitor"]) == 2
    assert first.messages["test_monitor"]["Expected 0.9"] == 1
    assert first.errors == {"AssertionError: Expected 0.9": 1, "ModuleNotFoundError: peft": 1}
    assert len(first.solutions_applied) == 1 and first.hints["Hint 1"] == 1
    assert first.cost == 0.25 and [text for _, _, text in first.prompts] == ["Why 0?"]
    assert [text for _, _, text in outside.prompts] == ["Where do I start?"]


def test_a_prompt_with_no_cell_focused_goes_to_the_exercise_the_seat_is_on():
    events = [
        event("cell_edited", 0, exercise="2.2.1"),
        event("cell_edited", 1, exercise="2.2.2"),
        event("cell_edited", 1, exercise="2.2.1", machine="vm-02"),
        event("assistant_prompt", 2, text="Is this right?"),  # no cell focused
        event("assistant_turn", 3, cost_usd=0.5),
        event("assistant_prompt", 4, text="Another lab?", lab="2.3-control/section3_workspace.py"),
    ]
    by_number = {(x.key[0][:3], x.key[1]): x for x in telemetry.exercises(events)}

    second = by_number[("2.2", "2.2.2")]
    assert [text for _, _, text in second.prompts] == ["Is this right?"] and second.cost == 0.5
    assert by_number[("2.2", "2.2.1")].prompts == [], "vm-02's exercise is not vm-01's"
    assert [text for _, _, text in by_number[("2.3", None)].prompts] == ["Another lab?"]


def test_an_exercise_is_finished_when_every_one_of_its_tests_passes():
    keeps = {"name": "test_keeps_untrusted_when_clean", "passed": True}
    defers = {"name": "test_defers_when_suspicious", "passed": False, "message": "Expected defer"}
    # The cell runs both tests; the one that keeps failing is not the last.
    events = [run(minute, "2.3.2", [defers, keeps]) for minute in (0, 10, 20, 30)]
    events += [run(1, "2.3.2", [{**defers, "passed": True}, keeps], machine="vm-02")]

    [exercise] = telemetry.exercises(events)
    assert {seat[0] for seat in exercise.finished} == {"vm-02"}

    [row] = [
        row for row in telemetry.seats_now(events, START + timedelta(minutes=35)) if row.seat[0] == "vm-01"
    ]
    assert row.last_test == "test_keeps_untrusted_when_clean passed"
    [flag] = flags_of(events, 35)["vm-01"]
    assert flag.startswith("red: test_defers_when_suspicious failed 4 times in 35 min: Expected defer")


def test_personal_copies_count_towards_the_same_lab():
    # Workspace logs the handed-out lab as `lab`, and the answers file the work is in as `file`.
    events = [
        run(0, "2.2.1", file="2.2-monitoring/section2_answers.py"),
        run(1, "2.2.1", machine="vm-02", file="2.2-monitoring/section2_sam_answers.py"),
    ]
    [exercise] = telemetry.exercises(events)
    assert exercise.key == ("2.2-monitoring/section2_workspace.py", "2.2.1")
    assert len(exercise.time) == 2


def test_exercises_are_ordered_by_number():
    keys = [("lab", "2.2.10"), ("lab", "2.2.1a"), ("lab", None), ("lab", "2.2.9"), ("lab", "2.2.1")]
    assert [k[1] for k in sorted(keys, key=telemetry.exercise_order)] == [
        None,
        "2.2.1",
        "2.2.1a",
        "2.2.9",
        "2.2.10",
    ]


# ---- the live board ----


def flags_of(events, minute: float) -> dict[str, list[str]]:
    now = START + timedelta(minutes=minute)
    return {
        row.seat[0]: [f"{f.level}: {f.text}" for f in row.flags] for row in telemetry.seats_now(events, now)
    }


def test_a_seat_failing_the_same_test_for_a_while_is_flagged():
    failing = [{"name": "test_monitor", "passed": False, "message": "Expected 0.9, got 0.1"}]
    events = [run(minute, "2.2.1", failing) for minute in (0, 4, 8, 12, 16)]

    assert flags_of(events, 10) == {"vm-01": []}, "not yet: three failures, but over less than 15 minutes"
    [flag] = flags_of(events, 20)["vm-01"]
    assert flag.startswith("red: test_monitor failed 5 times in 20 min: Expected 0.9")

    passed = events + [run(19, "2.2.1", [{"name": "test_monitor", "passed": True}])]
    assert flags_of(passed, 20) == {"vm-01": []}


def test_a_seat_much_slower_than_the_others_is_flagged():
    events = []
    for machine, length in (("vm-01", 10), ("vm-02", 12), ("vm-03", 14), ("vm-04", 60)):
        events += [
            event("cell_edited", minute, machine=machine, exercise="2.2.1")
            for minute in range(0, length + 1, 2)
        ]

    flags = flags_of(events, 61)
    assert flags["vm-01"] == [] and flags["vm-02"] == []
    assert flags["vm-04"] == ["amber: 60 min on this exercise; most take 12 min"]


def test_python_down_assistant_errors_and_idling_are_flagged():
    events = [
        event("lab_opened", 0, machine="vm-01"),
        event("kernel_failed", 1, machine="vm-01", message="No module named ipykernel"),
        event("assistant_error", 2, machine="vm-02", message="401 Unauthorized"),
        event("tabs", 0, machine="vm-03", count=1),
        event("cell_edited", 1, machine="vm-03", exercise="2.2.1"),
    ]
    flags = flags_of(events, 40)
    assert flags["vm-01"] == ["red: Python failed: No module named ipykernel"]
    assert flags["vm-02"] == [], "an assistant error long ago is not flagged"
    assert flags["vm-03"] == ["grey: Page open, idle 39 min"]
    assert flags_of(events, 10)["vm-02"] == ["red: Assistant failing: 401 Unauthorized"]


# ---- HTML ----


def test_what_participants_wrote_cannot_inject_html():
    attack = "<script>alert(1)</script>"
    events = [
        event("assistant_prompt", 0, exercise="2.2.1", text=attack),
        run(1, "2.2.1", [{"name": attack, "passed": False, "message": attack}], machine=attack),
        event("workspace_error", 2, message=attack, traceback=attack),
    ]
    status = {attack: {"ok": False, "error": attack}}
    report = telemetry.render_report(events, "today", status)
    live = telemetry.render_live(events, status, START + timedelta(minutes=30))
    for page in (report, live):
        assert "<script>" not in page and "&lt;script&gt;" in page
