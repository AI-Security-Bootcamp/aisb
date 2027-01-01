"""Execute code in a persistent Jupyter kernel, so state survives across calls.

Each CLI invocation attaches to a long-running background kernel via its
connection file, sends a single block of code, prints outputs, and detaches.
Variables, imports, and open resources persist between invocations — the
experience mirrors running cells one at a time in a notebook.

Usage
-----
Pipe a cell on stdin (auto-starts the kernel on first use):

    python kexec.py <<'EOF'
    import numpy as np
    x = np.arange(5)
    print(x.sum())
    EOF

Explicit lifecycle:

    python kexec.py --start     # idempotent; prints the connection file path
    python kexec.py --status    # exit 0 if running, 1 otherwise
    python kexec.py --stop      # graceful shutdown

Connection-file location (in order of precedence):
    1. --connection-file <path>
    2. $CLAUDE_KERNEL_CONNECTION_FILE
    3. <tempdir>/claude_kernel/kernel.json

The folder of the connection file is also the kernel's working directory. Put the
file next to the answers file, so that `from section1_test import ...` works.

Exit codes
----------
    0 — executed successfully (or lifecycle command succeeded)
    1 — code raised an exception in the kernel (traceback printed to stderr),
        or --status found no running kernel
    2 — infrastructure failure (kernel failed to start, died, or is still busy)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from queue import Empty

from jupyter_client import BlockingKernelClient

DEFAULT_CONNECTION_FILE = Path(tempfile.gettempdir()) / "claude_kernel" / "kernel.json"
ENV_VAR = "CLAUDE_KERNEL_CONNECTION_FILE"

STARTUP_TIMEOUT = 20  # seconds to wait for a freshly spawned kernel to become ready
SILENCE_TIMEOUT = 10  # seconds without output from a cell before we check that the kernel is alive
READY_PROBE_TIMEOUT = 2  # short probe used when checking if a kernel is alive


def resolve_connection_file(cli_arg: str | None) -> Path:
    """Pick the connection-file path from CLI arg, env var, or default."""
    if cli_arg:
        return Path(cli_arg).expanduser().resolve()
    env = os.environ.get(ENV_VAR)
    if env:
        return Path(env).expanduser().resolve()
    return DEFAULT_CONNECTION_FILE


def kernel_alive(conn: Path) -> bool:
    """Return True iff a kernel is listening on the given connection file."""
    if not conn.exists():
        return False
    kc = BlockingKernelClient()
    try:
        kc.load_connection_file(str(conn))
        kc.start_channels()
        try:
            kc.wait_for_ready(timeout=READY_PROBE_TIMEOUT)
            return True
        except RuntimeError:
            return kc.is_alive()  # a busy kernel doesn't answer, but has a heartbeat
        finally:
            kc.stop_channels()
    except Exception:
        return False


def _spawn_detached_kernel(conn: Path) -> None:
    """Launch a kernel in this Python environment as a detached background process.

    The kernel outlives this script: on POSIX we start a new session; on
    Windows we use DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP. Stdio is
    redirected to DEVNULL so the child doesn't keep our terminal handles.
    """
    # Not `jupyter kernel`: it runs the first jupyter-kernel on the PATH, maybe another Python's
    cmd = [sys.executable, "-m", "ipykernel_launcher", "-f", str(conn)]
    popen_kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "cwd": conn.parent,
    }
    if sys.platform == "win32":
        DETACHED_PROCESS = 0x00000008
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        popen_kwargs["creationflags"] = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    subprocess.Popen(cmd, **popen_kwargs)


def start_kernel(conn: Path) -> None:
    """Ensure a kernel is running at `conn`. Idempotent."""
    if kernel_alive(conn):
        return

    conn.parent.mkdir(parents=True, exist_ok=True)
    # Remove any stale connection file so we can detect when the fresh one appears.
    if conn.exists():
        conn.unlink()

    _spawn_detached_kernel(conn)

    # Phase 1: wait for the connection file to appear on disk.
    deadline = time.time() + STARTUP_TIMEOUT
    while time.time() < deadline:
        if conn.exists():
            break
        time.sleep(0.2)
    else:
        raise RuntimeError(
            f"Kernel connection file not written to {conn} within {STARTUP_TIMEOUT}s. "
            "Is `ipykernel` installed in the active Python environment?"
        )

    # Phase 2: wait for the kernel itself to answer.
    kc = BlockingKernelClient()
    kc.load_connection_file(str(conn))
    kc.start_channels()
    try:
        remaining = max(1.0, deadline - time.time())
        kc.wait_for_ready(timeout=remaining)
    finally:
        kc.stop_channels()


def stop_kernel(conn: Path) -> None:
    """Send a shutdown request to the kernel and clean up the connection file."""
    if not kernel_alive(conn):
        if conn.exists():
            conn.unlink(missing_ok=True)
        return

    kc = BlockingKernelClient()
    kc.load_connection_file(str(conn))
    kc.start_channels()
    try:
        # Without the interrupt, a busy kernel would only stop at the end of its cell.
        kc.control_channel.send(kc.session.msg("interrupt_request", content={}))
        kc.shutdown(restart=False)
        # The kernel deletes its connection file when it exits. Wait for that, or it
        # could delete the file of the next kernel, which has the same name.
        deadline = time.time() + STARTUP_TIMEOUT
        while conn.exists() and time.time() < deadline:
            time.sleep(0.1)
    finally:
        kc.stop_channels()
    conn.unlink(missing_ok=True)


def exec_code(conn: Path, code: str) -> int:
    """Execute `code` in the kernel at `conn`. Returns 0 on success, 1 on traceback."""
    kc = BlockingKernelClient()
    kc.load_connection_file(str(conn))
    kc.start_channels()

    exit_code = 0
    try:
        try:
            kc.wait_for_ready(timeout=10)
        except RuntimeError:
            print("[kexec] still busy with an earlier cell: try again later, or --stop", file=sys.stderr)
            return 2
        msg_id = kc.execute(code)

        # Drain iopub messages belonging to our execute request until the
        # kernel reports `idle` for it. Messages for other requests (e.g. from
        # concurrent clients) are ignored via the parent_header check.
        while True:
            try:
                msg = kc.get_iopub_msg(timeout=SILENCE_TIMEOUT)
            except Empty:
                # A long cell can be silent. Ask twice, because one heartbeat can come late.
                if kc.is_alive() or kernel_alive(conn):
                    continue
                print("[kexec] the kernel died during this cell: all variables are gone", file=sys.stderr)
                return 2

            if msg["parent_header"].get("msg_id") != msg_id:
                continue

            msg_type = msg["header"]["msg_type"]
            content = msg["content"]

            if msg_type == "stream":
                # "stdout" / "stderr" streams from print(), sys.stderr.write(), etc.
                stream = sys.stderr if content.get("name") == "stderr" else sys.stdout
                stream.write(content["text"])
            elif msg_type in ("execute_result", "display_data"):
                # Value of the final expression, or IPython display() call.
                # We only render the text/plain representation — images, HTML,
                # and DataFrames come back as their repr string.
                text = content.get("data", {}).get("text/plain", "")
                if text:
                    sys.stdout.write(text + "\n")
            elif msg_type == "error":
                sys.stderr.write("\n".join(content["traceback"]) + "\n")
                exit_code = 1
            elif msg_type == "status" and content["execution_state"] == "idle":
                break
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        kc.stop_channels()

    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Execute code in a persistent Jupyter kernel.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "-c",
        "--connection-file",
        help=f"Path to the kernel connection JSON (default: ${ENV_VAR} or {DEFAULT_CONNECTION_FILE})",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--start", action="store_true", help="Start a kernel (idempotent)")
    mode.add_argument("--stop", action="store_true", help="Shut down the kernel")
    mode.add_argument("--status", action="store_true", help="Report whether a kernel is running")
    args = parser.parse_args()

    conn = resolve_connection_file(args.connection_file)

    if args.status:
        if kernel_alive(conn):
            print(f"running (connection: {conn})")
            return 0
        print(f"not running (expected connection: {conn})")
        return 1

    if args.stop:
        stop_kernel(conn)
        return 0

    if args.start:
        try:
            start_kernel(conn)
        except Exception as e:
            print(f"[kexec] failed to start kernel: {e}", file=sys.stderr)
            return 2
        print(conn)
        return 0

    # Default mode: read code from stdin, auto-starting the kernel if needed.
    code = sys.stdin.read()
    if not code.strip():
        print("[kexec] no code on stdin; nothing to execute", file=sys.stderr)
        return 2

    try:
        start_kernel(conn)
    except Exception as e:
        print(f"[kexec] failed to start kernel: {e}", file=sys.stderr)
        return 2

    return exec_code(conn, code)


if __name__ == "__main__":
    sys.exit(main())
