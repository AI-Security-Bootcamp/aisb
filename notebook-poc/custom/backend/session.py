"""The live notebook session: one document, one kernel, many observers.

Every change to the notebook goes through `NotebookSession`, whether it comes
from the browser or from the agent's tools. Each method applies the change and
then broadcasts an event, which is what keeps the UI in sync with what the
agent does, as it does it.
"""

import asyncio
import json
import re
import sys
import time
from collections.abc import Callable
from typing import Any, Literal

from .kernel import Kernel, apply_output_message
from .notebook import Cell, CellType, Notebook, parse_percent

Actor = Literal["user", "agent"]
Listener = Callable[[dict[str, Any]], None]

# Ruff rules worth showing in a notebook: syntax errors and pyflakes checks,
# minus the ones that fire constantly in cell-by-cell code.
LINT_SELECT = "E9,F"
LINT_IGNORE = "F401,F811,F841,E402"

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


class NotebookSession:
    def __init__(
        self,
        notebook: Notebook,
        kernel: Kernel,
        solutions: dict[str, str] | None = None,
        authoring: bool = False,
    ):
        self.notebook = notebook
        self.kernel = kernel
        # Outside authoring mode, the instruction cells that came with the
        # notebook are locked. Cells the participant adds later are their own.
        self.authoring = authoring
        if not authoring:
            for cell in notebook.cells:
                cell.locked = cell.cell_type == "markdown"
        # Undo and redo: snapshots of the notebook's content before each change.
        self._undo: list[list[tuple]] = []
        self._redo: list[list[tuple]] = []
        self._last_edit: tuple[Any, float] = (None, 0.0)
        # Reference solutions by exercise name. Served to the browser on
        # request; never exposed through the agent's tools.
        self.solutions = solutions or {}
        self.kernel_status = "starting"
        self.diagnostics: dict[str, list[dict]] = {}
        # Cells the user edited since the agent last looked; passed to the agent
        # as context so it does not overwrite work it has not seen.
        self.user_touched: set[str] = set()
        # Deleted cells, most recent last, so a deletion can be undone.
        self.trash: list[tuple[int, Cell]] = []
        self._listeners: set[Listener] = set()
        self._save_handle: asyncio.TimerHandle | None = None
        self._lint_handle: asyncio.TimerHandle | None = None
        self._output_flush: dict[str, asyncio.TimerHandle] = {}

    # ---- observers ----------------------------------------------------------

    def subscribe(self, listener: Listener) -> None:
        self._listeners.add(listener)

    def unsubscribe(self, listener: Listener) -> None:
        self._listeners.discard(listener)

    def broadcast(self, event: dict[str, Any]) -> None:
        for listener in list(self._listeners):
            listener(event)

    def snapshot(self) -> dict[str, Any]:
        """Everything a newly connected browser needs to draw the notebook."""
        notebook = self.notebook.to_json()
        for cell in notebook["cells"]:
            # An instructor can switch the reference solution off per exercise (`solution=false`).
            metadata = cell["metadata"]
            cell["has_solution"] = metadata.get("exercise") in self.solutions and metadata.get("solution") is not False
        return {
            "notebook": notebook,
            "kernel_status": self.kernel_status,
            "diagnostics": self.diagnostics,
            "authoring": self.authoring,
            "can_undo": bool(self._undo),
            "can_redo": bool(self._redo),
        }

    def _broadcast_notebook(self) -> None:
        self.broadcast({"type": "notebook", **self.snapshot()})

    # ---- undo and redo ------------------------------------------------------

    def _content(self) -> list[tuple]:
        """The notebook's content (not its outputs), as it would be restored by undo."""
        cells = self.notebook.cells
        return [(c.id, c.cell_type, c.source, dict(c.metadata), c.agent_baseline, c.locked) for c in cells]

    def _checkpoint(self, typing_key: Any = None) -> None:
        """Remember the current content before a change, so the change can be undone.

        A burst of keystrokes in one cell arrives as many small edits; passing
        the same `typing_key` for each folds them into a single undo step.
        """
        key, when = self._last_edit
        now = time.monotonic()
        self._last_edit = (typing_key, now)
        if typing_key is not None and typing_key == key and now - when < 3.0:
            return
        self._undo.append(self._content())
        del self._undo[:-200]  # keep the last 200 steps
        self._redo.clear()

    def undo(self) -> None:
        self._step(self._undo, self._redo)

    def redo(self) -> None:
        self._step(self._redo, self._undo)

    def _step(self, source: list, target: list) -> None:
        """Move one step along the history: restore the top of `source`."""
        if not source:
            return
        target.append(self._content())
        existing = {cell.id: cell for cell in self.notebook.cells}
        cells = []
        for cell_id, cell_type, text, metadata, baseline, locked in source.pop():
            # Reuse the live cell where there is one, so its outputs stay.
            cell = existing.get(cell_id) or Cell(id=cell_id, cell_type=cell_type, source=text)
            cell.cell_type, cell.source, cell.metadata = cell_type, text, metadata
            cell.agent_baseline, cell.locked = baseline, locked
            cells.append(cell)
        self.notebook.cells = cells
        self._last_edit = (None, 0.0)
        self._broadcast_notebook()
        self._changed()

    def _require_unlocked(self, cell: Cell) -> None:
        if cell.locked:
            raise PermissionError(f"{cell.id} is an instruction cell and is locked; it cannot be changed.")

    # ---- editing ------------------------------------------------------------

    def set_source(self, cell_id: str, source: str, actor: Actor, origin: str | None = None) -> Cell:
        """Replace a cell's source.

        `origin` identifies the browser tab that made the edit, so that tab can
        skip the echo instead of having its editor reset mid-keystroke.
        """
        cell = self.notebook.get(cell_id)
        if source == cell.source:
            return cell
        self._require_unlocked(cell)
        # The user's typing in one cell is one undo step; each agent edit is its own.
        self._checkpoint(typing_key=("typing", cell_id) if actor == "user" else None)
        if actor == "agent":
            # Remember what the cell looked like before the agent touched it,
            # so the user can review the diff and revert.
            if cell.agent_baseline is None:
                cell.agent_baseline = cell.source
            self.user_touched.discard(cell_id)
        else:
            self.user_touched.add(cell_id)
        cell.source = source
        if cell.agent_baseline == cell.source:
            cell.agent_baseline = None
        self.broadcast(
            {
                "type": "cell_source",
                "id": cell.id,
                "source": cell.source,
                "agent_baseline": cell.agent_baseline,
                "actor": actor,
                "origin": origin,
            }
        )
        self._broadcast_history()
        self._changed()
        return cell

    def _broadcast_history(self) -> None:
        self.broadcast({"type": "history", "can_undo": bool(self._undo), "can_redo": bool(self._redo)})

    def resolve_agent_edit(self, cell_id: str, keep: bool) -> None:
        """Accept the agent's pending edit to a cell, or revert to the version before it."""
        cell = self.notebook.get(cell_id)
        if cell.agent_baseline is None:
            return
        self._checkpoint()
        if not keep:
            cell.source = cell.agent_baseline
            self.user_touched.add(cell_id)
        cell.agent_baseline = None
        self.broadcast(
            {
                "type": "cell_source",
                "id": cell.id,
                "source": cell.source,
                "agent_baseline": None,
                "actor": "user",
                "origin": None,
            }
        )
        self._broadcast_history()
        self._changed()

    def insert_cell(self, source: str, cell_type: CellType, after: str | None, actor: Actor) -> Cell:
        self._checkpoint()
        cell = self.notebook.insert(source, cell_type, after)
        if actor == "agent":
            # An empty baseline marks the whole cell as new in the diff view.
            cell.agent_baseline = ""
        self._broadcast_notebook()
        self.broadcast({"type": "cell_inserted", "id": cell.id, "actor": actor})
        self._changed()
        return cell

    def delete_cell(self, cell_id: str, actor: Actor) -> None:
        self._require_unlocked(self.notebook.get(cell_id))
        self._checkpoint()
        position, cell = self.notebook.delete(cell_id)
        self.user_touched.discard(cell_id)
        self._broadcast_notebook()
        # Offer an undo, except for empty cells and for scratch cells the agent
        # added itself and is now cleaning up (the user never owned those).
        agent_scratch = actor == "agent" and cell.agent_baseline == ""
        if cell.source.strip() and not agent_scratch:
            self.trash.append((position, cell))
            self.broadcast({"type": "cell_deleted", "id": cell.id, "actor": actor})
        self._changed()

    def restore_cell(self, cell_id: str) -> None:
        """Undo a deletion: put the cell back where it was."""
        for entry in reversed(self.trash):
            position, cell = entry
            if cell.id == cell_id:
                self._checkpoint()
                self.trash.remove(entry)
                cell.status = "idle"
                self.notebook.restore(position, cell)
                self._broadcast_notebook()
                self._changed()
                return

    def move_cell(self, cell_id: str, offset: int) -> None:
        self._require_unlocked(self.notebook.get(cell_id))
        self._checkpoint()
        self.notebook.move(cell_id, offset)
        self._broadcast_notebook()
        self._changed()

    def set_cell_type(self, cell_id: str, cell_type: CellType) -> None:
        cell = self.notebook.get(cell_id)
        self._require_unlocked(cell)
        self._checkpoint()
        cell.cell_type = cell_type
        cell.outputs, cell.execution_count = [], None
        self._broadcast_notebook()
        self._changed()

    # ---- running ------------------------------------------------------------

    async def run_cell(self, cell_id: str, actor: Actor) -> dict:
        """Run one code cell and return the kernel's reply ({"status": "ok" | "error" | ...})."""
        cell = self.notebook.get(cell_id)
        if cell.cell_type != "code":
            return {"status": "ok"}

        cell.status, cell.run_by = "queued", actor
        self._broadcast_cell_state(cell)

        def on_start() -> None:
            cell.status = "running"
            cell.outputs = []
            cell.executed_source = cell.source
            self._set_kernel_status("busy")
            self._broadcast_cell_state(cell)

        def on_output(message: dict) -> None:
            if message["msg_type"] == "execute_input":
                cell.execution_count = message["content"]["execution_count"]
            if apply_output_message(cell.outputs, message):
                self._broadcast_cell_state_soon(cell)

        try:
            reply = await self.kernel.execute(cell.source, on_output, on_start)
        finally:
            cell.status = "idle"
            self._set_kernel_status("idle")
            self._broadcast_cell_state(cell)
        return reply

    async def run_cells(self, cell_ids: list[str], actor: Actor) -> None:
        """Run cells in order, stopping at the first error (like "Run all")."""
        for cell_id in cell_ids:
            reply = await self.run_cell(cell_id, actor)
            if reply.get("status") != "ok":
                break

    async def restart_kernel(self) -> None:
        self._set_kernel_status("restarting")
        await self.kernel.restart()
        for cell in self.notebook.cells:
            cell.outputs, cell.execution_count, cell.status = [], None, "idle"
            cell.executed_source = None
        self._set_kernel_status("idle")
        self._broadcast_notebook()

    def _set_kernel_status(self, status: str) -> None:
        self.kernel_status = status
        self.broadcast({"type": "kernel", "status": status})

    def _broadcast_cell_state(self, cell: Cell) -> None:
        handle = self._output_flush.pop(cell.id, None)
        if handle:
            handle.cancel()
        self.broadcast(
            {
                "type": "cell_state",
                "id": cell.id,
                "outputs": cell.outputs,
                "execution_count": cell.execution_count,
                "status": cell.status,
                "run_by": cell.run_by,
                "executed_source": cell.executed_source,
            }
        )

    def _broadcast_cell_state_soon(self, cell: Cell) -> None:
        """Coalesce bursts of output (e.g. a print loop) into ~20 updates per second."""
        if cell.id not in self._output_flush:
            loop = asyncio.get_running_loop()
            self._output_flush[cell.id] = loop.call_later(0.05, self._broadcast_cell_state, cell)

    # ---- autosave and linting ----------------------------------------------

    def _changed(self) -> None:
        """Debounce the work that follows any edit: save to disk and re-lint."""
        loop = asyncio.get_running_loop()
        if self._save_handle:
            self._save_handle.cancel()
        self._save_handle = loop.call_later(0.8, self._save)
        if self._lint_handle:
            self._lint_handle.cancel()
        self._lint_handle = loop.call_later(0.4, lambda: asyncio.ensure_future(self.lint()))

    def _save(self) -> None:
        self.notebook.save()
        self.broadcast({"type": "saved", "at": time.time()})

    async def lint(self) -> None:
        """Run ruff over all code cells as one file and map findings back to cells.

        Linting the concatenation (rather than each cell alone) lets ruff see
        names defined in earlier cells, so "undefined name" is meaningful.
        """
        lines: list[str] = []
        line_owner: list[tuple[str, int]] = []  # file line -> (cell id, line within cell)
        for cell in self.notebook.cells:
            if cell.cell_type != "code":
                continue
            for number, line in enumerate(cell.source.split("\n")):
                # IPython magics and shell escapes are not Python; blank them out.
                lines.append("pass" if line.lstrip().startswith(("%", "!")) else line)
                line_owner.append((cell.id, number))
            lines.append("")
            line_owner.append((cell.id, -1))

        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "ruff", "check", "--isolated", "--quiet", "--output-format", "json",
            "--select", LINT_SELECT, "--ignore", LINT_IGNORE, "--stdin-filename", "notebook.py", "-",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )  # fmt: skip
        stdout, _ = await process.communicate("\n".join(lines).encode())
        try:
            findings = json.loads(stdout or b"[]")
        except json.JSONDecodeError:
            return

        diagnostics: dict[str, list[dict]] = {}
        for finding in findings:
            start, end = finding["location"], finding["end_location"]
            code = finding.get("code") or "invalid-syntax"
            if not 1 <= start["row"] <= len(line_owner):
                continue
            cell_id, line = line_owner[start["row"] - 1]
            end_cell, end_line = line_owner[min(end["row"], len(line_owner)) - 1]
            if line < 0:
                continue
            if end_cell != cell_id or end_line < 0:
                end_line, end_column = line, 10_000
            else:
                end_column = end["column"] - 1
            diagnostics.setdefault(cell_id, []).append(
                {
                    "line": line,
                    "column": start["column"] - 1,
                    "end_line": end_line,
                    "end_column": end_column,
                    "message": finding["message"],
                    "code": code,
                    # Syntax errors and undefined names will fail at runtime.
                    "severity": "error" if code.startswith(("invalid-syntax", "E9", "F82")) else "warning",
                }
            )
        if diagnostics != self.diagnostics:
            self.diagnostics = diagnostics
            self.broadcast({"type": "diagnostics", "diagnostics": diagnostics})


def load_solutions(path) -> dict[str, str]:
    """Read reference solutions: a percent file whose cells carry `exercise="name"`."""
    if path is None or not path.exists():
        return {}
    cells = parse_percent(path.read_text())
    return {c.metadata["exercise"]: c.source for c in cells if "exercise" in c.metadata}


def outputs_as_text(cell: Cell, limit: int = 6000) -> str:
    """Render a cell's outputs as plain text for the agent, truncated in the middle."""
    parts = []
    for output in cell.outputs:
        kind = output["output_type"]
        if kind == "stream":
            parts.append(output["text"])
        elif kind == "error":
            parts.append(_ANSI.sub("", "\n".join(output["traceback"])))
        else:
            data = output["data"]
            images = [mime for mime in data if mime.startswith("image/")]
            if images:
                parts.append(f"[{images[0]} output]")
            elif "text/plain" in data:
                parts.append(data["text/plain"])
            elif "text/html" in data:
                parts.append("[HTML output]")
    text = _ANSI.sub("", "\n".join(part.rstrip("\n") for part in parts))
    if len(text) > limit:
        half = limit // 2
        text = f"{text[:half]}\n... [{len(text) - limit} characters truncated] ...\n{text[-half:]}"
    return text


def output_images(cell: Cell, max_images: int = 2) -> list[dict[str, str]]:
    """PNG/JPEG outputs as MCP image blocks, so the agent can look at plots."""
    images = []
    for output in cell.outputs:
        for mime in ("image/png", "image/jpeg"):
            data = output.get("data", {}).get(mime)
            if data and len(images) < max_images:
                images.append({"type": "image", "data": data, "mimeType": mime})
    return images
