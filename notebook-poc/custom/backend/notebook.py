"""In-memory notebook document and its on-disk `# %%` (percent) format.

The server owns a single `Notebook`. The browser and the agent both change it
through the same methods, so there is exactly one source of truth and every
change can be broadcast to the UI.

On disk a notebook is a plain Python file in the jupytext "percent" format:

    # %% [markdown]
    # ## A heading
    # Prose, written as comments.

    # %% exercise="roc_curve"
    def roc_curve(...): ...

Outputs are not stored; they live only in memory for the current session.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

CellType = Literal["code", "markdown"]

# `# %%`, an optional `[markdown]` tag, then optional key="value" metadata.
_HEADER = re.compile(r"^# %%(?P<rest>.*)$")
_METADATA_KEY = re.compile(r"(\w+)=")


@dataclass
class Cell:
    """One notebook cell plus the runtime state the UI needs to show."""

    id: str
    cell_type: CellType
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)
    outputs: list[dict[str, Any]] = field(default_factory=list)
    execution_count: int | None = None
    status: Literal["idle", "queued", "running"] = "idle"
    # Who started the current/last run; lets the UI say "run by the agent".
    run_by: Literal["user", "agent"] | None = None
    # Source as it was before the agent's pending edits. While this is set the
    # UI shows a diff and offers a one-click revert. None = nothing to review.
    agent_baseline: str | None = None
    # Instruction cells that came with the notebook cannot be edited, moved or
    # deleted by the participant or the assistant (unless in authoring mode).
    locked: bool = False
    # The source this cell had when it last ran (None: not run in this kernel).
    # Comparing it with `source` tells whether the cell was edited since.
    executed_source: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "cell_type": self.cell_type,
            "source": self.source,
            "metadata": self.metadata,
            "outputs": self.outputs,
            "execution_count": self.execution_count,
            "status": self.status,
            "run_by": self.run_by,
            "agent_baseline": self.agent_baseline,
            "locked": self.locked,
            "executed_source": self.executed_source,
        }


class Notebook:
    """An ordered list of cells with stable, short, human-readable ids."""

    def __init__(self, path: Path, cells: list[Cell] | None = None):
        self.path = path
        self.cells: list[Cell] = cells or []
        self._next_id = len(self.cells) + 1

    # ---- lookup -------------------------------------------------------------

    def get(self, cell_id: str) -> Cell:
        for cell in self.cells:
            if cell.id == cell_id:
                return cell
        raise KeyError(f"No cell with id {cell_id!r}. Call list_cells to see the current ids.")

    def index(self, cell_id: str) -> int:
        return self.cells.index(self.get(cell_id))

    # ---- structural edits ---------------------------------------------------

    def new_id(self) -> str:
        cell_id = f"c{self._next_id:02d}"
        self._next_id += 1
        return cell_id

    def insert(self, source: str, cell_type: CellType = "code", after: str | None = None) -> Cell:
        """Insert a new cell after cell `after`; at the top if `after` is "", at the end if None."""
        cell = Cell(id=self.new_id(), cell_type=cell_type, source=source)
        if after is None:
            self.cells.append(cell)
        elif after == "":
            self.cells.insert(0, cell)
        else:
            self.cells.insert(self.index(after) + 1, cell)
        return cell

    def delete(self, cell_id: str) -> tuple[int, Cell]:
        """Remove a cell and return (its former position, the cell) so it can be restored."""
        position = self.index(cell_id)
        return position, self.cells.pop(position)

    def restore(self, position: int, cell: Cell) -> None:
        self.cells.insert(min(position, len(self.cells)), cell)

    def move(self, cell_id: str, offset: int) -> None:
        """Move a cell up (negative offset) or down (positive offset)."""
        old = self.index(cell_id)
        new = max(0, min(len(self.cells) - 1, old + offset))
        self.cells.insert(new, self.cells.pop(old))

    # ---- persistence --------------------------------------------------------

    @classmethod
    def load(cls, path: Path) -> "Notebook":
        cells = parse_percent(path.read_text()) if path.exists() else []
        return cls(path, cells)

    def save(self) -> None:
        self.path.write_text(serialize_percent(self.cells))

    def to_json(self) -> dict[str, Any]:
        return {"path": str(self.path), "name": self.path.name, "cells": [c.to_json() for c in self.cells]}


def parse_percent(text: str) -> list[Cell]:
    """Split percent-format text into cells."""
    cells: list[Cell] = []
    header: str | None = None
    body: list[str] = []

    def flush() -> None:
        # Text before the first `# %%` marker becomes a code cell if non-empty.
        if header is None and not "\n".join(body).strip():
            return
        rest = header or ""
        is_markdown = "[markdown]" in rest or "[md]" in rest
        metadata = _parse_metadata(rest)
        source = "\n".join(body).strip("\n")
        if is_markdown:
            source = _uncomment(source)
        cells.append(
            Cell(
                id=f"c{len(cells) + 1:02d}",
                cell_type="markdown" if is_markdown else "code",
                source=source,
                metadata=metadata,
            )
        )

    for line in text.split("\n"):
        match = _HEADER.match(line)
        if match:
            flush()
            header, body = match.group("rest"), []
        else:
            body.append(line)
    flush()
    return cells


def serialize_percent(cells: list[Cell]) -> str:
    """Write cells back out in percent format."""
    blocks = []
    for cell in cells:
        header = "# %%"
        if cell.cell_type == "markdown":
            header += " [markdown]"
        for key, value in cell.metadata.items():
            header += f" {key}={json.dumps(value)}"
        source = _comment(cell.source) if cell.cell_type == "markdown" else cell.source
        blocks.append(f"{header}\n{source}".rstrip("\n"))
    return "\n\n".join(blocks) + "\n"


def _parse_metadata(header: str) -> dict[str, Any]:
    """Read `key=value` pairs from a marker line.

    Values are JSON (`"name"`, `true`, `3`, `["a", "b"]`), so they may contain
    spaces; anything that is not valid JSON is taken as a bare word.
    """
    metadata: dict[str, Any] = {}
    decoder = json.JSONDecoder()
    position = 0
    while match := _METADATA_KEY.search(header, position):
        try:
            value, end = decoder.raw_decode(header, match.end())
        except json.JSONDecodeError:
            word = re.match(r"\S*", header[match.end() :]).group(0)
            value, end = word, match.end() + len(word)
        metadata[match.group(1)] = value
        position = end
    return metadata


def _uncomment(source: str) -> str:
    """Markdown is stored as `# `-prefixed comment lines; strip the prefix."""
    return "\n".join(re.sub(r"^# ?", "", line) for line in source.split("\n"))


def _comment(source: str) -> str:
    return "\n".join(f"# {line}".rstrip() for line in source.split("\n"))
