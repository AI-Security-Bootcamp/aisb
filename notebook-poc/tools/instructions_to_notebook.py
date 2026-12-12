"""Convert an AISB `*_instructions.md` file into a `# %%` notebook.

The instruction files already interleave prose with ```python blocks that
participants paste into an answer file. This script turns that document into a
notebook directly: prose becomes markdown cells, each python block becomes a
code cell.

    python instructions_to_notebook.py 2.2-monitoring/section2_instructions.md out/section2.py

With `--reference path/to/section2_reference.py` (built by
`./build-instructions.sh --reference`), it also writes `out/.solutions/section2.py`
so the notebook UI can offer "Peek solution": every code cell that still
contains a TODO is matched, by the name of the function it defines, to the same
function in the reference file.
"""

import argparse
import ast
import json
import re
from pathlib import Path

# A fenced python block, capturing its body.
PYTHON_BLOCK = re.compile(r"^```python\n(.*?)^```\s*$", re.MULTILINE | re.DOTALL)


def split_cells(markdown: str) -> list[tuple[str, str]]:
    """Split the document into ("markdown" | "code", source) cells, in order."""
    cells = []
    position = 0
    for match in PYTHON_BLOCK.finditer(markdown):
        prose = markdown[position : match.start()].strip()
        if prose:
            cells.append(("markdown", prose))
        # The instructions start each block with `# %%`; the notebook has real cells instead.
        code = re.sub(r"\A# %%\n", "", match.group(1)).strip("\n")
        cells.append(("code", code))
        position = match.end()
    tail = markdown[position:].strip()
    if tail:
        cells.append(("markdown", tail))
    return cells


def defined_functions(code: str) -> dict[str, str]:
    """Map each top-level function or class name in `code` to its source text."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    return {
        node.name: ast.get_source_segment(code, node) or ""
        for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
    }


def to_percent(cells: list[tuple[str, str, str | None]]) -> str:
    """Serialize (type, source, exercise name) cells in jupytext percent format."""
    blocks = []
    for cell_type, source, exercise in cells:
        if cell_type == "markdown":
            commented = "\n".join(f"# {line}".rstrip() for line in source.split("\n"))
            blocks.append(f"# %% [markdown]\n{commented}")
        else:
            header = "# %%" + (f" exercise={json.dumps(exercise)}" if exercise else "")
            blocks.append(f"{header}\n{source}")
    return "\n\n".join(blocks) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("instructions", type=Path, help="Path to a *_instructions.md file")
    parser.add_argument("notebook", type=Path, help="Output path of the .py notebook")
    parser.add_argument("--reference", type=Path, help="Matching *_reference.py, to enable 'Peek solution'")
    args = parser.parse_args()

    reference = defined_functions(args.reference.read_text()) if args.reference else {}
    cells, solutions = [], []
    for cell_type, source in split_cells(args.instructions.read_text()):
        exercise = None
        if cell_type == "code" and "TODO" in source:
            # The exercise is named after the first function in the cell that has a reference version.
            exercise = next((name for name in defined_functions(source) if name in reference), None)
            if exercise:
                solutions.append(("code", reference[exercise], exercise))
        cells.append((cell_type, source, exercise))

    args.notebook.parent.mkdir(parents=True, exist_ok=True)
    args.notebook.write_text(to_percent(cells))
    print(f"Wrote {args.notebook} ({len(cells)} cells)")

    if solutions:
        solutions_path = args.notebook.parent / ".solutions" / args.notebook.name
        solutions_path.parent.mkdir(exist_ok=True)
        solutions_path.write_text(to_percent(solutions))
        print(f"Wrote {solutions_path} ({len(solutions)} solutions)")


if __name__ == "__main__":
    main()
