"""
Solution files in cell format: the source of both the instructions and the AISB Workspace lab.

A solution file that starts with an `# aisb:` header is in cell format. Every part of it is a
cell, opened by a `# %%` line, in the format Workspace uses for labs (its docs/FILE-FORMAT.md),
plus the solution markers and the tags that say which of the two outputs a part belongs to.
CLAUDE.md describes the format for authors.

Workspace itself is not needed to build: this module writes labs exactly as Workspace would save
them, and check_labs.py verifies that.
"""

import ast
import io
import json
import re
import tokenize
from dataclasses import dataclass, field
from typing import Any, Literal

import libcst as cst

from solution_parsing import (
    SUMMARY_RE,
    TOC_MARKER,
    InstructionMaker,
    StripSolutions,
    StripTestFunctions,
)

# The two outputs, as named in `only="..."` and `<!-- only: ... -->`.
Mode = Literal["instructions", "workspace"]
MODES = ("instructions", "workspace")

HEADER_FENCE = "# ---"
CELL_OPTIONS = {"exercise", "solution", "prompts", "hide_code", "editable", "placeholder", "only"}

MARKER_RE = re.compile(r"# %%(?P<rest>\s.*|)$")
MARKDOWN_TAG_RE = re.compile(r"(^|\s)\[(markdown|md)\]$")
OPTION_RE = re.compile(r"(?<!\S)(\w+)=")
# A line of a cell that would read as a marker is stored with a backslash: `# \%% Notes`.
ESCAPABLE_MARKER_RE = re.compile(r"^# (\\*%%(\s.*|))$")
ESCAPED_MARKER_RE = re.compile(r"^# \\(\\*%%(\s.*|))$")
ONLY_RE = re.compile(r"\s*<!--\s*only:\s*(.*?)\s*-->\s*$")
END_RE = re.compile(r"\s*<!--\s*end\s*-->\s*$")
FORM_FIELD_RE = re.compile(r"\s*# @param\b.*$")
FORM_TEXT_RE = re.compile(r"\s*# @(markdown|title)\b")


class CellFormatError(SyntaxError):
    """The solution file breaks a rule of the cell format; the message says where and how."""


@dataclass
class Cell:
    kind: Literal["text", "code"]
    line: int  # of its `# %%` line, for messages
    title: str = ""
    options: dict[str, Any] = field(default_factory=dict)
    # Markdown for a text cell, Python for a code cell.
    source: str = ""


@dataclass
class SolutionCells:
    # The lines between the two `# ---` lines.
    header: list[str]
    cells: list[Cell]

    def for_mode(self, mode: Mode) -> list[Cell]:
        """The cells that `mode` shows, with the parts of their text that it shows."""
        cells = []
        for cell in self.cells:
            if cell.options.get("only", mode) != mode:
                continue
            options = {key: value for key, value in cell.options.items() if key != "only"}
            source = text_for_mode(cell, mode) if cell.kind == "text" else cell.source
            if cell.kind == "text" and not source and not options:
                continue  # all of its text is for the other mode
            cells.append(Cell(cell.kind, cell.line, cell.title, options, source))
        return cells


def is_cell_format(source: str) -> bool:
    """Whether a solution file is in cell format: it starts with a header that has `# aisb:`."""
    lines = source.splitlines()
    if not lines or lines[0].rstrip() != HEADER_FENCE:
        return False
    fences = [i for i, line in enumerate(lines) if line.rstrip() == HEADER_FENCE]
    return len(fences) > 1 and any(line.rstrip() == "# aisb:" for line in lines[: fences[1]])


# ---- reading ----------------------------------------------------------------------------------


def parse_cells(source: str) -> SolutionCells:
    """Read a solution file in cell format."""
    lines = source.splitlines()
    header_end = next(i for i, line in enumerate(lines) if i and line.rstrip() == HEADER_FENCE)
    try:
        ast.parse(source)
    except SyntaxError as error:
        raise CellFormatError(f"line {error.lineno} does not parse: {error.msg}") from None
    starts = _marker_lines(source)
    before = "\n".join(lines[header_end + 1 : starts[0] if starts else len(lines)])
    if before.strip():
        raise CellFormatError(f"line {header_end + 2}: text or code before the first '# %%' line")
    ends = [*starts[1:], len(lines)]
    cells = [_read_cell(lines[start:end], start + 1) for start, end in zip(starts, ends)]
    return SolutionCells(lines[1:header_end], cells)


def _marker_lines(source: str) -> list[int]:
    """Where cells start: the (zero-based) lines that are `# %%` comments, not text inside a string."""
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return [
        token.start[0] - 1
        for token in tokens
        if token.type == tokenize.COMMENT and token.start[1] == 0 and MARKER_RE.match(token.string)
    ]


def _read_cell(lines: list[str], line: int) -> Cell:
    title, is_text, options = _read_marker(lines[0], line)
    body = "\n".join(lines[1:]).strip("\n")
    if is_text:
        return Cell("text", line, title, options, _read_text(body, line))
    statements = _parse(body, line).body
    if any(_is_string(statement) for statement in statements):
        raise CellFormatError(f"line {line}: text in a code cell; give it a '# %% [markdown]' line of its own")
    return Cell("code", line, title, options, "\n".join(_unescape(text) for text in body.split("\n")))


def _read_marker(marker: str, line: int) -> tuple[str, bool, dict[str, Any]]:
    """Split a `# %%` line into its title, whether it has the [markdown] tag, and its options."""
    rest = marker.removeprefix("# %%").strip()
    first_option = OPTION_RE.search(rest)
    head = rest[: first_option.start()].rstrip() if first_option else rest
    options = _read_options(rest[first_option.start() :], line) if first_option else {}
    unknown = sorted(set(options) - CELL_OPTIONS)
    if unknown:
        raise CellFormatError(f"line {line}: unknown cell option {unknown[0]}=")
    if options.get("only", MODES[0]) not in MODES:
        raise CellFormatError(f'line {line}: only= must be "instructions" or "workspace"')
    title = MARKDOWN_TAG_RE.sub("", head)
    return title.strip(), title != head, options


def _read_options(text: str, line: int) -> dict[str, Any]:
    """Read `key=<JSON value>` pairs, as in `only="workspace" hide_code=true`."""
    decoder = json.JSONDecoder()
    options = {}
    while text:
        match = OPTION_RE.match(text)
        if not match:
            raise CellFormatError(f"line {line}: expected a cell option (key=value) at '{text}'")
        try:
            options[match[1]], end = decoder.raw_decode(text, match.end())
        except json.JSONDecodeError:
            raise CellFormatError(
                f"line {line}: the value of {match[1]}= must be JSON, such as \"text\", true or [\"a\", \"b\"]"
            ) from None
        text = text[end:].lstrip()
    return options


def _read_text(body: str, line: int) -> str:
    """The Markdown of a text cell, written as a triple-quoted string or as `# ` lines."""
    if all(not text or text.startswith("#") for text in body.split("\n")):
        return "\n".join(re.sub(r"^# ?", "", _unescape(text)) for text in body.split("\n"))
    module = _parse(body, line)
    if len(module.body) == 1 and _is_string(module.body[0]):
        string = module.body[0].body[0].value
        if module.code_for_node(string) == body.strip():
            # As written between the quotes: a backslash in Markdown is a backslash.
            return string.raw_value.strip("\n")
    raise CellFormatError(
        f"line {line}: a text cell holds either one triple-quoted string or only '# ' lines, and nothing else; "
        "code needs a '# %%' line of its own"
    )


def _parse(code: str, line: int) -> cst.Module:
    try:
        return cst.parse_module(code)
    except cst.ParserSyntaxError as error:
        raise CellFormatError(f"the cell at line {line} does not parse: {error.message}") from None


def _is_string(statement: cst.BaseStatement) -> bool:
    return (
        isinstance(statement, cst.SimpleStatementLine)
        and isinstance(statement.body[0], cst.Expr)
        and isinstance(statement.body[0].value, cst.SimpleString)
    )


def _unescape(line: str) -> str:
    return ESCAPED_MARKER_RE.sub(r"# \1", line)


def _escape(line: str) -> str:
    return ESCAPABLE_MARKER_RE.sub(lambda match: "# \\" + match[1], line)


# ---- what each mode shows ---------------------------------------------------------------------


def text_for_mode(cell: Cell, mode: Mode) -> str:
    """A text cell's Markdown without the lines meant for the other mode only.

    `<!-- only: workspace -->` and `<!-- only: instructions -->`, on lines of their own, start
    text for that mode; `<!-- end -->` ends it.
    """
    kept: list[str] = []
    only: str | None = None  # the mode of the block being read, if in one
    before_block = 0  # how many lines were kept when that block started
    skip_blank = False  # nothing of a block was kept, and a blank line is there already
    for line in cell.source.split("\n"):
        if match := ONLY_RE.match(line):
            if only is None:
                before_block = len(kept)
            only = match[1]
            if only not in MODES:
                raise CellFormatError(f"cell at line {cell.line}: unknown mode in '{line.strip()}'")
        elif END_RE.match(line):
            if only is None:
                raise CellFormatError(f"cell at line {cell.line}: '{line.strip()}' has no 'only:' line before it")
            only = None
            skip_blank = len(kept) == before_block and (not kept or not kept[-1].strip())
        elif only in (None, mode):
            if line.strip() or not skip_blank:
                kept.append(line)
            skip_blank = False
    if only is not None:
        raise CellFormatError(f"cell at line {cell.line}: '<!-- only: {only} -->' has no '<!-- end -->'")
    return "\n".join(kept).strip("\n")


def source_for_mode(source: str, mode: Mode) -> str:
    """The Python of a solution file without the cells meant for the other mode only, to run or extract from."""
    if not is_cell_format(source):
        return source
    parse_cells(source)  # its checks
    lines = source.splitlines(keepends=True)
    starts = _marker_lines(source)
    kept = lines[: starts[0]] if starts else lines
    for start, end in zip(starts, [*starts[1:], len(lines)]):
        options = _read_marker(lines[start].rstrip(), start + 1)[2]
        if options.get("only", mode) == mode:
            kept += lines[start:end]
    return "".join(kept)


def _participant_code(cell: Cell, test_file_name: str) -> str:
    """A code cell as participants get it: starter code for solutions, imports for tests."""
    original = _parse(cell.source, cell.line)
    extractor = StripTestFunctions(test_file_name)
    module = original.visit(StripSolutions()).visit(extractor)
    if original.body and not module.body:
        return ""  # only comments are left, about the code that was taken out
    test_import = f"from {extractor.module_name} import "
    body: list[cst.BaseStatement] = []
    after_import = False
    for statement in module.body:
        is_import = module.code_for_node(statement).startswith(test_import)
        if is_import and body and not after_import:
            # Where a test function was: as far from the code above as the function.
            statement = statement.with_changes(leading_lines=[cst.EmptyLine(indent=False)] * 2)
        body.append(statement)
        after_import = is_import
    return module.with_changes(body=body).code.strip("\n")


# ---- writing ----------------------------------------------------------------------------------


def render_instructions(solution: SolutionCells, test_file_name: str) -> str:
    """The `*_instructions.md` of a solution file, for working without Workspace."""
    maker = InstructionMaker()
    pieces: list[str] = [USE_WORKSPACE]
    code: list[Cell] = []  # adjacent code cells share one fenced block

    def flush_code() -> None:
        if code:
            pieces.append(f"```python\n{_join_cells(code)}\n```")
            code.clear()

    for cell in solution.for_mode("instructions"):
        if cell.kind == "code":
            source = _without_form(_participant_code(cell, test_file_name))
            if source:
                code.append(Cell("code", cell.line, source=source))
        elif not cell.options.get("editable"):  # an answer box: there is nowhere to write here
            flush_code()
            text = re.sub(r"^(\s*```\w+) no-run$", r"\1", cell.source, flags=re.MULTILINE)
            pieces.append(maker.add_text(text).strip("\n"))
    flush_code()
    return "\n\n".join(pieces).replace(TOC_MARKER, maker.dump_toc()) + "\n"


USE_WORKSPACE = "> Using AISB Workspace? Run `aisb-workspace` and choose this section there instead."


def render_lab(solution: SolutionCells, solution_file_name: str, test_file_name: str) -> str:
    """The `*_workspace.py` of a solution file, exactly as Workspace would save it."""
    cells = []
    for cell in solution.for_mode("workspace"):
        options = cell.options
        if cell.kind == "code":
            source = _participant_code(cell, test_file_name)
            if not source:
                continue
            if "exercise" not in options and (name := _exercise_name(cell)):
                options = {"exercise": name, **options}
        else:
            source = re.sub(rf"\n*{TOC_MARKER}\n*", "\n\n", cell.source).strip("\n")
            source = SUMMARY_RE.sub("</summary>\n\n", source)
            source = "\n".join(f"# {line}".rstrip() for line in source.split("\n")) if source else ""
        cells.append(Cell(cell.kind, cell.line, cell.title, options, source))
    header = "\n".join([HEADER_FENCE, *_lab_header(solution.header, solution_file_name), HEADER_FENCE])
    return f"{header}\n\n{_join_cells(cells)}\n"


def _lab_header(header: list[str], solution_file_name: str) -> list[str]:
    """The lab's header: what this file is, and the solution file's settings."""
    lab = solution_file_name.removesuffix("_solution.py")
    notice = [
        f"# # Handed-out lab for AISB Workspace. Open it with `aisb-workspace`; your work goes into {lab}_answers.py.",
        f"# # Without Workspace, use {lab}_instructions.md.",
        f"# # Generated from {solution_file_name}: authors edit that file, not this one.",
    ]
    if not any(re.match(r"#\s+solutions:", line) for line in header):
        title = next((i for i, line in enumerate(header) if re.match(r"#\s+title:", line)), header.index("# aisb:"))
        header = [*header[: title + 1], f"#   solutions: {solution_file_name}", *header[title + 1 :]]
    return notice + header


def _exercise_name(cell: Cell) -> str | None:
    """The function participants write in this cell: the one with a SOLUTION marker in it."""
    names = [
        statement.name
        for statement in ast.parse(cell.source).body
        if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef)
        and not statement.name.startswith("test_")
        and any(_is_solution_marker(node) for node in ast.walk(statement))
    ]
    if len(names) > 1:
        raise CellFormatError(
            f"the cell at line {cell.line} has {len(names)} exercises ({', '.join(names)}); give each its own cell"
        )
    return names[0] if names else None


def _is_solution_marker(node: ast.AST) -> bool:
    marker = node.test if isinstance(node, ast.If) else node.value if isinstance(node, ast.Expr) else None
    return isinstance(marker, ast.Constant) and marker.value == "SOLUTION"


def _without_form(code: str) -> str:
    """Code without the comments that make it a form in Workspace (`# @param`, `# @markdown`, `# @title`)."""
    lines: list[str | None] = list(code.split("\n"))
    for token in tokenize.generate_tokens(io.StringIO(code).readline):
        if token.type != tokenize.COMMENT:
            continue
        row, column = token.start[0] - 1, token.start[1]
        line = code.split("\n")[row]
        comment = FORM_FIELD_RE.sub("", token.string)
        if FORM_TEXT_RE.match(line):
            lines[row] = None
        elif comment != token.string:
            lines[row] = (line[:column] + comment).rstrip()
    return "\n".join(line for line in lines if line is not None).strip("\n")


def _join_cells(cells: list[Cell]) -> str:
    """Cells as they are stored, separated by the blank lines Workspace (and black) would leave."""
    text = ""
    for previous, cell in zip([None, *cells], cells):
        if previous:
            around_definition = _has_definition_at(previous, -1) or _has_definition_at(cell, 0)
            text += "\n" * (3 if around_definition else 2)
        marker = " ".join(
            [
                "# %%",
                *([cell.title] if cell.title else []),
                *(["[markdown]"] if cell.kind == "text" else []),
                *(f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in cell.options.items()),
            ]
        )
        text += "\n".join([marker, *(_escape(line) for line in cell.source.split("\n") if cell.source)])
    return text


def _has_definition_at(cell: Cell, position: Literal[0, -1]) -> bool:
    """Whether a code cell starts (0) or ends (-1) with a function or class."""
    if cell.kind == "text":
        return False
    statements = ast.parse(cell.source).body
    return bool(statements) and isinstance(
        statements[position], ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
    )
