"""
Check the Workspace labs (`*_workspace.py`) with Workspace's own code.

Needs Workspace installed:

    pip install git+https://github.com/AI-Security-Bootcamp/aisb-workspace@main
    python aisb_utils/check_labs.py

CI runs this for the course, and Workspace's CI runs it on the course's current labs.
"""

import json
import re
import sys
from importlib.metadata import distribution
from pathlib import Path

from aisb_workspace.labfile import LabFile, LabFileError, parse_lab, serialize_lab
from aisb_workspace.labfile.solutions import extract_solutions

ROOT = Path(__file__).resolve().parents[1]

FENCED_CODE_RE = re.compile(r"^(\s*)(```|~~~).*?^\1\2", re.DOTALL | re.MULTILINE)
INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
# The target of a Markdown link or image, or of an HTML src or href.
LINK_RE = re.compile(r"""\]\(\s*([^)\s]+)|\b(?:src|href)=["']([^"']+)""")


def workspace_version() -> str:
    """The commit Workspace was installed from, or its version if it was not installed from git."""
    package = distribution("aisb-workspace")
    source = json.loads(package.read_text("direct_url.json") or "{}")
    commit = source.get("vcs_info", {}).get("commit_id")
    return f"commit {commit[:12]}" if commit else f"version {package.version}"


def problems_in(path: Path, version: str) -> list[str]:
    text = path.read_text(encoding="utf-8")
    try:
        lab = parse_lab(text)
    except LabFileError as error:
        return [f"Workspace at {version} cannot read it: {error}"]
    problems = []
    if serialize_lab(lab) != text:
        problems.append(f"saving it with Workspace at {version} would change it")
    return problems + _missing_solutions(path, lab) + _missing_files(path, lab)


def _missing_solutions(path: Path, lab: LabFile) -> list[str]:
    solutions_file = path.with_name(lab.settings.solutions or path.name.replace("_workspace.py", "_solution.py"))
    if not solutions_file.is_file():
        return [f"its solution file {solutions_file.name} does not exist"]
    solutions = extract_solutions(solutions_file.read_text(encoding="utf-8"))
    problems = []
    for cell in lab.cells:
        name, solution = cell.options.get("exercise"), cell.options.get("solution")
        if name is None or solution is False:
            continue
        if solution is None and name not in solutions:
            problems.append(f'exercise "{name}" has no reference solution in {solutions_file.name}')
        elif solution is not None and not (path.parent / solution).is_file():
            problems.append(f'the reference solution of exercise "{name}", {solution}, does not exist')
    return problems


def _missing_files(path: Path, lab: LabFile) -> list[str]:
    linked = set(lab.settings.files)
    for cell in lab.cells:
        if cell.cell_type != "markdown":
            continue
        text = INLINE_CODE_RE.sub("", FENCED_CODE_RE.sub("", cell.source))
        for match in LINK_RE.finditer(text):
            target = (match[1] or match[2]).split("#")[0]
            if target and not re.match(r"[a-z]+:", target):
                linked.add(target)
    return [f"{target} does not exist" for target in sorted(linked) if not (path.parent / target).exists()]


def main() -> int:
    version = workspace_version()
    print(f"Checking the labs with Workspace at {version}.")
    labs = sorted(ROOT.glob("*/*_workspace.py"))
    failed = False
    for path in labs:
        for problem in problems_in(path, version):
            failed = True
            print(f"{path.relative_to(ROOT)}: {problem}")
    if not labs:
        print("There are no labs to check.")
        return 1
    if not failed:
        print(f"All {len(labs)} labs are fine.")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
