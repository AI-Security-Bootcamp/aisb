"""
Generate what participants get from the `*_solution.py` files: instructions, tests and Workspace labs.
"""

import argparse
import asyncio
import glob
import logging
import os
import subprocess
import sys
import tokenize
from pathlib import Path

import libcst as cst
from solution_cells import is_cell_format, parse_cells, render_instructions, render_lab, source_for_mode
from solution_parsing import build, build_reference_py, build_tests, warn_fixme

logging.basicConfig(level=logging.INFO)

SOLUTION_SUFFIX = "_solution.py"
# Files generated next to every solution file, and the lab some of them have.
GENERATED_SUFFIXES = ["_instructions.md", "_test.py"]
LAB_SUFFIX = "_workspace.py"
ALL_SUFFIXES = [*GENERATED_SUFFIXES, LAB_SUFFIX]
# What a solution file that is not valid (yet) raises.
BUILD_ERRORS = (SyntaxError, cst.ParserSyntaxError, tokenize.TokenError)
# Not generated, in spite of their names.
HAND_WRITTEN = {"7.3-gpu-rowhammer/smoke_test.py", "aisb_utils/build_instructions.py"}


def output_path(inpath: str, suffix: str) -> str:
    return inpath.removesuffix(SOLUTION_SUFFIX) + suffix


def generate(inpath: str) -> dict[str, str]:
    """The files generated from one solution file, as path -> content."""
    source = Path(inpath).read_text()
    # Warn about any FIXME comments present in the original source
    warn_fixme(source, inpath)
    instruction_path, test_path = (output_path(inpath, suffix) for suffix in GENERATED_SUFFIXES)
    test_name = os.path.basename(test_path)
    if not is_cell_format(source):
        instructions, tests = build(source, test_name)
        return {instruction_path: instructions, test_path: tests}
    solution = parse_cells(source)
    return {
        instruction_path: render_instructions(solution, test_name),
        test_path: build_tests(source, test_name),
        output_path(inpath, LAB_SUFFIX): render_lab(solution, os.path.basename(inpath), test_name),
    }


def needs_build(inpath: str, outpaths: list[str]):
    mod_in = os.stat(inpath).st_mtime
    for outpath in outpaths:
        if not os.path.exists(outpath):
            return True
        mod_out = os.stat(outpath).st_mtime
        if mod_in > mod_out:
            return True
    return False


def write_generated(path: str, content: str, mode: int = 0o444):
    """Write a generated file; `mode` makes it read-only, as it is not the file to edit."""
    if os.path.exists(path):
        # Temporarily make writable for editing
        os.chmod(path, 0o644)
    Path(path).write_text(content)
    os.chmod(path, mode)


def build_all(force=False, files: list[str] | None = None, reference=False) -> bool:
    """Build what is out of date (or everything, with `force`). Returns whether every file could be built."""
    if files is None:
        files = glob.glob("**/*_solution.py", recursive=True)
    for file in files:
        assert file.endswith(SOLUTION_SUFFIX)

    succeeded = True
    for inpath in files:
        outputs = [output_path(inpath, suffix) for suffix in GENERATED_SUFFIXES]
        if is_cell_format(Path(inpath).read_text()):
            outputs.append(output_path(inpath, LAB_SUFFIX))
        reference_file = output_path(inpath, "_reference.py")
        try:
            if needs_build(inpath, outputs) or force:
                print(f"Building: {inpath} -> {', '.join(outputs)}")
                for path, content in generate(inpath).items():
                    write_generated(path, content)
            if reference and (needs_build(inpath, [reference_file]) or force):
                print(f"Building: {inpath} -> {reference_file}")
                source = source_for_mode(Path(inpath).read_text(), "instructions")
                test_name = os.path.basename(output_path(inpath, "_test.py"))
                # Read and execute
                write_generated(reference_file, build_reference_py(source, test_name), 0o544)
        except BUILD_ERRORS as e:
            print(f"Syntax error in {inpath} - will not rebuild until next save.")
            print(e)
            succeeded = False
        except UnicodeDecodeError as e:
            print(f"Unicode error in {inpath} - will not rebuild until next save.")
            print(e)
            succeeded = False
    return succeeded


def check() -> bool:
    """Whether the committed generated files are what the solution files generate. Writes nothing."""
    tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.splitlines()
    solutions = [path for path in tracked if path.endswith(SOLUTION_SUFFIX)]
    expected: dict[str, str] = {}
    source_of: dict[str, str] = {}
    problems = []
    for inpath in solutions:
        try:
            outputs = generate(inpath)
        except BUILD_ERRORS as e:
            problems.append(f"{inpath} cannot be built: {e}")
            continue
        expected |= outputs
        source_of |= dict.fromkeys(outputs, inpath)
    stale = [path for path in expected if path not in tracked or Path(path).read_text() != expected[path]]
    for path in stale:
        problems.append(f"{path} is not what {source_of[path]} generates")
    for path in tracked:
        source = next((path.removesuffix(s) + SOLUTION_SUFFIX for s in ALL_SUFFIXES if path.endswith(s)), None)
        if source and path not in HAND_WRITTEN and source not in tracked:
            problems.append(f"{path} has no solution file; delete it, or add {source}")
        elif path.endswith(LAB_SUFFIX) and path not in expected and source in tracked:
            problems.append(f"{path} is not generated: {source} has no '# aisb:' header")
    print("\n".join(problems) or f"The files generated from {len(solutions)} solution files are up to date.")
    if stale:
        sources = " ".join(dict.fromkeys(source_of[path] for path in stale))
        print(f"\nTo fix, rebuild and commit the result:\n  ./build-instructions.sh --force {sources}")
    return not problems


async def watch_for_changes(interval_secs=2, files=None):
    """Watch and rebuild on input changes."""
    while True:
        build_all(files=files)
        await asyncio.sleep(interval_secs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*", help="Specific solution files to process (optional)")
    parser.add_argument(
        "--watch",
        "-w",
        action="store_true",
        help="Watch solution files for changes and rebuild automatically",
    )
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Force rebuild even if files are up to date",
    )
    parser.add_argument(
        "--reference",
        "-r",
        action="store_true",
        help="Generate reference files containing only SOLUTION blocks",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Write nothing; fail if a committed file is not what its solution file generates (used by CI)",
    )
    args = parser.parse_args()
    if args.check:
        sys.exit(0 if check() else 1)
    if args.watch:
        asyncio.run(watch_for_changes(files=args.files if args.files else None))
    elif not build_all(force=args.force, files=args.files if args.files else None, reference=args.reference):
        sys.exit(1)
