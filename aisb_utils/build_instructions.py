"""
Convert solution Python scripts containing triple-quoted Markdown strings to a Markdown document.
"""

import argparse
import asyncio
import glob
import io
import logging
import os
import sys

from libcst import ParserSyntaxError
from solution_parsing import build, build_reference_py

logging.basicConfig(level=logging.INFO)


def needs_build(inpath: str, outpaths: list[str]):
    mod_in = os.stat(inpath).st_mtime
    for outpath in outpaths:
        if not os.path.exists(outpath):
            return True
        mod_out = os.stat(outpath).st_mtime
        if mod_in >= mod_out:  # in a fresh clone both can have the same time
            return True
    return False


def build_instructions(inpath, instruction_path, test_path):
    # Build in memory first, so that a failed build leaves the old files alone
    instructions, tests = io.StringIO(), io.StringIO()
    instructions.name, tests.name = instruction_path, test_path  # build() uses the names
    with open(inpath, "r") as infile:
        build(infile, instructions, tests)
    for ro_file, output in [(instruction_path, instructions), (test_path, tests)]:
        if os.path.exists(ro_file):
            # Temporarily make writable for editing
            os.chmod(ro_file, 0o644)
        with open(ro_file, "w") as outfile:
            outfile.write(output.getvalue())
        # Make these files read-only
        os.chmod(ro_file, 0o444)


def build_reference(inpath, reference_path, test_path):
    if os.path.exists(reference_path):
        # Temporarily make writable for editing
        os.chmod(reference_path, 0o644)
    with (
        open(inpath, "r") as infile,
        open(reference_path, "w") as reference_file,
    ):
        build_reference_py(infile, reference_file, test_path)
    # Set reference file to read and execute (544)
    os.chmod(reference_path, 0o544)


# Solution files that failed to build, with the time of their last change: --watch waits for the next one
failed: dict[str, float] = {}


def build_all(force=False, files: list[str] | None = None, reference=False):
    if files is None:
        files = glob.glob("**/*_solution.py", recursive=True)
    for file in files:
        assert file.endswith("_solution.py")

    for inpath in files:
        instruction_file = inpath.replace("_solution.py", "_instructions.md")
        test_file = inpath.replace("_solution.py", "_test.py")
        reference_file = inpath.replace("_solution.py", "_reference.py")
        saved = os.stat(inpath).st_mtime
        if failed.get(inpath) == saved:
            continue
        try:
            if needs_build(inpath, [instruction_file, test_file]) or force:
                build_instructions(inpath, instruction_file, test_file)
            if reference and (needs_build(inpath, [reference_file]) or force):
                build_reference(inpath, reference_file, test_file)
        except (ParserSyntaxError, ValueError) as e:  # ValueError: not UTF-8, or a heading below ####
            print(f"Error in {inpath} - will not rebuild until next save.")
            print(e)
            failed[inpath] = saved


async def watch_for_changes(interval_secs=2, files=None, reference=False):
    """Watch and rebuild on input changes."""
    while True:
        build_all(files=files, reference=reference)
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
        help="Generate reference files: the whole section with every solution filled in",
    )
    args = parser.parse_args()
    if args.watch:
        asyncio.run(watch_for_changes(files=args.files if args.files else None, reference=args.reference))
    else:
        build_all(force=args.force, files=args.files if args.files else None, reference=args.reference)
        sys.exit(1 if failed else 0)
