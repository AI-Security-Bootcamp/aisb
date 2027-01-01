"""The generator for solution files in cell format: both outputs, and the mistakes it refuses."""

import pytest
import test_solutions
from build_instructions import generate
from solution_cells import CellFormatError, parse_cells, render_instructions, render_lab, source_for_mode
from solution_parsing import build_reference_py

HEADER = '# ---\n# aisb:\n#   title: "Day 9"\n#   python: .venv-day2\n# ---\n\n'


def instructions(body: str) -> str:
    return render_instructions(parse_cells(HEADER + body), "section1_test.py").partition("\n\n")[2]


def lab(body: str) -> str:
    text = render_lab(parse_cells(HEADER + body), "section1_solution.py", "section1_test.py")
    return text.split("# ---\n\n", 1)[1]


EXERCISE = '''# %% prompts=["Why?"]
@report
def double(x: int) -> int:
    """Double x."""
    if "SOLUTION":
        return x * 2
    else:
        # TODO: double it
        pass


@report
def test_double(solution):
    assert solution(2) == 4


test_double(double)
'''


def test_exercise_becomes_starter_code_in_both() -> None:
    code = '''@report
def double(x: int) -> int:
    """Double x."""
    # TODO: double it
    pass


from section1_test import test_double


test_double(double)
'''
    assert instructions(EXERCISE) == f"```python\n# %%\n{code}```\n"
    assert lab(EXERCISE) == f'# %% exercise="double" prompts=["Why?"]\n{code}'


@pytest.mark.parametrize(
    "solution_code",
    [
        'def secret():\n    "SOLUTION"\n    return LEAK',
        'def secret():\n    if "SOLUTION":\n        return LEAK',
        'def secret():\n    if "SOLUTION":\n        LEAK()\n    else:\n        pass',
        'if "SOLUTION":\n    LEAK()\nelse:\n    print()',
        'if "REFERENCE_ONLY":\n    LEAK()',
        'if "SKIP":\n    LEAK()',
        'if "TEST_FIXTURE":\n    key = LEAK\nelse:\n    key = "yours"',
        "def test_secret():\n    LEAK()",
    ],
)
def test_solutions_do_not_leak(solution_code: str) -> None:
    body = f"# %%\n{solution_code}\n"
    assert "LEAK" not in lab(body)
    assert "LEAK" not in instructions(body)


def test_cells_with_nothing_for_participants_are_left_out() -> None:
    body = '# %%\n# Use the reference prompt.\nif "REFERENCE_ONLY":\n    x = 1\n\n# %%\nx = 2\n'
    assert lab(body) == "# %%\nx = 2\n"
    assert instructions(body) == "```python\n# %%\nx = 2\n```\n"


QUOTED_TEXT = '''# %% [markdown]
r"""
## Title

Text with a \\backslash and `code`.

%% not a marker
<details>
<summary>Hint</summary>
Try it.
</details>
"""
'''
COMMENT_TEXT = """# %% [markdown]
# ## Title
#
# Text with a \\backslash and `code`.
#
# \\%% not a marker
# <details>
# <summary>Hint</summary>
# Try it.
# </details>
"""


def test_both_ways_of_writing_text_give_the_same_output() -> None:
    assert lab(QUOTED_TEXT) == lab(COMMENT_TEXT)
    assert instructions(QUOTED_TEXT) == instructions(COMMENT_TEXT)
    assert "\n# \\%% not a marker\n" in lab(QUOTED_TEXT)
    assert "\n%% not a marker\n" in instructions(QUOTED_TEXT)


def test_a_generated_text_cell_can_be_copied_back() -> None:
    assert lab(lab(QUOTED_TEXT)) == lab(QUOTED_TEXT)


MODES_TEXT = '''# %% [markdown]
"""
Before.

<!-- only: instructions -->
Create a file.

<!-- only: workspace -->
Run the form.

<!-- end -->
After.
"""
'''


def test_lines_for_one_mode() -> None:
    assert instructions(MODES_TEXT) == "Before.\n\nCreate a file.\n\nAfter.\n"
    assert lab(MODES_TEXT) == "# %% [markdown]\n# Before.\n#\n# Run the form.\n#\n# After.\n"


def test_text_left_out_leaves_one_blank_line() -> None:
    body = "# %% [markdown]\n# Before.\n#\n# <!-- only: workspace -->\n# Form.\n# <!-- end -->\n#\n# After.\n"
    assert instructions(body) == "Before.\n\nAfter.\n"


def test_cells_for_one_mode() -> None:
    body = '# %% only="workspace"\na = 1\n\n# %% only="instructions"\nb = 2\n\n# %%\nc = 3\n'
    assert lab(body) == "# %%\na = 1\n\n# %%\nc = 3\n"
    assert instructions(body) == "```python\n# %%\nb = 2\n\n# %%\nc = 3\n```\n"
    assert "b = 2" not in source_for_mode(HEADER + body, "workspace")
    assert "a = 1" not in source_for_mode(HEADER + body, "instructions")


FORM = '''# %% Settings hide_code=true
# @markdown The size of the run.

# Samples per run.
LIMIT = 50  # not too many  # @param {type: "integer", label: "Samples"}
NAME = "# @param"  # @param {type: "string"}
'''


def test_form_comments_are_for_the_lab_only() -> None:
    assert lab(FORM) == FORM
    assert instructions(FORM) == (
        '```python\n# %%\n# Samples per run.\nLIMIT = 50  # not too many\nNAME = "# @param"\n```\n'
    )


def test_what_only_the_lab_shows() -> None:
    body = """# %% [markdown]
# ## Ideas
#
# ```bash no-run
# ls
# ```

# %% [markdown] editable=true placeholder="Your answer"
"""
    assert lab(body) == body
    assert instructions(body) == "## Ideas\n\n```bash\nls\n```\n"


def test_table_of_contents_is_for_the_instructions_only() -> None:
    body = "# %% [markdown]\n# # Day 9\n#\n# <!-- toc -->\n#\n# ## Setup\n"
    assert lab(body) == "# %% [markdown]\n# # Day 9\n#\n# ## Setup\n"
    assert instructions(body) == "# Day 9\n\n## Table of Contents\n\n- [Setup](#setup)\n\n## Setup\n"


def test_lab_header_says_what_the_file_is() -> None:
    header = render_lab(parse_cells(HEADER), "section1_solution.py", "section1_test.py").splitlines()
    assert "section1_answers.py" in header[1] and "section1_instructions.md" in header[2]
    assert header[4:8] == [
        "# aisb:",
        '#   title: "Day 9"',
        "#   solutions: section1_solution.py",
        "#   python: .venv-day2",
    ]


def test_marker_in_a_string_does_not_start_a_cell() -> None:
    body = '# %%\ntext = """\n# %% not a cell\n"""\n'
    assert len(parse_cells(HEADER + body).cells) == 1


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("x = 1\n\n# %%\ny = 2\n", "before the first"),
        ('# %%\n"""\nText.\n"""\n', "text in a code cell"),
        ('# %% [markdown]\n"""\nText.\n"""\nx = 1\n', "nothing else"),
        ('# %% [markdown]\n# More.\n"""\nText.\n"""\n', "nothing else"),
        ("# %% hidden=true\nx = 1\n", "unknown cell option hidden="),
        ("# %% only=workspace\nx = 1\n", "must be JSON"),
        ('# %% only="vscode"\nx = 1\n', "only= must be"),
        ("# %% hide_code=true Settings\nx = 1\n", "expected a cell option"),
        ("# %% [markdown]\n# <!-- only: workspace -->\n# Text.\n", "has no '<!-- end -->'"),
        ("# %% [markdown]\n# Text.\n# <!-- end -->\n", "has no 'only:' line"),
        ("# %% [markdown]\n# <!-- only: vscode -->\n# Text.\n# <!-- end -->\n", "unknown mode"),
        ("# %%\ndef f(:\n", "does not parse"),
        (EXERCISE + "\n\ndef triple(x):\n    " + '"SOLUTION"\n    return x * 3\n', "2 exercises"),
    ],
)
def test_mistakes_are_refused(body: str, message: str) -> None:
    with pytest.raises(CellFormatError, match=message):
        lab(body)


def test_code_with_side_effects_for_one_mode() -> None:
    """Saving a prompt form happens in the lab, and never when the solution file runs."""
    body = '# %% only="workspace"\nif "SOLUTION":\n    pass\nelse:\n    save()\n'
    assert lab(body) == "# %%\nsave()\n"
    assert "save()" not in build_reference_py(source_for_mode(HEADER + body, "workspace"), "section1_test.py")


def test_generate_writes_a_lab_only_for_cell_format(tmp_path) -> None:
    old, new = tmp_path / "section1_solution.py", tmp_path / "section2_solution.py"
    old.write_text('# %%\n"""\n# Day 9\n"""\n# %%\nx = 1\n')
    new.write_text(HEADER + "# %%\nx = 1\n")
    assert [path.rsplit("_", 1)[1] for path in generate(str(old))] == ["instructions.md", "test.py"]
    assert [path.rsplit("_", 1)[1] for path in generate(str(new))] == ["instructions.md", "test.py", "workspace.py"]


def test_a_solution_that_changes_a_tracked_file_fails(tmp_path, monkeypatch) -> None:
    section = tmp_path / "9.1-section"
    section.mkdir()
    (section / "prompt.txt").write_text("TODO\n")
    solution = section / "section1_solution.py"
    solution.write_text('# %%\nopen("prompt.txt", "a").write("mine")\n')
    for command in (["init", "-q"], ["add", "."], ["-c", "user.name=a", "-c", "user.email=a@b", "commit", "-qm", "1"]):
        test_solutions.subprocess.run(["git", *command], cwd=tmp_path, check=True)
    monkeypatch.setattr(test_solutions, "PROJECT_ROOT", tmp_path)
    result = test_solutions.check_solution(solution, timeout=60)
    assert result.returncode == 0 and not result.ok
    assert result.changed_files == ("9.1-section/prompt.txt",)
