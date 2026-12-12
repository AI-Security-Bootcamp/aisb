# PoC 2: custom notebook UI with a built-in Claude Code assistant

A small web app that looks like a notebook, keeps only the features an exercise
needs, and has Claude Code built in as an assistant that edits and runs cells
in the live notebook.

![The assistant's edit, shown as a diff next to its explanation](screenshots/review-diff.png)

## Run it

```bash
./run.sh
```

Then open http://127.0.0.1:8765. The first run creates a virtualenv, installs
the Python and npm dependencies, and builds the UI.

Requirements: Python 3.11+, Node 20+, and Claude Code logged in on the machine
(the assistant uses your local Claude Code credentials through the Claude Agent
SDK; there is no API key to configure).

`./run.sh` opens a working copy of the demo exercise in `workspace/`. To open
another notebook:

```bash
./run.sh path/to/notebook.py --solutions path/to/solutions.py
```

Other flags (`.venv/bin/python -m backend.server --help`): `--kernel-python`
to run cells in another environment, `--model`, `--no-file-tools`,
`--allow-file-edits`.

## What you get

**Notebook**

- Markdown cells rendered as instructions (headings, callouts, collapsible
  `<details>` hints, images, links); double-click to edit.
- Code cells with a real IPython kernel: streamed output, plots, HTML tables,
  coloured tracebacks, interrupt, restart, run all.
- Editing help answered by the kernel and a linter, with no separate language
  server: syntax highlighting, completion that knows live variables, hover
  docs (signature and docstring), and ruff diagnostics as squiggles.
- Every code cell shows its run state in the gutter and on its left edge: not
  run, ran, raised an error, or edited since it last ran.
- Errors lead with the one-line cause; the traceback sits underneath.
- `Shift+Enter` runs and advances, `Ctrl/Cmd+Enter` runs in place, `Tab`
  accepts a completion.
- Undo and redo for the whole notebook (top bar, or Ctrl+Z outside an
  editor): edits, deletions, moves and assistant changes. Deleting a cell also
  shows an Undo toast.
- Instruction cells that come with the notebook are locked: participants and
  the assistant cannot edit, move or delete them. `--authoring` unlocks them.
- **Run above** on every code cell runs all the code cells before it.
- Autosave to a plain `# %%` Python file. Light and dark theme.

**Assistant**

- Chat panel connected to Claude Code. It reads cells, edits them, inserts and
  deletes cells, and runs them in the same kernel the user uses.
- It helps in a fixed order: explain what the user needs to understand, then
  how to fix it, and edit the notebook only when asked to.
- Every action shows up twice: as a line in the chat trail ("Edited c05",
  "Ran c03, c05", each a link to the cell) and in the notebook itself.
- A cell the assistant changed gets a violet review bar with **Show changes**
  (diff), **Revert**, and **Keep**. The top bar counts cells still to review,
  jumps to the next one, and has **Keep all**.
- A few questions are offered next to a cell when they apply, not in the
  assistant panel: after a failure, "Why did this fail?", "What is this test
  checking?" and "I'm stuck: give me a hint"; on a passing exercise, "Review my
  solution", "Check my understanding", and any prompts the instructor attached
  (`prompts=[...]` on the cell's marker line). There is no shortcut that asks
  the assistant to do the work.
- **Follow** scrolls the notebook to whatever the assistant is touching.
- **Stop** interrupts the assistant and the running cell.
- The assistant is told which cell is focused and which cells the user edited
  since its last turn.
- If the assistant deletes one of your cells, the same Undo toast appears.

**Peek solution** (the extension)

- Exercise cells (`# %% exercise="name"`) have "Show reference solution" in
  their "more" menu when a solutions file is loaded. It offers a hint first,
  then reveals the reference answer below the cell, with "Copy into cell".
  `solution=false` on the marker line switches it off for that exercise.
- The assistant cannot see solutions: its tools do not expose them, and its
  file access is limited to the notebook's folder, which the solutions file is
  kept out of.

| | |
|---|---|
| ![Assistant at work](screenshots/agent-working.png) | ![Peek solution](screenshots/peek-solution.png) |
| ![Completion from the live kernel](screenshots/completion.png) | |

## How it works

```
 browser (React + CodeMirror 6)
    │  one WebSocket: operations up, events down
    ▼
 backend/server.py        FastAPI
    │
 backend/session.py       NotebookSession: the single source of truth
    ├── notebook.py       cells + `# %%` file format
    ├── kernel.py         one IPython kernel (jupyter_client)
    └── agent.py          Claude Code via the Claude Agent SDK
                           └── in-process MCP tools: list_cells, read_cells,
                               edit_cell, replace_in_cell, insert_cell,
                               delete_cell, run_cells, restart_kernel
```

The design choice that makes the assistant feel built in: the server owns the
notebook, and the agent's tools call the same `NotebookSession` methods the
browser does. An agent edit is therefore just another edit. It is applied to
the live document, broadcast to the UI, and recorded with its author, so the UI
can show a diff and a revert. Nothing is written behind the UI's back.

Claude Code is restricted to those notebook tools plus read-only file access
(`Read`, `Glob`, `Grep`) inside the notebook's folder. It has no shell and, by
default, no file writes: all code changes go through cells.

Roughly 1,400 lines of Python and 1,950 of TypeScript and CSS.

## Notebook file format

Jupytext "percent" format, so notebooks are ordinary Python files that diff
well and also open in VS Code, JupyterLab (with jupytext), and PoC 1:

```python
# %% [markdown]
# ### Exercise 1: ROC curve and AUC
# Implement `roc_curve`.

# %% exercise="roc_curve"
def roc_curve(scores, labels):
    ...
```

Outputs are not saved. A solutions file uses the same format, one cell per
exercise name.

`../tools/instructions_to_notebook.py` converts an existing AISB
`*_instructions.md` into this format (and, given a `*_reference.py`, builds the
matching solutions file). Section 2.2's instructions convert and render,
including images.

## Verified

Driven in headless Chromium against a real Claude Code session:

- Agent turns that read, edit, insert, run and delete cells, with the UI
  updating live; the demo's Exercise 1 and 2 solved and tested by the agent.
- Diff, revert, keep; stop mid-run; follow-up turns in the same conversation.
- The agent is refused when it tries to read the solutions file.
- Completion, hover docs, lint squiggles, peek solution, markdown editing,
  keyboard run-and-advance, page reload (state and chat persist), dark mode.
- A full participant walkthrough of the demo: attempting an exercise by hand,
  asking for a hint and a fix, letting the assistant complete all four
  exercises, then restart and "Run all" with every test passing.
- A fresh `./run.sh` from a clean copy of this folder, and reopening saved work.
- `--allow-file-edits`: edits inside the notebook folder allowed, outside refused.
- Saving round-trips the demo notebook byte for byte.

Not tested: browsers other than Chromium, Windows, and long sessions.

## Limitations

This is a proof of concept. Known gaps, roughly by importance:

- **One notebook, one user per server.** No file browser, no accounts. The
  server binds to 127.0.0.1 and rejects WebSocket connections from pages on
  other origins, but anyone who can reach the port can run code.
- **The solutions guard is not a security boundary.** The assistant cannot
  read the solutions file with its own tools, but code it runs in the kernel
  has the user's full file access.
- **Edits apply immediately.** The user reviews after the fact (diff, revert).
  There is no "propose, then approve" mode.
- **No ipywidgets**, no LaTeX rendering, and outputs are lost on restart.
- **Editor intelligence depends on the kernel.** Completion and hover fall
  back to static suggestions while a cell is running; there is no
  go-to-definition or rename. A real language server (for example basedpyright
  over CodeMirror's LSP client) is the next step if that matters.
- **Simultaneous edits to one cell**: if the user is typing in a cell at the
  moment the assistant rewrites it, the assistant's version wins.
- Chat history lives in server memory and is lost when the server stops.
- Exercises whose deliverable is a file (such as 2.2's prompt `.txt`) need
  `--allow-file-edits`; those edits are not shown in the notebook UI.
