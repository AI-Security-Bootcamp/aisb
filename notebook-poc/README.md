# Notebook with a built-in coding agent: two proofs of concept

Both PoCs give a participant a notebook where instructions and code are mixed,
and a chat panel connected to **Claude Code running locally** that edits and
runs cells in the live notebook. They differ in how much of the interface we
own.

| | [PoC 1: configured JupyterLab](jupyterlab/) | [PoC 2: custom UI](custom/) |
|---|---|---|
| What it is | Stock JupyterLab 4 + Jupyter AI 3 + jupytext, configured from one folder, plus a ~290-line hand-written extension | A small FastAPI + React app (about 1,400 lines of Python, 1,950 of TypeScript and CSS) on top of a Jupyter kernel |
| Run | `cd jupyterlab && ./run.sh` → port 8888 | `cd custom && ./run.sh` → port 8765 |
| Agent wiring | Jupyter AI's Claude persona → ACP adapter → `claude`; notebook tools from Jupyter AI's MCP server, executed in the browser tab | Claude Agent SDK → `claude`; notebook tools defined in the server, acting on the server-side notebook |
| Agent edits appear live | Yes | Yes |
| Seeing what the agent did | Tool calls listed in the chat; touched cells highlighted with a note | Plain-language activity trail with links to cells; touched cells flash; "Follow" scrolls to them |
| Reviewing agent edits | No diff, no revert (editor undo only) | Per-cell diff, Revert, Keep, "Keep all", count of cells to review, undo for deleted cells |
| Limits on the agent | Claude Code deny rules: no shell, no file edits, no reading solutions | Only notebook tools plus read-only files in the notebook folder; opt-in file edits |
| Help while editing by hand | Language server: completion, hover, pyflakes diagnostics | Kernel completion and hover, ruff diagnostics (no separate language server) |
| Shortcuts to the agent | Type in the chat | Also Explain / Hint / Implement buttons and "Ask the assistant to fix this" on errors |
| Peek at reference solution | Button under exercise cells, plain text | Button on exercise cells, highlighted, "Copy into cell" |
| Removed features and styling | Extensions disabled, menus trimmed, custom CSS. Still recognisably JupyterLab | Only what was built exists; light and dark theme |
| Notebook format | `# %%` `.py` (jupytext) | `# %%` `.py` (same files) |
| After a page reload | Chat kept; outputs gone until cells are re-run | Chat, outputs and review state kept (until the server stops) |
| What you inherit for free | ipywidgets, all Jupyter output types, extensions, multi-notebook file browser | Nothing: each of those would have to be built |
| What you have to maintain | Pinned versions of about ten fast-moving packages, and workarounds for their behaviour | All of the code |

## Shared pieces

- `examples/monitoring_exercise.py`: a self-contained exercise in the style of
  section 2.2 (ROC and AUC, a rule-based monitor, safety at an audit budget,
  hardening against adaptive attacks). It needs no API key. Reference
  solutions are in `examples/.solutions/`.
- `tools/instructions_to_notebook.py`: converts an existing
  `*_instructions.md` into this notebook format, and builds a solutions file
  from a `*_reference.py`. Section 2.2's instructions convert and render in
  PoC 2, including images; running them needs the Day 2 environment.

## What was checked

Each PoC was driven in headless Chromium against a real Claude Code session,
through the whole demo as a participant would do it: attempt an exercise by
hand, hit an error, ask the agent to fix it, ask a question, let the agent
complete the remaining exercises, then restart the kernel and run everything.
Both end with every test passing. The issues found on the way were fixed; what
remains is listed in each PoC's README.

Not checked in either: browsers other than Chromium, macOS or Windows, several
participants on one machine, and sessions longer than a few minutes.

## Which one to build on

PoC 2 is the better base if the aim is an interface designed for agent-first
exercises. The features that made the walkthrough work well (review with diff
and revert, a hint that does not edit, error-to-agent in one click, the
activity trail) all needed control over the UI and over the agent's tools, and
PoC 1 could not provide them without a real TypeScript extension that
re-implements parts of Jupyter AI.

PoC 1 is the better base if staying inside the Jupyter ecosystem matters more
than the experience: it needs far less code of our own and supports widgets
and every output type today. Its cost is that the chat panel, the tool-call
display and the notebook tools belong to Jupyter AI, which is young and
changes quickly.

Either way, two things are unsolved and matter for real use:

- **Solutions are only hidden from the agent's own tools.** Code the agent
  runs in the kernel can read anything the participant can. Keeping solutions
  off the participant's machine, or sandboxing the kernel, is the real fix.
- **The agent runs code as the participant.** Neither PoC sandboxes the
  kernel.
