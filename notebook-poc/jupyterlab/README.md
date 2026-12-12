# PoC 1: JupyterLab with a built-in Claude Code agent

A stripped-down, restyled JupyterLab in which a chat panel drives **Claude Code
running locally**. The agent edits and runs cells of the notebook that is open
in the browser, so the participant sees every change and output live.

![The agent has solved Exercise 1 in the open notebook](screenshots/03-agent-done.png)

Nothing here is a fork: it is stock JupyterLab 4.6 plus [Jupyter AI 3](https://jupyter-ai.readthedocs.io/)
and jupytext, configured from this directory, with one small hand-written
extension for the parts configuration cannot reach.

## Run

```bash
./run.sh                  # opens ../examples
./run.sh /path/to/dir     # or any other notebook directory
```

The script creates `.venv` (with `uv`), installs `requirements.txt` and the
Node adapter from `package.json`, and starts JupyterLab on
<http://127.0.0.1:8888>. Open the URL with the token that Jupyter prints. Set
`JUPYTER_TOKEN=...` beforehand to choose the token yourself.

Requirements: `uv`, Node 22 with `npm`, and a logged-in `claude` CLI (2.1.328
or newer) on `PATH`.

The agent edits files. To try it without changing the example, run it on a copy:
`cp -r ../examples /tmp/ex && ./run.sh /tmp/ex`.

## What you get

| | |
|---|---|
| Notebook format | `# %%` percent-format `.py` files open as notebooks (jupytext) and are saved back as plain `.py` with no header added |
| Agent | Chat panel on the right, already open, answering as Claude Code |
| Live edits | The agent changes cells in the open notebook and runs them in its kernel; outputs appear without a reload |
| Visibility | Every tool call is listed in the chat (expandable to its arguments); cells the agent edited or ran are highlighted and keep a note such as "Agent edited 03:03 · ran 03:03" |
| Permissions | The chat toolbar (`...`) has Claude Code's mode switch. In *Manual* mode each notebook action asks "Allow? Yes / No" in the chat |
| Editing by hand | Normal JupyterLab cells: syntax highlighting, plus completion, hover docs and pyflakes diagnostics from a Python language server |
| Reference solutions | Exercise cells get a "Show reference solution" button |

| Agent limits | The agent works through the notebook tools only: no shell, no direct file edits, and no reading `.solutions/` |

More screenshots are in `screenshots/`.

## How it is put together

### Agent wiring

```
chat panel (jupyterlab-chat)
   │  message
   ▼
Jupyter AI "Claude" persona  ──ACP over stdio──▶  claude-agent-acp  ──▶  claude (local CLI)
                                                                            │ MCP over HTTP
   ┌────────────────────────────────────────────────────────────────────────┘
   ▼
jupyter-server-mcp (127.0.0.1:3001): read_notebook_cells, edit_cell, insert_cell, run_cell, ...
   │  Jupyter event
   ▼
browser: jupyterlab-ai-commands executes the change on the open notebook widget
```

- Jupyter AI 3 ships a Claude persona that speaks the [Agent Client Protocol](https://agentclientprotocol.com)
  to `claude-agent-acp` (npm, installed into `node_modules/`). `run.sh` sets
  `CLAUDE_CODE_EXECUTABLE` so the adapter starts the locally installed `claude`
  rather than the copy bundled with its SDK. Authentication, model choice and
  `CLAUDE.md` handling are Claude Code's own.
- Jupyter AI gives the agent an MCP server with notebook tools. Without
  real-time collaboration installed (the case here), these tools run as
  JupyterLab commands **in the browser tab**, on the live notebook model. That
  is why edits and outputs appear immediately and why this works unchanged for
  jupytext `.py` notebooks.
- `config/jupyter_server_config.py` makes Claude the default persona and
  replaces Jupyter AI's notebook guidance (written for `.ipynb`) with one that
  also covers `.py` notebooks, so the agent uses the notebook tools instead of
  editing the file behind the editor.

### Stripping and restyling

All of it is configuration; `run.sh` points Jupyter at this directory with
`JUPYTER_CONFIG_DIR`, `JUPYTER_DATA_DIR`, `JUPYTERLAB_SETTINGS_DIR` and
`JUPYTERLAB_WORKSPACES_DIR`, so the global Jupyter setup is untouched.

| File | Purpose |
|---|---|
| `config/lab-settings/page_config.json` | `disabledExtensions`: launcher, extension manager, debugger, running-sessions panel, property inspector, console, contextual help, log console, cell tags, workspaces UI, CSV/HTML viewers, news popup |
| `config/lab-settings/overrides.json` | Defaults: `.py` opens with the jupytext notebook viewer, chat panel on the right, no status bar, no Tabs/Settings/Help menus, trimmed notebook and cell toolbars, kernel starts without a dialog, autosave every 5 s, language-server hover and as-you-type completion |
| `config/custom/custom.css` | Theme variables and a few selectors: typography, a centred reading column, quiet cell chrome, styled blockquotes and `<details>` hints. Loaded through `c.LabApp.custom_css = True` |
| `config/jupyter_server_config.py` | Port and bind address, wiring of the files above, agent settings, and showing the participant as "You" in the chat |
| `config/claude-code-settings.json` | Claude Code deny rules (`Bash`, `Edit`, `Write`, `NotebookEdit`, reading `.solutions/`). `run.sh` copies it to `<notebook dir>/.claude/settings.json`, which is where Claude Code looks, unless a settings file already exists there |

JupyterLab was chosen over Notebook 7 because the chat panel needs a side area
next to the document and Jupyter AI targets JupyterLab.

### The two pieces of code

Configuration could not do four things, so there is one small extension:

- `config/labextensions/aisb-notebook-agent/static/remoteEntry.js` is a
  JupyterLab extension written by hand as a module-federation container, with
  **no build step**. It opens the agent chat at startup, marks cells the agent
  touches, adds the solution button, and works around a duplicate-tab bug
  (below).
- `config/server_extension/aisb_poc_server.py` serves one endpoint,
  `GET /aisb/solution?notebook=...&exercise=...`, for the solution button.

Solutions are read from `<notebook dir>/.solutions/<notebook file name>`, a
percent-format file whose cells carry the same `exercise="name"` metadata as
the exercise cells. Set `AISB_SOLUTIONS_DIR` to keep them somewhere else.

## Verified

Driven with Playwright in headless Chromium against a copy of `../examples`
(`verify/verify.js` reproduces the main flow):

- `monitoring_exercise.py` opens as a notebook, with the kernel started and the
  chat panel open.
- A chat message asking for Exercise 1 led the agent to call `edit_cell` and
  `run_cell`; the cell source changed, `✓ test_roc_curve passed` appeared, and
  the page did not reload. The saved file differs from the original only in
  that cell and is still plain percent format.
- In *Manual* mode the chat showed a permission prompt per notebook action and
  continued after "Yes".
- The solution button shows the matching cell from `.solutions/`.
- Completion, hover and an undefined-name diagnostic work in a code cell.
- Reloading the page restores the notebook (one tab) and the chat history.
- A participant-style walkthrough of the whole demo: a hand attempt at
  Exercise 1 that raised an error, the agent fixing it, a conceptual question,
  the agent completing Exercises 2 to 4, then *Kernel → Restart Kernel and Run
  All Cells* with every test passing. The saved file stayed plain percent
  format.
- With the deny rules in place the agent reported that it had no shell, was
  refused when reading `.solutions/`, and could still edit and run cells.
- A hand edit survives a page reload a few seconds later (autosave is 5 s).

## Not working, not done, and rough edges

- **The solutions guard is not a security boundary.** The deny rules stop the
  agent's own tools from reading `.solutions/`, but code it runs in the kernel
  has the participant's full file access. `AISB_SOLUTIONS_DIR` can move the
  solutions out of the notebook directory (not tested).
- **The deny rules block every file edit**, so an exercise whose deliverable
  is a file (for example a prompt `.txt`) needs `Edit` removed from
  `config/claude-code-settings.json`.
- **No revert for agent edits.** A cell the agent changed is highlighted, but
  the only way back is the editor's own undo.
- **Outputs are lost on reload.** A `.py` notebook stores no outputs, so after
  a page reload the cells must be run again (the kernel keeps its state).
- **No in-cell diff.** The agent's edit replaces the cell content. Jupyter AI
  bundles `jupyterlab-diff`, which can show an accept/reject diff, but its
  notebook tools switch it off (`showDiff: False` is hard-coded).
- **The agent needs the browser tab.** Its notebook tools act through the open
  page. With no tab open they fall back to editing an `.ipynb` on disk, which
  does not work for `.py` notebooks.
- **Cell runs are reported after 10 s at most.** A longer run keeps going in
  the kernel and the agent has to read the output afterwards.
- **Duplicate tabs.** After a reload JupyterLab reopens a `.py` notebook with
  the wrong viewer and the agent's first action then opens a second tab. The
  extension patches `app.commands.execute` to prevent it. This is a workaround,
  not a fix.
- **Files appear in the notebook directory**: `agent.chat` (the conversation;
  its directory is also the agent's working directory), `.virtual_documents/`
  (language server) and `__pycache__/`. Checkpoints are redirected to `.state/`.
- **Permission mode comes from the environment.** In the container used for
  testing the agent started in *Auto* mode and asked nothing. On another
  machine it may start in *Manual*. This PoC does not set it.
- **The MCP server on port 3001 has no authentication.** Any local process can
  drive the open notebook while the server runs. The port is fixed, so two
  instances cannot run side by side.
- **Cell ids are not stable.** Jupytext assigns new ids on each load, so the
  agent re-reads the notebook after a reload.
- A notebook shows as modified right after opening (the kernel adds metadata),
  so the browser may ask before leaving the page until autosave has run.
- The "Agent ran …" note on a cell stays after the participant re-runs it.
- Hover documentation opens whenever the pointer rests on code, which can
  cover what you are typing.
- The kernel is this PoC's own venv, which has only `matplotlib`. Real
  exercises need their dependencies in `requirements.txt` or a registered
  kernel from another environment.
- The solution panel is plain monospace text, not syntax highlighted.
- Only tested on Linux with Chromium, one user, one notebook.

## How far this approach goes

Configuration plus Jupyter AI covers the core requirement well: the hard part,
an agent acting on the live notebook with visible tool calls and permission
prompts, comes ready-made and is maintained upstream.

What it does not give is control over the experience. The chat panel's layout,
the tool-call rendering and the notebook tools' behaviour belong to Jupyter AI,
and the UI is still recognisably JupyterLab. The hand-written extension shows
both the escape hatch and its limit: it works, but without a build it cannot
import JupyterLab's packages, so it relies on duck typing, DOM insertion and
one monkeypatch.

A proper TypeScript labextension would be needed for: an in-cell diff with
accept/reject, a persistent "what the agent did" timeline, solution reveal with
syntax highlighting or copy-into-cell, a guided exercise layout (progress, one
exercise at a time), and a clean fix for the duplicate-tab problem. Dependency
pinning also matters: Jupyter AI 3 moves fast, and the pieces used here
(persona, MCP tools, browser commands) are spread over about ten packages.
