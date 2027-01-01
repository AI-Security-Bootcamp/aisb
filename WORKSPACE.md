# AISB Workspace

AISB Workspace is a browser interface for the labs. It shows one Python file as a notebook:
instructions, the code cells you run and complete, form fields for prompts and settings, and a
built-in AI assistant that explains before it fixes.

**Status: proof of concept, on this branch only.** The `*_instructions.md` workflow described in the
[README](README.md#completing-exercises) keeps working and is unchanged.

## Labs with a Workspace file

| Lab | Workspace file |
| --- | --- |
| Day 0: setup exercises | `day0-setup/day0_workspace.py` |
| 2.1: coding-agent attack surface | `2.1-coding-agents/section1_workspace.py` |
| 2.2: AI-control monitoring | `2.2-monitoring/section2_workspace.py` |
| 2.3: AI-control protocols | `2.3-control-protocols/section3_workspace.py` |
| 2.4: safety simulator (optional) | `2.4-safety-simulator/section4_workspace.py` |

## Installing

On bootcamp machines the instructors' setup installs Workspace. To install or update it yourself:

```bash
bash aisb_utils/install_workspace.sh
```

It installs into its own environment and adds an `aisb-workspace` command. By default it clones and
builds the public [aisb-workspace](https://github.com/AI-Security-Bootcamp/aisb-workspace) repository;
set `AISB_WORKSPACE_WHEEL` to a prebuilt wheel (a path or a URL) to install that instead. If the repository's `.env` holds an OpenRouter key, the built-in assistant uses it.

## Opening a lab

In a terminal on the machine that runs the lab (for 2.2 and 2.3, the Day 2 VM), from the repository root:

```bash
aisb-workspace                                        # choose a lab in the page
aisb-workspace 2.2-monitoring/section2_workspace.py   # or open one straight away
```

Open the address it prints (`http://localhost:8765/`) in your browser. On a remote machine, connect with
VS Code Remote-SSH first: VS Code forwards the port, so the address opens on your laptop. To move to
another lab, click the lab's title at the top of the page.

Workspace runs in the background: closing the terminal, or losing your SSH connection or the VS Code
window, does not stop it, nor the lab's Python and whatever a cell is running. Connect again (forward
the port again) and reload the page. Running `aisb-workspace` again, the next day or on your
partner's laptop, prints the address of the one that is running; it never starts a second one. It
keeps its address from one start to the next, also after the machine restarts (the lab's Python then
starts afresh).

```bash
aisb-workspace list   # this checkout's Workspaces, and whether they are running
aisb-workspace stop   # stop it: your lab is saved, its Python stops, the terminal session ends
```

The code runs in the Python environment set up for the machine (`python` in
`~/.config/aisb-workspace/config.toml`), else the one the lab names (`.venv-day2` for 2.2 and 2.3), else
the active one; `--python <interpreter>` overrides them all. The same file can fix the port, for
example `port = 8771`; without it, pairs sharing a machine each get a port of their own.

The lab file is your answer file: Workspace saves your work into it, and you commit it as described
under [Using git](README.md#using-git). Other local state goes to a `.aisb-workspace/` folder next to
the lab, which git ignores.

## The terminal

**Terminal** in the top bar (or Ctrl+`) opens a terminal at the bottom of the page, in the
repository's folder. It is a tmux session: closing the panel leaves it running, and the next time you
open the terminal it is there again; **End session**, or `aisb-workspace stop`, ends it. Shell snippets in
the labs have **Run** (runs them in the terminal) and **Paste** (puts them there to edit first). Run
only runs a command at the shell prompt: while a program such as `inspect view` runs in the
terminal, it pastes the command without running it and says so. Commands meant for your own laptop
have only **Copy**. The assistant can read the terminal, so you can ask it about what you see there;
commands it suggests come with the same buttons, and you decide whether to run them.

A server you start in the terminal, such as `inspect view`, opens in your browser without another
port forward. Workspace relays it at `http://<port>.localhost:<Workspace's port>/` (for example
`http://7575.localhost:8765/`), through the port you already forward for Workspace. A notice with
**Open** appears when the server starts, and clicking an address it prints in the terminal opens it
the same way. The ports button (⇄) in the top bar lists what is forwarded: remove a port there, or
add one for a server started elsewhere. This needs a browser that sends `*.localhost` names to your
own computer, as Chrome, Edge and Firefox do.

## Working with your partner, and with other tools

- **Both in one Workspace.** Each of you forwards the port and opens the same address (`aisb-workspace`
  prints it, whoever started it). You share the lab, its Python and the assistant's chat. The top bar shows who is connected and each person's name
  is on the cell they are in. Typing in the same cell is merged; undo and redo say who did what.
- **Each on your own.** **Copy this lab…** in the lab's menu writes a copy next to the lab
  (`section2_<name>_workspace.py`) and shows the command that opens it in a Workspace of your own,
  `aisb-workspace --name <name> <copy>`: its own address, Python, assistant and terminal. Run that
  command again to find it later, and `aisb-workspace stop <name>` to stop it. The top bar shows
  which Workspace a page belongs to. Files the lab writes next to itself, such as Day 2's `prompts/`
  and `logs/`, are shared with the original.
- **Editing the file elsewhere.** You can change the lab file in VS Code, with an agent, or with git
  while Workspace has it open. Workspace takes the change in, marks every changed cell ("Changed
  outside Workspace", with Revert), and says what changed, with Undo. While the file is not a valid
  lab, Workspace keeps what is on screen and saves again once it is.

## Without Workspace

A lab file is plain Python with `# %%` cells, so it also runs cell by cell in VS Code. To follow a
section's `*_instructions.md` instead, ignore its `*_workspace.py` and create the `day#_answers.py`
file the instructions ask for. Lab files are written by hand; `*_solution.py` stays the source of truth.
