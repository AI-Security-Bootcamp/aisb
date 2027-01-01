# AISB Workspace

AISB Workspace is a browser interface for the labs. It shows one Python file as a notebook:
instructions, the code cells you run and complete, form fields for prompts and settings, and a
built-in AI assistant that explains before it fixes.

Working in Workspace is one of [two ways to do the exercises](README.md#completing-exercises). The other is to
follow a section's `*_instructions.md` and paste its code into an answers file of your own.

A section can be done in Workspace if its folder has a `*_workspace.py` file: that is the lab. The section's
`README.md` has the command that opens it, and Workspace lists all labs.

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

It prints its address, such as `http://localhost:8765/`. The number is its port: usually 8765, but not
always. On a remote machine, forward that port to your laptop before you open the address. Run this on your laptop
and leave it running, with the port Workspace printed, and as `<host>` the machine's name in your SSH config
(`aisb` in the [setup guide](day0-setup/README.md#connecting-to-your-runpod-machine), `aisb-day2` for the Day 2 VM):

```bash
while true; do ssh -N -o ServerAliveInterval=15 -o ExitOnForwardFailure=yes -L <port>:localhost:<port> <host>; sleep 2; done
```

On Windows, in PowerShell:

```powershell
while ($true) { ssh -N -o ServerAliveInterval=15 -o ExitOnForwardFailure=yes -L <port>:localhost:<port> <host>; Start-Sleep 2 }
```

It connects again by itself when the connection drops; press Ctrl+C twice to stop it. If Workspace says that its
port has moved, stop it and start it with the new port. If you prefer VS Code's port forwarding, that works too.

To move to another lab, click the lab's title at the top of the page.

Workspace runs in the background: closing the terminal, or losing your SSH connection or the VS Code
window, does not stop it, nor the lab's Python and whatever a cell is running. Once you are connected again,
reload the page. Running `aisb-workspace` again, the next day or on your
partner's laptop, prints the address of the one that is running; it never starts a second one. It
keeps its address from one start to the next, also after the machine restarts (the lab's Python then
starts afresh).

```bash
aisb-workspace list   # this checkout's Workspaces: their addresses, and whether they are running
aisb-workspace stop   # stop it: your lab is saved, its Python stops, the terminal session ends
```

The code runs in the Python environment set up for the machine (`python` in
`~/.config/aisb-workspace/config.toml`), else the one the lab names (`.venv-day2` for 2.2 and 2.3), else
the active one; `--python <interpreter>` overrides them all. The same file can fix the port, for
example `port = 8771`; without it, pairs sharing a machine each get a port of their own.

### On the Day 2 VM

Sections 2.2 and 2.3 run on a separate VM, where Workspace is installed too.

1. Add the VM to your SSH config file, `~/.ssh/config`, with the IP address from the instructors and your usual SSH
   key. It is your Day 0 entry with a new name and IP address, and without the `Port` line:

   ```
   Host aisb-day2
       HostName {ip}
       User root
       IdentityFile {private-key-path}
       IdentitiesOnly yes
       PasswordAuthentication no
       StrictHostKeyChecking accept-new
   ```

2. Connect with `ssh aisb-day2` and start Workspace from the repository, which is in `~/aisb` there:

   ```bash
   cd ~/aisb
   aisb-workspace
   ```

3. On your laptop, forward the port it prints, as above, with `aisb-day2` as `<host>`. Then open the address.

The lab starts with setting up Git on the VM.

## Your answers

The first time you open a lab, such as `section2_workspace.py`, Workspace makes a copy next to it,
`section2_answers.py`, and opens that. Your code and written answers are saved there as you go. Opening the lab again
opens the same file. The top bar shows its name. Commit it as described under [Using git](README.md#using-git).

The lab itself stays as it was handed out. **Reset to original** in an exercise's menu puts the cell back to how
the lab has it.

If a file with that name is there already that Workspace did not make, it is left alone and Workspace says so: rename
it to do the lab in Workspace. This can happen on Day 0, where the answers file has the same name in both ways of
working.

Outputs and the assistant's chat are kept in a `.aisb-workspace/` folder next to the lab. They stay on the machine:
git ignores that folder.

### When a lab is updated

The instructors may fix a lab during the day. They will ask you to run this in the terminal, on the branch you are
working on:

```bash
git pull --no-rebase --no-edit --autostash origin main
```

Your answers do not change by themselves. Workspace says **This lab was updated** and you choose:

- **Ask the assistant to merge**: it makes the lab's changes in your answers and keeps your work. Each changed cell is
  marked, with a way to revert it.
- **Show changes**: what changed in the lab, to make the changes yourself. Then choose **I merged it**.
- **Not now**: hides the notice until the next update.

If it also says that tests or helper files changed, restart Python.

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
  (`section2_<name>_answers.py`) and shows the command that opens it in a Workspace of your own,
  `aisb-workspace --name <name> <copy>`: its own address, Python, assistant and terminal. Run that
  command again to find it later, and `aisb-workspace stop <name>` to stop it. The top bar shows
  which Workspace a page belongs to. Files the lab writes next to itself, such as Day 2's `prompts/`
  and `logs/`, are shared with the original.
- **Editing your answers elsewhere.** You can change your answers file (`*_answers.py`) in VS Code, with an
  agent, or with git while Workspace has it open. Workspace takes the change in, marks every changed cell
  ("Changed outside Workspace", with Revert), and says what changed, with Undo. While the file cannot be read
  as a lab, Workspace keeps what is on screen and saves again once it can. Leave the handed-out
  `*_workspace.py` as it is.

## Without Workspace

Your answers file is plain Python with `# %%` cells, so it also runs cell by cell in VS Code: if Workspace fails,
you can carry on there. To follow a section's `*_instructions.md` from the start instead, ignore its
`*_workspace.py` and create the file the instructions ask for.
