Welcome to the [AI Security Bootcamp](https://www.aisb.dev/)! This repo contains the exercises and links to the reading material you will go through during the bootcamp.

**Suggested time:** 45–60 minutes

**Exercises:** [Open the participant setup instructions](day0_instructions.md)

### Setup

- Install [VS Code](https://code.visualstudio.com/) and confirm that you can access GitHub.
- Connect to your RunPod machine as described below.
- Complete the checks in the [participant setup instructions](day0_instructions.md) on the remote machine.

The Day 0 prerequisite check verifies your environment setup.

### Connecting to your RunPod machine

Most exercises run on a remote RunPod machine provided by the instructors. Day 2
uses a separate VM instead; see [Connecting to the Day 2 VM](#connecting-to-the-day-2-vm).
Set up VS Code to connect to the machine over SSH:

On your local machine

1. Install the [Remote - SSH](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-ssh)
   extension in VS Code.
2. Set correct permissions on the SSH key file given to you by the instructors.
   SSH clients refuse keys that are readable by other users.

   **Linux / macOS:**
   ```bash
   chmod 600 <private-key-path>
   ```

   **Windows** (PowerShell, run as your normal user, not as Administrator):
   ```powershell
   $key = "<private-key-path>"
   icacls $key /inheritance:r /grant:r "$($env:USERNAME):(R)"
   ```

3. Add the machine to your SSH config file, `~/.ssh/config` (on Windows:
   `C:\Users\{you}\.ssh\config`; create it if it does not exist). In VS Code,
   you can open it from the command palette (`Ctrl+Shift+P` on Linux/Windows
   or `Cmd+Shift+P` on macOS) with **Remote-SSH: Open SSH Configuration
   File...**. Add this entry, replacing `{ip}`, `{port}`, and
   `{private-key-path}` with the IP address, port, and **absolute** path to
   the SSH key given to you by the instructors:

   ```
   Host aisb
       HostName {ip}
       Port {port}
       User root
       IdentityFile {private-key-path}
       IdentitiesOnly yes
       PasswordAuthentication no
       StrictHostKeyChecking no
   ```

   If you are given a new machine, update only `HostName` and `Port`.

4. Test the connection with `ssh aisb` in the terminal. You should be able
   to login to the remote machine.

5. In VSCode, open the command palette (`Ctrl + Shift + P`)
   and select **Remote-SSH: Connect to Host...**,
   then pick `aisb`. VS Code will open a new window connected to the remote
   machine.

6. If prompted for the remote platform, select **Linux**.

   ![Select platform](resources/select-platform.png)
7. Once connected, open the folder `/workspace/aisb`.

   ![Open folder](resources/open-folder.png)
8. You also need to install the **Jupyter** extension on the remote
   server (VS Code shows an "Install in SSH" button for extensions that
   aren't installed remotely yet).

   ![Install Jupyter extension](resources/jupyter.png)

### Connecting to the Day 2 VM

The Day 2 sections ([2.2](../2.2-monitoring/section2_instructions.md) and
[2.3](../2.3-control-protocols/section3_instructions.md)) run on a separate virtual
machine, not on your RunPod machine. It has Docker, which 2.2 uses to run generated
code in sandbox containers, and its own Python environment, `.venv-day2`, because the
Day 2 packages conflict with the ones used on other days.

The instructors will give you the VM's IP address. Connect the same way as above, with
these differences:

1. Add a **second** entry to your SSH config, so the `aisb` entry for your RunPod
   machine stays as it is. Replace `{ip}` with the VM's IP address and
   `{private-key-path}` with the absolute path to the SSH key the instructors give you
   for the VM:

   ```
   Host aisb-day2
       HostName {ip}
       User participant
       IdentityFile {private-key-path}
       IdentitiesOnly yes
       PasswordAuthentication no
       StrictHostKeyChecking accept-new
   ```

   The VM uses the default SSH port, so there is no `Port` line.

2. Test the connection with `ssh aisb-day2`, then connect VS Code with
   **Remote-SSH: Connect to Host...** and pick `aisb-day2`.
3. Open the `aisb` folder in your home directory (`~/aisb`).
4. Install the **Jupyter** extension on the VM ("Install in SSH"), as on the RunPod
   machine.
5. Select the Day 2 interpreter: in the command palette, run
   **Python: Select Interpreter** and pick `.venv-day2/bin/python`. If it is not
   listed, choose **Enter interpreter path...** and browse to `.venv-day2/bin/python`
   inside `~/aisb`.
6. Check that `~/aisb/.env` exists. The instructors normally write the OpenRouter key
   there when they set up the VM. If the file is missing, copy `.env.example` to `.env`
   and add the key, as on Day 1.
7. The VM is a new machine, so set up git again before you commit. Run this in a
   terminal in `~/aisb`, replacing the placeholders:

   ```bash
   git config pull.rebase true
   git config --type bool push.autoSetupRemote true
   git config user.name "<your names>"
   git config user.email "<your email>"
   ```

   Your Day 2 answer files exist only on this VM. Commit and push them as described in
   [Using git](../README.md#using-git) before the end of the day.

## Prerequisites

Review the [prerequisites](../PREREQUISITES.md) to ensure you have the required skills and tools to complete the bootcamp. It includes a self-test for each required skill.

## In-person instructions
If you're attending the bootcamp in person, you will spend most of the days pair programming with your assigned partner on the exercises for the given day.

Before the first day, make sure you have completed the setup instructions below.


### Completing exercises
To view the instructions for a section, navigate to the respective directory (e.g., `1.1-llm-internals`) and open the `*_instructions.md` file located there. We recommend you open it in your IDE and view the markdown (right-click and select "Open Preview" in VS Code).

The recommended way to complete the exercises is to make a new `.py` file (suggested name: `day#_answers.py`) in the directory for the day.

The instructions will contain code snippets you need to complete. Add a new `# %%` line to your answers and paste the code snippet under that line. If you went through the setup instructions correctly (with VS Code), you should see "Run Cell" option above the `# %%` which will execute the code in a [Python Interactive Window](https://code.visualstudio.com/docs/python/jupyter-support-py#_jupyter-code-cells). The code snippets contain tests that should initially fail. Complete the TODOs in the code and run the cell until all the tests pass.

<details>
<summary>Using Python cells</summary>
If you add more code at the bottom of the file and follow it with another `# %%`, this will create another cell which can be run independently in the same session. Cells can be run many times and in any order you choose; the session will maintain variables and state until it is restarted.
</details>

### Using git
We recommend you save your progress for each day (the answer files you will create with your assigned partner) to a branch in this repo. This will make it possible for you to switch between computers you will use while pair programming, and make your solution available for you to reference later.

First, configure your git repo with:

```bash
git config pull.rebase true
git config --type bool push.autoSetupRemote true
```

**Every day in the morning**, make sure you have the latest version of the repo:
```bash
git checkout main
git pull
```

Make a branch for the day: `git checkout -b <branch name>`, where your branch name should follow the convention `day#/<name>-and-<name>`. For example, if Tamera and Edmund were pairing on the day 3 content, the command would be `git checkout -b day3/tamera-and-edmund`. If you share a first name with someone else in the program, use a unique nickname of your choice for disambiguation.

Create a new file for your answers (see [completing exercises](#completing-exercises) above) and work through the material with your partner.

As you work, commit changes to your branch and push them to the repo. To make and push a commit:

```bash
git add :/
git commit -m '<your commit message>'
git push
```

If you want to switch what computer you work on with your partner, they can check out the latest version of the branch with:

```bash
git fetch
git checkout <branch name>
git pull
```


### Testing your setup
If you'd like to try a sample exercise and test your setup, go ahead and complete [day0](day0_instructions.md)!
