# Day 0 — Setup

Once you receive your SSH key and machine details, follow these steps before
your first lab. Make sure you can access GitHub.

For self-study, follow the [self-study setup](../README.md#self-study) instead.

### Connecting to your RunPod machine

Use these steps for the RunPod machine provided by the instructors. For other
lab hosts, follow the section's setup instructions.

On your local machine

1. Install [VS Code](https://code.visualstudio.com/) and its
   [Remote - SSH](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-ssh)
   extension.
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
       StrictHostKeyChecking accept-new
   ```

   For a replacement RunPod machine, update the connection details supplied by
   the instructors. Other lab hosts may also use a different user or key.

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
8. Install the **Python** and **Jupyter** extensions on the remote
   server (VS Code shows an "Install in SSH" button for extensions that
   aren't installed remotely yet).

   ![Install Jupyter extension](resources/jupyter.png)

9. Use **Python: Select Interpreter** in the command palette to select the
   machine's prepared Python environment: `/usr/bin/python3` (Python 3.11),
   which is usually already selected. The list may also show
   `/usr/bin/python3.10`, the operating system's own copy without PyTorch;
   don't pick it. If a cell fails with "No module named torch", select
   `/usr/bin/python3` again.

10. Open a terminal in VS Code and configure Git in the repository:

    ```bash
    cd /workspace/aisb
    git config pull.rebase true
    git config --type bool push.autoSetupRemote true
    git config user.name "YOUR NAME"
    git config user.email "YOUR GITHUB NOREPLY EMAIL"
    git remote set-branches origin "*"  # fetch all branches: this clone only knows main
    ```

    The repository is public, and so is the email in your commits. Use the noreply address GitHub gives you: turn on
    **Keep my email addresses private** in your [email settings](https://github.com/settings/emails) and copy the address shown there.

### Optional setup exercises

The [Day 0 exercises](day0_instructions.md) let you test the environment and try
the Python-cell and Git workflow. Skip them if you're comfortable with the setup.
