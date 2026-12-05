# Prerequisites

This bootcamp is intensive and fast-paced.  **The bootcamp does not teach programming or command-line basics**; you're expected to arrive with these skills already in place.

Complete the [prerequisites doc](https://docs.google.com/document/d/1z6a5HQhstpTxYKxjVo5oBzOOW9Yfs9Lt1swc4_pgQNo/edit?usp=sharing). Use the checks below to identify gaps.

## Assumed foundations

<details open>
<summary><b>🖥️ VS Code or Similar IDE</b></summary>

**Why this matters**: You'll use an IDE with Jupyter notebook support to run Python cells, debug code, and view markdown instructions.

**Minimum competency**:
- Open and navigate projects
- Run Python files and interactive cells (`# %%`)
- Use the integrated terminal
- Install and manage extensions
- Configure Python interpreters (select the right virtual environment)

**Self-test**:
- Can you open a folder, create a `.py` file, add a `# %%` cell, and run it?
- Do you know how to select a Python interpreter from your virtual environment?
- Can you use the built-in terminal and switch between multiple terminals?

**Resources**:
- [VS Code Python tutorial](https://code.visualstudio.com/docs/python/python-tutorial)
- Familiarize yourself especially with the [Python Interactive Window](https://code.visualstudio.com/docs/python/jupyter-support-py) feature of VS Code
- It's very good to learn and internalize keyboard shortcuts for quickly navigating VS Code.
</details>

<details open>
<summary><b>🐍 Python</b></summary>

**Why this matters**: Coding exercises are in Python. You'll write and debug code daily, and work with virtual environments.

**Minimum competency**:
- Write functions, classes, and use common data structures (lists, dicts, sets)
- Know how to [install packages with pip](https://realpython.com/what-is-pip/) and manage virtual environments (`venv` or `conda`)
- Import and use standard libraries (`os`, `sys`, `json`, `base64`, `hashlib`)
- Read and understand error messages and stack traces
- Debug code using print statements or a debugger

**Self-test**: 
- Can you write a function that reads a JSON file, processes the data (e.g., filter, transform), and writes results to a new file?
- Can you create a virtual environment, install packages from `requirements.txt`, and activate it in your IDE?
- Can you explain what `import` does and the difference between `from module import function` vs `import module`?

**Resources**:
- **Start here**: [Python official tutorial](https://docs.python.org/3/tutorial/) (sections 3-9)
- How to create and use virtual environments, at least to the degree described by the first two sections ("How Can You Work With a Python Virtual Environment?", "How Do You Enable a Venv in Your IDE?") from this [primer from Real Python](https://realpython.com/python-virtual-environments-a-primer/)
- Practice: Solve [easy LeetCode problems](https://leetcode.com/problemset/?difficulty=EASY) and try to solve them increasingly quickly

</details>

<details open>
<summary><b>🔧 Git & Version Control</b></summary>

**Why this matters**: You'll commit your work daily, collaborate with a partner, switch between branches, and pull updates from the main repository.

**Minimum competency**:
- Clone a repository
- Create branches and switch between them
- Stage changes, commit with meaningful messages, and push to remote
- Pull changes and handle basic merge conflicts
- Understand what `.gitignore` does

**Self-test** - You can skip this if you feel comfortable with:
- Cloning a repository
- Pulling new changes
- Creating and switching between branches
- Committing changes
- Pushing branches

**Resources**:
- [An Intro to Git and GitHub for Beginners](https://product.hubspot.com/blog/git-and-github-tutorial-for-beginners)
- Alternatively, you may find this [git cheat sheet](https://education.github.com/git-cheat-sheet-education.pdf) helpful

</details>

<details open>
<summary><b>Shell and SSH</b></summary>

**Self-check:** Connect using a supplied host, port, username, and SSH key; set the
key's permissions and distinguish local from remote commands.

**Reference:** [Remote-SSH guide](https://code.visualstudio.com/docs/remote/ssh#_connect-to-a-remote-host).

</details>

## Expected prior exposure

You can consult references during the labs. Each section's README lists its required background.

<details open>
<summary><b>Docker</b></summary>

**Self-check:** Identify the image and host mounts in a `docker run` command;
inspect a container with `docker ps` and `docker logs`.

**Reference:** [Running containers](https://docs.docker.com/engine/containers/run/).

</details>

<details open>
<summary><b>PyTorch</b></summary>

**Self-check:** Identify tensor shapes, devices, and dtypes; write and explain the
`zero_grad` → forward → loss → `backward` → `step` sequence.

**Required background:** the [PyTorch 60-Minute Blitz](https://docs.pytorch.org/tutorials/beginner/blitz/index.html).

</details>

## Self-Assessment Summary

<details open>
<summary>Self-Assessment Summary</summary>

Use this checklist to gauge your readiness:

- [ ] I can write and debug Python code with confidence
- [ ] I can use Git for version control (commit, push, branches)
- [ ] I have VS Code (or similar IDE) set up with Python support
- [ ] I can use a shell and connect to a remote host with SSH
- [ ] I can run and inspect a Docker container
- [ ] I can follow a PyTorch training loop
</details>

## Connection instructions

Use the [Day 0 guide](day0-setup/README.md#connecting-to-your-runpod-machine)
for RunPod access and each section's setup instructions for other environments.
