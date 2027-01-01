# ---
# aisb:
#   title: "Day 0 — Optional setup exercises"
#   solutions: day0_solution.py
#   files:
#     - day0_test.py
# ---

# %% [markdown]
# # Day 0 — Optional setup exercises
# After following the [setup guide](README.md), you can use these exercises to test
# the environment and try the Workspace and Git workflow. Skip them if you're
# comfortable with the setup.
#
# ## Content & Learning Objectives
# ### Working in Workspace
#
# > **Learning Objectives**
# > - Run and edit cells, and ask the assistant about code and errors
#
# ### Environment checks
#
# > **Learning Objectives**
# > - Verify the machine's Python environment and the repository's Git settings
#
# ### Save your answers
#
# > **Learning Objectives**
# > - Commit and push your lab file

# %% [markdown]
# ## Working in Workspace
#
# This page is your answer file, `day0-setup/day0_workspace.py`, shown as a notebook: instructions and code cells in one document. Your work is saved to that file as you go.
#
# - **Run a cell.** Every code cell has a Run button (or press Shift+Enter in it), and its output appears below the cell. All cells share one Python session, so run them from top to bottom.
# - **Edit code.** Type directly into a code cell and run it again. In exercise cells, `# TODO` comments say what to implement.
# - **Ask the assistant.** When something is unclear, ask the assistant to explain the code, an error message or a concept. Ask for an explanation before you ask for a fix: understanding is the point of the labs.
# - **Get unstuck.** Exercises have hints below them. An exercise's reference solution is under **Show reference solution** in its cell's menu; try the exercise first.
# - **Look around.** **Files** opens the files that come with the lab, such as its tests. Click the lab's title at the top to open another lab.
# - **Use the terminal.** **Terminal** in the top bar opens a terminal on the lab's machine. Shell commands in the labs have **Run** and **Paste** buttons for it. A server you start there, such as Day 2's log viewer, opens in your browser through Workspace: a notice offers **Open**, and the ports button (⇄) in the top bar lists it.
# - **It keeps running.** Workspace runs in the background: if your connection drops or you close the terminal you started it from, your Python session and whatever it is running carry on. Connect again and reload the page. `aisb-workspace` again prints its address; `aisb-workspace stop` stops it.
# - **Work with your partner.** You can both open the same Workspace: you see each other's names on the cells you are in, and typing in the same cell is merged. To try something on your own, use **Copy this lab…** in the lab's menu.
# - **Edit elsewhere too.** You can also change this file in VS Code, with an agent, or with git. Workspace takes such changes in and marks each changed cell, with a way to revert it.
#
# Some cells show a title or a form instead of their code. You can always reveal the code.

# %% [markdown]
# ## Exercise 0.1: Run your first cell
# > **Difficulty**: 1/5
# > **Importance**: 5/5
#
# The cell below imports what the later cells use, including `report` from the repository's
# `aisb_utils` package. **Run it:** it should print `It works!`. If an import fails, the lab is
# running in the wrong Python environment; ask an instructor.

# %%
import sys
from pathlib import Path

# Make the workspace root importable (so `from aisb_utils import report` works),
# regardless of how deeply this file is nested.
_root = next(p for p in Path(__file__).resolve().parents if (p / "aisb_utils").is_dir())
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from aisb_utils import report

# Common imports
import requests
from typing import Callable

print("It works!")

# %% [markdown]
# ## Exercise 0.2: Test Prerequisites
# > **Difficulty**: 1/5
# > **Importance**: 5/5
#
# Run the code below to check the machine's Python version, required
# packages, and Git settings.

# %%
from day0_test import test_prerequisites


# Run the prerequisite checks
test_prerequisites()

# %% [markdown]
# ## Exercise 0.3: Use requests library to make a GET request (optional)
# > **Difficulty**: 1/5
# > **Importance**: 2/5
#
# In this exercise, you will use the `requests` library to make a GET request to the GitHub API and analyze a user's activity patterns.
#
# 1. Run the cell below. The tests should fail with the default empty implementation.
# 2. Implement the `analyze_user_behavior` function. You can use the hints below.
# 3. Run the cell again to verify your implementation.

# %% exercise="analyze_user_behavior" prompts=["What does requests.get() return, and how do I read the JSON data from it?"]
from dataclasses import dataclass


@dataclass
class UserIntel:
    username: str
    name: str | None
    location: str | None
    email: str | None
    repo_names: list[str]


def analyze_user_behavior(username: str = "karpathy") -> UserIntel:
    """
    Analyze a user's GitHub activity patterns.
    This is the kind of profiling attackers might do for social engineering.

    Returns:
        The user's name, location, email, and 5 most recently updated repos.
    """
    # TODO: Return information about the given GitHub user
    # 1. Make a GET request to: https://api.github.com/users/{username}
    # 2. Extract name, location, and email from the response
    # 3. Make another GET request to: https://api.github.com/users/{username}/repos?sort=updated&per_page=5
    # 4. Extract repository names (limit to 5)
    # 5. Return a UserIntel object with the gathered information
    pass


from day0_test import test_analyze_user_behavior


test_analyze_user_behavior(analyze_user_behavior)

# %% [markdown]
# <details>
# <summary>Hint 1</summary>
#
# Use `requests.get()` to make the GET requests. The result object has a `.json()` method to parse the JSON response:
#
# ```python
# user_response = requests.get(f"https://api.github.com/users/{username}")
# user_data = user_response.json()
# location = user_data.get("location")
# ```
#
# </details>
#
# <details>
# <summary>Hint 2</summary>
#
# Don't forget to handle error response, e.g.:
#
# ```python
# if user_response.status_code != 200:
#     return UserIntel(username=username, name=None, location=None, email=None, repo_names=[])
# ```
#
# </details>
#
# <details>
# <summary>Hint 3</summary>
#
# The whole solution is under **Show reference solution** in the exercise cell's menu. Read
# it, close it, and write your own version.
#
# </details>

# %% [markdown]
# ## Exercise 0.4: Git Workflow Practice
# > **Difficulty**: 1/5
# > **Importance**: 2/5
#
# Practice the git workflow you'll use throughout the bootcamp by running git commands directly.
#
# ### Instructions
#
# Open the terminal with **Terminal** in the top bar (or Ctrl+\`): it starts in the repository
# root, and keeps running when you close it. Each command below has **Run**, which runs it in
# the terminal; **Paste** puts it there for you to edit first, as in step 2. You can also type in
# the terminal directly. For self-study, use your fork as the push destination.
#
# 1. **Make sure you're on the main branch and have latest changes:**
#    ```bash
#    git checkout main
#    git pull
#    ```
#    Your lab file is tracked by git, so your edits from Exercise 0.3 are uncommitted changes and
#    `git pull` refuses to rebase over them ("You have unstaged changes"). If that happens, run
#    `git pull --autostash` instead.
#
# 2. **Create a test branch following bootcamp naming convention:**
#    ```bash
#    git checkout -b day0/yourfirstname
#    ```
#    Replace `yourfirstname` with your actual first name (e.g., `day0/alice`): use **Paste**, edit
#    the name in the terminal, then press Enter.
#
# 3. **Stage and commit your changes:**
#    ```bash
#    git add day0-setup/day0_workspace.py
#    git commit -m "Add Day 0 setup checks"
#    ```
#
# 4. **Push your branch to the remote repository:**
#    ```bash
#    git push
#    ```
#
# ### Expected Results
#
# - ✅ All commands should run without errors
# - ✅ You should see confirmation messages for each step
# - If push is denied, check that the remote is your fork, or ask an instructor
#   for access to the bootcamp repository.

# %% [markdown]
# ## Further Reading
# Complete the [prerequisites document](https://docs.google.com/document/d/1z6a5HQhstpTxYKxjVo5oBzOOW9Yfs9Lt1swc4_pgQNo/edit?usp=sharing) before arrival.
