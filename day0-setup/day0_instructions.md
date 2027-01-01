> Using AISB Workspace? Open this section there instead.

# Day 0 — Optional setup exercises

After following the [setup guide](README.md), you can use these exercises to test
the environment and try the workflow of the labs. Skip them if you're comfortable
with the setup.

## Table of Contents

- [Content & Learning Objectives](#content--learning-objectives)
    - [Environment checks](#environment-checks)
    - [Save your answers](#save-your-answers)
- [Exercise 0.1: Create a file](#exercise-01-create-a-file)
    - [Common code](#common-code)
- [Exercise 0.2: Test Prerequisites](#exercise-02-test-prerequisites)
- [Exercise 0.3: Use requests library to make a GET request (optional)](#exercise-03-use-requests-library-to-make-a-get-request-optional)
- [Exercise 0.4: Git Workflow Practice](#exercise-04-git-workflow-practice)
    - [Instructions](#instructions)
    - [Expected Results](#expected-results)
- [Exercise 0.5: Get updates to the labs](#exercise-05-get-updates-to-the-labs)
- [Further Reading](#further-reading)

## Content & Learning Objectives

### Environment checks

> **Learning Objectives**
> - Verify the Python environment and repository Git settings
> - Confirm that you can run an answer file in the selected interpreter

### Save your answers

> **Learning Objectives**
> - Commit and push your answer file, and get updates to the labs

## Exercise 0.1: Create a file

> **Difficulty**: 1/5
> **Importance**: 5/5

Create a file named `day0_answers.py` in the `day0-setup` directory. This will be your answer file for this exercise.

### Common code
If you see a code snippet in the instruction file, copy-paste it into your answer file.

Keep the `# %%` line in the code snippet to make it a Python code cell.

```python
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
```

After you paste the code snippet above to your answer file, **run the cell to ensure it works** (typically Ctrl+Enter in VS Code).

## Exercise 0.2: Test Prerequisites

> **Difficulty**: 1/5
> **Importance**: 5/5

Run the code below to check the machine's Python version, required
packages, and Git settings.

```python
# %%
from day0_test import test_prerequisites


# Run the prerequisite checks
test_prerequisites()
```

## Exercise 0.3: Use requests library to make a GET request (optional)

> **Difficulty**: 1/5
> **Importance**: 2/5

In this exercise, you will use the `requests` library to make a GET request to the GitHub API and analyze a user's activity patterns.

1. Copy-paste the code snippet below into your `day0_answers.py` file. Keep the `# %%` line.
1. Run the cell below. The tests should fail with the default empty implementation.
1. Implement the `analyze_user_behavior` function. You can use the hints below.
1. Run the cell again to verify your implementation.

```python
# %%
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
```

<details>
<summary>Hint 1</summary><blockquote>

Use `requests.get()` to make the GET requests. The result object has a `.json()` method to parse the JSON response:

```python
user_response = requests.get(f"https://api.github.com/users/{username}")
user_data = user_response.json()
location = user_data.get("location")
```

</blockquote></details>

<details>
<summary>Hint 2</summary><blockquote>

Don't forget to handle error response, e.g.:

```python
if user_response.status_code != 200:
    return UserIntel(username=username, name=None, location=None, email=None, repo_names=[])
```

</blockquote></details>

<details>
<summary>Hint 3</summary><blockquote>

Here's the entire solution:

```python
# Get user info
user_response = requests.get(f"https://api.github.com/users/{username}")
if user_response.status_code != 200:
    # Return empty intel if user not found
    return UserIntel(username=username, name=None, location=None, email=None, repo_names=[])

user_data = user_response.json()

# Get user's repositories (sorted by most recently updated)
repos_response = requests.get(f"https://api.github.com/users/{username}/repos?sort=updated&per_page=5")
repo_names = []
if repos_response.status_code == 200:
    repos = repos_response.json()
    repo_names = [repo["name"] for repo in repos[:5]]  # Limit to 5 repos

return UserIntel(
    username=username,
    name=user_data.get("name"),
    location=user_data.get("location"),
    email=user_data.get("email"),
    repo_names=repo_names,
)
```

</blockquote></details>

## Exercise 0.4: Git Workflow Practice

> **Difficulty**: 1/5
> **Importance**: 2/5

Practice the git workflow you'll use throughout the bootcamp by running git commands directly.

### Instructions

Open a terminal in the repository root.

For self-study, use your fork as the push destination.

1. **Make sure you're on the main branch and have latest changes:**
   ```bash
   git checkout main
   git pull
   ```

2. **Create a test branch following bootcamp naming convention:**
   ```bash
   git checkout -b day0/yourfirstname
   ```
   Replace `yourfirstname` with your actual first name (e.g., `day0/alice`).

3. **Stage and commit your changes:**
   ```bash
   git add day0-setup/day0_answers.py
   git commit -m "Add Day 0 setup checks"
   ```

4. **Push your branch to the remote repository:**
   ```bash
   git push
   ```

### Expected Results

- ✅ All commands should run without errors
- ✅ You should see confirmation messages for each step
- If push is denied, check that the remote is your fork, or ask an instructor
  for access to the bootcamp repository.

## Exercise 0.5: Get updates to the labs

> **Difficulty**: 1/5
> **Importance**: 3/5

If the instructors fix a lab during the day, they will ask you to run this command. It brings the
fix into your day's branch and keeps your work, also what you have not committed yet. Try it now, on
the branch you just pushed:

```bash
git pull --no-rebase --no-edit --autostash origin main
```

It should end without an error, and `git push` should still work after it.

The instructions change, but not the code you have already pasted into your answer file. The
instructors will say which exercise changed and what to do.

## Further Reading
Complete the [prerequisites document](https://docs.google.com/document/d/1z6a5HQhstpTxYKxjVo5oBzOOW9Yfs9Lt1swc4_pgQNo/edit?usp=sharing) before arrival.
