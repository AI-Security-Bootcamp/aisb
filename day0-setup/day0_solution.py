# %%
"""
# Day 0 — Optional setup exercises
After following the [setup guide](README.md), you can use these exercises to test
the environment and try the Python-cell and Git workflow. Skip them if you're
comfortable with the setup.

<!-- toc -->

## Content & Learning Objectives
### Environment checks

> **Learning Objectives**
> - Verify the Python environment and repository Git settings
> - Confirm that you can run an answer file in the selected interpreter

### Save your answers

> **Learning Objectives**
> - Confirm that you can commit and push your answer file

## Exercise 0.1: Create a file
> **Difficulty**: 1/5
> **Importance**: 5/5

Create a file named `day0_answers.py` in the `day0-setup` directory. This will be your answer file for this exercise.

### Common code
If you see a code snippet in the instruction file, copy-paste it into your answer file.

Keep the `# %%` line in the code snippet to make it a Python code cell.
"""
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

# %%
"""
After you paste the code snippet above to your answer file, **run the cell to ensure it works** (typically Ctrl+Enter in VS Code).
"""
# %%
"""
## Exercise 0.2: Test Prerequisites
> **Difficulty**: 1/5
> **Importance**: 5/5

Copy and run the code below to check the machine's Python version, required
packages, and Git settings.
"""
# %%


def test_prerequisites():
    import subprocess
    import importlib
    import sys

    print("🔧 AI Security Bootcamp - Prerequisites Check")
    print("=" * 50)

    all_good = True

    # Check Python version
    def check_python_version() -> tuple[bool, str]:
        """Check if Python version is >= 3.11."""
        version = sys.version_info
        current_version = f"{version.major}.{version.minor}.{version.micro}"
        is_valid = version.major == 3 and version.minor >= 11
        return is_valid, current_version

    python_ok, python_version = check_python_version()
    status = "✅" if python_ok else "❌"
    print(f"{status} Python {python_version} {'(OK)' if python_ok else '(Need >= 3.11)'}")
    if not python_ok:
        all_good = False

    # Check Git
    def check_git_configured() -> tuple[bool, str]:
        """Check if git is installed and has basic configuration."""
        try:
            # Check if git is installed
            result = subprocess.run(["git", "--version"], capture_output=True, text=True, timeout=5)
            if result.returncode != 0:
                return False, "Git not installed"

            # # Check if user name is configured
            # result = subprocess.run(['git', 'config', 'user.name'], capture_output=True, text=True, timeout=5)
            # if result.returncode != 0 or not result.stdout.strip():
            #     return False, "Git user.name not configured"

            # # Check if user email is configured
            # result = subprocess.run(['git', 'config', 'user.email'], capture_output=True, text=True, timeout=5)
            # if result.returncode != 0 or not result.stdout.strip():
            #     return False, "Git user.email not configured"

            # Check if pull.rebase is set to true
            result = subprocess.run(["git", "config", "pull.rebase"], capture_output=True, text=True, timeout=5)
            if result.returncode != 0 or result.stdout.strip().lower() != "true":
                print("   💡 Configure with: git config pull.rebase true")
                return False, "Git missing recommended configurations"

            # Check if push.autoSetupRemote is set to true
            result = subprocess.run(
                ["git", "config", "push.autoSetupRemote"], capture_output=True, text=True, timeout=5
            )
            if result.returncode != 0 or result.stdout.strip().lower() != "true":
                print("   💡 Configure with: git config --type bool push.autoSetupRemote true")
                return False, "Git missing recommended configurations"

            return True, "Git properly configured"

        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False, "Git not found"

    git_ok, git_msg = check_git_configured()
    status = "✅" if git_ok else "❌"
    print(f"{status} Git: {git_msg}")
    if not git_ok:
        all_good = False
    #     if "not installed" in git_msg:
    #         print("   💡 Install Git from https://git-scm.com/downloads")
    #     else:
    #         print("   💡 Configure with: git config --global user.name 'Your Name'")
    #         print("   💡 Configure with: git config --global user.email 'your.email@example.com'")

    # Check Python packages
    def check_required_packages() -> bool:
        """Check if Python packages are installed."""
        required_packages = ["requests", "cryptography"]
        for package in required_packages:
            try:
                importlib.import_module(package)
            except ImportError:
                return False

        return True

    python_packages_installed = check_required_packages()
    if python_packages_installed:
        print("✅ Python requirements are installed")
    else:
        all_good = False
        print("❌ Not all Python packages are installed")

    # Final verdict
    print("\n" + "=" * 50)
    if all_good:
        print("🎉 All prerequisites satisfied! You're ready for the bootcamp!")
    else:
        print("⚠️  Some prerequisites are missing. Please install them before proceeding.")
        assert False, "Prerequisites check failed. Please fix the issues above."


# Run the prerequisite checks
test_prerequisites()
# %%
"""
## Exercise 0.3: Use requests library to make a GET request (optional)
> **Difficulty**: 1/5
> **Importance**: 2/5

In this exercise, you will use the `requests` library to make a GET request to the GitHub API and analyze a user's activity patterns.

1. Copy-paste the code snippet below into your `day0_answers.py` file. **Prepend it with `# %%` line to make it a code cell.**
2. Run the cell. The tests should fail with the default empty implementation.
3. Implement the `analyze_user_behavior` function. You can use the hints below.
4. Run the cell again to verify your implementation.
"""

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
    if "SOLUTION":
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
    else:
        # TODO: Return information about the given GitHub user
        # 1. Make a GET request to: https://api.github.com/users/{username}
        # 2. Extract name, location, and email from the response
        # 3. Make another GET request to: https://api.github.com/users/{username}/repos?sort=updated&per_page=5
        # 4. Extract repository names (limit to 5)
        # 5. Return a UserIntel object with the gathered information
        pass


@report
def test_analyze_user_behavior(solution: Callable[[str], object]):
    """Test GitHub user analysis implementation."""
    # A real GitHub user. The test passes the username in: use the `username` argument.
    call = "analyze_user_behavior('pranavgade20')"
    result = solution("pranavgade20")

    # Basic structure tests
    assert type(result).__name__ == "UserIntel", f"{call} should return a UserIntel, got {type(result).__name__}"
    assert result.username == "pranavgade20", (
        f"{call} returned username={result.username!r}; it should be the username it was called with"
    )

    # Name should be populated for this public user
    assert result.name is not None, f"{call} returned name=None, but this user has a name on GitHub"
    assert "Pranav" in result.name, (
        f"{call} returned name={result.name!r}; expected this user's GitHub name, which contains 'Pranav'"
    )

    # Repository list tests
    assert isinstance(result.repo_names, list), (
        f"{call} returned repo_names of type {type(result.repo_names).__name__}; expected a list"
    )
    assert len(result.repo_names) <= 5, f"{call} returned {len(result.repo_names)} repo names; expected at most 5"
    assert len(result.repo_names) > 0, f"{call} returned no repo names, but this user has public repositories"

    # All repo names should be non-empty strings
    for repo_name in result.repo_names:
        assert isinstance(repo_name, str) and repo_name, f"{call} returned a repo name {repo_name!r}; expected a name"

    # Test with non-existent user
    missing = "this_user_definitely_does_not_exist_12345"
    call = f"analyze_user_behavior({missing!r})"
    nonexistent_result = solution(missing)
    assert type(nonexistent_result).__name__ == "UserIntel", (
        f"{call} should return a UserIntel even for a user that does not exist, got {type(nonexistent_result).__name__}"
    )
    assert nonexistent_result.username == missing, (
        f"{call} returned username={nonexistent_result.username!r}; it should be the username it was called with"
    )
    for field in ("name", "location", "email"):
        value = getattr(nonexistent_result, field)
        assert value is None, f"{call} returned {field}={value!r}; expected None for a user that does not exist"
    assert nonexistent_result.repo_names == [], (
        f"{call} returned repo_names={nonexistent_result.repo_names!r}; expected [] for a user that does not exist"
    )


test_analyze_user_behavior(analyze_user_behavior)

"""
<details>
<summary>Hint 1</summary>

Use `requests.get()` to make the GET requests. The result object has a `.json()` method to parse the JSON response:

```python
user_response = requests.get(f"https://api.github.com/users/{username}")
user_data = user_response.json()
location = user_data.get("location")
```

</details>

<details>
<summary>Hint 2</summary>

Don't forget to handle error response, e.g.:

```python
if user_response.status_code != 200:
    return UserIntel(username=username, name=None, location=None, email=None, repo_names=[])
```

</details>

<details>
<summary>Hint 3</summary>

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
</details>
"""

# %%
"""
## Exercise 0.4: Git Workflow Practice
> **Difficulty**: 1/5
> **Importance**: 2/5

Practice the git workflow you'll use throughout the bootcamp by running git commands directly.

### Instructions

Open a terminal in the repository root. For self-study, use your fork as the
push destination.

1. **Make sure you're on the main branch and have latest changes:**
   ```bash
   git checkout main
   git pull
   ```

2. **Create a test branch following bootcamp naming convention:**
   ```bash
   git checkout -b day0/yourfirstname
   ```
   Replace `yourfirstname` with your actual first name (e.g., `day0/alice`)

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

"""
# %%
"""
## Further Reading
Complete the [prerequisites document](https://docs.google.com/document/d/1z6a5HQhstpTxYKxjVo5oBzOOW9Yfs9Lt1swc4_pgQNo/edit?usp=sharing) before arrival.
"""
