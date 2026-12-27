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

Paste the code below under a new `# %%` line and run it to check the machine's
Python version, required packages, and Git settings.
"""
# %%


def test_prerequisites():
    import subprocess
    import importlib.util
    import sys

    print("🔧 AI Security Bootcamp - Prerequisites Check")
    print("=" * 50)

    all_good = True

    # Check Python version
    def check_python_version() -> tuple[bool, str]:
        """Check that every day's pinned packages support this Python version."""
        version = sys.version_info
        current_version = f"{version.major}.{version.minor}.{version.micro}"
        is_valid = (3, 11, 5) <= version[:3] < (3, 13)
        return is_valid, current_version

    python_ok, python_version = check_python_version()
    status = "✅" if python_ok else "❌"
    print(f"{status} Python {python_version} {'(OK)' if python_ok else '(Need >= 3.11.5 and < 3.13)'}")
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

            # Check the settings from the setup guide (None: any value will do)
            settings = [
                ("pull.rebase", "true", "git config pull.rebase true"),
                ("push.autoSetupRemote", "true", "git config --type bool push.autoSetupRemote true"),
                ("user.name", None, 'git config user.name "YOUR NAME"'),
                ("user.email", None, 'git config user.email "YOUR GITHUB NOREPLY EMAIL"'),
            ]
            missing = False
            for setting, expected, command in settings:
                result = subprocess.run(["git", "config", setting], capture_output=True, text=True, timeout=5)
                value = result.stdout.strip()
                if not value or (expected and value.lower() != expected):
                    print(f"   💡 Configure with: {command}")
                    missing = True
            if missing:
                return False, "Git missing recommended configurations"

            return True, "Git properly configured"

        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False, "Git not found"

    git_ok, git_msg = check_git_configured()
    status = "✅" if git_ok else "❌"
    print(f"{status} Git: {git_msg}")
    if not git_ok:
        all_good = False

    # Check Python packages
    def check_required_packages() -> bool:
        """Check if the packages that Day 1 imports are installed."""
        required_packages = ["openai", "transformers", "dotenv"]
        missing = [package for package in required_packages if importlib.util.find_spec(package) is None]
        if missing:
            print(f"   💡 Not found: {', '.join(missing)}. Select the right interpreter, or run:")
            print("      pip install -r 1.1-llm-internals/requirements.txt")
        return not missing

    python_packages_installed = check_required_packages()
    if python_packages_installed:
        print("✅ Python packages for Day 1 are installed")
    else:
        all_good = False
        print("❌ Not all Python packages for Day 1 are installed")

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

1. Copy-paste the code snippet below into your `day0_answers.py` file.
2. Run the cell. The tests should fail with the default empty implementation.
3. Implement the `analyze_user_behavior` function. You can use the hints below.
4. Run the cell again to verify your implementation.
"""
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
        If the user doesn't exist: None for name, location, and email, and an empty list of repos.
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
        #    (email will be None: GitHub only shows it to logged-in users)
        # 3. Make another GET request to: https://api.github.com/users/{username}/repos?sort=updated&per_page=5
        # 4. Extract repository names (limit to 5)
        # 5. Return a UserIntel object with the gathered information
        pass


@report
def test_analyze_user_behavior(solution: Callable[[str], object]):
    """Test GitHub user analysis implementation."""
    # Get the real profile to compare with. The solution needs up to 4 more requests.
    response = requests.get("https://api.github.com/users/pranavgade20")
    assert int(response.headers.get("X-RateLimit-Remaining", 60)) >= 4, (
        "Without a login, GitHub answers 60 requests per hour and IP address. Too few are left, try again later."
    )
    profile = response.json()

    result = solution("pranavgade20")

    # Basic structure tests
    assert type(result).__name__ == "UserIntel", f"Expected UserIntel object, got {type(result)}"
    assert result.username == "pranavgade20", f"Username should be 'pranavgade20', got {result.username}"

    # Profile fields
    for field in ("name", "location"):
        value = getattr(result, field)
        assert value == profile[field], f"Expected {field} {profile[field]!r} for pranavgade20, got {value!r}"
    assert result.email is None or "@" in result.email, f"Expected None or an email address, got {result.email!r}"

    # Repository list tests
    assert isinstance(result.repo_names, list), f"repo_names should be list, got {type(result.repo_names)}"
    assert len(result.repo_names) <= 5, f"Should return at most 5 repos, got {len(result.repo_names)}"
    assert len(result.repo_names) > 0, "pranavgade20 should have at least some public repositories"

    # All repo names should be non-empty strings
    for repo_name in result.repo_names:
        assert isinstance(repo_name, str), f"Repo name should be string, got {type(repo_name)}"
        assert len(repo_name) > 0, "Repo names should not be empty"

    # Test with non-existent user
    nonexistent_result = solution("this_user_definitely_does_not_exist_12345")
    assert type(nonexistent_result).__name__ == "UserIntel", "Should return UserIntel even for non-existent users"
    assert nonexistent_result.username == "this_user_definitely_does_not_exist_12345"
    assert nonexistent_result.name is None, "Non-existent user should have None for name"
    assert nonexistent_result.location is None, "Non-existent user should have None for location"
    assert nonexistent_result.email is None, "Non-existent user should have None for email"
    assert nonexistent_result.repo_names == [], "Non-existent user should have empty repo_names"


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
   git push -u origin HEAD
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
