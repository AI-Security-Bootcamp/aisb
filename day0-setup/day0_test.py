# Allow imports from parent directory
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

import sys
from pathlib import Path
from aisb_utils import report
import requests
from typing import Callable
from dataclasses import dataclass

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
