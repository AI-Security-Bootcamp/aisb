#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

if [ -n "${VIRTUAL_ENV:-}" ]; then
    echo "Using activated virtual environment at '$VIRTUAL_ENV'"
elif [ -d ".venv" ]; then
    echo "Using existing virtual environment in '.venv/'"
    source .venv/bin/activate
else
    echo "Creating a virtual environment..."
    python3 -m venv .venv
    echo "Virtual environment created in '.venv/'"
    source .venv/bin/activate
fi

# The build needs only these three packages; the versions are those of requirements.txt.
if ! python -c "import black, libcst, termcolor" 2>/dev/null; then
    echo "Installing black, libcst and termcolor..."
    python -m pip install -q "black~=25.1.0" "libcst~=1.8.0" "termcolor~=3.1.0"
fi

PYTHONUTF8=1 python aisb_utils/build_instructions.py "$@"
