"""Jupyter Server / JupyterLab configuration for the notebook-agent PoC.

Loaded because `run.sh` points JUPYTER_CONFIG_DIR at this directory, so nothing
here touches the user's global Jupyter configuration.
"""

from pathlib import Path

c = get_config()  # noqa: F821 - injected by traitlets when loading the file

CONFIG_DIR = Path(__file__).resolve().parent

# --- Server -----------------------------------------------------------------
c.ServerApp.ip = "127.0.0.1"
c.ServerApp.port = 8888
c.ServerApp.port_retries = 0  # fail loudly instead of silently moving ports
c.ServerApp.open_browser = False

# Show the participant as "You" in the chat instead of Jupyter's random
# anonymous name (e.g. "Anonymous Valetudo").
from jupyter_server.auth import IdentityProvider, User  # noqa: E402


class SingleUserIdentity(IdentityProvider):
    """Every authenticated request belongs to the one local participant."""

    def generate_anonymous_user(self, handler) -> User:
        return User(username="participant", name="You", display_name="You", initials="Y", color=None)


c.ServerApp.identity_provider_class = SingleUserIdentity

# --- JupyterLab -------------------------------------------------------------
# `overrides.json` (default settings) and `page_config.json` (disabled
# extensions) are read from this directory instead of the venv.
c.LabApp.app_settings_dir = str(CONFIG_DIR / "lab-settings")
# Load `custom/custom.css` from JUPYTER_CONFIG_DIR.
c.LabApp.custom_css = True

# --- Agent (Jupyter AI) -----------------------------------------------------
# Messages that do not @-mention a persona go to Claude Code.
c.PersonaManager.default_persona_id = (
    "jupyter-ai-personas::jupyter_ai_acp_client::ClaudeAcpPersona"
)

# --- PoC extensions (kept in this directory, nothing is pip-installed) -------
# Frontend: a hand-written prebuilt labextension (auto-opens the agent chat,
# marks cells the agent touched, adds the "Show reference solution" button).
c.LabServerApp.extra_labextensions_path = [str(CONFIG_DIR / "labextensions")]

# Backend: the endpoint that serves reference solutions to that button.
import sys  # noqa: E402

sys.path.insert(0, str(CONFIG_DIR / "server_extension"))
c.ServerApp.jpserver_extensions = {"aisb_poc_server": True}

# The notebooks here are jupytext `.py` files, which Jupyter AI's stock guidance
# (written for `.ipynb`) does not cover: without this, the agent may edit the
# file on disk behind the open notebook instead of the live cells.
from jupyter_ai_acp_client.base_acp_persona import BaseAcpPersona  # noqa: E402

BaseAcpPersona.NOTEBOOK_EDITING_GUIDANCE = (
    "System note: The user is working in JupyterLab on Jupyter notebooks. "
    "Notebooks are either .ipynb files or jupytext percent-format .py files "
    "(cells separated by `# %%`), and they are open in the user's browser. "
    "To read, create, edit or run notebook cells, always use the Jupyter "
    "notebook MCP tools (for example get_active_notebook, read_notebook_cells, "
    "edit_cell, insert_cell, delete_cell, run_cell), so that the user sees "
    "every change and output live. Never modify an open notebook file with "
    "generic file-write/edit tools or shell commands: that changes the file "
    "behind the user's editor and the two copies then conflict. "
    "After editing a code cell, run it and check its output."
)

# --- Housekeeping -----------------------------------------------------------
# Keep Jupyter's checkpoint copies out of the exercise directory.
import os  # noqa: E402

_state_dir = Path(os.environ.get("AISB_POC_STATE_DIR", CONFIG_DIR.parent / ".state"))
_checkpoints_dir = _state_dir / "checkpoints"
_checkpoints_dir.mkdir(parents=True, exist_ok=True)
c.FileCheckpoints.root_dir = str(_checkpoints_dir)
