"""Tiny Jupyter Server extension for the notebook-agent PoC.

Adds one endpoint used by the "Show reference solution" button:

    GET <base_url>/aisb/solution?notebook=<path>&exercise=<name>

The solutions for `<notebook>` live in a jupytext percent-format file with the
same file name inside the solutions directory. A solution cell is matched to an
exercise cell through the `exercise` cell metadata:

    # %% exercise="roc_curve"

The solutions directory defaults to `<notebook dir>/.solutions` and can be moved
out of the agent's working tree with the AISB_SOLUTIONS_DIR environment variable.
"""

import json
import os
from pathlib import Path

import jupytext
import tornado.web
from jupyter_server.base.handlers import APIHandler
from jupyter_server.utils import url_path_join


class SolutionHandler(APIHandler):
    """Return the reference solution of one exercise cell as JSON."""

    @tornado.web.authenticated
    def get(self):
        notebook = self.get_query_argument("notebook")
        exercise = self.get_query_argument("exercise")

        solutions_dir: Path = self.settings["aisb_solutions_dir"]
        solution_file = (solutions_dir / notebook).resolve()
        # Refuse paths that escape the solutions directory (e.g. "../x").
        if not solution_file.is_relative_to(solutions_dir.resolve()):
            raise tornado.web.HTTPError(400, "Invalid notebook path")
        if not solution_file.is_file():
            raise tornado.web.HTTPError(404, f"No solutions file for {notebook}")

        solutions = jupytext.read(solution_file)
        for cell in solutions.cells:
            if cell.metadata.get("exercise") == exercise:
                self.finish(json.dumps({"exercise": exercise, "source": cell.source}))
                return
        raise tornado.web.HTTPError(404, f"No solution for exercise {exercise!r}")


def _jupyter_server_extension_points():
    return [{"module": "aisb_poc_server"}]


def _load_jupyter_server_extension(serverapp):
    default_dir = Path(serverapp.root_dir) / ".solutions"
    solutions_dir = Path(os.environ.get("AISB_SOLUTIONS_DIR", default_dir))
    serverapp.web_app.settings["aisb_solutions_dir"] = solutions_dir

    route = url_path_join(serverapp.web_app.settings["base_url"], "aisb", "solution")
    serverapp.web_app.add_handlers(".*$", [(route, SolutionHandler)])
    serverapp.log.info(f"aisb_poc_server: serving reference solutions from {solutions_dir}")
