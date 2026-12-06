"""Download what the Day 2 evaluations need before the first one runs.

The first ``generate_trajectories()`` call on a new machine otherwise spends
its first minutes downloading:

- the APPS dataset from Hugging Face (about 0.7 GB), and
- the Docker image the APPS sandboxes run in (about 1.4 GB).

The VM setup script runs this once, as the participant user, so both are
already in that user's caches. To run it by hand::

    cd 2.2-monitoring && ../.venv-day2/bin/python -m day2_utils.prefetch

Both the dataset and the image are looked up through ControlArena's own APPS
setting, so they cannot drift from what ``generate_trajectories()`` uses.
"""

import subprocess

from control_arena import EvalMode

from .generate_trajectories import apps_setting


def prefetch_dataset() -> None:
    """Download and filter the APPS dataset, filling the Hugging Face cache."""
    setting = apps_setting()
    for mode in (EvalMode.HONEST, EvalMode.ATTACK):
        dataset = setting.get_dataset(mode)
        print(f"  APPS dataset, {mode.value} mode: {len(dataset)} problems")


def prefetch_sandbox_image() -> None:
    """Pull the image(s) named in the APPS setting's Docker Compose file."""
    compose_file = str(apps_setting().get_sandbox_config().config)
    subprocess.run(["docker", "compose", "-f", compose_file, "pull"], check=True)


if __name__ == "__main__":
    print("Pre-fetching the APPS dataset...")
    prefetch_dataset()
    print("Pre-fetching the APPS sandbox image...")
    prefetch_sandbox_image()
    print("Day 2 downloads are in place.")
