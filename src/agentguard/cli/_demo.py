"""Command that runs the demo of ``examples/demo``."""

from __future__ import annotations

from pathlib import Path

import agentguard


def demo_directory() -> Path | None:
    """Return the files of the demo: part of a wheel, or ``examples/demo`` of a clone."""
    package = Path(agentguard.__file__).resolve().parent
    for directory in (package / "_demo", package.parents[1] / "examples" / "demo"):
        if (directory / "run_demo.py").is_file():
            return directory
    return None
