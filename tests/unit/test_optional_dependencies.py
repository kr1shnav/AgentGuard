"""The SDK and the CLI must work without the packages of optional features."""

import subprocess
import sys

CODE = """
import sys
for name in ("fastapi", "starlette", "uvicorn"):
    sys.modules[name] = None  # An import now fails as if it was not installed.
import agentguard, agentguard.evaluation, agentguard.testing
from typer.testing import CliRunner
from agentguard.cli import app
assert CliRunner().invoke(app, ["--help"]).exit_code == 0
"""


def test_web_packages_are_optional() -> None:
    subprocess.run([sys.executable, "-c", CODE], check=True, timeout=60)
