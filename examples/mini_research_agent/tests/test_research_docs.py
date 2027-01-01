import re

from src.cli import app
from src.config import DEFAULT_MODEL, EXAMPLE
from typer.main import get_command
from typer.testing import CliRunner

from agentguard.cli import app as agentguard

README = (EXAMPLE / "README.md").read_text(encoding="utf-8")


def test_commands_and_options_exist() -> None:
    for program, cli in (("python -m src.cli", app), ("agentguard", agentguard)):
        lines = re.findall(rf"^uv run {re.escape(program)} (\S+)(.*)$", README, re.M)
        assert lines
        for name, rest in lines:
            command = get_command(cli).commands[name]
            known = {option for item in command.params for option in item.opts}
            assert set(re.findall(r"--[\w-]+", rest)) <= known, name
    for name in get_command(app).commands:
        assert f"src.cli {name}" in README
        assert CliRunner().invoke(app, [name, "--help"]).exit_code == 0


def test_model_and_files_are_right() -> None:
    assert f"`{DEFAULT_MODEL}` by default" in README
    for path in re.findall(r"`((?:src|data)/[\w./]*)`", README):
        assert (EXAMPLE / path).exists(), path
    for path in re.findall(r"\]\((?!https?:)([^)#]+)", README):
        assert (EXAMPLE / path).exists(), path
