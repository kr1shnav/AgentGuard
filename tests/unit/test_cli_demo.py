"""Parts of ``agentguard demo``. The command itself is executed in the end-to-end tests."""

import tomllib
from pathlib import Path

import agentguard
from agentguard.cli._demo import demo_directory

ROOT = Path(__file__).parents[2]
DEMO = ROOT / "examples" / "demo"


def test_finds_the_demo_of_a_clone() -> None:
    assert demo_directory() == DEMO


def test_finds_the_demo_of_a_wheel(tmp_path, monkeypatch) -> None:
    package = tmp_path / "site-packages" / "agentguard"
    package.mkdir(parents=True)
    monkeypatch.setattr(agentguard, "__file__", str(package / "__init__.py"))
    assert demo_directory() is None

    with (ROOT / "pyproject.toml").open("rb") as stream:
        wheel = tomllib.load(stream)["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert all((ROOT / source).is_dir() for source in wheel["only-include"])
    assert set(wheel["sources"]) == set(wheel["only-include"])
    installed = tmp_path / "site-packages" / wheel["sources"]["examples/demo"]
    installed.mkdir()
    (installed / "run_demo.py").touch()
    assert demo_directory() == installed.resolve()
