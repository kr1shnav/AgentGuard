"""Command that checks the installation."""

from __future__ import annotations

from dataclasses import asdict
from typing import Annotated

import typer

from agentguard import __version__
from agentguard.cli._common import JsonOption, database_url, echo, echo_json
from agentguard.diagnostics import CheckStatus, database_path, database_source, run_checks

_LABELS = {
    CheckStatus.OK: "OK",
    CheckStatus.INFO: "INFO",
    CheckStatus.WARNING: "WARN",
    CheckStatus.ERROR: "FAIL",
}


def doctor(
    ctx: typer.Context,
    imports: Annotated[
        bool, typer.Option("--imports", help="Also import the installed frameworks; slower.")
    ] = False,
    as_json: JsonOption = False,
) -> None:
    """Check Python, the packages, the integrations, and the database.

    It changes nothing and shows no credentials. The exit code is 1 if something
    must be fixed; warnings and missing optional packages do not count.
    """
    database = database_url(ctx)
    checks = run_checks(database, load_integrations=imports)
    ok = all(check.status is not CheckStatus.ERROR for check in checks)
    if as_json:
        path = database_path(database)
        echo_json(
            {
                "ok": ok,
                "version": __version__,
                "database": {"path": path and str(path), "source": database_source(database)},
                "checks": [asdict(item) for item in checks],
            }
        )
    else:
        for check in checks:
            echo(f"{_LABELS[check.status]:<4} {check.id}: {check.message}")
            if check.fix:
                echo(f"     Fix: {check.fix}")
        echo("No problems found." if ok else "Some checks failed.")
    if not ok:
        raise typer.Exit(1)


__all__ = ["doctor"]
