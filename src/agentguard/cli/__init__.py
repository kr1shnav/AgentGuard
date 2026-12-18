"""Command-line interface for AgentGuard."""

import typer

app = typer.Typer(help="AgentGuard command-line interface.")


@app.callback()
def _main() -> None:
    """Provide the AgentGuard command-line interface."""
    return None


def main() -> None:
    """Run the AgentGuard CLI."""
    app()
