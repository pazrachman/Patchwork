"""Patchwork command-line interface."""

from pathlib import Path

import typer
from dotenv import find_dotenv, load_dotenv

from . import __version__
from .llm import ModelError, chat
from .whole_file import ReplyFormatError, build_messages, parse_reply
from .workspace import Workspace, WorkspaceError

# Load .env before Typer reads options, so envvar defaults like PATCHWORK_MODEL work.
load_dotenv(find_dotenv(usecwd=True))

app = typer.Typer(
    help="Patchwork - a terminal coding agent that writes and edits code in a workspace folder.",
    add_completion=False,
)

BANNER = """
+------------------------------------------+
|  PATCHWORK  -  your terminal coding agent|
+------------------------------------------+"""


@app.callback()
def main() -> None:
    """Patchwork - your own coding harness."""


@app.command()
def run(
    workspace: Path = typer.Option(Path("demo"), "--workspace", "-w", help="Folder the model may read and change."),
    model: str = typer.Option(None, "--model", "-m", envvar="PATCHWORK_MODEL", help="OpenRouter model ID."),
) -> None:
    """Start an interactive session: type a request, Patchwork writes the file."""
    
    try:
        ws = Workspace(workspace)
    except WorkspaceError as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(1)

    if not model:
        model = typer.prompt("OpenRouter model ID")

    typer.secho(BANNER, fg=typer.colors.CYAN)
    typer.echo(f"Patchwork v{__version__} | model: {model} | workspace: {ws.root}")
    typer.echo("Type a request, or 'exit' to quit.\n")

    current_path = _find_current_file(ws)
    if current_path:
        typer.echo(f"Current file: {current_path}\n")

    while True:
        try:
            request = input("patchwork> ").strip()
        except (EOFError, KeyboardInterrupt):
            typer.echo()
            break
        if request.lower() in {"exit", "quit"}:
            break
        if not request:
            continue
        current_path = _handle_request(ws, model, request, current_path)


def _find_current_file(ws: Workspace) -> str | None:
    files = ws.source_files()
    return files[0] if len(files) == 1 else None


def _handle_request(ws: Workspace, model: str, request: str, current_path: str | None) -> str | None:
    current_content = ws.read(current_path) if current_path else None
    messages = build_messages(request, current_path, current_content)

    typer.echo("Thinking...")
    try:
        result = chat(messages, model)
        path, content = parse_reply(result.content)
        if current_path and path != current_path:
            typer.secho(f"Model renamed the file to {path}; keeping {current_path}.", fg=typer.colors.YELLOW)
            path = current_path
        written = ws.write(path, content)
    except (ModelError, ReplyFormatError, WorkspaceError) as exc:
        typer.secho(f"Failed: {exc}. No files were changed.", fg=typer.colors.RED)
        return current_path

    action = "Updated" if current_path else "Created"
    typer.secho(f"{action} {ws.relative(written)} ({len(content.splitlines())} lines)", fg=typer.colors.GREEN)
    typer.echo(_format_stats(result))
    return path


def _format_stats(result) -> str:
    def show(value, fmt="{}"):
        return fmt.format(value) if value is not None else "unavailable"

    return (
        f"  input tokens: {show(result.prompt_tokens)} | output tokens: {show(result.completion_tokens)} | "
        f"time: {result.elapsed:.1f}s ({result.attempts} attempt(s)) | cost: {show(result.cost, '${:.5f}')}\n"
    )


if __name__ == "__main__":
    app()
