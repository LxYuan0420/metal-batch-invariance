"""Validate the documentation categories and render help from the live CLI."""

import argparse

from mbi.cli import _parser
from mkdocs.config.defaults import MkDocsConfig
from mkdocs.exceptions import PluginError
from mkdocs.structure.files import File, Files
from mkdocs.structure.pages import Page

_QUADRANTS = ("tutorial", "how-to", "reference", "explanation")


def on_files(files: Files, *, config: MkDocsConfig, **_: object) -> None:
    """Publish numeric comparison rows only. Keep original measurements out of the site."""
    from scripts.leaderboard import leaderboard
    from scripts.leaderboard_view import render

    page = files.get_file_from_path("leaderboard/index.md")
    if page is None:
        raise PluginError("missing leaderboard/index.md")
    try:
        rows = leaderboard()
    except ValueError as exc:
        raise PluginError(str(exc)) from exc
    page.content_string = render(page.content_string, rows)
    for row in rows:
        files.append(
            File.generated(config, f"leaderboard/{row.sha256}.json", content=row.comparison_json())
        )


def on_page_markdown(markdown: str, *, page: Page, **_: object) -> str:
    """Check each page before rendering and append current help to the CLI reference."""
    if page.meta.get("quadrant") not in _QUADRANTS:
        raise PluginError(f"{page.file.src_uri}: declare a valid quadrant in the front matter")
    if page.file.src_uri == "dashboard/index.md":
        from scripts.dashboard import render

        return render(markdown)
    if page.file.src_uri != "reference/cli.md":
        return markdown

    parser = _parser()
    # argparse keeps the subcommand parsers on the subparsers action.
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    sections = []
    for command in (parser, *commands.choices.values()):
        sections.append(f"## `{command.prog}`\n\n```text\n{command.format_help().rstrip()}\n```")
    return "\n\n".join([markdown.rstrip(), *sections]) + "\n"
