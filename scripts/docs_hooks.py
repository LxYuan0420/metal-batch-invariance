"""Validate the documentation categories and render help from the live CLI."""

import argparse

from mbi.cli import _parser
from mkdocs.exceptions import PluginError
from mkdocs.structure.pages import Page

_QUADRANTS = ("tutorial", "how-to", "reference", "explanation")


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
