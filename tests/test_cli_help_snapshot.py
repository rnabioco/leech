"""``--help`` for ``leech`` and every group/command is pinned byte for byte.

Guards structural refactors of ``leech.cli`` (issue #506): a moved, renamed or
re-defaulted option shows up as a diff here. After an intentional CLI change,
regenerate with ``UPDATE_CLI_SNAPSHOTS=1 uv run pytest tests/test_cli_help_snapshot.py``.
"""

import os
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from leech.cli import cli

SNAPSHOT_DIR = Path(__file__).parent / "snapshots" / "cli_help"


def _walk(cmd, path):
    yield path
    if isinstance(cmd, click.Group):
        for name, sub in cmd.commands.items():
            yield from _walk(sub, [*path, name])


def _help(path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "100")
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("TERM", "dumb")
    result = CliRunner().invoke(cli, [*path, "--help"], terminal_width=100, prog_name="leech")
    assert result.exit_code == 0, result.output
    return result.output


def _name(path):
    return "_".join(["leech", *path]) + ".txt"


def test_snapshot_covers_every_command():
    expected = {_name(p) for p in _walk(cli, [])}
    if os.environ.get("UPDATE_CLI_SNAPSHOTS"):
        return
    assert {p.name for p in SNAPSHOT_DIR.glob("*.txt")} == expected


@pytest.mark.parametrize("path", list(_walk(cli, [])), ids=lambda p: " ".join(["leech", *p]))
def test_help_matches_snapshot(path, monkeypatch):
    text = _help(path, monkeypatch)
    snap = SNAPSHOT_DIR / _name(path)
    if os.environ.get("UPDATE_CLI_SNAPSHOTS"):
        snap.write_text(text)
    assert text == snap.read_text()
