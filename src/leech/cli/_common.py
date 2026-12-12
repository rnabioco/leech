"""Shared pieces of the leech CLI: the root group and its helpers."""

import logging
from importlib.metadata import version as pkg_version

import rich_click as click

from leech.cli_config import configure_rich_click
from leech.logging_config import setup_logging

# Apply rich-click styling
configure_rich_click()


def _resolve_confound_token(confound: str | None, confound_config: str | None) -> str | None:
    """Collapse the two confound CLI surfaces into a single canonical token.

    ``--confound-config`` (a JSON/YAML file with exactly one confound, in the
    single-confound scope) takes precedence over the inline ``--confound``
    string. The result is a token string carried through the existing training
    plumbing and parsed by ``leech.confounds.parse_confound_token``.
    """
    if confound_config:
        from leech.confounds import load_confound_config

        specs = load_confound_config(confound_config)
        if len(specs) != 1:
            raise click.BadParameter(
                f"--confound-config must define exactly one confound, found {len(specs)}",
                param_hint="--confound-config",
            )
        return specs[0].to_token()
    return confound


class WorkflowGroup(click.RichGroup):
    """A rich-click group that lists subcommands in workflow order.

    Click sorts subcommands alphabetically by default, which scrambles the
    natural order of a pipeline (e.g. ``merge`` ahead of ``prepare``). Set
    ``command_order`` on the group to list commands in the order a user would
    run them; any command not named there falls back to definition order after
    the explicitly ordered ones.
    """

    command_order: tuple[str, ...] = ()

    def list_commands(self, ctx):
        ordered = [name for name in self.command_order if name in self.commands]
        rest = [name for name in self.commands if name not in self.command_order]
        return ordered + rest


DOCS_URL = "https://rnabioco.github.io/leech/"


@click.group(
    cls=WorkflowGroup,
    context_settings={"help_option_names": ["-h", "--help"]},
    epilog=f"Documentation: {DOCS_URL}",
)
@click.version_option(version=pkg_version("leech"), prog_name="leech")
def cli():
    """LEECH - Learning Enhanced Electrical Classifiers from Hanopore signals

    A workflow-based CLI for nanopore signal classification:

    • leech data     - Prepare and process training data
    • leech model    - Train and optimize models
    • leech eval     - Evaluate models
    • leech predict  - Run inference on new data
    """
    setup_logging(level=logging.INFO)


cli.command_order = ("data", "model", "eval", "predict")
