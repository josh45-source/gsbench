"""Deprecated: gsbench was renamed to genopick. Use genopick.cli instead."""

from genopick.cli import *  # noqa: F403
from genopick.cli import app, gsbench_alias, main  # noqa: F401

if __name__ == "__main__":
    gsbench_alias()
