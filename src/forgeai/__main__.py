"""Allows `python -m forgeai ...` as an alternative to the `forge` command."""

import sys

from forgeai.cli import main

sys.exit(main())
