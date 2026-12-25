#!/usr/bin/env python3
"""CLI entrypoint for `python3 -m tools.beats`."""
from __future__ import annotations

from .runner import main

if __name__ == "__main__":
    raise SystemExit(main())
