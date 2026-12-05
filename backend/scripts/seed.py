"""Thin CLI wrapper forwarding to mw_api.seeding."""

from __future__ import annotations

from mw_api.seeding import DEFAULT_MANIFEST_PATH, build_parser, main, seed_database

__all__ = ["DEFAULT_MANIFEST_PATH", "build_parser", "main", "seed_database"]

if __name__ == "__main__":
    raise SystemExit(main())
