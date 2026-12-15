#!/usr/bin/env python3
"""Fail when the Python and native package release versions diverge."""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    cargo = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((root / "Cargo.lock").read_text(encoding="utf-8"))

    python_version = pyproject["project"]["version"]
    cargo_version = cargo["package"]["version"]
    locked = [
        package["version"]
        for package in lock["package"]
        if package["name"] == cargo["package"]["name"]
    ]
    if not re.fullmatch(r"\d+\.\d+\.\d+", python_version):
        print(f"invalid Python release version: {python_version}", file=sys.stderr)
        return 1
    if cargo_version != python_version or locked != [python_version]:
        print(
            "release versions diverge: "
            f"pyproject={python_version}, Cargo.toml={cargo_version}, Cargo.lock={locked}",
            file=sys.stderr,
        )
        return 1
    print(f"package versions: {python_version} (Python, native crate, lockfile)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
