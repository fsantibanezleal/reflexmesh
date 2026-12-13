"""Reject contaminated or incomplete Reflexmesh wheel archives."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def audit(wheel: Path) -> dict[str, object]:
    if not wheel.is_file() or wheel.suffix != ".whl":
        raise ValueError("wheel must be an existing .whl file")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
    contaminated = [
        name for name in names if "__pycache__/" in name or name.endswith((".pyc", ".pyo"))
    ]
    if contaminated:
        raise AssertionError(f"wheel contains Python cache artifacts: {contaminated[:10]}")
    required = {
        "reflexmesh/learning/hazard.py",
        "reflexmesh/policies/volatility.py",
        "reflexmesh/native-source.json",
    }
    missing = sorted(required.difference(names))
    if missing:
        raise AssertionError(f"wheel omits required runtime modules or lineage: {missing}")
    extensions = [
        name
        for name in names
        if name.startswith("reflexmesh/_native") and name.endswith((".pyd", ".so"))
    ]
    if len(extensions) != 1:
        raise AssertionError(f"wheel must contain exactly one native extension, found {extensions}")
    return {
        "wheel": str(wheel.resolve()),
        "member_count": len(names),
        "native_extension": extensions[0],
        "cache_artifacts": 0,
        "required_modules": sorted(required),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    import json

    print(json.dumps(audit(args.wheel), indent=2))
