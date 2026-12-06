"""Whether requests are answered from the local index. No knots imports, so any module can ask."""
import os
from pathlib import Path


def path() -> str:
    return os.environ.get("KNOTS_INDEX") or str(Path(__file__).resolve().parent / "data" / "knots_index.json")


def enabled() -> bool:
    """On by default once an index has been built. KNOTS_FAST=0 forces the live path."""
    return os.environ.get("KNOTS_FAST") != "0" and os.path.isfile(path())
