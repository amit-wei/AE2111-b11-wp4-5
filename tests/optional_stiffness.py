"""Import main and stiffness2 for the tests, also while scripts/stiffness2.py does not exist."""

import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

try:
    import stiffness2
except ModuleNotFoundError as error:
    if error.name != "stiffness2":  # stiffness2 exists, but one of its imports is missing
        raise
    stiffness2 = None

if stiffness2 is None:
    # main imports stiffness2, so give it an empty stand-in for this import only.
    # It is removed again, so no test can mistake it for the real module.
    sys.modules["stiffness2"] = types.ModuleType("stiffness2")
    try:
        import main
    finally:
        del sys.modules["stiffness2"]
else:
    import main


def needs_stiffness(*names):
    """Skip a test unless stiffness2 exists and has these attributes."""
    missing = [name for name in names if not hasattr(stiffness2, name)]
    reason = ("scripts/stiffness2.py is missing" if stiffness2 is None
              else f"stiffness2 has no {', '.join(missing)}")
    return unittest.skipIf(missing, reason)
