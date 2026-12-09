import sys
from pathlib import Path

import pytest

CODE = Path(__file__).resolve().parents[2]          # .../code
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from prep.common import Paths, load_json  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    """The real pre-registered config (written by write_config.py); tests use its rules, never edit it."""
    paths = Paths()
    if not paths.config.exists():
        raise RuntimeError(f"{paths.config} missing: run code/prep/write_config.py before the tests")
    return load_json(paths.config)
