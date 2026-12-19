"""Thin backwards-compatible wrapper delegating to `src/utils/merge_lora.py`."""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_UTILS = str(_REPO_ROOT / "src" / "utils")
if _SRC_UTILS not in sys.path:
    sys.path.insert(0, _SRC_UTILS)

from merge_lora import main  # noqa: E402


if __name__ == "__main__":
    main()
