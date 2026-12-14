"""
PUMA names are now built into the app (src/config.py, from the Census Bureau's
official 2020 PUMA names list), so no download is needed. This prints them.

  python scripts/fetch_puma_names.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PUMA_NAMES, puma_short_name  # noqa: E402

if __name__ == "__main__":
    print("PUMA names are built in. Restart the app to see them:\n")
    for code in PUMA_NAMES:
        print(f"  {code}  {puma_short_name(code)}")
