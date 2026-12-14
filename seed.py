"""(Re)load the synthetic student pool and skills catalog into SQLite.

The app seeds itself automatically on first start; run this only to reset:
    python seed.py --reset
"""
import sys

from app.tools import store

if __name__ == "__main__":
    reset = "--reset" in sys.argv
    if reset:
        from app.config import DB_PATH
        if DB_PATH.exists():
            DB_PATH.unlink()
    counts = store.seed(force=True)
    print(f"seeded {counts['students']} students and {counts['skills']} skills"
          + (" (database reset: all runs removed)" if reset else ""))
