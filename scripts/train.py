"""Training entry point; also supports --check without starting a run."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.main import main


if __name__ == "__main__":
    main()
