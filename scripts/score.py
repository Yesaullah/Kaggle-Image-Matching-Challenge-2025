"""CLI: python scripts/score.py submission.csv [--datasets ETs stairs]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from imc.score import main  # noqa: E402

if __name__ == "__main__":
    main(sys.argv[1:])
