"""Merge explicit compatible local inference exports without staging aliases."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from post_training.merge_checkpoints import main

if __name__ == "__main__":
    main()
