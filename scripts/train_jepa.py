#!/usr/bin/env python3
"""Thin wrapper so training runs from a source checkout without installation.

Usage:
    conda activate openrarl
    python scripts/train_jepa.py --data ~/.openra-rl/trajectories --epochs 20
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openra_env.jepa.train import main  # noqa: E402

if __name__ == "__main__":
    main()
