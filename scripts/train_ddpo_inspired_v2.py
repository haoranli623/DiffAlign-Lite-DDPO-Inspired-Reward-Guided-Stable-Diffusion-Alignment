#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.trajectory_update import not_implemented_v2_message


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--init_adapter", required=True)
    parser.add_argument("--run_name", required=True)
    return parser.parse_args()


def main() -> None:
    _ = parse_args()
    raise SystemExit(not_implemented_v2_message())


if __name__ == "__main__":
    main()
