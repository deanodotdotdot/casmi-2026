"""Isolated entry script; no import-time model or data loading."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if __name__ == '__main__':
    from benchmark.competition.serving import run_worker
    run_worker(json.loads(Path(sys.argv[1]).read_text()))
