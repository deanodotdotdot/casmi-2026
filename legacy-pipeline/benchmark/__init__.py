"""The offline benchmark: test-like query sets cut from the cleaned table, the three novelty-class conditions made
by hiding, the competition's scorer, a runner with bootstrap intervals, and anchor methods. benchmark/README.md
describes it; build/benchmark/ (gitignored) holds the derived tables, benchmark/frozen/ the committed definitions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "benchmark" / "frozen"
from labtools.paths import input_path, output_path

BUILD = input_path("build/benchmark")
RESULTS = output_path("results/benchmark")
COMBINED = input_path("build/clean/combined.parquet")
TEST_PARQUET = ROOT / "data" / "competition" / "test.parquet"
