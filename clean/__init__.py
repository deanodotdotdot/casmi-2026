"""Cleaning of the raw spectral sources into train.parquet's schema and their combination into one table.

Modules: readers (file formats), chem (structures), adducts (labels and precursor arithmetic), energy (collision
energy strings), peaks (peak-list cleaning, also used on test spectra), instruments (instrument class, activation),
schema (the target table), sources (one registry entry per source), convert (one record -> one row),
clean_source (CLI per source), combine (CLI for the merged, deduplicated table).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
BUILD = ROOT / "build" / "clean"
RESULTS = ROOT / "results" / "clean"
