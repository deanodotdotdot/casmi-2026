"""The query dashboard: a local web page to read what the pipeline guesses for one query of an evaluation dataset
(README.md beside this file).

Modules: prepare (the tables the page reads, one dataset at a time, into build/dashboard/), server (the page and its
data, served on this box).
"""
from pathlib import Path

from pipeline.paths import INPUTS, OUT

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[1]
WORK = OUT / "dashboard"  # this checkout's prepared tables, one directory per dataset
TRAINING = WORK / "training_molecules"  # the ranker's two training lists (closeness.py --out)
REFERENCE = INPUTS / "isomer_rank" / "reference"  # the reference spectra, read by the server for the mirror plots
DEFAULT_INPUTS = PACKAGE / "inputs" / "remote_box.json"

NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards",
         "public_natural_products": "Public natural products", "gnps_timstof_stress": "GNPS timsTOF stress",
         "casmi2022_transfer": "CASMI 2022 transfer", "casmi2017": "CASMI 2017"}
GUESSES = 25  # the competition's guesses per query
