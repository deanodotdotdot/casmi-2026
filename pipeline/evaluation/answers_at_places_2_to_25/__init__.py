"""The dataset "Answers at places 2 to 25": every molecule of the six evaluation datasets whose answer the default
pipeline ranks at places 2 to 25 with the library off, with the ranking stage's inputs for it (README.md beside this
file).

Unlike the six evaluation datasets, this one is chosen by the pipeline's outcome. It is for the study of the ranking
stage's order (which candidates stand ahead of the answer, and why), not for a reading of the pipeline: a change is
still read on the full datasets.

Modules: capture (the ranking stage run again on one dataset, library off, keeping every scorer's value for each
candidate), closeness (how close a structure is to the ranker's training molecules), build (the dataset's files from
the captures).
"""
from pathlib import Path

from pipeline.paths import INPUTS, OUT

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parent
ID = "answers_at_places_2_to_25"
NAME = "Answers at places 2 to 25"
SET = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"  # the "vendor set": the default set on the day of the build (the default until 21 November 2026)
VIEW = "up_to_3_spectra"
FIRST, LAST = 2, 25  # the answer's places that make a molecule a member
CONDITIONAL = ("timsbench_plant_standards", "casmi2017")  # their query files carry an adduct only in the conditional variant

WORK = OUT / ID  # this checkout's captures, training-molecule fingerprints and dataset
CAPTURES = WORK / "capture"
TRAINING = WORK / "training_molecules"
RECORD = ROOT / "pipeline" / "results" / "evaluation" / ID  # the tracked record: the members and the counts
DEFAULT_INPUTS = PACKAGE / "inputs" / "remote_box.json"


def directory() -> Path:
    """The built dataset: this checkout's when it built one, else the shared inputs' (the main checkout's)."""
    own = WORK / "dataset"
    return own if (own / "record.json").exists() else INPUTS / ID / "dataset"
