"""Evaluation datasets built from source records (pipeline/docs/testing-datasets.md): source adapters, one identity
registry across every dataset, enrollment with a frozen denominator, acquisition provenance, model-facing query views,
global molecule/source/scaffold splits, exposure and visibility exclusion manifests, and validation.

Modules: organizer_identity (the pinned competition identity functions, Apache-2.0 extraction), provenance (hashes,
content digests, immutable output directories), identity (structure resolution, alias graph, protected identities),
sources/ (one adapter per source family, reading raw files with parsers only), enrollment (label quality, eligibility,
census, statuses), views (query-only processing, bundles, nested query selections, query files), splits (global
folds, source and scaffold groups), exposure (corpus overlap, structure availability, acquisition twins, exclusion
manifests), build (the CLI that materializes every dataset), validate (the checks on a finished build).

The subpackage answers_at_places_2_to_25/ is apart from these: a dataset derived from the six, chosen by the pipeline's
outcome (the molecules whose answer the default pipeline ranks at places 2 to 25), with its own builder and page.

The package imports clean/ and other new-pipeline modules and nothing from legacy-pipeline/. Answers stay in the
judge-side tables; query files carry only the competition query schema with opaque identifiers.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parent
DEFINITIONS = PACKAGE / "definitions"
from pipeline.paths import INPUTS, OUT  # noqa: E402 (pipeline/paths.py: the shared inputs, this checkout's outputs)

BUILD = INPUTS / "evaluation"  # the build every reader reads (catalog.py)
BUILD_OUT = OUT / "evaluation"  # where build.py writes one
RESULTS = ROOT / "pipeline" / "results" / "evaluation"
BUILD_VERSION = "1"  # bump when the layout of the outputs changes

DATASETS = ["enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "casmi2022_transfer",
            "gnps_timstof_stress", "casmi2017"]
QUERY_COLUMNS = ["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct",
                 "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_orig", "collision_energy_ev",
                 "collision_energy_orig_units"]
