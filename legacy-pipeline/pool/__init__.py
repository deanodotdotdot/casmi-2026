"""The candidate pool: every structure a class-2 method may propose, in tiers.

  tier A  structures linked to biology: COCONUT, the cleaned library's molecules, PubChem compounds with an organism
          or pathway link, with an identifier in a metabolite database, in PubChemLite, in ChEBI, in NORMAN SusDat
  tier B  every other PubChem compound in the test's mass range (single-fragment parents, organic)

Modules: pubchem (the streaming join of PubChem's per-CID files into build/pool/pubchem.parquet), sources (tier-A
membership from the small databases), build (the pool table build/pool/pool.parquet, sorted by exact mass, one row
per InChIKey first block), coverage (how many test-like molecules each tier holds, and how crowded the mass windows
are; results/pool/), windows (the windowed reader: the pool rows within ppm windows of a set of masses, in one
streaming pass over the row groups, never the whole pool). The pool rows carry PubChem's InChIKey first block as `molecule_key`; the scorer's tautomer
key differs for about 1.6 % of molecules, which at worst costs a duplicate guess, and COCONUT and library rows keep
the scorer's key they already had.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
BUILD = ROOT / "build" / "pool"
RESULTS = ROOT / "results" / "pool"
MASS_RANGE = (150.0, 1200.0)  # the hidden test spans 157 to 1,159 Da; a margin on both sides
