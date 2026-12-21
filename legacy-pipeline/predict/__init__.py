"""The prediction path: a file of test spectra in, a submission out. The same package runs inside the Kaggle
notebook and under the benchmark's anchors, so a method's benchmark score describes exactly what is submitted.

Modules: search (the library index and the exact tolerance cosine), methods (the ranked candidate lists per
molecule: precursor_count, formula_random, cosine_library, cosine_padded, router), merge (the library's hits and the
class-2 ranker's window in one list: merge, merge_tierA, merge_nolib, merge_random, merge_prior; parameters in
merge_params.json), ranker (the ranker behind a small adapter, torch imported lazily), submission (the format rules,
reading and writing), run (the CLI: clean the raw test spectra once, search, rank, write). Depends on numpy, scipy,
pandas, pyarrow and numba (optional: without it the matching loop runs in Python), plus clean.peaks and
clean.adducts. The cosine methods do not import RDKit: every guess is a stored SMILES and molecules are
deduplicated by their precomputed metric key.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build" / "predict"
from predict.paths import input_path
LIBRARY = input_path("build/clean/combined.parquet")
POOL = input_path("build/pool/pool.parquet")  # pool/build.py; tiers A (linked to biology) and B (the rest of PubChem)
POOL_TIERS = "A"  # the tiers a submission proposes from, until a ranker can cope with tier B's windows
TEST_PARQUET = ROOT / "data" / "competition" / "test.parquet"
CHECKPOINT = ROOT / "build" / "ranker" / "checkpoints" / "final" / "best.pt"  # the ranker the merge uses (final30)
POOL_EMBEDDINGS = ROOT / "build" / "ranker" / "pool_A_embeddings"  # its precomputed tier-A structure embeddings (stem)
RANKER_CACHE = ROOT / "build" / "ranker"  # where the ranker caches the tier-A pool (pool_A.parquet)
