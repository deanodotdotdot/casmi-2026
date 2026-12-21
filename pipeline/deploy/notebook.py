"""The Kaggle notebook: the pipeline on the competition's test.parquet, submission.csv into /kaggle/working.

`pipeline/deploy/kaggle_upload.py notebook [--weights NAME] [--gpu]` wraps this file into a one-cell notebook (WEIGHTS
set when --weights is given) and pushes it. It runs offline on CPU or CUDA GPU (e.g., Kaggle T4x2 when pushed with
`--gpu`: available CUDA GPUs are detected and logged when torch is used, and the contrastive ranker and GLACIER
automatically accelerate on CUDA) with what Kaggle's image has (numpy, pandas, pyarrow, numba; torch and scipy for the
sets with the ranker and GLACIER), and installs nothing for the set formula-only. Its inputs are found by file name
anywhere under /kaggle/input:

  test.parquet   the competition's file; Kaggle swaps in the hidden test when it scores the notebook
  index.arrow    the isomer index's directory (the dataset of `kaggle_upload.py index`)
  peak_mz.npy    the reference spectra's directory (the dataset of `kaggle_upload.py reference`); without it the
                 notebook stops, since a submission without the library is not what was meant
  code.zip       the pipeline's code (the dataset of `kaggle_upload.py code`); Kaggle may already have extracted it,
                 in which case the directory holding pipeline/run.py is used
  <checkpoint>   a set with the ranker: the checkpoint the shipped `ranker` set names (its ranker_file, final30.pt when
                 it names none), in the ranker's dataset (`kaggle_upload.py ranker`), with the RDKit wheels beside it;
                 a set whose cosine is the mean of several checkpoints (`ranker_files`; the default set since 18
                 November 2026): each of them, in that dataset (`kaggle_upload.py ranker`, which ships the default
                 set's; `--weights NAME` another set's), copied into one directory that the stage reads them from.
                 The wheel of this Python is installed with pip, offline (`install_rdkit`), when the image has no RDKit;
                 the ranking stage uses RDKit to fingerprint the candidates, GLACIER to read them, and the fragment and
                 analogue terms to fragment them and fingerprint them (the submission's own check does not parse the
                 guesses with it here)
  glacier_msg.ckpt  a set with GLACIER's term (ranker-glacier; ranker-glacier-fragments-analogues; the default set; a
                 combined name with ranker-glacier in it): GLACIER's release checkpoint, in the
                 ranker's dataset. GLACIER also needs scipy, which Kaggle's image has; the notebook stops early without
                 it. GLACIER simulates each molecule's first 100 candidates (in-process on 4 torch threads on CPU: ~1.2
                 to 1.5 hours for 400 molecules, or batched fp32 across available CUDA GPUs such as Kaggle T4x2 when
                 pushed with `--gpu`).
  embeddings.npy  a set with the embedding-analogue term (weight e): the embeddings file's directory (the dataset of
                 `kaggle_upload.py embedding`: embeddings.npy, keys.npy, observation_key.npy, record.json; 563 MB)
  structures.parquet  a set with the analogue term (ranker-fragments-analogues,
                 ranker-glacier-fragments-analogues, or a combined name with one of them): the library molecules'
                 fingerprints (the dataset of `kaggle_upload.py analogue`); the analogue search reads the reference
                 spectra above
  coconut_obtainable.parquet  a set with npobt (the sets ...-obtainable): npobt's table of keys (the dataset of
                 `kaggle_upload.py obtainable`; 1 MB), handed to the stage as `obtainable`; without it the notebook stops
                 at once, since on Kaggle the stage's own default (annotation_kind.default_table) finds nothing
  np_scores.parquet  optional precomputed NP_Score sidecar (key or smiles -> np_score): when attached under
                 /kaggle/input, copied to /tmp and handed to the stage as `np_scores` so RDKit NP_Score is only computed
                 for missing SMILES
  index_np_score.npy  optional row-aligned precomputed float32 NP_Score array for `index.arrow` (~362 MB, with optional
                 companion `index_np_score.record.json`): when attached under /kaggle/input, handed to
                 `formula_to_isomer` as `index_np_score` so `np_score` is sliced in O(1) into `candidates.parquet` and
                 zero RDKit NP_Score computation runs in `isomer_rank`

The set of weights is WEIGHTS, or the ranking stage's shipped default (pipeline/isomer_rank/weights.py, DEFAULT) when
WEIGHTS is None. WEIGHTS is a shipped set's name, or shipped sets combined by name, joined by "+"
(`ranker-glacier+ranker-fragments-analogues`: pipeline/isomer_rank/combiner.py, combined); `inputs` says which of the
files above the set needs. The index, the reference spectra and the checkpoint are copied to /tmp first when there is
room: read in place through the input mount, the lookup of the public test file's 400 molecules took 1,172 s in the notebook's
version 1, against 2 s from a local disk. The test file is raw: the pipeline's first step cleans it once
(pipeline/spectra) and every stage reads that cleaned file. The steps write to /tmp too, which is not saved with the
notebook's output; submission.csv and each step's record.json are copied to /kaggle/working. The ranker uses every CPU
the notebook has for torch's threads and for the fingerprint processes. SHUFFLE_SEED, when set, makes the run a probe:
the same guesses in a seeded random order per molecule (pipeline/submission.py). PROBE, when set, names another
probe of the board: the first guess alone, the first guess with the others shuffled, or the ranked candidates of a
window of places in a random order (pipeline/results/board_probes/README.md). SHARE, when set, is the ranking
stage's PubChem-only class share (a number strictly between 0 and 1) or "annotated-first", its limit at 0
(pipeline/docs/pubchem-only-share.md); None runs the shipped share, one third, as before.
"""
import glob
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

WEIGHTS = None  # the ranking stage's set of weights: None for its shipped default; `kaggle_upload.py notebook --weights NAME` sets it
SHUFFLE_SEED = None  # a probe, not a submission to score: each molecule's guesses in a seeded random order; `--shuffle-seed N` sets it
PROBE = None  # a probe, not a ranking (pipeline/submission.py PROBES): "first-only", or with SHUFFLE_SEED "tail-shuffle" or a window ("window-26-50"); `--probe NAME` sets it
SHARE = None  # the PubChem-only class's share of the prior: None for the shipped one (one third), a number in (0, 1), or "annotated-first"; `--share` sets it
COMMIT_SMOKE_N = None  # optional commit-run smoke cap: when KAGGLE_IS_COMPETITION_RERUN is unset/false, 0 writes schema-checked placeholder CSV after config validation, N>=1 runs N stratified molecules and pads the rest; `--commit-smoke-n N` sets it
# Opt-in Wave 1 stack configuration (all at legacy defaults; setting none keeps exact shipped behavior)
GLACIER_POS = None  # optional filename under /kaggle/input (e.g. "s3_arm3.pt")
GLACIER_POS_INSTRUMENT = "timsTOF"
GLACIER_POS_MODE = "mh"
GLACIER_NEG = None  # optional filename under /kaggle/input (e.g. "s2_neg.pt")
GLACIER_NEG_INSTRUMENT = "timsTOF"
GLACIER_NEG_MODE = "mh35"
GLACIER_NEG_NULL_ENERGY = "35ev"
GLACIER_ENERGY_MATCH = False
GLACIER_NULL_ENERGY = "35ev"
GLACIER_MERGE_MODE = "bpi"
GLACIER_METRIC = "cosine"
GLACIER_METRIC_SCOPE = "all"
GLACIER_ENTROPY_WEIGHT = 0.5
LIBRARY_MODE = "legacy"
LIBRARY_METRIC = "entropy"
LIBRARY_CROSS_ADDUCT = True
LIBRARY_MIN_MATCHED = 2
LIBRARY_CUTOFF = None
LIBRARY_LIGHT_CUTOFF = None
LIBRARY_LIGHT_PRECURSOR_MZ = 350.0
LIBRARY_POLARITY_BLEND = 1.0
LIBRARY_MIN_LINEAR_COSINE = 0.0
LIBRARY_TIE_BAND = 0.0
LIBRARY_PROMOTION_GUARD = None
LIB_WEIGHT = 25.0
LIB_FLOOR = 0.45
MULTI_ADDUCT_BONUS = 2.0
NPFLAG_BEFORE_SHORTLIST = None
NPFLAG_SHORTLIST_SCALE = None
SHORTLIST_SIZE = None
SHORTLIST_ADAPTIVE_THRESHOLD = None
SHORTLIST_LARGE_SIZE = None
SHORTLIST_ZERO_PRIOR_PROBE = False
FORMULA_PPM = 10.0
TIMSTOF_PPM_OFFSET = 0.0
FORMULA_RANK_MODE = "legacy"
TOP_HIGH_MW = None
HIGH_MW_THRESHOLD = 500.0
LISTNET_MODEL = None  # optional shipped set name or filename under /kaggle/input (e.g. "wave2_listnet_v2clean")
E180_EXCLUDE_KEYS = None  # optional filename under /kaggle/input (e.g. "e180_only_keys.npy")
FLARE = None  # optional FLARE MaxSim checkpoint filename under /kaggle/input (e.g. "flare.pt")
FLARE_WEIGHT = 0.50
FLARE_SCALE = 1.7380
FLARE_RENORM = 1.1110
FLARE_MODE = "combined"
FLARE_ADDUCT_WEIGHTS = None
FLARE_V2 = None  # optional second FLARE checkpoint filename under /kaggle/input (e.g. "flare_v2.pt")
FLARE_V2_WEIGHT = 0.50
FLARE_V2_SCALE = 1.0
FLARE_V2_ADDUCT_WEIGHTS = None
FLARE_STRIP_STEREO = False
FLARE_INSTRUMENT_OVERRIDE = None
SPECTRAL_COMBINER_V2 = None  # optional Wave D combiner_v2.json filename under /kaggle/input
APRIOR_MODEL = None  # optional APRIOR pure-NumPy JSON/.json.gz filename under /kaggle/input
APRIOR_WEIGHT = None
ICEBERG = None  # optional ICEBERG 2.1 timsTOF checkpoint filename under /kaggle/input (e.g. "iceberg.pt")
ICEBERG_MODE = "ensemble"
ICEBERG_WEIGHT = 0.35
ICEBERG_SCALE = 1.0
ICEBERG_INSTRUMENT = "timsTOF"
ICEBERG_METRIC = "hybrid"
ICEBERG_ENTROPY_WEIGHT = 0.5
ICEBERG_ENERGY_MATCH = False
ICEBERG_NULL_ENERGY = "35ev"
ICEBERG_MAX_NODES = 100
LOSS_WEIGHT_FLOOR = None
FRAGMENT_RULES_V2 = False
RANKER_COMBINE = None
RANKER_INSTRUMENT_OVERRIDE = None
NPOBT_BEFORE_SHORTLIST = None
SHORTLIST_ANNOTATED_QUOTA = None
GLACIER_BATCH_SIZE = None
GLACIER_ION_LOSS_MODE = "legacy"
E180_LIBRARY_POLICY = None
E180_HIGH_GATE_CUTOFF = 0.90
E180_HIGH_GATE_MIN_MATCHED = 4
META_RERANKER = None  # optional Level-2 pure-NumPy meta_reranker.json filename under /kaggle/input
BATCH_DELTA_NET = False  # Track 1C confidence-gated biosynthetic-delta batch molecular networking
VIRTUAL_NP_KMAX = 0
VIRTUAL_NP_MIN_PLACE = 4
VIRTUAL_NP_MIN_ADMIT_MODCOS = 0.65
VIRTUAL_NP_SP_SLOT_MARGIN = 1.0
VIRTUAL_NP_MIN_SP_VS_KNOWN_TOP = -2.0
VIRTUAL_NP_MODCOS_TIER_WEIGHT = 6.0
DEEP_REACH = False
DEEP_REACH_KMAX = 2
DEEP_REACH_MIN_PLACE = 4
DEEP_REACH_MIN_VNP1_MODCOS = 0.65
DEEP_REACH_MIN_VNP2_MODCOS = 0.68
DEEP_REACH_VNP1_SP_MARGIN = -2.0
DEEP_REACH_VNP2_SP_MARGIN = -1.0
DEEP_REACH_REGIO_SP_MARGIN = 1.5
DEEP_REACH_SP_SLOT_MARGIN = 1.0
DEEP_REACH_STAGE1_MODE = "ens4"
DEEP_REACH_VNP1_CAP = 4
DEEP_REACH_VNP2_CAP = 2
DEEP_REACH_REGIO_CAP = 2
DEEP_REACH_GLYCO_RECOMB = False
DEEP_REACH_MMP_EDIT = False
DEEP_REACH_MMP_LIB = None
DEEP_REACH_SPECIALIST_DIR = None
DEEP_REACH_SPECIALIST_PROB_THRESHOLD = 0.12
DEEP_REACH_REGIO_SLOT_MARGIN = 2.5
DEEP_REACH_SPECIALIST_TIER3_PROB = None
DEEP_REACH_SPECIALIST_TIER3_MARGIN = None
DEEP_REACH_SPECIALIST_TIER2_PROB = None
DEEP_REACH_SPECIALIST_TIER2_MARGIN = None
DEEP_REACH_SPECIALIST_TIER1_PROB = None
DEEP_REACH_SPECIALIST_TIER1_MARGIN = None
DEEP_REACH_TAIL_KMAX = None
DEEP_REACH_TAIL_PROB_THRESHOLD = None
DEEP_REACH_TAIL_MIN_PLACE = None
DEEP_REACH_TAIL_SLOT_MARGIN = None
DEEP_REACH_SHIFT_SPECIALIST_DIR = None
DEEP_REACH_SHIFT_BLEND_WEIGHT = None
DEEP_REACH_MULTICOND_SPECIALIST_DIR = None
DEEP_REACH_BAYES_ALLOCATOR_FILE = None
DEEP_REACH_PREDICTED_PARENT_STORE = None
DEEP_REACH_PREDICTED_PARENT_MIN_MODCOS = 0.60
DEEP_REACH_PREDICTED_PARENT_K = 20
DEEP_REACH_PREDICTED_PARENT_MIN_PLACE = 4
DEEP_REACH_PREDICTED_PARENT_METRIC = "modcos"
DEEP_REACH_PREDICTED_PARENT_MAX_PARENTS = 12
DEEP_REACH_FORMULA_RESCUE = False
DEEP_REACH_FORMULA_RESCUE_MIN_MODCOS = 0.68
DEEP_REACH_FORMULA_RESCUE_CAP = 16
DEEP_REACH_FORMULA_RESCUE_MIN_PLACE = 4
REACH_EXCLUDE_E180_PARENTS = False
REACH_NOVEL_FORMULA_RESCUE = False
REACH_NOVEL_FORMULA_MIN_MASS = 400.0
REACH_NOVEL_FORMULA_MIN_MODCOS = 0.65
REACH_NOVEL_FORMULA_MAX_FORMULAS = 2
EXTRA_REFERENCE_PARQUET = None
SUBFORMULA_RANKER_FILE = None  # optional W13-C1 Subformula-Ranker checkpoint filename under /kaggle/input
W13C1_EXTRA_CHECKPOINTS = None  # optional list of extra W13-C1 checkpoint filenames under /kaggle/input
SUBFORMULA_RANKER_WEIGHT = 0.0
SUBFORMULA_RANKER_H1_FRAC = 0.25
W13C1_USE_PER_CANDIDATE_FORMULA = False
W13C1_INFER_MISSING_ADDUCT = False
W13C1_COND_WEIGHT_MODE = "uniform"
W13C1_WEIGHT = None
W13C1_WEIGHT_PUBCHEM = None
EXTLIB_GAPFILL_PARQUET = None  # optional T27 0-isomer external library gap-fill parquet filename under /kaggle/input
EXTLIB_GAPFILL_CUTOFF = 0.82
EXTLIB_GAPFILL_MIN_MATCHED = 4
ANACROSS_CHECKPOINTS = None  # optional list of F7-AnaCross checkpoint filenames under /kaggle/input
ANACROSS_REF_STRUCTS = None  # optional F7-AnaCross reference structure table filename under /kaggle/input
ANACROSS_REF_META = None  # optional F7-AnaCross compact reference metadata (ref_meta.npz) filename under /kaggle/input
ANACROSS_WEIGHT = 0.0
ANACROSS_BLEND_MODE = "raw"
C3_PLACER_CONFIG = None  # optional W16 Big 1C Class 3 placer bundle config (JSON) filename under /kaggle/input
DREAMS_ANA_CONFIG = None  # optional W18B DreaMS-Ana v2 bundle config (JSON) filename under /kaggle/input
DREAMS_ANA_WEIGHT = 0.0
MULTISPEC_POOL_MODE = "linear"  # W18 multi-spectrum pooling ("linear"=legacy default; "lse_v1"=cross-spectrum matcher LSE)
IDF_MODCOS_TABLES = None  # optional W18B IDF-ModCos-Ana diagnostic-peak/NL IDF tables NPZ filename under /kaggle/input
IDF_MODCOS_WEIGHT = 0.0
IDF_MODCOS_MODE = "armC_sqrt_mz"
FIORA_V2_CHECKPOINT = None  # optional W18B FIORA-timsTOF v2 forward-physics checkpoint filename under /kaggle/input
FIORA_V2_WEIGHT = 0.0
FIORA_V2_METRIC = "entropy"
FIORA_V2_MAX_SPECTRA = 16
FIORA_G3_CHECKPOINT = None  # optional W29A FIORA-Graphormer v3 Stage-1.5 checkpoint filename under /kaggle/input
FIORA_G3_WEIGHT = 0.0
EXTRA_FORWARD_SPEC = None  # optional W36A declarative multi-forward spec JSON filename under /kaggle/input
MASS_VNP_DIR = None  # optional W19A exact-mass 1-step VNP asset directory under /kaggle/input (clean_parents.parquet, lib_consensus.npz, rxn_logodds.json)
MASS_VNP_MODE = None
RDKIT_VERSION = "2026.3.3"
T0 = time.time()
WORK, OUT, CODE = Path("/kaggle/working"), Path("/tmp/pipeline"), Path("/kaggle/working/code")
SMOKE_TEST = Path("/tmp/smoke_test.parquet")


def find(name: str) -> list[Path]:
    return sorted(Path(p) for p in glob.glob(f"/kaggle/input/**/{name}", recursive=True))


def one(name: str) -> Path:
    hits = find(name)
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one {name} under /kaggle/input, found {hits}")
    return hits[0]


def to_tmp(src: Path, name: str) -> Path:
    """`src` (a directory, or a file) copied to /tmp/<name> when /tmp has room for it and 2 GiB more; otherwise `src`."""
    size = src.stat().st_size if src.is_file() else sum(f.stat().st_size for f in src.iterdir() if f.is_file())
    free = shutil.disk_usage("/tmp").free
    if free > size + 2 * 2**30:
        t = time.time()
        if src.is_file():
            Path(f"/tmp/{name}").mkdir(parents=True, exist_ok=True)
            dst = Path(shutil.copyfile(src, f"/tmp/{name}/{src.name}"))
        else:
            dst = Path(shutil.copytree(src, f"/tmp/{name}", dirs_exist_ok=True))
        print(f"copied the {name} ({size / 2**30:.2f} GiB) to {dst} in {time.time() - t:.0f} s", flush=True)
        return dst
    print(f"/tmp has {free / 2**30:.1f} GiB free for the {name} of {size / 2**30:.2f} GiB: reading it in place, which is slow", flush=True)
    return src


def install_rdkit(wheels: Path, python: str = sys.executable, target: str | None = None) -> list[str]:
    """RDKit from the wheels in `wheels`, with pip and no network (`--no-index --find-links`), unless it can be imported
    already; pip picks the wheel of `python`'s version. Returns the pip command run (empty when nothing was needed).
    `target` installs into a directory instead (the tests)."""
    if target is None and importlib.util.find_spec("rdkit") is not None:
        return []
    cmd = [python, "-m", "pip", "install", "--no-index", "--no-deps", "--quiet", "--find-links", str(wheels), f"rdkit=={RDKIT_VERSION}"]
    if target is not None:
        cmd += ["--target", str(target)]
    t = time.time()
    subprocess.run(cmd, check=True)
    importlib.invalidate_caches()
    print(f"installed rdkit {RDKIT_VERSION} from {wheels} in {time.time() - t:.0f} s", flush=True)
    return cmd


def inputs(w: dict) -> dict:
    """What the set of weights `w` (combiner.resolve's: a shipped set, or shipped sets combined by name) needs found
    under /kaggle/input: the ranker's checkpoint (its file name) for a set with the ranker's weight b, GLACIER's
    checkpoint for a set with GLACIER's weight c, the analogue structures for a set with the analogue weight an, the
    embeddings file for a set with e, npobt's table of keys for a set with npobt."""
    several = list(w.get("ranker_files") or []) if w.get("b", 0.0) else []  # a set whose cosine is the mean of several checkpoints
    return {"checkpoint": (w.get("ranker_file") or "final30.pt") if w.get("b", 0.0) and not several else None, "checkpoints": several,
            "glacier": bool(w.get("c", 0.0)), "structures": bool(w.get("an", 0.0)), "embedding": bool(w.get("e", 0.0)),
            "obtainable": bool(w.get("npobt", 0.0))}


def detect_gpus() -> list[str]:
    """Return available CUDA GPU device names when torch is installed and CUDA is available; safe when torch is absent."""
    try:
        if importlib.util.find_spec("torch") is None:
            return []
        import torch
        if not torch.cuda.is_available():
            return []
        return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        return []


def share_options(share) -> dict:
    """submission.run's options for SHARE: {} for None (the shipped share), {"q": share} for a number strictly between 0
    and 1, {"annotated_first": True} for "annotated-first"; anything else stops the notebook."""
    if share is None:
        return {}
    if share == "annotated-first":
        return {"annotated_first": True}
    if isinstance(share, (int, float)) and not isinstance(share, bool) and 0.0 < float(share) < 1.0:
        return {"q": float(share)}
    raise SystemExit(f"SHARE {share!r}: None, a number strictly between 0 and 1, or 'annotated-first'")


def stack_options(one_fn=one, copy_fn=to_tmp) -> dict:
    """Resolve optional stack constants into `submission.run()` kwargs via `pipeline/config.py`.
    Returns {} when all module-level stack options remain at their legacy defaults."""
    from pipeline.config import notebook_stack_options

    return notebook_stack_options(globals(), one_fn=one_fn, copy_fn=copy_fn, code_dir=CODE)


def stage_dreams_ana_assets(cfg_path: str | Path, *, find_fn=find, copy_fn=to_tmp) -> list[Path]:
    """Copy DreaMS-Ana v2 index and checkpoint assets referenced by `cfg_path` to /tmp/dreams_ana when room permits.
    Fails fast if any referenced asset is missing or ambiguous under /kaggle/input."""
    p = Path(cfg_path)
    if not p.is_file():
        return []
    cfg = json.loads(p.read_text(encoding="utf-8"))
    staged: list[Path] = []
    for key in ("index", "dreams_ckpt", "ms2ds_ckpt", "ms2ds_settings"):
        val = cfg.get(key)
        if not val:
            continue
        name = Path(str(val)).name
        if not name or (p.parent / name).exists() or Path(str(val)).is_file():
            continue
        hits = find_fn(name)
        if len(hits) != 1:
            raise SystemExit(f"dreams_ana: expected exactly one {name} ({key}) under /kaggle/input, found {hits}")
        staged.append(copy_fn(hits[0], "dreams_ana"))
    return staged


def is_competition_rerun(environ=None) -> bool:
    """True when Kaggle runs the notebook on the real hidden competition test set (KAGGLE_IS_COMPETITION_RERUN)."""
    env = os.environ if environ is None else environ
    raw = env.get("KAGGLE_IS_COMPETITION_RERUN")
    val = "" if raw is None else str(raw).strip().lower()
    return val not in ("", "0", "false")


def commit_smoke_count(n) -> int | None:
    """Validate COMMIT_SMOKE_N: None or a non-negative integer (0 = instant config-validated placeholder commit)."""
    if n is None:
        return None
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise SystemExit(f"COMMIT_SMOKE_N {n!r}: None or a non-negative integer (>= 0)")
    return int(n)


def write_commit_smoke_zero(
    test_path: Path,
    out_dir: Path,
    work_dir: Path,
    *,
    weights_name: str,
    stack: dict,
    submission_mod,
) -> tuple[Path, Path, int]:
    """Instant commit-smoke-0 path: read all molecule_ids from `test_path`, write a schema-checked
    dummy `submission.csv` (`CCO` placeholders) passing `submission.check(parse=True)`, and emit
    `record_commit_smoke_zero.json` in `work_dir`."""
    import pandas as pd
    import pyarrow.parquet as pq

    t_zero = time.time()
    mids = pq.read_table(test_path, columns=["molecule_id"]).column("molecule_id").to_pylist()
    all_mols = list(dict.fromkeys(mids))
    fallback = submission_mod.FALLBACK
    dummy_df = pd.DataFrame({
        "molecule_id": all_mols,
        "smiles": [fallback] * len(all_mols),
    })
    submission_mod.check(dummy_df, test_path, parse=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    csv_out = submission_mod.write(dummy_df, out_dir / "submission.csv")
    csv_work = work_dir / "submission.csv"
    shutil.copy(csv_out, csv_work)
    record = {
        "mode": "commit_smoke_zero",
        "commit_smoke_n": 0,
        "competition_rerun": False,
        "weights": weights_name,
        "share": SHARE,
        "probe": PROBE,
        "shuffle_seed": SHUFFLE_SEED,
        "n_molecules": len(all_mols),
        "fallback_smiles": fallback,
        "stack_options": {k: str(v) for k, v in stack.items()},
        "elapsed_seconds": round(time.time() - t_zero, 4),
    }
    rec_path = work_dir / "record_commit_smoke_zero.json"
    rec_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return csv_work, rec_path, len(all_mols)


def select_smoke_molecules(test_path: Path, n: int) -> tuple[list[str], list[str]]:
    """Deterministically select `min(n, total_mols)` stratified `molecule_id`s from `test_path` covering
    `[M+H]+`-only, `[M-H]-`-only, `[M+CH2O2-H]-`, and dual-mode molecules (zero randomness).
    Returns `(selected_in_test_order, all_molecule_ids_in_test_order)`."""
    import pyarrow.parquet as pq

    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"select_smoke_molecules n={n!r}: positive integer >= 1")
    schema_names = set(pq.read_schema(test_path).names)
    cols = ["molecule_id"]
    if "adduct" in schema_names:
        cols.append("adduct")
    if "ionization_mode" in schema_names:
        cols.append("ionization_mode")
    t = pq.read_table(test_path, columns=cols)
    mids = t.column("molecule_id").to_pylist()
    all_mols = list(dict.fromkeys(mids))
    target = min(int(n), len(all_mols))
    if target >= len(all_mols):
        return list(all_mols), all_mols

    try:
        from clean.adducts import norm_adduct as _norm_adduct
    except Exception:
        _norm_adduct = None

    adducts_col = t.column("adduct").to_pylist() if "adduct" in cols else [None] * len(mids)
    modes_col = t.column("ionization_mode").to_pylist() if "ionization_mode" in cols else [None] * len(mids)
    ads_by_mol: dict[str, set[str]] = {m: set() for m in all_mols}
    modes_by_mol: dict[str, set[str]] = {m: set() for m in all_mols}
    for m, a, mode in zip(mids, adducts_col, modes_col):
        if isinstance(a, str) and a.strip():
            normed = _norm_adduct(a) if _norm_adduct is not None else None
            ads_by_mol[m].add(normed if normed else a.strip())
        if isinstance(mode, str) and mode.strip():
            modes_by_mol[m].add(mode.strip().lower())

    buckets: dict[str, list[str]] = {
        "pos_mh_only": [],
        "neg_mh_only": [],
        "formate": [],
        "dual_mode": [],
        "other_neg": [],
        "other_pos": [],
        "other": [],
    }
    for m in sorted(all_mols):
        a_set = ads_by_mol[m]
        m_set = modes_by_mol[m]
        has_pos = any(a.endswith("+") for a in a_set) or ("positive" in m_set)
        has_neg = any(a.endswith("-") for a in a_set) or ("negative" in m_set)
        if "[M+CH2O2-H]-" in a_set:
            buckets["formate"].append(m)
        elif a_set == {"[M-H]-"} and not has_pos:
            buckets["neg_mh_only"].append(m)
        elif a_set == {"[M+H]+"} and not has_neg:
            buckets["pos_mh_only"].append(m)
        elif has_pos and has_neg:
            buckets["dual_mode"].append(m)
        elif has_neg:
            buckets["other_neg"].append(m)
        elif has_pos:
            buckets["other_pos"].append(m)
        else:
            buckets["other"].append(m)

    order = ("pos_mh_only", "neg_mh_only", "formate", "dual_mode", "other_neg", "other_pos", "other")
    picked: set[str] = set()
    cursor = {k: 0 for k in order}
    while len(picked) < target:
        progressed = False
        for k in order:
            if len(picked) >= target:
                break
            b = buckets[k]
            if cursor[k] < len(b):
                picked.add(b[cursor[k]])
                cursor[k] += 1
                progressed = True
        if not progressed:
            break
    selected = [m for m in all_mols if m in picked]
    return selected, all_mols


def write_smoke_parquet(test_path: Path, selected: list[str], out_path: Path) -> Path:
    """Write a filtered copy of `test_path` containing only the `selected` molecule_ids, preserving exact schema."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    t = pq.read_table(test_path)
    mid_type = t.schema.field("molecule_id").type
    mask = pc.is_in(t.column("molecule_id"), value_set=pa.array(selected, type=mid_type))
    filtered = t.filter(mask)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(filtered, out_path)
    return out_path


def pad_smoke_submission(smoke_csv: Path, all_mols: list[str], fallback: str = "CCO",
                         expected_selected: list | None = None):
    """Merge smoke predictions with valid fallback placeholder rows for all remaining `all_mols` in exact order."""
    import pandas as pd

    df = pd.read_csv(smoke_csv, dtype=str, keep_default_na=False)
    if df["molecule_id"].duplicated().any():
        raise ValueError(f"{smoke_csv}: duplicate molecule_id rows in smoke submission")
    all_str = {str(m) for m in all_mols}
    extra = [m for m in df["molecule_id"] if m not in all_str]
    if extra:
        raise ValueError(f"{smoke_csv}: unexpected molecule_id(s) not in test file (e.g. {extra[:3]})")
    pred = dict(zip(df["molecule_id"], df["smiles"]))
    if expected_selected is not None:
        missing = [m for m in expected_selected if str(m) not in pred]
        if missing:
            raise ValueError(f"{smoke_csv}: missing predictions for {len(missing)} selected smoke molecule(s) (e.g. {missing[:3]})")
    return pd.DataFrame({
        "molecule_id": all_mols,
        "smiles": [pred.get(str(m), fallback) for m in all_mols],
    })


def main() -> None:
    # the code, into a writable directory (numba caches its compiled functions beside the source)
    if find("code.zip") and find("code.zip")[0].is_file():
        zipfile.ZipFile(one("code.zip")).extractall(CODE)
    else:
        shutil.copytree(one("pipeline/run.py").parents[1], CODE, dirs_exist_ok=True)
    sys.path.insert(0, str(CODE))

    import numba
    import numpy
    import pandas
    import pyarrow

    from pipeline import submission
    from pipeline.isomer_rank import combiner, weights

    name = weights.DEFAULT if WEIGHTS is None else WEIGHTS
    w = combiner.resolve(name)  # a shipped set, or shipped sets joined by "+" (combiner.combined)
    need = inputs(w)
    share = share_options(SHARE)
    smoke_n = commit_smoke_count(COMMIT_SMOKE_N)
    submission.check_probe(PROBE, SHUFFLE_SEED)
    print(f"python {sys.version.split()[0]}, numpy {numpy.__version__}, pandas {pandas.__version__}, pyarrow {pyarrow.__version__}, "
          f"numba {numba.__version__}; the set of weights {name}" + (f" (combined from {', '.join(w['combined_from'])})" if w.get("combined_from") else "")
          + ("" if not share else f"; the PubChem-only share {SHARE}"),
          flush=True)
    test, index, reference = one("test.parquet"), one("index.arrow").parent, one("peak_mz.npy").parent
    if smoke_n == 0 and not is_competition_rerun():
        from pipeline import config as CFG

        raw_stack = {
            spec.eff_stack_key: globals()[spec.notebook_const]
            for spec in CFG.OPTION_SPECS
            if spec.notebook_const is not None
            and spec.notebook_const in globals()
            and CFG.value_changed(globals()[spec.notebook_const], spec.eff_notebook_default)
        }
        if raw_stack:
            CFG.validate_stack_options(raw_stack, weights_block=w)
        stack = stack_options(one_fn=one, copy_fn=lambda src, _name: src)
        _, rec_path, n_mols = write_commit_smoke_zero(
            test, OUT, WORK, weights_name=name, stack=stack, submission_mod=submission,
        )
        print(
            f"commit smoke zero mode: validated stack ({len(stack)} options) and wrote {n_mols} placeholder rows "
            f"(record: {rec_path.name}) in {time.time() - T0:.1f} s",
            flush=True,
        )
        return
    obtainable = None
    if need["obtainable"]:  # npobt's table of keys, found before anything long runs: without it the notebook stops here
        obtainable = one("coconut_obtainable.parquet")
        print(f"obtainable {obtainable}; npobt {w['npobt']}", flush=True)
    print(f"test {test}\nindex {index}\nreference {reference}", flush=True)
    ranker, glacier, structures = None, None, None
    if need["checkpoint"] or need["checkpoints"] or need["glacier"] or FLARE is not None or FLARE_V2 is not None or ICEBERG is not None or DREAMS_ANA_CONFIG is not None:
        gpus = detect_gpus()
        if gpus:
            print(f"CUDA GPUs ({len(gpus)}): {', '.join(gpus)}", flush=True)
        else:
            print("CUDA GPUs: none (CPU mode)", flush=True)
    if need["checkpoint"]:
        checkpoint = one(need["checkpoint"])  # the checkpoint the shipped ranker set was fitted with
        install_rdkit(checkpoint.parent)
        import importlib.metadata
        print(f"rdkit {importlib.metadata.version('rdkit')} (imported by the fingerprint workers, GLACIER and the fragment and analogue terms), "
              f"torch {importlib.metadata.version('torch')}; checkpoint {checkpoint}", flush=True)
        ranker = to_tmp(checkpoint, "ranker")
    if need["checkpoints"]:  # several checkpoints (ranker_files): copied into one directory, which the stage reads them from
        paths = [one(n) for n in need["checkpoints"]]
        install_rdkit(paths[0].parent)
        import importlib.metadata
        print(f"rdkit {importlib.metadata.version('rdkit')}, torch {importlib.metadata.version('torch')}; checkpoints {[str(p) for p in paths]}", flush=True)
        folders = {to_tmp(p, "ranker").parent for p in paths}
        if len(folders) != 1:
            raise SystemExit(f"the checkpoints {need['checkpoints']} are not in one directory: {sorted(map(str, folders))}")
        ranker = folders.pop()
    if need["glacier"]:  # GLACIER's term: its checkpoint, and scipy from the image
        if importlib.util.find_spec("scipy") is None:
            raise SystemExit("GLACIER's term needs scipy, and this image has none")
        if (GLACIER_POS is not None and GLACIER_NEG is not None) or (ICEBERG is not None and ICEBERG_MODE == "replace"):
            hits = find("glacier_msg.ckpt")
            glacier = hits[0] if len(hits) == 1 else None
            print(f"scipy {importlib.metadata.version('scipy')}; GLACIER routed pos={GLACIER_POS} neg={GLACIER_NEG} iceberg={ICEBERG}({ICEBERG_MODE}); the term's weight c {w['c']}", flush=True)
        else:
            glacier = one("glacier_msg.ckpt")
            print(f"scipy {importlib.metadata.version('scipy')}; GLACIER {glacier}; the term's weight c {w['c']}", flush=True)
    elif FLARE is not None:
        if importlib.util.find_spec("scipy") is None:
            raise SystemExit("FLARE needs scipy, and this image has none")
    elif FLARE_V2 is not None:
        if importlib.util.find_spec("scipy") is None:
            raise SystemExit("FLARE v2 needs scipy, and this image has none")
    elif ICEBERG is not None:
        if importlib.util.find_spec("scipy") is None:
            raise SystemExit("ICEBERG needs scipy, and this image has none")
    if need["structures"]:
        structures = one("structures.parquet")
        print(f"structures {structures}", flush=True)
    embedding = None
    if need["embedding"]:  # the embedding-analogue term (a set with e): the embeddings file's directory
        embedding = to_tmp(one("embeddings.npy").parent, "embedding")
        print(f"embeddings {embedding}", flush=True)
    np_scores = None
    np_hits = find("np_scores.parquet")
    if len(np_hits) == 1:
        np_scores = to_tmp(np_hits[0], "np_scores")
        print(f"np_scores {np_scores}", flush=True)
    elif len(np_hits) > 1:
        raise SystemExit(f"expected at most one np_scores.parquet under /kaggle/input, found {np_hits}")
    index_np_score = None
    ins_hits = find("index_np_score.npy")
    if len(ins_hits) == 1:
        ins_src = ins_hits[0]
        if ins_src.parent != index:
            index_np_score = to_tmp(ins_src, "index_np_score")
            ins_rec = ins_src.with_name(f"{ins_src.stem}.record.json")
            if index_np_score.parent != ins_src.parent:
                dst_rec = index_np_score.parent / ins_rec.name
                if ins_rec.is_file():
                    shutil.copyfile(ins_rec, dst_rec)
                else:
                    dst_rec.unlink(missing_ok=True)
            print(f"index_np_score {index_np_score}", flush=True)
    elif len(ins_hits) > 1:
        raise SystemExit(f"expected at most one index_np_score.npy under /kaggle/input, found {ins_hits}")
    stack = stack_options()
    if stack:
        print(f"Wave 1 stack options: { {k: str(v) for k, v in stack.items()} }", flush=True)
    if stack.get("dreams_ana_config"):
        staged_da = stage_dreams_ana_assets(stack["dreams_ana_config"])
        if staged_da:
            print(f"dreams_ana assets staged: {[str(p) for p in staged_da]}", flush=True)
    index_orig = index
    index, reference = to_tmp(index, "index"), to_tmp(reference, "reference")
    if len(ins_hits) == 1 and ins_hits[0].parent == index_orig:
        index_np_score = index / ins_hits[0].name
        print(f"index_np_score {index_np_score}", flush=True)
    fc_hits = find("_fast_chem_native.so")
    if len(fc_hits) == 1:
        fc_so = to_tmp(fc_hits[0], "fast_chem")
        os.environ["MASS_SPEC_FAST_CHEM_SO"] = str(fc_so)
        print(f"fast_chem native library {fc_so}", flush=True)
    run_kw = dict(
        index=index, reference=reference, weights=name, ranker=ranker, parse_guesses=False, shuffle_seed=SHUFFLE_SEED,
        **({"probe": PROBE} if PROBE is not None else {}),
        structures=structures, glacier=glacier, **share, **stack,
        **({"embedding_library": embedding} if embedding is not None else {}),
        **({"obtainable": obtainable} if obtainable is not None else {}),
        **({"np_scores": np_scores} if np_scores is not None else {}),
        **({"index_np_score": index_np_score} if index_np_score is not None else {}),
    )
    if smoke_n is not None:
        if is_competition_rerun():
            print("competition rerun detected: running full test set", flush=True)
            csv = submission.run(test, OUT, **run_kw)
        else:
            t_smoke = time.time()
            selected, all_mols = select_smoke_molecules(test, smoke_n)
            if len(selected) < len(all_mols):
                smoke_file = write_smoke_parquet(test, selected, SMOKE_TEST)
                csv = submission.run(smoke_file, OUT, **run_kw)
                full_sub = pad_smoke_submission(csv, all_mols, fallback=submission.FALLBACK, expected_selected=selected)
                submission.check(full_sub, test, parse=False)
                csv = submission.write(full_sub, OUT / "submission.csv")
            else:
                csv = submission.run(test, OUT, **run_kw)
            print(
                f"commit smoke mode: ran {len(selected)}/{len(all_mols)} molecules in {time.time() - t_smoke:.1f}s; "
                f"padded remaining {len(all_mols) - len(selected)} placeholder rows",
                flush=True,
            )
    else:
        csv = submission.run(test, OUT, **run_kw)
    shutil.copy(csv, WORK / "submission.csv")
    for stage in ("spectra", "formula", "formula_rank", "formula_to_isomer", "isomer_rank"):
        shutil.copy(OUT / stage / "record.json", WORK / f"record_{stage}.json")
    print(f"done in {time.time() - T0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
