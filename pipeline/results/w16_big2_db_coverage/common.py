"""Shared helpers for Wave 16 Big Swing #2 (database coverage and offline derivative audit).

Lock rules kept by every script in this directory:
  - zero CASMI reads (no path under build/evaluation/casmi*, no casmi dataset), zero `sealed_1_3` molecules,
    zero `external_check` molecules (`fold in {"0".."4"}` / `is_dev04 == True` on every dev read);
  - `data/` is parsed as text or parquet only (never imported, executed or unpickled);
  - CPU only, at most 4 worker processes, OMP_NUM_THREADS=1.

Key encoding: a 14-letter InChIKey first block maps to a uint64 by base-26 accumulation with wrap-around (26**14 is
about 3.5 * 2**64, so two different blocks collide only when their base-26 values differ by an exact multiple of
2**64; no collision exists among the index keys, checked in build_index_keyset.py).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline.paths import INPUTS, OUT  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
WORK = OUT / "w16_big2_db_coverage"
WORK.mkdir(parents=True, exist_ok=True)
DATA = Path("/home/dean/mass-spec/data")
INDEX_DIR = INPUTS / "formula_to_isomer" / "index"
KEYSET_PATH = WORK / "index_keyset.npz"
MANIFEST_PATH = INPUTS / "eval_boardsim_ac" / "timstof_np_expanded.parquet"
MANIFEST_COLUMNS = ["dataset", "molecule_id", "stratum_source", "fold", "is_dev04", "in_primary_pool", "primary_key",
                    "primary_smiles", "accepted_keys_csv"]
CUBE_MOLS = INPUTS / "dev04_cube" / "molecules.parquet"
EVAL_INDEX = INPUTS / "evaluation" / "index.json"
DEV_DATASETS = ("enveda_natural_products", "public_natural_products", "timsbench_plant_standards", "gnps_timstof_stress")
DEV_FOLDS = frozenset({"0", "1", "2", "3", "4"})
MAX_WORKERS = 4
TAU_CLUSTER = 0.72
MASS_LO, MASS_HI = 150.0, 1200.0
TEST_LO, TEST_HI = 157.0, 1159.0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def assert_no_casmi(items: Iterable[Any]) -> None:
    for it in items:
        if "casmi" in str(it).lower():
            raise RuntimeError(f"CASMI lock violated: {it}")


# ---------------------------------------------------------------------------------------------------------------------
# Key codes
# ---------------------------------------------------------------------------------------------------------------------

_POW = np.array([26 ** (13 - i) % (1 << 64) for i in range(14)], dtype=np.uint64)


def codes_from_bytes(arr: np.ndarray) -> np.ndarray:
    """(n, 14) uint8 array of 'A'..'Z' -> uint64 codes (wrap-around base 26)."""
    d = (arr.astype(np.uint64) - np.uint64(65))
    with np.errstate(over="ignore"):
        return (d * _POW[None, :]).sum(axis=1, dtype=np.uint64)


def codes_from_keys(keys: Iterable[str]) -> np.ndarray:
    ks = [k for k in keys]
    if not ks:
        return np.zeros(0, dtype=np.uint64)
    good = [k if (isinstance(k, str) and len(k) == 14 and k.isalpha() and k.isupper()) else "AAAAAAAAAAAAAA" for k in ks]
    b = np.frombuffer("".join(good).encode("ascii"), dtype=np.uint8).reshape(-1, 14)
    return codes_from_bytes(b)


def valid_key(k: Any) -> bool:
    return isinstance(k, str) and len(k) == 14 and k.isalpha() and k.isupper()


class KeySet:
    """Sorted uint64 codes of every index key, plus per-key flags (OR over the rows that carry the key)."""

    def __init__(self, path: Path = KEYSET_PATH):
        z = np.load(path)
        self.codes = z["codes"]
        self.flags = {k[5:]: z[k] for k in z.files if k.startswith("flag_")}

    def _pos(self, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos = np.searchsorted(self.codes, codes)
        pos_c = np.minimum(pos, len(self.codes) - 1)
        hit = self.codes[pos_c] == codes
        return pos_c, hit

    def contains(self, keys: Iterable[str]) -> np.ndarray:
        ks = list(keys)
        c = codes_from_keys(ks)
        _, hit = self._pos(c)
        return hit & np.array([valid_key(k) for k in ks], dtype=bool)

    def flag(self, keys: Iterable[str], name: str) -> np.ndarray:
        ks = list(keys)
        c = codes_from_keys(ks)
        pos, hit = self._pos(c)
        return hit & self.flags[name][pos]


# ---------------------------------------------------------------------------------------------------------------------
# Canonicalisation (worker-safe)
# ---------------------------------------------------------------------------------------------------------------------

def file_and_key(smiles: str) -> dict[str, Any]:
    """Index filing decision + competition key + mass for one SMILES (largest fragment tried for salts)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors

    from pipeline.formula_to_isomer import structures

    RDLogger.DisableLog("rdApp.*")
    out: dict[str, Any] = {"smiles": smiles, "drop": None, "desalted": False, "key": None, "mass": None,
                           "formula_key": 0}
    if not isinstance(smiles, str) or not smiles:
        out["drop"] = "unparsable"
        return out
    smi = smiles
    if "." in smi:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            out["drop"] = "unparsable"
            return out
        frags = Chem.GetMolFrags(m, asMols=True)
        big = max(frags, key=lambda x: x.GetNumHeavyAtoms())
        smi = Chem.MolToSmiles(big)
        out["desalted"] = True
    filed = structures.neutral_form(smi)
    m = Chem.MolFromSmiles(smi)
    if m is not None:
        try:
            out["mass"] = float(Descriptors.ExactMolWt(m)) - 1.00727646688 * Chem.GetFormalCharge(m)
        except Exception:  # noqa: BLE001
            out["mass"] = None
    if filed.drop is not None:
        out["drop"] = filed.drop if filed.rule is None else f"{filed.drop}:{filed.rule}"
        return out
    out["formula_key"] = int(filed.formula_key)
    out["key"] = structures.competition_key(filed.smiles or smi)
    if out["key"] is None:
        out["drop"] = "no_competition_key"
    return out


def file_and_key_batch(smiles_list: list[str]) -> list[dict[str, Any]]:
    from pipeline.threading_guard import configure_worker_threads

    configure_worker_threads(1)
    return [file_and_key(s) for s in smiles_list]


def parallel_file_and_key(smiles: list[str], n_workers: int = MAX_WORKERS, chunk: int = 500) -> list[dict[str, Any]]:
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    if not smiles:
        return []
    chunks = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]
    out: list[dict[str, Any]] = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(n_workers, MAX_WORKERS), mp_context=get_context("spawn")) as ex:
        for i, res in enumerate(ex.map(file_and_key_batch, chunks)):
            out.extend(res)
            if (i + 1) % 20 == 0:
                log(f"  canonicalised {len(out):,}/{len(smiles):,} ({time.time() - t0:.0f}s)")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Dev targets (dev04 only; zero CASMI, zero external_check)
# ---------------------------------------------------------------------------------------------------------------------

def load_dev_targets() -> "Any":
    """One row per dev04 molecule of the four permitted dev datasets, with truth SMILES/keys and cohort flags.

    Cohort columns: `enveda_0_4`, `timsbench`, `public_np_0_4`, `np_0_4` (= the three) and `boardsim_dev_2_3`
    (manifest primary pool, canonical `dev_2_3` split).

    The `dev_2_3` / `sealed_1_3` split is a property of congener clusters computed over the WHOLE manifest
    (`boardsim_ac_data.assign_congener_clusters`, as in the sanctioned `boardsim_ac.py` loader), so no read-time
    row predicate can select it: clustering a filtered subset gives a different, non-canonical split (it did in the
    first archive: 1,019 molecules instead of 1,175, 3 of them sealed). The manifest is therefore read with only
    the columns clustering and cohort flags need, the split is assigned, and every `sealed_1_3` row of the
    boardsim-only dataset (GNPS timsTOF stress) is dropped immediately, before any truth key is used. Sealed-cluster
    rows of the three natural-product datasets stay, because `enveda_0_4` / `timsbench` / `np_0_4` are dataset
    folds 0-4 evaluated by the standard judge regardless of the boardsim split.
    """
    import pandas as pd
    import pyarrow.parquet as pq

    from pipeline.evaluation import boardsim_ac_data as BAD

    idx = json.loads(EVAL_INDEX.read_text(encoding="utf-8"))
    cube = pq.read_table(CUBE_MOLS, columns=["molecule_id", "dataset", "fold", "is_dev04"],
                         filters=[("is_dev04", "==", True), ("fold", "in", sorted(DEV_FOLDS))]).to_pandas()
    assert_no_casmi(cube["dataset"].unique())
    parts = []
    for ds in DEV_DATASETS:
        ans = _dev04_answers(idx, ds)
        ans = ans[ans["molecule_id"].isin(set(cube.loc[cube["dataset"] == ds, "molecule_id"]))]
        parts.append(ans[["molecule_id", "dataset", "fold", "answer_smiles", "metric_key", "plain_ik14", "formula",
                          "exact_mass"]])
    df = pd.concat(parts, ignore_index=True)
    # answers.parquet carries alternative SMILES rows (tautomers / resonance forms) for a few cases: keep one row
    df = df.sort_values(["molecule_id", "answer_smiles"]).drop_duplicates("molecule_id").reset_index(drop=True)
    assert df["fold"].astype(str).isin(DEV_FOLDS).all()

    full = pq.read_table(MANIFEST_PATH, columns=MANIFEST_COLUMNS).to_pandas()
    assert_no_casmi(full["dataset"].unique())
    full = BAD.assign_congener_clusters(full) if "board_split" not in full.columns else full
    np_ds = {"enveda_natural_products", "timsbench_plant_standards", "public_natural_products"}
    keep = (full["is_dev04"] == True) & (full["in_primary_pool"] == True) & full["fold"].astype(str).isin(DEV_FOLDS)  # noqa: E712
    keep &= (full["board_split"] == "dev_2_3") | full["dataset"].isin(np_ds)
    man = full[keep].copy()
    del full
    dev23 = man[man["board_split"] == "dev_2_3"]
    df["boardsim_dev_2_3"] = df["molecule_id"].isin(set(dev23["molecule_id"]))
    acc = dict(zip(man["molecule_id"], man["accepted_keys_csv"]))
    stratum = dict(zip(man["molecule_id"], man["stratum_source"]))
    df["accepted_keys"] = [
        sorted(set(str(acc[m]).split(",")) | {k}) if (m in acc and acc[m]) else [k]
        for m, k in zip(df["molecule_id"], df["metric_key"])
    ]
    df["stratum_source"] = [stratum.get(m, "") for m in df["molecule_id"]]
    df["enveda_0_4"] = df["dataset"] == "enveda_natural_products"
    df["timsbench"] = df["dataset"] == "timsbench_plant_standards"
    df["public_np_0_4"] = df["dataset"] == "public_natural_products"
    df["np_0_4"] = df["enveda_0_4"] | df["timsbench"] | df["public_np_0_4"]
    # GNPS timsTOF molecules outside the manifest primary pool are not used.
    df = df[df["np_0_4"] | df["boardsim_dev_2_3"]].reset_index(drop=True)
    return df


def _dev04_answers(idx: dict, ds: str) -> "Any":
    """Answers of one dev dataset restricted to folds 0-4 BEFORE the answers table is read (row filter on case_id),
    so no external_check answer row is ever loaded."""
    import pyarrow.parquet as pq

    assert_no_casmi([ds])
    spl = pq.read_table(idx["datasets"][ds]["splits"], columns=["case_id", "fold"],
                        filters=[("fold", "in", sorted(DEV_FOLDS))]).to_pandas()
    ids = sorted(set(spl["case_id"]))
    ans = pq.read_table(idx["datasets"][ds]["answers"], filters=[("case_id", "in", ids)]).to_pandas()
    ans = ans.merge(spl, on="case_id", how="inner").rename(columns={"case_id": "molecule_id"})
    assert ans["fold"].astype(str).isin(DEV_FOLDS).all()
    ans["dataset"] = ds
    return ans


def banned_keys() -> tuple[set[str], dict[str, int]]:
    """Parent ban list without any external_check or CASMI read: final_slice_t1 identities (identity.load_protected),
    the frozen exclude lists, and every answer key (metric_key, plain_ik14, all alternative rows) of the four dev
    datasets in folds 0-4 (all dev04 molecules, not only the evaluated cohorts)."""
    from pipeline.evaluation import identity as ID

    frozen = ROOT / "legacy-pipeline" / "benchmark" / "frozen"
    banned: set[str] = set()
    st: dict[str, int] = {"casmi_files_read": 0, "external_check_rows_read": 0}
    prot = ID.load_protected(frozen)
    banned |= set(prot["keys"])
    st["final_slice_t1_keys"] = len(prot["keys"])
    for fname in ("exclude_keys.txt", "exclude_alias_keys.txt"):
        ks = ID.key_lines(frozen / fname)
        banned |= set(ks)
        st[fname] = len(ks)
    idx = json.loads(EVAL_INDEX.read_text(encoding="utf-8"))
    n_dev = 0
    for ds in DEV_DATASETS:
        ans = _dev04_answers(idx, ds)
        ks = {k for col in ("metric_key", "plain_ik14") for k in ans[col].astype(str) if valid_key(k)}
        n_dev += len(ks)
        banned |= ks
    st["dev04_answer_keys"] = n_dev
    # answer-flagged candidate keys of fold 0-4 dev04 molecules in the dev cube (alternate accepted keys)
    import pyarrow.parquet as pq
    cube = pq.read_table(CUBE_MOLS, columns=["molecule_id"],
                         filters=[("is_dev04", "==", True), ("fold", "in", sorted(DEV_FOLDS))]).to_pandas()
    mids = sorted(set(cube["molecule_id"]))
    bc = pq.read_table(INPUTS / "dev04_cube" / "base_candidates.parquet", columns=["molecule_id", "key"],
                       filters=[("is_answer", "==", True), ("molecule_id", "in", mids)]).to_pandas()
    ks = {k for k in bc["key"].astype(str) if valid_key(k)}
    st["dev04_cube_answer_keys"] = len(ks)
    banned |= ks
    st["total_banned_keys"] = len(banned)
    return banned, st


COHORTS = ("enveda_0_4", "timsbench", "np_0_4", "boardsim_dev_2_3")


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=False, default=_json_default) + "\n", encoding="utf-8")


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
