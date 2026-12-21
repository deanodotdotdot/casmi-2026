"""Phase 1 (0-CU) Kill-Test for W14-T36: Empirical COCONUT 2.0 1+2-Site Graph-Transform Miner
+ Wide W13-C1 H1 CSR Generation (5,000 -> 30 -> 12).

Evaluates exact canonical `structures.competition_key()` Top-30 and Top-12 recall over current
`live + #59v2` strictly on `boardsim_ac --split dev_2_3` (`N = 1,175`, `sealed_1_3_evaluated = 0`,
including `enveda_0_4 + timsbench` `dev_2_3` `N = 118`) under BOTH:
  - `Class 3A` (Leave-Answer-Out, Condition B)
  - `Class 3B` (Leave-Congener-Cluster-Out, `strict_tier3b=True`, `T >= 0.72` excluded)

Hard invariants:
  - 0 CU (CPU only, `OMP_NUM_THREADS=1`, `<= 2` MP workers).
  - ZERO reads of `build/evaluation/casmi*`, `fold == "external_check"`, or `boardsim_ac --split sealed_1_3`.
  - Never writes to `/home/dean/mass-spec/build/`; outputs go to worktree `OUT / "w14_t36_mined_coconut_transforms"`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula import rules
from pipeline.formula_to_isomer import mined_coconut_transforms as MCT
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import predicted_parent_index as PPI
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT
from pipeline.subformula_ranker.scorer import SubformulaRankerScorer
from pipeline.threading_guard import mp_worker_initializer

RES_DIR = Path(__file__).resolve().parent
WORK_BUILD = OUT / "w14_t36_mined_coconut_transforms"
SCORE_CACHE = INPUTS / "track2_reach_v2" / "score_cache"
COCONUT_PARENTS_PQ = INPUTS / "w12_coconut_glacier_parents" / "coconut_glacier_parents.parquet"
W13C1_CKPT = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
E180_KEYS_NPY = INPUTS / "isomer_rank" / "e180_only_keys.npy"
EVAL_IDX_PATH = INPUTS / "evaluation" / "index.json"

TARGET_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "gnps_timstof_stress",
)


def _log(msg: str) -> None:
    print(f"[T36] {msg}", flush=True)


def _ensure_non_casmi(ds: str) -> None:
    CBS.enforce_casmi_lock(dataset=ds)
    BAD.assert_no_casmi([ds])


def _load_e180_keys() -> set[str]:
    if not E180_KEYS_NPY.is_file():
        return set()
    arr = np.load(E180_KEYS_NPY, allow_pickle=False)
    return {x.decode("ascii") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr.tolist()}


def _paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray | None = None,
    *,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for mean(a) (if b is None) or mean(b - a)."""
    a_arr = np.asarray(a, dtype=np.float64)
    n = len(a_arr)
    if n == 0:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0}
    diff = a_arr if b is None else (np.asarray(b, dtype=np.float64) - a_arr)
    pt = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    # Vectorized chunks to keep RAM tiny
    chunk = 1000
    boots = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        idx = rng.integers(0, n, size=(m, n))
        boots[s : s + m] = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": round(pt, 6), "ci_lo": round(float(lo), 6), "ci_hi": round(float(hi), 6), "n": int(n)}


def _fkey_to_formula_str(fk: int) -> str:
    """Convert uint64 packed formula_key back to a canonical Hill-order formula string (blind to truth)."""
    counts = rules.unpack_keys(np.asarray([int(fk) & 0xFFFFFFFFFFFFFFFF], dtype=np.uint64))[0]
    parts: list[str] = []
    for el, cnt in zip(rules.ELEMENTS, counts):
        c = int(cnt)
        if c == 1:
            parts.append(str(el))
        elif c > 1:
            parts.append(f"{el}{c}")
    return "".join(parts)


def _cluster_paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray | None,
    cluster_ids: Sequence[str],
    *,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Cluster-grouped paired bootstrap 95% CI (resampling `cluster_id` with replacement)."""
    a_arr = np.asarray(a, dtype=np.float64)
    n = len(a_arr)
    if n == 0:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0, "n_clusters": 0}
    diff = a_arr if b is None else (np.asarray(b, dtype=np.float64) - a_arr)
    pt = float(np.mean(diff))

    # Group row sums and counts by cluster_id
    by_cl: dict[str, list[int]] = defaultdict(list)
    for i, cid in enumerate(cluster_ids):
        by_cl[str(cid)].append(i)
    cl_sums = np.asarray([float(diff[idxs].sum()) for idxs in by_cl.values()], dtype=np.float64)
    cl_cnts = np.asarray([len(idxs) for idxs in by_cl.values()], dtype=np.float64)
    n_cl = len(cl_sums)

    rng = np.random.default_rng(seed)
    chunk = 1000
    boots = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        idx = rng.integers(0, n_cl, size=(m, n_cl))
        boots[s : s + m] = cl_sums[idx].sum(axis=1) / np.maximum(1.0, cl_cnts[idx].sum(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "mean": round(pt, 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "n": int(n),
        "n_clusters": int(n_cl),
    }


def _extract_w13c1_h1_logits(
    mol_meta: pd.DataFrame,
    blind_formula_by_dm: Mapping[tuple[str, str], str],
    cache_path: Path | None = None,
) -> tuple[dict[tuple[str, str], np.ndarray], float]:
    """Extract W13-C1 v2 `mean_fp_logits` (5,286 float32s) once per query molecule on CPU,
    strictly using the BLIND Top-1 predicted formula (NEVER the ground-truth formula!)."""
    keys_order: list[tuple[str, str]] = [
        (str(r["dataset"]), str(r["molecule_id"])) for _, r in mol_meta.iterrows()
    ]
    if cache_path is not None and cache_path.is_file():
        npz = np.load(cache_path, allow_pickle=False)
        saved_keys = [(str(d), str(m)) for d, m in zip(npz["datasets"].tolist(), npz["mol_ids"].tolist())]
        is_blind = bool(npz["blind_top1_formula"][0]) if "blind_top1_formula" in npz.files else False
        if saved_keys == keys_order and is_blind:
            arr = npz["logits"]
            enc_sec = float(npz["encode_sec"][0])
            out = {k: arr[i] for i, k in enumerate(keys_order) if bool(np.isfinite(arr[i]).all())}
            _log(f"Loaded cached BLIND W13-C1 H1 logits for {len(out)}/{len(mol_meta)} dev_2_3 queries (orig encode {enc_sec:.1f}s)")
            return out, enc_sec

    eval_idx = json.loads(EVAL_IDX_PATH.read_text(encoding="utf-8"))
    mol_spectra: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(mol_meta))}
    mol_formulas: dict[int, str] = {}

    for i, r in mol_meta.iterrows():
        dm = (str(r["dataset"]), str(r["molecule_id"]))
        mol_formulas[int(i)] = str(blind_formula_by_dm.get(dm, ""))

    for ds, grp in mol_meta.groupby("dataset"):
        _ensure_non_casmi(str(ds))
        ds_dir = Path(eval_idx["datasets"][str(ds)]["dir"])
        if str(ds) == "timsbench_plant_standards":
            sp_path = ds_dir / "queries" / "up_to_16_spectra__conditional_adducts.parquet"
        else:
            sp_path = ds_dir / "queries" / "up_to_16_spectra.parquet"
        BAD.assert_no_casmi([sp_path])
        mids = grp["molecule_id"].astype(str).tolist()
        mid_to_qidx = {str(r["molecule_id"]): int(idx) for idx, r in grp.iterrows()}
        sp_df = pq.read_table(
            sp_path,
            columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "collision_energy_ev"],
            filters=[("molecule_id", "in", mids)],
        ).to_pandas()
        for _, r in sp_df.iterrows():
            qi = mid_to_qidx[str(r["molecule_id"])]
            mol_spectra[qi].append({
                "mzs": r["ms2_mzs"],
                "intensities": r["ms2_normalized_intensities"],
                "precursor_mz": float(r["precursor_mz"]),
                "adduct": str(r["adduct"]),
                "collision_energy_ev": r["collision_energy_ev"],
            })

    t0 = time.perf_counter()
    scorer = SubformulaRankerScorer(W13C1_CKPT, device="cpu", use_amp=False, spec_batch_size=64)
    enc = scorer.encode_molecule_spectra(mol_spectra, mol_formulas)
    dt = time.perf_counter() - t0

    out: dict[tuple[str, str], np.ndarray] = {}
    logits_mat = np.full((len(keys_order), MCT.FP5286_TOTAL_BITS), np.nan, dtype=np.float32)
    for qi, key_dm in enumerate(keys_order):
        e = enc.get(qi)
        if e is not None and e.get("mean_fp_logits") is not None:
            lg = np.asarray(e["mean_fp_logits"], dtype=np.float32)
            out[key_dm] = lg
            logits_mat[qi] = lg
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            datasets=np.asarray([k[0] for k in keys_order]),
            mol_ids=np.asarray([k[1] for k in keys_order]),
            logits=logits_mat,
            encode_sec=np.asarray([dt], dtype=np.float64),
            blind_top1_formula=np.asarray([True], dtype=bool),
        )
    _log(f"Encoded W13-C1 H1 logits for {len(out)}/{len(mol_meta)} queries in {dt:.1f}s ({1000*dt/max(1, len(out)):.2f} ms/mol)")
    return out, dt


# Worker global for T36 transform application (avoids pickling library on every task)
_WORKER_LIB: MCT.MinedCoconutTransformLibrary | None = None


def _init_t36_worker(lib_pq_path: str) -> None:
    global _WORKER_LIB
    mp_worker_initializer()
    RDLogger.DisableLog("rdApp.*")
    _WORKER_LIB = MCT.MinedCoconutTransformLibrary.from_parquet(Path(lib_pq_path))


def _generate_t36_for_mol_worker(
    task: tuple[
        str,
        list[dict[str, Any]],
        list[dict[str, Any]],
        int,
        int,
        int,
        bool,
    ]
) -> tuple[str, list[dict[str, Any]], float]:
    """Generate up to `max_raw` unique stereo-free candidate SMILES for one molecule from
    its grounded parents (RefParentIndex + PredictedParentIndex) + surviving DB seeds (dF=0)."""
    assert _WORKER_LIB is not None
    mid, parents, seeds_df0, max_raw, max_per_parent, max_per_seed, enable_2site = task
    t0 = time.perf_counter()
    raw_by_smi: dict[str, dict[str, Any]] = {}

    # 1. Grounded parents (RefParentIndex + PredictedParentIndex #59v2) with exact delta != 0
    for p in parents:
        tfk = int(p["target_formula_key"])
        delta = tuple(int(x) for x in p["delta"])
        mc = float(p["parent_modcos"])
        pk = str(p["parent_key"])
        src = str(p["parent_source"])
        prods = MCT.apply_mined_transforms_to_parent(
            str(p["parent_smiles"]),
            tfk,
            delta,
            _WORKER_LIB,
            max_products=max_per_parent,
            enable_2site=enable_2site,
        )
        for pr in prods:
            smi = pr["smiles"]
            prev = raw_by_smi.get(smi)
            if prev is None or (mc, pr["support"]) > (prev["parent_modcos"], prev["support"]):
                raw_by_smi[smi] = {
                    "smiles": smi,
                    "formula_key": tfk,
                    "support": int(pr["support"]),
                    "tx_type": str(pr["tx_type"]),
                    "tx_label": str(pr["tx_label"]),
                    "best_parent_key": pk,
                    "seed_key": pk,
                    "parent_modcos": mc,
                    "parent_source": src,
                }
        if len(raw_by_smi) >= max_raw * 2:
            break

    # 2. Surviving DB seeds with delta == 0 (r_swap, linker_swap, r1_del_h1_add migrations)
    zero_d = _WORKER_LIB.zero_delta
    for s in seeds_df0:
        fk = int(s["formula_key"])
        sk = str(s["key"])
        prods = MCT.apply_mined_transforms_to_parent(
            str(s["smiles"]),
            fk,
            zero_d,
            _WORKER_LIB,
            max_products=max_per_seed,
            enable_2site=enable_2site,
        )
        for pr in prods:
            smi = pr["smiles"]
            prev = raw_by_smi.get(smi)
            if prev is None or (0.0, pr["support"]) > (prev["parent_modcos"], prev["support"]):
                raw_by_smi[smi] = {
                    "smiles": smi,
                    "formula_key": fk,
                    "support": int(pr["support"]),
                    "tx_type": str(pr["tx_type"]),
                    "tx_label": str(pr["tx_label"]),
                    "best_parent_key": sk,
                    "seed_key": sk,
                    "parent_modcos": 0.0,
                    "parent_source": "seed_df0",
                }

    rows = list(raw_by_smi.values())
    rows.sort(key=lambda r: (-r["parent_modcos"], -r["support"], r["smiles"]))
    dt_ms = 1000.0 * (time.perf_counter() - t0)
    return mid, rows[:max_raw], dt_ms


def _load_existing_stage2_cache_keys(datasets: Sequence[str]) -> set[tuple[str, str, str]]:
    """Collect already Stage-2-scored `(dataset, molecule_id, key)` pairs from `track2_reach_v2/score_cache`."""
    done: set[tuple[str, str, str]] = set()
    pools_dir = SCORE_CACHE / "pools"
    if not pools_dir.is_dir():
        return done
    for ds in datasets:
        _ensure_non_casmi(ds)
        for tag in ("noref_live", "noref_v3"):
            p = pools_dir / f"{ds}_{tag}.parquet"
            if p.is_file():
                tbl = pq.read_table(p, columns=["molecule_id", "key"])
                for m, k in zip(tbl.column("molecule_id").to_pylist(), tbl.column("key").to_pylist()):
                    done.add((str(ds), str(m), str(k)))
    return done


def _spectra_and_hide_for_dataset(ds: str) -> tuple[Path, Path]:
    _ensure_non_casmi(ds)
    base = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
    return base / "spectra" / "spectra.parquet", base / "hide_noref.parquet"


def main() -> int:
    ap = argparse.ArgumentParser(description="W14-T36 Phase 1 (0-CU) Class 3A/3B Recall Kill-Test")
    ap.add_argument("--lib-parquet", type=Path, default=WORK_BUILD / "t36_coconut_transforms.parquet")
    ap.add_argument("--top-n-deltas", type=int, default=200)
    ap.add_argument("--ref-min-modcos", type=float, default=0.45)
    ap.add_argument("--ppi-min-modcos", type=float, default=0.50)
    ap.add_argument("--max-parents-per-source", type=int, default=12)
    ap.add_argument("--max-raw-per-mol", type=int, default=1000)
    ap.add_argument("--max-per-parent", type=int, default=64)
    ap.add_argument("--max-per-seed", type=int, default=32)
    ap.add_argument("--top-k-h1", type=int, default=30)
    ap.add_argument("--top-k-final", type=int, default=12)
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--no-flare", action="store_true", help="Skip FLARE v2 scoring (for fast dry-run)")
    args = ap.parse_args()

    t_all = time.perf_counter()
    WORK_BUILD.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    # 0. Enforce split lock for dev_2_3 (NEVER sealed_1_3) and verify transform library provenance
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    lib_data = MCT.load_library_from_parquet(args.lib_parquet)
    prov = lib_data.get("provenance", {})
    assert prov.get("casmi_files_read") == 0, "CASMI read violation in transform library!"
    assert prov.get("zero_dev04_overlap") is True, "dev04 overlap violation!"
    assert prov.get("zero_boardsim_ac_overlap") is True, "boardsim_ac overlap violation!"
    t36_lib = MCT.MinedCoconutTransformLibrary(lib_data)
    _log(
        f"Loaded T36 library: {len(t36_lib.transforms):,} transforms across {len(t36_lib.nonzero_deltas):,} nonzero deltas "
        f"({args.lib_parquet.stat().st_size / 1e6:.2f} MB)"
    )

    # 1. Build evaluation manifest STRICTLY restricted to `boardsim_ac --split dev_2_3` (ZERO sealed_1_3!)
    bs_df = pq.read_table(INPUTS / "eval_boardsim_ac" / "timstof_np_expanded.parquet").to_pandas()
    BAD.assert_no_casmi(bs_df["dataset"].unique().tolist())
    bs_df = BAD.assign_congener_clusters(bs_df)
    bs_prim = bs_df[bs_df["in_primary_pool"] == True].copy()  # noqa: E712

    eval_df = BAD.filter_manifest_by_split(bs_prim, "dev_2_3").copy().reset_index(drop=True)
    sealed_1_3_evaluated = int((eval_df["board_split"].astype(str) != "dev_2_3").sum())
    assert sealed_1_3_evaluated == 0, f"SEALED LEAKAGE: {sealed_1_3_evaluated} non-dev_2_3 molecules!"
    eval_df["molecule_id"] = eval_df["molecule_id"].astype(str)
    eval_df["dataset"] = eval_df["dataset"].astype(str)
    eval_df["in_enveda_tb"] = eval_df["dataset"].isin(["enveda_natural_products", "timsbench_plant_standards"])
    eval_df["in_dev23"] = eval_df["board_split"].astype(str) == "dev_2_3"
    assert bool(eval_df["is_dev04"].all()), "All evaluated molecules must be is_dev04 == True (folds 0-4)!"
    assert set(eval_df["fold"].astype(str).unique()).issubset({"0", "1", "2", "3", "4"}), (
        f"Found non-dev04 fold: {eval_df['fold'].unique().tolist()}"
    )

    _log(
        f"Eval strict dev_2_3: {len(eval_df)} mols (sealed_1_3_evaluated={sealed_1_3_evaluated}) | "
        f"enveda_0_4+timsbench(dev_2_3)={int(eval_df['in_enveda_tb'].sum())} | "
        f"datasets={eval_df['dataset'].value_counts().to_dict()}"
    )

    # 2. Load dev04_cube, canonical tot_base, truth keys, Index, Reference, RefParentIndex, PredictedParentIndex
    cdir = DC.resolve_cube_dir()
    _, cube_mols, cube_base, cube_chans = DC.load_cube(
        cdir,
        channels=["ranker_ens4", "glacier_v2", "iceberg_backfill", "flare_v1_v2"],
    )
    truth_all = J._load_truth_keys(TARGET_DATASETS, base=cube_base)
    e180 = _load_e180_keys()

    # Compute canonical tot_base per dataset (matching boardsim_ac.py)
    tot_base_col = np.full(len(cube_base), np.nan, dtype=np.float64)
    for ds in TARGET_DATASETS:
        _ensure_non_casmi(ds)
        kn = VNS.compute_wave_d_s4_known_for_dataset(ds, cube_mols, cube_base, cube_chans, tier="dev04")
        ds_mask = cube_base["dataset"].astype(str).to_numpy() == ds
        if int(ds_mask.sum()) == len(kn["tot_base"]):
            tot_base_col[ds_mask] = kn["tot_base"]

    eval_mids_by_ds: dict[str, list[str]] = {}
    for ds, grp in eval_df.groupby("dataset"):
        eval_mids_by_ds[str(ds)] = grp["molecule_id"].astype(str).tolist()
    eval_pair_set = set(zip(eval_df["dataset"], eval_df["molecule_id"]))

    base_sub = cube_base[cube_base["dataset"].astype(str).isin(set(TARGET_DATASETS))].copy()
    base_sub["tot_base"] = tot_base_col[cube_base["dataset"].astype(str).isin(set(TARGET_DATASETS)).to_numpy()]
    base_sub["molecule_id"] = base_sub["molecule_id"].astype(str)
    base_sub["dataset"] = base_sub["dataset"].astype(str)
    base_sub["key"] = base_sub["key"].astype(str)
    base_sub["smiles"] = base_sub["smiles"].fillna("").astype(str)
    base_sub = base_sub[
        [((d, m) in eval_pair_set) for d, m in zip(base_sub["dataset"], base_sub["molecule_id"])]
    ].reset_index(drop=True)

    base_by_dm: dict[tuple[str, str], pd.DataFrame] = {
        (str(d), str(m)): g.reset_index(drop=True)
        for (d, m), g in base_sub.groupby(["dataset", "molecule_id"], sort=False)
    }

    # Build top-3 predicted formula keys per molecule from base_sub (uint64 bit-exact from signed int64)
    top_formulas_by_dm: dict[tuple[str, str], list[int]] = {}
    for dm, g in base_by_dm.items():
        if "formula_key" in g.columns and "formula_rank" in g.columns:
            fks_raw = (
                g[["formula_key", "formula_rank"]]
                .drop_duplicates(subset=["formula_key"])
                .sort_values("formula_rank")
                ["formula_key"]
                .tolist()
            )
            top_formulas_by_dm[dm] = [int(x) & 0xFFFFFFFFFFFFFFFF for x in fks_raw[:3]]
        else:
            top_formulas_by_dm[dm] = []

    # Build blind Top-1 predicted formula strings for W13-C1 H1 encoding (NEVER ground-truth formula!)
    blind_top1_formula_by_dm: dict[tuple[str, str], str] = {}
    for dm, fks in top_formulas_by_dm.items():
        blind_top1_formula_by_dm[dm] = _fkey_to_formula_str(fks[0]) if fks else ""

    # 3. Extract W13-C1 H1 logits once for all dev_2_3 queries using BLIND Top-1 predicted formula
    h1_logits_by_dm, h1_encode_sec = _extract_w13c1_h1_logits(
        eval_df,
        blind_top1_formula_by_dm,
        cache_path=WORK_BUILD / "w13c1_h1_logits_dev23_blind_cache.npz",
    )

    # 4. Load live Condition B pools & compute Class 3A / Class 3B exclusion sets
    live_by_dm: dict[tuple[str, str], list[dict[str, Any]]] = {}
    all_parent_keys: set[str] = set()
    for ds in TARGET_DATASETS:
        _ensure_non_casmi(ds)
        lp = SCORE_CACHE / "pools" / f"{ds}_noref_live.parquet"
        if not lp.is_file():
            continue
        ldf = pq.read_table(lp).to_pandas()
        ldf = ldf[ldf["condition"] == "B"]
        for mid, g in ldf.groupby("molecule_id", sort=False):
            dm = (str(ds), str(mid))
            if dm not in eval_pair_set:
                continue
            recs = g.to_dict(orient="records")
            live_by_dm[dm] = recs
            for r in recs:
                pk = str(r.get("best_parent_key") or "").strip()
                if pk:
                    all_parent_keys.add(pk)

    # Load parent SMILES map (read-only) for strict_tier3b filtering
    parent_smi_map: dict[str, str] = {}
    p_cache = INPUTS / "eval_boardsim_ac" / "parent_smiles_map.parquet"
    if p_cache.is_file():
        pdf = pq.read_table(p_cache).to_pandas()
        parent_smi_map.update(dict(zip(pdf["key"].astype(str), pdf["smiles"].astype(str))))

    fp_cache: dict[str, Any] = {}
    excl_3a_by_dm: dict[tuple[str, str], set[str]] = {}
    excl_3b_by_dm: dict[tuple[str, str], set[str]] = {}
    live_keys_3a: dict[tuple[str, str], set[str]] = {}
    live_keys_3b: dict[tuple[str, str], set[str]] = {}
    seeds_3a_by_dm: dict[tuple[str, str], list[dict[str, Any]]] = {}
    seeds_3b_by_dm: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for _, row in eval_df.iterrows():
        ds = str(row["dataset"])
        mid = str(row["molecule_id"])
        dm = (ds, mid)
        tkeys = set(truth_all.get(mid, set()))
        if row["primary_key"]:
            tkeys.add(str(row["primary_key"])[:14])
        if row["accepted_keys_csv"]:
            for tok in str(row["accepted_keys_csv"]).split(","):
                if tok.strip():
                    tkeys.add(tok.strip()[:14])
        ans_smi = str(row["primary_smiles"] or "")
        df_m = base_by_dm.get(dm, pd.DataFrame())

        # Class 3A exclusions: answer keys + e180
        excl_3a = set(tkeys)
        excl_3a_by_dm[dm] = excl_3a | e180

        # Class 3B exclusions: exact compute_congener_exclusions (tau_cluster=0.72)
        if not df_m.empty and ans_smi:
            key_to_smi_m = dict(zip(df_m["key"].astype(str).tolist(), df_m["smiles"].astype(str).tolist()))
            # Also include live parent keys so congener parents are caught in excl_3b!
            for r in live_by_dm.get(dm, ()):
                pk = str(r.get("best_parent_key") or "").strip()
                if pk and pk in parent_smi_map and pk not in key_to_smi_m:
                    key_to_smi_m[pk] = parent_smi_map[pk]
            excl_3b = BAD.compute_congener_exclusions(
                tkeys,
                ans_smi,
                key_to_smi_m,
                regime="tier3b",
                tau_cluster=BAD.DEFAULT_TAU_CLUSTER,
                fp_cache=fp_cache,
            )
        else:
            excl_3b = set(tkeys)
        excl_3b_by_dm[dm] = excl_3b | e180

        # Build surviving Top-5 DB seeds for Class 3A and Class 3B
        if not df_m.empty:
            tb = np.nan_to_num(df_m["tot_base"].to_numpy(dtype=np.float64), nan=-1e9)
            ord_idx = np.argsort(-tb, kind="mergesort")
            # Class 3A seeds (answer removed)
            s3a, s3b = [], []
            del_ranks_3b: set[int] = set()
            orig_non_ans_rank = 0
            for idx_r in ord_idx:
                k_r = str(df_m["key"].iat[int(idx_r)])
                s_r = str(df_m["smiles"].iat[int(idx_r)])
                fk_r = (int(df_m["formula_key"].iat[int(idx_r)]) & 0xFFFFFFFFFFFFFFFF) if "formula_key" in df_m.columns else 0
                if k_r not in excl_3a:
                    orig_non_ans_rank += 1
                    if len(s3a) < 5 and s_r:
                        s3a.append({"key": k_r, "smiles": s_r, "formula_key": fk_r, "rank": len(s3a) + 1})
                    if k_r in excl_3b and orig_non_ans_rank <= 15:
                        del_ranks_3b.add(orig_non_ans_rank)
                if k_r not in excl_3b and len(s3b) < 5 and s_r:
                    s3b.append({"key": k_r, "smiles": s_r, "formula_key": fk_r, "rank": len(s3b) + 1})
            seeds_3a_by_dm[dm] = s3a
            seeds_3b_by_dm[dm] = s3b
            surv_smis_3b = [x["smiles"] for x in s3b]
        else:
            seeds_3a_by_dm[dm] = []
            seeds_3b_by_dm[dm] = []
            del_ranks_3b = set()
            surv_smis_3b = []

        # Filter live Condition B pool for Class 3A and Class 3B
        raw_live = live_by_dm.get(dm, ())
        filt_3a = BAD.filter_generated_by_parent_exclusion(raw_live, excl_3a_by_dm[dm])
        filt_3b = BAD.filter_generated_by_parent_exclusion(
            raw_live,
            excl_3b_by_dm[dm],
            strict_tier3b=True,
            deleted_seed_ranks=del_ranks_3b,
            surviving_top_seed_smiles=surv_smis_3b,
            fp_cache=fp_cache,
        )
        live_keys_3a[dm] = {str(r["key"]) for r in filt_3a}
        live_keys_3b[dm] = {str(r["key"]) for r in filt_3b}

    # 5. Load Index, Reference, RefParentIndex, and PredictedParentIndex (#59v2 COCONUT)
    _log("Loading Index, Reference, RefParentIndex, and PredictedParentIndex (#59v2)...")
    idx = Index()
    ref = Reference()
    pidx_ref = VNG.RefParentIndex(idx, ref, np_only=False)
    ppi = PPI.PredictedParentIndex(COCONUT_PARENTS_PQ)

    # Also build T >= 0.72 exclusion check against PredictedParentIndex & RefParentIndex parents for Class 3B!
    # (compute_congener_exclusions above only saw DB candidates + live parents; for Class 3B we MUST ALSO
    #  reject ANY retrieved RefParentIndex or PredictedParentIndex parent with Morgan-2048 T >= 0.72 to truth!)
    mgen_2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    truth_fp_by_dm: dict[tuple[str, str], Any] = {}
    for _, row in eval_df.iterrows():
        dm = (str(row["dataset"]), str(row["molecule_id"]))
        smi = str(row["primary_smiles"] or "")
        if smi:
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                Chem.RemoveStereochemistry(m)
                truth_fp_by_dm[dm] = mgen_2048.GetFingerprint(m)

    from rdkit import DataStructs

    def _is_tier3b_congener_parent(dm: tuple[str, str], parent_key: str, parent_smiles: str) -> bool:
        if parent_key in excl_3b_by_dm[dm]:
            return True
        tfp = truth_fp_by_dm.get(dm)
        if tfp is None or not parent_smiles:
            return False
        pfp = fp_cache.get(parent_smiles)
        if pfp is None:
            pm = Chem.MolFromSmiles(parent_smiles)
            if pm is None:
                return True
            Chem.RemoveStereochemistry(pm)
            pfp = mgen_2048.GetFingerprint(pm)
            fp_cache[parent_smiles] = pfp
        return float(DataStructs.TanimotoSimilarity(tfp, pfp)) >= BAD.DEFAULT_TAU_CLUSTER

    # 6. Load existing #59v2 baseline MMP library + 26-SMIRKS deltas for exact `live + #59v2` baseline
    mmp_baseline_path = INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json"
    mmp_baseline_lib = MEG.MMPLibrary.from_json(mmp_baseline_path) if mmp_baseline_path.is_file() else None
    t36_active_deltas = tuple(t36_lib.nonzero_deltas[: int(args.top_n_deltas)])
    p59_deltas = tuple(VNG.UNIQUE_DELTAS)

    # Pre-cache known DB keys per formula key for Condition-B dedup
    all_fkeys_needed = {fk for fks in top_formulas_by_dm.values() for fk in fks}
    known_by_fkey: dict[int, set[str]] = {}
    for fk in all_fkeys_needed:
        lo, hi = idx.span(int(fk))
        known_by_fkey[int(fk)] = set(idx.table.column("key").slice(lo, hi - lo).to_pylist()) if hi > lo else set()

    # Precompute stereo-free canonical truth SMILES for O(1) raw-hit check (Top-30/Top-12 always use exact competition_key!)
    truth_canon_smi_by_dm: dict[tuple[str, str], str] = {}
    for _, row in eval_df.iterrows():
        dm = (str(row["dataset"]), str(row["molecule_id"]))
        smi = str(row["primary_smiles"] or "")
        if smi:
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                Chem.RemoveStereochemistry(m)
                truth_canon_smi_by_dm[dm] = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)

    # Run per-dataset evaluation for BOTH Class 3A and Class 3B
    results_by_regime: dict[str, dict[tuple[str, str], dict[str, Any]]] = {"Class3A_LAO": {}, "Class3B_cluster": {}}
    timings_ms: dict[str, list[float]] = defaultdict(list)
    top12_rows_for_phase2: list[dict[str, Any]] = []
    fp_bits_cache: dict[str, np.ndarray | None] = {}

    for ds in TARGET_DATASETS:
        mids = eval_mids_by_ds.get(ds, [])
        if not mids:
            continue
        _ensure_non_casmi(ds)
        sp_path, hide_path = _spectra_and_hide_for_dataset(ds)
        spectra = VNS.load_flat_spectra(sp_path, mids)
        hide_arr, _ = read_hide(hide_path, mids, ref)
        mol_top_f = {m: top_formulas_by_dm[(ds, m)] for m in mids}

        # Single-pass parent retrieval per dataset (Class 3A excl, top 2*K so Class 3B has ample non-congeners)
        excl_3a_ds = {m: excl_3a_by_dm[(ds, m)] for m in mids}
        t_pr0 = time.perf_counter()
        ref_parents_ds, _ = VNG.find_grounded_parents(
            mids,
            mol_top_f,
            spectra,
            ref,
            pidx_ref,
            deltas=t36_active_deltas,
            hidden=hide_arr,
            excluded_parent_keys_by_mol=excl_3a_ds,
            max_parents_per_mol=int(args.max_parents_per_source) * 2,
            min_modcos=float(args.ref_min_modcos),
        )
        ppi_parents_ds, _ = PPI.find_predicted_grounded_parents(
            mids,
            mol_top_f,
            spectra,
            ppi,
            deltas=t36_active_deltas,
            excluded_parent_keys_by_mol=excl_3a_ds,
            metric="hybrid_60_mp",
            max_parents_per_mol=int(args.max_parents_per_source) * 2,
            min_modcos=float(args.ppi_min_modcos),
        )
        pr_ms_per_mol = 1000.0 * (time.perf_counter() - t_pr0) / max(1, len(mids))
        timings_ms["parent_retrieval_ms"].append(pr_ms_per_mol)
        _log(
            f"  [{ds}] Single-pass parents retrieved in {time.perf_counter() - t_pr0:.1f}s "
            f"({pr_ms_per_mol:.1f} ms/mol; ref={sum(len(v) for v in ref_parents_ds.values())}, "
            f"ppi={sum(len(v) for v in ppi_parents_ds.values())})"
        )

        # Also single-pass #59v2 baseline parents (top 24 under Class 3A excl, filtered for 3B)
        p59_parents_ds, _ = PPI.find_predicted_grounded_parents(
            mids,
            mol_top_f,
            spectra,
            ppi,
            deltas=p59_deltas,
            excluded_parent_keys_by_mol=excl_3a_ds,
            metric="hybrid_60_mp",
            max_parents_per_mol=24,
            min_modcos=0.60,
        )

        for regime in ("Class3A_LAO", "Class3B_cluster"):
            is_3b = regime == "Class3B_cluster"
            excl_map = {m: (excl_3b_by_dm[(ds, m)] if is_3b else excl_3a_by_dm[(ds, m)]) for m in mids}
            # Treat ALL regime-deleted keys (truth keys in 3A; truth + T>=0.72 congeners in 3B) as deleted
            # in the known-key filter so close congener decoys compete honestly for Top-30/Top-12 slots!
            del_map = {m: (excl_map[m] - e180) for m in mids}

            # --- A. Baseline #59v2 (exact shipped hybrid_60_mp, min_modcos=0.60, max_parents=12) ---
            p59_parents = {}
            for m in mids:
                plist = p59_parents_ds.get(m, ())
                if is_3b:
                    plist = [
                        p for p in plist
                        if not _is_tier3b_congener_parent((ds, m), str(p["parent_key"]), str(p["parent_smiles"]))
                    ]
                p59_parents[m] = list(plist[:12])
            p59_cands, _ = PPI.generate_predicted_parent_candidates(
                p59_parents,
                idx,
                mmp_lib=mmp_baseline_lib,
                deleted_keys_by_mol=del_map,
                max_virtual_per_mol=20,
            )

            ref_parents = ref_parents_ds
            ppi_parents = ppi_parents_ds

            # Merge parents per molecule and enforce strict T >= 0.72 exclusion on Class 3B
            gen_tasks = []
            for m in mids:
                dm = (ds, m)
                merged_p: list[dict[str, Any]] = []
                seen_p: set[tuple[str, int]] = set()
                for src_tag, plist in (("ref", ref_parents.get(m, ())), ("ppi_coconut", ppi_parents.get(m, ()))):
                    for p in plist:
                        pk = str(p["parent_key"])
                        psmi = str(p["parent_smiles"])
                        tfk = int(p["target_fkey"])
                        if is_3b and _is_tier3b_congener_parent(dm, pk, psmi):
                            continue
                        if (pk, tfk) in seen_p:
                            continue
                        seen_p.add((pk, tfk))
                        merged_p.append({
                            "parent_key": pk,
                            "parent_smiles": psmi,
                            "target_formula_key": tfk,
                            "delta": tuple(int(x) for x in p["delta"]),
                            "parent_modcos": float(p["modcos"]),
                            "parent_source": src_tag,
                        })
                merged_p.sort(key=lambda x: -x["parent_modcos"])
                seeds_m = seeds_3b_by_dm[dm] if is_3b else seeds_3a_by_dm[dm]
                gen_tasks.append((
                    m,
                    merged_p[: int(args.max_parents_per_source) * 2],
                    seeds_m,
                    int(args.max_raw_per_mol),
                    int(args.max_per_parent),
                    int(args.max_per_seed),
                    True,
                ))

            # --- C. Parallel T36 1+2-Site Transform Application ---
            raw_by_mol: dict[str, list[dict[str, Any]]] = {}
            n_proc = max(1, min(int(args.processes), len(gen_tasks)))
            if n_proc > 1 and len(gen_tasks) >= 8:
                ctx_mp = get_context("spawn")
                with ProcessPoolExecutor(
                    max_workers=n_proc,
                    mp_context=ctx_mp,
                    initializer=_init_t36_worker,
                    initargs=(str(args.lib_parquet),),
                ) as ex:
                    for mid_out, rows_out, dt_ms in ex.map(_generate_t36_for_mol_worker, gen_tasks, chunksize=4):
                        raw_by_mol[mid_out] = rows_out
                        timings_ms["transform_apply_ms"].append(dt_ms)
            else:
                _init_t36_worker(str(args.lib_parquet))
                for t in gen_tasks:
                    mid_out, rows_out, dt_ms = _generate_t36_for_mol_worker(t)
                    raw_by_mol[mid_out] = rows_out
                    timings_ms["transform_apply_ms"].append(dt_ms)

            # --- D. Stage A: Bit-Packed W13-C1 H1 CSR Pruning (<= max_raw -> Top-30) ---
            t_h1_0 = time.perf_counter()
            top30_by_mol: dict[str, list[dict[str, Any]]] = {}
            raw_hit_by_mol: dict[str, bool] = {}
            pairs_for_flare: list[tuple[str, str]] = []

            for m in mids:
                dm = (ds, m)
                tkeys = set(truth_all.get(m, set()))
                raw_cands = raw_by_mol.get(m, [])
                h1_lg = h1_logits_by_dm.get(dm)
                top30, pstats = MCT.prune_candidates_h1_to_30(
                    raw_cands,
                    h1_lg,
                    known_keys_by_fkey=known_by_fkey,
                    deleted_keys=del_map[m],
                    excluded_self_keys=None,
                    top_k=int(args.top_k_h1),
                    max_raw=int(args.max_raw_per_mol),
                    fp_bits_cache=fp_bits_cache,
                )
                top30_by_mol[m] = top30
                timings_ms["h1_featurize_ms"].append(float(pstats["featurize_ms"]))
                timings_ms["h1_csr_dot_ms"].append(float(pstats["csr_dot_ms"]))
                for r in top30:
                    pairs_for_flare.append((m, str(r["smiles"])))

                # Fast O(1) raw hit check: exact competition_key in Top-30 OR canonical stereo-free SMILES match
                if any(str(r["key"]) in tkeys for r in top30):
                    raw_hit_by_mol[m] = True
                else:
                    t_csmi = truth_canon_smi_by_dm.get(dm, "")
                    raw_hit_by_mol[m] = bool(t_csmi and any(str(rc["smiles"]) == t_csmi for rc in raw_cands))
            _log(f"  [{ds} {regime}] H1 CSR pruned {sum(len(v) for v in raw_by_mol.values()):,} raw -> {len(pairs_for_flare):,} Top-30 in {time.perf_counter() - t_h1_0:.1f}s")

            # --- E. Stage B: FLARE v2 Scoring on Top-30 -> Top-12 ---
            flare2_cache: dict[tuple[str, str], float] = {}
            fl_ms_per_mol = 0.0
            if (not args.no_flare) and pairs_for_flare:
                t_fl0 = time.perf_counter()
                DRW.score_pairs_flare2(
                    mids,
                    pairs_for_flare,
                    sp_path,
                    flare2_cache,
                    processes=int(args.processes),
                )
                fl_ms_per_mol = 1000.0 * (time.perf_counter() - t_fl0) / max(1, len(mids))
            timings_ms["flare_v2_top30_ms"].append(fl_ms_per_mol)

            for m in mids:
                dm = (ds, m)
                tkeys = set(truth_all.get(m, set()))
                fl_map = {str(r["smiles"]): flare2_cache.get((m, str(r["smiles"])), float("nan")) for r in top30_by_mol[m]}
                top12 = MCT.select_top30_to_top12(
                    top30_by_mol[m],
                    flare2_scores=fl_map if flare2_cache else None,
                    top_k=int(args.top_k_final),
                    h1_weight=0.45,
                    flare_weight=0.55,
                )

                base_live = live_keys_3b[dm] if is_3b else live_keys_3a[dm]
                base_p59 = {str(r["key"]) for r in p59_cands.get(m, ())}
                base_keys = base_live | base_p59
                t36_top30_keys = {str(r["key"]) for r in top30_by_mol[m]}
                t36_top12_keys = {str(r["key"]) for r in top12}

                results_by_regime[regime][dm] = {
                    "baseline_hit": bool(tkeys & base_keys),
                    "live_hit": bool(tkeys & base_live),
                    "p59_hit": bool(tkeys & base_p59),
                    "t36_raw_hit": bool(raw_hit_by_mol[m]),
                    "t36_top30_hit": bool(tkeys & t36_top30_keys),
                    "t36_top12_hit": bool(tkeys & t36_top12_keys),
                    "n_raw": len(raw_by_mol.get(m, [])),
                    "n_top30": len(top30_by_mol[m]),
                    "n_top12": len(top12),
                }

                # Collect Top-12 pairs for Phase 2 L4 plan (both Class 3A and Class 3B union)
                for r in top12:
                    top12_rows_for_phase2.append({
                        "dataset": ds,
                        "molecule_id": m,
                        "regime": regime,
                        "key": str(r["key"]),
                        "smiles": str(r["smiles"]),
                        "formula_key": int(r["formula_key"]),
                        "tx_type": str(r.get("tx_type", "")),
                        "parent_source": str(r.get("parent_source", "")),
                        "best_parent_key": str(r.get("best_parent_key", "")),
                        "parent_modcos": float(r.get("parent_modcos", 0.0)),
                        "support": int(r.get("support", 0)),
                        "h1_bce": float(r.get("h1_bce", float("nan"))),
                        "flare_v2": float(r.get("flare_v2", float("nan"))),
                        "stage1_blend": float(r.get("stage1_blend", 0.0)),
                    })

        _log(f"Finished dataset {ds} ({len(mids)} mols) for Class 3A + Class 3B in {time.perf_counter() - t_all:.1f}s")

    # 7. Save per-molecule outcomes and summarize metrics with 10,000-rep cluster-grouped paired bootstrap 95% CIs
    per_mol_rows: list[dict[str, Any]] = []
    for regime in ("Class3A_LAO", "Class3B_cluster"):
        for _, row in eval_df.iterrows():
            dm = (str(row["dataset"]), str(row["molecule_id"]))
            r = results_by_regime[regime][dm]
            per_mol_rows.append({
                "dataset": dm[0],
                "molecule_id": dm[1],
                "stratum_source": str(row["stratum_source"]),
                "cluster_id": str(row["cluster_id"]),
                "board_split": str(row["board_split"]),
                "regime": regime,
                **r,
            })
    per_mol_path = RES_DIR / "per_molecule_outcomes_dev23.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(per_mol_rows), preserve_index=False), per_mol_path, compression="zstd")

    def _summarize_slice(sub_df: pd.DataFrame, regime: str) -> dict[str, Any]:
        dms = list(zip(sub_df["dataset"].astype(str), sub_df["molecule_id"].astype(str)))
        cids = sub_df["cluster_id"].astype(str).tolist()
        recs = [results_by_regime[regime][dm] for dm in dms]
        n = len(recs)
        base = np.asarray([int(r["baseline_hit"]) for r in recs], dtype=np.float64)
        comb_raw = np.asarray([int(r["baseline_hit"] or r["t36_raw_hit"]) for r in recs], dtype=np.float64)
        comb_30 = np.asarray([int(r["baseline_hit"] or r["t36_top30_hit"]) for r in recs], dtype=np.float64)
        comb_12 = np.asarray([int(r["baseline_hit"] or r["t36_top12_hit"]) for r in recs], dtype=np.float64)
        t36_12 = np.asarray([int(r["t36_top12_hit"]) for r in recs], dtype=np.float64)
        t36_30 = np.asarray([int(r["t36_top30_hit"]) for r in recs], dtype=np.float64)
        t36_raw = np.asarray([int(r["t36_raw_hit"]) for r in recs], dtype=np.float64)

        miss_mask = base == 0.0
        n_miss = int(miss_mask.sum())
        miss_cids = [cids[i] for i in range(n) if miss_mask[i]]
        empty_ci = {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0, "n_clusters": 0}
        miss_raw_ci = _cluster_paired_bootstrap_ci(t36_raw[miss_mask], None, miss_cids) if n_miss else empty_ci
        miss_30_ci = _cluster_paired_bootstrap_ci(t36_30[miss_mask], None, miss_cids) if n_miss else empty_ci
        miss_12_ci = _cluster_paired_bootstrap_ci(t36_12[miss_mask], None, miss_cids) if n_miss else empty_ci

        abs_30_ci = _cluster_paired_bootstrap_ci(base, comb_30, cids)
        abs_12_ci = _cluster_paired_bootstrap_ci(base, comb_12, cids)
        abs_raw_ci = _cluster_paired_bootstrap_ci(base, comb_raw, cids)

        return {
            "n_queries": int(n),
            "n_clusters": int(len(set(cids))),
            "baseline_live_p59v2_hits": int(base.sum()),
            "baseline_live_p59v2_recall": round(float(base.mean()), 6) if n else 0.0,
            "n_baseline_misses": int(n_miss),
            "t36_raw_standalone_hits": int(t36_raw.sum()),
            "t36_top30_standalone_hits": int(t36_30.sum()),
            "t36_top12_standalone_hits": int(t36_12.sum()),
            "combined_raw_hits": int(comb_raw.sum()),
            "combined_top30_hits": int(comb_30.sum()),
            "combined_top12_hits": int(comb_12.sum()),
            "miss_rescue_raw": miss_raw_ci,
            "miss_rescue_top30": miss_30_ci,
            "miss_rescue_top12": miss_12_ci,
            "abs_gain_raw": abs_raw_ci,
            "abs_gain_top30": abs_30_ci,
            "abs_gain_top12": abs_12_ci,
            "mean_n_raw": round(float(np.mean([r["n_raw"] for r in recs])), 2) if n else 0.0,
            "mean_n_top30": round(float(np.mean([r["n_top30"] for r in recs])), 2) if n else 0.0,
            "mean_n_top12": round(float(np.mean([r["n_top12"] for r in recs])), 2) if n else 0.0,
        }

    summary_slices: dict[str, Any] = {}
    slice_defs = {
        "enveda_0_4_plus_timsbench_dev_2_3": eval_df[eval_df["in_enveda_tb"]],
        "enveda_0_4_dev_2_3": eval_df[eval_df["dataset"] == "enveda_natural_products"],
        "timsbench_dev_2_3": eval_df[eval_df["dataset"] == "timsbench_plant_standards"],
        "boardsim_ac_dev_2_3": eval_df[eval_df["in_dev23"]],
        "dev_2_3_gnps_coconut": eval_df[eval_df["in_dev23"] & (eval_df["stratum_source"] == "gnps_timstof_coconut")],
        "dev_2_3_gnps_np_analog": eval_df[eval_df["in_dev23"] & (eval_df["stratum_source"] == "gnps_timstof_np_analog")],
    }
    for regime in ("Class3A_LAO", "Class3B_cluster"):
        summary_slices[regime] = {
            sname: _summarize_slice(sdf, regime) for sname, sdf in slice_defs.items()
        }

    # Check Kill Rule: >= +12 pp exact IK14 Top-12 recall gain on Class 3A/3B misses
    # OR >= +8 pp absolute across all Class 3A/3B queries (on enveda_0_4+timsbench dev_2_3 OR boardsim_ac dev_2_3)
    primary_checks = []
    for regime in ("Class3A_LAO", "Class3B_cluster"):
        for sname in ("enveda_0_4_plus_timsbench_dev_2_3", "boardsim_ac_dev_2_3"):
            s = summary_slices[regime][sname]
            m12 = float(s["miss_rescue_top12"]["mean"])
            a12 = float(s["abs_gain_top12"]["mean"])
            primary_checks.append({
                "regime": regime,
                "slice": sname,
                "miss_rescue_top12_pp": round(100.0 * m12, 2),
                "abs_gain_top12_pp": round(100.0 * a12, 2),
                "pass_miss_12pp": bool(m12 >= 0.12),
                "pass_abs_8pp": bool(a12 >= 0.08),
            })
    kill_test_pass = any(c["pass_miss_12pp"] or c["pass_abs_8pp"] for c in primary_checks)

    # Exact runtime breakdown & Kaggle 2x T4 projection for 400 mols
    mean_pr_ms = float(np.mean(timings_ms["parent_retrieval_ms"])) if timings_ms["parent_retrieval_ms"] else 0.0
    mean_tx_ms = float(np.mean(timings_ms["transform_apply_ms"])) if timings_ms["transform_apply_ms"] else 0.0
    mean_hf_ms = float(np.mean(timings_ms["h1_featurize_ms"])) if timings_ms["h1_featurize_ms"] else 0.0
    mean_hd_ms = float(np.mean(timings_ms["h1_csr_dot_ms"])) if timings_ms["h1_csr_dot_ms"] else 0.0
    mean_fl_ms = float(np.mean(timings_ms["flare_v2_top30_ms"])) if timings_ms["flare_v2_top30_ms"] else 0.0
    mean_h1_enc_ms = 1000.0 * h1_encode_sec / max(1, len(eval_df))
    total_cpu_ms_per_mol = mean_pr_ms + mean_tx_ms + mean_hf_ms + mean_hd_ms + mean_fl_ms
    proj_kaggle_400_sec = 400.0 * ((mean_pr_ms + mean_tx_ms + mean_hf_ms + mean_hd_ms) / 2.0 + mean_fl_ms / 5.0) / 1000.0

    # Deduplicate Top-12 pairs against existing Stage-2 score cache (strictly dev_2_3 only!)
    existing_s2 = _load_existing_stage2_cache_keys(TARGET_DATASETS)
    p2_df = pd.DataFrame(top12_rows_for_phase2)
    if not p2_df.empty:
        p2_unique = p2_df.drop_duplicates(subset=["dataset", "molecule_id", "key"]).reset_index(drop=True)
        is_new = [
            (str(d), str(m), str(k)) not in existing_s2
            for d, m, k in zip(p2_unique["dataset"], p2_unique["molecule_id"], p2_unique["key"])
        ]
        p2_new = p2_unique[is_new].reset_index(drop=True)
        per_ds_net_new = p2_new["dataset"].value_counts().to_dict()
    else:
        p2_unique = pd.DataFrame()
        p2_new = pd.DataFrame()
        per_ds_net_new = {}

    pairs_pq_path = WORK_BUILD / "pairs_to_score.parquet"
    if kill_test_pass and not p2_new.empty:
        pq.write_table(pa.Table.from_pandas(p2_new, preserve_index=False), pairs_pq_path, compression="zstd")

    # Calibrated Phase 2 1x L4 pricing: 2.73 CU/hr, calibrated to T20's measured 0.86 CU / 3,175 pairs
    # Enveda + TIMS Bench dev_2_3 run on local CPU (0 CU); GNPS dev_2_3 runs on 1x L4!
    n_net_new = int(len(p2_new))
    n_gnps_net_new = int(per_ds_net_new.get("gnps_timstof_stress", 0))
    n_cpu_net_new = n_net_new - n_gnps_net_new
    cu_per_pair_t20 = 0.86 / 3175.0  # 0.00027087 CU/pair at 2.73 CU/hr
    l4_est_cu = round(n_gnps_net_new * cu_per_pair_t20, 2)
    l4_est_min = round(l4_est_cu / 2.73 * 60.0, 1)

    report = {
        "schema_version": "w14_t36_phase1_killtest/v2",
        "verdict": "PASS_PRE_GPU" if kill_test_pass else "DROP",
        "casmi_files_read": 0,
        "sealed_1_3_read": False,
        "sealed_1_3_evaluated": int(sealed_1_3_evaluated),
        "h1_formula_source": "blind_top1_predicted_formula",
        "class3b_decoy_filter": "parent_only_congener_decoys_compete",
        "bootstrap_method": "cluster_id_grouped_10000_reps",
        "per_molecule_outcomes_path": str(per_mol_path),
        "transform_library": {
            "path": str(args.lib_parquet),
            "bytes": int(args.lib_parquet.stat().st_size),
            "counts": lib_data.get("counts", {}),
            "provenance": prov,
        },
        "primary_checks": primary_checks,
        "slices": summary_slices,
        "runtime": {
            "h1_encode_ms_per_mol_cpu": round(mean_h1_enc_ms, 3),
            "parent_retrieval_ms_per_mol": round(mean_pr_ms, 3),
            "transform_apply_ms_per_mol": round(mean_tx_ms, 3),
            "h1_featurize_ms_per_mol": round(mean_hf_ms, 3),
            "h1_csr_dot_ms_per_mol": round(mean_hd_ms, 4),
            "flare_v2_top30_ms_per_mol_cpu": round(mean_fl_ms, 3),
            "total_cpu_ms_per_mol": round(total_cpu_ms_per_mol, 2),
            "projected_kaggle_2xT4_400mols_sec": round(proj_kaggle_400_sec, 1),
            "total_script_sec": round(time.perf_counter() - t_all, 1),
        },
        "phase2_l4_plan": {
            "pairs_to_score_path": str(pairs_pq_path) if (kill_test_pass and not p2_new.empty) else None,
            "n_total_unique_top12_pairs": int(len(p2_unique)),
            "n_net_new_pairs_after_cache_dedup": n_net_new,
            "per_dataset_net_new_pairs": {str(k): int(v) for k, v in per_ds_net_new.items()},
            "local_cpu_pairs_enveda_timsbench": int(n_cpu_net_new),
            "colab_l4_pairs_gnps": int(n_gnps_net_new),
            "l4_rate_cu_per_hr": 2.73,
            "calibration_basis": "T20 measured 0.86 CU / 3,175 pairs on 1x L4",
            "projected_l4_minutes": l4_est_min,
            "projected_l4_cu": l4_est_cu,
        },
    }

    out_json = RES_DIR / "phase1_killtest_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Saved report -> {out_json} | VERDICT={report['verdict']}")
    for c in primary_checks:
        _log(
            f"  [{c['regime']} | {c['slice']}] miss_rescue_top12=+{c['miss_rescue_top12_pp']:.2f} pp "
            f"| abs_gain_top12=+{c['abs_gain_top12_pp']:.2f} pp"
        )
    _log(
        f"Runtime: h1_csr_dot={mean_hd_ms:.4f} ms/mol, total_cpu={total_cpu_ms_per_mol:.1f} ms/mol, "
        f"proj_kaggle_400={proj_kaggle_400_sec:.1f}s | Phase 2 net-new pairs={n_net_new} (~{l4_est_min} min, ~{l4_est_cu} CU)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
