"""PG-04: GLACIER v2 fragment-enumerator recall vs root_token pooling collision audit (0 CU, CPU-only).

Separates GLACIER v2's close-isomer (Tanimoto >= 0.5) failure modes across BOTH polarities:
  - Positive mode: [M+H]+ using build/glacier/s3_arm3_v2.pt (eval null_policy=merge204060)
  - Negative mode: [M-H]- using build/glacier/s3_neg_v2.pt (eval null_policy=35ev)

Subcommands:
  pairs      Build leak-free close-isomer (and far-isomer reference) pair tables for both polarities.
  simulate   Run CPU GLACIER v2 simulations for all required (smiles, adduct, instrument, energy) tasks.
  audit      Compute isomer-separation cosines and 4-bucket isomer-specific peak breakdowns.
  decompose  Decompose "not_proposed" (zero-mass) isomer-specific peaks into:
               (a) subformula_impossible (no valid parent-constrained M2 subformula)
               (b1) proposer_recall_gap_k1_3 (reachable by GLACIER's own k<=3 atom-removal grammar)
               (b2) grammar_cap_bond_cut_or_depth (reachable by 1..3-bond cuts or 1-heavy-atom fragment)
               (c) missing_rearrangement_or_multibond (valid M2 subformula, not reachable by <=3 bond cuts)
  hook       Hook s3_arm3_v2.pt & s3_neg_v2.pt forward passes on 200 close-isomer pairs per polarity to
             measure internal fragment-embedding cosine similarity (root_token, token_in, post_decoder,
             hidden) and MembershipIntenDecoder attention mass when two isomers produce the SAME
             fragment formula via SAME vs DIFFERENT subgraphs.
  gate       Emit glacier_v3_gate.json and audit_report.json with explicit go/no-go recommendations.
  all        Run pairs -> simulate -> audit -> decompose -> hook -> gate.

No GPU compute (0 CU), zero CASMI file reads, excludes final_slice_t1.txt and external_check.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import simulated as SIM  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.threading_guard import mp_worker_initializer  # noqa: E402

POLARITIES: dict[str, dict[str, Any]] = {
    "pos": {
        "adduct": "[M+H]+",
        "checkpoint": INPUTS / "glacier" / "s3_arm3_v2.pt",
        "eval_null_policy": "merge204060",
    },
    "neg": {
        "adduct": "[M-H]-",
        "checkpoint": INPUTS / "glacier" / "s3_neg_v2.pt",
        "eval_null_policy": "35ev",
    },
}

INSTRUMENTS = ("Orbitrap", "QTOF", "timsTOF")
DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
WORK = OUT / "pregate_pg04_glacier_audit"
RESULTS = Path(__file__).resolve().parent

FLOOR = 0.005
TOP = 60
BELOW = 1.5
TOL_DA_LEGACY = 0.01   # intensity_probes parity tolerance
TOL_DA_STRICT = 0.005  # PG-04 Task 2 strict tolerance (5 mDa / 15 ppm)
TOL_PPM = 15.0
MIN_PEAKS = 3
SEED = 0
BINS = ((0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01))
_ELEMENT = re.compile(r"([A-Z][a-z]?)(\d*)")

# Monoisotopic masses for parent-constrained M2 subformula search
EXACT_MASS: dict[str, float] = {
    "H": 1.00782503223,
    "C": 12.0000000,
    "N": 14.00307400443,
    "O": 15.99491461957,
    "F": 18.99840316273,
    "P": 30.97376199842,
    "S": 31.9720711744,
    "Cl": 34.968852682,
    "Br": 78.9183376,
    "I": 126.9044719,
    "Si": 27.97692653465,
    "B": 11.00930536,
    "Se": 79.9165218,
}
PROTON_MASS = 1.007276466621
ELECTRON_MASS = 0.000548579909


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_formula(formula: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not isinstance(formula, str):
        return counts
    for el, n_str in _ELEMENT.findall(formula):
        counts[el] = counts.get(el, 0) + (int(n_str) if n_str else 1)
    return counts


def elements(formula: str) -> set[str]:
    return set(parse_formula(formula).keys()) if isinstance(formula, str) else {"?"}


def energy_key(e) -> str:
    if e is None or len(e) == 0:
        return "none"
    vals = sorted({int(round(float(x))) for x in e if x is not None and np.isfinite(x) and x > 0})
    return "+".join(str(v) for v in vals) if vals else "none"


def tanimoto_batch(smiles_pairs: list[tuple[str, str]]) -> list[float]:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps: dict[str, Any] = {}
    out: list[float] = []
    for sa, sb in smiles_pairs:
        for s in (sa, sb):
            if s not in fps:
                m = Chem.MolFromSmiles(s)
                fps[s] = gen.GetFingerprint(m) if m is not None else None
        fa, fb = fps[sa], fps[sb]
        if fa is None or fb is None:
            out.append(float("nan"))
        else:
            out.append(float(DataStructs.TanimotoSimilarity(fa, fb)))
    return out


# ---------------------------------------------------------------------------------------------- cosine & matching
def prep(mz, it, cut: float):
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if not len(mz):
        return None
    o = np.argsort(mz)
    mz, it = mz[o], it[o] / it.max()
    keep = (it >= FLOOR) & (mz <= cut)
    mz, it = mz[keep], it[keep]
    if len(mz) < MIN_PEAKS:
        return None
    if len(mz) > TOP:
        o = np.sort(np.argsort(-it, kind="stable")[:TOP])
        mz, it = mz[o], it[o]
    w = np.sqrt(it)
    return mz, w / np.linalg.norm(w)


def compare(a, b, tol_da: float = TOL_DA_LEGACY) -> tuple[float, float, float, float]:
    if a is None or b is None:
        return (np.nan,) * 4
    (am, aw), (bm, bw) = a, b
    tol = np.maximum(tol_da, TOL_PPM * 1e-6 * am)
    lo, hi = np.searchsorted(bm, am - tol, "left"), np.searchsorted(bm, am + tol, "right")
    cnt = hi - lo
    if cnt.sum() == 0:
        return 0.0, np.nan, 0.0, 0.0
    i = np.repeat(np.arange(len(am)), cnt)
    j = np.concatenate([np.arange(x, y) for x, y in zip(lo, hi) if y > x])
    prod = aw[i] * bw[j]
    used_i, used_j, s = np.zeros(len(am), bool), np.zeros(len(bm), bool), 0.0
    for k in np.lexsort((j, i, -prod)):
        if not used_i[i[k]] and not used_j[j[k]]:
            used_i[i[k]] = used_j[j[k]] = True
            s += prod[k]
    share_a, share_b = float(np.sum(aw[used_i] ** 2)), float(np.sum(bw[used_j] ** 2))
    return float(s), float(s / np.sqrt(share_a * share_b)), share_a, share_b


def matched_mask(a, b, tol_da: float = TOL_DA_LEGACY) -> np.ndarray:
    (am, aw), (bm, bw) = a, b
    tol = np.maximum(tol_da, TOL_PPM * 1e-6 * am)
    lo, hi = np.searchsorted(bm, am - tol, "left"), np.searchsorted(bm, am + tol, "right")
    cnt = hi - lo
    used_i, used_j = np.zeros(len(am), bool), np.zeros(len(bm), bool)
    if cnt.sum() == 0:
        return used_i
    i = np.repeat(np.arange(len(am)), cnt)
    j = np.concatenate([np.arange(x, y) for x, y in zip(lo, hi) if y > x])
    prod = aw[i] * bw[j]
    for k in np.lexsort((j, i, -prod)):
        if not used_i[i[k]] and not used_j[j[k]]:
            used_i[i[k]] = used_j[j[k]] = True
    return used_i


def height_at(mz: np.ndarray, sim_mz: np.ndarray, sim_rel: np.ndarray, tol_da: float = TOL_DA_LEGACY) -> np.ndarray:
    tol = np.maximum(tol_da, TOL_PPM * 1e-6 * mz)
    lo, hi = np.searchsorted(sim_mz, mz - tol, "left"), np.searchsorted(sim_mz, mz + tol, "right")
    return np.array([sim_rel[a:b].max() if b > a else -1.0 for a, b in zip(lo, hi)])


def stats(x) -> dict[str, Any]:
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    return {
        "n": int(len(x)),
        "mean": round(float(x.mean()), 4),
        "p25": round(float(np.percentile(x, 25)), 4),
        "median": round(float(np.median(x)), 4),
        "p75": round(float(np.percentile(x, 75)), 4),
    }


def share_ci(wins: np.ndarray, reps: int = 4000) -> dict[str, Any]:
    wins = np.asarray(wins, np.float64)
    wins = wins[np.isfinite(wins)]
    if not len(wins):
        return {"n": 0}
    rng = np.random.default_rng(SEED)
    m = wins[rng.integers(0, len(wins), (reps, len(wins)))].mean(axis=1)
    return {
        "n": int(len(wins)),
        "share": round(float(wins.mean()), 4),
        "ci": [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)],
    }


def win(a: float, b: float) -> float:
    if not (np.isfinite(a) and np.isfinite(b)):
        return np.nan
    return 1.0 if a > b else (0.5 if a == b else 0.0)


# ---------------------------------------------------------------------------------------------- pair tables
def spectra_library(adduct: str) -> pd.DataFrame:
    from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys

    banned, banned_stats = collect_banned_keys(Path(INPUTS).parent)
    if banned_stats.get("casmi_files_read", 0) != 0:
        raise RuntimeError("collect_banned_keys read a CASMI file")
    path = INPUTS / "clean" / "combined.parquet"
    filters = [("adduct", "==", adduct), ("instrument_class", "in", list(INSTRUMENTS))]
    meta = pq.read_table(
        path,
        filters=filters,
        columns=[
            "ingest_lib",
            "normalized_smiles",
            "molecular_formula",
            "instrument_class",
            "precursor_mz",
            "num_peaks",
            "collision_energy_ev",
            "source_id",
            "molecule_key",
        ],
    ).to_pandas()
    meta["row"] = np.arange(len(meta))
    n_all = len(meta)
    meta = meta[~meta["molecule_key"].isin(banned)]
    meta = meta[meta["molecular_formula"].map(lambda f: elements(f) <= {"C", "H", "O"})]
    meta["energy"] = meta["collision_energy_ev"].map(energy_key)
    meta = meta[meta["collision_energy_ev"].map(lambda e: e is not None and len(e) == 1) & (meta["energy"] != "none")]
    meta = meta[(meta["num_peaks"] >= 5) & meta["energy"].astype(int).between(5, 120)]
    log(
        f"library [{adduct}]: {n_all:,} rows on {INSTRUMENTS}; {len(meta):,} leak-free CHO rows with 1 energy, "
        f"{meta['molecule_key'].nunique():,} molecules"
    )
    if len(meta) == 0:
        return pd.DataFrame(
            columns=[
                "population", "source", "molecule", "key", "smiles", "formula",
                "instrument", "energy", "precursor_mz", "spectrum", "mz", "it", "group",
            ]
        )
    peaks = pq.read_table(path, filters=filters, columns=["ms2_mzs", "ms2_normalized_intensities"]).take(
        meta["row"].to_numpy()
    )
    meta["mz"] = peaks.column("ms2_mzs").to_pylist()
    meta["it"] = peaks.column("ms2_normalized_intensities").to_pylist()
    return pd.DataFrame(
        {
            "population": "library",
            "source": meta["ingest_lib"].to_numpy(),
            "molecule": meta["molecule_key"].to_numpy(),
            "key": meta["molecule_key"].to_numpy(),
            "smiles": meta["normalized_smiles"].to_numpy(),
            "formula": meta["molecular_formula"].to_numpy(),
            "instrument": meta["instrument_class"].to_numpy(),
            "energy": meta["energy"].to_numpy(),
            "precursor_mz": meta["precursor_mz"].to_numpy(),
            "spectrum": meta["source_id"].astype(str).to_numpy(),
            "mz": meta["mz"].to_numpy(),
            "it": meta["it"].to_numpy(),
            "group": meta["instrument_class"].to_numpy(),
        }
    )


def spectra_evaluation(adduct: str) -> pd.DataFrame:
    from pipeline.evaluation import catalog
    from pipeline.evaluation.dev04_cube import _spectra_parquet_for

    parts = []
    for ds in DATASETS:
        pop = catalog.population(ds)
        pop = pop.to_pandas() if hasattr(pop, "to_pandas") else pop
        pop = pop[pop["fold"].astype(str).isin(list("01234")) & pop["primary_answer_smiles"].notna()]
        pop = pop.set_index(pop["case_id"].astype(str))
        s = pd.read_parquet(_spectra_parquet_for(ds))
        s = s[(s["adduct"] == adduct) & s["molecule_id"].astype(str).isin(pop.index)]
        s = s[s["instrument_type"].isin(INSTRUMENTS)]
        if len(s) == 0:
            log(f"evaluation [{adduct}]: {ds}: 0 spectra")
            continue
        mid = s["molecule_id"].astype(str)
        parts.append(
            pd.DataFrame(
                {
                    "population": "evaluation",
                    "source": ds,
                    "molecule": mid.to_numpy(),
                    "key": pop.loc[mid, "primary_metric_key"].astype(str).to_numpy(),
                    "smiles": pop.loc[mid, "primary_answer_smiles"].astype(str).to_numpy(),
                    "formula": pop.loc[mid, "formula"].astype(str).to_numpy(),
                    "instrument": s["instrument_type"].to_numpy(),
                    "energy": s["collision_energy_ev"].map(energy_key).to_numpy(),
                    "precursor_mz": s["precursor_mz"].to_numpy(),
                    "spectrum": s["spectrum_id"].astype(str).to_numpy(),
                    "mz": s["ms2_mzs"].to_numpy(),
                    "it": s["ms2_normalized_intensities"].to_numpy(),
                    "group": ds,
                }
            )
        )
        log(f"evaluation [{adduct}]: {ds}: {len(parts[-1]):,} spectra of {parts[-1]['molecule'].nunique():,} mols")
    if not parts:
        return pd.DataFrame(
            columns=[
                "population", "source", "molecule", "key", "smiles", "formula",
                "instrument", "energy", "precursor_mz", "spectrum", "mz", "it", "group",
            ]
        )
    return pd.concat(parts, ignore_index=True)


def build_pairs(
    spec: pd.DataFrame, rng, cap_per_group: int, n_close: int, n_far: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(spec) == 0:
        empty_p = pd.DataFrame(columns=["a", "b", "key_a", "key_b", "energy", "tanimoto"])
        empty_p.attrs["found"] = {"molecule_pairs": 0, "close_0.5_or_more": 0, "far": 0}
        return spec, empty_p
    spec = spec[spec["mz"].map(lambda m: m is not None and len(m) >= 5)].copy()
    spec["n"] = spec["mz"].map(len)
    spec["cond"] = spec["group"] + "|" + spec["instrument"] + "|" + spec["energy"]
    spec = spec.sort_values(["key", "cond", "n", "spectrum"], ascending=[True, True, False, True])
    first = spec.groupby(["key", "cond"], sort=False).head(1).copy()
    rest = spec.drop(first.index)
    rest = rest.merge(first[["key", "cond", "source"]].rename(columns={"source": "first_source"}), on=["key", "cond"])
    rest["other_source"] = rest["source"] != rest["first_source"]
    rest = rest.sort_values(["key", "cond", "other_source", "n"], ascending=[True, True, False, False])
    rep = rest.groupby(["key", "cond"], sort=False).head(1)
    first = first.merge(
        rep[["key", "cond", "spectrum", "mz", "it", "other_source"]].rename(
            columns={
                "spectrum": "rep_spectrum",
                "mz": "rep_mz",
                "it": "rep_it",
                "other_source": "rep_other_source",
            }
        ),
        on=["key", "cond"],
        how="left",
    )
    first["sid"] = np.arange(len(first))

    rows = []
    for (_formula, _cond), g in first.groupby(["formula", "cond"], sort=True):
        if len(g) < 2:
            continue
        ids = g["sid"].to_numpy()
        if len(ids) > cap_per_group:
            ids = np.sort(rng.choice(ids, cap_per_group, replace=False))
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                rows.append((ids[x], ids[y]))
    if not rows:
        empty_p = pd.DataFrame(columns=["a", "b", "key_a", "key_b", "energy", "tanimoto"])
        empty_p.attrs["found"] = {"molecule_pairs": 0, "close_0.5_or_more": 0, "far": 0}
        return first.iloc[:0].copy(), empty_p
    pairs = pd.DataFrame(rows, columns=["a", "b"])
    key = first.set_index("sid")
    pairs["key_a"], pairs["key_b"] = key.loc[pairs["a"], "key"].to_numpy(), key.loc[pairs["b"], "key"].to_numpy()
    pairs["energy"] = key.loc[pairs["a"], "energy"].to_numpy()
    e = pd.to_numeric(pairs["energy"].str.split("+").str[0], errors="coerce").fillna(30.0)
    pairs = pairs.assign(_d=(e - 30.0).abs()).sort_values(["key_a", "key_b", "_d", "a"])
    pairs = pairs.groupby(["key_a", "key_b"], sort=False).head(2).drop(columns="_d").reset_index(drop=True)
    uniq = pairs.drop_duplicates(["key_a", "key_b"])
    smi_pairs = [(key.loc[a, "smiles"], key.loc[b, "smiles"]) for a, b in zip(uniq["a"], uniq["b"])]
    tanis = tanimoto_batch(smi_pairs)
    tani_map = {(ka, kb): t for (ka, kb), t in zip(zip(uniq["key_a"], uniq["key_b"]), tanis)}
    pairs["tanimoto"] = [tani_map[(ka, kb)] for ka, kb in zip(pairs["key_a"], pairs["key_b"])]
    pairs = pairs[pairs["tanimoto"].notna()]
    mol_pairs = pairs.drop_duplicates(["key_a", "key_b"])
    close = mol_pairs[mol_pairs["tanimoto"] >= 0.5]
    far = mol_pairs[mol_pairs["tanimoto"] < 0.5]
    n_found = {"molecule_pairs": len(mol_pairs), "close_0.5_or_more": len(close), "far": len(far)}
    if len(close) > n_close:
        close = close.sample(n_close, random_state=SEED)
    if len(far) > n_far:
        far = far.sample(n_far, random_state=SEED)
    keep = set(zip(close["key_a"], close["key_b"])) | set(zip(far["key_a"], far["key_b"]))
    pairs = pairs[[(ka, kb) in keep for ka, kb in zip(pairs["key_a"], pairs["key_b"])]].reset_index(drop=True)
    used = np.unique(np.r_[pairs["a"].to_numpy(), pairs["b"].to_numpy()])
    first = first[first["sid"].isin(used)].reset_index(drop=True)
    log(f"  pairs found {n_found}; kept {len(pairs):,} pair-conds of {len(keep):,} mol pairs, {len(first):,} spectra")
    pairs.attrs["found"] = n_found
    return first, pairs


def plan_of(pol: str, population: str, energy: str) -> tuple:
    if population == "library":
        return ((float(energy), 1.0),)
    ce = None if energy == "none" else [float(x) for x in energy.split("+")]
    null_policy = POLARITIES[pol]["eval_null_policy"]
    return tuple(SIM.resolve_energy_plan(ce, grid=SIM.ENERGY_GRID, null_policy=null_policy, merge_mode="bpi"))


def cmd_pairs(args) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    found_all: dict[str, Any] = {}
    for pol, cfg in POLARITIES.items():
        rng = np.random.default_rng(SEED)
        adduct = cfg["adduct"]
        found_all[pol] = {}
        todo = set()
        for pop_name, loader, n_close, n_far in (
            ("library", spectra_library, 4000, 300),
            ("evaluation", spectra_evaluation, 6000, 300),
        ):
            spec, pairs = build_pairs(loader(adduct), rng, cap_per_group=30, n_close=n_close, n_far=n_far)
            found_all[pol][pop_name] = pairs.attrs["found"]
            spec.to_parquet(WORK / f"{pol}_{pop_name}_spectra.parquet", index=False)
            pairs.to_parquet(WORK / f"{pol}_{pop_name}_pairs.parquet", index=False)
            for smi, inst, en in zip(spec["smiles"], spec["instrument"], spec["energy"]):
                for e, _ in plan_of(pol, pop_name, en):
                    todo.add((smi, inst, float(e)))
        tasks = pd.DataFrame(sorted(todo), columns=["smiles", "instrument", "energy"])
        tasks.to_parquet(WORK / f"{pol}_sim_tasks.parquet", index=False)
        log(f"[{pol} {adduct}] {len(tasks):,} sim tasks ({tasks['smiles'].nunique():,} unique structures)")
    (WORK / "pairs_found.json").write_text(json.dumps(found_all, indent=2) + "\n")


# ---------------------------------------------------------------------------------------------- CPU simulation
_NETS: dict[str, Any] = {}


def _sim_chunk(task: tuple) -> tuple[str, int, int, float]:
    pol, idx, instrument, smiles, energies = task
    out = WORK / f"sims_{pol}" / f"part_{idx:05d}.parquet"
    if out.is_file():
        return pol, idx, len(smiles), 0.0
    import torch
    from pipeline.glacier.timstof import load_checkpoint, simulate_timstof

    torch.set_num_threads(1)
    t0 = time.time()
    cfg = POLARITIES[pol]
    if pol not in _NETS:
        _NETS[pol] = load_checkpoint(cfg["checkpoint"], threads=1, device="cpu")
    sims = simulate_timstof(
        _NETS[pol],
        smiles,
        energies,
        adduct=cfg["adduct"],
        instrument=instrument,
        batch_size=8,
        device="cpu",
    )
    df = pd.DataFrame(
        {
            "smiles": smiles,
            "instrument": instrument,
            "energy": energies,
            "mz": [None if s is None else s.mz.astype(np.float64) for s in sims],
            "it": [None if s is None else s.intensity.astype(np.float64) for s in sims],
        }
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.rename(out)
    return pol, idx, len(smiles), time.time() - t0


def cmd_simulate(args) -> None:
    for pol in ("pos", "neg"):
        tasks = pd.read_parquet(WORK / f"{pol}_sim_tasks.parquet")
        if args.limit:
            tasks = tasks.head(args.limit)
        if len(tasks) == 0:
            log(f"[{pol}] 0 tasks")
            continue
        chunks, idx = [], 0
        for inst, g in tasks.groupby("instrument", sort=True):
            g = g.assign(n=g["smiles"].str.len()).sort_values(["n", "smiles", "energy"])
            for s in range(0, len(g), args.chunk):
                part = g.iloc[s : s + args.chunk]
                chunks.append((pol, idx, inst, part["smiles"].tolist(), part["energy"].tolist()))
                idx += 1
        order = np.random.default_rng(SEED).permutation(len(chunks))
        log(f"[{pol}] {len(tasks):,} simulations in {len(chunks)} chunks, {args.procs} processes")
        done, t0 = 0, time.time()
        with mp.get_context("spawn").Pool(args.procs, initializer=mp_worker_initializer) as pool:
            for k, (_p, _i, n, _sec) in enumerate(pool.imap_unordered(_sim_chunk, [chunks[j] for j in order]), 1):
                done += n
                if k % 10 == 0 or k == len(chunks):
                    log(f"  [{pol}] {k}/{len(chunks)} chunks, {done:,} sims, {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------------------------- Part 1: audit
def _load_sims(pol: str) -> dict[tuple[str, str, float], tuple[np.ndarray, np.ndarray]]:
    parts = sorted((WORK / f"sims_{pol}").glob("part_*.parquet"))
    if not parts:
        return {}
    sims = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    return {
        (s, i, float(e)): (m, t)
        for s, i, e, m, t in zip(sims["smiles"], sims["instrument"], sims["energy"], sims["mz"], sims["it"])
        if m is not None and len(m)
    }


def cmd_audit(args) -> None:
    audit_out: dict[str, Any] = {}
    missed_peak_rows: list[dict[str, Any]] = []

    for pol, cfg in POLARITIES.items():
        sim_of = _load_sims(pol)
        log(f"[audit {pol}] loaded {len(sim_of):,} non-empty simulations")
        pair_rows = []
        spec_rows_legacy = []
        spec_rows_strict = []

        for pop_name in ("library", "evaluation"):
            spec = pd.read_parquet(WORK / f"{pol}_{pop_name}_spectra.parquet").set_index("sid")
            pairs = pd.read_parquet(WORK / f"{pol}_{pop_name}_pairs.parquet")
            if len(pairs) == 0:
                continue
            real, rep, sim_prepped, sim_full = {}, {}, {}, {}
            for sid, r in spec.iterrows():
                cut = float(r["precursor_mz"]) - BELOW
                real[sid] = prep(r["mz"], r["it"], cut)
                rep[sid] = prep(r["rep_mz"], r["rep_it"], cut) if r["rep_mz"] is not None else None
                plan = plan_of(pol, pop_name, r["energy"])
                parts = [(*sim_of[(r["smiles"], r["instrument"], float(e))], w) for e, w in plan if (r["smiles"], r["instrument"], float(e)) in sim_of]
                if len(parts) == len(plan):
                    mm, ii = SIM.merge_energy_spectra(parts)
                    sim_prepped[sid] = prep(mm, ii, cut)
                    keep = (mm <= cut) & (ii > 0)
                    mm, ii = mm[keep], ii[keep]
                    if len(mm):
                        o = np.argsort(mm)
                        sim_full[sid] = (mm[o], ii[o] / ii.max())
                    else:
                        sim_full[sid] = None
                else:
                    sim_prepped[sid] = None
                    sim_full[sid] = None

            for a, b, tani in zip(pairs["a"], pairs["b"], pairs["tanimoto"]):
                ra, rb, sa, sb = real[a], real[b], sim_prepped[a], sim_prepped[b]
                rr, ss = compare(ra, rb), compare(sa, sb)
                own_a, own_b = compare(ra, sa)[0], compare(rb, sb)[0]
                cross_a, cross_b = compare(ra, sb)[0], compare(rb, sa)[0]
                rep_a_full, rep_b_full = compare(rep[a], ra), compare(rep[b], rb)
                pair_rows.append(
                    {
                        "polarity": pol,
                        "population": pop_name,
                        "group": spec.at[a, "group"],
                        "instrument": spec.at[a, "instrument"],
                        "energy": spec.at[a, "energy"],
                        "key_a": spec.at[a, "key"],
                        "key_b": spec.at[b, "key"],
                        "formula": spec.at[a, "formula"],
                        "cho": elements(spec.at[a, "formula"]) <= {"C", "H", "O"},
                        "tanimoto": float(tani),
                        "real_real": rr[0],
                        "real_real_heights": rr[1],
                        "real_real_shared": float(np.sqrt(rr[2] * rr[3])) if np.isfinite(rr[2]) else np.nan,
                        "sim_sim": ss[0],
                        "sim_sim_heights": ss[1],
                        "sim_sim_shared": float(np.sqrt(ss[2] * ss[3])) if np.isfinite(ss[2]) else np.nan,
                        "own_a": own_a,
                        "own_b": own_b,
                        "cross_a": cross_a,
                        "cross_b": cross_b,
                        "replicate_a": rep_a_full[0],
                        "replicate_b": rep_b_full[0],
                        "rep_a_vs_real_b": compare(rep[a], rb)[0],
                        "rep_b_vs_real_a": compare(rep[b], ra)[0],
                    }
                )
                # Isomer-specific peak breakdown (both tolerances)
                for x, y in ((a, b), (b, a)):
                    if real[x] is None or real[y] is None or sim_full[x] is None or sim_full[y] is None:
                        continue
                    mz, w = real[x]
                    share = w ** 2
                    for tol_da, target_list, collect_missed in (
                        (TOL_DA_LEGACY, spec_rows_legacy, False),
                        (TOL_DA_STRICT, spec_rows_strict, True),
                    ):
                        shared = matched_mask(real[x], real[y], tol_da=tol_da)
                        own = height_at(mz, *sim_full[x], tol_da=tol_da)
                        other = height_at(mz, *sim_full[y], tol_da=tol_da)
                        row: dict[str, Any] = {
                            "polarity": pol,
                            "population": pop_name,
                            "group": spec.at[x, "group"],
                            "tanimoto": float(tani),
                            "n_peaks": int(len(mz)),
                        }
                        for label, m in (("specific", ~shared), ("shared", shared)):
                            row[f"{label}_intensity"] = float(share[m].sum())
                            row[f"{label}_not_proposed"] = float(share[m & (own < 0)].sum())
                            row[f"{label}_under_floor"] = float(share[m & (own >= 0) & (own < FLOOR)].sum())
                            row[f"{label}_predicted"] = float(share[m & (own >= FLOOR)].sum())
                            row[f"{label}_predicted_also_by_isomer"] = float(share[m & (own >= FLOOR) & (other >= FLOOR)].sum())
                            row[f"{label}_predicted_only_by_own"] = float(share[m & (own >= FLOOR) & (other < FLOOR)].sum())
                            row[f"{label}_count"] = int(m.sum())
                            row[f"{label}_count_not_proposed"] = int((m & (own < 0)).sum())
                            row[f"{label}_count_under_floor"] = int((m & (own >= 0) & (own < FLOOR)).sum())
                            row[f"{label}_count_predicted_also_by_isomer"] = int((m & (own >= FLOOR) & (other >= FLOOR)).sum())
                            row[f"{label}_count_predicted_only_by_own"] = int((m & (own >= FLOOR) & (other < FLOOR)).sum())
                        target_list.append(row)

                        if collect_missed and tani >= 0.5:
                            miss_idx = np.where((~shared) & (own < 0))[0]
                            if len(miss_idx):
                                smi_x = str(spec.at[x, "smiles"])
                                form_x = str(spec.at[x, "formula"])
                                inst_x = str(spec.at[x, "instrument"])
                                en_x = str(spec.at[x, "energy"])
                                prec_x = float(spec.at[x, "precursor_mz"])
                                for idx_p in miss_idx:
                                    missed_peak_rows.append(
                                        {
                                            "polarity": pol,
                                            "population": pop_name,
                                            "smiles": smi_x,
                                            "key": str(spec.at[x, "key"]),
                                            "formula": form_x,
                                            "instrument": inst_x,
                                            "energy": en_x,
                                            "precursor_mz": prec_x,
                                            "peak_mz": float(mz[idx_p]),
                                            "peak_share": float(share[idx_p]),
                                            "tanimoto": float(tani),
                                        }
                                    )

        df_p = pd.DataFrame(pair_rows)
        df_p = df_p[df_p["real_real"].notna() & df_p["sim_sim"].notna()].reset_index(drop=True)
        df_p.to_parquet(WORK / f"{pol}_pairs_metrics.parquet", index=False)

        def _pair_block(d: pd.DataFrame) -> dict[str, Any]:
            if len(d) == 0:
                return {"pairs": 0}
            sim_wins = np.r_[
                [win(x, y) for x, y in zip(d["own_a"], d["cross_b"])],
                [win(x, y) for x, y in zip(d["own_b"], d["cross_a"])],
            ]
            real_wins = np.r_[
                [win(x, y) for x, y in zip(d["replicate_a"], d["rep_a_vs_real_b"])],
                [win(x, y) for x, y in zip(d["replicate_b"], d["rep_b_vs_real_a"])],
            ]
            return {
                "pairs": int(len(d)),
                "molecule_pairs": int(d[["key_a", "key_b"]].drop_duplicates().shape[0]),
                "measured_isomer_cosine": stats(d["real_real"]),
                "simulated_isomer_cosine": stats(d["sim_sim"]),
                "measured_height_agreement": stats(d["real_real_heights"]),
                "simulated_height_agreement": stats(d["sim_sim_heights"]),
                "measured_shared_share": stats(d["real_real_shared"]),
                "simulated_shared_share": stats(d["sim_sim_shared"]),
                "measured_replicate_cosine": stats(np.r_[d["replicate_a"], d["replicate_b"]]),
                "simulation_picks_right": share_ci(sim_wins),
                "measured_reference_picks_right": share_ci(real_wins),
            }

        def _spec_block(d: pd.DataFrame) -> dict[str, Any]:
            if len(d) == 0:
                return {"comparisons": 0}
            out: dict[str, Any] = {
                "comparisons": int(len(d)),
                "mean_specific_intensity_share": round(float(d["specific_intensity"].mean()), 4),
            }
            for label in ("specific", "shared"):
                tot_i = float(d[f"{label}_intensity"].sum())
                tot_c = int(d[f"{label}_count"].sum())
                out[label] = {
                    "intensity_weighted": {
                        k: round(float(d[f"{label}_{k}"].sum() / tot_i), 4) if tot_i > 0 else 0.0
                        for k in ("not_proposed", "under_floor", "predicted", "predicted_also_by_isomer", "predicted_only_by_own")
                    },
                    "peak_count_weighted": {
                        "total_peaks": tot_c,
                        **{
                            k: round(float(d[f"{label}_count_{k}"].sum() / tot_c), 4) if tot_c > 0 else 0.0
                            for k in ("not_proposed", "under_floor", "predicted_also_by_isomer", "predicted_only_by_own")
                        },
                    },
                }
            return out

        pol_summary: dict[str, Any] = {"adduct": cfg["adduct"], "checkpoint": str(cfg["checkpoint"]), "pairs": {}, "specific_peaks": {}}
        for pop_name in ("library", "evaluation"):
            d = df_p[df_p["population"] == pop_name]
            pol_summary["pairs"][pop_name] = {
                "all": _pair_block(d),
                "close_ge_0.5": _pair_block(d[d["tanimoto"] >= 0.5]),
                "far_lt_0.5": _pair_block(d[d["tanimoto"] < 0.5]),
                **{
                    f"tanimoto_{lo:.1f}_{min(hi, 1.0):.1f}": _pair_block(d[(d["tanimoto"] >= lo) & (d["tanimoto"] < hi)])
                    for lo, hi in BINS
                },
            }
        for tol_name, srows in (("tol_10mDa_15ppm", spec_rows_legacy), ("tol_5mDa_15ppm", spec_rows_strict)):
            ds = pd.DataFrame(srows)
            pol_summary["specific_peaks"][tol_name] = {}
            for pop_name in ("library", "evaluation"):
                if len(ds) == 0:
                    continue
                dp = ds[ds["population"] == pop_name]
                pol_summary["specific_peaks"][tol_name][pop_name] = {
                    "all": _spec_block(dp),
                    "close_ge_0.5": _spec_block(dp[dp["tanimoto"] >= 0.5]),
                    "far_lt_0.5": _spec_block(dp[dp["tanimoto"] < 0.5]),
                }
        audit_out[pol] = pol_summary

    pd.DataFrame(missed_peak_rows).to_parquet(WORK / "missed_specific_peaks_5mDa.parquet", index=False)
    (WORK / "part1_audit.json").write_text(json.dumps(audit_out, indent=2) + "\n")
    log(f"wrote part1_audit.json and {len(missed_peak_rows):,} missed isomer-specific peaks (5 mDa / 15 ppm)")


# ---------------------------------------------------------------------------------------------- Part 2: decompose
def has_valid_m2_subformula(
    target_mz: float,
    parent_formula: dict[str, int],
    adduct: str,
    tol_da: float = TOL_DA_STRICT,
    tol_ppm: float = TOL_PPM,
) -> bool:
    """Return True if ANY parent-constrained M2 subformula ([F + carrier ± 0..2 H]) matches target_mz within tolerance."""
    tol = max(tol_da, tol_ppm * 1e-6 * target_mz)
    if adduct == "[M+H]+":
        # Even-electron [F+H]+, radical [F]+., or ±1-2 H radical shifts:
        # Neutral mass of F_with_H is target_mz + e - H (for [F+H]+), etc.
        # Equivalently: M_heavy + n_H * m_H - m_e == target_mz, where 0 <= n_H <= parent_H + 3 (carrier H + up to 2 H shift)
        target_neutral_with_h = target_mz + ELECTRON_MASS
        max_h = parent_formula.get("H", 0) + 3
        min_h = 0
    elif adduct == "[M-H]-":
        # [F-H]- or [F]-. or ±1-2 H radical shifts:
        # M_heavy + n_H * m_H + m_e == target_mz, where 0 <= n_H <= parent_H + 2
        target_neutral_with_h = target_mz - ELECTRON_MASS
        max_h = parent_formula.get("H", 0) + 2
        min_h = 0
    else:
        raise ValueError(f"unsupported adduct {adduct!r}")

    heavy_els = [(el, cnt, EXACT_MASS[el]) for el, cnt in parent_formula.items() if el != "H" and el in EXACT_MASS]
    if not heavy_els:
        return False
    # Sort heaviest first for fast branch-and-bound
    heavy_els.sort(key=lambda x: -x[2])
    m_h = EXACT_MASS["H"]
    n_el = len(heavy_els)
    suffix_max = [0.0] * (n_el + 1)
    for i in range(n_el - 1, -1, -1):
        suffix_max[i] = suffix_max[i + 1] + heavy_els[i][1] * heavy_els[i][2]
    max_h_mass = max_h * m_h

    def dfs(idx: int, cur_mass: float) -> bool:
        if cur_mass > target_neutral_with_h + tol:
            return False
        if cur_mass + suffix_max[idx] + max_h_mass < target_neutral_with_h - tol:
            return False
        if idx == n_el:
            rem = target_neutral_with_h - cur_mass
            nh = int(round(rem / m_h))
            if min_h <= nh <= max_h and abs(rem - nh * m_h) <= tol:
                return True
            return False
        _el, max_c, m_e = heavy_els[idx]
        hi_c = min(max_c, int((target_neutral_with_h + tol - cur_mass) // m_e))
        for c in range(hi_c, -1, -1):
            if dfs(idx + 1, cur_mass + c * m_e):
                return True
        return False

    return dfs(0, 0.0)


def _enumerate_component_masses_for_mol(
    smiles: str,
    adduct: str,
    losses: tuple[str, ...],
    max_broken_bonds: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate reachable fragment masses for one molecule under two grammars:
      1. k1_3_atom_removal: exhaustive k=0..3 breakpoint-atom removal, component size >= 2 heavy atoms
         (the EXACT structural grammar of GLACIER's breakpoints_to_patterns!).
      2. bond_cut_1_3_or_size1: exhaustive 1..3 covalent bond cuts (removing edges, NOT atoms, size >= 1),
         plus size==1 single-heavy-atom fragments!
    Returns sorted float64 arrays (masses_k1_3_atom, masses_bond_cut_1_3).
    """
    from rdkit import Chem
    from pipeline.glacier import _chem as common
    from pipeline.glacier.timstof import LOSSES

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.empty(0, np.float64), np.empty(0, np.float64)
    n = mol.GetNumAtoms()
    if n == 0:
        return np.empty(0, np.float64), np.empty(0, np.float64)

    # Atom properties
    atom_sym = [a.GetSymbol() for a in mol.GetAtoms()]
    atom_h = np.array([int(a.GetTotalNumHs()) for a in mol.GetAtoms()], dtype=np.int64)
    atom_mass = np.array([common.ELEMENT_TO_MASS.get(s, 0.0) + h * common.ELEMENT_TO_MASS["H"] for s, h in zip(atom_sym, atom_h)], dtype=np.float64)
    atom_c = np.array([1 if s == "C" else 0 for s in atom_sym], dtype=np.int64)
    atom_o = np.array([1 if s == "O" else 0 for s in atom_sym], dtype=np.int64)
    total_h = int(atom_h.sum())

    adj: list[list[int]] = [[] for _ in range(n)]
    edges: list[tuple[int, int]] = []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u].append(v)
        adj[v].append(u)
        edges.append((u, v))

    def _collect_comp_signatures_atom_removal() -> set[tuple[int, int, int, int]]:
        # signature: (mass_mDa_key -> exact mass via bitmask or (round_mass_1e5, fh, fc, fo))
        # Use bitmask of atoms to deduplicate components fast!
        seen_masks: set[int] = set()
        # k = 0
        if n >= 2:
            seen_masks.add((1 << n) - 1)
        # k = 1, 2, 3 (cap k=3 if n > 42 to stay <50ms/mol)
        max_k = 3 if n <= 42 else 2

        def _components_without(removed_mask: int) -> None:
            visited = removed_mask
            for start in range(n):
                bit = 1 << start
                if visited & bit:
                    continue
                comp = 0
                cnt = 0
                stack = [start]
                visited |= bit
                while stack:
                    u = stack.pop()
                    comp |= 1 << u
                    cnt += 1
                    for v in adj[u]:
                        vb = 1 << v
                        if not (visited & vb):
                            visited |= vb
                            stack.append(v)
                if cnt >= 2:
                    seen_masks.add(comp)

        for a in range(n):
            ma = 1 << a
            _components_without(ma)
            for b in range(a + 1, n):
                mab = ma | (1 << b)
                _components_without(mab)
                if max_k >= 3:
                    for c in range(b + 1, n):
                        _components_without(mab | (1 << c))
        return _masks_to_sigs(seen_masks)

    def _collect_comp_signatures_bond_cuts() -> set[tuple[float, int, int, int]]:
        # Exhaustive 1-bond, 2-bond, and 3-bond cuts (size >= 1)
        # Fast BFS/DFS on adjacency excluding cut edges
        seen_masks: set[int] = set()
        m_e = len(edges)
        # Also explicitly include all single-atom fragments
        for i in range(n):
            seen_masks.add(1 << i)
        if n >= 1:
            seen_masks.add((1 << n) - 1)

        # Precompute edge bitmasks per node for ultra-fast component traversal
        # For each cut set of 1..3 edges, we only need to find components of the graph minus those edges.
        # Optimization: cutting 1 bridge edge splits into 2 components; cutting 1 ring edge doesn't split.
        # Even simpler: n <= 45, m_e <= 50. For 1-bond and 2-bond cuts: <= 1,225; for 3-bond cuts:
        # restrict 3-bond cuts to ring edges or up to m_e <= 36 (<= 7,140), else 2-bond + ring 3-bond.
        adj_e: list[list[tuple[int, int]]] = [[] for _ in range(n)]
        for ei, (u, v) in enumerate(edges):
            adj_e[u].append((v, ei))
            adj_e[v].append((u, ei))

        def _comps_without_edges(cut1: int, cut2: int, cut3: int) -> None:
            visited = 0
            for start in range(n):
                bit = 1 << start
                if visited & bit:
                    continue
                comp = 0
                stack = [start]
                visited |= bit
                while stack:
                    u = stack.pop()
                    comp |= 1 << u
                    for v, ei in adj_e[u]:
                        if ei == cut1 or ei == cut2 or ei == cut3:
                            continue
                        vb = 1 << v
                        if not (visited & vb):
                            visited |= vb
                            stack.append(v)
                seen_masks.add(comp)

        for e1 in range(m_e):
            _comps_without_edges(e1, -1, -1)
            for e2 in range(e1 + 1, m_e):
                _comps_without_edges(e1, e2, -1)
                if m_e <= 36:
                    for e3 in range(e2 + 1, m_e):
                        _comps_without_edges(e1, e2, e3)
        if m_e > 36:
            # For large molecules (>36 bonds), include 3-bond cuts restricted to ring bonds + bonds adjacent to rings
            ring_edges = [ei for ei, b in enumerate(mol.GetBonds()) if b.IsInRing()]
            for i1 in range(len(ring_edges)):
                for i2 in range(i1 + 1, len(ring_edges)):
                    for i3 in range(i2 + 1, len(ring_edges)):
                        _comps_without_edges(ring_edges[i1], ring_edges[i2], ring_edges[i3])
        return _masks_to_sigs(seen_masks)

    def _masks_to_sigs(masks: set[int]) -> set[tuple[float, int, int, int]]:
        sigs: set[tuple[float, int, int, int]] = set()
        for mask in masks:
            mm = 0.0
            fh = 0
            fc = 0
            fo = 0
            x = mask
            while x:
                lsb = x & -x
                idx = lsb.bit_length() - 1
                mm += atom_mass[idx]
                fh += int(atom_h[idx])
                fc += int(atom_c[idx])
                fo += int(atom_o[idx])
                x ^= lsb
            sigs.add((round(mm, 6), fh, fc, fo))
        return sigs

    def _sigs_to_masses(sigs: set[tuple[float, int, int, int]]) -> np.ndarray:
        if adduct == "[M+H]+":
            base_shifts = (common.ion2mass["[M+H]+"], common.ion2mass["[M+H]+"] - common.ELEMENT_TO_MASS["H"])
            extra_h = 0
        else:
            base_shifts = (common.ion2mass["[M-H]-"], common.ion2mass["[M-H]-"] + common.ELEMENT_TO_MASS["H"])
            extra_h = 1
        m_h = common.ELEMENT_TO_MASS["H"]
        loss_specs = [(LOSSES[name][0], LOSSES[name][1], LOSSES[name][2], LOSSES[name][3]) for name in losses]
        out: list[float] = []
        for net_m, fh, fc, fo in sigs:
            max_rem = min(fh, max_broken_bonds)
            max_add = min(total_h - fh, max_broken_bonds)
            for dh in range(-max_rem, max_add + 1):
                h_after = fh + dh
                bm = net_m + dh * m_h
                # Mode 0: [F+H]+ or [F-H]-
                if h_after >= extra_h:
                    m0 = bm + base_shifts[0]
                    if m0 > 1.0:
                        out.append(m0)
                # Mode 1: radical [F]+. or [F]-.
                m1 = bm + base_shifts[1]
                if m1 > 1.0:
                    out.append(m1)
                # Neutral losses
                for lm, min_c, min_h, min_o in loss_specs:
                    if fc >= min_c and fo >= min_o and h_after >= (min_h + extra_h):
                        ml = bm + base_shifts[0] - lm
                        if ml > 1.0:
                            out.append(ml)
        if not out:
            return np.empty(0, np.float64)
        arr = np.unique(np.round(np.asarray(out, np.float64), 6))
        return arr

    sigs_atom = _collect_comp_signatures_atom_removal()
    sigs_bond = _collect_comp_signatures_bond_cuts()
    return _sigs_to_masses(sigs_atom), _sigs_to_masses(sigs_bond)


def _decompose_worker(task: tuple[str, str, tuple[str, ...], list[tuple[int, float, dict[str, int]]]]) -> list[tuple[int, str]]:
    smiles, adduct, losses, peaks = task
    masses_atom, masses_bond = _enumerate_component_masses_for_mol(smiles, adduct, losses)
    res: list[tuple[int, str]] = []
    for row_idx, pmz, pform in peaks:
        tol = max(TOL_DA_STRICT, TOL_PPM * 1e-6 * pmz)
        # Check (b1) k<=3 atom removal
        hit_atom = False
        if len(masses_atom):
            pos = int(np.searchsorted(masses_atom, pmz))
            if (pos < len(masses_atom) and abs(masses_atom[pos] - pmz) <= tol) or (
                pos > 0 and abs(masses_atom[pos - 1] - pmz) <= tol
            ):
                hit_atom = True
        if hit_atom:
            res.append((row_idx, "proposer_recall_gap_k1_3"))
            continue
        # Check (b2) 1..3 bond cuts or size==1 fragment
        hit_bond = False
        if len(masses_bond):
            pos = int(np.searchsorted(masses_bond, pmz))
            if (pos < len(masses_bond) and abs(masses_bond[pos] - pmz) <= tol) or (
                pos > 0 and abs(masses_bond[pos - 1] - pmz) <= tol
            ):
                hit_bond = True
        if hit_bond:
            res.append((row_idx, "grammar_cap_bond_cut_or_depth"))
            continue
        # Check (a) vs (c) via parent-constrained M2 subformula
        if has_valid_m2_subformula(pmz, pform, adduct, tol_da=TOL_DA_STRICT, tol_ppm=TOL_PPM):
            res.append((row_idx, "missing_rearrangement_or_multibond"))
        else:
            res.append((row_idx, "subformula_impossible"))
    return res


def cmd_decompose(args) -> None:
    import torch

    df = pd.read_parquet(WORK / "missed_specific_peaks_5mDa.parquet")
    if len(df) == 0:
        log("decompose: 0 missed peaks")
        return
    # Read exact losses per checkpoint
    losses_by_pol: dict[str, tuple[str, ...]] = {}
    for pol, cfg in POLARITIES.items():
        ck = torch.load(cfg["checkpoint"], map_location="cpu", weights_only=True)
        losses_by_pol[pol] = tuple(ck.get("losses", ()))

    # Group missed peaks by (polarity, smiles)
    tasks = []
    for (pol, smi), g in df.groupby(["polarity", "smiles"], sort=False):
        adduct = POLARITIES[pol]["adduct"]
        pform = parse_formula(str(g["formula"].iloc[0]))
        peaks = [(int(idx), float(pmz), pform) for idx, pmz in zip(g.index, g["peak_mz"])]
        tasks.append((smi, adduct, losses_by_pol[pol], peaks))

    log(f"decompose: {len(df):,} missed peaks across {len(tasks):,} unique (polarity, smiles), {args.procs} procs")
    t0 = time.time()
    cats = [""] * len(df)
    with mp.get_context("spawn").Pool(args.procs, initializer=mp_worker_initializer) as pool:
        for k, res in enumerate(pool.imap_unordered(_decompose_worker, tasks), 1):
            for idx, cat in res:
                cats[idx] = cat
            if k % 200 == 0 or k == len(tasks):
                log(f"  decompose {k}/{len(tasks)} mols ({time.time() - t0:.1f} s)")

    df["category"] = cats
    df.to_parquet(WORK / "missed_specific_peaks_decomposed.parquet", index=False)

    order_cats = (
        "subformula_impossible",
        "proposer_recall_gap_k1_3",
        "grammar_cap_bond_cut_or_depth",
        "missing_rearrangement_or_multibond",
    )
    summary: dict[str, Any] = {}
    for pol in ("pos", "neg"):
        summary[pol] = {}
        for pop_name in ("library", "evaluation", "combined"):
            if pop_name == "combined":
                sub = df[df["polarity"] == pol]
            else:
                sub = df[(df["polarity"] == pol) & (df["population"] == pop_name)]
            if len(sub) == 0:
                summary[pol][pop_name] = {"n_peaks": 0}
                continue
            tot_w = float(sub["peak_share"].sum())
            tot_n = int(len(sub))
            by_cat = {}
            for c in order_cats:
                m = sub["category"] == c
                by_cat[c] = {
                    "intensity_share_of_missed": round(float(sub.loc[m, "peak_share"].sum() / tot_w), 4) if tot_w > 0 else 0.0,
                    "peak_share_of_missed": round(float(m.sum() / tot_n), 4),
                    "n_peaks": int(m.sum()),
                }
            summary[pol][pop_name] = {
                "n_peaks": tot_n,
                "n_unique_smiles": int(sub["smiles"].nunique()),
                "total_missed_intensity_weight": round(tot_w, 4),
                "breakdown": by_cat,
                "total_enumerator_cap_share_intensity": round(
                    by_cat["proposer_recall_gap_k1_3"]["intensity_share_of_missed"]
                    + by_cat["grammar_cap_bond_cut_or_depth"]["intensity_share_of_missed"],
                    4,
                ),
            }
    (WORK / "part2_decompose.json").write_text(json.dumps(summary, indent=2) + "\n")
    log("wrote part2_decompose.json")


# ---------------------------------------------------------------------------------------------- Part 3: root_token hook
def _hook_batch_worker(task: tuple[str, list[tuple[str, str, float]]]) -> list[dict[str, Any]]:
    """Run GLACIER v2 forward pass with internal hooks on a chunk of (smiles, instrument, energy) items."""
    import torch
    import torch.nn.functional as F
    from rdkit import Chem
    from pipeline.glacier import _chem as common
    from pipeline.glacier import _nn as nn_utils
    from pipeline.glacier.timstof import (
        apply_nonneg_gate,
        features_of,
        load_checkpoint,
        normalize_glacier_adduct,
        prepare,
        simulable_smiles,
    )

    pol, items = task
    torch.set_num_threads(1)
    cfg = POLARITIES[pol]
    if pol not in _NETS:
        _NETS[pol] = load_checkpoint(cfg["checkpoint"], threads=1, device="cpu")
    net = _NETS[pol]
    adduct = normalize_glacier_adduct(cfg["adduct"])

    out_records: list[dict[str, Any]] = []
    for smiles, inst, energy in items:
        canon = simulable_smiles(smiles, adduct=adduct)
        if canon is None:
            continue
        canon_mol = Chem.MolFromSmiles(canon)
        if canon_mol is None:
            continue
        try:
            feat = features_of(canon)
        except Exception:
            continue
        batch = prepare(
            [feat],
            energies=[float(energy)],
            adducts=[adduct],
            instruments=[inst],
            inten_instruments=net.inten_instruments,
        )
        with torch.no_grad():
            prop = net.proposals(batch)
            if net.own_encoder:
                root_tokens, nodes = net._embed(batch, net.inten_root_module, append_is_timstof=True)
            else:
                root_tokens, nodes = prop["root_tokens"], prop["nodes"]

            frag_targs = prop["fragments"]
            num_frag_targs = prop["counts"]
            n_frags = int(num_frag_targs[0].item())
            if n_frags == 0:
                continue

            # Reproduce _inten_forward up to token_mapper, MembershipIntenDecoder (with attention weights!), and inten_encoder
            atom_form_vecs_padded = nn_utils.pad_packed_tensor(batch["atom_form_vecs"], batch["num_atoms"], 0)
            frag_targs_padded = nn_utils.pad_packed_tensor(frag_targs, num_frag_targs, True)
            expanded_atom_form_vecs = torch.repeat_interleave(atom_form_vecs_padded, num_frag_targs, dim=0)
            frag_mask_padded = nn_utils.pad_packed_tensor(frag_targs.float(), num_frag_targs, 0)
            adj_matrices = batch["adj_matrices"]
            node_degrees = adj_matrices.sum(dim=-1)
            adj_times_mask = torch.einsum("bij,bkj->bki", adj_matrices, frag_mask_padded)
            num_broken_padded = (frag_mask_padded * node_degrees.unsqueeze(1)).sum(dim=-1) - (
                frag_mask_padded * adj_times_mask
            ).sum(dim=-1)
            fragment_form_vecs_flat = torch.sum(expanded_atom_form_vecs * frag_targs.unsqueeze(-1).float(), dim=1)
            fragment_form_vecs = nn_utils.pad_packed_tensor(fragment_form_vecs_flat, num_frag_targs, 0)
            diffs = batch["root_form_vecs"][:, None, :] - fragment_form_vecs
            broken = F.one_hot(
                torch.clamp(num_broken_padded, min=0, max=net.max_broken_bonds).long(),
                num_classes=net.max_broken_bonds + 1,
            ).float()

            token_list = [
                root_tokens.expand(1, n_frags, net.hidden_size),
                net.embedder(fragment_form_vecs),
                net.embedder(diffs),
                broken,
            ]
            if net.embed_collision:
                token_list.append(net._collision_embedding(batch["collision_engs"])[:, None, :].expand(1, n_frags, -1))
            if net.inten_broken_bond_feats:
                bond_feats = batch["graphormer"]["attn_edge_type"]
                deg_f = bond_feats.sum(dim=2)
                term_deg_f = torch.einsum("bki,bif->bkf", frag_mask_padded, deg_f)
                quad_cols = [
                    (frag_mask_padded * torch.einsum("bij,bkj->bki", bond_feats[..., f_i], frag_mask_padded)).sum(dim=-1)
                    for f_i in range(bond_feats.shape[-1])
                ]
                broken_bond_vec = term_deg_f - torch.stack(quad_cols, dim=-1)
                token_list.append(net.embedder(broken_bond_vec))
            if net.inten_instruments:
                inst_oh = F.one_hot(batch["inten_instruments"].long(), num_classes=len(net.inten_instruments)).float()
                token_list.append(inst_oh[:, None, :].expand(1, n_frags, -1))

            token_in = net.token_mapper(torch.cat(token_list, dim=-1))  # [1, F, H]
            frag_mask = torch.zeros((1, n_frags), dtype=torch.bool)
            memory = torch.cat([root_tokens, nodes], dim=1)
            n_nodes = nodes.shape[1]
            atom_pad = torch.arange(n_nodes).unsqueeze(0) >= batch["num_atoms"].unsqueeze(1)
            in_frag = frag_targs_padded.bool()
            membership = torch.where(in_frag, 0, 1)
            out_frag_neighbors = node_degrees.unsqueeze(1) - adj_times_mask
            membership = torch.where(in_frag & (out_frag_neighbors > 1e-6), 3, membership)
            membership = torch.where(~in_frag & (adj_times_mask > 1e-6), 4, membership)
            membership = torch.cat([torch.full((1, n_frags, 1), 2, dtype=membership.dtype), membership], dim=2)
            atom_pad = torch.cat([torch.zeros((1, 1), dtype=atom_pad.dtype), atom_pad], dim=1)

            # Run MembershipIntenDecoder layer by layer to capture attention weights by group!
            x = token_in
            group_embed = net.inten_group_embed.weight
            G = group_embed.shape[0]
            N_mem = memory.shape[1]
            attn_mass_layers = []
            for layer in net.inten_decoder.layers:
                nh, hd = layer.nhead, layer.head_dim
                if layer.self_attn_mode == "none":
                    y = layer.norm_in(x)
                else:
                    sa = layer.self_transform(x) if layer.self_attn_mode == "diagonal" else layer.self_attn(x, x, x, key_padding_mask=frag_mask, need_weights=False)[0]
                    y = layer.norm1(x + sa)
                q = layer.q_proj(y).view(1, n_frags, nh, hd).transpose(1, 2)
                k_base = layer.k_proj(memory).view(1, N_mem, nh, hd).transpose(1, 2)
                v_base = layer.v_proj(memory).view(1, N_mem, nh, hd).transpose(1, 2)
                k_tag = F.linear(group_embed, layer.k_proj.weight).view(G, nh, hd)
                v_tag = F.linear(group_embed, layer.v_proj.weight).view(G, nh, hd)
                base = torch.matmul(q, k_base.transpose(-2, -1))
                q_kt = torch.matmul(q, k_tag.permute(1, 2, 0))
                idx_exp = membership.unsqueeze(1).expand(1, nh, n_frags, N_mem)
                tag_logit = torch.gather(q_kt, dim=-1, index=idx_exp)
                logits = (base + tag_logit) * layer.scale
                logits = logits.masked_fill(atom_pad[:, None, None, :], float("-inf"))
                attn = torch.softmax(logits, dim=-1)  # [1, nh, F, N_mem]
                attn_g = torch.zeros((1, nh, n_frags, G), dtype=attn.dtype)
                attn_g.scatter_add_(-1, idx_exp, attn)
                # Mean over heads & fragments -> [G]
                attn_mass_layers.append(attn_g.mean(dim=(0, 1, 2)).cpu().numpy().tolist())
                ctx = torch.matmul(attn, v_base) + torch.matmul(attn_g, v_tag.transpose(0, 1))
                ctx = layer.out_proj(ctx.transpose(1, 2).reshape(1, n_frags, net.hidden_size))
                y = layer.norm2(y + ctx)
                ff = layer.linear2(layer.activation(layer.linear1(y)))
                x = layer.norm3(y + ff)
            post_decoder = x  # [1, F, H]
            hidden = net.inten_encoder(post_decoder, src_key_padding_mask=frag_mask) if net.inten_encoder_layers > 0 else post_decoder

            # Predicted intensities per fragment
            fragment_mass, valid_pos = net._compute_masses_and_valid(
                frag_targs,
                num_frag_targs,
                fragment_form_vecs,
                frag_mask,
                batch["atom_hs"],
                batch["total_hs"],
                batch["adduct_mass_shifts"],
                batch["masses"],
                net.losses,
                adducts=batch.get("adducts"),
                include_adduct_ions=net.adduct_ion_channels,
                include_cl_fragment=net.cl_fragment_channel,
                include_pos_adducts=net.pos_adduct_channels,
                root_form_vecs=batch["root_form_vecs"],
            )
            inten_parts = [net.inten_activation(net.output_map(hidden))]
            if net.losses:
                ext_logits = net.output_map_ext(hidden).view(1, n_frags, len(net.losses), net.output_size)
                gate = apply_nonneg_gate(net.output_ext_gate, net.gate_type).view(1, 1, len(net.losses), 1)
                inten_parts.append((net.inten_activation(ext_logits) * gate).reshape(1, n_frags, -1))
            inten_all = torch.cat(inten_parts, dim=-1) if len(inten_parts) > 1 else inten_parts[0]
            valid_flat = valid_pos.reshape(1, n_frags, -1)
            inten_all = inten_all.float().masked_fill(~valid_flat, 0.0)
            frag_max_inten = inten_all[0].max(dim=-1).values.cpu().numpy()
            base_peak = float(frag_max_inten.max()) if len(frag_max_inten) else 1.0
            if base_peak <= 0:
                base_peak = 1.0
            frag_rel_inten = frag_max_inten / base_peak

            # Extract canonical subgraph SMILES and heavy-atom formula key for each fragment
            # canon_mol matches the exact atom order used by features_of(canon)
            frag_masks_np = frag_targs.cpu().numpy()
            form_vecs_np = fragment_form_vecs[0].cpu().numpy().astype(np.int64)
            frag_keys = []
            frag_sub_smis = []
            for fi in range(n_frags):
                atom_idxs = [int(a) for a in np.where(frag_masks_np[fi])[0] if a < canon_mol.GetNumAtoms()]
                fk = tuple(int(v) for v in form_vecs_np[fi].tolist())
                frag_keys.append(fk)
                try:
                    sub_smi = Chem.MolFragmentToSmiles(canon_mol, atomsToUse=atom_idxs, canonical=True) if atom_idxs else ""
                except Exception:
                    sub_smi = ""
                frag_sub_smis.append(sub_smi)

            out_records.append(
                {
                    "key": (smiles, inst, float(energy)),
                    "root_token": root_tokens[0, 0].cpu().numpy().astype(np.float32),
                    "token_in": token_in[0].cpu().numpy().astype(np.float32),
                    "post_decoder": post_decoder[0].cpu().numpy().astype(np.float32),
                    "hidden": hidden[0].cpu().numpy().astype(np.float32),
                    "frag_keys": frag_keys,
                    "frag_sub_smis": frag_sub_smis,
                    "frag_rel_inten": frag_rel_inten.astype(np.float32),
                    "attn_mass_layers": attn_mass_layers,  # [n_layers, 5]: 0=in_frag, 1=comp, 2=root, 3=b_in, 4=b_out
                }
            )
    return out_records


def _cos(u: np.ndarray, v: np.ndarray) -> float:
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu == 0.0 or nv == 0.0:
        return float("nan")
    return float(np.dot(u, v) / (nu * nv))


def cmd_hook(args) -> None:
    """Hook s3_arm3_v2.pt and s3_neg_v2.pt on up to 200 close-isomer pairs per polarity."""
    n_pairs_target = int(args.hook_pairs)
    hook_summary: dict[str, Any] = {}

    for pol in ("pos", "neg"):
        # Gather close-isomer pairs (Tanimoto >= 0.5) stratified across evaluation + library
        cand_pairs = []
        for pop_name in ("evaluation", "library"):
            p_path = WORK / f"{pol}_{pop_name}_pairs.parquet"
            s_path = WORK / f"{pol}_{pop_name}_spectra.parquet"
            if not p_path.is_file() or not s_path.is_file():
                continue
            pairs = pd.read_parquet(p_path)
            pairs = pairs[pairs["tanimoto"] >= 0.5].drop_duplicates(["key_a", "key_b"]).copy()
            if len(pairs) == 0:
                continue
            spec = pd.read_parquet(s_path).set_index("sid")
            pairs["population"] = pop_name
            pairs["smi_a"] = spec.loc[pairs["a"], "smiles"].to_numpy()
            pairs["smi_b"] = spec.loc[pairs["b"], "smiles"].to_numpy()
            pairs["inst"] = spec.loc[pairs["a"], "instrument"].to_numpy()
            pairs["en_raw"] = spec.loc[pairs["a"], "energy"].to_numpy()
            cand_pairs.append(pairs)
        if not cand_pairs:
            hook_summary[pol] = {"n_pairs": 0}
            continue
        all_close = pd.concat(cand_pairs, ignore_index=True)
        # Sample up to n_pairs_target pairs (prioritizing 50/50 eval & library when both exist)
        rng = np.random.default_rng(SEED)
        eval_p = all_close[all_close["population"] == "evaluation"]
        lib_p = all_close[all_close["population"] == "library"]
        n_eval = min(len(eval_p), n_pairs_target // 2)
        n_lib = min(len(lib_p), n_pairs_target - n_eval)
        if n_eval + n_lib < n_pairs_target:
            n_eval = min(len(eval_p), n_pairs_target - n_lib)
        chosen_parts = []
        if n_eval > 0:
            chosen_parts.append(eval_p.sample(n_eval, random_state=SEED))
        if n_lib > 0:
            chosen_parts.append(lib_p.sample(n_lib, random_state=SEED))
        chosen = pd.concat(chosen_parts, ignore_index=True)

        # Pick one representative collision energy per pair (first energy in plan_of, e.g., 35 or 40 eV)
        chosen["hook_energy"] = [
            float(plan_of(pol, pop, en)[0][0]) for pop, en in zip(chosen["population"], chosen["en_raw"])
        ]
        uniq_items = sorted(
            set(zip(chosen["smi_a"], chosen["inst"], chosen["hook_energy"]))
            | set(zip(chosen["smi_b"], chosen["inst"], chosen["hook_energy"]))
        )
        log(f"[hook {pol}] {len(chosen)} close-isomer pairs ({len(uniq_items)} unique mol-conds), {args.procs} procs")

        # Split into chunks for multiprocessing
        chunk_sz = max(1, (len(uniq_items) + args.procs * 2 - 1) // (args.procs * 2))
        tasks = [(pol, uniq_items[i : i + chunk_sz]) for i in range(0, len(uniq_items), chunk_sz)]
        rec_map: dict[tuple[str, str, float], dict[str, Any]] = {}
        t0 = time.time()
        with mp.get_context("spawn").Pool(args.procs, initializer=mp_worker_initializer) as pool:
            for recs in pool.imap_unordered(_hook_batch_worker, tasks):
                for r in recs:
                    rec_map[r["key"]] = r
        log(f"[hook {pol}] extracted internal states for {len(rec_map)}/{len(uniq_items)} mol-conds in {time.time() - t0:.1f} s")

        # Aggregate attention mass across molecules
        attn_layers = np.array([r["attn_mass_layers"] for r in rec_map.values()], dtype=np.float64)  # [M, L, 5]
        attn_mean = attn_layers.mean(axis=0)  # [L, 5]
        attn_summary = {}
        for li in range(attn_mean.shape[0]):
            g = attn_mean[li]
            attn_summary[f"layer_{li}"] = {
                "in_frag_interior": round(float(g[0]), 4),
                "complement_interior": round(float(g[1]), 4),
                "root_token": round(float(g[2]), 4),
                "boundary_in": round(float(g[3]), 4),
                "boundary_out": round(float(g[4]), 4),
                "total_in_frag": round(float(g[0] + g[3]), 4),
                "total_complement": round(float(g[1] + g[4]), 4),
            }

        # Compare same-formula fragments across each close-isomer pair
        root_cos_list: list[float] = []
        same_sub_rows: list[dict[str, float]] = []
        diff_sub_rows: list[dict[str, float]] = []
        diff_sub_active_rows: list[dict[str, float]] = []  # where at least one isomer predicts >= FLOOR
        n_pairs_used = 0

        for _, prow in chosen.iterrows():
            ka = (prow["smi_a"], prow["inst"], float(prow["hook_energy"]))
            kb = (prow["smi_b"], prow["inst"], float(prow["hook_energy"]))
            ra, rb = rec_map.get(ka), rec_map.get(kb)
            if ra is None or rb is None:
                continue
            n_pairs_used += 1
            rc = _cos(ra["root_token"], rb["root_token"])
            root_cos_list.append(rc)

            # Group fragments by heavy-atom formula key
            by_f_a: dict[tuple, list[int]] = defaultdict(list)
            for idx_a, fk in enumerate(ra["frag_keys"]):
                by_f_a[fk].append(idx_a)
            by_f_b: dict[tuple, list[int]] = defaultdict(list)
            for idx_b, fk in enumerate(rb["frag_keys"]):
                by_f_b[fk].append(idx_b)

            shared_forms = set(by_f_a.keys()) & set(by_f_b.keys())
            for fk in shared_forms:
                # Cap per-formula cartesian product to top-3 brightest fragments per side to avoid combinatorial skew
                ia_list = sorted(by_f_a[fk], key=lambda i: -ra["frag_rel_inten"][i])[:3]
                ib_list = sorted(by_f_b[fk], key=lambda i: -rb["frag_rel_inten"][i])[:3]
                for ia in ia_list:
                    for ib in ib_list:
                        sa_sub = ra["frag_sub_smis"][ia]
                        sb_sub = rb["frag_sub_smis"][ib]
                        is_same_sub = bool(sa_sub and sb_sub and sa_sub == sb_sub)
                        c_in = _cos(ra["token_in"][ia], rb["token_in"][ib])
                        c_dec = _cos(ra["post_decoder"][ia], rb["post_decoder"][ib])
                        c_hid = _cos(ra["hidden"][ia], rb["hidden"][ib])
                        inten_a = float(ra["frag_rel_inten"][ia])
                        inten_b = float(rb["frag_rel_inten"][ib])
                        d_inten = abs(inten_a - inten_b)
                        both_pred = float((inten_a >= FLOOR) and (inten_b >= FLOOR))
                        rec = {
                            "root_cos": rc,
                            "token_in_cos": c_in,
                            "post_decoder_cos": c_dec,
                            "hidden_cos": c_hid,
                            "abs_inten_diff": d_inten,
                            "both_pred_ge_floor": both_pred,
                            "max_inten": max(inten_a, inten_b),
                        }
                        if is_same_sub:
                            same_sub_rows.append(rec)
                        else:
                            diff_sub_rows.append(rec)
                            if max(inten_a, inten_b) >= FLOOR:
                                diff_sub_active_rows.append(rec)

        def _agg_frag_rows(rlist: list[dict[str, float]]) -> dict[str, Any]:
            if not rlist:
                return {"n_fragment_pairs": 0}
            df_r = pd.DataFrame(rlist)
            return {
                "n_fragment_pairs": int(len(df_r)),
                "root_token_cos": stats(df_r["root_cos"]),
                "token_in_cos": stats(df_r["token_in_cos"]),
                "post_decoder_cos": stats(df_r["post_decoder_cos"]),
                "hidden_cos": stats(df_r["hidden_cos"]),
                "abs_inten_diff": stats(df_r["abs_inten_diff"]),
                "share_hidden_cos_ge_0.90": round(float((df_r["hidden_cos"] >= 0.90).mean()), 4),
                "share_hidden_cos_ge_0.95": round(float((df_r["hidden_cos"] >= 0.95).mean()), 4),
                "share_post_decoder_cos_ge_0.90": round(float((df_r["post_decoder_cos"] >= 0.90).mean()), 4),
                "share_both_pred_ge_floor": round(float(df_r["both_pred_ge_floor"].mean()), 4),
            }

        hook_summary[pol] = {
            "adduct": POLARITIES[pol]["adduct"],
            "n_close_isomer_pairs_evaluated": n_pairs_used,
            "n_eval_pairs": int((chosen["population"] == "evaluation").sum()),
            "n_library_pairs": int((chosen["population"] == "library").sum()),
            "root_token_cosine": stats(root_cos_list),
            "membership_decoder_attention_mass": attn_summary,
            "same_formula_same_subgraph": _agg_frag_rows(same_sub_rows),
            "same_formula_different_subgraph": _agg_frag_rows(diff_sub_rows),
            "same_formula_different_subgraph_active_ge_floor": _agg_frag_rows(diff_sub_active_rows),
        }

    (WORK / "part3_hook.json").write_text(json.dumps(hook_summary, indent=2) + "\n")
    log("wrote part3_hook.json")


# ---------------------------------------------------------------------------------------------- Part 4: gate
def cmd_gate(args) -> None:
    p1 = json.loads((WORK / "part1_audit.json").read_text())
    p2 = json.loads((WORK / "part2_decompose.json").read_text())
    p3 = json.loads((WORK / "part3_hook.json").read_text())

    # Synthesize per-polarity headroom & quantitative go/no-go decision
    per_pol: dict[str, Any] = {}
    for pol in ("pos", "neg"):
        # Prefer evaluation if >= 20 close pairs, else report both evaluation and library
        sp_eval = p1[pol]["specific_peaks"]["tol_5mDa_15ppm"].get("evaluation", {}).get("close_ge_0.5", {})
        sp_lib = p1[pol]["specific_peaks"]["tol_5mDa_15ppm"].get("library", {}).get("close_ge_0.5", {})
        primary_pop = "evaluation" if sp_eval.get("comparisons", 0) >= 20 else "library"
        sp_pri = sp_eval if primary_pop == "evaluation" else sp_lib
        iw = sp_pri.get("specific", {}).get("intensity_weighted", {})
        not_prop = float(iw.get("not_proposed", 0.0))
        under_fl = float(iw.get("under_floor", 0.0))
        both_pred = float(iw.get("predicted_also_by_isomer", 0.0))
        only_own = float(iw.get("predicted_only_by_own", 0.0))

        dec_pri = p2[pol].get(primary_pop, {})
        dec_bd = dec_pri.get("breakdown", {})
        noise_frac = float(dec_bd.get("subformula_impossible", {}).get("intensity_share_of_missed", 0.0))
        k13_frac = float(dec_bd.get("proposer_recall_gap_k1_3", {}).get("intensity_share_of_missed", 0.0))
        bond_frac = float(dec_bd.get("grammar_cap_bond_cut_or_depth", {}).get("intensity_share_of_missed", 0.0))
        rearr_frac = float(dec_bd.get("missing_rearrangement_or_multibond", {}).get("intensity_share_of_missed", 0.0))

        # Absolute shares of total isomer-specific intensity
        abs_noise = round(not_prop * noise_frac, 4)
        abs_k13 = round(not_prop * k13_frac, 4)
        abs_bond = round(not_prop * bond_frac, 4)
        abs_rearr = round(not_prop * rearr_frac, 4)
        abs_enum_recoverable = round(abs_k13 + abs_bond, 4)

        hk = p3.get(pol, {})
        diff_sub = hk.get("same_formula_different_subgraph", {})
        diff_sub_act = hk.get("same_formula_different_subgraph_active_ge_floor", {})
        med_tok_in = diff_sub.get("token_in_cos", {}).get("median", None)
        med_post_dec = diff_sub.get("post_decoder_cos", {}).get("median", None)
        med_hid = diff_sub.get("hidden_cos", {}).get("median", None)
        share_ge90 = diff_sub.get("share_hidden_cos_ge_0.90", None)
        l0_root = hk.get("membership_decoder_attention_mass", {}).get("layer_0", {}).get("root_token", None)

        per_pol[pol] = {
            "adduct": POLARITIES[pol]["adduct"],
            "primary_population": primary_pop,
            "specific_intensity_buckets_5mDa": {
                "not_proposed": round(not_prop, 4),
                "under_floor": round(under_fl, 4),
                "predicted_also_by_isomer": round(both_pred, 4),
                "predicted_only_by_own": round(only_own, 4),
            },
            "not_proposed_absolute_decomposition": {
                "subformula_impossible_noise": abs_noise,
                "proposer_recall_gap_k1_3": abs_k13,
                "grammar_cap_bond_cut_or_depth": abs_bond,
                "missing_rearrangement_or_multibond": abs_rearr,
                "enumerator_recoverable_subtotal": abs_enum_recoverable,
            },
            "intensity_stage_ceiling_with_fixed_proposer": round(under_fl + both_pred, 4),
            "root_token_collision_hook": {
                "n_pairs": hk.get("n_close_isomer_pairs_evaluated", 0),
                "diff_subgraph_token_in_cos_median": med_tok_in,
                "diff_subgraph_post_decoder_cos_median": med_post_dec,
                "diff_subgraph_hidden_cos_median": med_hid,
                "diff_subgraph_share_hidden_cos_ge_0.90": share_ge90,
                "diff_subgraph_active_hidden_cos_median": diff_sub_act.get("hidden_cos", {}).get("median", None),
                "layer0_root_token_attn_mass": l0_root,
            },
        }

    # Quantitative decision rule:
    # - Enumerator expansion / proposer unfreezing is REQUIRED if enumerator_recoverable_subtotal >= 0.10
    #   on either polarity OR missing_rearrangement + enumerator_recoverable >= 0.15.
    # - Part 2 (fragment-subgraph attention / root_token de-pooling) is REQUIRED if
    #   intensity_stage_ceiling >= 0.35 AND diff_subgraph_hidden_cos_median >= 0.80.
    need_enum = any(
        per_pol[p]["not_proposed_absolute_decomposition"]["enumerator_recoverable_subtotal"] >= 0.10
        for p in ("pos", "neg")
    )
    need_part2 = any(
        per_pol[p]["intensity_stage_ceiling_with_fixed_proposer"] >= 0.35
        and (per_pol[p]["root_token_collision_hook"]["diff_subgraph_hidden_cos_median"] or 0.0) >= 0.80
        for p in ("pos", "neg")
    )
    if need_enum and need_part2:
        recommendation = "PROPOSER_OR_DAG_EXPANSION_PLUS_PART2"
    elif need_part2:
        recommendation = "PART2_FRAGMENT_SUBGRAPH_ATTENTION_ALONE"
    elif need_enum:
        recommendation = "PROPOSER_OR_DAG_EXPANSION_ALONE"
    else:
        recommendation = "NO_GO_NEITHER_BOTTLENECK_DOMINANT"

    gate = {
        "schema_version": "glacier_v3_gate/v1",
        "experiment": "PG-04",
        "branch": "exp-pg04-glacier-enum-vs-pool",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "recommendation": recommendation,
        "need_enumerator_or_proposer_upgrade": need_enum,
        "need_part2_subgraph_attention_upgrade": need_part2,
        "decision_thresholds": {
            "enumerator_recoverable_subtotal_min": 0.10,
            "intensity_stage_ceiling_min": 0.35,
            "diff_subgraph_hidden_cos_median_min": 0.80,
        },
        "per_polarity": per_pol,
    }
    report = {
        "gate": gate,
        "part1_close_isomer_audit": p1,
        "part2_zero_mass_decomposition": p2,
        "part3_root_token_collision_hook": p3,
    }
    (RESULTS / "glacier_v3_gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    (RESULTS / "audit_report.json").write_text(json.dumps(report, indent=2) + "\n")
    log(f"wrote glacier_v3_gate.json (recommendation={recommendation}) and audit_report.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pairs", "simulate", "audit", "decompose", "hook", "gate", "all"):
        p = sub.add_parser(name)
        p.add_argument("--procs", type=int, default=5)
        p.add_argument("--chunk", type=int, default=64)
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--hook-pairs", type=int, default=200)
    args = ap.parse_args()
    if args.cmd in ("pairs", "all"):
        cmd_pairs(args)
    if args.cmd in ("simulate", "all"):
        cmd_simulate(args)
    if args.cmd in ("audit", "all"):
        cmd_audit(args)
    if args.cmd in ("decompose", "all"):
        cmd_decompose(args)
    if args.cmd in ("hook", "all"):
        cmd_hook(args)
    if args.cmd in ("gate", "all"):
        cmd_gate(args)


if __name__ == "__main__":
    main()
