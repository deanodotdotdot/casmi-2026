"""fragbde stage 1 (results/rankers/fragbde/README.md, "Pre-registration"): does weighting frag2's fragments by bond
energy separate the answer from its same-formula rivals better than frag2's own columns?

On tier 2's class-2 lists (build/merge/rerank_t2.parquet: every molecule, S4's first 100) each candidate gets frag2's
explained, weighted, disc and llr (predict/scorers/frag2.py, unchanged) and fragbde's columns (predict/scorers/fragbde.py)
from the same spectra, computed in the SMILES' sorted order as the scorers serve them. The measure is
rankers/frag2/explore.py's auc_within (the chance the answer beats a random same-formula rival, ties and NaN half),
taken per molecule so that the paired difference can be bootstrapped over molecules (2,000 resamples, seed 0). The
reading is repeated with each molecule's spectra restricted to one adduct family (protonated [M+H]+; sodiated or
potassiated [M+Na]+, [M+K]+; negative: every negative-mode adduct) on the molecules with such a spectrum.

Every fragbde structure's fragment masses and kinds are checked against frag2.structure's (they must be identical).

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/fragbde/stage1.py \
      --out results/rankers/fragbde/stage1.json

--energies FILE replaces the energy table with a fitted one per fold (the pre-registered fallback; rankers/fragbde/fit.py).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FAMILIES = ("all", "protonated", "metal", "negative")
F2_COLS = ("frag2_explained", "frag2_weighted", "frag2_disc", "frag2_llr")
B_COLS = ("fragbde_explained", "fragbde_weighted", "fragbde_disc", "fragbde_llr", "fragbde_min_e", "fragbde_weak3",
          "fragbde_weighted_sum")
PAIRS = (("fragbde_weighted", "frag2_weighted"), ("fragbde_explained", "frag2_explained"), ("fragbde_disc", "frag2_disc"),
         ("fragbde_llr", "frag2_llr"), ("fragbde_weighted_sum", "frag2_weighted"))
ALONE = ("fragbde_min_e", "fragbde_weak3")
PRIMARY = ("fragbde_weighted", "frag2_weighted")
GATE = 0.01
N_BOOT, SEED = 2000, 0


def family(adduct: str) -> str | None:
    from clean.adducts import ADDUCTS
    if adduct == "[M+H]+":
        return "protonated"
    if adduct in ("[M+Na]+", "[M+K]+"):
        return "metal"
    a = ADDUCTS.get(adduct)
    return "negative" if a is not None and a[0] < 0 else None


# ------------------------------------------------------------------------------------------------------------- workers

_CACHE: dict = {}
_ENERGIES: dict | None = None


def _init(energies):
    global _ENERGIES
    _ENERGIES = energies


def _structs(smiles):
    import predict.scorers.frag2 as F2
    import predict.scorers.fragbde as B
    out, t2, tb, bad, new = [], 0.0, 0.0, 0, 0
    for s in smiles:
        if s not in _CACHE:
            new += 1
            if len(_CACHE) > 60000:
                _CACHE.clear()
            t = time.time()
            a = F2.structure(s)
            t2 += time.time() - t
            t = time.time()
            b = B.structure(s)
            tb += time.time() - t
            if (a is None) != (b is None) or (a is not None and (not np.array_equal(a.frag, b.frag) or not np.array_equal(a.frag_kind, b.frag_kind))):
                bad += 1
            _CACHE[s] = (a, b)
        out.append(_CACHE[s])
    return out, t2, tb, bad, new


def work(job):
    """One molecule: (molecule_id, {family: (frag2 (n, 4), fragbde (n, 7)) in the candidates' order}, stats)."""
    import predict.scorers.frag2 as F2
    import predict.scorers.fragbde as B
    mid, smiles, spectra_raw, fold = job
    B.ENERGY_OVERRIDE = None if _ENERGIES is None else _ENERGIES[str(fold)]
    if B.ENERGY_OVERRIDE is not None:
        _CACHE.clear()  # the structures' weights depend on the fold's table
    o = np.argsort(np.array(smiles, dtype=object).astype(str), kind="stable")
    st, t2, tb, bad, new = _structs([smiles[i] for i in o])
    f2s, bs = [a for a, _ in st], [b for _, b in st]
    spectra = []
    for mz, it, p, a in spectra_raw:
        sp = F2.spectrum_of(mz, it, p, a)
        if sp is not None:
            spectra.append((family(a), sp))
    i2 = [list(F2.COLUMNS).index(c) for c in F2_COLS]
    ib = [list(B.ALL_COLUMNS).index(c) for c in B_COLS]
    out = {}
    t = time.time()
    for fam in FAMILIES:
        sps = [sp for f, sp in spectra if fam == "all" or f == fam]
        if fam != "all" and not sps:
            continue
        X2 = F2.molecule_features(f2s, sps)[:, i2]
        XB = B.molecule_features(bs, sps)[:, ib]
        r2, rb = np.empty_like(X2), np.empty_like(XB)
        r2[o], rb[o] = X2, XB
        out[fam] = (r2, rb)
    tf = time.time() - t
    classes: dict = {}
    for b in bs:  # per candidate occurrence
        if b is not None:
            for c, k in b.classes.items():
                classes[str(c)] = classes.get(str(c), 0) + k
    return mid, out, {"frag2_structure_s": t2, "fragbde_structure_s": tb, "features_s": tf, "mismatch": bad, "classes": classes,
                      "new": new, "candidates": len(smiles), "spectra": {f: sum(1 for g, _ in spectra if f == "all" or g == f) for f in FAMILIES}}


# ------------------------------------------------------------------------------------------------------------- reading

def auc_per_molecule(df: pd.DataFrame, col: str) -> pd.Series:
    """rankers/frag2/explore.py's auc_within, per molecule (its mean is auc_within)."""
    out = {}
    for mid, g in df.groupby("molecule_id", sort=False):
        a = g[g["is_answer"]]
        if a.empty:
            continue
        comp = a["composition"].iloc[0]
        r = g[(g["composition"] == comp) & ~g["is_answer"]]
        if r.empty:
            continue
        va = a[col].to_numpy(np.float64).max() if a[col].notna().any() else np.nan
        vr = r[col].to_numpy(np.float64)
        if np.isnan(va):
            out[mid] = 0.5 * 1.0 if np.isnan(vr).all() else 0.5 * np.isnan(vr).mean()
            continue
        vr = np.where(np.isnan(vr), -np.inf, vr)
        out[mid] = float(np.mean((va > vr) + 0.5 * (va == vr)))
    return pd.Series(out, dtype=np.float64)


def boot(values: np.ndarray, idx: np.ndarray) -> list[float]:
    m = values[idx].mean(axis=1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def reading(df: pd.DataFrame) -> dict:
    aucs = {c: auc_per_molecule(df, c) for c in F2_COLS + B_COLS}
    mols = aucs[F2_COLS[0]].index
    for c in aucs:
        assert aucs[c].index.equals(mols)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(mols), size=(N_BOOT, len(mols)))
    res = {"molecules_read": int(len(mols)), "auc": {}, "pairs": {}}
    for c in F2_COLS + B_COLS:
        v = aucs[c].to_numpy()
        res["auc"][c] = {"auc": round(float(v.mean()), 4), "ci95": boot(v, idx)}
    for a, b in PAIRS:
        d = aucs[a].to_numpy() - aucs[b].to_numpy()
        res["pairs"][f"{a} - {b}"] = {"diff": round(float(d.mean()), 4), "ci95": boot(d, idx),
                                      "molecules_better": int((d > 0).sum()), "molecules_worse": int((d < 0).sum())}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="the first N molecules (a smoke test; no reading is written)")
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--energies", default=None, help="per-fold effective energies (the fitted fallback)")
    ap.add_argument("--label", default="physical")
    a = ap.parse_args()
    from multiprocessing import get_context
    from rankers.common import candidate_table, dump, git_commit, key_smiles, log, raw_rows
    from rankers.fragbde.fit import fold_map
    import predict.scorers.fragbde as B
    t0 = time.time()
    df = candidate_table(2, columns=["condition", "molecule_id", "candidate_key", "position", "composition", "is_answer"])
    df = df[df["condition"] == "class2"].drop(columns="condition").sort_values(["molecule_id", "position"], kind="stable").reset_index(drop=True)
    ids = sorted(df["molecule_id"].unique())
    if a.limit:
        ids = ids[:a.limit]
        df = df[df["molecule_id"].isin(set(ids))].reset_index(drop=True)
    smiles = key_smiles()
    rows = raw_rows(2)
    folds = fold_map() if a.energies else {}
    energies = json.loads(Path(a.energies).read_text())["folds"] if a.energies else None
    groups = {mid: g for mid, g in df.groupby("molecule_id", sort=False)}
    jobs = []
    for mid in ids:
        g = groups[mid]
        r = rows.get(mid)
        spec = [] if r is None else [(np.asarray(m if m is not None else [], np.float64), np.asarray(i if i is not None else [], np.float64), p, ad)
                                     for m, i, p, ad in zip(r["ms2_mzs"], r["ms2_normalized_intensities"], r["precursor_mz"], r["adduct"])]
        jobs.append((mid, [smiles[k] for k in g["candidate_key"]], spec, folds.get(mid, -1)))
    log(f"{len(jobs):,} molecules, {len(df):,} candidates, {a.processes} processes")
    res, stats = {}, []
    with get_context("spawn").Pool(a.processes, initializer=_init, initargs=(energies,)) as pool:
        for k, (mid, out, st) in enumerate(pool.imap(work, jobs, chunksize=4)):
            res[mid] = out
            stats.append(st)
            if (k + 1) % 250 == 0:
                log(f"{k + 1:,} molecules ({time.time() - t0:.0f} s)")
    wall = time.time() - t0
    mismatch = sum(s["mismatch"] for s in stats)
    classes: dict = {}
    for s in stats:
        for c, n in s["classes"].items():
            classes[c] = classes.get(c, 0) + n
    n_cuts = sum(classes.values())
    doc = {"label": a.label, "tier": 2, "condition": "class2", "molecules": len(ids), "candidates": int(len(df)),
           "git_commit": git_commit(), "energies": a.energies, "E_REF": B.E_REF, "E0": B.E0,
           "structure_check": {"fragbde_vs_frag2_mismatches": int(mismatch), "structures_compared": int(sum(s["new"] for s in stats))},
           "timing": {"wall_s": round(wall, 1), "processes": a.processes,
                      "frag2_structure_s": round(sum(s["frag2_structure_s"] for s in stats), 1),
                      "fragbde_structure_s": round(sum(s["fragbde_structure_s"] for s in stats), 1),
                      "features_s_both_scorers_all_families": round(sum(s["features_s"] for s in stats), 1),
                      "note": "structure times are per candidate occurrence when not cached in its worker; seconds summed over workers"},
           "cuttable_bonds": {"total": n_cuts, "default_share": round(classes.get("None", 0) / max(n_cuts, 1), 4),
                              "by_class": dict(sorted(classes.items(), key=lambda kv: -kv[1]))}}
    if a.limit:
        doc["smoke_test"] = True
        dump(doc, Path(a.out))
        log(f"smoke test only: {doc['structure_check']}, {doc['timing']}")
        return
    doc["readings"] = {}
    for fam in FAMILIES:
        keep = [mid for mid in ids if fam in res[mid]]
        d = df[df["molecule_id"].isin(set(keep))].copy()
        X2 = np.vstack([res[mid][fam][0] for mid in keep])
        XB = np.vstack([res[mid][fam][1] for mid in keep])
        d[list(F2_COLS)] = X2
        d[list(B_COLS)] = XB
        r = reading(d)
        r["molecules_with_family"] = len(keep)
        doc["readings"][fam] = r
        log(f"{fam}: {r['molecules_read']} molecules; " + "; ".join(f"{k} {v['diff']:+.4f} {v['ci95']}" for k, v in r["pairs"].items()))
        if fam == "all":
            from rankers.frag2.explore import auc_within
            doc["check_auc_within_frag2_weighted"] = round(auc_within(d, "frag2_weighted"), 4)
    p = doc["readings"]["all"]["pairs"][f"{PRIMARY[0]} - {PRIMARY[1]}"]
    doc["gate"] = {"rule": f"{PRIMARY[0]} - {PRIMARY[1]} >= {GATE} with the 95% interval's lower limit above 0",
                   "diff": p["diff"], "ci95": p["ci95"], "passed": bool(p["diff"] >= GATE and p["ci95"][0] > 0)}
    doc["seconds"] = round(time.time() - t0, 1)
    dump(doc, Path(a.out))
    log(f"gate: {doc['gate']}")


if __name__ == "__main__":
    main()
