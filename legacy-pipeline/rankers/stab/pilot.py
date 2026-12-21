"""Stage 1 of track en-stability (results/rankers/stab/PREREGISTRATION.md): does a GFN2-xTB ground-state energy
separate the answer from its same-formula rivals on tier 2, class 2? Four steps, run in this order:

  export MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec STAB_XTB=$PWD/build/stab/xtb/xtb-dist/bin/xtb
  .venv/bin/python -I rankers/stab/pilot.py scope        # stage 2's structure counts, answer-blind (no xtb)
  .venv/bin/python -I rankers/stab/pilot.py rdkit        # the conformer step's cost alone (no xtb), one core
  .venv/bin/python -I rankers/stab/pilot.py geometry     # the cost rule: 50 structures, single points and optimisations
  .venv/bin/python -I rankers/stab/pilot.py scan         # the RDKit step alone on every pilot structure (no xtb)
  .venv/bin/python -I rankers/stab/pilot.py energies     # every pilot structure, with the geometry the rule chose
  .venv/bin/python -I rankers/stab/pilot.py read         # the readings and the gate: results/rankers/stab/stage1.json

`energies` reads the structures' SMILES only (never is_answer); `read` joins the labels afterwards. The structures come
from rankers/stab/sample.py. Workers: one per CPU this process may run on, one thread each.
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

from labtools.paths import input_path, output_path  # noqa: E402
from rankers.common import candidate_table, dump, git_commit, log  # noqa: E402

BUILD = output_path("build/rankers/stab")
RESULTS = output_path("results/rankers/stab")
RULE_SECONDS = 3600.0  # the cost rule: "opt" when the pilot's projected wall time with it is at most this, else "sp"
BOOT, BOOT_SEED = 2000, 0
GATE_LOW, GATE_HIGH = 0.45, 0.55
MASS_SPLIT = 348.0


def cpus() -> int:
    return len(os.sched_getaffinity(0))


def r4(x) -> float | None:
    x = float(x)
    return None if not np.isfinite(x) else round(x, 4)


# --- scope: stage 2's structure counts ------------------------------------------------------------------------------

def cmd_scope(a) -> None:
    """Per table: molecules, and the candidates among S4's first 100 in a heavy-atom composition group of two or more
    (the formula label's groups equal the composition's at this scale: results/rankers/stab/sample.json), with the
    distinct SMILES over the tables' keys. Reads no answers."""
    doc = {"git_commit": git_commit(), "tables": {}}
    keys_all = set()
    for name, tier, top in (("t2", 2, None), ("t1_top300", 1, 300), ("t2_top300", 2, 300)):
        try:
            df = candidate_table(tier, columns=["condition", "molecule_id", "candidate_key", "position", "composition"], top=top)
        except FileNotFoundError:
            continue
        df = df[df["position"] <= 100]
        df = df.drop_duplicates(["molecule_id", "candidate_key"])  # conditions share a molecule's first 100
        n = df.groupby(["molecule_id", "composition"])["candidate_key"].transform("size")
        multi = df[n >= 2]
        per = multi.groupby("molecule_id").size().reindex(df["molecule_id"].unique()).fillna(0)
        keys_all |= set(multi["candidate_key"])
        doc["tables"][name] = {"molecules": int(df["molecule_id"].nunique()), "rows_in_groups": int(len(multi)),
                               "per_molecule_mean": r4(per.mean()), "per_molecule_median": r4(per.median()),
                               "distinct_keys": int(multi["candidate_key"].nunique())}
    doc["distinct_keys_all_tables"] = len(keys_all)
    dump(doc, RESULTS / "scope.json")
    print(json.dumps(doc, indent=1))


# --- rdkit: the conformer step's cost alone -------------------------------------------------------------------------

def cmd_rdkit(a) -> None:
    """The RDKit part of structure_energy (tautomer, ETKDG embeddings, MMFF) on the geometry check's 50 structures, one
    core, in this process; xtb is not run (structure_energy with xtb=None)."""
    from predict.scorers import stab as S
    g = pd.read_parquet(BUILD / "geometry_structures.parquet")
    recs = []
    for s in g["smiles"]:
        t = time.time()
        r = S.structure_energy(s, "sp", xtb=None)
        r["wall"] = time.time() - t
        recs.append(r)
    df = pd.DataFrame(recs)
    sec = df["wall"].astype(float)
    doc = {"git_commit": git_commit(), "structures": int(len(df)), "molecules": sorted(g["molecule_id"].unique()),
           "masses": [r4(x) for x in g.drop_duplicates("molecule_id")["mass"]], "cores": 1,
           "n_conformers": S.N_CONFORMERS, "seed": S.SEED,
           "seconds_per_structure_mean": r4(sec.mean()), "median": r4(sec.median()), "max": r4(sec.max()),
           "status": {str(k): int(v) for k, v in df["status"].value_counts().items()},
           "force_field": {str(k): int(v) for k, v in df["ff"].value_counts().items()}}
    dump(doc, RESULTS / "rdkit_cost.json")
    print(json.dumps(doc, indent=1))


# --- geometry: the cost rule ----------------------------------------------------------------------------------------

def spearman(x, y) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    rx, ry = pd.Series(x[ok]).rank().to_numpy(), pd.Series(y[ok]).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def discordant(x, y) -> tuple[int, int]:
    ok = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
    d = n = 0
    for i in range(len(ok)):
        for j in range(i + 1, len(ok)):
            a, b = ok[i], ok[j]
            n += 1
            d += int(np.sign(x[a] - x[b]) * np.sign(y[a] - y[b]) < 0)
    return d, n


def cmd_geometry(a) -> None:
    from predict.scorers import stab as S
    if S.xtb_binary() is None:
        raise SystemExit(f"no xtb binary: set ${S.XTB_ENV}")
    g = pd.read_parquet(BUILD / "geometry_structures.parquet")
    pilot = pd.read_parquet(BUILD / "pilot_structures.parquet")
    n_pilot = int(pilot["smiles"].nunique())
    out = {}
    for geo in ("sp", "opt"):
        t = time.time()
        recs = S.compute(g["smiles"].tolist(), cpus(), geometry=geo, log=log)
        wall = time.time() - t
        df = pd.DataFrame(recs)
        out[geo] = df
        log(f"{geo}: {len(df)} structures in {wall:.0f} s on {cpus()} workers")
    doc = {"git_commit": git_commit(), "signature_sp": S.SIGNATURE.replace(f"|{S.GEOMETRY}|", "|sp|"),
           "structures": int(len(g)), "molecules": sorted(g["molecule_id"].unique()), "workers": cpus(),
           "threads_per_worker": 1, "pilot_distinct_smiles": n_pilot, "rule_seconds": RULE_SECONDS}
    for geo, df in out.items():
        sec = df["seconds"].astype(float)
        doc[geo] = {"seconds_per_structure_mean": r4(sec.mean()), "median": r4(sec.median()), "max": r4(sec.max()),
                    "seconds_rdkit_mean": r4(df["seconds_rdkit"].astype(float).mean()),
                    "status": {str(k): int(v) for k, v in df["status"].value_counts().items()},
                    "pilot_projected_wall_s": r4(n_pilot * sec.mean() / cpus())}
    choice = "opt" if doc["opt"]["pilot_projected_wall_s"] is not None and doc["opt"]["pilot_projected_wall_s"] <= RULE_SECONDS else "sp"
    doc["geometry_chosen"] = choice
    rows = []
    for mid, idx in g.groupby("molecule_id", sort=False).groups.items():
        idx = np.asarray(idx)
        es = out["sp"]["energy"].to_numpy(np.float64)[idx]
        eo = out["opt"]["energy"].to_numpy(np.float64)[idx]
        d, n = discordant(es, eo)
        rel_s, rel_o = es - np.nanmin(es), eo - np.nanmin(eo)
        rows.append({"molecule_id": mid, "spearman": r4(spearman(es, eo)), "discordant_pairs": d, "pairs": n,
                     "same_most_stable": bool(np.nanargmin(es) == np.nanargmin(eo)) if np.isfinite(es).any() and np.isfinite(eo).any() else None,
                     "mean_abs_rel_diff_kcal": r4(np.nanmean(np.abs(rel_s - rel_o))),
                     "spread_sp_kcal": r4(np.nanmax(rel_s)), "spread_opt_kcal": r4(np.nanmax(rel_o))})
    doc["within_group"] = rows
    doc["within_group_summary"] = {"mean_spearman": r4(np.nanmean([r["spearman"] for r in rows if r["spearman"] is not None])),
                                   "discordant_share": r4(sum(r["discordant_pairs"] for r in rows) / max(1, sum(r["pairs"] for r in rows)))}
    dump(doc, RESULTS / "geometry.json")
    log(f"geometry chosen: {choice} (opt projected {doc['opt']['pilot_projected_wall_s']} s, rule <= {RULE_SECONDS:.0f} s)")


# --- energies -------------------------------------------------------------------------------------------------------

def chosen_geometry() -> str:
    p = RESULTS / "geometry.json"
    if not p.is_file():
        raise SystemExit("run `pilot.py geometry` first: the cost rule chooses the geometry")
    return json.loads(p.read_text())["geometry_chosen"]


SAVE_EVERY, SAVE_SECONDS = 50, 60.0  # energies: write the finished structures every 50 of them or every minute


def save_records(done: pd.DataFrame, recs: list[dict], out: Path) -> pd.DataFrame:
    """`done` with the records `recs` appended, sorted by SMILES and written atomically to `out`."""
    if recs:
        df = pd.DataFrame(recs)
        df["conformer_status"] = df.get("conformer_status", pd.Series([None] * len(df))).astype(str)
        done = pd.concat([done, df], ignore_index=True) if len(done) else df
    done = done.sort_values("smiles", kind="stable").reset_index(drop=True)
    tmp = out.with_suffix(".tmp")
    done.to_parquet(tmp, index=False)
    os.replace(tmp, out)
    return done


def cmd_energies(a) -> None:
    from predict.scorers import stab as S
    if S.xtb_binary() is None:
        raise SystemExit(f"no xtb binary: set ${S.XTB_ENV}")
    geo = a.geometry or chosen_geometry()
    st = pd.read_parquet(BUILD / "pilot_structures.parquet", columns=["smiles"])  # the SMILES only: never is_answer
    smiles = sorted(st["smiles"].unique())
    if a.limit:
        smiles = smiles[:a.limit]
    out = BUILD / f"pilot_energies_{geo}.parquet"
    done = pd.read_parquet(out) if out.is_file() else pd.DataFrame(columns=["smiles"])
    have = set(done["smiles"])
    todo = [s for s in smiles if s not in have]
    log(f"{len(smiles)} structures, {len(todo)} to compute, geometry {geo}, {cpus()} workers, "
        f"RDKit limit {S.RDKIT_LIMIT:g} s")
    t = last = time.time()
    buf = []
    for i, rec in enumerate(S.compute_iter(todo, cpus(), geometry=geo), 1):  # as they finish: a slow one holds nothing
        buf.append(rec)
        if len(buf) >= SAVE_EVERY or time.time() - last >= SAVE_SECONDS or i == len(todo):
            done = save_records(done, buf, out)
            buf, last = [], time.time()
            log(f"{i}/{len(todo)} in {time.time() - t:.0f} s")
    sec = done["seconds"].astype(float)
    doc = {"git_commit": git_commit(), "geometry": geo, "signature": S.SIGNATURE.replace(f"|{S.GEOMETRY}|", f"|{geo}|"),
           "structures": int(len(done)), "workers": cpus(), "threads_per_worker": 1, "rdkit_limit_s": S.RDKIT_LIMIT,
           "wall_s": r4(time.time() - t),
           "seconds_per_structure_mean": r4(sec.mean()), "seconds_per_structure_median": r4(sec.median()),
           "seconds_rdkit_mean": r4(done["seconds_rdkit"].astype(float).mean()),
           "status": {str(k): int(v) for k, v in done["status"].value_counts().items()},
           "nan_share": r4(done["energy"].astype(float).isna().mean())}
    dump(doc, RESULTS / "energies.json")
    log(json.dumps(doc))


# --- scan: the RDKit step alone over the pilot's structures ---------------------------------------------------------

SCAN_PROBE = 300.0  # seconds: the scan's own limit, above the scorer's RDKIT_LIMIT, to see what that limit cuts


def cmd_scan(a) -> None:
    """The RDKit step (tautomer, ETKDG embeddings, force field) of every pilot structure, with no xtb and a probe
    limit of SCAN_PROBE seconds of wall time: the structure that hung the first energies run, and what the scorer's
    RDKIT_LIMIT cuts. Reads the structures' SMILES only."""
    from predict.scorers import stab as S
    st = pd.read_parquet(BUILD / "pilot_structures.parquet", columns=["smiles"])
    smiles = sorted(st["smiles"].unique())
    index = {s: i for i, s in enumerate(smiles)}
    log(f"scan: {len(smiles)} structures, RDKit only, probe limit {SCAN_PROBE:g} s, {cpus()} workers")
    import multiprocessing as mp
    t = time.time()
    recs = []
    with mp.get_context("spawn").Pool(cpus(), maxtasksperchild=200) as pool:
        for i, r in enumerate(pool.imap_unordered(_scan_one, smiles, chunksize=1), 1):
            recs.append(r)
            if i % 500 == 0:
                log(f"scan: {i}/{len(smiles)} in {time.time() - t:.0f} s")
    df = pd.DataFrame(recs)
    df["sorted_index"] = df["smiles"].map(index)
    df = df.sort_values("sorted_index").reset_index(drop=True)
    df.to_parquet(BUILD / "rdkit_scan.parquet", index=False)
    sec = df["seconds"].astype(float)
    finished = df[df["status"] != "rdkit-timeout"]
    slow = df[sec > 10].sort_values("seconds", ascending=False)
    doc = {"git_commit": git_commit(), "structures": int(len(df)), "workers": cpus(), "probe_limit_s": SCAN_PROBE,
           "scorer_rdkit_limit_s": S.RDKIT_LIMIT, "wall_s": r4(time.time() - t),
           "status": {str(k): int(v) for k, v in df["status"].value_counts().items()},
           "seconds_finished": quantiles(finished["seconds"]),
           "seconds_finished_max": r4(finished["seconds"].astype(float).max()),
           "over_s": {str(x): int((sec > x).sum()) for x in (5, 10, 30, 60, 120, 300)},
           "finished_between_limit_and_probe": int(((finished["seconds"].astype(float) > S.RDKIT_LIMIT)).sum()),
           "over_10_s": [{"sorted_index": int(r.sorted_index), "in_first_chunk_of_400": bool(r.sorted_index < 400),
                          "smiles": r.smiles, "heavy_atoms": int(r.heavy_atoms) if r.heavy_atoms == r.heavy_atoms else None,
                          "status": r.status, "seconds": r4(r.seconds)} for r in slow.itertuples()]}
    dump(doc, RESULTS / "rdkit_scan.json")
    log(json.dumps({k: v for k, v in doc.items() if k != "over_10_s"}))
    for r in doc["over_10_s"]:
        log(json.dumps(r))


def _scan_one(smiles: str) -> dict:
    from rdkit import Chem, RDLogger
    from predict.scorers import stab as S
    RDLogger.DisableLog("rdApp.*")
    r = S.structure_energy(smiles, xtb=None, limit=SCAN_PROBE)
    m = Chem.MolFromSmiles(smiles)
    return {"smiles": smiles, "status": r["status"], "seconds": float(r.get("seconds", float("nan"))),
            "seconds_rdkit": float(r.get("seconds_rdkit", float("nan"))), "ff": r.get("ff"),
            "heavy_atoms": m.GetNumHeavyAtoms() if m is not None else float("nan")}


# --- read -----------------------------------------------------------------------------------------------------------

def per_molecule_auc(df: pd.DataFrame, col: str) -> pd.Series:
    """rankers/frag2/explore.py's auc_within per molecule (higher `col` = better; NaN against a value counts as the
    worse, NaN against NaN half), with `label` as the group: the mean of this Series is auc_within."""
    out = {}
    for mid, g in df.groupby("molecule_id", sort=False):
        a, r = g[g["is_answer"]], g[~g["is_answer"]]
        if a.empty or r.empty:
            continue
        va = a[col].to_numpy(np.float64).max() if a[col].notna().any() else np.nan
        vr = r[col].to_numpy(np.float64)
        if np.isnan(va):
            out[mid] = 0.5 * 1.0 if np.isnan(vr).all() else 0.5 * np.isnan(vr).mean()
            continue
        vr = np.where(np.isnan(vr), -np.inf, vr)
        out[mid] = float(np.mean((va > vr) + 0.5 * (va == vr)))
    return pd.Series(out, dtype=np.float64)


def complete_pairs_auc(df: pd.DataFrame, col: str, mask=None) -> pd.Series:
    """Per molecule, over the answer's pairs with a rival where both values exist (and `mask`(answer row, rival rows)
    keeps the pair): P(answer > rival), ties half."""
    out = {}
    for mid, g in df.groupby("molecule_id", sort=False):
        a, r = g[g["is_answer"]], g[~g["is_answer"]]
        if a.empty or r.empty or not a[col].notna().any():
            continue
        ai = a[col].idxmax()
        va = df.at[ai, col]
        rr = r[r[col].notna()]
        if mask is not None:
            rr = rr[mask(df.loc[ai], rr)]
        if rr.empty:
            continue
        vr = rr[col].to_numpy(np.float64)
        out[mid] = float(np.mean((va > vr) + 0.5 * (va == vr)))
    return pd.Series(out, dtype=np.float64)


def boot(per: pd.Series, seed: int = BOOT_SEED, n: int = BOOT) -> dict:
    v = per.to_numpy(np.float64)
    if len(v) == 0:
        return {"n": 0, "auc": None, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return {"n": int(len(v)), "auc": r4(v.mean()), "lo": r4(np.percentile(means, 2.5)), "hi": r4(np.percentile(means, 97.5))}


def quantiles(v) -> dict:
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"n": 0}
    q = np.percentile(v, [10, 25, 50, 75, 90])
    return {"n": int(len(v)), "mean": r4(v.mean()), **{f"p{p}": r4(x) for p, x in zip((10, 25, 50, 75, 90), q)}}


def cmd_read(a) -> None:
    from predict.scorers.stab import COLUMNS, group_columns
    from rankers.frag2.explore import auc_within
    geo = a.geometry or chosen_geometry()
    st = pd.read_parquet(BUILD / "pilot_structures.parquet")
    en = pd.read_parquet(BUILD / f"pilot_energies_{geo}.parquet").drop_duplicates("smiles").set_index("smiles")
    st["energy"] = st["smiles"].map(en["energy"]).astype(np.float64)
    st["status"] = st["smiles"].map(en["status"])
    st["seconds"] = st["smiles"].map(en["seconds"]).astype(np.float64)
    parts = []
    for mid, g in st.groupby("molecule_id", sort=False):
        X = group_columns(g["energy"].to_numpy(), g["label"].tolist())
        parts.append(pd.DataFrame(X, columns=list(COLUMNS), index=g.index))
    st = st.join(pd.concat(parts))
    st["composition"] = st["label"]  # explore.py's auc_within groups by `composition`: here the formula label
    st["neg_rel"] = -st["stab_rel"]
    ps = pd.read_parquet(input_path("build/rankers/poolstruct/scores_t2_top300.parquet"),
                         columns=["condition", "molecule_id", "candidate_key", "poolstruct_np", "poolstruct_sa", "poolstruct_arom_rings"])
    ps = ps[ps["condition"] == "class2"].drop(columns="condition")
    ps["molecule_id"] = ps["molecule_id"].astype(str)
    st = st.merge(ps, on=["molecule_id", "candidate_key"], how="left")

    per = per_molecule_auc(st, "neg_rel")
    check = auc_within(st, "neg_rel")
    assert abs(per.mean() - check) < 1e-12, (per.mean(), check)
    primary = boot(per)
    passes = (primary["lo"] > 0.5 or primary["hi"] < 0.5) and (primary["auc"] >= GATE_HIGH or primary["auc"] <= GATE_LOW)
    direction = "answer more stable" if primary["auc"] > 0.5 else "answer less stable" if primary["auc"] < 0.5 else "none"

    mol = st.drop_duplicates("molecule_id").set_index("molecule_id")
    n_riv = st[~st["is_answer"]].groupby("molecule_id").size()
    size_bin = n_riv.map(lambda n: "1 rival" if n == 1 else "2-5 rivals" if n <= 5 else "6-9 rivals" if n <= 9 else "10 rivals (cap)")
    splits = {
        "group_size": {k: boot(per[per.index.isin(size_bin[size_bin == k].index)]) for k in sorted(size_bin.unique())},
        "answer_mass": {f"below {MASS_SPLIT:.0f} Da": boot(per[per.index.isin(mol.index[mol["answer_mass"] < MASS_SPLIT])]),
                        f"at or above {MASS_SPLIT:.0f} Da": boot(per[per.index.isin(mol.index[mol["answer_mass"] >= MASS_SPLIT])])},
        "answer_coconut": {"coconut": boot(per[per.index.isin(mol.index[mol["answer_coconut"]])]),
                           "not coconut": boot(per[per.index.isin(mol.index[~mol["answer_coconut"]])])},
    }
    arom_diff = complete_pairs_auc(st, "neg_rel", lambda ar, rr: rr["poolstruct_arom_rings"].to_numpy() != ar["poolstruct_arom_rings"])
    arom_same = complete_pairs_auc(st, "neg_rel", lambda ar, rr: rr["poolstruct_arom_rings"].to_numpy() == ar["poolstruct_arom_rings"])

    ans = st[st["is_answer"]].sort_values("stab_rel").drop_duplicates("molecule_id")  # the answer's best row
    riv = st[~st["is_answer"]]
    finite_n = st.groupby("molecule_id")["energy"].apply(lambda v: int(np.isfinite(v).sum()))
    rank1 = ans.set_index("molecule_id")["stab_rank"] == 1
    expected = (1.0 / finite_n[finite_n >= 2]).reindex(rank1.index)

    def within_corr(col):
        rho = []
        for mid, g in st.groupby("molecule_id", sort=False):
            r = spearman(g["energy"].to_numpy(np.float64), g[col].to_numpy(np.float64))
            if np.isfinite(r):
                rho.append(r)
        return {"groups": len(rho), "mean_spearman_energy": r4(np.mean(rho)) if rho else None,
                "median": r4(np.median(rho)) if rho else None}

    pool_auc = {}
    for col, higher in (("poolstruct_np", True), ("poolstruct_sa", False)):
        st["_v"] = st[col] if higher else -st[col]
        pool_auc[col] = {"higher_is_better": higher, **boot(per_molecule_auc(st, "_v"))}
    st = st.drop(columns="_v")

    doc = {
        "git_commit": git_commit(), "geometry": geo, "table": "build/merge/rerank_t2.parquet class2 (rankers/stab/sample.py)",
        "molecules": int(st["molecule_id"].nunique()), "structures": int(len(st)),
        "bootstrap": {"resamples": BOOT, "seed": BOOT_SEED, "unit": "molecule", "interval": "percentile 2.5-97.5"},
        "primary": {"column": "stab_rel (lower = more stable = better), read as auc_within of -stab_rel", **primary,
                    "auc_within_explore_py": r4(check)},
        "gate": {"rule": "interval excludes 0.5 and point >= 0.55 or <= 0.45", "passes": bool(passes), "direction": direction},
        "complete_pairs": boot(complete_pairs_auc(st, "neg_rel")),
        "splits": splits,
        "aromatic_ring_count": {"differs": boot(arom_diff), "same": boot(arom_same),
                                "note": "complete pairs only; aromatic rings = poolstruct_arom_rings of the SMILES as given"},
        "answer_stab_rel_kcal": quantiles(ans["stab_rel"]), "rival_stab_rel_kcal": quantiles(riv["stab_rel"]),
        "answer_stab_gap_kcal": quantiles(ans["stab_gap"]),
        "answer_most_stable_share": r4(rank1[expected.notna()].mean()), "answer_most_stable_expected_by_chance": r4(expected.mean()),
        "answer_stab_rank": {str(int(k)): int(v) for k, v in ans["stab_rank"].dropna().value_counts().sort_index().items()},
        "same_information": {"poolstruct_np": within_corr("poolstruct_np"), "poolstruct_sa": within_corr("poolstruct_sa"),
                             "auc_within_same_groups": pool_auc},
        "failures": {"nan_share": r4(st["energy"].isna().mean()),
                     "nan_share_answers": r4(st.loc[st["is_answer"], "energy"].isna().mean()),
                     "nan_share_rivals": r4(st.loc[~st["is_answer"], "energy"].isna().mean()),
                     "status": {str(k): int(v) for k, v in st["status"].value_counts().items()},
                     "molecules_answer_nan": int(ans["energy"].isna().sum())},
        "seconds_per_structure": quantiles(en["seconds"].astype(float)),
    }
    dump(doc, RESULTS / "stage1.json")
    print(json.dumps({k: doc[k] for k in ("primary", "gate", "complete_pairs", "failures")}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scope")
    sub.add_parser("rdkit")
    sub.add_parser("geometry")
    sub.add_parser("scan")
    e = sub.add_parser("energies")
    e.add_argument("--geometry", choices=("sp", "opt"), default=None, help="override the cost rule's choice (only for a recorded fallback)")
    e.add_argument("--limit", type=int, default=None, help="a smoke run on the first N structures")
    r = sub.add_parser("read")
    r.add_argument("--geometry", choices=("sp", "opt"), default=None)
    a = ap.parse_args()
    {"scope": cmd_scope, "rdkit": cmd_rdkit, "geometry": cmd_geometry, "scan": cmd_scan, "energies": cmd_energies,
     "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    main()
