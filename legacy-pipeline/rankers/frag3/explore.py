"""frag3's single-column readings on tier 2 class 2 (results/rankers/frag3/README.md, "The four improvements"): each
improvement's columns computed on the 3,172 tier-2 molecules' class-2 lists (S4's first 100, build/merge/rerank_t2.parquet,
as frag2's readings) and read alone with rankers/frag2/explore.py's measures (the within-group AUC against the answer's
same-formula rivals, the hard pairs against the rivals S5 ranks above the answer, MRR among same-formula rivals, S5's
near misses), against frag2's corresponding column on the same rows.

  .venv/bin/python -I rankers/frag3/explore.py --out results/rankers/frag3/explore_t2.json

The fitted columns ((a) and (b)) are read out of fold: each molecule scored with the table fitted without its fold
(rankers/folds.py's five folds; frag2's own per-fold tables build/rankers/hygiene/frag2_losses_fold{k}.json for frag2's
column), and in sample beside it. (c) is read over every molecule; (d) over the molecules with a spectrum of the adduct
the rule changes ([M+NH4]+, [M+Na]+, [M+K]+), against frag2's columns on the same molecules.
"""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import candidate_table, dump, git_commit, key_smiles, log, raw_rows, s5_scores  # noqa: E402
from rankers.frag2.explore import read  # noqa: E402

K123 = {"KINDS_USED": (1, 2, 3), "RING_COVER_IN_COVER": False, "NH4_RULE": "frag2", "NH4_CARRIER": False, "NA_CARRIERS": "both",
        "K_CARRIERS": "both", "KIND_WEIGHT3": {1: 1.0, 2: 1.0, 3: 0.5, 4: 1.0, 5: 0.5, 6: 0.5}}
SETTINGS = {  # name -> (frag3 constants, the molecules: "all" or the adduct whose spectra the rule changes)
    "k123": (K123, "all"),  # frag2's fragments and rules through frag3's code: reproduces frag2's columns
    # (c): the ring fragments
    "c_depth3": ({**K123, "KINDS_USED": (1, 2, 3, 5), "RING_COVER_IN_COVER": True}, "all"),
    "c_rda": ({**K123, "KINDS_USED": (1, 2, 3, 4), "RING_COVER_IN_COVER": True}, "all"),
    "c_rda_depth3": ({**K123, "KINDS_USED": (1, 2, 3, 4, 6), "RING_COVER_IN_COVER": True}, "all"),
    "c_all": ({**K123, "KINDS_USED": (1, 2, 3, 4, 5, 6), "RING_COVER_IN_COVER": True}, "all"),
    "c_all_w1": ({**K123, "KINDS_USED": (1, 2, 3, 4, 5, 6), "RING_COVER_IN_COVER": True,
                  "KIND_WEIGHT3": {1: 1.0, 2: 1.0, 3: 0.5, 4: 1.0, 5: 1.0, 6: 1.0}}, "all"),
    # (d): the carriers, on the molecules with a spectrum of the adduct
    "d_mh": ({**K123, "NH4_RULE": "mh"}, "[M+NH4]+"),
    "d_nh4carrier": ({**K123, "NH4_CARRIER": True}, "[M+NH4]+"),
    "d_mh_nh4carrier": ({**K123, "NH4_RULE": "mh", "NH4_CARRIER": True}, "[M+NH4]+"),
    "na_metal": ({**K123, "NA_CARRIERS": "metal"}, "[M+Na]+"),
    "na_proton": ({**K123, "NA_CARRIERS": "proton"}, "[M+Na]+"),
    "k_metal": ({**K123, "K_CARRIERS": "metal"}, "[M+K]+"),
    "k_proton": ({**K123, "K_CARRIERS": "proton"}, "[M+K]+"),
    # information only, after the decisions (results/rankers/frag3/decisions.json): (c)'s chosen setting with (d)'s chosen rules
    "final": ({**K123, "KINDS_USED": (1, 2, 3, 4), "RING_COVER_IN_COVER": True, "NH4_CARRIER": True, "NA_CARRIERS": "metal", "K_CARRIERS": "metal"}, "all"),
}
FRAG_COLS = ("explained", "weighted", "precision", "cover_w", "ring_cover", "rda_explained", "rda_precision", "rda_cover")  # the RDA-only three: the second iteration
F2_OF = {"explained": "frag2_explained", "weighted": "frag2_weighted", "precision": "frag2_precision", "cover_w": "frag2_cover_w"}


def auc_top(df: pd.DataFrame, col: str, top: int = 5) -> float:
    """rankers/frag2/explore.py's within-group AUC against the answer's first `top` same-formula rivals in S4's order."""
    out = []
    for _, g in df.groupby("molecule_id", sort=False):
        a = g[g["is_answer"]]
        if a.empty:
            continue
        r = g[(g["composition"] == a["composition"].iloc[0]) & ~g["is_answer"]].sort_values("position").head(top)
        if r.empty:
            continue
        va = a[col].to_numpy(np.float64).max() if a[col].notna().any() else np.nan
        vr = r[col].to_numpy(np.float64)
        if np.isnan(va):
            out.append(0.5 if np.isnan(vr).all() else 0.5 * np.isnan(vr).mean())
            continue
        vr = np.where(np.isnan(vr), -np.inf, vr)
        out.append(float(np.mean((va > vr) + 0.5 * (va == vr))))
    return round(float(np.mean(out)), 4) if out else float("nan")


def frag_columns(df, groups, structs, rows, setting: dict, F3, F2, molecules=None, frag2: bool = False) -> pd.DataFrame:
    """frag3's fragment columns (or frag2's, `frag2`) under `setting` for the molecules of `groups` (restricted to
    `molecules`), each molecule computed in the SMILES' sorted order as the scorers do."""
    for k, v in setting.items():
        setattr(F3, k, v)
    cols = [f"frag3_{b}" for b in FRAG_COLS] if not frag2 else list(F2.COLUMNS)
    X = np.full((len(df), len(cols)), np.nan)
    sel = [F3.FRAG3_COLUMNS.index(c) for c in cols] if not frag2 else list(range(len(cols)))
    for mid, idx, ss in groups:
        if molecules is not None and mid not in molecules:
            continue
        o = np.argsort(np.array(ss, dtype=object).astype(str), kind="stable")
        st = [structs[ss[i]] for i in o]
        if frag2:
            V = F2.molecule_features([s.base if s is not None else None for s in st], F2.spectra_of(rows.get(mid)))
        else:
            s3, s2 = F3.spectra_of3(rows.get(mid))
            V = F3.molecule_features3(st, s3, s2, (None, None))[:, sel]
        res = np.empty_like(V)
        res[o] = V
        X[idx] = res
    return pd.DataFrame(X, columns=cols, index=df.index)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import predict.scorers.frag2 as F2
    import predict.scorers.frag3 as F3
    from rankers import folds as FO
    from rankers.frag3 import losses as LS
    t0 = time.time()
    df = candidate_table(2)
    df = df[df["condition"] == "class2"]
    ids = sorted(df["molecule_id"].unique())
    if a.limit:
        ids = ids[:a.limit]
    df = df[df["molecule_id"].isin(set(ids))].copy()
    df["s5"] = s5_scores(df)
    df = df.sort_values(["molecule_id", "position"], kind="stable").reset_index(drop=True)
    smiles = key_smiles()
    rows = raw_rows(2)
    groups = [(mid, g.index.to_numpy(), [smiles[k] for k in g["candidate_key"]]) for mid, g in df.groupby("molecule_id", sort=False)]
    sc = F3.Frag3Scorer()
    sc.ensure([s for _, _, ss in groups for s in ss], a.processes, log)
    structs = sc.structs
    adducts = {mid: set(r["adduct"]) for mid, r in rows.items()}
    subsets = {"all": set(ids), **{ad: {m for m in ids if ad in adducts.get(m, set())} for ad in ("[M+NH4]+", "[M+Na]+", "[M+K]+")}}
    doc = {"tier": 2, "condition": "class2", "table": "build/merge/rerank_t2.parquet (S4's first 100)", "molecules": len(ids),
           "subsets": {k: len(v) for k, v in subsets.items()}, "git_commit": git_commit(), "structures": len(structs), "settings": {}, "losses": {}}
    defaults = {k: getattr(F3, k) for k in K123}
    # frag2's columns: the reference
    t = time.time()
    f2 = frag_columns(df, groups, structs, rows, {}, F3, F2, frag2=True)
    base = pd.concat([df, f2], axis=1)
    lower = {c for c in f2.columns if c.endswith("_rank")}
    doc["frag2"] = {name: read(base[base["molecule_id"].isin(sub)], list(f2.columns) + ["frag_explained_mean"], sorted(sub), lower)
                    for name, sub in subsets.items()}
    for name, sub in subsets.items():
        for c in ("frag2_weighted", "frag2_precision", "frag2_cover_w", "frag2_explained", "frag2_loss_nb"):
            doc["frag2"][name][c]["auc_top5"] = auc_top(base[base["molecule_id"].isin(sub)], c)
    doc["frag2_seconds"] = round(time.time() - t, 1)
    log(f"frag2 reference: {doc['frag2_seconds']} s; " + ", ".join(f"{c} {doc['frag2']['all'][c]['auc_within']}" for c in F2_OF.values()))
    for name in a.settings:
        setting, which = SETTINGS[name]
        sub = subsets[which]
        t = time.time()
        fc = frag_columns(df, groups, structs, rows, setting, F3, F2, molecules=None if which == "all" else sub)
        for k, v in defaults.items():
            setattr(F3, k, v)
        d = pd.concat([df, fc, f2], axis=1)
        d = d[d["molecule_id"].isin(sub)]
        cols = list(fc.columns)
        res = read(d, cols, sorted(sub), set())
        for c in cols:
            res[c]["auc_top5"] = auc_top(d, c)
        if name == "k123":  # frag3's code with frag2's fragments and rules against frag2's columns
            res["reproduces_frag2"] = {c: bool(np.array_equal(np.nan_to_num(d[f"frag3_{c}"].to_numpy(), nan=-9.0), np.nan_to_num(d[F2_OF[c]].to_numpy(), nan=-9.0)))
                                       for c in ("explained", "weighted", "precision", "cover_w")}
        res["seconds"] = round(time.time() - t, 1)
        doc["settings"][name] = {"constants": {k: (list(v) if isinstance(v, tuple) else v) for k, v in setting.items()}, "molecules": which, "reading": res}
        log(f"{name} ({which}, {len(sub)}): {res['seconds']} s; " + ", ".join(f"{c} {res[c]['auc_within']}" for c in cols))
    # (a) and (b): the loss tables, in sample and out of fold
    t = time.time()
    prep = LS.prepare(df, rows, smiles, structs)
    folds = FO.folds()
    tables = {"frag3_top5_all_molecules": LS.fit(prep, F3.RIVALS_TRIED), "frag3_wholegroup_all_molecules": LS.fit(prep, None)}
    for k, test in folds.items():
        train = set(ids) - set(test)
        tables[f"top5_fold{k}"] = LS.fit(prep, F3.RIVALS_TRIED, train)
        tables[f"whole_fold{k}"] = LS.fit(prep, None, train)
    shipped2 = json.loads((Path(F2.__file__).parent / F2.LOSS_TABLE).read_text())["llr"]
    doc["losses"]["frag2_table_reproduced"] = tables["frag3_wholegroup_all_molecules"]["llr"] == shipped2
    fold_of = {m: k for k, f in folds.items() for m in f}
    arrays = {k: LS.table_arrays(v) for k, v in tables.items()}
    f2_fold = {k: F2._loss_llr(FO.loss_table(k)) for k in folds}
    cols = {c: np.full(len(df), np.nan) for c in ("frag2_loss_nb_insample", "frag2_loss_nb_oof", "frag3_loss_nb_insample", "frag3_loss_nb_oof",
                                                   "frag3_loss_nb_whole_oof", "frag3_pair_nb_insample", "frag3_pair_nb_oof", "frag3_pair_nb_whole_oof",
                                                   "frag3_pair_loss", "frag3_lossall_nb_oof", "frag3_lossall_nb_whole_oof")}
    for mid, idx, ss in groups:
        sps = F2.spectra_of(rows.get(mid))
        if not sps:
            continue
        st = [structs[s] for s in ss]
        valid = np.array([s is not None for s in st])
        can1, can2 = F3.can_matrices(st)
        lo, pa = F3.observations(sps)
        k = fold_of[mid]
        v = {"frag2_loss_nb_insample": F3.nb_score(F2._loss_llr(), lo > 0, can1),
             "frag2_loss_nb_oof": F3.nb_score(f2_fold[k], lo > 0, can1),
             "frag3_loss_nb_insample": F3.nb_score(arrays["frag3_top5_all_molecules"][0], lo > 0, can1),
             "frag3_loss_nb_oof": F3.nb_score(arrays[f"top5_fold{k}"][0], lo > 0, can1),
             "frag3_loss_nb_whole_oof": F3.nb_score(arrays[f"whole_fold{k}"][0], lo > 0, can1),
             "frag3_pair_nb_insample": F3.nb_score(arrays["frag3_top5_all_molecules"][1], pa > 0, can2),
             "frag3_pair_nb_oof": F3.nb_score(arrays[f"top5_fold{k}"][1], pa > 0, can2),
             "frag3_pair_nb_whole_oof": F3.nb_score(arrays[f"whole_fold{k}"][1], pa > 0, can2),
             "frag3_pair_loss": (can2 * pa[None, :]).sum(axis=1) / pa.sum() if (pa > 0).any() else np.full(len(st), np.nan)}
        v["frag3_lossall_nb_oof"] = v["frag3_loss_nb_oof"] + v["frag3_pair_nb_oof"]
        v["frag3_lossall_nb_whole_oof"] = v["frag3_loss_nb_whole_oof"] + v["frag3_pair_nb_whole_oof"]
        for c, x in v.items():
            x = np.asarray(x, np.float64).copy()
            x[~valid] = np.nan
            cols[c][idx] = x
    lc = pd.DataFrame(cols, index=df.index)
    d = pd.concat([df, lc], axis=1)
    res = read(d, list(lc.columns), ids, set())
    for c in lc.columns:
        res[c]["auc_top5"] = auc_top(d, c)
    res["seconds"] = round(time.time() - t, 1)
    doc["losses"]["reading"] = res
    doc["losses"]["tables"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("molecules_used",)} for k, v in tables.items() if k.endswith("all_molecules")}
    doc["losses"]["molecules_counted"] = {k: v["molecules"] for k, v in tables.items()}
    log("losses: " + ", ".join(f"{c} {res[c]['auc_within']} / top5 {res[c]['auc_top5']}" for c in lc.columns))
    doc["seconds"] = round(time.time() - t0, 1)
    dump(doc, Path(a.out))


if __name__ == "__main__":
    main()
