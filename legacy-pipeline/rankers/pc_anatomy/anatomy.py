"""pc-anatomy: what P's 92 columns say on the lists where the public 0.482 notebook and P differ at rank 1.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/pc_anatomy/anatomy.py

A diagnosis only: nothing is fitted, no column is added, nothing is evaluated against the answers beyond counts.
Populations (results/public_compare/per_molecule.csv `group`, from results/gap/public/per_molecule.csv): the 52
molecules where the notebook is first and P is not ("theirs 1st only"), the 123 where P is first and it is not
("ours 1st only") and the 106 where neither is first, all class 2 on the ordinary tier-1 table (S4's first 300).

1. P's ranks are rebuilt from P's prediction table (stage_order descending, ties by S4's position, invalid and
   duplicate metric keys removed) and checked against P's evaluation record on all 609 molecules before anything is
   read. Each of P's 92 columns gets a direction from P itself, without the answers: the sign of its mean within-list
   Spearman correlation with P's order over the 609 lists. Then per list: the answer against P's strongest wrong
   candidate (P's leader on the 52 and 106, P's rank-2 row on the 123, where the answer is the leader), per column
   and per family (mean of the columns' within-list ranks); the answer's rank 1 by each single column and by each
   family's mean rank (ties by S4's position, NaN last, metric keys deduplicated).
2. The notebook's first guess (its SMILES -> benchmark.scorer.key_and_composition): in our pool
   (build/pool/pool.parquet, by connectivity key or metric key), its mass against the molecule's consensus neutral
   mass (the median over the molecule's query spectra, answer-free), in P's 300, its S4 and P rank, its composition
   against the answer's; and, where it is in P's table and wrong, our columns on it against the answer.
3. The answers in P's table beyond rank 25: which columns and families sank them (direction-adjusted within-list
   percentiles of the answer and of P's leader), one line each; the absent answers by group.

Writes results/pc/anatomy/anatomy.json (refuses to overwrite) and build/pc_anatomy/lists.csv.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

P_MODEL = ROOT / "predict" / "rerank_model_combined3_regroup_top300_poolstruct.json"
PRED = ("build/lab/stage-store/objects/03d13249cc90836f966f22ebd87322824533e889093e66722b592cb84358013d/"
        "outputs/predictions.parquet")
RECORD = ("build/lab/stage-store/objects/ac5658eb60c3ca0d1c2d9fde65af255c2f648a3dcda136ca5bf6a8d5a637ef26/"
          "outputs/evaluation/result.json")
TABLE = "build/merge/rerank_t1_top300.parquet"
QUERIES = "build/benchmark/tier1_queries.parquet"
POOL = "build/pool/pool.parquet"
SCORERS = ("frag2", "glacier", "analogue", "poolstruct")
OUT = ROOT / "results" / "pc" / "anatomy" / "anatomy.json"
LISTS = ROOT / "build" / "pc_anatomy" / "lists.csv"
GROUPS = {"theirs_first_52": "theirs 1st only", "ours_first_123": "ours 1st only", "neither_106": "neither 1st",
          "both_first_328": "both 1st"}
RESAMPLES, SEED, TOP, BIG = 2000, 0, 25, 10**9


def family_of(col: str) -> str:
    if col in ("pop", "pop_pmid", "pop_patent", "n_taxa"):
        return "documentation"
    if col.startswith("ranker_"):
        return "ranker"
    if col in ("order_score", "s4_rank"):
        return "first_stage_order"
    if col in ("window_margin", "window_size", "formula_group", "mass_error_ppm", "tier_b", "tier_factor"):
        return "mass_window"
    if col.startswith("lib_"):
        return "library_match"
    if col.startswith("frag"):
        return "fragments"
    if col.startswith("glacier_"):
        return "glacier"
    if col.startswith("analogue_"):
        return "analogue"
    if col.startswith("poolstruct_"):
        return "poolstruct"
    if col in ("n_spectra", "positive_share"):
        return "query_level"
    raise ValueError(col)


def ci(values):
    from benchmark.scorer import bootstrap_ci
    v = np.asarray(values, float)
    if not len(v):
        return [None, None]
    lo, hi = bootstrap_ci(v, n=RESAMPLES, seed=SEED)
    return [round(lo, 4), round(hi, 4)]


def share(mask):
    m = np.asarray(mask, float)
    return {"n": int(len(m)), "share": round(float(m.mean()), 4) if len(m) else None, "ci95": ci(m)}


def dedup_ranks(df: pd.DataFrame, score: np.ndarray) -> np.ndarray:
    """1-based rank within each list by `score` (higher first, NaN last), ties by S4's position, rows with an invalid or
    already-seen metric key removed (BIG): the evaluator's order for a single score."""
    key = np.where(np.isnan(score), -np.inf, score)
    o = np.lexsort((df["position"].to_numpy(), -key, df["mol"].to_numpy()))
    s = df[["mol", "_metric_key"]].iloc[o]
    bad = s["_metric_key"].isna().to_numpy() | (s["_metric_key"].to_numpy() == "") | s.duplicated(["mol", "_metric_key"]).to_numpy()
    good = (~bad).astype(np.int64)
    mol = s["mol"].to_numpy()
    csum = np.cumsum(good)
    start = np.r_[True, mol[1:] != mol[:-1]]
    first = np.flatnonzero(start)
    base = (csum - good)[first][np.cumsum(start) - 1]
    r = np.empty(len(df), np.int64)
    r[o] = np.where(bad, BIG, csum - base)
    return r


def answer_rank(df: pd.DataFrame, ranks: np.ndarray) -> pd.Series:
    return pd.Series(np.where(df["is_answer"].to_numpy(bool), ranks, BIG), index=df["molecule_id"]).groupby(level=0).min()


def rr_of(rank):
    r = np.asarray(rank, np.int64)
    return np.where(r <= TOP, 1.0 / np.clip(r, 1, None), 0.0)


def consensus_mass(root: Path, ids) -> pd.Series:
    """Per molecule: the median neutral mass of its query spectra under their annotated adducts (no answer read)."""
    from clean.adducts import ADDUCTS
    q = pq.read_table(root / QUERIES, columns=["molecule_id", "adduct", "precursor_mz"], filters=[("molecule_id", "in", ids)]).to_pandas()
    z, n, off = zip(*(ADDUCTS[a] for a in q["adduct"]))
    q["neutral"] = (q["precursor_mz"].to_numpy() * np.abs(z) - np.asarray(off)) / np.asarray(n)
    return q.groupby(q["molecule_id"].astype(str))["neutral"].median()


def guess_keys(smiles: pd.Series) -> pd.DataFrame:
    from benchmark.scorer import key_and_composition
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog("rdApp.*")
    rows = []
    for mid, smi in smiles.items():
        key, comp = key_and_composition(smi)
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
        plain = None
        if mol is not None:
            try:
                plain = Chem.MolToInchiKey(mol)[:14] or None
            except Exception:  # noqa: BLE001
                plain = None
        rows.append({"molecule_id": mid, "guess_metric_key": key, "guess_plain_key": plain, "guess_comp": comp,
                     "guess_mass": float(ExactMolWt(mol)) if mol is not None else np.nan,
                     "guess_charge": int(Chem.GetFormalCharge(mol)) if mol is not None else None})
    return pd.DataFrame(rows).set_index("molecule_id")


def main():
    from labtools.evaluate import Inputs, join_features
    from rankers.common import table_name
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: completed evidence is not overwritten")
    root = Path(os.environ["MASS_SPEC_INPUT_ROOT"])
    inputs = Inputs(root)
    features = list(json.loads(P_MODEL.read_text())["features"])
    assert len(features) == 92
    fam = {c: family_of(c) for c in features}

    ids = sorted(json.loads((ROOT / "results/gap/crossfit/folds.json").read_text())["fold"])
    final = set((ROOT / "benchmark/frozen/final_slice_t1.txt").read_text().split())
    assert len(ids) == 609 and not (set(ids) & final), "the 609 must exclude the final slice"
    pc = pd.read_csv(ROOT / "results/public_compare/per_molecule.csv").set_index("molecule_id").loc[ids]
    gp = pd.read_csv(ROOT / "results/gap/public/per_molecule.csv").set_index("molecule_id").loc[ids]
    assert (pc["their_rank"].fillna(0).to_numpy() == gp["their_rank"].fillna(0).to_numpy()).all()
    group_ids = {g: [m for m in ids if pc.loc[m, "group"] == label] for g, label in GROUPS.items()}
    assert [len(group_ids[g]) for g in GROUPS] == [52, 123, 106, 328], {g: len(v) for g, v in group_ids.items()}

    # P's table, its scorer blocks and P's order
    df = pq.read_table(inputs.path(TABLE), filters=[("molecule_id", "in", ids), ("condition", "==", "class2")]).to_pandas()
    df["molecule_id"] = df["molecule_id"].astype(str)
    suffix = table_name(1, False, None, 300, None)
    for scorer in SCORERS:
        df = join_features(df, inputs.path(f"build/rankers/{scorer}/scores_{suffix}.parquet"))
    keys = pd.read_parquet(inputs.path("build/rankers/scope/candidate_metric_keys.parquet"), columns=["candidate_key", "metric_key"])
    keys = keys.drop_duplicates().set_index("candidate_key")["metric_key"]
    df["_metric_key"] = df["candidate_key"].map(keys)
    pred = pq.read_table(inputs.path(PRED), filters=[("molecule_id", "in", ids), ("condition", "==", "class2")]).to_pandas()
    pred["molecule_id"] = pred["molecule_id"].astype(str)
    df = df.merge(pred, on=["condition", "molecule_id", "candidate_key"], how="left", validate="one_to_one")
    assert df["stage_order"].notna().all(), "P's prediction table misses table rows"
    df = df.sort_values(["molecule_id", "position"]).reset_index(drop=True)
    df["mol"] = pd.factorize(df["molecule_id"])[0]
    df["p_rank"] = dedup_ranks(df, df["stage_order"].to_numpy(float))
    p_ans = answer_rank(df, df["p_rank"].to_numpy()).reindex(ids).fillna(BIG).astype(np.int64)
    in_table = df.groupby("molecule_id")["is_answer"].any().reindex(ids).fillna(False).to_numpy(bool)

    rec = json.loads(inputs.path(RECORD).read_text())
    recpm = pd.concat([pd.DataFrame(rec["per_molecule"][g]) for g in ("class2_A", "class2_B")]).set_index("molecule_id").loc[ids]
    mine = np.where(p_ans.to_numpy() <= TOP, p_ans.to_numpy(), 0)
    rank_check = {"n": len(ids), "ranks_agree": int((mine == recpm["candidate_rank"].to_numpy()).sum()),
                  "retrieved_agree": int((in_table == recpm["retrieved"].to_numpy(bool)).sum()),
                  "mrr": round(float(rr_of(p_ans).mean()), 6),
                  "our_rank_csv_agrees": int((np.where(mine > 0, mine, np.nan) == pc["our_rank"].to_numpy()).sum()
                                             + ((mine == 0) & pc["our_rank"].isna().to_numpy()).sum())}
    print("rank check", rank_check)
    if rank_check["ranks_agree"] != len(ids) or rank_check["retrieved_agree"] != len(ids):
        raise SystemExit(f"P's ranks differ from its record: {rank_check}")

    # directions from P's own order (no answers): mean within-list Spearman of each column with P's order
    g = df.groupby("mol")
    p_r = g["stage_order"].rank(method="average")
    direction, constant = {}, []
    for c in features:
        v = df[c].astype(float)
        if (g[c].nunique(dropna=False) <= 1).all():
            constant.append(c)
            continue
        cr = g[c].rank(method="average")  # NaN rows excluded from the correlation
        tmp = pd.DataFrame({"mol": df["mol"], "a": cr, "b": p_r.where(v.notna())}).dropna()
        cor = tmp.groupby("mol")[["a", "b"]].corr().xs("a", level=1)["b"].dropna()
        if not len(cor):  # no list where the column varies among P's scored rows (glacier_n): no direction
            constant.append(c)
            continue
        direction[c] = {"spearman_mean": round(float(cor.mean()), 4), "lists": int(len(cor)), "higher_is_better": bool(cor.mean() >= 0),
                        "family": fam[c]}
    cols = [c for c in features if c in direction]
    adj = pd.DataFrame({c: np.where(df[c].isna(), -np.inf, df[c].astype(float) * (1 if direction[c]["higher_is_better"] else -1))
                        for c in cols})
    adj["mol"] = df["mol"].to_numpy()
    # within-list percentile (1 = best by the column's P direction; NaN worst) and within-list rank (1 = best)
    pct = adj.groupby("mol")[cols].rank(method="average", pct=True)
    wrank = adj.groupby("mol")[cols].rank(method="average", ascending=False)
    families = sorted({fam[c] for c in cols})
    fam_cols = {f: [c for c in cols if fam[c] == f] for f in families}
    fam_rank = pd.DataFrame({f: wrank[fam_cols[f]].mean(axis=1) for f in families})

    # rows of interest per list: the answer's best row, P's leader, P's best non-answer
    valid = df["p_rank"] < BIG
    a = df[df["is_answer"] & valid].sort_values("p_rank", kind="stable").drop_duplicates("molecule_id")
    w = df[~df["is_answer"] & valid].sort_values("p_rank", kind="stable").drop_duplicates("molecule_id")
    lead = df[df["p_rank"] == 1]
    ans_idx = pd.Series(a.index, index=a["molecule_id"].to_numpy())
    wrong_idx = pd.Series(w.index, index=w["molecule_id"].to_numpy())
    lead_idx = pd.Series(lead.index, index=lead["molecule_id"].to_numpy())
    ans_row = ans_idx  # membership only

    result = {"populations": {g: len(v) for g, v in group_ids.items()}, "rank_check": rank_check,
              "bootstrap": {"resamples": RESAMPLES, "seed": SEED, "over": "molecules"},
              "directions": direction, "list_constant_columns": constant,
              "families": {f: fam_cols[f] for f in families}}

    # 1a. the answer against P's strongest wrong candidate, per column and per family
    def versus(mids, idx_a, idx_b):
        a, b = adj.loc[idx_a, cols].to_numpy(), adj.loc[idx_b, cols].to_numpy()
        fa, fb = fam_rank.loc[idx_a].to_numpy(), fam_rank.loc[idx_b].to_numpy()
        out = {"n": len(mids), "columns": {}, "families": {}}
        for j, c in enumerate(cols):
            better, worse = a[:, j] > b[:, j], a[:, j] < b[:, j]
            out["columns"][c] = {"better": round(float(better.mean()), 4), "worse": round(float(worse.mean()), 4),
                                 "equal": round(float((~better & ~worse).mean()), 4), "better_ci95": ci(better),
                                 "net": round(float(better.mean() - worse.mean()), 4)}
        for j, f in enumerate(families):
            better, worse = fa[:, j] < fb[:, j], fa[:, j] > fb[:, j]
            out["families"][f] = {"better": round(float(better.mean()), 4), "worse": round(float(worse.mean()), 4),
                                  "better_ci95": ci(better), "net": round(float(better.mean() - worse.mean()), 4)}
        return out

    comp_sets = {}
    for gname, mids in group_ids.items():
        m = [x for x in mids if x in ans_row.index]
        if gname == "ours_first_123" or gname == "both_first_328":
            m = [x for x in m if p_ans[x] == 1]
            comp_sets[gname] = (m, ans_idx.loc[m].to_numpy(), wrong_idx.loc[m].to_numpy(), "P's best non-answer (rank 2)")
        else:
            m = [x for x in m if p_ans[x] > 1]
            comp_sets[gname] = (m, ans_idx.loc[m].to_numpy(), lead_idx.loc[m].to_numpy(), "P's leader")
    result["answer_vs_strongest_wrong"] = {}
    for gname, (m, ia, ib, what) in comp_sets.items():
        r = versus(m, ia, ib)
        r["comparator"] = what
        same = df.loc[ia, "composition"].to_numpy() == df.loc[ib, "composition"].to_numpy()
        tb_a, tb_b = df.loc[ia, "tier_b"].to_numpy() > 0, df.loc[ib, "tier_b"].to_numpy() > 0
        pa, pb = df.loc[ia, "pop"].to_numpy(float), df.loc[ib, "pop"].to_numpy(float)
        wb = pc.loc[m, "would_be"].to_numpy()
        r["same_composition_share"] = round(float(same.mean()), 4)
        r["counts"] = {"answer_tier_b": int(tb_a.sum()), "comparator_tier_b": int(tb_b.sum()),
                       "same_comp_comparator_tier_A": int((same & ~tb_b).sum()), "same_comp_comparator_tier_B": int((same & tb_b).sum()),
                       "other_comp_comparator_tier_A": int((~same & ~tb_b).sum()), "other_comp_comparator_tier_B": int((~same & tb_b).sum()),
                       "comparator_more_documented": int((pb > pa).sum()), "answer_more_documented": int((pa > pb).sum()),
                       "both_pop_zero": int(((pa == 0) & (pb == 0)).sum()), "answer_pop_zero": int((pa == 0).sum()),
                       "comparator_tier_A_more_documented": int(((pb > pa) & ~tb_b).sum()),
                       "would_be_B": int((wb == "B").sum()), "would_be_B_comparator_tier_B": int(((wb == "B") & tb_b).sum()),
                       "would_be_A_comparator_tier_B": int(((wb == "A") & tb_b).sum())}
        # the tier prior: S4's combined score (with the 0.6 tier-B factor) against the adduct-weighted mean before it
        rs, rw = adj.loc[ia, "ranker_score"].to_numpy() > adj.loc[ib, "ranker_score"].to_numpy(), adj.loc[ia, "ranker_wmean"].to_numpy() > adj.loc[ib, "ranker_wmean"].to_numpy()
        r["counts"]["ranker_score_for_answer_wmean_against"] = int((rs & ~rw).sum())
        r["counts"]["of_which_comparator_tier_B"] = int((rs & ~rw & tb_b).sum())
        result["answer_vs_strongest_wrong"][gname] = r
    v52, v123 = result["answer_vs_strongest_wrong"]["theirs_first_52"], result["answer_vs_strongest_wrong"]["ours_first_123"]
    flips = []
    for c in cols:
        n52, n123 = v52["columns"][c]["net"], v123["columns"][c]["net"]
        flips.append({"column": c, "family": fam[c], "net_52": n52, "net_123": n123,
                      "better_52": v52["columns"][c]["better"], "better_123": v123["columns"][c]["better"],
                      "flips": bool(np.sign(n52) != np.sign(n123) and n52 != 0 and n123 != 0)})
    result["sign_flips_52_vs_123"] = sorted([f for f in flips if f["flips"]], key=lambda f: -abs(f["net_52"]))
    result["sides_with_answer_on_52"] = sorted([f for f in flips if f["net_52"] > 0], key=lambda f: -f["net_52"])

    # 1b. the answer's rank 1 by each single column and by each family's mean rank
    def by_order(score):
        r = answer_rank(df, dedup_ranks(df, score)).reindex(ids).fillna(BIG).astype(np.int64)
        return r
    orders = {**{c: adj[c].to_numpy() for c in cols}, **{f"family:{f}": -fam_rank[f].to_numpy() for f in families},
              "P": df["stage_order"].to_numpy(float), "S4_position": -df["position"].to_numpy(float)}
    result["rank1_by_order"] = {}
    for name, score in orders.items():
        r = by_order(np.asarray(score, float))
        row = {}
        for gname, mids in group_ids.items():
            rr = r.loc[mids].to_numpy()
            row[gname] = {"rank1": round(float((rr == 1).mean()), 4), "mrr": round(float(rr_of(rr).mean()), 4)}
        row["all_609"] = {"rank1": round(float((r.to_numpy() == 1).mean()), 4), "mrr": round(float(rr_of(r.to_numpy()).mean()), 4)}
        if name.startswith("family:") or name in ("P", "S4_position"):
            for gname in ("theirs_first_52", "ours_first_123"):
                rr = r.loc[group_ids[gname]].to_numpy()
                row[gname]["rank1_ci95"] = ci(rr == 1)
        result["rank1_by_order"][name] = row

    # S4's first against P's first, per group (no fitting: the two orders' rank 1 on the same lists)
    s4r = by_order(-df["position"].to_numpy(float))
    result["s4_vs_p_rank1"] = {gname: {"s4_first": int((s4r.loc[mids] == 1).sum()), "p_first": int((p_ans.loc[mids] == 1).sum()),
                                       "s4_first_p_not": int(((s4r.loc[mids] == 1) & (p_ans.loc[mids] != 1)).sum()),
                                       "p_first_s4_not": int(((s4r.loc[mids] != 1) & (p_ans.loc[mids] == 1)).sum())}
                               for gname, mids in {**group_ids, "all_609": ids}.items()}

    # 2. the notebook's first guess in our candidate space
    guess = guess_keys(gp["their_first_smiles"])
    pool_keys = sorted({k for k in pd.concat([guess["guess_metric_key"], guess["guess_plain_key"]]).dropna()})
    pool = pq.read_table(root / POOL, columns=["molecule_key", "tier", "exact_mass", "pmid_count", "patent_count", "n_taxa"],
                         filters=[("molecule_key", "in", pool_keys)]).to_pandas().drop_duplicates("molecule_key").set_index("molecule_key")
    cons = consensus_mass(root, ids).reindex(ids)
    lists = []
    ans_comp = df[df["is_answer"]].drop_duplicates("molecule_id").set_index("molecule_id")["composition"]
    for mid in ids:
        gr = guess.loc[mid]
        gkey = gr["guess_metric_key"] if isinstance(gr["guess_metric_key"], str) else None
        plain = gr["guess_plain_key"] if isinstance(gr["guess_plain_key"], str) else None
        pk = plain if plain in pool.index else (gkey if gkey in pool.index else None)
        sub = df[df["molecule_id"] == mid]
        hit = sub[(sub["_metric_key"] == gkey) & (sub["p_rank"] < BIG)] if gkey else sub.iloc[:0]
        mass = float(pool.loc[pk, "exact_mass"]) if pk is not None else gr["guess_mass"]
        ppm = (mass - cons[mid]) / cons[mid] * 1e6 if np.isfinite(mass) else np.nan
        tier = str(pool.loc[pk, "tier"]) if pk is not None else None
        acomp = ans_comp.get(mid, None)
        same = (gr["guess_comp"] == acomp) if acomp is not None else bool(pc.loc[mid, "their_first_same_comp"])
        lists.append({"molecule_id": mid, "group": pc.loc[mid, "group"], "their_rank": gp.loc[mid, "their_rank"],
                      "p_rank": int(p_ans[mid]) if p_ans[mid] < BIG else None, "answer_in_table": bool(in_table[ids.index(mid)]),
                      "guess_parsed": gkey is not None, "guess_in_pool": pk is not None, "guess_pool_tier": tier,
                      "guess_ppm_vs_consensus": round(float(ppm), 2) if np.isfinite(ppm) else None,
                      "guess_within_5ppm": bool(np.isfinite(ppm) and abs(ppm) <= 5),
                      "guess_within_window": bool(np.isfinite(ppm) and abs(ppm) <= (10 if tier == "A" else 5)),
                      "guess_in_p_table": bool(len(hit)), "guess_p_rank": int(hit["p_rank"].min()) if len(hit) else None,
                      "guess_s4_rank": float(hit.sort_values("p_rank")["s4_rank"].iloc[0]) if len(hit) else None,
                      "guess_is_answer": bool(len(hit) and hit["is_answer"].any()),
                      "guess_same_comp_as_answer": bool(same),
                      "guess_pop": float(np.log1p(pool.loc[pk, ["pmid_count", "patent_count"]].astype(float).sum())) if pk is not None else None,
                      "guess_charge": gr["guess_charge"]})
    lists = pd.DataFrame(lists).set_index("molecule_id")
    for c in ("guess_p_rank", "guess_s4_rank", "guess_charge", "their_rank"):
        lists[c] = pd.to_numeric(lists[c])
    gtab = {}
    for gname, mids in {**group_ids, "all_609": ids}.items():
        L = lists.loc[mids]
        wrong = L[L["their_rank"] != 1]
        gtab[gname] = {"n": len(L), "parsed": int(L["guess_parsed"].sum()), "in_pool": int(L["guess_in_pool"].sum()),
                       "pool_tier_A": int((L["guess_pool_tier"] == "A").sum()), "within_5ppm_of_consensus": int(L["guess_within_5ppm"].sum()),
                       "within_window_approx": int(L["guess_within_window"].sum()), "in_p_300": int(L["guess_in_p_table"].sum()),
                       "p_rank_1": int((L["guess_p_rank"] == 1).sum()), "p_rank_2_5": int(L["guess_p_rank"].between(2, 5).sum()),
                       "p_rank_6_25": int(L["guess_p_rank"].between(6, 25).sum()), "p_rank_over_25": int((L["guess_p_rank"] > 25).sum()),
                       "s4_rank_median_when_in_300": float(L["guess_s4_rank"].median()) if L["guess_in_p_table"].any() else None,
                       "same_comp_as_answer": int(L["guess_same_comp_as_answer"].sum()),
                       "guess_wrong": len(wrong), "wrong_in_pool": int(wrong["guess_in_pool"].sum()),
                       "wrong_in_p_300": int(wrong["guess_in_p_table"].sum()),
                       "wrong_same_comp": int(wrong["guess_same_comp_as_answer"].sum()),
                       "wrong_outside_window_approx": int((~wrong["guess_within_window"]).sum()),
                       "wrong_charged": int((wrong["guess_charge"].fillna(0) != 0).sum())}
    result["notebook_first_guess"] = gtab
    result["notebook_first_guess_notes"] = (
        "in_pool: the guess's connectivity key or metric key is a pool molecule_key; within_window_approx: |ppm| of its "
        "exact mass (the pool's, else RDKit's) against the consensus neutral mass <= 10 for pool tier A, <= 5 otherwise "
        "(the windows are drawn per spectrum, so this is an approximation); in_p_300: its metric key among P's 300 "
        "class-2 rows (S4's first 300; positions 301 to 350 of S4's keep are not in the remote's tables).")

    # 2b. where the notebook's (wrong) first guess is in our table: our columns on the answer against it
    result["answer_vs_notebook_guess"] = {}
    for gname in ("ours_first_123", "neither_106"):
        m = [x for x in group_ids[gname] if lists.loc[x, "guess_in_p_table"] and not lists.loc[x, "guess_is_answer"] and x in ans_row.index]
        gi = [df[(df["molecule_id"] == x) & (df["_metric_key"] == guess.loc[x, "guess_metric_key"]) & (df["p_rank"] < BIG)].index[0] for x in m]
        r = versus(m, ans_idx.loc[m].to_numpy(), np.asarray(gi))
        r["comparator"] = "the notebook's first guess, where it is in P's 300 and not the answer"
        result["answer_vs_notebook_guess"][gname] = r

    # 3. the answers in P's table beyond rank 25 and the absent ones
    beyond = [m for m, ok in zip(ids, in_table) if ok and p_ans[m] > TOP]
    lines = []
    for m in beyond:
        ia, il = ans_idx[m], lead_idx[m]
        deficit = (pct.loc[il, cols] - pct.loc[ia, cols]).sort_values(ascending=False)
        fam_pct = {f: round(float(pct.loc[ia, fam_cols[f]].mean()), 2) for f in families}
        lines.append({"molecule_id": m, "group": pc.loc[m, "group"], "would_be": pc.loc[m, "would_be"], "refs": str(pc.loc[m, "refs"]),
                      "p_rank": int(p_ans[m]), "answer_s4_rank": float(df.loc[ia, "s4_rank"]), "list_rows": int((df["molecule_id"] == m).sum()),
                      "leader_same_composition": bool(df.loc[ia, "composition"] == df.loc[il, "composition"]),
                      "answer_pop": round(float(df.loc[ia, "pop"]), 2), "leader_pop": round(float(df.loc[il, "pop"]), 2),
                      "answer_mass_error_ppm": round(float(df.loc[ia, "mass_error_ppm"]), 2),
                      "worst_columns_vs_leader": {c: [round(float(pct.loc[ia, c]), 2), round(float(pct.loc[il, c]), 2)] for c in deficit.index[:4]},
                      "answer_family_percentiles": fam_pct})
    absent = [m for m, ok in zip(ids, in_table) if not ok]
    result["beyond_25"] = {"n": len(beyond), "molecules": lines,
                           "note": "percentiles are within-list, by P's direction of each column (1 = best of the list, NaN worst); "
                                   "worst_columns_vs_leader: the answer's and P's leader's percentile for the four columns with the "
                                   "largest deficit"}
    result["absent_from_300"] = {"n": len(absent), "by_group": pd.Series([pc.loc[m, "group"] for m in absent]).value_counts().to_dict(),
                                 "notebook_rank": {m: (None if pd.isna(gp.loc[m, "their_rank"]) else int(gp.loc[m, "their_rank"])) for m in absent},
                                 "consensus_ppm": {m: float(pc.loc[m, "ppm_consensus"]) for m in absent}}

    result["inputs"] = {k: v for k, v in sorted(inputs.identities.items())}
    result["git_commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    LISTS.parent.mkdir(parents=True, exist_ok=True)
    lists.to_csv(LISTS)
    OUT.write_text(json.dumps(result, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
