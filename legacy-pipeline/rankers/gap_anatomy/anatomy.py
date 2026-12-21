"""Gap anatomy: where the champion loses reciprocal rank on the dev molecules without other public reference spectra.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/gap_anatomy/anatomy.py

A diagnosis only: nothing is fitted. The champion's tables are scored with labtools.evaluate.score_frame (the
champion's method, its four scorers' tables, metric-key deduplication), the ranks are checked against the champion's
recorded per-molecule ranks, and the losses are then decomposed. Writes results/gap/anatomy/anatomy.json (refuses to
overwrite). Populations: GLACIER-clean dev molecules, class-2 condition, would-be A (ordinary table) and would-be B
(the two regrouped tables), each split by refs == "0" (test-like) and refs != "0".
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

METHOD = "merge_rerank_combined3_regroup_top300_poolstruct"
RECORD = ("build/lab/stage-store/objects/ac5658eb60c3ca0d1c2d9fde65af255c2f648a3dcda136ca5bf6a8d5a637ef26/"
          "outputs/evaluation/result.json")
KEEP = "build/rankers/regroup/dev_glacier_clean.txt"
OUT = ROOT / "results" / "gap" / "anatomy" / "anatomy.json"
# feature -> higher is better. mass_error_ppm is an absolute error (lower is better); poolstruct_np is NP-likeness,
# read as "more natural-product-like is better" (a direction chosen here, not a known monotone evidence).
FEATURES = {"pop": True, "pop_pmid": True, "pop_patent": True, "n_taxa": True, "ranker_z": True, "glacier_cos": True,
            "frag2_weighted": True, "analogue_ap": True, "poolstruct_np": True, "mass_error_ppm": False}
RESAMPLES, SEED, TOP = 2000, 0, 25
BIG = 10**9


def ci(values):
    from benchmark.scorer import bootstrap_ci
    lo, hi = bootstrap_ci(np.asarray(values, float), n=RESAMPLES, seed=SEED)
    return [round(lo, 4), round(hi, 4)]


def mean_ci(values):
    v = np.asarray(values, float)
    return {"mean": round(float(v.mean()), 4), "ci95": ci(v)}


def rr_of(rank):
    rank = np.asarray(rank, np.int64)
    return np.where(rank <= TOP, 1.0 / np.clip(rank, 1, None), 0.0)


def answer_ranks(df, ranks, ids):
    """Per molecule: the best rank over its answer rows (BIG when it has none)."""
    best = pd.Series(np.where(df["is_answer"].to_numpy(bool), ranks, BIG), index=df["molecule_id"]).groupby(level=0).min()
    return best.reindex(ids).fillna(BIG).astype(np.int64)


def analyse(df, ids, variant, inputs, aiw):
    """df: one variant's class-2 rows of `ids` with the champion's rank in `rank` and the scorers' columns joined."""
    from labtools.evaluate import score_frame
    n = len(ids)
    sub = df[df["molecule_id"].isin(ids)].reset_index(drop=True)
    rank = answer_ranks(sub, sub["rank"].to_numpy(), ids)
    rr = rr_of(rank.to_numpy())
    in_table = sub.groupby("molecule_id")["is_answer"].any().reindex(ids).fillna(False).to_numpy(bool)
    r = rank.to_numpy()
    out = {"n": n, "champion_mrr": mean_ci(rr), "retrieval_recall": round(float(in_table.mean()), 4)}

    # 1. loss decomposition
    buckets = {"not_in_300": ~in_table, "in_300_rank_over_25": in_table & (r > TOP),
               "rank_2_to_25": in_table & (r >= 2) & (r <= TOP), "rank_1": in_table & (r == 1)}
    out["buckets"] = {name: {"n": int(m.sum()), "share": round(float(m.mean()), 4),
                             "mrr_lost": mean_ci((1.0 - rr) * m)} for name, m in buckets.items()}
    out["answer_row_deduplicated_or_invalid"] = int((in_table & (r > 300)).sum())
    out["mrr_lost_total"] = round(float((1.0 - rr).mean()), 4)

    # 2. who beats the answer (answer in the 300, champion rank >= 2)
    beaten = [m for m, ok in zip(ids, in_table & (r >= 2)) if ok]
    rows = sub[sub["molecule_id"].isin(beaten)]
    ans = rows[rows["is_answer"]].sort_values(["molecule_id", "rank"]).drop_duplicates("molecule_id").set_index("molecule_id").loc[beaten]
    lead = rows[rows["rank"] == 1].set_index("molecule_id").loc[beaten]
    same = ans["composition"].to_numpy() == lead["composition"].to_numpy()
    who = {"n": len(beaten), "leader_same_formula_share": round(float(same.mean()), 4),
           "leader_tier_b_share": round(float((lead["tier_b"] > 0).mean()), 4),
           "answer_tier_b_share": round(float((ans["tier_b"] > 0).mean()), 4),
           "leader_tier_by_formula": {f"{'same' if s else 'other'}_formula_tier_{'B' if b else 'A'}":
                                      int(((same == s) & ((lead["tier_b"].to_numpy() > 0) == b)).sum())
                                      for s in (True, False) for b in (False, True)},
           "features": {}}
    for f, higher in FEATURES.items():
        a, b = ans[f].to_numpy(float), lead[f].to_numpy(float)
        ka = np.where(np.isnan(a), -np.inf, a if higher else -a)  # NaN is worst, as the evaluator orders it
        kb = np.where(np.isnan(b), -np.inf, b if higher else -b)
        who["features"][f] = {"answer_better": round(float((ka > kb).mean()), 4), "equal": round(float((ka == kb).mean()), 4),
                              "answer_worse": round(float((ka < kb).mean()), 4),
                              "answer_median": round(float(np.nanmedian(a)), 4) if (~np.isnan(a)).any() else None,
                              "leader_median": round(float(np.nanmedian(b)), 4) if (~np.isnan(b)).any() else None,
                              "answer_nan_share": round(float(np.isnan(a).mean()), 4),
                              "leader_nan_share": round(float(np.isnan(b).mean()), 4)}
    out["who_beats_the_answer"] = who

    # counterfactual ranks: the answer's rank with one kind of competitor above it removed (MRR at stake per cause)
    a_rank = sub["molecule_id"].map(rank).to_numpy()
    a_comp = sub["molecule_id"].map(ans["composition"].reindex(ids)).to_numpy()
    above = (sub["rank"].to_numpy() < a_rank) & (a_rank < BIG)
    same_c = sub["composition"].to_numpy() == a_comp
    tier_b = sub["tier_b"].to_numpy() > 0
    kinds = {"same_formula_isomers": above & same_c, "other_formulas": above & ~same_c,
             "tier_A_competitors": above & ~tier_b, "tier_B_competitors": above & tier_b,
             "tier_A_isomers": above & same_c & ~tier_b, "tier_B_isomers": above & same_c & tier_b}
    out["competitors_above_answer"] = {}
    for name, mask in kinds.items():
        count = pd.Series(mask, index=sub["molecule_id"]).groupby(level=0).sum().reindex(ids).fillna(0).to_numpy(np.int64)
        cf = np.where(r < BIG, r - count, BIG)
        out["competitors_above_answer"][name] = {
            "mean_count_when_beaten": round(float(count[in_table & (r >= 2) & (r <= 300)].mean()), 2) if len(beaten) else None,
            "mrr_if_removed": round(float(rr_of(cf).mean()), 4), "mrr_at_stake": mean_ci(rr_of(cf) - rr)}
    # first-stage bound: every absent answer placed where the retrieved answers are on average
    out["absent_stake_at_retrieved_mean"] = round(float((~in_table).mean() * rr[in_table].mean()), 4) if in_table.any() else None

    # 3. single-feature orders within the champion's 300 (ties by S4's position, NaN last, metric keys deduplicated)
    out["single_feature_mrr"] = {}
    for f, higher in {**FEATURES, "position": False}.items():
        fr = answer_ranks(sub, score_frame(sub, {"column": f, "higher_better": higher}, variant, inputs), ids)
        out["single_feature_mrr"][f] = mean_ci(rr_of(fr.to_numpy()))

    # 4. first stage: the answer's S4 position
    pos = pd.Series(np.where(sub["is_answer"].to_numpy(bool), sub["position"].to_numpy(np.int64), BIG), index=sub["molecule_id"])
    pos = pos.groupby(level=0).min().reindex(ids).fillna(BIG).to_numpy()
    out["s4_recall"] = {str(k): round(float((pos <= k).mean()), 4) for k in (1, 5, 25, 100, 300)}
    got = pos[pos < BIG]
    out["s4_position_quantiles_when_retrieved"] = {q: float(np.percentile(got, int(q))) for q in ("25", "50", "75", "90")} if len(got) else None
    got_rows = ans_all(sub, ids)
    out["answer_documentation"] = {"answer_pop_zero_share_when_retrieved": round(float((got_rows["pop"] == 0).mean()), 4)}
    ppm = got_rows["mass_error_ppm"].to_numpy(float)
    out["answer_mass_error_ppm_when_retrieved"] = {"n": len(ppm), "median": round(float(np.median(ppm)), 3), "p90": round(float(np.percentile(ppm, 90)), 3),
                                                   "max": round(float(ppm.max()), 3), "share_over_5ppm": round(float((ppm > 5).mean()), 4)}
    # the molecule's answer_in_window flag of build/merge/features_t1_AB.parquet (the 5 ppm window)
    flag = aiw.reindex(ids).to_numpy(bool)
    out["answer_outside_5ppm_window"] = {"n": int((~flag).sum()), "share": round(float((~flag).mean()), 4),
                                         "of_which_not_in_300": int((~flag & ~in_table).sum()),
                                         "mrr_lost": mean_ci((1.0 - rr) * (~flag & ~in_table))}
    out["in_window_but_not_in_300"] = {"n": int((flag & ~in_table).sum()), "mrr_lost": mean_ci((1.0 - rr) * (flag & ~in_table))}
    # answers the champion has in its 300 without a GLACIER score (GLACIER scores S4's first 100 positions only)
    no_gl = pd.Series(False, index=ids)
    no_gl[got_rows.index] = got_rows["glacier_cos"].isna().to_numpy()
    no_gl = no_gl.to_numpy(bool)
    out["answer_in_300_without_glacier_score"] = {"n": int(no_gl.sum()), "share": round(float(no_gl.mean()), 4),
                                                  "mrr_lost": mean_ci((1.0 - rr) * no_gl), "mrr_of_these": round(float(rr[no_gl].mean()), 4) if no_gl.any() else None}
    return out, [m for m, ok in zip(ids, in_table) if not ok]


def ans_all(sub, ids):
    a = sub[sub["is_answer"]].sort_values(["molecule_id", "rank"]).drop_duplicates("molecule_id")
    return a.set_index("molecule_id")


def why_absent(features, missing):
    """Per absent molecule: what build/merge/features_t1_AB.parquet (class 2) says about its answer rows."""
    rows, counts = [], {}
    for m in missing:
        f = features[features["molecule_id"] == m]
        a = f[f["is_answer"]]
        if not len(f):
            reason = "molecule_not_in_features_table"
        elif len(a) and a["in_window"].any():
            reason = "inside_window_beyond_300_by_S4"
        elif not bool(f.iloc[0]["answer_in_window"]):
            reason = "outside_mass_window"  # answer_in_window False; the features table then holds no in-window answer row
        else:
            reason = "cannot_tell"
        counts[reason] = counts.get(reason, 0) + 1
        first = f.iloc[0] if len(f) else None
        rows.append({"molecule_id": m, "reason": reason,
                     "answer_in_window_flag": bool(first["answer_in_window"]) if first is not None else None,
                     "answer_rows": int(len(a)), "answer_rows_in_window": int(a["in_window"].sum()),
                     "best_ranker_rank_in_window": int(a.loc[a["in_window"], "ranker_rank"].min()) if a["in_window"].any() else None,
                     "answer_candidate_tiers": sorted(set(a["candidate_tier"])), "answer_pool_tiers": sorted(set(a["pool_tier"])),
                     "window_size_A": int(first["window_size_A"]) if first is not None else None,
                     "window_size_B": int(first["window_size_B"]) if first is not None else None,
                     "ppm": float(first["ppm"]) if first is not None else None,
                     "adducts": str(first["adducts"]) if first is not None else None,
                     "n_query_spectra": int(first["n_query_spectra"]) if first is not None else None})
    return {"n": len(missing), "reasons": counts, "molecules": rows}


def main():
    from labtools.artifacts import read_json
    from labtools.evaluate import Inputs, ids_file, join_features, metric_keys, score_frame
    from rankers.common import table_name
    from rankers.report import per_molecule
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: completed evidence is not overwritten")
    root = os.environ["MASS_SPEC_INPUT_ROOT"]
    inputs = Inputs(root)
    suite = read_json(ROOT / "suites" / "dev-v2-top300.json")
    record = read_json(inputs.path(RECORD))
    # the evaluator's selection: frozen tier 1 without the final slice, within the GLACIER-clean dev list
    frozen = read_json(inputs.path(suite["frozen"]))["molecules"]
    ids = sorted((set(frozen) - ids_file(inputs.path(suite["exclude"]))) & ids_file(inputs.path(KEEP)))
    if ids != record["selection"]["molecule_ids"]:
        raise SystemExit("selection differs from the champion's recorded selection")
    only = [("molecule_id", "in", ids), ("condition", "==", "class2")]  # final-slice rows are never loaded
    meta = pd.read_parquet(inputs.path(suite["metadata"]))
    meta["molecule_id"] = meta["molecule_id"].astype(str)
    features = pq.read_table(inputs.path(suite["would_be"]), filters=only).to_pandas()
    features["molecule_id"] = features["molecule_id"].astype(str)
    wb = features[["molecule_id", "would_be"]].drop_duplicates()
    meta = meta.merge(wb, on="molecule_id", validate="one_to_one").set_index("molecule_id").loc[ids]
    zero = meta["refs"].astype(str) == "0"
    groups = {"A": meta.index[meta["would_be"] == "A"].tolist(), "B": meta.index[meta["would_be"] == "B"].tolist()}
    aiw = features.drop_duplicates("molecule_id").set_index("molecule_id")["answer_in_window"]
    keys = metric_keys(suite, inputs)
    extras = read_json(ROOT / "predict" / "merge_params.json")["variants"][METHOD]["rerank"]["extra"]
    plan = [("ordinary", "A", "class2_A"), ("kept", "B", "regrouped_kept"), ("resampled", "B", "regrouped_resampled")]
    result = {"method": METHOD, "metric": "MRR@25", "bootstrap": {"resamples": RESAMPLES, "seed": SEED, "over": "molecules"},
              "selection": {"n_dev_glacier_clean_tier1": len(ids), "keep_ids": KEEP},
              "feature_direction_higher_is_better": FEATURES, "rank_check": {}, "populations": {}, "absent_answers": {}}
    for variant, wbg, recorded in plan:
        sel = groups[wbg]
        df = pq.read_table(inputs.path(suite["tables"][variant]), filters=[("molecule_id", "in", sel), ("condition", "==", "class2")]).to_pandas()
        df["molecule_id"] = df["molecule_id"].astype(str)
        df = df.reset_index(drop=True)
        df["_metric_key"] = df["candidate_key"].map(keys)
        ranks = score_frame(df, {"method": METHOD}, variant, inputs, suite["scope"])
        suffix = table_name(1, variant != "ordinary", "resample" if variant == "resampled" else None, suite["scope"]["top"], suite["scope"]["tag"])
        for scorer in extras:
            df = join_features(df, inputs.path(f"build/rankers/{scorer}/scores_{suffix}.parquet"))
        df["rank"] = ranks
        # check against the champion's recorded per-molecule ranks before anything is read
        pm = per_molecule(df, {"mine": ranks}, sel)
        pm["retrieved"] = df.groupby("molecule_id")["is_answer"].any().reindex(sel).fillna(False).astype(bool)
        rec = pd.DataFrame(record["per_molecule"][recorded]).set_index("molecule_id").loc[sel]
        agree = bool((pm["mine_rank"].to_numpy() == rec["candidate_rank"].to_numpy()).all()
                     and (pm["retrieved"].to_numpy() == rec["retrieved"].to_numpy()).all())
        result["rank_check"][recorded] = {"n": len(sel), "ranks_and_retrieved_agree": agree,
                                          "mrr": round(float(pm["mine_rr"].mean()), 6),
                                          "recorded_mrr": round(float(record["readings"][recorded]["candidate_mrr"]), 6)}
        if not agree:
            raise SystemExit(f"{recorded}: ranks differ from the champion's record: {result['rank_check'][recorded]}")
        for label, mask in (("refs0", zero), ("refs_ge1", ~zero)):
            pids = [m for m in sel if mask[m]]
            name = f"would_be_{wbg}_{label}_{variant}"
            result["populations"][name], missing = analyse(df, pids, variant, inputs, aiw)
            result["absent_answers"][name] = why_absent(features, missing)
    result["inputs"] = {k: v for k, v in sorted(inputs.identities.items())}
    result["git_commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in ("rank_check",)}, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
