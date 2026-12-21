"""The reading of a window arm (results/rankers/window/README.md): P's trees (the structure-prior recipe, kernel v16,
fitted on tier 2 only, so out of sample on the dev molecules) over the arm's tables, paired molecule by molecule with
P's reading over the champion's tables (its evaluation record), on the 609 GLACIER-clean would-be A and B dev molecules.

  .venv/bin/python -I rankers/window/read.py --tag wasym [--tag wsym] [--out results/rankers/window]

Per arm: the five groups of dev-v2-top300 (class1_refs, class2_A, class2_B, regrouped_kept, regrouped_resampled), the
ranks by labtools.evaluate.score_frame (the serving order: metric-key deduplication, ties by S4's position), the paired
difference with a bootstrap over molecules (benchmark.scorer.paired_difference), the same over the molecules with no
other reference spectrum (refs == "0", the test-like subset), the expected board delta (rankers.realistic.board_reading),
the answers recovered and lost (within 25 on one side only), and the differences by the consensus mass's error band.
Writes OUT/read_<tag>.json, OUT/read_<tag>.md and build/rankers/<tag>/per_molecule.csv."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

P_MODEL = ROOT / "predict" / "rerank_model_combined3_regroup_top300_poolstruct.json"
P_VARIANT = "merge_rerank_combined3_regroup_top300_poolstruct"
P_RECORD = ROOT / ("build/lab/stage-store/objects/ac5658eb60c3ca0d1c2d9fde65af255c2f648a3dcda136ca5bf6a8d5a637ef26/"
                   "outputs/evaluation/result.json")  # P's reading over the champion's tables (rankers/gap_public/compare.py's CHAMPION)
IDS = ROOT / "build/rankers/window/molecules.txt"
SCOPE_KEYS = ROOT / "build/rankers/scope/candidate_metric_keys.parquet"
ANSWERS = ROOT / "build/benchmark/tier1_answers.parquet"
QUERIES = ROOT / "build/benchmark/tier1_queries.parquet"
GROUPS = {"class1_refs": ("ordinary", "class1"), "class2_A": ("ordinary", "class2"), "class2_B": ("ordinary", "class2"),
          "regrouped_kept": ("kept", "class2"), "regrouped_resampled": ("resampled", "class2")}
TOP = 25
BANDS = [0, 1, 2, 3, 5, 10, 1e9]


def table_path(tag: str, variant: str) -> Path:
    name = {"ordinary": "rerank_t1_top300", "kept": "rerank_t1_retier_top300", "resampled": "rerank_t1_retier_resample_top300"}[variant]
    return ROOT / "build" / "merge" / f"{name}_{tag}.parquet"


def consensus_ppm(ids: list[str]) -> pd.Series:
    """Per molecule: the consensus neutral mass's error against the answer's exact mass, in ppm (signed)."""
    from clean.adducts import ADDUCTS
    ans = pq.read_table(ANSWERS, columns=["molecule_id", "exact_mass"], filters=[("molecule_id", "in", ids)]).to_pandas().set_index("molecule_id")
    q = pq.read_table(QUERIES, columns=["molecule_id", "adduct", "precursor_mz"], filters=[("molecule_id", "in", ids)]).to_pandas()
    z, n, off = zip(*(ADDUCTS[a] for a in q["adduct"]))
    q["neutral"] = (q["precursor_mz"].to_numpy() * np.abs(z) - np.asarray(off)) / np.asarray(n)
    med = q.groupby("molecule_id")["neutral"].median()
    return ((med - ans["exact_mass"]) / ans["exact_mass"] * 1e6).reindex(ids)


def ranks_of(tag: str, variant: str, ids: list[str], keys: pd.Series, cfg: dict, model, log=print) -> pd.DataFrame:
    """Per molecule and condition of the arm's table: the answer's rank by P's trees (0 beyond 25 or absent), whether
    the answer is in the table, the table's rows."""
    from labtools.evaluate import Inputs, score_frame
    from rankers.report import per_molecule
    df = pd.read_parquet(table_path(tag, variant))
    df["molecule_id"] = df["molecule_id"].astype(str)
    df = df[df["molecule_id"].isin(ids) & df["condition"].isin(["class1", "class2"])].copy().reset_index(drop=True)
    if not df["candidate_key"].isin(keys.index).all():
        missing = df.loc[~df["candidate_key"].isin(keys.index), "candidate_key"].unique()
        raise SystemExit(f"{len(missing)} candidate keys of {variant} ({tag}) have no metric key: {missing[:5]}")
    df["_metric_key"] = df["candidate_key"].map(keys)
    scope = {"top": 300, "tag": tag, "scorer_extra": cfg.get("scorer_extra", {})}
    out = []
    for cond, sub in df.groupby("condition", sort=True):
        sub = sub.reset_index(drop=True)
        t0 = time.time()
        r = score_frame(sub, {"model": str(P_MODEL)}, variant, Inputs(ROOT), scope, (cfg, model))
        mols = sorted(sub["molecule_id"].unique())
        pm = per_molecule(sub, {"arm": r}, mols)
        pm["retrieved"] = sub.groupby("molecule_id")["is_answer"].any().reindex(mols).fillna(False).astype(bool)
        pm["rows"] = sub.groupby("molecule_id").size().reindex(mols)
        pm["condition"], pm["variant"] = cond, variant
        out.append(pm.reset_index(names="molecule_id"))
        log(f"{tag} {variant} {cond}: {len(mols)} molecules, {len(sub):,} rows, ranked in {time.time() - t0:.0f} s")
    return pd.concat(out, ignore_index=True)


def paired(a: np.ndarray, b: np.ndarray, ids) -> dict:
    from benchmark.scorer import paired_difference
    d = paired_difference(pd.DataFrame({"molecule_id": ids, "rr": a}), pd.DataFrame({"molecule_id": ids, "rr": b}))
    return {"n": int(len(a)), "arm_mrr": round(float(a.mean()), 4), "p_mrr": round(float(b.mean()), 4), "delta": round(d["difference"], 4),
            "ci95": [round(x, 4) for x in d["ci95"]], "better": int((a > b).sum()), "worse": int((a < b).sum())}


def read_arm(tag: str, ids: list[str], base: dict, refs: dict, ppm: pd.Series, log=print) -> tuple[dict, pd.DataFrame]:
    from predict.rerank import TreeModel
    from rankers import realistic as R
    params = json.loads((ROOT / "predict" / "merge_params.json").read_text())
    cfg = dict(params["variants"][P_VARIANT]["rerank"])
    cfg["leader_threshold"] = cfg.get("leader_threshold", params["cutoff"])
    cfg["_tag"] = tag
    model = TreeModel.read(P_MODEL)
    tag_keys = ROOT / "build" / "rankers" / tag / "candidate_metric_keys.parquet"
    frames = [pd.read_parquet(p, columns=["candidate_key", "metric_key"]) for p in (SCOPE_KEYS, tag_keys) if p.exists()]
    keys = pd.concat(frames, ignore_index=True).drop_duplicates()
    if keys["candidate_key"].duplicated().any():
        raise SystemExit("a candidate key with two metric keys between the scope's file and the arm's")
    keys = keys.set_index("candidate_key")["metric_key"]
    have = [v for v in ("ordinary", "kept", "resampled") if table_path(tag, v).exists()]
    for v in ("ordinary", "kept", "resampled"):
        if v not in have:
            log(f"{tag}: no {v} table ({table_path(tag, v).name}); its groups are skipped")
    arm = pd.concat([ranks_of(tag, v, ids, keys, cfg, model, log) for v in have], ignore_index=True)
    rows, parts, tl = {}, {}, {}
    name_of = {"class1_refs": R.CLASS1, "class2_A": R.CLASS2A, "regrouped_kept": R.REGROUPED, "regrouped_resampled": R.REGROUPED_RESAMPLED}
    per = []
    for g, (variant, cond) in GROUPS.items():
        if variant not in have:
            continue
        b = base[g]
        sub = arm[(arm["variant"] == variant) & (arm["condition"] == cond)].set_index("molecule_id")
        mols = [m for m in b.index if m in sub.index]
        if g in ("class2_A", "class2_B", "class1_refs"):
            mols = [m for m in mols if (base["would_be"][m] == g[-1]) if g != "class1_refs"] if g != "class1_refs" else mols
        a_rank, b_rank = sub.loc[mols, "arm_rank"].to_numpy(int), b.loc[mols, "candidate_rank"].to_numpy(int)
        a_rr, b_rr = np.where(a_rank > 0, 1.0 / np.maximum(a_rank, 1), 0.0), np.where(b_rank > 0, 1.0 / np.maximum(b_rank, 1), 0.0)
        rows[g] = paired(a_rr, b_rr, mols)
        rows[g]["recovered"] = int(((a_rank > 0) & (b_rank == 0)).sum())
        rows[g]["lost"] = int(((a_rank == 0) & (b_rank > 0)).sum())
        rows[g]["answer_in_table"] = {"arm": int(sub.loc[mols, "retrieved"].sum()), "p": int(b.loc[mols, "retrieved"].sum())}
        rows[g]["rows_per_molecule_median"] = float(sub.loc[mols, "rows"].median())
        d = a_rr - b_rr
        if g in name_of:
            parts[name_of[g]] = (np.asarray(mols), d)
        zero = np.array([refs.get(m) == "0" for m in mols])
        if g != "class1_refs":
            tl[g + "_refs0"] = paired(a_rr[zero], b_rr[zero], np.asarray(mols)[zero])
        band = pd.cut(ppm.reindex(mols).abs(), BANDS, right=False, labels=[f"[{BANDS[i]:g},{BANDS[i+1]:g})" for i in range(len(BANDS) - 1)])
        rows[g]["by_consensus_ppm_band"] = {str(k): {"n": int(len(v)), "delta": round(float(d[v.to_numpy()].mean()), 4),
                                                     "arm_mrr": round(float(a_rr[v.to_numpy()].mean()), 4), "p_mrr": round(float(b_rr[v.to_numpy()].mean()), 4)}
                                            for k, v in pd.Series(np.arange(len(mols))).groupby(band.to_numpy(), observed=True)}
        per.append(pd.DataFrame({"group": g, "molecule_id": mols, "arm_rank": a_rank, "p_rank": b_rank, "refs": [refs.get(m) for m in mols],
                                 "consensus_ppm": ppm.reindex(mols).round(2).to_numpy()}))
    doc = {"tag": tag, "model": str(P_MODEL.relative_to(ROOT)), "baseline": "P's reading over the champion's tables (its evaluation record)",
           "groups": rows, "test_like": tl, "expected_board": {term: R.board_reading(parts, regrouped=term) for term in ("kept", "resampled", "mean")}}
    return doc, pd.concat(per, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", action="append", required=True)
    ap.add_argument("--out", default="results/rankers/window")
    a = ap.parse_args()
    from rankers.common import read_ids
    ids = sorted(read_ids(IDS))
    rec = json.loads(P_RECORD.read_text())
    base = {g: pd.DataFrame(rec["per_molecule"][g]).set_index("molecule_id") for g in GROUPS}
    base["would_be"] = {}
    for g in ("class2_A", "class2_B"):
        base["would_be"].update({m: g[-1] for m in base[g].index})
    ordinary = pd.concat([base["class2_A"], base["class2_B"]])
    base["class2_A"], base["class2_B"] = ordinary, ordinary
    assert set(ids) <= set(ordinary.index), "P's record does not cover the 609 molecules"
    refs = pq.read_table(ANSWERS, columns=["molecule_id", "refs"], filters=[("molecule_id", "in", ids)]).to_pandas()
    refs = dict(zip(refs["molecule_id"].astype(str), refs["refs"].astype(str)))
    ppm = consensus_ppm(ids)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for tag in a.tag:
        doc, per = read_arm(tag, ids, base, refs, ppm)
        (out / f"read_{tag}.json").write_text(json.dumps(doc, indent=1) + "\n")
        per.to_csv(ROOT / "build" / "rankers" / tag / "per_molecule.csv", index=False)
        lines = [f"# Window arm `{tag}`: P's trees over its tables against P over the champion's tables", "",
                 "| group | n | P | arm | arm − P [95 %] | better / worse | recovered / lost | answer in table P → arm |", "|---|---:|---:|---:|---|---|---|---|"]
        for g, r in doc["groups"].items():
            lines.append(f"| {g} | {r['n']} | {r['p_mrr']:.4f} | {r['arm_mrr']:.4f} | {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] | "
                         f"{r['better']} / {r['worse']} | {r['recovered']} / {r['lost']} | {r['answer_in_table']['p']} → {r['answer_in_table']['arm']} |")
        for g, r in doc["test_like"].items():
            lines.append(f"| {g} | {r['n']} | {r['p_mrr']:.4f} | {r['arm_mrr']:.4f} | {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] | "
                         f"{r['better']} / {r['worse']} | | |")
        lines += ["", "Expected board delta (0.19 class1 + 0.28 would-be A + p2B regrouped):", ""]
        for term, b in doc["expected_board"].items():
            lines.append(f"- regrouped term {term}: " + "; ".join(f"p2B {p}: {v['point']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" if isinstance(v, dict) and v.get("point") is not None else f"p2B {p}: {v}"
                                                              for p, v in b.items()) if b else f"- regrouped term {term}: no reading")
        lines += ["", "By the consensus mass's error band (class2_A, class2_B: arm − P):", ""]
        for g in [g for g in ("class2_A", "class2_B", "regrouped_kept") if g in doc["groups"]]:
            lines.append(f"- {g}: " + "; ".join(f"{k} n {v['n']} P {v['p_mrr']:.3f} arm {v['arm_mrr']:.3f} ({v['delta']:+.4f})" for k, v in doc["groups"][g]["by_consensus_ppm_band"].items()))
        (out / f"read_{tag}.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
