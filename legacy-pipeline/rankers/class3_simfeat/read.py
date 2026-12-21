"""The reproduction check and the pre-registered readings (results/rankers/class3_simfeat/PREREGISTRATION.md).

Per (molecule, condition) of tier 1's GLACIER-clean dev molecules under exact and r0.7, the channel's choice and its
reciprocal rank are benchmark/class3_radius/read1.py's per_molecule, run on this experiment's tables
(build/simfeat/t1radius/: benchmark/class3_radius/tables.py --ids --conditions exact r0.7) with a model's P in place of
the registered model's: the rule (slots 2, 5 and 10; P >= 0.02; no library gate), core.select_radius with the standard
forbidden keys and the radius-hidden pool rows, the competition scorer's keys.

  --stage check   the registered model (predict/class3/channel_c3.json) through these tables against the radius tool's
                  per-molecule record (results/evaluation/class3-radius/exp1/per_molecule.parquet) on the same molecules.
                  Tolerance (stated before the check ran): per group (all, would-be A, B, 3) and condition, the class-3 MRR
                  within 0.0010 and the reach within 2 molecules of the record's on the same molecules, and at least 99 %
                  of the (molecule, condition) pairs with the record's reciprocal rank. Writes check.json.
  --stage read    arms 0 and 1 (and the registered model, as information) through the same tables: readings.json and
                  per_molecule.parquet; the class-1 cost proxy (the share of molecules taking candidates under tier 1's
                  class-1 mask) when its table has GLACIER columns. Needs a passed check.

  MASS_SPEC_INPUT_ROOT=... .venv/bin/python -I rankers/class3_simfeat/read.py --stage check|read
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.class3_simfeat import BUILD, RESULTS, ROOT  # noqa: E402

RECORD = ROOT / "results" / "evaluation" / "class3-radius" / "exp1" / "per_molecule.parquet"
NOVELTY = ROOT / "results" / "evaluation" / "class3-radius" / "exp1" / "novelty_per_molecule.parquet"
TABLES = BUILD / "t1radius"
CONDITIONS = ("exact", "r0.7")
GROUPS = ("all", "would-be A", "would-be B", "would-be 3")
BOOT, SEED = 2000, 0
TOLERANCE = {"mrr": 0.0010, "reach_molecules": 2, "rr_identical_share": 0.99}
ARMS = ("arm0", "arm1")


def per_molecule(p: np.ndarray, log) -> pd.DataFrame:
    """read1.per_molecule on this experiment's tables with the row-aligned P `p` (cands.parquet's row order)."""
    import benchmark.class3_radius.read1 as R1
    from benchmark.class3_radius.core import BY_NAME
    def probabilities(cands: pd.DataFrame) -> np.ndarray:
        if len(p) != len(cands):
            raise SystemExit("P is not row-aligned with the tables")
        return p

    R1.BUILD = TABLES
    R1.probabilities = probabilities
    return R1.per_molecule([BY_NAME[c] for c in CONDITIONS], log)


def group_masks(ids) -> dict:
    from rankers.realistic import group_masks as gm
    g = gm(ids)
    return {"all": np.ones(len(ids), bool), "would-be A": g["would-be A"], "would-be B": g["would-be B"], "would-be 3": g["would-be 3"]}


def ci(v: np.ndarray) -> list:
    v = v[np.isfinite(v)]
    return [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])] if len(v) else [None, None]


def pivots(pm: pd.DataFrame, ids) -> dict:
    return {col: pm.pivot(index="molecule_id", columns="condition", values=col).reindex(index=ids, columns=list(CONDITIONS)).to_numpy(np.float64)
            for col in ("rr", "reached", "rank_by_p", "inserted")}


def readings_of(pv: dict, k: np.ndarray, idx: np.ndarray) -> dict:
    """Per condition: point values and bootstrap draws (B, ) of mrr, reach, rank_given_reach, first_given_reach, inserted."""
    rr, reach, rank, ins = pv["rr"][k], pv["reached"][k], pv["rank_by_p"][k], (pv["inserted"][k] > 0).astype(float)
    inv = np.where(rank > 0, 1.0 / np.maximum(rank, 1), 0.0)
    first = (rank == 1).astype(float)
    out = {}
    for j, c in enumerate(CONDITIONS):
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = {"mrr": rr[idx, j].mean(axis=1), "inserted": ins[idx, j].mean(axis=1),
                     "rank_given_reach": (inv[idx, j] * reach[idx, j]).sum(axis=1) / reach[idx, j].sum(axis=1),
                     "first_given_reach": (first[idx, j] * reach[idx, j]).sum(axis=1) / reach[idx, j].sum(axis=1)}
        r = reach[:, j] > 0
        point = {"mrr": float(rr[:, j].mean()), "inserted": float(ins[:, j].mean()),
                 "rank_given_reach": float(inv[r, j].mean()) if r.any() else float("nan"),
                 "first_given_reach": float(first[r, j].mean()) if r.any() else float("nan")}
        out[c] = {"point": point, "draws": draws, "reach": int(reach[:, j].sum()),
                  "answer_at_slot": {str(s): int((rr[:, j] == 1.0 / s).sum()) for s in (2, 5, 10)}}
    return out


def summarize(pms: dict, ids) -> dict:
    """Per group and condition: each model's readings with 95 % intervals, and arm 1 minus arm 0 paired (the same
    resamples of molecules for every model and condition within a group)."""
    from benchmark.class3_radius.novelty import distribution
    masks = group_masks(ids)
    pv = {name: pivots(pm, ids) for name, pm in pms.items()}
    nov = pd.read_parquet(NOVELTY)
    out = {}
    for g in GROUPS:
        k = masks[g]
        n = int(k.sum())
        idx = np.random.default_rng(SEED).integers(0, n, (BOOT, n))
        rd = {name: readings_of(pv[name], k, idx) for name in pms}
        out[g] = {"n": n}
        for c in CONDITIONS:
            d = {}
            for name in pms:
                r = rd[name][c]
                d[name] = {"mrr": round(r["point"]["mrr"], 4), "mrr_ci95": ci(r["draws"]["mrr"]), "reach": r["reach"],
                           "reach_share": round(r["reach"] / n, 4) if n else None,
                           "rank_given_reach": round(r["point"]["rank_given_reach"], 4), "rank_given_reach_ci95": ci(r["draws"]["rank_given_reach"]),
                           "first_given_reach": round(r["point"]["first_given_reach"], 4), "first_given_reach_ci95": ci(r["draws"]["first_given_reach"]),
                           "inserted_share": round(r["point"]["inserted"], 4), "inserted_share_ci95": ci(r["draws"]["inserted"]),
                           "answer_at_slot": r["answer_at_slot"]}
            if "arm0" in rd and "arm1" in rd:
                a0, a1 = rd["arm0"][c], rd["arm1"][c]
                d["arm1_minus_arm0"] = {m: {"difference": round(a1["point"][m] - a0["point"][m], 4), "ci95": ci(a1["draws"][m] - a0["draws"][m])}
                                        for m in ("mrr", "rank_given_reach", "first_given_reach", "inserted")}
                d["reach_equal_across_arms"] = a0["reach"] == a1["reach"]
            nv = nov[nov["condition"] == c].set_index("qid").reindex(np.asarray(ids)[k])
            d["novelty"] = {"nn_lib": distribution(nv["nn_lib"]), "nn_poolA": distribution(nv["nn_poolA"])}
            out[g][c] = d
    return out


def check(log) -> dict:
    from rankers.class3_simfeat.fit import registered_p
    cands = pd.read_parquet(TABLES / "cands.parquet")
    pm = per_molecule(registered_p(cands), log)
    ids = np.array(sorted(pm["molecule_id"].unique()))
    rec = pd.read_parquet(RECORD)
    rec = rec[rec["molecule_id"].isin(set(ids)) & rec["condition"].isin(CONDITIONS)]
    m = pm.merge(rec, on=["molecule_id", "condition"], suffixes=("", "_record"), how="outer", indicator=True)
    out = {"molecules": len(ids), "pairs": len(pm), "pairs_in_record": len(rec), "unmatched_pairs": int((m["_merge"] != "both").sum())}
    both = m[m["_merge"] == "both"]
    for col in ("rr", "slot", "reached", "rank_by_p", "inserted", "n_candidates"):
        out[f"identical_{col}"] = int((both[col].to_numpy() == both[f"{col}_record"].to_numpy()).sum())
    masks = group_masks(ids)
    ours, theirs = pivots(pm, ids), pivots(rec, ids)
    groups = {}
    ok = out["unmatched_pairs"] == 0 and out["identical_rr"] >= TOLERANCE["rr_identical_share"] * len(both)
    for g in GROUPS:
        k = masks[g]
        for j, c in enumerate(CONDITIONS):
            a, b = float(ours["rr"][k, j].mean()), float(theirs["rr"][k, j].mean())
            ra, rb = int(ours["reached"][k, j].sum()), int(theirs["reached"][k, j].sum())
            good = abs(a - b) <= TOLERANCE["mrr"] + 1e-12 and abs(ra - rb) <= TOLERANCE["reach_molecules"]
            ok &= good
            groups[f"{g} | {c}"] = {"n": int(k.sum()), "mrr": round(a, 4), "mrr_record": round(b, 4), "reach": ra, "reach_record": rb, "ok": bool(good)}
    out["groups"] = groups
    out["tolerance"] = TOLERANCE
    out["pass"] = bool(ok)
    differing = both[both["rr"].to_numpy() != both["rr_record"].to_numpy()]
    out["differing_pairs"] = differing[["molecule_id", "condition", "rr", "rr_record", "rank_by_p", "rank_by_p_record"]].to_dict("records")[:50]
    return out


def cost_proxy(log) -> dict | None:
    """The share of tier 1's clean dev molecules taking candidates under the class-1 mask, per arm (class-1 forbidden keys,
    the pool's rows at the candidates' own masses; the registered rule)."""
    pth = BUILD / "p_t1_class1.parquet"
    if not pth.exists():
        return None
    import benchmark.class3_radius.read1 as R1
    from benchmark.class3_radius.core import select_radius
    from benchmark.conditions import hidden_candidate_keys
    from predict.class3.channel import ordered
    from rankers.class3.common import candidates_of
    rule = json.loads(R1.RECORDED.read_text())["rule"]
    slots, thr = tuple(rule["slots"]), float(rule["threshold"])
    df = pd.read_parquet(BUILD / "cands_t1_class1.parquet", columns=["molecule_id", "smiles", "mass", "provenance"])
    p = pd.read_parquet(pth)
    if not (p["smiles"].to_numpy() == df["smiles"].to_numpy()).all():
        raise SystemExit("class-1 P not row-aligned")
    masses = np.round(df.loc[(p[["p_arm0", "p_arm1"]].max(axis=1) >= thr).to_numpy(), "mass"].to_numpy(), 6)
    _, pool_rows = R1.pool_window(masses)
    forbidden = frozenset(hidden_candidate_keys(1, "class1"))
    from rankers.class3_simfeat.sets import tier1_clean_dev
    ids = np.array(tier1_clean_dev())
    took = {}
    for arm in ("p_arm0", "p_arm1", "p_registered"):
        t = dict.fromkeys(ids, 0)
        for mid, g in df.assign(_p=p[arm].to_numpy()).groupby("molecule_id", sort=False):
            t[mid] = len(select_radius(ordered(candidates_of(g), g["_p"].to_numpy()), thr, len(slots), pool_rows, forbidden))
        took[arm] = np.array([t[m] for m in ids], np.float64)
    masks = group_masks(ids)
    out = {}
    for g in GROUPS:
        k = masks[g]
        n = int(k.sum())
        idx = np.random.default_rng(SEED).integers(0, n, (BOOT, n))
        a0, a1, rg = ((took[a][k] > 0).astype(float) for a in ("p_arm0", "p_arm1", "p_registered"))
        out[g] = {"n": n, "taking_share": {"arm0": round(float(a0.mean()), 4), "arm1": round(float(a1.mean()), 4), "registered": round(float(rg.mean()), 4)},
                  "arm1_minus_arm0": {"difference": round(float(a1.mean() - a0.mean()), 4), "ci95": ci(a1[idx].mean(axis=1) - a0[idx].mean(axis=1))},
                  "candidates_inserted": {"arm0": int(took["p_arm0"][k].sum()), "arm1": int(took["p_arm1"][k].sum())}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=["check", "read"], required=True)
    args = ap.parse_args()
    from rankers.common import git_commit, log
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.stage == "check":
        out = RESULTS / "check.json"
        if out.exists():
            raise SystemExit(f"completed evidence already exists: {out}")
        doc = {"git_commit": git_commit(), "model": "predict/class3/channel_c3.json", "record": str(RECORD.relative_to(ROOT)), "checks": check(log),
               "seconds": round(time.time() - t0, 1)}
        out.write_text(json.dumps(doc, indent=1) + "\n")
        log(f"check: pass {doc['checks']['pass']}; {json.dumps({k: v for k, v in doc['checks'].items() if k not in ('differing_pairs',)})}")
        return
    chk = RESULTS / "check.json"
    if not chk.exists() or not json.loads(chk.read_text())["checks"]["pass"]:
        raise SystemExit("the reproduction check has not passed: the fallback reports the discrepancy instead (PREREGISTRATION.md)")
    out = RESULTS / "readings.json"
    if out.exists():
        raise SystemExit(f"completed evidence already exists: {out}")
    p = pd.read_parquet(BUILD / "p_t1radius.parquet")
    cands = pd.read_parquet(TABLES / "cands.parquet", columns=["job", "molecule_id", "smiles"])
    if not ((p["smiles"].to_numpy() == cands["smiles"].to_numpy()).all() and (p["job"].to_numpy() == cands["job"].to_numpy()).all()):
        raise SystemExit("P not row-aligned with the tables")
    pms = {}
    for name, col in (("arm0", "p_arm0"), ("arm1", "p_arm1"), ("registered", "p_registered")):
        pms[name] = per_molecule(p[col].to_numpy(np.float64), log).assign(model=name)
        log(f"{name}: per-molecule readings ({time.time() - t0:.0f} s)")
    ids = np.array(sorted(pms["arm0"]["molecule_id"].unique()))
    s = summarize(pms, ids)
    a = s["all"]
    rule = {"exact_positive": a["exact"]["arm1_minus_arm0"]["mrr"]["difference"] > 0, "r0.7_positive": a["r0.7"]["arm1_minus_arm0"]["mrr"]["difference"] > 0,
            "r0.7_lower_limit_above_0": (a["r0.7"]["arm1_minus_arm0"]["mrr"]["ci95"][0] or 0) > 0}
    rule["worth_a_follow_up"] = bool(all(rule.values()))
    doc = {"git_commit": git_commit(), "set": "tier 1 GLACIER-clean dev molecules (build/rankers/glacier/clean_ids.txt and rankers.realistic.dev_mask)",
           "conditions": list(CONDITIONS), "bootstrap": {"resamples": BOOT, "seed": SEED, "unit": "molecule"},
           "rule_slots_threshold": json.loads((ROOT / "results" / "rankers" / "class3" / "read_c3.json").read_text())["rule"],
           "summary": s, "decision": rule}
    cp = cost_proxy(log)
    doc["class1_cost_proxy"] = cp if cp is not None else "not read (no class-1 GLACIER columns)"
    pd.concat(pms.values(), ignore_index=True).to_parquet(RESULTS / "per_molecule.parquet", index=False)
    doc["seconds"] = round(time.time() - t0, 1)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    log(f"wrote {out}; decision {json.dumps(rule)}")


if __name__ == "__main__":
    main()
