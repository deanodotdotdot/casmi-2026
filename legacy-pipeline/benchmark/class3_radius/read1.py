"""Experiment 1's readings (results/evaluation/class3-radius/exp1/PREREGISTRATION.md): the class-3 channel under each
condition of core.CONDITIONS on tier 1's dev set.

Per (molecule, condition): the candidate table's rows (tables.py) through the channel's model unchanged
(predict/class3/channel_c3.json, ChannelModel.proba), ordered by P (ties by SMILES); the choice by the registered rule
(slots 2, 5 and 10, P >= 0.02, no library gate; results/rankers/class3/read_c3.json) with core.select_radius: the standard
forbidden keys (benchmark.conditions.hidden_candidate_keys(1, "class3")), and a pool row (tiers A and B, at the
candidate's own mass within 1 ppm) that the condition hides (Tanimoto to the answer >= t, or the answer's generic
scaffold) no longer counts as the pool's. The reciprocal rank: 1/slot of the first chosen candidate the competition's
scorer accepts (benchmark.scorer.keys_and_compositions on the chosen and the answer; core.reciprocal_rank). Under class 3
the pool's list never holds the answer (poolstruct reads 0.0000), so only its length matters: base_length checks it.

  reach               the answer among the candidates (rankers.class3.oracle.is_answer, the table's label)
  rank given reach    the answer's rank by P among the candidates, over the reached molecules (mean 1/rank, share first)
  MRR                 the class-3 MRR of the channel's list
  oracle reach        oracle.py's (perfect retrieval in the radius-visible library)
  novelty             novelty.py's nn_lib, nn_poolA and scaffold_seen under spec t1class3 and the condition

  .venv/bin/python -I benchmark/class3_radius/read1.py --stage exact    # the exact radius against the recorded read
  .venv/bin/python -I benchmark/class3_radius/read1.py --stage all      # every condition (needs a passed exact check)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.class3_radius import BUILD, RESULTS, ROOT, inp  # noqa: E402

MODEL = ROOT / "predict" / "class3" / "channel_c3.json"
RECORDED = ROOT / "results" / "rankers" / "class3" / "read_c3.json"
OUT = RESULTS / "exp1"
GROUPS = ("all", "would-be A", "would-be B", "would-be 3")
BOOT, SEED = 2000, 0
# the pre-registered tolerances of the exact check (PREREGISTRATION.md)
TOLERANCE = {"mrr": {"all": 0.0010, "would-be A": 0.0020, "would-be B": 0.0025, "would-be 3": 0.0010}, "reach_molecules": 3}
RECORDED_REACH = {"all": 235, "would-be A": 205, "would-be B": 15, "would-be 3": 15}


def group_masks(ids) -> dict:
    from rankers.realistic import group_masks as gm
    g = gm(ids)
    return {"all": np.ones(len(ids), bool), "would-be A": g["would-be A"], "would-be B": g["would-be B"], "would-be 3": g["would-be 3"]}


def probabilities(cands: pd.DataFrame) -> np.ndarray:
    from predict.class3.channel import FEATURES, ChannelModel
    from rankers.class3.common import candidates_of
    model = ChannelModel.read(MODEL)
    return model.proba(cands[list(FEATURES)].to_numpy(np.float64), candidates_of(cands))


def pool_window(masses) -> tuple[pd.DataFrame, dict]:
    """The pool rows (tiers A and B) within 1 ppm of `masses` (predict.class3.generate.pool_rows_near's reader) with their
    SMILES: (table, {key: [(mass, row)]})."""
    from pool.windows import read_windows
    t = read_windows(inp("build/pool/pool.parquet"), np.asarray(sorted(set(masses)), np.float64), 1.0, tiers="AB",
                     columns=("molecule_key", "exact_mass", "tier", "smiles")).to_pandas()
    rows: dict = {}
    for i, (k, m) in enumerate(zip(t["molecule_key"], t["exact_mass"])):
        rows.setdefault(k, []).append((float(m), i))
    return t, rows


class RowStructures:
    """Fingerprints and scaffolds of the window's pool rows, computed when first asked."""

    def __init__(self, smiles):
        self.smiles = list(smiles)
        self.fp, self.sc = {}, {}

    def get(self, r: int):
        if r not in self.fp:
            from benchmark.class3_radius.core import fingerprint, fp64, generic_scaffold
            f = fingerprint(self.smiles[r])
            self.fp[r] = fp64(f[None, :])[0] if f is not None else None
            self.sc[r] = generic_scaffold(self.smiles[r])
        return self.fp[r], self.sc[r]


def row_hidden_fn(cond, answer_fp64, answer_scaffold, rs: RowStructures):
    from benchmark.class3_radius.core import tanimoto_one
    if cond.exact:
        return None

    def f(r: int) -> bool:
        fp, sc = rs.get(r)
        if cond.t is not None and fp is not None and answer_fp64 is not None and float(tanimoto_one(answer_fp64, fp[None, :])[0]) >= cond.t:
            return True
        return bool(cond.scaffold and answer_scaffold and sc == answer_scaffold)
    return f


def base_length(ans: pd.DataFrame, forbidden) -> dict:
    """The pool keys (tiers A and B) within 5 ppm (the merge's window_ppm) of each molecule's mass, the forbidden keys
    left out: the slots need at least 9 keys before slot 10."""
    from benchmark.aliases import consensus_masses
    from pool.windows import read_windows
    m = consensus_masses(1).reindex(ans["molecule_id"]).to_numpy(np.float64)
    t = read_windows(inp("build/pool/pool.parquet"), np.sort(m), 5.0, tiers="AB", columns=("molecule_key", "exact_mass", "tier"))
    mass = t.column("exact_mass").to_numpy()
    keys = np.asarray(t.column("molecule_key").to_pylist(), object)
    o = np.argsort(mass, kind="stable")
    mass, keys = mass[o], keys[o]
    counts = []
    for x in m:
        lo, hi = np.searchsorted(mass, [x - 5e-6 * x, x + 5e-6 * x])
        counts.append(len(set(keys[lo:hi]) - forbidden))
    c = np.array(counts)
    return {"min": int(c.min()), "median": float(np.median(c)), "below_9": int((c < 9).sum()), "below_50": int((c < 50).sum()),
            "molecules_below_50": [str(x) for x in ans["molecule_id"].to_numpy()[c < 50]]}


def per_molecule(conditions, log) -> pd.DataFrame:
    """One row per (molecule, condition) of the dev set."""
    from benchmark import scorer as BS
    from benchmark.class3_radius.core import fp64, reciprocal_rank, select_radius
    from benchmark.class3_radius.structures import answers_t1
    from benchmark.conditions import hidden_candidate_keys
    from predict.class3.channel import ordered
    from rankers.class3.common import candidates_of
    BS.KEY_CACHE = BUILD / "key_cache.parquet"  # a private copy of the scorer's key cache (the shared one is read only)
    rule = json.loads(RECORDED.read_text())["rule"]
    slots, thr = tuple(rule["slots"]), float(rule["threshold"])
    assert rule["gate_library"] is False
    ans = answers_t1()
    a = ans.set_index("molecule_id")
    cands = pd.read_parquet(BUILD / "cands.parquet")
    jobs = pd.read_parquet(BUILD / "jobs.parquet")
    jobs = jobs[jobs["condition"].isin([c.name for c in conditions])]
    t0 = time.time()
    p = probabilities(cands)
    cands = cands.assign(p=p)
    log(f"P of {len(cands):,} candidates ({time.time() - t0:.0f} s)")
    need = set(jobs["job"])
    scored, label = {}, {}
    for job, g in cands[cands["job"].isin(need)].groupby("job", sort=False):
        cs = candidates_of(g)
        scored[job] = ordered(cs, g["p"].to_numpy())
        o = g.sort_values(["p", "smiles"], ascending=[False, True], kind="stable")
        r = np.flatnonzero(o["is_answer"].to_numpy())
        label[job] = {"n_candidates": len(g), "reached": bool(len(r)), "rank_by_p": int(r[0] + 1) if len(r) else 0,
                      "answer_combos": json.loads(o["combos"].iloc[r[0]]) if len(r) else [],
                      "answer_combos_all": sorted({c for x in o["combos"].iloc[r] for c in json.loads(x)}) if len(r) else []}
    masses = np.round(cands.loc[cands["job"].isin(need) & (cands["p"] >= thr), "mass"].to_numpy(), 6)
    t1 = time.time()
    win, pool_rows = pool_window(masses)
    log(f"pool rows near {len(set(masses)):,} candidate masses: {len(win):,} ({time.time() - t1:.0f} s)")
    rs = RowStructures(win["smiles"])
    forbidden = frozenset(hidden_candidate_keys(1, "class3"))
    by_name = {c.name: c for c in conditions}
    chosen = {}
    for r in jobs.itertuples(index=False):
        cond = by_name[r.condition]
        f = a.at[r.molecule_id, "fp"]
        rh = row_hidden_fn(cond, fp64(f[None, :])[0] if f is not None else None, a.at[r.molecule_id, "scaffold"], rs)
        chosen[(r.molecule_id, r.condition)] = select_radius(scored.get(r.job, []), thr, len(slots), pool_rows, forbidden, rh)
    smi = sorted({c.smiles for v in chosen.values() for c in v} | set(ans["smiles"]))
    t2 = time.time()
    kc = BS.keys_and_compositions(smi, processes=len(os.sched_getaffinity(0)))
    log(f"scorer keys of {len(smi):,} SMILES ({time.time() - t2:.0f} s)")
    rows = []
    for r in jobs.itertuples(index=False):
        ch = chosen[(r.molecule_id, r.condition)]
        acc = [kc[s] for s in BS.split_guesses(a.at[r.molecule_id, "smiles"]) if kc[s][0] is not None]
        rr, slot = reciprocal_rank([kc[c.smiles] for c in ch], acc, slots)
        lab = label.get(r.job, {"n_candidates": 0, "reached": False, "rank_by_p": 0, "answer_combos": [], "answer_combos_all": []})
        rows.append({"molecule_id": r.molecule_id, "condition": r.condition, "job": r.job, "n_deep": r.n_deep, "hidden_in_deep": r.hidden_in_deep,
                     "n_analogues": r.n_analogues, "n_relatives": r.n_relatives, "truncated_20": r.truncated_20, "truncated_100": r.truncated_100,
                     "n_candidates": lab["n_candidates"], "reached": lab["reached"], "rank_by_p": lab["rank_by_p"],
                     "answer_combos": json.dumps(lab["answer_combos_all"]), "inserted": len(ch), "rr": rr, "slot": slot})
    return pd.DataFrame(rows)


def boot_index(n: int, seed: int = SEED, b: int = BOOT) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, (b, n))


def ci(v: np.ndarray) -> list:
    v = v[np.isfinite(v)]
    return [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])] if len(v) else [None, None]


def summarize(pm: pd.DataFrame, oracle: pd.DataFrame | None, nov: pd.DataFrame | None, conditions) -> dict:
    """Per group and condition: the readings with 95 % bootstrap intervals over molecules (BOOT resamples, seed SEED, the
    same resamples for every condition, so each molecule's readings stay paired), and the differences against exact."""
    from benchmark.class3_radius.novelty import distribution
    ids = np.array(sorted(pm["molecule_id"].unique()))
    masks = group_masks(ids)
    names = [c.name for c in conditions]
    piv = {col: pm.pivot(index="molecule_id", columns="condition", values=col).reindex(index=ids, columns=names)
           for col in ("rr", "reached", "rank_by_p", "inserted", "truncated_20", "truncated_100", "hidden_in_deep", "n_relatives")}
    orc = oracle.pivot(index="molecule_id", columns="condition", values="reached").reindex(index=ids, columns=names).astype(float) if oracle is not None else None
    out = {}
    for g in GROUPS:
        k = masks[g]
        n = int(k.sum())
        idx = boot_index(n)
        rr = piv["rr"].to_numpy(np.float64)[k]
        reach = piv["reached"].to_numpy(np.float64)[k]
        rank = piv["rank_by_p"].to_numpy(np.float64)[k]
        inv = np.where(rank > 0, 1.0 / np.maximum(rank, 1), 0.0)
        first = (rank == 1).astype(float)
        ins = (piv["inserted"].to_numpy(np.float64)[k] > 0).astype(float)
        orr = orc.to_numpy(np.float64)[k] if orc is not None else None
        B = {"mrr": rr[idx].mean(axis=1), "reach": reach[idx].mean(axis=1), "inserted": ins[idx].mean(axis=1)}
        with np.errstate(invalid="ignore", divide="ignore"):
            B["rank_given_reach"] = (inv[idx] * reach[idx]).sum(axis=1) / reach[idx].sum(axis=1)
            B["first_given_reach"] = (first[idx] * reach[idx]).sum(axis=1) / reach[idx].sum(axis=1)
        if orr is not None:
            B["oracle_reach"] = orr[idx].mean(axis=1)
        e = names.index("exact")
        out[g] = {"n": n}
        for j, c in enumerate(names):
            d = {"mrr": round(float(rr[:, j].mean()), 4), "mrr_ci95": ci(B["mrr"][:, j]),
                 "reach": int(reach[:, j].sum()), "reach_share": round(float(reach[:, j].mean()), 4), "reach_ci95": ci(B["reach"][:, j]),
                 "rank_given_reach": round(float(inv[:, j][reach[:, j] > 0].mean()), 4) if reach[:, j].sum() else None,
                 "rank_given_reach_ci95": ci(B["rank_given_reach"][:, j]),
                 "first_given_reach": round(float(first[:, j][reach[:, j] > 0].mean()), 4) if reach[:, j].sum() else None,
                 "inserted_share": round(float(ins[:, j].mean()), 4),
                 "answer_at_slot": {str(s): int((piv["rr"].to_numpy()[k][:, j] == 1.0 / s).sum()) for s in (2, 5, 10)},
                 "truncated_20": int(piv["truncated_20"].to_numpy()[k][:, j].sum()), "truncated_100": int(piv["truncated_100"].to_numpy()[k][:, j].sum()),
                 "hidden_in_deep_median": float(np.median(piv["hidden_in_deep"].to_numpy(np.float64)[k][:, j]))}
            if orr is not None:
                d["oracle_reach"] = int(np.nansum(orr[:, j]))
                d["oracle_reach_share"] = round(float(np.nanmean(orr[:, j])), 4)
                d["oracle_reach_ci95"] = ci(B["oracle_reach"][:, j])
            if c != "exact":
                d["vs_exact"] = {}
                for m in [x for x in ("mrr", "reach", "rank_given_reach", "oracle_reach") if x in B]:
                    base = {"mrr": rr, "reach": reach, "oracle_reach": orr}.get(m)
                    point = (float(np.nanmean(base[:, j]) - np.nanmean(base[:, e])) if base is not None
                             else (d["rank_given_reach"] or np.nan) - (out[g]["exact"]["rank_given_reach"] or np.nan))
                    diff = B[m][:, j] - B[m][:, e]
                    d["vs_exact"][m] = {"difference": round(float(point), 4), "ci95": ci(diff)}
                with np.errstate(invalid="ignore", divide="ignore"):
                    surv = B["mrr"][:, j] / B["mrr"][:, e]
                d["vs_exact"]["mrr_retained"] = {"ratio": round(float(rr[:, j].mean() / rr[:, e].mean()), 4) if rr[:, e].mean() > 0 else None, "ci95": ci(surv)}
            if nov is not None:
                nv = nov[nov["condition"] == c].set_index("qid").reindex(ids[k])
                d["novelty"] = {"nn_lib": distribution(nv["nn_lib"]), "nn_poolA": distribution(nv["nn_poolA"]),
                                "scaffold_seen": {s: int((nv["scaffold_seen"] == s).sum()) for s in ("seen", "unseen", "acyclic", "unreadable")}}
            out[g][c] = d
    return out


def families(pm: pd.DataFrame, conditions) -> dict:
    """Per edit family (predict/class3/edits.json; a pair counts for both its families): the dev molecules whose answer
    a candidate of that family reaches, per condition, and the share kept against exact."""
    edits = json.loads((ROOT / "predict" / "class3" / "edits.json").read_text())["edits"]
    fam = {e["name"]: e["family"] for e in edits}
    names = [c.name for c in conditions]
    count = {}
    for r in pm[pm["reached"]].itertuples(index=False):
        fs = {fam.get(e, e) for combo in json.loads(r.answer_combos) for e in combo.split(" + ")}
        for f in fs:
            count.setdefault(f, {c: 0 for c in names})[r.condition] += 1
    out = {}
    for f, v in sorted(count.items(), key=lambda kv: -kv[1]["exact"]):
        out[f] = {"molecules": v, "kept": {c: round(v[c] / v["exact"], 3) if v["exact"] else None for c in names if c != "exact"}}
    return out


def exact_check(summary: dict) -> dict:
    rec = json.loads(RECORDED.read_text())
    want = {"all": rec["readings"]["class 3, dev"]["with"], "would-be A": rec["readings"]["class 3, would-be A"]["with"],
            "would-be B": rec["readings"]["class 3, would-be B"]["with"], "would-be 3": rec["readings"]["class 3, would-be 3"]["with"]}
    checks = {}
    for g in GROUPS:
        got = summary[g]["exact"]
        checks[g] = {"mrr": got["mrr"], "recorded_mrr": want[g], "mrr_ok": abs(got["mrr"] - want[g]) <= TOLERANCE["mrr"][g] + 1e-9,
                     "reach": got["reach"], "recorded_reach": RECORDED_REACH[g], "reach_ok": abs(got["reach"] - RECORDED_REACH[g]) <= TOLERANCE["reach_molecules"]}
        if g != "all":
            y = rec["yield"][g]
            checks[g]["answer_at_slot"] = got["answer_at_slot"]
            checks[g]["recorded_answer_at_slot"] = y["answer_at_slot"]
            checks[g]["inserted"] = int(round(got["inserted_share"] * got_n(summary, g)))
            checks[g]["recorded_inserted"] = y["inserted"]
    checks["pass"] = all(v["mrr_ok"] and v["reach_ok"] for v in checks.values() if isinstance(v, dict))
    checks["tolerance"] = TOLERANCE
    return checks


def got_n(summary: dict, g: str) -> int:
    return summary[g]["n"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=["exact", "all"], required=True)
    args = ap.parse_args()
    from benchmark.class3_radius.core import BY_NAME, CONDITIONS
    from benchmark.class3_radius.structures import answers_t1
    from benchmark.conditions import hidden_candidate_keys
    from rankers.common import git_commit, log
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "exact":
        conditions = [BY_NAME["exact"]]
    else:
        chk = OUT / "exact_check.json"
        if not chk.exists() or not json.loads(chk.read_text())["checks"]["pass"]:
            raise SystemExit("the exact check has not passed: experiment 1 reports the discrepancy instead (PREREGISTRATION.md)")
        conditions = list(CONDITIONS)
    pm = per_molecule(conditions, log)
    oracle = pd.read_parquet(BUILD / "oracle.parquet") if (BUILD / "oracle.parquet").exists() else None
    nov = pd.read_parquet(BUILD / "novelty_t1.parquet") if (BUILD / "novelty_t1.parquet").exists() else None
    if oracle is not None:
        oracle = oracle[oracle["condition"].isin([c.name for c in conditions])]
    s = summarize(pm, oracle, nov, conditions)
    doc = {"git_commit": git_commit(), "stage": args.stage, "set": "tier 1 dev set (rankers.realistic.dev_mask; the final slice never read)",
           "model": str(MODEL.relative_to(ROOT)), "rule": json.loads(RECORDED.read_text())["rule"], "bootstrap": {"resamples": BOOT, "seed": SEED, "unit": "molecule"},
           "conditions": [c.name for c in conditions], "summary": s}
    if args.stage == "exact":
        ans = answers_t1()
        doc["checks"] = exact_check(s)
        doc["base_length"] = base_length(ans, frozenset(hidden_candidate_keys(1, "class3")))
        out = OUT / "exact_check.json"
        if out.exists():
            raise SystemExit(f"completed evidence already exists: {out}")
        out.write_text(json.dumps(doc, indent=1) + "\n")
        log(f"exact check: pass {doc['checks']['pass']}; {json.dumps(doc['checks'])}")
    else:
        doc["families"] = families(pm, conditions)
        short = json.loads((OUT / "exact_check.json").read_text())["base_length"]["molecules_below_50"]
        hit = pm[pm["molecule_id"].isin(short) & (pm["rr"] > 0)]
        doc["short_base_lists"] = {"molecules_below_50_keys": len(short), "answers_put_in_among_them": hit[["molecule_id", "condition", "slot"]].to_dict("records")}
        out = OUT / "readings.json"
        if out.exists():
            raise SystemExit(f"completed evidence already exists: {out}")
        pm.to_parquet(OUT / "per_molecule.parquet", index=False)
        if nov is not None:
            nov[nov["qid"].isin(set(pm["molecule_id"]))].to_parquet(OUT / "novelty_per_molecule.parquet", index=False)
        if oracle is not None:
            oracle.to_parquet(OUT / "oracle_per_molecule.parquet", index=False)
        doc["seconds"] = round(time.time() - t0, 1)
        out.write_text(json.dumps(doc, indent=1) + "\n")
        log(f"wrote {out}")


if __name__ == "__main__":
    main()
