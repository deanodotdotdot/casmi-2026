"""The pre-registered readings on tier 1's dev set (results/rankers/class3_isdbref/PREREGISTRATION.md), with the radius
tool's arithmetic (benchmark/class3_radius/read1.py: the rule of read_c3.json, core.select_radius with the standard
forbidden keys and the radius-hidden pool rows, core.reciprocal_rank on the competition scorer's keys).

  --stage check   R1: arm 0's tables under the registered predict/class3/channel_c3.json against the radius tool's
                  per-molecule readings (results/evaluation/class3-radius/exp1/per_molecule.parquet) at exact and r0.7;
                  R3: the same tables under arm 0's refitted model. Writes repro_check.json (never overwritten).
  --stage read    (needs a passed check) arm 0 (refit), arm 1 (refit) and arm 1's tables under the registered model, each
                  condition and group; paired arm 1 minus arm 0 differences; oracle reach (oracle.py); nn_lib; the answers
                  reached through ISDB relatives only. Writes readings.json, per_molecule.parquet (never overwritten).
  --stage class1  the cost proxy: the share of dev molecules taking candidates under the class-1 mask, per arm
                  (class1.json).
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

from rankers.class3_isdbref import BUILD, RESULTS, ROOT  # noqa: E402

RADIUS = ROOT / "results" / "evaluation" / "class3-radius" / "exp1"
RECORDED = ROOT / "results" / "rankers" / "class3" / "read_c3.json"
REGISTERED = ROOT / "predict" / "class3" / "channel_c3.json"
CONDITIONS = ("exact", "r0.7")
GROUPS = ("all", "would-be A", "would-be B", "would-be 3")
TOLERANCE = {"mrr": {"all": 0.0010, "would-be A": 0.0020, "would-be B": 0.0025, "would-be 3": 0.0010}, "reach_molecules": 3}
BOOT, SEED = 2000, 0


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def model_doc(name: str) -> dict:
    p = REGISTERED if name == "registered" else BUILD / "models" / f"channel_{name}.json"
    return json.loads(p.read_text())


def table(condition: str, arm: int) -> pd.DataFrame:
    return pd.read_parquet(BUILD / f"cands_t1_{condition}_arm{arm}.parquet")


class Reader:
    """The rule, the answers, the pool rows near the candidates, the scorer's keys: shared by every (arm, model)."""

    def __init__(self, tables: dict, docs: dict):
        from benchmark import scorer as BS
        from benchmark.class3_radius.read1 import RowStructures, pool_window
        from benchmark.class3_radius.structures import answers_t1
        from benchmark.conditions import hidden_candidate_keys
        from rankers.class3_isdbref.fit import proba
        BS.KEY_CACHE = BUILD / "key_cache.parquet"  # a private copy (the shared one is read only)
        self.BS = BS
        rule = json.loads(RECORDED.read_text())["rule"]
        assert rule["gate_library"] is False
        self.slots, self.thr = tuple(rule["slots"]), float(rule["threshold"])
        self.rule = rule
        self.ans = answers_t1()
        self.a = self.ans.set_index("molecule_id")
        self.forbidden = frozenset(hidden_candidate_keys(1, "class3"))
        self.p = {}
        masses = set()
        for key, t in tables.items():  # key: (condition, arm, model)
            self.p[key] = proba(docs[key[2]], t)
            masses |= set(np.round(t.loc[self.p[key] >= self.thr, "mass"].to_numpy(), 6))
        t0 = time.time()
        win, self.pool_rows = pool_window(sorted(masses))
        self.rs = RowStructures(win["smiles"])
        log(f"pool rows near {len(masses):,} candidate masses: {len(win):,} ({time.time() - t0:.0f} s)")

    def per_molecule(self, t: pd.DataFrame, p: np.ndarray, condition: str) -> pd.DataFrame:
        from benchmark.class3_radius.core import BY_NAME, fp64, reciprocal_rank, select_radius
        from benchmark.class3_radius.read1 import row_hidden_fn
        from predict.class3.channel import ordered
        from rankers.class3.common import candidates_of
        from rankers.class3_isdbref.tables import FLAG
        cond = BY_NAME[condition]
        t = t.assign(p=p)
        scored, label = {}, {}
        for mid, g in t.groupby("molecule_id", sort=False):
            scored[mid] = ordered(candidates_of(g), g["p"].to_numpy())
            o = g.sort_values(["p", "smiles"], ascending=[False, True], kind="stable")
            r = np.flatnonzero(o["is_answer"].to_numpy())
            label[mid] = {"n_candidates": len(g), "reached": bool(len(r)), "rank_by_p": int(r[0] + 1) if len(r) else 0,
                          "answer_isdb_only": bool(len(r)) and bool((o[FLAG].to_numpy()[r] > 0).all()),
                          "isdb_only_candidates": int((g[FLAG] > 0).sum())}
        chosen = {}
        for mid in self.ans["molecule_id"]:
            f = self.a.at[mid, "fp"]
            rh = row_hidden_fn(cond, fp64(f[None, :])[0] if f is not None else None, self.a.at[mid, "scaffold"], self.rs)
            chosen[mid] = select_radius(scored.get(mid, []), self.thr, len(self.slots), self.pool_rows, self.forbidden, rh)
        smi = sorted({c.smiles for v in chosen.values() for c in v} | set(self.ans["smiles"]))
        kc = self.BS.keys_and_compositions(smi, processes=len(os.sched_getaffinity(0)))
        rows = []
        empty = {"n_candidates": 0, "reached": False, "rank_by_p": 0, "answer_isdb_only": False, "isdb_only_candidates": 0}
        for mid in self.ans["molecule_id"]:
            ch = chosen[mid]
            acc = [kc[s] for s in self.BS.split_guesses(self.a.at[mid, "smiles"]) if kc[s][0] is not None]
            rr, slot = reciprocal_rank([kc[c.smiles] for c in ch], acc, self.slots)
            rows.append({"molecule_id": mid, "condition": condition, **label.get(mid, empty), "inserted": len(ch), "rr": rr, "slot": slot})
        return pd.DataFrame(rows)


def group_masks(ids) -> dict:
    from benchmark.class3_radius.read1 import group_masks as gm
    return gm(ids)


def ci(v) -> list:
    from benchmark.class3_radius.read1 import ci as c
    return c(np.asarray(v, np.float64))


def readings(pm: pd.DataFrame, oracle: pd.DataFrame | None, idx_of: dict) -> dict:
    """One arm and condition: per group the readings with 95 % bootstrap intervals (the shared resamples idx_of[group])."""
    ids = np.array(sorted(pm["molecule_id"]))
    d = pm.set_index("molecule_id").reindex(ids)
    masks = group_masks(ids)
    out = {}
    for g in GROUPS:
        k = masks[g]
        idx = idx_of[g]
        rr = d["rr"].to_numpy(np.float64)[k]
        reach = d["reached"].to_numpy(np.float64)[k]
        rank = d["rank_by_p"].to_numpy(np.float64)[k]
        inv = np.where(rank > 0, 1.0 / np.maximum(rank, 1), 0.0)
        ins = (d["inserted"].to_numpy(np.float64)[k] > 0).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            rgr = (inv[idx] * reach[idx]).sum(axis=1) / reach[idx].sum(axis=1)
        r = {"n": int(k.sum()), "mrr": round(float(rr.mean()), 4), "mrr_ci95": ci(rr[idx].mean(axis=1)),
             "reach": int(reach.sum()), "reach_share": round(float(reach.mean()), 4), "reach_ci95": ci(reach[idx].mean(axis=1)),
             "rank_given_reach": round(float(inv[reach > 0].mean()), 4) if reach.sum() else None, "rank_given_reach_ci95": ci(rgr),
             "first_given_reach": round(float((rank[reach > 0] == 1).mean()), 4) if reach.sum() else None,
             "inserted_share": round(float(ins.mean()), 4), "inserted_ci95": ci(ins[idx].mean(axis=1)),
             "answer_at_slot": {str(s): int((rr == 1.0 / s).sum()) for s in (2, 5, 10)},
             "reached_isdb_only": int(d["answer_isdb_only"].to_numpy(bool)[k].sum())}
        if oracle is not None:
            o = oracle.set_index("molecule_id")["reached"].reindex(ids).to_numpy(np.float64)[k]
            r.update({"oracle_reach": int(np.nansum(o)), "oracle_reach_share": round(float(np.nanmean(o)), 4), "oracle_reach_ci95": ci(o[idx].mean(axis=1))})
        out[g] = r
    return out


def paired(pm1: pd.DataFrame, pm0: pd.DataFrame, o1, o0, idx_of: dict) -> dict:
    """Arm 1 minus arm 0 per group: point and 95 % interval over the shared molecule resamples."""
    ids = np.array(sorted(pm0["molecule_id"]))
    d1, d0 = pm1.set_index("molecule_id").reindex(ids), pm0.set_index("molecule_id").reindex(ids)
    masks = group_masks(ids)
    out = {}
    for g in GROUPS:
        k, idx = masks[g], idx_of[g]
        res = {}
        cols = {"mrr": lambda d: d["rr"].to_numpy(np.float64), "reach": lambda d: d["reached"].to_numpy(np.float64),
                "inserted_share": lambda d: (d["inserted"].to_numpy(np.float64) > 0).astype(float)}
        for name, f in cols.items():
            a, b = f(d1)[k], f(d0)[k]
            res[name] = {"difference": round(float(a.mean() - b.mean()), 4), "ci95": ci(a[idx].mean(axis=1) - b[idx].mean(axis=1))}
        res["reach_molecules"] = {"arm1": int(d1["reached"].to_numpy(bool)[k].sum()), "arm0": int(d0["reached"].to_numpy(bool)[k].sum()),
                                  "gained": int((d1["reached"].to_numpy(bool) & ~d0["reached"].to_numpy(bool))[k].sum()),
                                  "lost": int((~d1["reached"].to_numpy(bool) & d0["reached"].to_numpy(bool))[k].sum())}
        rr1, rr0 = d1["rr"].to_numpy(np.float64)[k], d0["rr"].to_numpy(np.float64)[k]
        res["mrr_molecules"] = {"higher": int((rr1 > rr0).sum()), "lower": int((rr1 < rr0).sum())}
        r1, r0 = d1["reached"].to_numpy(np.float64)[k], d0["reached"].to_numpy(np.float64)[k]
        i1 = np.where(d1["rank_by_p"].to_numpy(np.float64)[k] > 0, 1.0 / np.maximum(d1["rank_by_p"].to_numpy(np.float64)[k], 1), 0.0)
        i0 = np.where(d0["rank_by_p"].to_numpy(np.float64)[k] > 0, 1.0 / np.maximum(d0["rank_by_p"].to_numpy(np.float64)[k], 1), 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            b1 = (i1[idx] * r1[idx]).sum(axis=1) / r1[idx].sum(axis=1)
            b0 = (i0[idx] * r0[idx]).sum(axis=1) / r0[idx].sum(axis=1)
        p1 = i1[r1 > 0].mean() if r1.sum() else np.nan
        p0 = i0[r0 > 0].mean() if r0.sum() else np.nan
        res["rank_given_reach"] = {"difference": round(float(p1 - p0), 4), "ci95": ci(b1 - b0)}
        if o1 is not None and o0 is not None:
            a = o1.set_index("molecule_id")["reached"].reindex(ids).to_numpy(np.float64)[k]
            b = o0.set_index("molecule_id")["reached"].reindex(ids).to_numpy(np.float64)[k]
            res["oracle_reach"] = {"difference": round(float(a.mean() - b.mean()), 4), "ci95": ci(a[idx].mean(axis=1) - b[idx].mean(axis=1)),
                                   "arm1": int(a.sum()), "arm0": int(b.sum())}
        out[g] = res
    return out


def boot(ids) -> dict:
    """The shared resamples per group: 2,000 resamples of the group's molecules, seed 0 (read1.boot_index)."""
    from benchmark.class3_radius.read1 import boot_index
    masks = group_masks(np.array(sorted(ids)))
    return {g: boot_index(int(m.sum())) for g, m in masks.items() if g in GROUPS}


def compare_radius(pm: pd.DataFrame, condition: str) -> dict:
    """A per-molecule reading against the radius tool's committed one."""
    ref = pd.read_parquet(RADIUS / "per_molecule.parquet")
    ref = ref[ref["condition"] == condition].set_index("molecule_id")
    d = pm.set_index("molecule_id").reindex(ref.index)
    masks = group_masks(np.array(ref.index))
    out = {}
    for g in GROUPS:
        k = masks[g]
        a, b = d["rr"].to_numpy(np.float64)[k], ref["rr"].to_numpy(np.float64)[k]
        ra, rb = d["reached"].to_numpy(bool)[k], ref["reached"].to_numpy(bool)[k]
        out[g] = {"mrr": round(float(a.mean()), 4), "radius_mrr": round(float(b.mean()), 4), "mrr_ok": bool(abs(a.mean() - b.mean()) <= TOLERANCE["mrr"][g] + 1e-9),
                  "reach": int(ra.sum()), "radius_reach": int(rb.sum()), "reach_ok": bool(abs(int(ra.sum()) - int(rb.sum())) <= TOLERANCE["reach_molecules"]),
                  "molecules_rr_differs": int((a != b).sum()), "molecules_reach_differs": int((ra != rb).sum()),
                  "molecules_rank_differs": int((d["rank_by_p"].to_numpy()[k] != ref["rank_by_p"].to_numpy()[k]).sum()),
                  "molecules_inserted_differs": int((d["inserted"].to_numpy()[k] != ref["inserted"].to_numpy()[k]).sum())}
    out["pass"] = all(v["mrr_ok"] and v["reach_ok"] for v in out.values())
    return out


def stage_check() -> dict:
    from rankers.common import git_commit
    from rankers.class3_isdbref.fit import proba
    out_path = RESULTS / "repro_check.json"
    if out_path.exists():
        raise SystemExit(f"completed evidence already exists: {out_path}")
    t0 = time.time()
    docs = {"registered": model_doc("registered"), "arm0": model_doc("arm0")}
    tables = {(c, 0, m): table(c, 0) for c in CONDITIONS for m in docs}
    R = Reader(tables, docs)
    doc = {"git_commit": git_commit(), "tolerance": TOLERANCE, "rule": R.rule}
    # the table P of the channel's own ChannelModel equals fit.proba's arithmetic (registered model)
    from predict.class3.channel import FEATURES, ChannelModel
    from rankers.class3.common import candidates_of
    cm = ChannelModel.read(REGISTERED)
    for c in CONDITIONS:
        t = tables[(c, 0, "registered")]
        p_cm = cm.proba(t[list(FEATURES)].to_numpy(np.float64), candidates_of(t))
        doc[f"channelmodel_vs_proba_{c}"] = float(np.abs(p_cm - R.p[(c, 0, "registered")]).max()) if len(t) else 0.0
        doc[f"refit_vs_registered_p_{c}"] = {"max_abs": float(np.abs(R.p[(c, 0, "arm0")] - R.p[(c, 0, "registered")]).max()),
                                             "mean_abs": float(np.abs(R.p[(c, 0, "arm0")] - R.p[(c, 0, "registered")]).mean()), "rows": len(t)}
        for name, m in (("R1_registered", "registered"), ("R3_refit_arm0", "arm0")):
            pm = R.per_molecule(t, R.p[(c, 0, m)], c)
            doc.setdefault(name, {})[c] = compare_radius(pm, c)
    doc["pass"] = all(doc[n][c]["pass"] for n in ("R1_registered", "R3_refit_arm0") for c in CONDITIONS)
    doc["seconds"] = round(time.time() - t0, 1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=1) + "\n")
    log(f"check: pass {doc['pass']}")
    return doc


def nn_isdb(conditions) -> pd.DataFrame:
    """Information: per dev molecule and condition the nearest visible ISDB structure's Tanimoto to the answer."""
    from benchmark.class3_radius.core import fp64, popcount64, tanimoto_one
    from benchmark.class3_radius.structures import answers_t1
    from rankers.class3_isdbref.hiding import class3_hidden_rows, hidden_keys, visible_rows
    from rankers.class3_isdbref.references import Refs
    refs = Refs()
    base = class3_hidden_rows(refs.molecule_key, refs.ik14, hidden_keys(1))
    B, pop = fp64(refs.fp), None
    pop = popcount64(B)
    rows = []
    for mid, f in zip(*answers_t1()[["molecule_id", "fp"]].to_numpy().T):
        if f is None:
            for c in conditions:
                rows.append((mid, c, np.nan))
            continue
        sim = tanimoto_one(fp64(f[None, :])[0], B, pop)
        for c in conditions:
            v = visible_rows(refs, base, f, 0.7, pop, B) if c == "r0.7" else ~base
            rows.append((mid, c, float(sim[v].max()) if v.any() else np.nan))
    return pd.DataFrame(rows, columns=["qid", "condition", "nn_isdb"])


def stage_read() -> dict:
    from benchmark.class3_radius.novelty import distribution
    from rankers.common import git_commit
    chk = RESULTS / "repro_check.json"
    if not chk.exists() or not json.loads(chk.read_text())["pass"]:
        raise SystemExit("the reproduction check has not passed: the pre-registered fallback applies (report the discrepancy)")
    out_path = RESULTS / "readings.json"
    if out_path.exists():
        raise SystemExit(f"completed evidence already exists: {out_path}")
    t0 = time.time()
    docs = {"arm0": model_doc("arm0"), "arm1": model_doc("arm1"), "registered": model_doc("registered")}
    plan = [("arm0", 0, "arm0"), ("arm1", 1, "arm1"), ("registered_on_arm1", 1, "registered")]
    tables = {(c, arm, m): table(c, arm) for c in CONDITIONS for _, arm, m in plan}
    R = Reader(tables, docs)
    ids = list(R.ans["molecule_id"])
    idx_of = boot(ids)
    oracle0 = pd.read_parquet(RADIUS / "oracle_per_molecule.parquet")
    oracle1 = pd.read_parquet(BUILD / "oracle_arm1.parquet") if (BUILD / "oracle_arm1.parquet").exists() else None
    nov = pd.read_parquet(RADIUS / "novelty_per_molecule.parquet")
    nni = nn_isdb(CONDITIONS)
    doc = {"git_commit": git_commit(), "set": "tier 1 dev set (rankers.realistic.dev_mask; the final slice never read)", "rule": R.rule,
           "bootstrap": {"resamples": BOOT, "seed": SEED, "unit": "molecule", "shared_by": "every arm and condition"},
           "models": {k: str((REGISTERED if k == "registered" else BUILD / "models" / f"channel_{k}.json").relative_to(ROOT)) for k in docs},
           "readings": {}, "paired_arm1_minus_arm0": {}, "registered_on_arm1_minus_arm0": {}, "novelty": {}}
    pms = []
    for c in CONDITIONS:
        pm = {}
        for name, arm, m in plan:
            pm[name] = R.per_molecule(tables[(c, arm, m)], R.p[(c, arm, m)], c)
            pms.append(pm[name].assign(arm=name))
        o0 = oracle0[oracle0["condition"] == c][["molecule_id", "reached"]]
        o1 = oracle1[oracle1["condition"] == c][["molecule_id", "reached"]] if oracle1 is not None else None
        doc["readings"][c] = {"arm0": readings(pm["arm0"], o0, idx_of), "arm1": readings(pm["arm1"], o1, idx_of),
                              "registered_on_arm1": readings(pm["registered_on_arm1"], o1, idx_of)}
        doc["paired_arm1_minus_arm0"][c] = paired(pm["arm1"], pm["arm0"], o1, o0, idx_of)
        doc["registered_on_arm1_minus_arm0"][c] = paired(pm["registered_on_arm1"], pm["arm0"], None, None, idx_of)
        masks = group_masks(np.array(sorted(ids)))
        nv = nov[nov["condition"] == c].set_index("qid").reindex(sorted(ids))
        ni = nni[nni["condition"] == c].set_index("qid").reindex(sorted(ids))
        union = np.fmax(nv["nn_lib"].to_numpy(np.float64), ni["nn_isdb"].to_numpy(np.float64))
        doc["novelty"][c] = {g: {"nn_lib": distribution(nv["nn_lib"][masks[g]]), "nn_isdb_visible": distribution(ni["nn_isdb"][masks[g]]),
                                 "nn_library_or_isdb": distribution(pd.Series(union[masks[g]]))} for g in GROUPS}
    p = doc["paired_arm1_minus_arm0"]
    doc["bar"] = {"mrr_exact_positive": p["exact"]["all"]["mrr"]["difference"] > 0, "mrr_r07_positive": p["r0.7"]["all"]["mrr"]["difference"] > 0,
                  "mrr_r07_lower_limit_above_0": (p["r0.7"]["all"]["mrr"]["ci95"][0] or 0) > 0,
                  "reach_r07_higher": doc["readings"]["r0.7"]["arm1"]["all"]["reach"] > doc["readings"]["r0.7"]["arm0"]["all"]["reach"]}
    doc["bar"]["worth_a_follow_up"] = all(doc["bar"].values())
    allpm = pd.concat(pms, ignore_index=True)
    allpm.to_parquet(RESULTS / "per_molecule.parquet", index=False)
    nni.to_parquet(RESULTS / "nn_isdb_per_molecule.parquet", index=False)
    doc["seconds"] = round(time.time() - t0, 1)
    out_path.write_text(json.dumps(doc, indent=1) + "\n")
    log(f"read: bar {doc['bar']}")
    return doc


def stage_class1() -> dict:
    """The cost proxy: the share of dev molecules taking candidates under the class-1 mask (no forbidden keys: the
    pool's own rows stay the pool's), per arm with its refitted model."""
    from rankers.common import git_commit
    from predict.class3.channel import ordered, select
    from predict.class3.generate import pool_rows_near
    from rankers.class3.common import candidates_of
    from rankers.class3_isdbref import inp
    from rankers.class3_isdbref.fit import proba
    out_path = RESULTS / "class1.json"
    if out_path.exists():
        raise SystemExit(f"completed evidence already exists: {out_path}")
    rule = json.loads(RECORDED.read_text())["rule"]
    thr, n = float(rule["threshold"]), len(rule["slots"])
    from benchmark.class3_radius.structures import answers_t1
    ids = np.array(sorted(answers_t1()["molecule_id"]))
    masks = group_masks(ids)
    idx_of = boot(ids)
    doc = {"git_commit": git_commit(), "rule": rule, "condition": "class1 (tier 1 dev; library: class-1 visible rows; ISDB: every row)"}
    took = {}
    for arm in (0, 1):
        t = pd.read_parquet(BUILD / f"cands_t1_class1_arm{arm}.parquet")
        p = proba(model_doc(f"arm{arm}"), t)
        masses = sorted(set(np.round(t.loc[p >= thr, "mass"].to_numpy(), 6)))
        rows = pool_rows_near(inp("build/pool/pool.parquet"), masses)
        t = t.assign(p=p)
        chosen = {mid: select(ordered(candidates_of(g), g["p"].to_numpy()), thr, n, rows) for mid, g in t.groupby("molecule_id", sort=False)}
        took[arm] = np.array([len(chosen.get(m, [])) > 0 for m in ids], float)
    for g in GROUPS:
        k, idx = masks[g], idx_of[g]
        a, b = took[1][k], took[0][k]
        doc[g] = {"n": int(k.sum()), "arm0_share": round(float(b.mean()), 4), "arm1_share": round(float(a.mean()), 4),
                  "difference": round(float(a.mean() - b.mean()), 4), "ci95": ci(a[idx].mean(axis=1) - b[idx].mean(axis=1))}
    out_path.write_text(json.dumps(doc, indent=1) + "\n")
    log(f"class1: {json.dumps({g: doc[g] for g in GROUPS})}")
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=["check", "read", "class1"], required=True)
    a = ap.parse_args()
    {"check": stage_check, "read": stage_read, "class1": stage_class1}[a.stage]()


if __name__ == "__main__":
    main()
