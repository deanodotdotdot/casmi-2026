"""Pools, evaluation table, symmetry/leakage audit and hit tables of the condition-symmetric two-hop pools.

By default it reads only this experiment's own build outputs (dev_2_3 cohort only) and the saved parity record
`archive_parity.json`, under `ReadGuard` (receipt `read_guard_report.json`). Answer keys enter only the separate
evaluation table and the audits; the pool parquet carries no label or identity of the answer.

`--archive-parity` recomputes `archive_parity.json` from the archived Big 1B record. That record is MIXED: it also
holds dev04 anchor molecules of sealed clusters. The flag reads it line by line and parses only lines whose
molecule_id is in the cohort, but the gzip stream of the whole file is still decompressed. It is off by default.

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big1b_sym_pools/report.py [--archive-parity]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import subprocess
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.results.w16_big1b_sym_pools.sym_pools import (CONDITIONS, FOLDS, HERE, HIT_KS, WORK, dump,  # noqa: E402
                                                            guard_for)

ARCHIVE = ROOT / "pipeline/results/w16_big1_unfilt_2hop/generation_spectral.jsonl.gz"
PARITY = HERE / "archive_parity.json"
PARITY_DISCLOSURE = (
    "The archived Big 1B record is mixed: besides the 1,175 dev_2_3 queries it holds dev04 anchor molecules of "
    "sealed clusters. The first parity cross-check (report.py at 1a2565c2, and inline development checks) "
    "deserialized every record of it before filtering in_dev23, and also loaded Big 1B's mixed-cohort blind-formula "
    "cache (cache/formulas.json). Those reads are outside pool construction and fed no pool, score or parent; "
    "zero sealed-cluster reads is NOT claimed for them. A rerun with --archive-parity decompresses the whole file but "
    "parses only cohort lines; the default report reads this saved record instead.")
_MID = re.compile(r'"molecule_id":\s*"([^"]+)"')
POOLS = WORK / "twohop_sym_pools_dev23.parquet"
EVAL = WORK / "twohop_sym_eval_dev23.parquet"
GROUPS = {"A_twins": "Cond_A", "A_noref": "Cond_A", "A_unannot": "Cond_A", "B_tier3a": "B_tier3a",
          "B_tier3b": "B_tier3b"}
DATASETS = {"boardsim dev_2_3": None, "Enveda natural products": "enveda_natural_products",
            "TIMS Bench plant standards": "timsbench_plant_standards"}
# Columns of the pool parquet that the placer's `PluginCandidate.from_mapping` reads (the others are bookkeeping).
PLUGIN_COLS = ("key", "smiles", "formula_key", "formula_llr", "gen_h1_z", "gen_h2", "parent_modcos",
               "parent_n_matched", "n_routes", "min_parent_rank", "edit_hops")
ROW_STATS = ("gen_h1_z", "gen_h2", "parent_modcos", "parent_n_matched", "edit_hops", "min_parent_rank", "n_routes",
             "formula_llr", "formula_rank")


def load(name):
    with gzip.open(WORK / name, "rt") as fh:
        return json.load(fh)


def load_runs():
    runs = {}
    with gzip.open(WORK / "runs.jsonl.gz", "rt") as fh:
        for line in fh:
            r = json.loads(line)
            runs[r["task_id"]] = r
    return runs


def auc(pos, neg):
    """Mann-Whitney AUC of separating two samples (0.5 = no shortcut)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank().to_numpy()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def cluster_ci(vals, clusters, n_boot=2000, seed=0):
    v = np.asarray(vals, float)
    cl = pd.Series(clusters).astype(str)
    codes, uniq = pd.factorize(cl)
    sums = np.bincount(codes, weights=v, minlength=len(uniq))
    cnts = np.bincount(codes, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        ix = rng.integers(0, len(uniq), len(uniq))
        boots.append(sums[ix].sum() / cnts[ix].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [round(100 * float(lo), 2), round(100 * float(hi), 2)]


def read_guard_summary(ids):
    """One receipt over the guarded stages: every read, its predicate and its row count, and the parity disclosure."""
    out = {"stages": {}, "cohort_ids": len(ids)}
    for st in ("prepare", "generate", "report"):
        d = json.loads((HERE / f"read_guard_{st}.json").read_text())
        reads = d["reads"]
        wide = [r for r in reads if r["predicate"] == "given" and "molecule_id" not in r["predicate_columns"]]
        out["stages"][st] = {
            "receipt": f"read_guard_{st}.json", "completed": d["completed"], "n_reads": len(reads),
            "casmi_files_read": d["casmi_files_read"], "sealed_1_3_read": d["sealed_1_3_read"],
            "external_check_rows_materialised": d["external_check_rows_materialised"],
            "denied_attempts": d["denied_attempts"], "n_development_ids": d["n_development_ids"],
            "reads_with_molecule_id_predicate": sum("molecule_id" in r["predicate_columns"] for r in reads),
            "reads_without_molecule_rows": sum(r["predicate"] == "no molecule columns" for r in reads),
            "fold_predicate_only_reads": [{"path": r["path"], "rows": r["rows"]} for r in wide]}
    out["manifest_read"] = {"path": "INPUTS/eval_boardsim_ac/timstof_np_expanded.parquet",
                            "predicate": [["is_dev04", "==", True], ["fold", "in", list(FOLDS)]], "rows": 2508,
                            "recorded_by_guard": False}
    out["zero_sealed_cluster_reads_claimed_for"] = ["prepare", "generate", "report (default, without --archive-parity)"]
    out["not_claimed_for"] = {"stage": "first archive parity cross-check (report.py at 1a2565c2 and inline checks)",
                              "inputs": ["pipeline/results/w16_big1_unfilt_2hop/generation_spectral.jsonl.gz",
                                         "w16_big1_unfilt_2hop/cache/formulas.json (Big 1B worktree)"],
                              "disclosure": PARITY_DISCLOSURE}
    out["note"] = ("Pool construction: two reads are wider than the cohort: the dev04 molecule-id list (molecule_id column only, 3,370 "
                   "rows) and the board structure manifest (2,508 dev04 structure rows, outside the guard's protected "
                   "roots, so not in its receipt). The dev_2_3 congener split must be computed over all dev04 "
                   "manifest rows, as in every boardsim_ac run. No candidate, channel, score, pool, parent or "
                   "spectrum row outside the 1,175 cohort ids was read: every such read carries the molecule_id "
                   "predicate and the context asserts its cube rows are a subset of the cohort.")
    return out


def compute_archive_parity(Q, plan, runs, evd, hits):
    """Opt-in (--archive-parity). Parses only cohort lines of the mixed archive; see PARITY_DISCLOSURE."""
    arch = {}
    with gzip.open(ARCHIVE, "rt") as fh:
        for line in fh:
            m = _MID.search(line)
            if not m or m.group(1) not in Q:
                continue
            r = json.loads(line)
            if r["in_dev23"]:
                arch[r["molecule_id"]] = r
    assert set(arch) == set(Q), "archived in_dev23 set differs from the canonical cohort"
    a3 = {m: r["arms"]["3"] for m, r in arch.items()}
    e3b = evd[evd.condition == "B_tier3b"].set_index("molecule_id")
    same_list = same_set100 = same_hits = 0
    mism = []
    for mid in Q:
        mk = [r["key"] for r in runs[plan[mid]["B_tier3b"]["task_id"]]["top100"]]
        ak = [r["key"] for r in a3[mid]["top100"]]
        same_list += mk == ak
        same_set100 += set(mk) == set(ak)
        rk = e3b.at[mid, "answer_rank"]
        mh = {k: bool(pd.notna(rk) and rk <= k) for k in (25, 50, 100)}
        same_hits += all(mh[k] == a3[mid]["hits"][str(k)] for k in (25, 50, 100))
        if mk != ak:
            mism.append(mid)
    return {"archived_record": str(ARCHIVE.relative_to(ROOT)), "n": len(Q),
            "archived_hit100": int(sum(a3[m]["hits"]["100"] for m in Q)),
            "archived_reach_3b": int(sum(arch[m]["baseline_3b"] for m in Q)),
            "archived_net_new100": int(sum(a3[m]["hits"]["100"] and not arch[m]["baseline_3b"] for m in Q)),
            "this_hit100": hits["B_tier3b"]["boardsim dev_2_3"]["hit100"],
            "this_net_new100": hits["B_tier3b"]["boardsim dev_2_3"]["net_new100"],
            "this_reach_3b": hits["B_tier3b"]["boardsim dev_2_3"]["reach1hop"],
            "identical_ranked_top100": int(same_list), "identical_top100_set": int(same_set100),
            "identical_hit25_50_100": int(same_hits),
            "reach1hop_flag_agreement_3b": int(sum(bool(arch[m]["baseline_3b"]) == bool(Q[m]["conditions"]["B_tier3b"]["reach_hit"]) for m in Q)),
            "reach1hop_flag_agreement_3a": int(sum(bool(arch[m]["baseline_3a"]) == bool(Q[m]["conditions"]["B_tier3a"]["reach_hit"]) for m in Q)),
            "mismatched_ranked_top100_ids": mism[:50], "read_disclosure": PARITY_DISCLOSURE}


def main(archive_parity=False):
    with guard_for("read_guard_report.json") as guard:
        with gzip.open(WORK / "prep.json.gz", "rt") as fh:
            guard.dev_ids = set(json.load(fh)["queries"])
        _main(archive_parity)
    dump(HERE / "read_guard.json", read_guard_summary(guard.dev_ids))  # after the report receipt is written


def _main(archive_parity):
    prep = load("prep.json.gz")
    plan = load("plan.json.gz")["plan"]
    runs = load_runs()
    Q = prep["queries"]
    assert len(Q) == 1175 and set(plan) == set(Q)
    rows, ev = [], []
    for mid, P in plan.items():
        q = Q[mid]
        truth = set(q["truth_keys"])
        for cond in CONDITIONS:
            pc = P[cond]
            run = runs[pc["task_id"]]
            par = {p["parent_key"]: p for p in pc["parents"]}
            ranked = run["top100"]
            for i, r in enumerate(ranked, 1):
                bp = par[r["best_parent_key"]]
                rows.append(dict(dataset=q["dataset"], molecule_id=mid, condition=cond, task_id=pc["task_id"],
                                 gen_rank=i, in_top25=i <= 25, key=r["key"], smiles=r["smiles"],
                                 formula_key=np.uint64(r["formula_key"]), formula_rank=int(r["formula_rank"]),
                                 formula_llr=float(r["formula_llr"]), gen_h1=float(r["h1"]),
                                 gen_h1_z=float(r["h1_z"]), gen_h2=float(r["h2"]), gen_h2_z=float(r["h2_z"]),
                                 gen_score=float(r["rank_score_combined"]), min_parent_rank=float(r["min_parent_rank"]),
                                 edit_hops=float(r["edit_hops"]), n_routes=float(r["n_routes"]),
                                 parent_modcos=float(bp["parent_modcos"]),
                                 parent_n_matched=float(bp["parent_n_matched"]), best_parent_key=r["best_parent_key"],
                                 route=r["source"]))
            keys = [r["key"] for r in ranked]
            rank = next((i for i, k in enumerate(keys, 1) if k in truth), None)
            h1keys = run["h1_top100_keys"]
            C = q["conditions"][cond]
            ev.append(dict(dataset=q["dataset"], molecule_id=mid, cluster_id=q["cluster_id"], fold=q["fold"],
                           condition=cond, task_id=pc["task_id"], n_generated=int(run["n_generated"]),
                           n_pool=len(keys), answer_rank=rank, answer_in_h1_top100=bool(truth & set(h1keys)),
                           reach1hop_hit=bool(C["reach_hit"]), n_reach1hop=int(C["n_reach"]),
                           answer_in_known=bool(C["truth_in_known"]), answer_in_shortlist=bool(C["truth_in_shortlist"]),
                           n_parents=len(pc["parents"]), n_deleted=int(pc["n_deleted"]),
                           n_formulas=len(pc["formulas"]), gen_seconds=float(run["gen_seconds"])))
    pools = pd.DataFrame(rows)
    evd = pd.DataFrame(ev)
    pools.to_parquet(POOLS, index=False)
    evd.to_parquet(EVAL, index=False)
    for k in ("is_truth", "truth_keys", "cluster_id", "fold", "answer_rank"):
        assert k not in pools.columns

    # ----------------------------------------------------------------------------- hit tables (Class 3A / 3B)
    hits = {}
    for cond in ("B_tier3a", "B_tier3b"):
        e = evd[evd.condition == cond]
        hits[cond] = {}
        for name, ds in DATASETS.items():
            x = e if ds is None else e[e.dataset == ds]
            r = x.answer_rank
            row = {"n": int(len(x))}
            for k in HIT_KS:
                row[f"hit{k}"] = int((r.notna() & (r <= k)).sum())
            row["reach1hop"] = int(x.reach1hop_hit.sum())
            for k in (25, 100):
                h = r.notna() & (r <= k)
                row[f"union{k}"] = int((h | x.reach1hop_hit).sum())
                nn = (h & ~x.reach1hop_hit).to_numpy(float)
                row[f"net_new{k}"] = int(nn.sum())
                row[f"net_new{k}_pp"] = round(100 * float(nn.mean()), 2) if len(x) else 0.0
                row[f"net_new{k}_pp_cluster_ci95"] = cluster_ci(nn, x.cluster_id) if len(x) else None
            hits[cond][name] = row

    if archive_parity:
        dump(PARITY, compute_archive_parity(Q, plan, runs, evd, hits))
    parity = json.loads(PARITY.read_text())
    parity["b_tier3b_formulas_equal_cond_a"] = int(sum(plan[m]["B_tier3b"]["formulas"] == plan[m]["A_twins"]["formulas"]
                                                      for m in Q))
    for k in ("hit100", "net_new100", "reach1hop"):
        assert parity[f"this_{k if k != 'reach1hop' else 'reach_3b'}"] == hits["B_tier3b"]["boardsim dev_2_3"][k]

    # ----------------------------------------------------------------------------- symmetry / leakage audit
    sym = {"conditions": {}, "groups": {}}
    for cond in CONDITIONS:
        e = evd[evd.condition == cond]
        p = pools[pools.condition == cond]
        t25 = p[p.in_top25]
        sym["conditions"][cond] = {
            "queries": int(len(e)), "queries_with_pool": int((e.n_pool > 0).sum()),
            "n_generated_mean": round(float(e.n_generated.mean()), 2),
            "n_generated_q": [float(x) for x in np.percentile(e.n_generated, [10, 50, 90])],
            "n_pool100_mean": round(float(e.n_pool.mean()), 2), "n_parents_mean": round(float(e.n_parents.mean()), 3),
            "n_formulas_mean": round(float(e.n_formulas.mean()), 3),
            "top25_rows": int(len(t25)),
            "top25_mean": {c: round(float(t25[c].mean()), 4) for c in ROW_STATS},
            "top25_median": {c: round(float(t25[c].median()), 4) for c in ROW_STATS},
            "answer_in_pool100": int(e.answer_rank.notna().sum()),
        }
    # Distinct-run sharing across conditions.
    share = {}
    for a, b in (("A_twins", "A_noref"), ("A_twins", "A_unannot"), ("A_twins", "B_tier3a"), ("A_twins", "B_tier3b"),
                 ("B_tier3a", "B_tier3b")):
        share[f"{a}=={b}"] = int(sum(plan[m][a]["task_id"] == plan[m][b]["task_id"] for m in plan))
    same_inputs = {}
    for a, b in (("A_twins", "B_tier3a"), ("A_twins", "B_tier3b")):
        same_inputs[f"{a}~{b}"] = {
            "formulas_equal": int(sum(plan[m][a]["formulas"] == plan[m][b]["formulas"] for m in plan)),
            "parents_equal": int(sum([p["parent_key"] for p in plan[m][a]["parents"]]
                                     == [p["parent_key"] for p in plan[m][b]["parents"]] for m in plan)),
            "top25_pool_keys_equal": 0}
        pa = pools[pools.in_top25 & (pools.condition == a)].groupby("molecule_id").key.apply(tuple)
        pb = pools[pools.in_top25 & (pools.condition == b)].groupby("molecule_id").key.apply(tuple)
        same_inputs[f"{a}~{b}"]["top25_pool_keys_equal"] = int(sum(pa.get(m, ()) == pb.get(m, ()) for m in plan))
    # Query-level shortcut AUCs (Cond A vs each Class 3 condition), on the placer-facing slate (best 12 rows).
    qfeat = pools[pools.gen_rank <= 12].groupby(["molecule_id", "condition"])[list(ROW_STATS)].mean().reset_index()
    qfeat = qfeat.merge(evd[["molecule_id", "condition", "n_generated", "n_pool"]], on=["molecule_id", "condition"],
                        how="right")
    aucs = {}
    for b in ("B_tier3a", "B_tier3b"):
        aucs[f"A_twins_vs_{b}"] = {}
        for c in list(ROW_STATS) + ["n_generated", "n_pool"]:
            xa = qfeat[(qfeat.condition == "A_twins")][c].dropna()
            xb = qfeat[(qfeat.condition == b)][c].dropna()
            aucs[f"A_twins_vs_{b}"][c] = round(auc(xb, xa), 4)
    # The same AUCs with answer rows removed: what is left is any condition difference that is NOT the answer.
    is_ans = np.array([k in set(Q[m]["truth_keys"]) for m, k in zip(pools.molecule_id, pools.key)])
    qf2 = pools[~is_ans & (pools.gen_rank <= 12)].groupby(["molecule_id", "condition"])[list(ROW_STATS)].mean()
    qf2 = qf2.reset_index()
    aucs_wo = {}
    for b in ("B_tier3a", "B_tier3b"):
        aucs_wo[f"A_twins_vs_{b}"] = {c: round(auc(qf2[qf2.condition == b][c].dropna(),
                                                   qf2[qf2.condition == "A_twins"][c].dropna()), 4) for c in ROW_STATS}
    ans_vs_other = {}
    for b in ("B_tier3a", "B_tier3b"):
        m = (pools.condition == b).to_numpy()
        ans_vs_other[b] = {"answer_rows": {c: round(float(pools.loc[m & is_ans, c].mean()), 4) for c in ROW_STATS},
                           "other_rows": {c: round(float(pools.loc[m & ~is_ans, c].mean()), 4) for c in ROW_STATS}}
    sym["shortcut_auc_without_answer_rows"] = aucs_wo
    sym["answer_rows_vs_other_rows"] = ans_vs_other
    # In-index keys inside pools: Cond A must have none of its own known keys (filtered in the worker against the
    # formula index); B pools may contain only deleted keys (the answer for 3A, the congener set for 3B).
    leak = {"answer_in_Cond_A_pools": int(evd[evd.condition.isin(["A_twins", "A_noref", "A_unannot"])].answer_rank.notna().sum()),
            "answer_in_known_A": {c: int(evd[evd.condition == c].answer_in_known.sum()) for c in CONDITIONS},
            "answer_in_shortlist": {c: int(evd[evd.condition == c].answer_in_shortlist.sum()) for c in CONDITIONS},
            "pool_parquet_columns": list(pools.columns),
            "forbidden_columns_in_pool_parquet": sorted(set(pools.columns) & {
                "condition_label", "stratum", "is_truth", "truth_in_set", "tanimoto_to_truth", "is_answer",
                "answer_rank", "truth_keys"})}
    sym.update(run_sharing=share, paired_inputs=same_inputs, shortcut_auc=aucs, leakage=leak)
    for g in ("Cond_A", "B_tier3a", "B_tier3b"):
        conds = [c for c, gg in GROUPS.items() if gg == g]
        p = pools[pools.condition.isin(conds) & pools.in_top25]
        sym["groups"][g] = {c: round(float(p[c].mean()), 4) for c in ROW_STATS}

    dump(HERE / "sym_audit.json", sym)
    dump(HERE / "hit_tables.json", {"hits": hits, "parity_archived_B_tier3b": parity})
    sha = {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                    "rows": int(len(pd.read_parquet(p, columns=["molecule_id"])))} for p in (POOLS, EVAL)}
    plan_stats = load("plan.json.gz")["encodings"]
    results = {
        "experiment": "w16_big1b_sym_pools",
        "kind": "generation input for the Class 3 placer (no end-to-end ranking change)",
        "cohort": {"name": "boardsim_ac dev_2_3 primary pool", "n": len(Q),
                   "by_dataset": evd[evd.condition == "A_twins"].dataset.value_counts().to_dict(),
                   "protected_overlap": prep["protected"]},
        "profile": prep["profile"], "batch_delta_net": prep["batch_delta_net"],
        "distinct_beam_runs": len(runs), "hits": hits, "parity_archived_B_tier3b": parity,
        "shortcut_auc": aucs, "run_sharing": share, "encodings": plan_stats,
        "outputs": {str(p.relative_to(ROOT)): sha[p.name] for p in (POOLS, EVAL)},
        "gpu": False, "compute_units": 0.0,
        "read_boundary": "see read_guard.json: zero sealed-cluster reads is claimed for pool construction "
                         "(prepare, generate) and the default report only, not for the first parity cross-check.",
    }
    dump(HERE / "results.json", results)
    b3a, b3b = hits["B_tier3a"]["boardsim dev_2_3"], hits["B_tier3b"]["boardsim dev_2_3"]
    env, tims = hits["B_tier3b"]["Enveda natural products"], hits["B_tier3b"]["TIMS Bench plant standards"]
    head = (subprocess.run(["git", "--no-optional-locks", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                           text=True).stdout.strip() or "0000000")
    summary = {
        "schema_version": "experiment_summary/v1", "id": "w16_big1b_sym_pools", "date_utc": "2026-12-08",
        "branch": "rex-swarm/4-045659/w16-big1b-sym-pools", "track": "track2",
        "title": "Condition-symmetric two-hop spectral-parent pools for the Class 3 placer (dev_2_3)",
        "verdict": "INFRA",
        "hypothesis": "Running the audited Big 1B spectral two-hop beam separately on each placer condition's own "
                      "blind formulas, parents and known-key filter gives two-hop pools in both in-database and "
                      "Class 3 conditions, so the placer can use them without a source-only shortcut.",
        "outcome": (f"0 CU. B_tier3b blind Top-3 Hit@100 {b3b['hit100']}/1175, net-new vs one-hop Reach "
                    f"{b3b['net_new100']} (archived Big 1B {parity['archived_hit100']} / {parity['archived_net_new100']}); "
                    f"B_tier3a Hit@100 {b3a['hit100']}/1175, net-new {b3a['net_new100']}. Enveda dev_2_3 3B net-new "
                    f"{env['net_new100']}/{env['n']}, TIMS Bench {tims['net_new100']}/{tims['n']}. Answer in Cond A "
                    f"pools: {leak['answer_in_Cond_A_pools']}. Pools only; no placer or end-to-end reading."),
        "metrics": {"b_tier3b_hit100": b3b["hit100"], "b_tier3b_hit25": b3b["hit25"],
                    "b_tier3b_net_new100": b3b["net_new100"], "b_tier3a_hit100": b3a["hit100"],
                    "b_tier3a_hit25": b3a["hit25"], "b_tier3a_net_new100": b3a["net_new100"],
                    "archived_b_tier3b_identical_top100": parity["identical_ranked_top100"],
                    "answer_in_cond_a_pools": leak["answer_in_Cond_A_pools"], "colab_cu_spent": 0.0,
                    "casmi_files_read": 0, "distinct_beam_runs": len(runs)},
        "record_path": "pipeline/results/w16_big1b_sym_pools/README.md", "commit": head, "merged": False,
        "notes": "Generation input only (Big 1C placer twohop source). Pool construction (prepare, generate) read no "
                 "sealed-cluster candidate, score, pool, parent or spectrum row. The first archive parity "
                 "cross-check read the mixed Big 1B archive (with sealed-cluster anchors) before filtering; see "
                 "read_guard.json and archive_parity.json. Pools in build/w16_big1b_sym_pools/.",
    }
    dump(HERE / "summary.json", summary)
    print(json.dumps({"hits": hits, "parity": parity, "share": share, "auc": aucs, "leak": {k: v for k, v in leak.items() if k != "pool_parquet_columns"}}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive-parity", action="store_true",
                    help="recompute archive_parity.json from the MIXED Big 1B archive (off by default)")
    main(ap.parse_args().archive_parity)
