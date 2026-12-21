"""Condition-symmetric two-hop spectral-parent pools for the Class 3 placer (W16 Big 1B-SYM). CPU only, 0 CU.

For each canonical `boardsim_ac dev_2_3` primary query (1,175) and each placer condition (`A_twins`, `A_noref`,
`A_unannot`, `B_tier3a`, `B_tier3b`) this builds the two-hop pool of the audited Big 1B spectral beam from that
condition's own inputs:

  * blind Top-3 formulas: the condition's surviving known rows (after its deletion), ranked by formula LLR;
  * spectral parents: `parent_topk` hybrid Top-50 (Tier 3A list for the A conditions and `B_tier3a`, Tier 3B list
    for `B_tier3b`), minus the condition's known shortlist, renumbered, Top-25;
  * the known-key filter: the full formula index minus that condition's deletion set (nothing for A, the answer keys
    for `B_tier3a`, the T >= 0.72 congener set over the formula index for `B_tier3b`, exactly as in Big 1B).

The generator worker receives only blind formulas, parents, spectrum-derived H1 logits and the condition's
effective known-key set; it never receives an answer key or SMILES. Conditions whose three inputs are identical share
one beam run (bit-identical by construction).

Stages (run with python -I, single-thread math, nice -n 10):
  prepare   cohort, query-only BoardSimContext, per-condition replay      -> build/w16_big1b_sym_pools/prep.json.gz
  generate  beam + H1/H2 scoring per distinct condition input           -> build/w16_big1b_sym_pools/runs.jsonl.gz
  report    pools parquet, eval parquet, audits, hit tables              -> build/ and this directory
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.paths import INPUTS, OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK = OUT / "w16_big1b_sym_pools"
PROFILE = "w15_0492_anacross"
FOLDS = ["0", "1", "2", "3", "4"]
CONDITIONS = ("A_twins", "A_noref", "A_unannot", "B_tier3a", "B_tier3b")
COND_TO_STRATUM = {"A_twins": "Class1_twins", "A_noref": "Class2A_coconut", "A_unannot": "Class2B_unannot",
                   "B_tier3a": "Class3A_1hop", "B_tier3b": "Class3B_cluster"}
PARENT_REGIME = {"A_twins": "tier3a", "A_noref": "tier3a", "A_unannot": "tier3a", "B_tier3a": "tier3a",
                 "B_tier3b": "tier3b"}
PARENT_TOPK = Path("/home/dean/mass-spec-4-045659-w16-big1-neural-editor/build/w16_big1_neural_editor/retrieval/"
                   "parent_topk.parquet")
SEED_ENCODINGS = Path("/home/dean/mass-spec-4-045659-w16-big1-unfilt-2hop/pipeline/results/w16_big1_unfilt_2hop/"
                      "cache/formula_encodings")
H2_CKPT = INPUTS / "w15_ma1a_joint_rxn/w15_ma1a_joint_rxn_ema.pt"
N_PARENTS = 25
TOP_KEEP = 100
HIT_KS = (12, 25, 50, 100)
T07 = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"


def log(s):
    print(time.strftime("%H:%M:%S"), s, flush=True)


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False, sort_keys=False) + "\n")


def guard_for(name):
    from pipeline.results.w15_ma1a_lite.read_guard import ReadGuard
    return ReadGuard(HERE / name, extra_protected=[INPUTS / "evaluation_runs", INPUTS / "track2_reach_v2", T07,
                                                   PARENT_TOPK])


def read_cohort(guard):
    """Canonical dev_2_3 primary pool. The manifest is split over all its dev04 rows (as every boardsim run does);
    no candidate, spectrum or score payload is opened before `guard.dev_ids` is set to the 1,175 ids."""
    from pipeline.evaluation import boardsim_ac_data as BAD
    from pipeline.evaluation import identity
    pq.read_table(INPUTS / "dev04_cube/molecules.parquet", filters=[("is_dev04", "==", True), ("fold", "in", FOLDS)],
                  columns=["molecule_id"])
    raw = pq.read_table(INPUTS / "eval_boardsim_ac/timstof_np_expanded.parquet",
                        filters=[("is_dev04", "==", True), ("fold", "in", FOLDS)]).to_pandas()
    assigned = BAD.assign_congener_clusters(raw, tau_cluster=0.72)
    dev = BAD.filter_manifest_by_split(assigned, split="dev_2_3")
    q = dev[dev.in_primary_pool].copy().sort_values(["dataset", "molecule_id"]).reset_index(drop=True)
    assert q.is_dev04.all() and q.fold.astype(str).isin(FOLDS).all() and q.board_split.eq("dev_2_3").all()
    assert not q.molecule_id.duplicated().any()
    protected = set(identity.load_protected(ROOT / "legacy-pipeline/benchmark/frozen")["keys"])
    overlap = set(q.primary_key) & protected
    acc = {k for s in q.accepted_keys_csv.fillna("").astype(str) for k in s.split(",") if k}
    assert not overlap and not acc & protected
    return q, {"n_protected_keys": len(protected), "primary_key_overlap": len(overlap),
               "accepted_key_overlap": len(acc & protected)}


def blind_top3(df):
    """Top-3 formulas of the condition's surviving known rows by formula LLR (spectrum-derived, label-free)."""
    if df.empty:
        return []
    fg = df.groupby("formula_key", sort=False)["formula_llr"].max().sort_values(ascending=False, kind="stable")
    return [(int(k), float(v)) for k, v in fg.iloc[:3].items()]


# ------------------------------------------------------------------------------------------------------ prepare
def prepare(limit=0):
    from pipeline.results.w16_big1b_sym_pools import replay_vendored as RP
    from pipeline.evaluation import boardsim_ac as BAC
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with guard_for("read_guard_prepare.json") as guard:
        q, prot = read_cohort(guard)
        if limit:
            q = pd.concat([g.head(max(1, limit // 4)) for _, g in q.groupby("dataset")]).reset_index(drop=True)
        ids = sorted(set(q.molecule_id.astype(str)))
        guard.dev_ids = set(ids)  # restrict every delegated read BEFORE the context opens any payload
        log(f"cohort {len(q)} {q.dataset.value_counts().to_dict()}")
        with guard.delegated_phase():
            ctx = BAC.BoardSimContext(q, cache_dir=WORK / "board", load_bdn=False, load_reach=True, log=log)
        assert set(m for _, m in ctx.mol_cands) <= set(ids), "context materialised a non-cohort molecule"
        assert set(ctx.cube_base.molecule_id.astype(str)) <= set(ids), "cube rows outside the cohort"
        assert set(ctx.cube_mols.molecule_id.astype(str)) <= set(ids), "cube molecules outside the cohort"
        spec = replace(BAC.profile_spec_from_json(PROFILE), batch_delta_net=False)
        # Big 1B's archived formulas came from raw formula_llr_fix3 (NaN skipped); the context stores NaN as 0.
        cube = ctx.cube_base
        nan_llr = int(cube[cube.molecule_id.astype(str).isin(ids)].formula_llr_fix3.isna().sum())
        recs = {}
        for i, r in enumerate(q.itertuples(index=False)):
            ds, mid = str(r.dataset), str(r.molecule_id)
            info = ctx.mol_info[(ds, mid)]
            truth = sorted(info["truth_keys"])
            per = {}
            for cond in CONDITIONS:
                rep = RP.replay_molecule(ctx, spec, ds, mid, COND_TO_STRATUM[cond])
                df = rep["df"]
                nov = {str(n["key"]) for n in rep["novels"]}
                per[cond] = {
                    "formulas": blind_top3(df),
                    "known_keys_sha": hashlib.sha1("\n".join(sorted(df.key.astype(str))).encode()).hexdigest(),
                    "n_known": int(len(df)),
                    "shortlist": sorted(df.loc[df.in_shortlist.astype(bool), "key"].astype(str)),
                    "excluded": sorted(rep["excluded_keys"]),
                    "truth_in_known": bool(set(truth) & set(df.key.astype(str))),
                    "truth_in_shortlist": bool(set(truth) & set(df.loc[df.in_shortlist.astype(bool), "key"])),
                    "reach_hit": bool(set(truth) & nov), "n_reach": len(nov),
                    "base_hit25": bool(set(truth) & set(rep["base"][:25])),
                }
            recs[mid] = {"dataset": ds, "molecule_id": mid, "fold": str(r.fold), "cluster_id": str(r.cluster_id),
                         "truth_keys": truth, "primary_smiles": str(r.primary_smiles), "conditions": per}
            if (i + 1) % 100 == 0:
                log(f"replay {i + 1}/{len(q)}")
        with gzip.open(WORK / ("prep_smoke.json.gz" if limit else "prep.json.gz"), "wt") as fh:
            json.dump({"profile": PROFILE, "batch_delta_net": False, "n": len(recs), "protected": prot,
                       "nan_formula_llr_rows": nan_llr, "queries": recs}, fh)
        log(f"prepare done {time.time() - t0:.0f}s, peak RSS "
            f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2:.1f} GB")


# ----------------------------------------------------------------------------------------------------- generator
LIB = None
H1_CACHE = {}


def init_worker():
    global LIB
    from pipeline.results.w16_big1_unfilt_2hop import audit as A
    LIB = A.MEG.MMPLibrary.from_json(A.INPUTS / "track2_mmp_edit/coconut_mmp_lib.json")


def _h1(smi, logits):
    from pipeline.subformula_ranker.fp_targets import compute_fp_5286
    bits = H1_CACHE.get(smi)
    if bits is None:
        bits = np.flatnonzero(compute_fp_5286(smi))
        if len(H1_CACHE) > 10000:
            H1_CACHE.clear()
        H1_CACHE[smi] = bits
    return float(np.sum(logits[bits], dtype=np.float64))


_KEYS = {}


def _key(smi):
    from pipeline.formula_to_isomer import structures
    k = _KEYS.get(smi)
    if k is None:
        if len(_KEYS) > 50000:
            _KEYS.clear()
        k = _KEYS[smi] = structures.competition_key(smi)
    return k


def generate(task):
    """Big 1B `search.generate`, line for line, plus provenance bookkeeping that never changes the product set:
    `n_routes` (routes reaching a product) and `best_parent_key` (parent of `min_parent_rank`).

    task = (task_id, parents, blind formulas, H1 logits by formula, effective known keys by formula). The effective
    known set is the formula index minus the condition's deletion set; it equals Big 1B's
    `ck in known and ck not in deleted` test, so the answer identity is never passed separately.
    """
    from rdkit import Chem
    from pipeline.results.w16_big1_unfilt_2hop import audit as A
    tid, parents, forms, logits_by_f, known_by_f = task
    t0 = time.perf_counter()
    out, counts = {}, defaultdict(int)
    curated = A.PRM.CURATED_1HOP_BY_DELTA
    mmp_deltas = set(LIB.nonzero_deltas[:64]) | {LIB.zero_delta}
    deltas = set(curated) | mmp_deltas

    def apply(smi, delta, counts_target, maxprod=2):
        fk = int(A.rules.pack_keys(counts_target[None, :])[0])
        m = Chem.MolFromSmiles(smi)
        prod = {}
        if m is None:
            return []
        for rx in curated.get(delta, ()):
            for cs in A.VNG.apply_reaction_to_mol(m, rx, counts_target, max_products=maxprod):
                prod.setdefault(cs, "curated:" + rx.name)
        if delta in mmp_deltas:
            for r in A.MEG.apply_mmp_transforms_to_mol(smi, fk, delta, LIB, max_products=maxprod):
                prod.setdefault(r["smiles"], "mmp1:" + r["mmp_tx"])
        return list(prod.items())

    for fr, (fk, llr) in enumerate(forms, 1):
        tc = A.rules.unpack_keys([int(fk)])[0].astype(np.int64)
        logits = logits_by_f[int(fk)]
        known = known_by_f[int(fk)]
        for p in parents:
            pc = A.rules.unpack_keys([int(p["parent_formula_key"])])[0].astype(np.int64)
            delta = tuple(int(x) for x in tc - pc)
            pmol = Chem.MolFromSmiles(p["parent_smiles"])
            if pmol is None:
                continue

            def record(smi, source, hops):
                ck = _key(smi)
                if not ck or ck == p["parent_key"]:
                    return
                if ck in known:
                    return
                cc = A.VNG._mol_neutral_counts(Chem.MolFromSmiles(smi))
                if cc is None or not np.array_equal(cc, tc):
                    raise AssertionError("exact formula mismatch")
                old = out.get(ck)
                if old is not None:
                    old["n_routes"] += 1
                    if int(p["parent_rank"]) < old["min_parent_rank"]:
                        old["min_parent_rank"] = int(p["parent_rank"])
                        old["best_parent_key"] = p["parent_key"]
                    return
                out[ck] = dict(key=ck, smiles=smi, formula_key=int(fk), formula_rank=fr, formula_llr=float(llr),
                               h1=_h1(smi, logits), source=source, edit_hops=hops, parent_key=p["parent_key"],
                               best_parent_key=p["parent_key"], min_parent_rank=int(p["parent_rank"]), n_routes=1)

            for smi, route in apply(p["parent_smiles"], delta, tc):
                record(smi, route, 1)
            pairs = []
            for d1 in deltas:
                d2 = tuple(d - a for d, a in zip(delta, d1))
                if d2 in deltas:
                    pri = (0 if d1 in curated else 1) + (0 if d2 in curated else 1)
                    freq = LIB.delta_counts.get(d1, 0) + LIB.delta_counts.get(d2, 0)
                    pairs.append((pri, -freq, d1, d2))
            pairs.sort()
            counts["delta_pairs_available"] += len(pairs)
            for _, _, d1, d2 in pairs[:2]:
                ic = pc + np.array(d1, dtype=np.int64)
                if (ic < 0).any() or (ic > A.rules.KEY_MAX).any() or not A.rules.valid(ic)[0]:
                    continue
                inter = apply(p["parent_smiles"], d1, ic)
                counts["intermediates"] += len(inter)
                inter.sort(key=lambda r: (-_h1(r[0], logits), r[0]))
                for ismi, r1 in inter[:2]:
                    for cs, r2 in apply(ismi, d2, tc):
                        record(cs, r1 + " >> " + r2, 2)
            for cs, route in A.PRM.apply_2cut_bridge_swaps(pmol, int(fk), delta, max_products=8):
                record(cs, route, 2)
            if len(out) > 3000:
                keep = sorted(out, key=lambda k: (-out[k]["h1"], k))[:2000]
                out = {k: out[k] for k in keep}
    rows = list(out.values())
    counts["generated_unique"] = len(rows)
    return tid, rows, dict(counts), time.perf_counter() - t0


def zscore(v):
    a = np.asarray(v, dtype=np.float64)
    return (a - a.mean()) / max(float(a.std()), 1e-8)


def condition_parents(pt, shortlist_ik14):
    """Regime Top-50 minus the condition's known shortlist, renumbered 1..25 (no rank gaps in any condition)."""
    pt = pt.sort_values("rank", kind="stable")
    pt = pt[~pt.parent_ik14.isin(shortlist_ik14)].head(N_PARENTS)
    return [dict(parent_rank=i, retrieval_rank=int(r.rank), parent_key=str(r.parent_ik14),
                 parent_smiles=str(r.parent_smiles), parent_formula_key=int(r.parent_formula_key),
                 parent_modcos=float(r.score_modcos), parent_n_matched=int(r.n_matched),
                 parent_hybrid=float(r.score_hybrid))
            for i, r in enumerate(pt.itertuples(index=False), 1)]


def build_tasks(prep, guard, limit=0):
    """Per query: per-condition inputs, grouped into distinct beam runs. Truth is used here only to form the B
    deletion sets (as in Big 1B) and is subtracted from the known set before anything reaches a worker."""
    from pipeline.evaluation import boardsim_ac_data as BAD
    from pipeline.evaluation import identity
    from pipeline.formula_to_isomer.lookup import Index
    queries = prep["queries"]
    ids = sorted(queries)
    if limit:
        ids = ids[:limit]
    pt = pq.read_table(PARENT_TOPK, filters=[("is_dev04", "==", True), ("in_dev_2_3", "==", True),
                                             ("ranking", "==", "hybrid"), ("molecule_id", "in", ids)]).to_pandas()
    assert pt.fold.astype(str).isin(FOLDS).all() and pt.in_dev_2_3.all() and pt.is_dev04.all()
    assert set(pt.molecule_id) == set(ids)
    protected = set(identity.load_protected(ROOT / "legacy-pipeline/benchmark/frozen")["keys"])
    assert not set(pt.parent_ik14) & protected
    t3b = pt[pt.regime == "tier3b"]
    assert float(t3b.tanimoto_to_truth_eval_only.max()) < 0.72
    by = {(m, r): g for (m, r), g in pt.groupby(["molecule_id", "regime"])}
    idx = Index(INPUTS / "formula_to_isomer/index")
    known, known_smi = {}, {}
    fps = {}
    tasks, plan = {}, {}
    for n, mid in enumerate(ids):
        Q = queries[mid]
        truth = set(Q["truth_keys"])
        plan[mid] = {}
        for cond in CONDITIONS:
            C = Q["conditions"][cond]
            forms = [(int(k), float(v)) for k, v in C["formulas"]]
            for fk, _ in forms:
                if fk not in known:
                    e = idx.entries(fk)
                    known[fk] = frozenset(e["key"].to_pylist())
                    known_smi[fk] = dict(zip(e["key"].to_pylist(), e["smiles"].to_pylist()))
            sl = {k[:14] for k in C["shortlist"]}
            parents = condition_parents(by[(mid, PARENT_REGIME[cond])], sl)
            if cond == "B_tier3a":
                deleted = set(truth)
            elif cond == "B_tier3b":
                k2s = {k: s for fk, _ in forms for k, s in known_smi[fk].items()}
                deleted = BAD.compute_congener_exclusions(truth, Q["primary_smiles"], k2s, regime="tier3b",
                                                          tau_cluster=0.72, fp_cache=fps)
                deleted |= set(C["excluded"])
            else:
                deleted = set()
            eff = {fk: (known[fk] - deleted) if deleted & known[fk] else known[fk] for fk, _ in forms}
            sig_src = json.dumps([forms, [p["parent_key"] for p in parents],
                                  {str(fk): hashlib.sha1("\n".join(sorted(eff[fk])).encode()).hexdigest()
                                   for fk, _ in forms}], sort_keys=True)
            sig = hashlib.sha1(sig_src.encode()).hexdigest()[:16]
            tid = f"{mid}:{sig}"
            plan[mid][cond] = {"task_id": tid, "n_deleted": len(deleted), "parents": parents, "formulas": forms}
            if tid not in tasks:
                tasks[tid] = dict(mid=mid, parents=parents, forms=forms, eff=eff, conds=[cond])
            else:
                tasks[tid]["conds"].append(cond)
        if (n + 1) % 200 == 0:
            log(f"task build {n + 1}/{len(ids)}; {len(tasks)} distinct runs")
    return ids, tasks, plan


def encodings(ids, prep, guard, scorer_box):
    """W13-C1 H1 logits per (query, formula). Seeded from Big 1B's own cache (same checkpoint and call), then
    computed for any formula that is missing. A sample is recomputed to verify the seed."""
    from pipeline.evaluation import dev04_cube as DC
    from pipeline.results.w16_big1_unfilt_2hop import audit as A
    encdir = WORK / "formula_encodings"
    encdir.mkdir(parents=True, exist_ok=True)
    need = {mid: sorted({int(fk) for c in CONDITIONS for fk, _ in prep["queries"][mid]["conditions"][c]["formulas"]})
            for mid in ids}
    spectra = {}
    q = pd.DataFrame([{"dataset": prep["queries"][m]["dataset"], "molecule_id": m} for m in ids])
    for ds, g in q.groupby("dataset"):
        sp = pq.read_table(DC._spectra_parquet_for(ds), filters=[("molecule_id", "in", g.molecule_id.tolist())])
        spectra.update({m: x.to_dict("records") for m, x in sp.to_pandas().groupby("molecule_id")})
    stats = {"seeded": 0, "computed": 0, "verify_max_abs_diff": 0.0, "verified": 0}

    def scorer():
        if "s" not in scorer_box:
            scorer_box["s"] = A.SubformulaRankerScorer(A.CKPT, device="cpu", use_amp=False, spec_batch_size=16)
        return scorer_box["s"]

    def enc(mid, fk):
        en = scorer().encode_molecule_spectra({0: spectra[mid]}, {0: A.fstr(fk)}, infer_missing_adduct=True).get(0)
        return None if en is None else np.asarray(en["mean_fp_logits"])

    out = {}
    rng = np.random.default_rng(0)
    verify = set(rng.choice(ids, size=min(12, len(ids)), replace=False).tolist())
    for n, mid in enumerate(ids):
        ep = encdir / f"{mid}.npz"
        have = {}
        if ep.exists():
            with np.load(ep, allow_pickle=False) as z:
                have = {int(k): z[k] for k in z.files}
        elif (SEED_ENCODINGS / f"{mid}.npz").exists():
            with np.load(SEED_ENCODINGS / f"{mid}.npz", allow_pickle=False) as z:
                have = {int(k): z[k] for k in z.files}
            stats["seeded"] += len(have)
        changed = not ep.exists()
        for fk in need[mid]:
            if fk not in have:
                v = enc(mid, fk)
                if v is not None:
                    have[fk] = v
                    stats["computed"] += 1
                changed = True
        if mid in verify and have:
            fk = need[mid][0]
            if fk in have:
                v = enc(mid, fk)
                stats["verify_max_abs_diff"] = max(stats["verify_max_abs_diff"], float(np.abs(v - have[fk]).max()))
                stats["verified"] += 1
        if changed:
            np.savez_compressed(ep, **{str(k): v for k, v in have.items()})
        out[mid] = have
        if (n + 1) % 200 == 0:
            log(f"encodings {n + 1}/{len(ids)} {stats}")
    return out, spectra, stats


def run_generate(limit=0, workers=3):
    from pipeline.results.w16_big1_unfilt_2hop import audit as A
    from pipeline.results.w16_big1_unfilt_2hop.search import FORMULA_WEIGHT
    with gzip.open(WORK / "prep.json.gz", "rt") as fh:
        prep = json.load(fh)
    t0 = time.time()
    with guard_for("read_guard_generate.json") as guard:
        guard.dev_ids = set(prep["queries"])
        ids, tasks, plan = build_tasks(prep, guard, limit)
        box = {}
        enc, spectra, estats = encodings(ids, prep, guard, box)
        log(f"{len(tasks)} distinct beam runs for {len(ids)} queries x {len(CONDITIONS)} conditions; enc {estats}")
        with gzip.open(WORK / ("plan_smoke.json.gz" if limit else "plan.json.gz"), "wt") as fh:
            json.dump({"plan": plan, "encodings": estats}, fh)
        path = WORK / ("runs_smoke.jsonl.gz" if limit else "runs.jsonl.gz")
        done = set()
        if path.exists():
            with gzip.open(path, "rt") as fh:
                for line in fh:
                    try:
                        done.add(json.loads(line)["task_id"])
                    except (json.JSONDecodeError, EOFError):
                        break
        todo = []
        for tid, t in tasks.items():
            if tid in done:
                continue
            pf = enc[t["mid"]]
            forms = [(fk, llr) for fk, llr in t["forms"] if fk in pf]
            todo.append((tid, t["parents"], forms, {fk: pf[fk] for fk, _ in forms}, {fk: t["eff"][fk] for fk, _ in forms}))
        del tasks
        log(f"{len(done)} runs already done; {len(todo)} to run with {workers} workers")
        h2 = A.SubformulaRankerScorer(H2_CKPT, device="cpu", use_amp=False, spec_batch_size=16, mol_batch_size=64)
        n = 0
        with gzip.open(path, "at") as out, ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as ex:
            for tid, raw, counts, gsec in ex.map(generate, todo, chunksize=1):
                t1 = time.perf_counter()
                mid = tid.split(":")[0]
                for fk in {r["formula_key"] for r in raw}:
                    rs = [r for r in raw if r["formula_key"] == fk]
                    for r, v in zip(rs, zscore([r["h1"] for r in rs])):
                        r["h1_z"] = float(v)
                        r["rank_score_h1"] = float(v + FORMULA_WEIGHT * r["formula_llr"])
                rs = sorted(raw, key=lambda r: (-r["rank_score_h1"], r["key"]))
                sel = [dict(r) for r in rs[:TOP_KEEP]]
                if sel:
                    sc = h2.score_shortlist(mol_short=np.zeros(len(sel), dtype=np.int64),
                                            smiles_short=[r["smiles"] for r in sel], mol_spectra={0: spectra[mid]},
                                            n_mol=1, per_candidate_formula=True, infer_missing_adduct=True)
                    for r, v, rawh in zip(sel, zscore(sc["h2"]), sc["h2"]):
                        r["h2"] = float(rawh)
                        r["h2_z"] = float(v)
                        r["rank_score_combined"] = float(.45 * r["h1_z"] + .55 * v + FORMULA_WEIGHT * r["formula_llr"])
                    sel.sort(key=lambda r: (-r["rank_score_combined"], r["key"]))
                rec = dict(task_id=tid, molecule_id=mid, n_generated=len(raw), counts=counts, gen_seconds=gsec,
                           score_seconds=time.perf_counter() - t1, top100=sel,
                           h1_top100_keys=[r["key"] for r in rs[:TOP_KEEP]])
                out.write(json.dumps(rec, allow_nan=False) + "\n")
                out.flush()
                for c in ("_smi_cache", "_smi_formula_cache", "_smi_neutral_formula_cache"):
                    getattr(h2, c).clear()
                n += 1
                if n % 25 == 0 or n == 1:
                    log(f"generation {n}/{len(todo)} gen={gsec:.2f}s score={rec['score_seconds']:.2f}s raw={len(raw)}")
        log(f"generate done {time.time() - t0:.0f}s, peak RSS "
            f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2:.1f} GB")


PLACER_FIELDS = ("key", "smiles", "formula_key", "formula_llr", "gen_h1_z", "gen_h2", "parent_modcos",
                 "parent_n_matched", "n_routes", "min_parent_rank", "edit_hops")


def placer_pools(path=None, top=25):
    """{(dataset, molecule_id, condition): [row, ...]} best first, each row holding only `PluginCandidate` fields,
    for `episodes.build_episode(..., other_pools={"twohop": rows})` of the SAME condition."""
    path = Path(path or WORK / "twohop_sym_pools_dev23.parquet")
    df = pd.read_parquet(path, columns=["dataset", "molecule_id", "condition", "gen_rank", *PLACER_FIELDS])
    df = df[df.gen_rank <= top].sort_values(["dataset", "molecule_id", "condition", "gen_rank"], kind="stable")
    out = {}
    for (ds, mid, cond), g in df.groupby(["dataset", "molecule_id", "condition"], sort=False):
        rows = g[list(PLACER_FIELDS)].to_dict("records")
        for r in rows:
            r["formula_key"] = int(r["formula_key"])
        out[(str(ds), str(mid), str(cond))] = rows
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "generate"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, choices=[1, 2, 3], default=3)
    a = ap.parse_args()
    if a.stage == "prepare":
        prepare(a.limit)
    else:
        run_generate(a.limit, a.workers)
