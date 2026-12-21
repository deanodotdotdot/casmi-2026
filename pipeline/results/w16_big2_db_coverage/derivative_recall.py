"""Deliverables 2b + 3: leak-free generation recall of offline biosynthetic derivative expansion (Host Ruling
Topic 761952) on dev Class 3A / 3B targets, by reaction family, with the decoy inflation it brings.

Method (reverse lookup, exact): for every dev04 target t with neutral formula F_t and every curated reaction r
(pipeline.formula_to_isomer.virtual_np_grounded.CURATED_REACTIONS, 67 reactions) take every permitted parent p in the
parent pool with formula F_t - delta(r), apply r to p (up to 64 products per parent, exact formula conservation,
single component, simulable), and test whether a product is t (same heavy-atom skeleton, then the competition key
against t's accepted keys). Every product landing on F_t is also counted, and its plain InChIKey block is looked up in
the index, giving the number of new decoys an offline derivative index would add at the target's formula.

Leak control:
  parent pool  = Tier A (biological) index rows  U  leak-free COCONUT 2.0 parents, minus every banned key
                 (mmp_edit_gen.collect_banned_keys: all dev04 answers, final_slice_t1, frozen excludes) - so the
                 target itself and every other dev answer is never a parent (0 self-leaks by construction);
  Class 3A     = the remaining pool (leave-IK14-out);
  Class 3B     = additionally drop every parent with Morgan-2048 (r=2) Tanimoto >= 0.72 to the target
                 (leave-congener-cluster-out, boardsim_ac_data.DEFAULT_TAU_CLUSTER).
2-step: for targets with no 1-step hit in a regime, ordered pairs (r1, r2) over TWO_STEP_REACTIONS (curated
decorating reactions) from parents at F_t - delta(r1) - delta(r2), production product caps, with a per-target time
budget (truncations are counted).
Live Reach comparison: Reach v2 wide + MMP-live generated pools (score_cache, noref) under 3A and strict 3B, as in
w14_t21 run_phase1_killtest.py.

Usage: OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big2_db_coverage/derivative_recall.py
       [--limit N] [--two-step-budget-s 45] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula import rules  # noqa: E402
from pipeline.formula_to_isomer import virtual_np_grounded as VNG  # noqa: E402

COCONUT_PARENTS = C.INPUTS / "w12_coconut_glacier_parents" / "coconut_glacier_parents.parquet"
SCORE_CACHE = C.INPUTS / "track2_reach_v2" / "score_cache"
PARENT_SMILES_MAP = C.INPUTS / "eval_boardsim_ac" / "parent_smiles_map.parquet"
MAX_PRODUCTS_1STEP = 64

FAMILY_OVERRIDE = {
    "o_glucuronidation": "glucuronidation", "o_deglucuronidation": "glucuronidation",
    "o_sulfation": "sulfation", "o_desulfation": "sulfation",
    "dehydration": "dehydration", "hydration_cc": "hydration", "lactone_hydrolysis": "hydration",
    "coumarin_hydrolysis": "hydration",
    "o_deglycosylation_hex": "glycosylation", "c_deglycosylation_hex": "glycosylation",
    "o_dedeoxyhexosylation": "glycosylation", "o_depentosylation_pyr": "glycosylation",
    "o_depentosylation_fur": "glycosylation",
    "o_demethylation": "methylation", "n_demethylation_aliph": "methylation", "n_demethylation_arom": "methylation",
    "c_demethylation_arom": "methylation", "c_demethylation_aliph": "methylation",
    "deprenylation": "prenylation",
}
# 2-step: forward decorating reactions that only add heavy atoms or change bond orders, so the parent's heavy-atom
# skeleton must be a (non-induced) subgraph of the target's skeleton - an exact prefilter used in --two-step-mode
# contain. Removal reactions (demethylation, deglycosylation, ...) are 1-step only.
TWO_STEP_REACTIONS = (
    "o_methylation", "n_methylation", "c_methylation_arom", "hydroxylation_arom", "hydroxylation_aliph",
    "epoxidation", "o_acetylation", "o_malonylation", "o_hexosylation", "o_deoxyhexosylation", "o_pentosylation",
    "o_glucuronidation", "o_sulfation", "c_prenylation_arom", "o_prenylation", "methoxylation_arom",
    "hydrogenation_cc", "dehydrogenation_cc", "hydration_cc",
)

RXNS = list(VNG.CURATED_REACTIONS)
RXN_BY_NAME = {r.name: r for r in RXNS}


def family(r: VNG.Reaction) -> str:
    return FAMILY_OVERRIDE.get(r.name, r.category)


# ---------------------------------------------------------------------------------------------------------------------
# Globals shared with forked workers
# ---------------------------------------------------------------------------------------------------------------------
G: dict[str, Any] = {}


def skeleton(mol) -> str:
    from rdkit import Chem
    rw = Chem.RWMol(mol)
    for a in rw.GetAtoms():
        a.SetIsAromatic(False)
        a.SetFormalCharge(0)
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(0)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for b in rw.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
        b.SetStereo(Chem.BondStereo.STEREONONE)
    rw.UpdatePropertyCache(strict=False)
    return Chem.MolToSmiles(rw, canonical=True)


def _skel_of_smiles(smi: str, cache: dict) -> str | None:
    s = cache.get(smi)
    if s is None and smi not in cache:
        from rdkit import Chem
        m = Chem.MolFromSmiles(smi)
        s = skeleton(m) if m is not None else None
        cache[smi] = s
    return s


def _skel_mol(skel_smiles: str):
    from rdkit import Chem
    m = Chem.MolFromSmiles(skel_smiles, sanitize=False)
    if m is None:
        return None
    m.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(m)
    return m


def _plain_ik14(smi: str) -> str | None:
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        return Chem.MolToInchiKey(m)[:14] or None
    except Exception:  # noqa: BLE001
        return None


def _write_pool(task: dict, dump: list[tuple], counts_t: np.ndarray, is_target, ks: C.KeySet) -> None:
    """Every 1-step candidate at the target formula with every generating (parent, reaction); label-independent
    except the is_answer column (for evaluation only)."""
    d = Path(task["dump_dir"]) / task["dataset"]
    d.mkdir(parents=True, exist_ok=True)
    fk = int(rules.pack_keys(counts_t)[0])
    uniq = sorted({x[0] for x in dump})
    ik = {p: _plain_ik14(p) for p in uniq}
    inidx = dict(zip(uniq, ks.contains([ik[p] or "" for p in uniq]))) if uniq else {}
    ans = {p: bool(is_target(p)) for p in uniq}
    df = pd.DataFrame(dump, columns=["smiles", "parent_key", "reaction", "family", "parent_tanimoto",
                                     "parent_in_coconut", "parent_reaction_cap_hit"])
    df.insert(0, "molecule_id", task["molecule_id"])
    df["formula_key"] = np.uint64(fk)
    df["plain_ik14"] = df["smiles"].map(ik)
    df["plain_ik14_in_index"] = df["smiles"].map(inidx).astype(bool)
    df["eligible_3a"] = True
    df["eligible_3b"] = df["parent_tanimoto"] < C.TAU_CLUSTER
    df["is_answer"] = df["smiles"].map(ans).astype(bool)
    df.to_parquet(d / f"{task['molecule_id']}.parquet", index=False)


def eval_target(task: dict) -> dict:
    from rdkit import Chem, DataStructs, RDLogger

    from pipeline.evaluation.boardsim_ac_data import morgan2048_fp
    from pipeline.formula_to_isomer import structures

    RDLogger.DisableLog("rdApp.*")
    t0 = time.time()
    pool_by_fk: dict[int, list[tuple[str, str, bool]]] = G["pool_by_fk"]
    ks: C.KeySet = G["keyset"]
    acc = set(task["accepted_keys"])
    tsmi = task["smiles"]
    tmol = Chem.MolFromSmiles(tsmi)
    out: dict[str, Any] = {"molecule_id": task["molecule_id"], "error": None}
    if tmol is None:
        out["error"] = "target_unparsable"
        return out
    tskel = skeleton(tmol)
    tfp = morgan2048_fp(tsmi)
    counts_t = np.asarray(task["counts"], dtype=np.int64)
    fp_cache: dict[str, Any] = {}
    skel_cache: dict[str, Any] = {}
    mol_cache: dict[str, Any] = {}
    key_cache: dict[str, Any] = {}

    def tani(pk: str, psmi: str) -> float:
        v = fp_cache.get(pk)
        if v is None:
            fp = morgan2048_fp(psmi)
            v = float(DataStructs.TanimotoSimilarity(tfp, fp)) if (fp is not None and tfp is not None) else 0.0
            fp_cache[pk] = v
        return v

    def pmol(psmi: str):
        if psmi not in mol_cache:
            mol_cache[psmi] = VNG._prepare_parent_mol(psmi)
        return mol_cache[psmi]

    def is_target(prod_smi: str) -> bool:
        if _skel_of_smiles(prod_smi, skel_cache) != tskel:
            return False
        k = key_cache.get(prod_smi)
        if k is None:
            k = structures.competition_key(prod_smi)
            key_cache[prod_smi] = k
        return k in acc

    # ---- 1-step ------------------------------------------------------------------------------------------------
    dump: list[tuple] | None = [] if task.get("dump_dir") else None
    hits: list[dict] = []
    prod_info: dict[str, list] = {}  # product smiles -> [families set, any parent with T<0.72]
    n_par = {"3a": 0, "3b": 0}
    par_seen_3a: set[str] = set()
    par_seen_3b: set[str] = set()
    for r in RXNS:
        fk = VNG.parent_formula_key(counts_t, r.delta)
        if fk is None:
            continue
        parents = pool_by_fk.get(fk)
        if not parents:
            continue
        fam = family(r)
        for pk, psmi, pcoco in parents:
            if pk in acc:
                continue
            T = tani(pk, psmi)
            par_seen_3a.add(pk)
            if T < C.TAU_CLUSTER:
                par_seen_3b.add(pk)
            m = pmol(psmi)
            if m is None:
                continue
            prods = VNG.apply_reaction_to_mol(m, r, counts_t, max_products=MAX_PRODUCTS_1STEP)
            if dump is not None:
                cap_hit = len(prods) >= MAX_PRODUCTS_1STEP
                for ps in prods:
                    dump.append((ps, pk, r.name, fam, round(T, 4), bool(pcoco), cap_hit))
            for ps in prods:
                info = prod_info.get(ps)
                if info is None:
                    info = [set(), False]
                    prod_info[ps] = info
                info[0].add(fam)
                if T < C.TAU_CLUSTER:
                    info[1] = True
                if is_target(ps):
                    hits.append({"rxn": r.name, "family": fam, "parent_key": pk, "tanimoto": round(T, 4),
                                 "parent_in_coconut": bool(pcoco)})
    n_par["3a"] = len(par_seen_3a)
    n_par["3b"] = len(par_seen_3b)
    # decoy inflation: unique non-target products at F_t, novel = plain IK14 not an index key
    prods = [p for p in prod_info if not is_target(p)]
    iks = [_plain_ik14(p) for p in prods]
    valid = [k is not None for k in iks]
    in_idx = ks.contains([k or "" for k in iks]) if iks else np.zeros(0, bool)
    novel_3a = Counter()
    novel_3b = Counter()
    novel_keys_3a: set[str] = set()
    novel_keys_3b: set[str] = set()
    for p, k, v, h in zip(prods, iks, valid, in_idx):
        if not v or h:
            continue
        fams, ok3b = prod_info[p]
        novel_keys_3a.add(k)
        for f in fams:
            novel_3a[f] += 1
        if ok3b:
            novel_keys_3b.add(k)
            for f in fams:
                novel_3b[f] += 1
    if dump is not None:
        _write_pool(task, dump, counts_t, is_target, ks)
    hit3a = sorted({h["family"] for h in hits})
    hit3b = sorted({h["family"] for h in hits if h["tanimoto"] < C.TAU_CLUSTER})
    out.update({
        "n_parents_3a": n_par["3a"], "n_parents_3b": n_par["3b"],
        "hit_1step_3a": bool(hit3a), "hit_1step_3b": bool(hit3b),
        "families_1step_3a": hit3a, "families_1step_3b": hit3b,
        "hits_1step": hits[:50],
        "n_products_1step": len(prod_info),
        "n_novel_decoys_1step_3a": len(novel_keys_3a), "n_novel_decoys_1step_3b": len(novel_keys_3b),
        "novel_by_family_3a": dict(novel_3a), "novel_by_family_3b": dict(novel_3b),
        "t_1step_s": round(time.time() - t0, 2),
    })

    # ---- 2-step (only where 1-step missed) -----------------------------------------------------------------
    budget = float(task["two_step_budget_s"])
    contain = task["two_step_mode"] == "contain"
    tskel_mol = _skel_mol(tskel)
    contain_cache: dict[str, bool] = {}
    n_contain_skip = [0]
    n_contain_pass = [0]
    need = {"3a": not hit3a, "3b": not hit3b}
    two_hits: list[dict] = []
    n_two_prod: set[str] = set()
    truncated = False
    t2 = time.time()
    if task["two_step_mode"] == "full":
        need = {"3a": True, "3b": True}
    if task["do_two_step"] and (need["3a"] or need["3b"]):
        names = [n for n in TWO_STEP_REACTIONS if n in RXN_BY_NAME]
        done = False
        for n1 in names:
            if done:
                break
            r1 = RXN_BY_NAME[n1]
            for n2 in names:
                r2 = RXN_BY_NAME[n2]
                if time.time() - t2 > budget:
                    truncated = True
                    done = True
                    break
                mid_counts = counts_t - np.asarray(r2.delta, dtype=np.int64)
                if (mid_counts < 0).any():
                    continue
                fk = VNG.parent_formula_key(mid_counts, r1.delta)
                if fk is None:
                    continue
                parents = pool_by_fk.get(fk)
                if not parents:
                    continue
                for pk, psmi, pcoco in parents:
                    if pk in acc:
                        continue
                    T = tani(pk, psmi)
                    if not need["3a"] and T >= C.TAU_CLUSTER:
                        continue
                    if contain:
                        ok = contain_cache.get(pk)
                        if ok is None:
                            ps_sk = _skel_of_smiles(psmi, skel_cache)
                            pm_sk = _skel_mol(ps_sk) if ps_sk else None
                            ok = bool(pm_sk is not None and tskel_mol is not None
                                      and tskel_mol.HasSubstructMatch(pm_sk))
                            contain_cache[pk] = ok
                        if not ok:
                            n_contain_skip[0] += 1
                            continue
                        n_contain_pass[0] += 1
                    m = pmol(psmi)
                    if m is None:
                        continue
                    mids = VNG.apply_reaction_to_mol(m, r1, mid_counts)
                    for ms in mids:
                        mm = Chem.MolFromSmiles(ms)
                        if mm is None:
                            continue
                        for ps in VNG.apply_reaction_to_mol(mm, r2, counts_t):
                            n_two_prod.add(ps)
                            if is_target(ps):
                                two_hits.append({"rxn1": n1, "rxn2": n2, "family_pair": f"{family(r1)}+{family(r2)}",
                                                 "parent_key": pk, "tanimoto": round(T, 4),
                                                 "parent_in_coconut": bool(pcoco)})
                    if time.time() - t2 > budget:
                        truncated = True
                        break
        n_two_prod -= set(prod_info)
    out.update({
        "two_step_run": bool(task["do_two_step"] and (need["3a"] or need["3b"])),
        "hit_2step_3a": bool(need["3a"] and two_hits),
        "hit_2step_3b": bool(need["3b"] and any(h["tanimoto"] < C.TAU_CLUSTER for h in two_hits)),
        "family_pairs_2step": sorted({h["family_pair"] for h in two_hits}),
        "hits_2step": two_hits[:20],
        "n_products_2step_new": len(n_two_prod),
        "two_step_parents_contained": n_contain_pass[0], "two_step_parents_skipped": n_contain_skip[0],
        "two_step_truncated": truncated,
        "t_total_s": round(time.time() - t0, 2),
    })
    return out


# ---------------------------------------------------------------------------------------------------------------------

def load_parent_pool() -> tuple[dict[int, list[tuple[str, str, bool]]], dict[str, Any]]:
    from pipeline.evaluation import boardsim_ac_data as BAD

    tA = pq.read_table(C.WORK / "tierA_rows.parquet", columns=["formula_key", "key", "smiles", "in_coconut"]).to_pandas()
    coco = pq.read_table(COCONUT_PARENTS, columns=["ik14", "smiles", "formula_key"]).to_pandas().drop_duplicates("ik14")
    coco = coco.rename(columns={"ik14": "key"})
    coco["in_coconut"] = True
    n_coco_not_tierA = int((~coco["key"].isin(set(tA["key"]))).sum())
    pool = pd.concat([tA, coco[~coco["key"].isin(set(tA["key"]))]], ignore_index=True)
    banned, bstats = C.banned_keys()
    t1 = BAD.load_final_slice_t1_keys()
    excl = set(banned) | set(t1)
    n0 = len(pool)
    pool = pool[~pool["key"].isin(excl)].reset_index(drop=True)
    assert not pool["key"].isin(excl).any()
    by_fk: dict[int, list[tuple[str, str, bool]]] = defaultdict(list)
    for fk, k, s, c in zip(pool["formula_key"].to_numpy(np.uint64), pool["key"].astype(str), pool["smiles"].astype(str),
                           pool["in_coconut"].astype(bool)):
        by_fk[int(fk)].append((k, s, bool(c)))
    stats = {"tierA_rows": int(len(tA)), "coconut_parents_unique": int(len(coco)),
             "coconut_parents_not_in_tierA": n_coco_not_tierA, "pool_before_ban": int(n0),
             "pool_after_ban": int(len(pool)), "banned_keys": int(len(excl)), "banned_removed": int(n0 - len(pool)),
             "pool_formulas": int(len(by_fk)), "ban_stats": bstats}
    return by_fk, stats


def reach_flags(targets: pd.DataFrame) -> pd.DataFrame:
    """Live Reach v2 (wide + MMP-live, noref) generation of the target under 3A and strict 3B (w14_t21 logic)."""
    from pipeline.evaluation import boardsim_ac_data as BAD

    pm = pq.read_table(PARENT_SMILES_MAP).to_pandas()
    psmap = dict(zip(pm["key"].astype(str), pm["smiles"].astype(str)))
    g3a = np.zeros(len(targets), bool)
    g3b = np.zeros(len(targets), bool)
    have = np.zeros(len(targets), bool)
    fpc: dict[str, Any] = {}
    for ds, grp in targets.groupby("dataset"):
        C.assert_no_casmi([ds])
        gens = {}
        for kind in ("wide_gen_v1", "mmp_live_gen_v1"):
            p = SCORE_CACHE / f"{ds}_noref_{kind}.json"
            if p.is_file():
                gens[kind] = json.loads(p.read_text(encoding="utf-8")).get("mB", {})
        if not gens:
            continue
        for i, r in grp.iterrows():
            mid = str(r["molecule_id"])
            cands = [c for g in gens.values() for c in g.get(mid, [])]
            have[i] = any(mid in g for g in gens.values())
            acc = set(r["accepted_keys"])
            if not ({str(c["key"]) for c in cands} & acc):
                continue
            g3a[i] = True
            pk = {}
            for c in cands:
                for k in (c.get("best_parent_key"), c.get("parent_key"), c.get("seed_key")):
                    if k and str(k) in psmap:
                        pk[str(k)] = psmap[str(k)]
            ex = BAD.compute_congener_exclusions(acc, str(r["answer_smiles"]), pk, regime="tier3b",
                                                 tau_cluster=C.TAU_CLUSTER, fp_cache=fpc)
            surv = BAD.filter_generated_by_parent_exclusion(cands, ex, strict_tier3b=True)
            g3b[i] = bool({str(c["key"]) for c in surv} & acc)
    targets = targets.copy()
    targets["reach_cache_present"] = have
    targets["reach_gen_3a"] = g3a
    targets["reach_gen_3b"] = g3b
    return targets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--two-step-budget-s", type=float, default=45.0)
    ap.add_argument("--workers", type=int, default=C.MAX_WORKERS)
    ap.add_argument("--no-two-step", action="store_true")
    ap.add_argument("--tag", default="full")
    ap.add_argument("--two-step-mode", choices=("contain", "full"), default="contain",
                    help="contain: exact skeleton-containment prefilter, only where 1-step missed; full: no prefilter, "
                         "all targets (decoy-volume measurement)")
    ap.add_argument("--cohort", default="", help="restrict to targets with this cohort flag")
    ap.add_argument("--dump-pools", action="store_true",
                    help="write every 1-step candidate (+ every generating parent/reaction) per target to "
                         "build/w16_big2_db_coverage/pools_1step/<dataset>/<molecule_id>.parquet")
    args = ap.parse_args()

    tg = C.load_dev_targets()
    C.log(f"targets: {len(tg)} " + str({c: int(tg[c].sum()) for c in C.COHORTS}))
    tg = reach_flags(tg)
    C.log("reach flags done")
    by_fk, pstats = load_parent_pool()
    C.log(f"parent pool: {pstats}")
    G["pool_by_fk"] = by_fk
    G["keyset"] = C.KeySet()
    if args.cohort:
        tg = tg[tg[args.cohort]].reset_index(drop=True)
    if args.limit:
        tg = tg.sample(n=min(args.limit, len(tg)), random_state=20261207).reset_index(drop=True)
    tasks = []
    for _, r in tg.iterrows():
        cnt = rules.parse_formula(str(r["formula"]))
        if cnt is None:
            continue
        tasks.append({"molecule_id": r["molecule_id"], "smiles": r["answer_smiles"], "dataset": r["dataset"],
                      "dump_dir": str(C.WORK / "pools_1step") if args.dump_pools else "",
                      "priority": 0 if (r["enveda_0_4"] or r["timsbench"]) else (1 if r["boardsim_dev_2_3"] else 2),
                      "accepted_keys": list(r["accepted_keys"]) + [r["metric_key"]],
                      "counts": [int(x) for x in cnt], "two_step_budget_s": args.two_step_budget_s, "two_step_mode": args.two_step_mode,
                      "do_two_step": not args.no_two_step})
    tasks.sort(key=lambda t: (t["priority"], t["molecule_id"]))
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    res = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(args.workers, C.MAX_WORKERS), mp_context=get_context("fork")) as ex:
        for i, o in enumerate(ex.map(eval_target, tasks, chunksize=1)):
            res.append(o)
            if (i + 1) % 50 == 0:
                C.log(f"  {i + 1}/{len(tasks)} targets ({time.time() - t0:.0f}s)")
    rdf = pd.DataFrame(res)
    full = tg.merge(rdf, on="molecule_id", how="left")
    out_pq = C.WORK / f"derivative_recall_{args.tag}.parquet"
    keep = full.copy()
    for c in ("hits_1step", "hits_2step", "families_1step_3a", "families_1step_3b", "family_pairs_2step",
              "novel_by_family_3a", "novel_by_family_3b", "accepted_keys"):
        keep[c] = keep[c].map(lambda x: json.dumps(x, default=C._json_default))
    keep.to_parquet(out_pq, index=False)
    C.write_json(C.RES_DIR / f"derivative_recall_{args.tag}_pool_stats.json", {**pstats, "n_targets": len(tasks),
                                                                               "wall_s": round(time.time() - t0, 1)})
    C.log(f"wrote {out_pq}")


if __name__ == "__main__":
    main()
