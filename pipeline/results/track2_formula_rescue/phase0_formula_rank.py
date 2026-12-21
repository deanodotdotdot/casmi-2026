"""Phase 0 of Idea #22 (parent-grounded formula rescue): the pre-run check the research report asks for.

1. Reproduces the failure-anatomy audit's Stage-1 cascade (`pipeline/results/track2_mmp_edit/audit_misses.py`,
   Step 1A: vnp1 + regio_swap + vnp2 + glyco_recomb at min_modcos 0.45, the top-2 formulas read from the frozen
   `wave_d_s4_t1a` noref ranking with the answer's rows removed) on the natural-product folds 0-4, and takes the
   misses whose true formula is outside those top-2 (the audit's bucket `1_wrong_top2_formula`).
2. For each of them:
   (a) the true formula's place in the formula ranking (`formula_rank/scores.parquet`, llr descending among the
       formulas with a known structure): with the answer in the index (Condition A) and with it deleted (Condition B),
       whether the cut by share hands it on, and whether it is in the top-2 the Reach v2 evaluation used (the cube's
       Condition-A `formula_rank`);
   (b) per delta family of the Reach generators, whether a reference parent with modcos >= 0.68 and n_matched >= 3
       exists whose F_parent + dF is the true formula (noref hide list, the answer's keys excluded as parents);
   (c) given the true formula (an oracle), whether that family's own generator then makes the answer.

Reads no CASMI file and no molecule of the `external_check` fold. Writes `phase0_formula_rank.json` beside itself and
its per-molecule cache to this checkout's `build/track2_formula_rescue/`.

  nice -n 10 env NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=1 .venv/bin/python -I pipeline/results/track2_formula_rescue/phase0_formula_rank.py
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import catalog as CAT
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.formula import rules
from pipeline.formula_to_isomer import deep_reach_gen as DRG
from pipeline.formula_to_isomer import formula_rescue_gen as FRG
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import posterior as post
from pipeline.formula_to_isomer import stage as f2i
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT

NP_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
PROCESSES = 4
MIN_MODCOS = 0.68
MIN_MATCHED = 3


def _formula_counts(mol: Chem.Mol) -> np.ndarray:
    """audit_misses._formula_counts: atoms plus implicit hydrogens, no charge correction."""
    c = np.zeros(len(rules.ELEMENTS), dtype=np.int64)
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym in rules.INDEX:
            c[rules.INDEX[sym]] += 1
        h = atom.GetTotalNumHs()
        if h > 0:
            c[rules.INDEX["H"]] += h
    return c


def _fstr(fk: int | None) -> str:
    if fk is None or fk < 0:
        return ""
    return rules.formula_strings(rules.unpack_keys([int(fk)]))[0]


def _top2_def1(df_m: pd.DataFrame | None, tkeys: set[str]) -> tuple[list[int], list[dict]]:
    """The audit's definition: first two distinct formula keys by formula_rank among the frozen ranked rows that are
    not the answer, and the top-5 such rows as seeds."""
    if df_m is None or df_m.empty:
        return [], []
    df_b = df_m[~df_m["key"].astype(str).isin(tkeys)]
    seen_f: list[int] = []
    for fk in df_b.sort_values("formula_rank", kind="mergesort")["formula_key"].to_numpy(np.uint64):
        if int(fk) not in seen_f:
            seen_f.append(int(fk))
            if len(seen_f) >= 2:
                break
    seeds = [
        {"smiles": str(r["smiles"]), "formula_key": int(r["formula_key"]), "rank": i, "score": float(r["score"]), "key": str(r["key"])}
        for i, (_, r) in enumerate(df_b.head(5).iterrows(), start=1)
    ]
    return seen_f, seeds


def _audit_cascade(ds_mols, top_f, seeds_B, del_map, spectra_path, hide_p, ref, pidx, idx) -> set[str]:
    """audit_misses.py Step 1A, line for line (min_modcos 0.45; processes 4). Returns the molecules it reaches."""
    hit: set[str] = set()
    rem = [m for m in ds_mols if m not in hit]
    if rem:
        fs = VNS.load_flat_spectra(spectra_path, rem)
        hd, _ = read_hide(hide_p, rem, ref)
        p1, _ = VNG.find_grounded_parents(rem, {m: top_f[m] for m in rem}, fs, ref, pidx, hidden=hd,
                                          excluded_parent_keys_by_mol={m: del_map[m] for m in rem}, max_parents_per_mol=12, min_modcos=0.45)
        v1, _ = VNG.generate_grounded_virtual_candidates(p1, idx, deleted_keys_by_mol={m: del_map[m] for m in rem}, max_virtual_per_mol=24, processes=PROCESSES)
        for m in rem:
            if {r["key"] for r in v1.get(m, ())} & del_map[m]:
                hit.add(m)
    rem = [m for m in ds_mols if m not in hit]
    if rem:
        vr, _ = DRG.generate_regio_swap_candidates({m: seeds_B[m] for m in rem}, idx, deleted_keys_by_mol={m: del_map[m] for m in rem},
                                                   max_candidates_per_mol=120, paired_cap_per_seed=32, include_paired=True, processes=PROCESSES)
        for m in rem:
            if {r["key"] for r in vr.get(m, ())} & del_map[m]:
                hit.add(m)
    rem = [m for m in ds_mols if m not in hit]
    if rem:
        fs = VNS.load_flat_spectra(spectra_path, rem)
        hd, _ = read_hide(hide_p, rem, ref)
        p2, _ = DRG.find_grounded_2step_parents(rem, {m: top_f[m] for m in rem}, fs, ref, pidx, hidden=hd,
                                                excluded_parent_keys_by_mol={m: del_map[m] for m in rem}, max_parents_per_mol=8, min_modcos=0.45)
        v2, _ = DRG.generate_grounded_2step_candidates(p2, idx, deleted_keys_by_mol={m: del_map[m] for m in rem}, max_virtual_per_mol=24, processes=PROCESSES)
        for m in rem:
            if {r["key"] for r in v2.get(m, ())} & del_map[m]:
                hit.add(m)
    rem = [m for m in ds_mols if m not in hit]
    if rem:
        fs = VNS.load_flat_spectra(spectra_path, rem)
        hd, _ = read_hide(hide_p, rem, ref)
        ms2_ev = GR.detect_ms2_conjugate_evidence(rem, fs)
        pg, _ = GR.find_grounded_conjugate_parents(rem, {m: top_f[m] for m in rem}, fs, ref, pidx, hidden=hd,
                                                   excluded_parent_keys_by_mol={m: del_map[m] for m in rem}, max_parents_per_mol=10, min_modcos=0.45)
        vg1, _ = GR.generate_conjugate_recomb_candidates(pg, idx, ms2_evidence_by_mol=ms2_ev, deleted_keys_by_mol={m: del_map[m] for m in rem},
                                                         max_virtual_per_mol=24, processes=PROCESSES)
        vg2, _ = GR.generate_core_recomb_candidates({m: seeds_B[m] for m in rem}, idx, deleted_keys_by_mol={m: del_map[m] for m in rem},
                                                    max_candidates_per_mol=32, processes=PROCESSES)
        for m in rem:
            if ({r["key"] for r in vg1.get(m, ())} | {r["key"] for r in vg2.get(m, ())}) & del_map[m]:
                hit.add(m)
    return hit


def _formula_place(fk_rows: np.ndarray, llr_rows: np.ndarray, n_rows: np.ndarray, ndel_rows: np.ndarray, f_true: int) -> dict:
    """Where f_true stands among one molecule's scored formulas, in Condition A and B, and under the cut by share."""
    rank_a = FRG.condition_safe_formula_ranking(fk_rows, llr_rows, n_rows, None)
    rank_b = FRG.condition_safe_formula_ranking(fk_rows, llr_rows, n_rows, ndel_rows)
    ra = rank_a.index(f_true) + 1 if f_true in rank_a else None
    rb = rank_b.index(f_true) + 1 if f_true in rank_b else None
    out = {"rank_a": ra, "rank_b": rb, "n_ranked_a": len(rank_a), "n_ranked_b": len(rank_b)}
    for tag, nn in (("a", n_rows), ("b", np.maximum(n_rows - ndel_rows, 0))):
        ok = np.isfinite(llr_rows)
        fk_s, ll_s, n_s = fk_rows[ok], llr_rows[ok], nn[ok]
        order = np.lexsort((fk_s, -ll_s))
        fk_s, ll_s, n_s = fk_s[order], ll_s[order], n_s[order]
        made = f2i.cut(np.zeros(len(fk_s), np.int64), n_s, ll_s, post.TOP_SHARE, "share", post.MIN_SHARE, post.A)
        taken = made["taken"]
        pos = np.flatnonzero(fk_s == np.uint64(f_true))
        out[f"handed_on_{tag}"] = bool(taken[pos[0]]) if len(pos) else False
        out[f"n_handed_on_{tag}"] = int(taken.sum())
    return out


def main() -> int:
    t0 = time.time()
    DC.assert_no_casmi(NP_DATASETS)
    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    molecules = molecules[molecules["dataset"].astype(str).isin(NP_DATASETS)]
    dev = molecules[molecules["fold"].astype(str) != "external_check"]
    truth = J._load_truth_keys(NP_DATASETS, base=base)

    truth_smiles: dict[str, str] = {}
    for ds in NP_DATASETS:
        sol = pd.read_csv(CAT.solution_path(ds))
        truth_smiles.update(dict(zip(sol["molecule_id"].astype(str), sol["smiles"].astype(str))))

    # the cube's Condition-A formula ranks (what the Reach v2 dev04 evaluation used for its top-2)
    b_np = base[base["dataset"].astype(str).isin(NP_DATASETS)]
    cube_top2: dict[str, list[int]] = {}
    for mid, g in b_np.groupby(b_np["molecule_id"].astype(str), sort=False):
        seen: list[int] = []
        for fk in g.sort_values("formula_rank", kind="mergesort")["formula_key"].to_numpy(np.uint64):
            if int(fk) not in seen:
                seen.append(int(fk))
                if len(seen) >= 2:
                    break
        cube_top2[mid] = seen

    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    mmp_lib = MEG.MMPLibrary.from_json(INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json")
    print(f"Reference {ref.n:,} spectra; RefParentIndex {pidx.n_parents:,} parents ({pidx.seconds_to_build}s)", flush=True)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", NP_DATASETS, ("noref",))

    cache = OUT / "track2_formula_rescue"
    cache.mkdir(parents=True, exist_ok=True)
    cascade_p = cache / "phase0_cascade.json"
    if cascade_p.is_file():
        cdata = json.loads(cascade_p.read_text())
        misses, reach_summary = cdata["misses"], cdata["reach_summary"]
        print(f"reusing the cascade of {cascade_p}", flush=True)
    else:
        misses = []
        reach_summary = {}
        for ds in NP_DATASETS:
            ds_mols = sorted(dev.loc[dev["dataset"].astype(str) == ds, "molecule_id"].astype(str).tolist())
            ds_mols = [m for m in ds_mols if truth.get(m)]
            rk_df = pq.read_table(base_dirs[(ds, "noref")] / "ranked.parquet").to_pandas()
            by_mid = {str(m): g.sort_values("rank", kind="mergesort") for m, g in rk_df.groupby("molecule_id", sort=False)}
            del_map = {m: set(truth[m]) for m in ds_mols}
            top_f, seeds_B = {}, {}
            for m in ds_mols:
                top_f[m], seeds_B[m] = _top2_def1(by_mid.get(m), del_map[m])
            spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
            hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet"
            t1 = time.time()
            hit = _audit_cascade(ds_mols, top_f, seeds_B, del_map, spectra_path, hide_p, ref, pidx, idx)
            miss = [m for m in ds_mols if m not in hit]
            reach_summary[ds] = {"n": len(ds_mols), "audit_stage1_reached": len(hit), "missed": len(miss)}
            print(f"[{ds}] n={len(ds_mols)} reached={len(hit)} missed={len(miss)} ({time.time() - t1:.1f}s)", flush=True)
            for m in miss:
                misses.append({"dataset": ds, "molecule_id": m, "top2_def1": top_f[m], "truth_keys": sorted(del_map[m])})
        cascade_p.write_text(json.dumps({"misses": misses, "reach_summary": reach_summary}, indent=1) + "\n")

    # The true formula and the bucket `1_wrong_top2_formula`. The bucket follows the audit's rule exactly
    # (`_formula_counts`, -1 when the counts fail the rules); the place analysis uses the formula key the index files
    # the answer under (`structures.neutral_form`), which is the key the formula stage ranks.
    from pipeline.formula_to_isomer import structures

    bucket1: list[dict] = []
    n_parse = 0
    n_key_differs = 0
    for rec in misses:
        smi_t = truth_smiles.get(rec["molecule_id"], "")
        mol_t = Chem.MolFromSmiles(smi_t)
        if mol_t is None:
            continue
        n_parse += 1
        c = _formula_counts(mol_t).reshape(1, -1)
        f_audit = int(rules.pack_keys(c)[0]) if rules.valid(c)[0] else -1
        nf = structures.neutral_form(smi_t)
        f_index = int(nf.formula_key) if nf is not None and nf.formula_key is not None else f_audit
        rec["f_audit"] = f_audit
        rec["f_true"] = f_index
        n_key_differs += int(f_index != f_audit)
        if f_audit not in rec["top2_def1"]:
            bucket1.append(rec)
    print(f"misses={len(misses)} parseable={n_parse} bucket1={len(bucket1)} audit_key_differs_from_index_key={n_key_differs}", flush=True)

    # (a) The formula ranking, Condition A and B
    rows_out: list[dict] = []
    by_ds: dict[str, list[dict]] = {}
    for rec in bucket1:
        by_ds.setdefault(rec["dataset"], []).append(rec)
    for ds, recs in by_ds.items():
        mids = {r["molecule_id"] for r in recs}
        sc = pq.read_table(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "formula_rank" / "scores.parquet",
                           columns=["molecule_id", "formula_key", "llr"]).to_pandas()
        sc = sc[sc["molecule_id"].astype(str).isin(mids)]
        fm = pq.read_table(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "formula" / "molecules.parquet",
                           columns=["molecule_id", "window_lo", "window_hi"]).to_pandas()
        win = {str(m): (np.asarray(lo, float), np.asarray(hi, float)) for m, lo, hi in zip(fm["molecule_id"], fm["window_lo"], fm["window_hi"])}
        for rec in recs:
            m = rec["molecule_id"]
            f_true = int(rec["f_true"])
            tk = set(rec["truth_keys"])
            g = sc[sc["molecule_id"].astype(str) == m]
            fk_rows = g["formula_key"].to_numpy(np.uint64)
            llr_rows = g["llr"].to_numpy(np.float64)
            spans = idx.spans(fk_rows)
            n_rows = (spans[:, 1] - spans[:, 0]).astype(np.int64)
            ndel = np.zeros(len(n_rows), np.int64)
            # Only a formula that files one of the answer's keys loses entries when the answer is deleted: the answer's
            # own formula, plus (to be safe) every small formula, whose keys are cheap to read.
            near = (n_rows > 0) & ((n_rows <= max(1, len(tk)) + 2) | (fk_rows == np.uint64(max(f_true, 0))))
            for i in np.flatnonzero(near):
                ks = set(idx.table.column("key").slice(int(spans[i, 0]), int(n_rows[i])).to_pylist())
                ndel[i] = len(ks & tk)
            a, b = idx.span(f_true) if f_true >= 0 else (0, 0)
            n_true = int(b - a)
            n_true_del = len(set(idx.table.column("key").slice(a, b - a).to_pylist()) & tk) if b > a else 0
            place = _formula_place(fk_rows, llr_rows, n_rows, ndel, f_true) if len(fk_rows) else {"rank_a": None, "rank_b": None}
            lo, hi = win.get(m, (np.zeros(0), np.zeros(0)))
            mass_t = float(rules.unpack_keys([f_true])[0].astype(np.float64) @ rules.MASSES) if f_true >= 0 else float("nan")
            in_window = bool(((mass_t >= lo) & (mass_t < hi)).any()) if len(lo) else False
            scored = bool((fk_rows == np.uint64(f_true)).any()) if f_true >= 0 else False
            ra, rb = place.get("rank_a"), place.get("rank_b")
            if rb is not None and rb <= 2:
                cat = "B_rank_1_2"
            elif rb is not None and rb <= 8:
                cat = "B_rank_3_8"
            elif rb is not None and rb <= 20:
                cat = "B_rank_9_20"
            elif rb is not None:
                cat = "B_rank_gt20"
            elif scored and n_true > 0 and n_true_del >= n_true:
                cat = "absent_in_B_only_answer_holds_formula"
            elif not in_window:
                cat = "not_enumerated_outside_window"
            else:
                cat = "not_scored_other"
            rows_out.append({
                "dataset": ds, "molecule_id": m, "f_true": f_true, "f_audit": int(rec["f_audit"]), "formula": _fstr(f_true), "mass": round(mass_t, 5),
                "in_window": in_window, "scored": scored, "n_entries_a": n_true, "n_entries_b": n_true - n_true_del,
                "rank_a": ra, "rank_b": rb, "handed_on_a": place.get("handed_on_a"), "handed_on_b": place.get("handed_on_b"),
                "n_handed_on_a": place.get("n_handed_on_a"), "in_cube_top2": f_true in cube_top2.get(m, []),
                "top2_def1": [int(x) for x in rec["top2_def1"]], "cube_top2": cube_top2.get(m, []), "category": cat,
                "truth_keys": sorted(tk),
            })

    # (b) parents per family at F_true, (c) oracle generation
    fam_deltas = {f: FRG.family_deltas(f, mmp_lib=mmp_lib, mmp_top_n_deltas=120) for f in FRG.ALL_FAMILIES}
    fam_deltas_mmp_all = FRG.family_deltas(FRG.FAMILY_MMP, mmp_lib=mmp_lib, mmp_top_n_deltas=10**6)
    row_by_mid = {r["molecule_id"]: r for r in rows_out}
    leak_checks = {"answer_as_parent": 0, "hidden_pairs_skipped": 0, "excluded_parent_dropped_after_finder": 0}
    for ds, recs in by_ds.items():
        mids = [r["molecule_id"] for r in recs]
        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        fs = VNS.load_flat_spectra(spectra_path, mids)
        hd, _ = read_hide(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet", mids, ref)
        del_map = {m: set(row_by_mid[m]["truth_keys"]) for m in mids}
        targets = {m: ([row_by_mid[m]["f_true"]] if row_by_mid[m]["f_true"] >= 0 else []) for m in mids}
        ms2_ev = GR.detect_ms2_conjugate_evidence(mids, fs)
        for tag, mc, mm in (("strict", MIN_MODCOS, MIN_MATCHED), ("loose", 0.50, 2)):
            for fam in list(FRG.ALL_FAMILIES) + ["mmp_all"]:
                dl = fam_deltas_mmp_all if fam == "mmp_all" else fam_deltas[fam]
                parents, pst = FRG.find_rescue_parents(mids, targets, fs, ref, pidx, dl, hidden=hd, excluded_parent_keys_by_mol=del_map,
                                                       min_modcos=mc, min_matched=mm, max_parents_per_mol=24)
                leak_checks["hidden_pairs_skipped"] += int(pst.get("reference_pairs_hidden", 0))
                leak_checks["excluded_parent_dropped_after_finder"] += int(pst.get("n_excluded_parent_dropped", 0))
                for m in mids:
                    ps = parents.get(m, [])
                    leak_checks["answer_as_parent"] += sum(1 for p in ps if str(p["parent_key"]) in del_map[m])
                    row_by_mid[m][f"parents_{tag}_{fam}"] = len(ps)
                    row_by_mid[m][f"best_modcos_{tag}_{fam}"] = round(max((float(p["modcos"]) for p in ps), default=0.0), 4)
                if tag != "strict":
                    continue
                gen_fam = FRG.FAMILY_MMP if fam == "mmp_all" else fam
                rows = FRG.generate_family_candidates(gen_fam, parents, idx, deleted_keys_by_mol=del_map, mmp_lib=mmp_lib,
                                                      ms2_evidence_by_mol=ms2_ev, max_raw_per_family=64, processes=PROCESSES)
                for m in mids:
                    keys = [r["key"] for r in rows.get(m, ())]
                    hitpos = [i + 1 for i, k in enumerate(keys) if k in del_map[m]]
                    row_by_mid[m][f"oracle_hit_{fam}"] = bool(hitpos)
                    row_by_mid[m][f"oracle_hit_pos_{fam}"] = hitpos[0] if hitpos else None
                    row_by_mid[m][f"oracle_n_{fam}"] = len(keys)
        print(f"[{ds}] parents and oracle generation done ({time.time() - t0:.0f}s)", flush=True)

    fams = list(FRG.ALL_FAMILIES)

    def _summ(rs: list[dict]) -> dict:
        s: dict = {"n": len(rs), "category": dict(sorted(Counter(r["category"] for r in rs).items())),
                   "in_cube_top2": sum(r["in_cube_top2"] for r in rs),
                   "in_window": sum(r["in_window"] for r in rs),
                   "single_structure_formula_absent_in_B": sum(r["n_entries_b"] == 0 for r in rs)}
        for tag in ("strict", "loose"):
            s[f"parent_{tag}"] = {f: sum(r.get(f"parents_{tag}_{f}", 0) > 0 for r in rs) for f in fams + ["mmp_all"]}
            s[f"parent_{tag}"]["any_family"] = sum(any(r.get(f"parents_{tag}_{f}", 0) > 0 for f in fams) for r in rs)
            s[f"parent_{tag}"]["any_family_incl_mmp_all"] = sum(any(r.get(f"parents_{tag}_{f}", 0) > 0 for f in fams + ["mmp_all"]) for r in rs)
        s["oracle_hit"] = {f: sum(bool(r.get(f"oracle_hit_{f}")) for r in rs) for f in fams + ["mmp_all"]}
        s["oracle_hit"]["any_family"] = sum(any(r.get(f"oracle_hit_{f}") for f in fams) for r in rs)
        s["oracle_hit"]["any_family_incl_mmp_all"] = sum(any(r.get(f"oracle_hit_{f}") for f in fams + ["mmp_all"]) for r in rs)
        par = [r for r in rs if any(r.get(f"parents_strict_{f}", 0) > 0 for f in fams)]
        s["parent_strict_by_category"] = dict(sorted(Counter(r["category"] for r in par).items()))
        ora = [r for r in rs if any(r.get(f"oracle_hit_{f}") for f in fams)]
        s["oracle_hit_by_category"] = dict(sorted(Counter(r["category"] for r in ora).items()))
        s["oracle_hit_not_in_cube_top2"] = sum(not r["in_cube_top2"] for r in ora)
        s["oracle_hit_reachable_by_mode_ii_rank3_8"] = sum(r["category"] == "B_rank_3_8" for r in ora)
        s["oracle_hit_reachable_by_mode_i_in_window"] = sum(r["in_window"] and not r["in_cube_top2"] for r in ora)
        return s

    summary = {
        "what": "Phase 0 of Idea #22: the audit's wrong-top-2-formula misses on np folds 0-4 (no external_check molecule)",
        "reach_summary_audit_cascade": reach_summary,
        "n_misses": len(misses),
        "n_misses_parseable": n_parse,
        "n_bucket1_wrong_top2_formula": len(bucket1),
        "n_audit_key_differs_from_index_key": n_key_differs,
        "all": _summ(rows_out),
        "by_dataset": {ds: _summ([r for r in rows_out if r["dataset"] == ds]) for ds in NP_DATASETS},
        "leak_checks": leak_checks,
        "thresholds": {"min_modcos": MIN_MODCOS, "min_matched": MIN_MATCHED, "loose": {"min_modcos": 0.50, "min_matched": 2}},
        "families": {f: len(fam_deltas[f]) for f in fams} | {"mmp_all": len(fam_deltas_mmp_all)},
        "molecules": rows_out,
        "casmi_files_read": 0,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = Path(__file__).resolve().parent / "phase0_formula_rank.json"
    out_json.write_text(json.dumps(summary, indent=1, default=lambda o: int(o) if isinstance(o, np.integer) else str(o)) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "molecules"}, indent=1, default=str))
    print(f"wrote {out_json} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
