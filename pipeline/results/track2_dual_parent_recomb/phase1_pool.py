"""Phase 1 for dual-parent recombination (Deep Research Idea #29): the production generator on folds 0 to 4, its
FLARE v2 + ens4 pre-filter, how many disjoint rescues survive each cut size, and the count of pairs to score.

The generator is `pipeline/formula_to_isomer/dual_parent_recomb_gen.py` (shipped grounded parent search, top-12
parents with modified cosine >= 0.45, peak-mask rule with margin 2, one cut per parent with at most 40 cuttable
bonds, at most 200,000 stitch attempts per molecule). Labels enter only as the leave-answer-out deletion in
Condition B (the answer's keys, its plain InChIKey block and the keys of its noref-hidden identity group are refused as
parents and exempted from the "already in the index" rule) and, after generation, to check whether a candidate is
the answer.

Sub-commands
------------
  generate --dataset DS   candidates for noref/twins x A/B, every new candidate kept (the raw cap is applied later)
  score    --dataset DS   ens4 (zscore_mean, the shipped Stage-1 mapping) and FLARE v2 of the raw-capped candidates
  summarize               survival per cut size, total pool size against the installed Reach v2 live pool,
                          Condition-A load, the pairs to score, and agreement with the Phase 0 audit

Writes this checkout's `build/track2_dual_parent_recomb/phase1/` and `phase1_pool.json` in this folder. CPU only: the
RDKit pool uses at most 4 processes pinned to one thread; the scorers run with 2 fingerprint processes and 2 torch
threads. Reads no CASMI file.
"""
from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from pipeline.formula_to_isomer import dual_parent_recomb_gen as DPR
from pipeline.paths import INPUTS, OUT

RES_DIR = Path(__file__).resolve().parent
WORK = OUT / "track2_dual_parent_recomb" / "phase1"
# The installed Reach v2 pools (main checkout, read-only); byte-identical to the provisional ones Phase 0 read
# (`phase0_recheck_installed.json`).
SIBLING_POOLS = INPUTS / "track2_reach_v2" / "score_cache" / "pools"
NP_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
DEV_DATASETS = (*NP_DATASETS, "gnps_timstof_stress")
MODES = ("noref", "twins")
CONDS = ("A", "B")
RAW_CAP = 64
CUT_SIZES = (1, 2, 3, 4, 6, 8)
GEN_CFG = DPR.DualParentRecombConfig(enabled=True, max_raw_per_mol=100_000)
LOCAL_SCORE_CAP = 10_000


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _audit_module():
    sys.path.insert(0, str(RES_DIR))
    import phase0_headroom_audit as A  # noqa: E402

    return A


def run_generate(ds: str) -> None:
    from pipeline.isomer_rank.library_match import read_hide

    A = _audit_module()
    t0 = time.time()
    ctx = A.load_context(ds)
    pt = A.ParentTables()
    mols = ctx["mols"]
    fs = ctx["fs"]
    deltas = DPR.default_parent_deltas(top_n_mmp=GEN_CFG.mmp_top_n_deltas)
    hidden = {}
    for mode in MODES:
        hp = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
        hidden[mode], _ = read_hide(hp, mols, pt.ref)
    hid_noref = A._hidden_by_mol(hidden["noref"], pt.ref.n)
    excl_b: dict[str, set[str]] = {}
    for mi, mid in enumerate(mols):
        gkeys = {pt.key_str(int(pt.skey[r])) for r in hid_noref.get(mi, set())}
        excl_b[mid] = set(ctx["alias"][mid]) | gkeys
    deleted_b = {mid: set(ctx["alias"][mid]) for mid in mols}
    out_dir = WORK / "gen"
    out_dir.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        for cond in CONDS:
            rows, st = DPR.generate_dual_parent_candidates(
                mols, ctx["top_f"][cond], fs, pt.ref, pt.pidx, pt.idx, hidden=hidden[mode],
                excluded_parent_keys_by_mol=excl_b if cond == "B" else None,
                deleted_keys_by_mol=deleted_b if cond == "B" else None,
                deltas=deltas, cfg=GEN_CFG, processes=4, log=_log,
            )
            DPR.assert_rows_contract(rows)
            if cond == "B":
                for mid, rr in rows.items():
                    for r in rr:
                        if {r["parent_key"], r["parent_key_j"]} & excl_b[mid]:
                            raise AssertionError(f"Condition B parent is the answer: {ds} {mid}")
            payload = {"dataset": ds, "mode": mode, "cond": cond, "stats": st, "rows": rows}
            (out_dir / f"{ds}_{mode}_{cond}.json").write_text(json.dumps(payload) + "\n")
            _log(f"[{ds}] {mode}/{cond}: {st['n_new']:,} new, {st['n_kept_raw']:,} kept ({time.time() - t0:.0f} s)")


def _load_gen(ds: str) -> dict[tuple[str, str], dict[str, Any]]:
    out = {}
    for mode in MODES:
        for cond in CONDS:
            p = WORK / "gen" / f"{ds}_{mode}_{cond}.json"
            out[(mode, cond)] = json.loads(p.read_text())
    return out


def run_score(ds: str) -> None:
    from pipeline.evaluation import dev04_cube as DC
    from pipeline.evaluation import judge as J
    from pipeline.isomer_rank import colab_batch_score as CBS
    from pipeline.isomer_rank import deep_reach_wide as DRW
    from pipeline.isomer_rank import virtual_np_stage as VNS
    from pipeline.isomer_rank.stage import read_spectra

    t0 = time.time()
    CBS.enforce_casmi_lock(dataset=ds)
    gen = _load_gen(ds)
    pairs: list[tuple[str, str]] = []
    for (mode, cond), g in gen.items():
        for mid, rows in g["rows"].items():
            for r in rows[:RAW_CAP]:
                pairs.append((str(mid), str(r["smiles"])))
    pairs = list(dict.fromkeys(pairs))
    _log(f"[{ds}] {len(pairs):,} unique (molecule, SMILES) pairs to pre-filter")
    need = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(DC.resolve_cube_dir(), channels=need)
    known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
    mols_all = known["mols"]
    spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
    CBS.enforce_casmi_lock(dataset=ds, spectra_path=spectra_path)
    spec_rk = read_spectra(spectra_path, list(mols_all), ranker_columns=True)
    sdir = WORK / "scores"
    sdir.mkdir(parents=True, exist_ok=True)
    e_p, f_p = sdir / f"{ds}_stage1_ens4.parquet", sdir / f"{ds}_stage1_flare2.parquet"
    ens4: dict[tuple[str, str], float] = {}
    fl2: dict[tuple[str, str], float] = {}
    if e_p.is_file():
        d = pd.read_parquet(e_p)
        ens4 = {(m, s): float(v) for m, s, v in zip(d["molecule_id"], d["smiles"], d["score"])}
    if f_p.is_file():
        d = pd.read_parquet(f_p)
        fl2 = {(m, s): float(v) for m, s, v in zip(d["molecule_id"], d["smiles"], d["score"])}
    st_e = DRW.score_pairs_ens4(mols_all, pairs, spectra_path, known["rk_stats"], ens4, processes=2, spec_rk=spec_rk, threads=2)
    _log(f"[{ds}] ens4 {st_e}")
    pd.DataFrame([(m, s, v) for (m, s), v in ens4.items()], columns=["molecule_id", "smiles", "score"]).to_parquet(e_p)
    st_f = DRW.score_pairs_flare2(mols_all, pairs, spectra_path, fl2, processes=2, spec_rk=spec_rk)
    _log(f"[{ds}] flare2 {st_f}")
    pd.DataFrame([(m, s, v) for (m, s), v in fl2.items()], columns=["molecule_id", "smiles", "score"]).to_parquet(f_p)
    meta = {"dataset": ds, "n_pairs": len(pairs), "ens4": st_e, "flare2": st_f, "seconds": round(time.time() - t0, 1)}
    (sdir / f"{ds}_meta.json").write_text(json.dumps(meta, indent=1) + "\n")


def _stats(vals: Sequence[float]) -> dict[str, float]:
    if not len(vals):
        return {"n": 0}
    a = np.asarray(vals, np.float64)
    return {"n": int(len(a)), "mean": round(float(a.mean()), 3), "median": float(np.median(a)),
            "p90": float(np.quantile(a, 0.9)), "max": float(a.max())}


def run_summarize() -> dict[str, Any]:
    A = _audit_module()
    from pipeline.evaluation import catalog as CAT
    from pipeline.evaluation import dev04_cube as DC
    from pipeline.evaluation import judge as J

    _, molecules, base, _ = DC.load_cube(DC.resolve_cube_dir(), channels=[])
    phase0 = {}
    for ds in DEV_DATASETS:
        p = OUT / "track2_dual_parent_recomb" / "audit" / f"{ds}.json"
        if p.is_file():
            phase0[ds] = json.loads(p.read_text())
    per_ds: dict[str, Any] = {}
    detail_rows: list[dict[str, Any]] = []
    pool_files: dict[str, Any] = {}
    stage2_pairs: dict[int, set[tuple[str, str]]] = {k: set() for k in CUT_SIZES}
    stage2_net_new: dict[int, set[tuple[str, str]]] = {k: set() for k in CUT_SIZES}
    for ds in DEV_DATASETS:
        if not (WORK / "gen" / f"{ds}_twins_B.json").is_file() or not (WORK / "scores" / f"{ds}_stage1_flare2.parquet").is_file():
            continue
        gen = _load_gen(ds)
        m = molecules[(molecules["dataset"].astype(str) == ds) & (molecules["fold"].astype(str) != "external_check")]
        mols = sorted(m["molecule_id"].astype(str))
        truth = J._load_truth_keys([ds], base=base)
        ans = CAT.answers(ds)
        alias: dict[str, set[str]] = {}
        for cid, g in ans.groupby("case_id"):
            alias[str(cid)] = set(g["metric_key"].astype(str)) | set(g["plain_ik14"].astype(str))
        for mid in mols:
            alias.setdefault(mid, set()).update(truth.get(mid, set()))
        sdir = WORK / "scores"
        e = pd.read_parquet(sdir / f"{ds}_stage1_ens4.parquet")
        f = pd.read_parquet(sdir / f"{ds}_stage1_flare2.parquet")
        ens4 = {(a, b): float(v) for a, b, v in zip(e["molecule_id"], e["smiles"], e["score"])}
        fl2 = {(a, b): float(v) for a, b, v in zip(f["molecule_id"], f["smiles"], f["score"])}
        ent: dict[str, Any] = {"n_molecules": len(mols)}
        for mode in MODES:
            lp = SIBLING_POOLS / f"{ds}_{mode}_live.parquet"
            live = pd.read_parquet(lp, columns=["molecule_id", "condition", "key"])
            pool_files[str(lp)] = {"bytes": lp.stat().st_size, "sha256": _sha256(lp)}
            live_by = {c: {str(k): set(g["key"].astype(str)) for k, g in live[live["condition"] == c].groupby("molecule_id")}
                       for c in CONDS}
            for cond in CONDS:
                g = gen[(mode, cond)]
                rows = {mid: g["rows"].get(mid, []) for mid in mols}
                raw = {mid: rr[:RAW_CAP] for mid, rr in rows.items()}
                ranked = DPR.prefilter_dual_parent(raw, ens4, fl2, cap=max(CUT_SIZES))
                e2: dict[str, Any] = {"generator_stats": {k: v for k, v in g["stats"].items() if k != "config"}}
                e2["new_per_mol_before_raw_cap"] = _stats([len(rows[mid]) for mid in mols])
                e2["raw_per_mol"] = _stats([len(raw[mid]) for mid in mols])
                if cond == "B":
                    ans_new = [mid for mid in mols if alias[mid] & {r["key"] for r in rows[mid]}]
                    ans_raw = [mid for mid in mols if alias[mid] & {r["key"] for r in raw[mid]}]
                    disj = [mid for mid in ans_new if not (alias[mid] & live_by["B"].get(mid, set()))]
                    e2["answer_new_before_raw_cap"] = len(ans_new)
                    e2["answer_new_after_raw_cap"] = len(ans_raw)
                    e2["disjoint_before_prefilter"] = len(disj)
                    e2["disjoint_before_prefilter_after_raw_cap"] = len([x for x in disj if x in ans_raw])
                    e2["disjoint_ids"] = sorted(disj)
                    if ds in phase0:
                        a0 = {r["molecule_id"] for r in phase0[ds]["per_molecule"]
                              if r["pset"] == "shipped_deltas" and r["mode"] == mode and r["cond"] == "B" and r["answer_new_mask"]}
                        e2["agreement_with_phase0_answer_new_mask"] = {"phase0": len(a0), "phase1": len(ans_new),
                                                                       "both": len(a0 & set(ans_new))}
                surv: dict[str, Any] = {}
                for k in CUT_SIZES:
                    kept = {mid: ranked.get(mid, [])[:k] for mid in mols}
                    lk = live_by[cond]
                    tot = [len(lk.get(mid, set()) | {r["key"] for r in kept[mid]}) for mid in mols]
                    added = [len({r["key"] for r in kept[mid]} - lk.get(mid, set())) for mid in mols]
                    sk: dict[str, Any] = {"total_pool_per_mol": _stats(tot), "added_per_mol": _stats(added)}
                    if cond == "B":
                        s_ids = [mid for mid in disj if alias[mid] & {r["key"] for r in kept[mid]}]
                        sk["disjoint_surviving"] = len(s_ids)
                        sk["disjoint_surviving_ids"] = sorted(s_ids)
                    surv[str(k)] = sk
                    for mid in mols:
                        for r in kept[mid]:
                            stage2_pairs[k].add((mid, r["key"]))
                            if r["key"] not in lk.get(mid, set()):
                                stage2_net_new[k].add((mid, r["key"]))
                e2["by_cut_size"] = surv
                if cond == "B":
                    for mid in disj:
                        rr = rows[mid]
                        keys = [r["key"] for r in rr]
                        hit = next(i for i, r in enumerate(rr) if r["key"] in alias[mid])
                        rk = [r["key"] for r in ranked.get(mid, [])]
                        pos = next((i + 1 for i, kk in enumerate(rk) if kk in alias[mid]), None)
                        rec = rr[hit]
                        small = min(_heavy(p) for p in rec["pieces"])
                        detail_rows.append({"dataset": ds, "molecule_id": mid, "mode": mode, "raw_position": hit + 1,
                                            "n_new": len(keys), "prefilter_position": pos, "smiles": rec["smiles"],
                                            "parent_key": rec["parent_key"], "parent_key_j": rec["parent_key_j"],
                                            "pieces": rec["pieces"], "smaller_piece_heavy_atoms": small,
                                            "n_routes": rec["n_routes"], "mask_union": rec["mask_union"]})
                ent[f"{mode}/{cond}"] = e2
        per_ds[ds] = ent
    slices = {"np_0_4": [d for d in NP_DATASETS if d in per_ds], "enveda_0_4": [d for d in ("enveda_natural_products",) if d in per_ds]}
    slice_tab: dict[str, Any] = {}
    for sname, dsl in slices.items():
        st: dict[str, Any] = {}
        for mode in MODES:
            b = [per_ds[d][f"{mode}/B"] for d in dsl]
            st[mode] = {
                "disjoint_before_prefilter": sum(x["disjoint_before_prefilter"] for x in b),
                "disjoint_after_raw_cap": sum(x["disjoint_before_prefilter_after_raw_cap"] for x in b),
                "surviving_by_cut_size": {str(k): sum(x["by_cut_size"][str(k)]["disjoint_surviving"] for x in b) for k in CUT_SIZES},
                "added_per_mol_mean_B_by_cut_size": {str(k): round(float(np.average(
                    [x["by_cut_size"][str(k)]["added_per_mol"]["mean"] for x in b], weights=[per_ds[d]["n_molecules"] for d in dsl])), 3)
                    for k in CUT_SIZES},
                "total_pool_mean_B_by_cut_size": {str(k): round(float(np.average(
                    [x["by_cut_size"][str(k)]["total_pool_per_mol"]["mean"] for x in b], weights=[per_ds[d]["n_molecules"] for d in dsl])), 3)
                    for k in CUT_SIZES},
            }
        slice_tab[sname] = st
    rec = {
        "what": "Phase 1 of dual-parent recombination (Idea #29): production generator, FLARE v2 + ens4 pre-filter, survival per cut size",
        "generator_config": asdict(GEN_CFG),
        "raw_cap_per_mol": RAW_CAP,
        "cut_sizes": list(CUT_SIZES),
        "slices": slice_tab,
        "per_dataset": per_ds,
        "stage2_unique_pairs_by_cut_size": {str(k): len(v) for k, v in stage2_pairs.items()},
        "stage2_unique_pairs_net_of_live_pools_by_cut_size": {str(k): len(v) for k, v in stage2_net_new.items()},
        "local_score_cap": LOCAL_SCORE_CAP,
        "installed_live_pools": pool_files,
        "disjoint_rescue_details": detail_rows,
        "casmi_files_read": 0,
    }
    (RES_DIR / "phase1_pool.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    _log(f"np_0_4: {slice_tab.get('np_0_4')}")
    _log(f"stage-2 pairs by cut size: {rec['stage2_unique_pairs_by_cut_size']} (net of live {rec['stage2_unique_pairs_net_of_live_pools_by_cut_size']})")
    return rec


def _heavy(piece_smiles: str) -> int:
    from rdkit import Chem

    m = Chem.MolFromSmiles(piece_smiles)
    return -1 if m is None else sum(1 for a in m.GetAtoms() if a.GetAtomicNum() > 1)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("generate", "score"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", required=True, choices=DEV_DATASETS)
    sub.add_parser("summarize")
    a = ap.parse_args(argv)
    if a.cmd == "generate":
        run_generate(a.dataset)
    elif a.cmd == "score":
        run_score(a.dataset)
    else:
        run_summarize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
