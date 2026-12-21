#!/usr/bin/env python3
"""Wave 26B Mechanism 3 — Strictly Unsupervised COCONUT-vs-COCONUT Transform Mining (0.0 CU, 0 Eval Reads).

Mines clean Tier-0 COCONUT parents (`clean_parents.parquet`, `in_coconut == True`, `parent_tier == 0`,
`0` overlap with `final_slice_t1.txt`, `0` evaluation molecules read!) via Bemis-Murcko scaffold
grouping to discover:
  1. High-frequency natural-product exact formula deltas `ΔF = F(B) - F(A)` NOT covered by any
     of `w24b`'s 109 reactions (`69` unique 1-step deltas).
  2. High-frequency same-scaffold COCONUT pairs whose `ΔF` IS in `w24b`'s 69 deltas (or `ΔF == 0`)
     YET `w24b`'s 109 1-step SMIRKS fail to connect `A -> B` (exposing missing SMIRKS patterns
     like aliphatic C-methylation, sugar swaps, lactone/ring opening-closing, regioisomer shifts,
     or missing forward acylations/glycosylations!).

Outputs:
  - `pipeline/results/w26b_c3_2step_mitm_reach/step1a_coconut_transform_mining.json`
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import mass_vnp as MV
from pipeline.paths import INPUTS

W24B_ASSETS = INPUTS / "w24b_u2_tier01_rxns"
RES_DIR = Path(__file__).resolve().parent
ZERO_DELTA = tuple([0] * len(rules.ELEMENTS))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def delta_to_str(d: tuple[int, ...]) -> str:
    return "".join(f"{el}{c:+d}" for el, c in zip(rules.ELEMENTS, d) if c != 0) or "0(ISO)"


def _scaffold_chunk(smiles_list: list[str]) -> list[str]:
    out: list[str] = []
    for s in smiles_list:
        try:
            m = Chem.MolFromSmiles(s)
            if m is None:
                out.append("")
                continue
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
            out.append(sc or "")
        except Exception:
            out.append("")
    return out


_G_MINE: dict[str, Any] = {}


def _check_unexplained_chunk(pairs: list[tuple[int, int, tuple[int, ...]]]) -> dict[str, Any]:
    """Check whether same-scaffold clean COCONUT pair (A, B) with delta d is reached by w24b's 109 1-step rxns."""
    g = _G_MINE
    smis: list[str] = g["smis"]
    fks: np.ndarray = g["fks"]
    rxns_by_delta: dict[tuple[int, ...], list[VNG.Reaction]] = g["rxns_by_delta"]

    explained = Counter()
    unexplained = Counter()
    examples_unexp: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for ia, ib, d_tup in pairs:
        sa, sb = smis[ia], smis[ib]
        ds = delta_to_str(d_tup)
        rlist = rxns_by_delta.get(d_tup)
        if not rlist:
            unexplained[ds] += 1
            if len(examples_unexp[ds]) < 3:
                examples_unexp[ds].append((sa, sb))
            continue
        ma = VNG._prepare_parent_mol(sa)
        if ma is None:
            continue
        tb = rules.unpack_keys(np.array([int(fks[ib])], dtype=np.uint64))[0].astype(np.int64)
        hit = False
        for rxn in rlist:
            outs = VNG.apply_reaction_to_mol(ma, rxn, tb, max_products=16)
            if sb in outs:
                hit = True
                break
        if hit:
            explained[ds] += 1
        else:
            unexplained[ds] += 1
            if len(examples_unexp[ds]) < 3:
                examples_unexp[ds].append((sa, sb))

    return {
        "explained": dict(explained),
        "unexplained": dict(unexplained),
        "examples_unexp": dict(examples_unexp),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--n-coco", type=int, default=120000, help="Clean COCONUT parents to group by Murcko scaffold")
    ap.add_argument("--max-check-pairs", type=int, default=15000, help="Pairs to verify against w24b 109 1-step SMIRKS")
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    # Strictly clean COCONUT parents ONLY (0 eval reads, 0 final_slice_t1 overlap)
    assets = MV.load_mass_vnp_assets(W24B_ASSETS, log=log)
    prot_keys = BAD.load_final_slice_t1_keys()

    coco_idx = np.flatnonzero((assets["p_tier"] == 0) & assets["p_coco"])
    assert len(set(assets["p_ck"][i] for i in coco_idx) & prot_keys) == 0, "LEAK: protected key in COCONUT!"
    if len(coco_idx) > args.n_coco:
        coco_idx = np.sort(rng.choice(coco_idx, size=args.n_coco, replace=False))
    log(f"Mining strictly unsupervised clean COCONUT parents: n={len(coco_idx):,} (0 eval reads)")

    smis = [assets["p_smi"][int(i)] for i in coco_idx]
    fks = assets["p_fk"][coco_idx].copy()
    masses = assets["p_mass"][coco_idx].copy()

    # Compute Murcko scaffolds in parallel
    chunk_sz = max(1, (len(smis) + args.workers * 4 - 1) // (args.workers * 4))
    chunks = [smis[i : i + chunk_sz] for i in range(0, len(smis), chunk_sz)]
    scaffolds: list[str] = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as ex:
        for res in ex.map(_scaffold_chunk, chunks):
            scaffolds.extend(res)
    assert len(scaffolds) == len(smis)

    by_scaf: dict[str, list[int]] = defaultdict(list)
    for idx, sc in enumerate(scaffolds):
        if sc and len(sc) >= 6:  # non-trivial ring scaffold
            by_scaf[sc].append(idx)

    multi_scafs = [idxs for idxs in by_scaf.values() if 2 <= len(idxs) <= 80]
    log(f"Found {len(by_scaf):,} distinct Murcko scaffolds; {len(multi_scafs):,} multi-member scaffolds (2..80 mols)")

    # Unpack formulas for all sampled COCONUT mols
    fvecs = rules.unpack_keys(fks).astype(np.int64)

    # Build w24b 109-reaction delta set and lookup
    rxns_109: list[VNG.Reaction] = assets["u2_rxns"]
    rxns_by_delta_109: dict[tuple[int, ...], list[VNG.Reaction]] = defaultdict(list)
    for r in rxns_109:
        rxns_by_delta_109[r.delta].append(r)
    deltas_109 = set(rxns_by_delta_109.keys())

    # Mine formula deltas across same-scaffold COCONUT pairs!
    # Also compute unordered |ΔF| and directed ΔF (both directions A->B and B->A)
    delta_pair_counts = Counter()
    delta_scaf_counts = Counter()
    delta_missing_109_counts = Counter()
    delta_missing_109_scafs = Counter()
    sample_pairs_for_check: list[tuple[int, int, tuple[int, ...]]] = []

    for idxs in multi_scafs:
        # Subsample pairs within large scaffolds so no single steroid/flavone scaffold dominates
        m = len(idxs)
        if m > 20:
            idxs_use = rng.choice(idxs, size=20, replace=False).tolist()
        else:
            idxs_use = idxs
        seen_d_scaf: set[tuple[int, ...]] = set()
        for a_pos in range(len(idxs_use)):
            ia = idxs_use[a_pos]
            fa = fvecs[ia]
            for b_pos in range(a_pos + 1, len(idxs_use)):
                ib = idxs_use[b_pos]
                fb = fvecs[ib]
                diff = fb - fa
                # Skip huge mass differences (> 400 Da)
                dm = abs(float(masses[ib] - masses[ia]))
                if dm > 400.0:
                    continue
                d_ab = tuple(int(x) for x in diff.tolist())
                d_ba = tuple(-int(x) for x in diff.tolist())
                for d_dir, u, v in ((d_ab, ia, ib), (d_ba, ib, ia)):
                    delta_pair_counts[d_dir] += 1
                    seen_d_scaf.add(d_dir)
                    if d_dir != ZERO_DELTA and d_dir not in deltas_109:
                        delta_missing_109_counts[d_dir] += 1
                    # Reservoir-like random sampling for SMIRKS explainability audit
                    if len(sample_pairs_for_check) < args.max_check_pairs * 4:
                        sample_pairs_for_check.append((u, v, d_dir))
        for d_dir in seen_d_scaf:
            delta_scaf_counts[d_dir] += 1
            if d_dir != ZERO_DELTA and d_dir not in deltas_109:
                delta_missing_109_scafs[d_dir] += 1

    # Audit SMIRKS coverage on sampled pairs (stratified: focus on top 60 overall deltas including ZERO_ISO)
    top_60_deltas = {d for d, _ in delta_scaf_counts.most_common(60)}
    filtered_check = [p for p in sample_pairs_for_check if p[2] in top_60_deltas]
    if len(filtered_check) > args.max_check_pairs:
        pick = rng.choice(len(filtered_check), size=args.max_check_pairs, replace=False)
        filtered_check = [filtered_check[int(i)] for i in pick]

    log(f"Auditing w24b 109-reaction 1-step SMIRKS coverage on {len(filtered_check):,} same-scaffold COCONUT pairs...")
    _G_MINE.clear()
    _G_MINE.update({"smis": smis, "fks": fks, "rxns_by_delta": dict(rxns_by_delta_109)})
    p_chunk = max(1, (len(filtered_check) + args.workers * 4 - 1) // (args.workers * 4))
    p_chunks = [filtered_check[i : i + p_chunk] for i in range(0, len(filtered_check), p_chunk)]

    exp_tot = Counter()
    unexp_tot = Counter()
    ex_unexp: dict[str, list[tuple[str, str]]] = defaultdict(list)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as ex:
        for r in ex.map(_check_unexplained_chunk, p_chunks):
            exp_tot.update(r["explained"])
            unexp_tot.update(r["unexplained"])
            for k, v in r["examples_unexp"].items():
                if len(ex_unexp[k]) < 3:
                    ex_unexp[k].extend(v[: 3 - len(ex_unexp[k])])

    # Print Top-40 overall same-scaffold deltas & SMIRKS gap, and Top-40 MISSING (not in 109) deltas!
    top_overall = []
    log("\n=== TOP 40 SAME-SCAFFOLD CLEAN COCONUT DELTAS (0 EVAL READS) ===")
    for d_tup, n_sc in delta_scaf_counts.most_common(40):
        ds = delta_to_str(d_tup)
        dm = float(np.asarray(d_tup, dtype=np.float64) @ rules.MASSES)
        in109 = d_tup in deltas_109
        e_c = int(exp_tot.get(ds, 0))
        u_c = int(unexp_tot.get(ds, 0))
        cov = (100.0 * e_c / max(1, e_c + u_c)) if (e_c + u_c) > 0 else 0.0
        rec = {
            "delta_str": ds,
            "delta": list(d_tup),
            "delta_mass": round(dm, 5),
            "n_scaffolds": int(n_sc),
            "n_pairs": int(delta_pair_counts[d_tup]),
            "in_w24b_109": in109,
            "audit_explained": e_c,
            "audit_unexplained": u_c,
            "smirks_1step_cov_pct": round(cov, 1),
        }
        top_overall.append(rec)
        log(
            f"  {ds:16s} dm={dm:+8.3f} | scafs={n_sc:5d} pairs={delta_pair_counts[d_tup]:6d} "
            f"| in109={str(in109):5s} | 1stepCov={cov:5.1f}% ({e_c}/{e_c + u_c})"
        )

    top_missing = []
    log("\n=== TOP 40 MISSING DELTAS NOT IN W24B 109 (STRICTLY UNSUPERVISED COCONUT) ===")
    for d_tup, n_sc in delta_missing_109_scafs.most_common(40):
        ds = delta_to_str(d_tup)
        dm = float(np.asarray(d_tup, dtype=np.float64) @ rules.MASSES)
        rec = {
            "delta_str": ds,
            "delta": list(d_tup),
            "delta_mass": round(dm, 5),
            "n_scaffolds": int(n_sc),
            "n_pairs": int(delta_missing_109_counts[d_tup]),
        }
        top_missing.append(rec)
        log(f"  {ds:16s} dm={dm:+8.3f} | scafs={n_sc:5d} pairs={delta_missing_109_counts[d_tup]:6d}")

    report = {
        "schema_version": "w26b_step1a_coconut_transform_mining/v1",
        "elapsed_s": round(time.time() - t0, 1),
        "eval_reads": 0,
        "casmi_files_read": 0,
        "final_slice_t1_overlap": 0,
        "n_coconut_sampled": len(coco_idx),
        "n_multi_scaffolds": len(multi_scafs),
        "top_40_overall_deltas": top_overall,
        "top_40_missing_from_109_deltas": top_missing,
        "examples_unexplained_by_delta": dict(ex_unexp),
    }
    out_p = RES_DIR / "step1a_coconut_transform_mining.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"Saved {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
