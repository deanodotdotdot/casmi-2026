"""Parity checks for the AnaCross packing refactor (CPU only, 0 CU).

1. Potentials: the refactored pack + sharded scorer (`score_reach_anacross.py local --tag bench2`) must reproduce
   the first benchmark (v1 script, `reach_anacross_scores_bench_sample.parquet`) on the shared variants.
2. Tier 3B: the packer's congener rule (packed Morgan r2 2048 bits of `RefStructs.fp`, Tanimoto >= tau) must agree with
   `boardsim_ac_data.morgan2048_fp` + `compute_congener_exclusions(regime="tier3b", tau_cluster=0.72)` on the same
   answers and the same reference structures.

    .venv/bin/python -I pipeline/results/w16_reach_ana_ma1a/check_pack_parity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.results.w15_ma0c_reach_w13c1 import strict_io  # noqa: E402

strict_io.install_read_guards()

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.paths import OUT  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
OUT_DIR = OUT / "w16_reach_ana_ma1a"
KEYS = ["dataset", "molecule_id", "condition", "key", "variant"]


def potential_parity() -> dict:
    old = pq.read_table(OUT_DIR / "reach_anacross_scores_bench_sample.parquet").to_pandas()
    new = pq.read_table(OUT_DIR / "ana_packs" / "bench2" / "sample_features.parquet").to_pandas()
    shared = sorted(set(old["variant"]) & set(new["variant"]))
    old = old[old["variant"].isin(shared)]
    new = new[new["variant"].isin(shared)]
    m = old.merge(new, on=KEYS, how="outer", suffixes=("_v1", "_v2"), indicator=True)
    both = m[m["_merge"] == "both"]
    fin = np.isfinite(both["pot_v1"].to_numpy(float)) & np.isfinite(both["pot_v2"].to_numpy(float))
    d = np.abs(both["pot_v1"].to_numpy(float)[fin] - both["pot_v2"].to_numpy(float)[fin])
    out = {"shared_variants": shared, "rows_v1": int(len(old)), "rows_v2": int(len(new)),
           "rows_matched": int(len(both)), "rows_only_v1": int((m["_merge"] == "left_only").sum()),
           "rows_only_v2": int((m["_merge"] == "right_only").sum()),
           "covered_agree": int((both["covered_v1"].astype(bool) == both["covered_v2"].astype(bool)).sum()),
           "pot_both_finite": int(fin.sum()),
           "pot_max_abs_diff": float(d.max()) if len(d) else None,
           "pot_median_abs_diff": float(np.median(d)) if len(d) else None,
           "pot_n_diff_gt_1e-3": int((d > 1e-3).sum())}
    if "n_relatives_v1" in both:
        out["n_relatives_agree"] = int((both["n_relatives_v1"].to_numpy() == both["n_relatives_v2"].to_numpy()).sum())
    return out


def tier3b_parity(n_answers: int = 40, n_refs: int = 20000, seed: int = 0) -> dict:
    """Same answers, same sampled reference structures, tau 0.72: the packer's rule (`congener_names` on
    `common.chem_record(...)["fp2"]` against `RefStructs.fp`) versus `boardsim_ac_data.compute_congener_exclusions(
    regime="tier3b", tau_cluster=0.72)` over a key map of the same structures. The packer searches the whole reference
    (a superset of boardsim's shortlist-only search), so on any shared key set the two must give the same keys."""
    from pipeline.evaluation import boardsim_ac_data as BAD
    from pipeline.isomer_rank.reference import Reference
    from pipeline.isomer_rank import REFERENCE_DIR
    from pipeline.orth_anacross import common as C
    from pipeline.orth_anacross import prod_scorer as PS
    from pipeline.results.w16_reach_ana_ma1a import score_reach_anacross as SRA

    rs = PS.load_reference_side({}, Reference(REFERENCE_DIR), SRA.REF_STRUCTS, SRA.REF_META, log=lambda *_: None)["rs"]
    rng = np.random.default_rng(seed)
    known, _pool = SRA.load_inputs()
    ans = known[known["is_answer"].astype(bool)].drop_duplicates("smiles").sample(n=n_answers, random_state=seed)
    res = {"answers": 0, "refs_per_answer": int(n_refs), "tau": 0.72, "keys_packer": 0, "keys_boardsim": 0,
           "symmetric_difference": 0, "boardsim_not_packer": 0, "packer_not_boardsim": 0,
           "answers_with_congeners": 0, "packer_extra_tanimoto_rdkit_min": None}
    for a_smi, a_key in zip(ans["smiles"].astype(str), ans["key"].astype(str)):
        rec = C.chem_record(a_smi)
        if rec is None:
            continue
        fa = rec["fp2"]
        # sample: every structure the packer names (so congeners are present) plus random structures
        inter = np.bitwise_count(rs.fp & fa[None, :]).sum(-1, dtype=np.int64)
        union = rs.pop + int(np.bitwise_count(fa).sum()) - inter
        t = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        near = np.flatnonzero(t >= 0.5)
        idx = np.unique(np.r_[near, rng.choice(len(rs), size=min(n_refs, len(rs)), replace=False)])
        sub_keys = {str(k) for k in rs.keys[idx]}
        pk = {k for k in SRA.congener_names(rs, fa, 0.72) if k in sub_keys}
        k2s = {str(rs.keys[i]): str(rs.smiles[i]) for i in idx}
        bk = BAD.compute_congener_exclusions({a_key}, a_smi, k2s, regime="tier3b", tau_cluster=0.72) - {a_key}
        res["answers"] += 1
        res["keys_packer"] += len(pk)
        res["keys_boardsim"] += len(bk)
        res["symmetric_difference"] += len(pk ^ bk)
        res["boardsim_not_packer"] += len(bk - pk)
        res["packer_not_boardsim"] += len(pk - bk)
        if pk - bk:  # why the packer names more: RDKit Tanimoto of those extra structures on boardsim's own route
            from rdkit import DataStructs
            fa_rd = BAD.morgan2048_fp(a_smi)
            ts = [DataStructs.TanimotoSimilarity(fa_rd, BAD.morgan2048_fp(k2s[k])) for k in pk - bk if BAD.morgan2048_fp(k2s[k]) is not None]
            if ts:
                cur = res["packer_extra_tanimoto_rdkit_min"]
                res["packer_extra_tanimoto_rdkit_min"] = round(min(ts) if cur is None else min(cur, min(ts)), 4)
                res.setdefault("packer_extra_examples", []).extend(
                    [{"answer": a_smi, "ref": k2s[k]} for k in sorted(pk - bk)[:1]][: max(0, 3 - len(res.get("packer_extra_examples", [])))])
        res["answers_with_congeners"] += int(bool(bk))
    return res


def main() -> int:
    out = {"potentials_v1_vs_v2": potential_parity(), "tier3b_tau072": tier3b_parity(), **strict_io.lock_receipt()}
    (RES_DIR / "pack_parity.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
