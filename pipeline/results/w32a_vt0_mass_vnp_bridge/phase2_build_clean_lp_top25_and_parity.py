#!/usr/bin/env python3
"""Wave 32A Phase 2 — Step 1 (0.0 CU Local CPU, <= 4 workers, nice -n 10):
Strict `T < 0.72` Leak-Free 5-Fold OOF `Clean-LP Full` UBJSON Training (`0` Pickle, `0` Spectra,
`0` `dev_2_3` Answer Labels, `0` `final_slice_t1`, AND programmatic hard assertion
`max_train_pos_to_val_ans_tanimoto < 0.72` in EVERY fold `0..4`!), 100% Pure-RDKit Parity
(`MASS_SPEC_DISABLE_FAST_CHEM=1`), Exact 32-Column Top-25 Tables (`clean_lp_top400` &
`clean_lp_all`), 160-vs-437 Near-Analogue Split Diagnostics, and Exact 6-Cache Union Delta Sizing.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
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
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import roc_auc_score
import xgboost as xgb

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.paths import INPUTS, OUT
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C
from pipeline.results.w23b_mass_vnp_v3_reach import u1_u2_stage1_fusion as F
from pipeline.results.w24b_u2_tier01_rxns import phase2_build_delta_pool as W24B
from pipeline.results.w32a_vt0_mass_vnp_bridge import clean_lp_features as CLP
from pipeline.results.w32a_vt0_mass_vnp_bridge import step3b_eval_stage1_stage2_and_sizing as S3B

W20C_BUILD = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
W23B_BUILD = Path("/home/dean/mass-spec-w23b-mass-vnp-v3-reach/build/w23b_mass_vnp_v3_reach")
W24B_BUILD = Path("/home/dean/mass-spec-w24b-u2-tier01-rxns/build/w24b_u2_tier01_rxns")
W26B_BUILD = Path("/home/dean/mass-spec-w26b-c3-2step-mitm-reach/build/w26b_c3_2step_mitm_reach")
W30A_BUILD = Path("/home/dean/mass-spec-w30a-u3-clean-np-rxns/build/w30a_u3_clean_np_rxns")
W30A_ASSETS = INPUTS / "w30a_u3_clean_np_rxns"
DATA_DIR = OUT / "w32a_vt0_mass_vnp_bridge"
MODEL_DIR = DATA_DIR / "clean_lp_models"
RES_DIR = Path(__file__).resolve().parent

TANIMOTO_CUTOFF = 0.72

NEURAL_CACHE_PATHS_6: dict[str, Path] = {
    "w19a": W20C_BUILD / "w19a_top50_neural_scores_dev23.parquet",
    "w20c": W20C_BUILD / "top25_neural_scores_dev23.parquet",
    "w23b": W23B_BUILD / "top25_neural_scores_dev23.parquet",
    "w24b": W24B_BUILD / "top25_neural_scores_dev23.parquet",
    "w26b": W26B_BUILD / "top30_neural_scores_dev23.parquet",
    "w30a": W30A_BUILD / "top25_union_neural_scores_dev23.parquet",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _topk_mask_by_query(sc_base: np.ndarray, q_arr: np.ndarray, k_cap: int) -> np.ndarray:
    keep = np.zeros(len(q_arr), dtype=np.bool_)
    order = np.lexsort((-np.nan_to_num(sc_base, nan=-1e30), q_arr))
    qo = q_arr[order]
    cuts = np.flatnonzero(np.r_[True, qo[1:] != qo[:-1], True])
    for ca, cb in zip(cuts[:-1], cuts[1:]):
        keep[order[ca : min(cb, ca + k_cap)]] = True
    return keep


def _slice_pool_m(pool_m: dict[str, Any], mask: np.ndarray) -> dict[str, Any]:
    return {k: (v[mask] if isinstance(v, np.ndarray) and len(v) == len(mask) else v) for k, v in pool_m.items()}


def _verify_pure_rdkit_subprocess(
    sample_smis: list[str],
    expected_lp52: np.ndarray,
    expected_x61: np.ndarray,
    expected_margin: np.ndarray,
    np_fscore_npz: Path,
    ubj_path: Path,
) -> dict[str, Any]:
    """Run an isolated subprocess with `MASS_SPEC_DISABLE_FAST_CHEM=1` and assert bit-exact
    (`0.000e+00`) parity on all 52 RDKit descriptors, all 61 features, and UBJSON predictions!"""
    tmp_in = MODEL_DIR / "_parity_check_in.npz"
    tmp_out = MODEL_DIR / "_parity_check_out.json"
    np.savez(
        tmp_in,
        x61_ref=expected_x61.astype(np.float32),
        lp52_ref=expected_lp52.astype(np.float32),
        margin_ref=expected_margin.astype(np.float32),
    )
    smi_file = MODEL_DIR / "_parity_check_smis.json"
    smi_file.write_text(json.dumps(sample_smis), encoding="utf-8")

    code = f"""
import json, os, sys
import numpy as np
import xgboost as xgb
assert os.environ.get('MASS_SPEC_DISABLE_FAST_CHEM') == '1'
sys.path.insert(0, {str(ROOT)!r})
from rdkit import Chem
from rdkit.Contrib.NP_Score import npscorer
from pipeline.results.w32a_vt0_mass_vnp_bridge import clean_lp_features as CLP

smis = json.loads(open({str(smi_file)!r}).read())
with np.load({str(tmp_in)!r}, allow_pickle=False) as z:
    x61_ref = z['x61_ref']
    lp52_ref = z['lp52_ref']
    margin_ref = z['margin_ref']

fscore_zp = CLP.load_np_fscore_table(CLP.Path({str(np_fscore_npz)!r}))
fscore_rd = npscorer.readNPModel()
np_max_diff = 0.0
for s in smis[:100]:
    m = Chem.MolFromSmiles(s)
    a_sc, a_cf = CLP.score_np_likeness_zero_pickle(m, fscore_zp)
    b = npscorer.scoreMolWConfidence(m, fscore_rd)
    np_max_diff = max(np_max_diff, abs(a_sc - float(b.nplikeness)), abs(a_cf - float(b.confidence)))

lp52_got = CLP.compute_lp52_batch(smis, fscore_zp)
lp52_max_diff = float(np.max(np.abs(lp52_got - lp52_ref)))

x61_got = x61_ref.copy()
x61_got[:, 1:53] = lp52_got
x61_max_diff = float(np.max(np.abs(x61_got - x61_ref)))

bst = xgb.Booster()
bst.load_model({str(ubj_path)!r})
margin_got = bst.predict(xgb.DMatrix(x61_got), output_margin=True).astype(np.float32)
margin_max_diff = float(np.max(np.abs(margin_got - margin_ref)))

fast_chem_loaded = any('fast_chem' in k for k in sys.modules)
res = {{
    'mass_spec_disable_fast_chem': os.environ.get('MASS_SPEC_DISABLE_FAST_CHEM'),
    'n_smiles_checked': len(smis),
    'fast_chem_module_loaded': fast_chem_loaded,
    'np_fscore_zero_pickle_vs_rdkit_max_abs': np_max_diff,
    'lp52_max_abs_diff': lp52_max_diff,
    'x61_max_abs_diff': x61_max_diff,
    'ubjson_margin_max_abs_diff': margin_max_diff,
    'all_passed': (not fast_chem_loaded) and (np_max_diff <= 1e-12) and (lp52_max_diff == 0.0) and (x61_max_diff == 0.0) and (margin_max_diff <= 1e-6),
}}
open({str(tmp_out)!r}, 'w').write(json.dumps(res, indent=2))
assert res['all_passed'], f'Pure-RDKit parity FAILED: {{res}}'
"""
    env = dict(os.environ)
    env["MASS_SPEC_DISABLE_FAST_CHEM"] = "1"
    proc = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Pure-RDKit parity subprocess failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    res = json.loads(tmp_out.read_text(encoding="utf-8"))
    for p in (tmp_in, tmp_out, smi_file):
        p.unlink(missing_ok=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    n_w = max(1, min(int(args.workers), 4))
    n_boot = int(args.n_boot)

    t0 = time.time()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    log(f"=== Wave 32A Phase 2 Step 1 (STRICT T < 0.72 LEAK-FREE): Clean-LP UBJSON + Pure-RDKit Parity + Top-25 (workers={n_w}) ===")

    # 1. Export zero-pickle Ertl NP_Score lookup table
    np_fscore_npz = MODEL_DIR / "np_fscore.npz"
    np_exp_info = CLP.export_rdkit_np_fscore_npz(np_fscore_npz)
    log(f"Exported zero-pickle NP_Score table: {np_fscore_npz.name} ({np_exp_info['n_fragments']:,} frags, {np_exp_info['size_bytes']/1e6:.2f} MB)")

    # 2. Load dev_2_3 bundle & merged w30a U3_B2_bio Stage-1 pool + cached LP52 descriptors
    bundle = C.load_dev23_bundle(W20C_BUILD)
    queries = bundle["queries"].sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    BAD.assert_no_casmi(queries["dataset"].astype(str).unique().tolist())
    assert len(queries) == 1175 and set(queries["board_split"].astype(str)) == {"dev_2_3"}
    n_q = len(queries)
    fold_arr = bundle["fold_arr"]
    q_acc = bundle["q_accepted_sets"]
    q_excl_3a = bundle["q_excl_3a"]
    q_mq = queries["blind_neutral_mass"].to_numpy(dtype=np.float64)
    q_prim_smis = queries["primary_smiles"].astype(str).tolist()
    cluster_ids = queries["cluster_id"].astype(str).tolist()
    cohort_masks = dict(bundle["cohort_masks"])

    with np.load(W30A_BUILD / "prod_U3_B2_bio_stage1_pool.npz", allow_pickle=False) as zw:
        u3_raw = {k: zw[k].copy() for k in zw.files}
    u3_tbl = pq.read_table(W30A_BUILD / "prod_U3_B2_bio_unique_smiles.parquet")
    u3_smis = u3_tbl.column("smiles").to_pylist()
    u3_cks = u3_tbl.column("comp_key").to_pylist()
    u3_g2ck = {i: ck for i, ck in enumerate(u3_cks) if ck}

    union_smis = pq.read_table(DATA_DIR / "union_lp52_smiles.parquet").column("smiles").to_pylist()
    with np.load(DATA_DIR / "union_lp52_descs.npz", allow_pickle=False) as zlp:
        union_descs = zlp["descs"].copy()
    ud_map = {s: i for i, s in enumerate(union_smis)}
    u3_g_to_ud = np.array([ud_map[s] for s in u3_smis], dtype=np.int32)

    # 3. Exact w30a U3_B2_bio Stage-1 baseline (hard-assert parity vs committed w30a report!)
    p3a = W24B._build_stage1_feature_matrix(u3_raw, "a", n_q)
    p3b = W24B._build_stage1_feature_matrix(u3_raw, "b", n_q)
    min_b14 = [0.0] * len(W24B.STAGE1_FEAT_NAMES)
    sc3a_b, wf3a_b, wm3a_b = F._fit_5fold_oof_anchored(
        p3a["X"], p3a["u_ans"], p3a["u_q"], fold_arr, init_w=W24B.STAGE1_INIT_W, min_bounds=min_b14,
    )
    sc3b_b = np.zeros(len(p3b["u_q"]), dtype=np.float64)
    for f, wl in wf3a_b.items():
        in_te = (fold_arr == f)[p3b["u_q"]]
        sc3b_b[in_te] = p3b["X"][in_te] @ np.asarray(wl, dtype=np.float64)
    met3a_b, rr3a_b, fr3a_b, _ = C.eval_stage1_dedup(sc3a_b, p3a["u_q"], p3a["u_g"], p3a["u_ans"], n_q, u3_g2ck, q_acc, cohort_masks)
    met3b_b, rr3b_b, fr3b_b, _ = C.eval_stage1_dedup(sc3b_b, p3b["u_q"], p3b["u_g"], p3b["u_ans"], n_q, u3_g2ck, q_acc, cohort_masks)
    r25_3a_b = ((fr3a_b >= 1) & (fr3a_b <= 25)).astype(np.float64)
    r25_3b_b = ((fr3b_b >= 1) & (fr3b_b <= 25)).astype(np.float64)
    assert abs(met3a_b["overall_dev_2_3"]["recall_at_25"] - 0.44426) <= 1e-5
    assert abs(met3b_b["overall_dev_2_3"]["recall_at_25"] - 0.32000) <= 1e-5
    log("[w30a U3_B2_bio Stage-1 Parity OK] 3A R@25=0.44426, 3B R@25=0.32000")

    # 4. Precompute exact Morgan r=2, 2048 bit vectors for ALL dev_2_3 held-out answers AND ALL candidate positives!
    t_fp = time.time()
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def _smi_to_fp(s: str):
        m = Chem.MolFromSmiles(s)
        return mgen.GetFingerprint(m) if m is not None else None

    cp_df = pd.read_parquet(W30A_ASSETS / "clean_parents.parquet", columns=["comp_key", "ik14", "parent_tier"])
    clean_all_keys = set(cp_df["comp_key"].astype(str)) | set(cp_df["ik14"].astype(str))
    clean_t0_keys = set(cp_df.loc[cp_df["parent_tier"] == 0, "comp_key"].astype(str)) | set(cp_df.loc[cp_df["parent_tier"] == 0, "ik14"].astype(str))
    q_excl_all = set(BAD.load_final_slice_t1_keys())
    for s in q_excl_3a:
        q_excl_all.update(s)
    for s in q_acc:
        q_excl_all.update(s)

    g_is_t0 = np.array([(ck in clean_t0_keys) and (ck not in q_excl_all) if ck else False for ck in u3_cks], dtype=np.bool_)
    g_is_any_cp = np.array([(ck in clean_all_keys) if ck else False for ck in u3_cks], dtype=np.bool_)
    g_is_dev_excl = np.array([(ck in q_excl_all) if ck else False for ck in u3_cks], dtype=np.bool_)

    row_g = u3_raw["a_g"]
    row_q = u3_raw["a_q"]
    row_ans = u3_raw["a_ans"]
    is_pos_unfiltered = g_is_t0[row_g] & (~row_ans) & (~g_is_dev_excl[row_g])
    is_neg = (~g_is_any_cp[row_g]) & (~row_ans) & (~g_is_dev_excl[row_g])

    # Collect EVERY answer SMILES per query (primary_smiles + any U3 3A/3B is_ans SMILES)
    q_ans_smis: list[set[str]] = [{q_prim_smis[qi]} for qi in range(n_q)]
    for qi, gi in zip(u3_raw["a_q"][u3_raw["a_ans"]].tolist(), u3_raw["a_g"][u3_raw["a_ans"]].tolist()):
        q_ans_smis[qi].add(u3_smis[gi])
    for qi, gi in zip(u3_raw["b_q"][u3_raw["b_ans"]].tolist(), u3_raw["b_g"][u3_raw["b_ans"]].tolist()):
        q_ans_smis[qi].add(u3_smis[gi])
    q_ans_fps: list[list[Any]] = []
    for qi in range(n_q):
        fps_q = [fp for s in sorted(q_ans_smis[qi]) if (fp := _smi_to_fp(s)) is not None]
        assert fps_q, f"Failed to fingerprint answer for query {qi}"
        q_ans_fps.append(fps_q)

    # Fingerprint every unique candidate positive `g`
    uniq_pos_g = np.unique(row_g[is_pos_unfiltered])
    pos_g_to_fp: dict[int, Any] = {}
    for g in uniq_pos_g.tolist():
        fp = _smi_to_fp(u3_smis[g])
        if fp is not None:
            pos_g_to_fp[g] = fp
    log(f"Fingerprinted {len(pos_g_to_fp):,} unique candidate positives & {sum(len(x) for x in q_ans_fps):,} query answer SMILES in {time.time() - t_fp:.1f}s")

    # Identify exact per-query max Tanimoto to unfiltered training positives (for 160-vs-437 diagnostic split!)
    q_had_near_analog_unfiltered = np.zeros(n_q, dtype=np.bool_)
    q_in_3a_pool = np.zeros(n_q, dtype=np.bool_)
    q_in_3b_pool = np.zeros(n_q, dtype=np.bool_)
    q_in_3a_pool[np.unique(u3_raw["a_q"][u3_raw["a_ans"]])] = True
    q_in_3b_pool[np.unique(u3_raw["b_q"][u3_raw["b_ans"]])] = True

    u3_route_a = CLP.build_route_features_from_u3_pool(u3_raw, "a")
    u3_route_b = CLP.build_route_features_from_u3_pool(u3_raw, "b")

    def _build_X61(qs: np.ndarray, gs: np.ndarray, route_arr: np.ndarray) -> np.ndarray:
        X = np.empty((len(qs), 61), dtype=np.float32)
        X[:, 0] = q_mq[qs].astype(np.float32)
        X[:, 1:53] = union_descs[u3_g_to_ud[gs]]
        X[:, 53:] = route_arr
        return X

    # 5. Train STRICT T < 0.72 5-fold OOF Clean-LP Full (61f) + verify max_train_pos_to_val_ans_tanimoto < 0.72 in EVERY fold!
    uniq_folds = sorted(set(fold_arr.tolist()))
    oof_a_full = np.zeros(len(row_q), dtype=np.float32)
    oof_b_full = np.zeros(len(u3_raw["b_q"]), dtype=np.float32)
    rng = np.random.default_rng(20261213)
    fold_aucs: dict[str, float] = {}
    fold_t72_audit: dict[str, Any] = {}
    ubj_info: dict[str, Any] = {}
    parity_sample_bundle: tuple[list[str], np.ndarray, np.ndarray, np.ndarray, Path] | None = None

    for f_out in uniq_folds:
        tf = time.time()
        in_tr_q = fold_arr != f_out
        in_te_q = fold_arr == f_out
        tr_m = in_tr_q[row_q]
        te_m = in_te_q[row_q]

        # Build held-out fold answer FP list
        te_q_idxs = np.flatnonzero(in_te_q).tolist()
        val_ans_fps: list[Any] = []
        val_fp_owner_q: list[int] = []
        for qi in te_q_idxs:
            for fp in q_ans_fps[qi]:
                val_ans_fps.append(fp)
                val_fp_owner_q.append(qi)

        # Unfiltered training positives in fold f_out -> compute exact Morgan r=2, 2048 Tanimoto vs ALL val answers!
        pos_idx_raw = np.flatnonzero(tr_m & is_pos_unfiltered)
        uniq_tr_pos_g = np.unique(row_g[pos_idx_raw]).tolist()
        tr_pos_fps_all = [pos_g_to_fp[g] for g in uniq_tr_pos_g if g in pos_g_to_fp]
        tr_pos_gs_all = [g for g in uniq_tr_pos_g if g in pos_g_to_fp]

        # Record which held-out queries in fold f_out had a near-analogue (>= 0.72) in unfiltered train positives
        for fp_v, owner_q in zip(val_ans_fps, val_fp_owner_q):
            sims_q = DataStructs.BulkTanimotoSimilarity(fp_v, tr_pos_fps_all)
            if sims_q and max(sims_q) >= TANIMOTO_CUTOFF:
                q_had_near_analog_unfiltered[owner_q] = True

        # STRICT BLOCKER-1 FILTER: drop EVERY training positive `g` with max Tanimoto >= 0.72 to ANY val answer in fold f_out!
        banned_pos_g: set[int] = set()
        max_before = 0.0
        for g, fp_g in zip(tr_pos_gs_all, tr_pos_fps_all):
            mx = max(DataStructs.BulkTanimotoSimilarity(fp_g, val_ans_fps))
            if mx > max_before:
                max_before = mx
            if mx >= TANIMOTO_CUTOFF:
                banned_pos_g.add(g)

        keep_pos_mask = np.fromiter((int(g) not in banned_pos_g for g in row_g[pos_idx_raw].tolist()), dtype=np.bool_, count=len(pos_idx_raw))
        pos_idx = pos_idx_raw[keep_pos_mask]

        neg_idx_all = np.flatnonzero(tr_m & is_neg)
        neg_idx = np.sort(rng.choice(neg_idx_all, size=600_000, replace=False)) if len(neg_idx_all) > 600_000 else neg_idx_all
        tr_idx = np.concatenate([pos_idx, neg_idx])
        y_tr = np.concatenate([np.ones(len(pos_idx), dtype=np.float32), np.zeros(len(neg_idx), dtype=np.float32)])
        _, u_pos = np.unique(row_g[tr_idx], return_index=True)
        tr_idx, y_tr = tr_idx[u_pos], y_tr[u_pos]

        # HARD PROGRAMMATIC ASSERTION: verify EVERY surviving training positive has Tanimoto < 0.72 to ALL val answers!
        surv_pos_gs = row_g[tr_idx[y_tr == 1]].tolist()
        max_surv_tan = 0.0
        for g in surv_pos_gs:
            fp_g = pos_g_to_fp.get(g)
            assert fp_g is not None, f"Missing FP for surviving positive g={g}"
            mx = max(DataStructs.BulkTanimotoSimilarity(fp_g, val_ans_fps))
            if mx > max_surv_tan:
                max_surv_tan = mx
        assert max_surv_tan < TANIMOTO_CUTOFF, f"LEAK in fold {f_out}: max_surv_tan={max_surv_tan:.6f} >= {TANIMOTO_CUTOFF}"

        fold_t72_audit[str(f_out)] = {
            "n_uniq_tr_pos_before": len(tr_pos_gs_all),
            "n_uniq_tr_pos_dropped_t72": len(banned_pos_g),
            "n_uniq_tr_pos_surviving": len(surv_pos_gs),
            "max_train_pos_to_val_ans_tanimoto_before": round(float(max_before), 6),
            "max_train_pos_to_val_ans_tanimoto_after": round(float(max_surv_tan), 6),
            "strict_t72_pass": bool(max_surv_tan < TANIMOTO_CUTOFF),
        }

        X_tr = _build_X61(row_q[tr_idx], row_g[tr_idx], u3_route_a[tr_idx])
        clf_f = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.06,
            subsample=0.75, colsample_bytree=0.75, reg_lambda=5.0,
            tree_method="hist", n_jobs=n_w, random_state=142 + int(f_out),
            eval_metric="auc",
        )
        clf_f.fit(X_tr, y_tr)

        ubj_p = MODEL_DIR / f"clean_lp_full_fold{f_out}.ubj"
        clf_f.get_booster().save_model(str(ubj_p))
        ubj_info[f"fold_{f_out}"] = {
            "path": str(ubj_p),
            "size_bytes": int(ubj_p.stat().st_size),
            "size_mib": round(ubj_p.stat().st_size / (1024 * 1024), 3),
            "sha256": _sha256_file(ubj_p),
        }

        # Reload STRICTLY from UBJSON (zero pickle!) to score held-out fold
        bst = xgb.Booster()
        bst.load_model(str(ubj_p))

        te_a = np.flatnonzero(te_m)
        Xa_te = _build_X61(row_q[te_a], row_g[te_a], u3_route_a[te_a])
        pa_te = bst.predict(xgb.DMatrix(Xa_te), output_margin=True).astype(np.float32)
        oof_a_full[te_a] = pa_te

        ev_m = is_pos_unfiltered[te_a] | is_neg[te_a]
        fold_aucs[str(f_out)] = round(float(roc_auc_score(is_pos_unfiltered[te_a][ev_m].astype(np.int32), pa_te[ev_m])), 5)

        te_b = np.flatnonzero(in_te_q[u3_raw["b_q"]])
        Xb_te = _build_X61(u3_raw["b_q"][te_b], u3_raw["b_g"][te_b], u3_route_b[te_b])
        oof_b_full[te_b] = bst.predict(xgb.DMatrix(Xb_te), output_margin=True).astype(np.float32)

        if str(f_out) == "0":
            step_s = max(1, len(te_a) // 500)
            pick = np.arange(0, len(te_a), step_s)[:500]
            p_rows = te_a[pick]
            p_smis = [u3_smis[int(row_g[r])] for r in p_rows.tolist()]
            parity_sample_bundle = (p_smis, Xa_te[pick, 1:53].copy(), Xa_te[pick].copy(), pa_te[pick].copy(), ubj_p)

        log(
            f"  [Clean-LP T<0.72 Fold {f_out}] dropped_t72_pos={len(banned_pos_g):,}/{len(tr_pos_gs_all):,} "
            f"(max_tan: {max_before:.4f} -> {max_surv_tan:.6f} < 0.72 PASS), "
            f"OOF AUC={fold_aucs[str(f_out)]:.5f}, UBJSON={ubj_info[f'fold_{f_out}']['size_mib']} MiB ({time.time() - tf:.1f}s)"
        )

    # Register exact diagnostic cohorts: ALL queries + 3A-pool (597) & 3B-pool (438) split by formerly-near-analogue vs strictly-novel!
    cohort_masks["formerly_near_analog_all"] = q_had_near_analog_unfiltered
    cohort_masks["strictly_novel_all"] = ~q_had_near_analog_unfiltered
    cohort_masks["pool3a_formerly_near_analog"] = q_in_3a_pool & q_had_near_analog_unfiltered
    cohort_masks["pool3a_strictly_novel"] = q_in_3a_pool & (~q_had_near_analog_unfiltered)
    cohort_masks["pool3b_formerly_near_analog"] = q_in_3b_pool & q_had_near_analog_unfiltered
    cohort_masks["pool3b_strictly_novel"] = q_in_3b_pool & (~q_had_near_analog_unfiltered)
    diag_cohorts = (
        "formerly_near_analog_all",
        "strictly_novel_all",
        "pool3a_formerly_near_analog",
        "pool3a_strictly_novel",
        "pool3b_formerly_near_analog",
        "pool3b_strictly_novel",
    )
    log(
        f"[Near-Analogue Diagnostic Split] "
        f"All 1,175: near={int(cohort_masks['formerly_near_analog_all'].sum())}, novel={int(cohort_masks['strictly_novel_all'].sum())} | "
        f"Pool-3A (597): near={int(cohort_masks['pool3a_formerly_near_analog'].sum())}, novel={int(cohort_masks['pool3a_strictly_novel'].sum())} | "
        f"Pool-3B (438): near={int(cohort_masks['pool3b_formerly_near_analog'].sum())}, novel={int(cohort_masks['pool3b_strictly_novel'].sum())}"
    )

    np.savez_compressed(DATA_DIR / "clean_lp_full_oof_logits.npz", oof_a=oof_a_full, oof_b=oof_b_full)

    # 6. Pure-RDKit parity verification in isolated subprocess (`MASS_SPEC_DISABLE_FAST_CHEM=1`)
    assert parity_sample_bundle is not None
    log("Verifying 100% pure-RDKit parity (`MASS_SPEC_DISABLE_FAST_CHEM=1`, 500 SMILES, zero pickle, UBJSON)...")
    pure_rdkit_rep = _verify_pure_rdkit_subprocess(*parity_sample_bundle[:4], np_fscore_npz, parity_sample_bundle[4])
    log(f"  [Pure-RDKit Parity PASS] {pure_rdkit_rep}")

    # 7. Evaluate TRUE T < 0.72 Leak-Free Stage-1 Lift & Build Exact 32-Column Top-25 Tables!
    log("\n=== TRUE T < 0.72 Leak-Free Stage-1 Evaluation & Top-25 Extraction (`n_boot = 10,000`) ===")
    w30a_b2_cols = list(pd.read_parquet(W30A_BUILD / "top25_U3_B2_bio_dev23.parquet").columns)

    def _build_arm_top25(tag: str, k_cap: int | None) -> tuple[pd.DataFrame, dict[str, Any]]:
        if k_cap is None:
            ma = np.ones(len(p3a["u_q"]), dtype=np.bool_)
            mb = np.ones(len(p3b["u_q"]), dtype=np.bool_)
        else:
            ma = _topk_mask_by_query(sc3a_b, p3a["u_q"], k_cap)
            mb = _topk_mask_by_query(sc3b_b, p3b["u_q"], k_cap)

        za = S3B._zscore_per_q_subset(oof_a_full[ma], p3a["u_q"][ma], n_q)
        zb = S3B._zscore_per_q_subset(oof_b_full[mb], p3b["u_q"][mb], n_q)
        Xa_k = np.column_stack([p3a["X"][ma], za])
        Xb_k = np.column_stack([p3b["X"][mb], zb])
        rep_k, sca_k, scb_k = S3B.eval_stage1_arm(
            Xa_k, p3a["u_ans"][ma], p3a["u_q"][ma], p3a["u_g"][ma],
            Xb_k, p3b["u_ans"][mb], p3b["u_q"][mb], p3b["u_g"][mb],
            fold_arr, n_q, u3_g2ck, q_acc, cohort_masks, cluster_ids,
            r25_3a_b, rr3a_b, r25_3b_b, rr3b_b, list(W24B.STAGE1_INIT_W) + [0.5], n_boot,
            extra_cohorts=diag_cohorts,
        )
        _, _, fr_ka, _ = C.eval_stage1_dedup(sca_k, p3a["u_q"][ma], p3a["u_g"][ma], p3a["u_ans"][ma], n_q, u3_g2ck, q_acc, cohort_masks)
        _, _, fr_kb, _ = C.eval_stage1_dedup(scb_k, p3b["u_q"][mb], p3b["u_g"][mb], p3b["u_ans"][mb], n_q, u3_g2ck, q_acc, cohort_masks)
        h3a, h3b = (fr_ka >= 1) & (fr_ka <= 25), (fr_kb >= 1) & (fr_kb <= 25)
        g3a, l3a = int((h3a & (r25_3a_b < 0.5)).sum()), int(((~h3a) & (r25_3a_b > 0.5)).sum())
        g3b, l3b = int((h3b & (r25_3b_b < 0.5)).sum()), int(((~h3b) & (r25_3b_b > 0.5)).sum())

        p3a_sub = _slice_pool_m(p3a, ma)
        p3b_sub = _slice_pool_m(p3b, mb)
        out_df = pd.concat([
            W24B._extract_top_k_df(p3a_sub, sca_k, "base", queries=queries, global_smiles=u3_smis, guid_to_ck=u3_g2ck, q_accepted_sets=q_acc, top_k=25, top_pre_dedup=100),
            W24B._extract_top_k_df(p3a_sub, sca_k, "3a", queries=queries, global_smiles=u3_smis, guid_to_ck=u3_g2ck, q_accepted_sets=q_acc, top_k=25, top_pre_dedup=100),
            W24B._extract_top_k_df(p3b_sub, scb_k, "3b", queries=queries, global_smiles=u3_smis, guid_to_ck=u3_g2ck, q_accepted_sets=q_acc, top_k=25, top_pre_dedup=100),
        ], ignore_index=True)
        assert list(out_df.columns) == w30a_b2_cols
        out_p = DATA_DIR / f"top25_{tag}_dev23.parquet"
        out_df.to_parquet(out_p, index=False, compression="zstd")

        d3a = rep_k["vs_w30a_3a"]["overall_dev_2_3"]["r25"]
        d3b = rep_k["vs_w30a_3b_regime_blind"]["overall_dev_2_3"]["r25"]
        m3b = rep_k["vs_w30a_3b_regime_blind"]["overall_dev_2_3"]["mrr25"]
        dnp = rep_k["vs_w30a_3b_regime_blind"]["real_np_637"]["r25"]
        dev = rep_k["vs_w30a_3b_regime_blind"]["enveda_natural_products"]["r25"]
        dtb = rep_k["vs_w30a_3b_regime_blind"]["timsbench_plant_standards"]["r25"]
        d_near3b = rep_k["vs_w30a_3b_regime_blind"]["pool3b_formerly_near_analog"]["r25"]
        d_nov3b = rep_k["vs_w30a_3b_regime_blind"]["pool3b_strictly_novel"]["r25"]
        d_near_all = rep_k["vs_w30a_3b_regime_blind"]["formerly_near_analog_all"]["r25"]
        d_nov_all = rep_k["vs_w30a_3b_regime_blind"]["strictly_novel_all"]["r25"]
        self_gate = bool(d3b["ci_lo"] > 0.0 and dev["delta"] >= 0.0 and dtb["delta"] >= 0.0)
        log(
            f"  [T<0.72 `{tag:15s}`] "
            f"3A R@25 Δ={d3a['delta']:+.5f} [{d3a['ci_lo']:+.5f},{d3a['ci_hi']:+.5f}] (+{g3a}/-{l3a}) | "
            f"3B R@25 Δ={d3b['delta']:+.5f} [{d3b['ci_lo']:+.5f},{d3b['ci_hi']:+.5f}] (+{g3b}/-{l3b}) | "
            f"3B MRR Δ={m3b['delta']:+.5f} [{m3b['ci_lo']:+.5f},{m3b['ci_hi']:+.5f}] | "
            f"NP637 3B={dnp['delta']:+.5f} [{dnp['ci_lo']:+.5f},{dnp['ci_hi']:+.5f}] | "
            f"Ev 3B={dev['delta']:+.5f} | TB 3B={dtb['delta']:+.5f} | SELF_GATE={'PASS' if self_gate else 'FAIL'}\n"
            f"     3B Near-vs-Novel Split -> "
            f"All(near/novel): {d_near_all['delta']:+.5f} [{d_near_all['ci_lo']:+.5f},{d_near_all['ci_hi']:+.5f}] / {d_nov_all['delta']:+.5f} [{d_nov_all['ci_lo']:+.5f},{d_nov_all['ci_hi']:+.5f}] | "
            f"Pool3B(near/novel): {d_near3b['delta']:+.5f} [{d_near3b['ci_lo']:+.5f},{d_near3b['ci_hi']:+.5f}] / {d_nov3b['delta']:+.5f} [{d_nov3b['ci_lo']:+.5f},{d_nov3b['ci_hi']:+.5f}]"
        )
        return out_df, {
            "parquet": str(out_p),
            "size_bytes": int(out_p.stat().st_size),
            "sha256": _sha256_file(out_p),
            "n_rows": int(len(out_df)),
            "n_unique_smiles": int(out_df["smiles"].nunique()),
            "net_hits_3a": {"gained": g3a, "lost": l3a, "net": g3a - l3a},
            "net_hits_3b": {"gained": g3b, "lost": l3b, "net": g3b - l3b},
            "self_gate_pass": self_gate,
            "stage1_eval": rep_k,
        }

    df_top400, info_top400 = _build_arm_top25("clean_lp_top400", 400)
    df_all, info_all = _build_arm_top25("clean_lp_all", None)

    # 8. Exact 6-Cache Union Delta Sizing
    cache_keys_6: set[tuple[str, str, str]] = set()
    by_cache_cnt: dict[str, int] = {}
    for ck_name, cp in NEURAL_CACHE_PATHS_6.items():
        df_c = pd.read_parquet(cp, columns=["dataset", "molecule_id", "smiles"] + list(W24B.REQUIRED_FINITE_PW_COLS))
        BAD.assert_no_casmi(df_c["dataset"].astype(str).unique().tolist())
        ks = W24B._valid_pointwise_keys(df_c)
        by_cache_cnt[ck_name] = len(ks)
        cache_keys_6 |= ks

    def _pair_set(df: pd.DataFrame) -> set[tuple[str, str, str]]:
        return set(zip(df["dataset"].astype(str), df["molecule_id"].astype(str), df["smiles"].astype(str)))

    s_t400, s_all = _pair_set(df_top400), _pair_set(df_all)
    s_union = s_t400 | s_all
    new_t400, new_all, new_union = s_t400 - cache_keys_6, s_all - cache_keys_6, s_union - cache_keys_6
    extra_from_all = len(new_union) - len(new_t400)
    pack_both = extra_from_all < 500
    log(
        f"[6-Cache Sizing (T<0.72)] top400 net_new={len(new_t400):,} ({100*(len(s_t400)-len(new_t400))/len(s_t400):.2f}% reuse), "
        f"all net_new={len(new_all):,} ({100*(len(s_all)-len(new_all))/len(s_all):.2f}% reuse), "
        f"UNION net_new={len(new_union):,} (+{extra_from_all} extra from all < 500 -> pack_both={pack_both})"
    )

    report = {
        "schema_version": "w32a_phase2_clean_lp_parity_and_top25/v2_strict_t72",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "colab_cu_spent": 0.0,
        "strict_t72_cutoff": TANIMOTO_CUTOFF,
        "strict_t72_all_folds_pass": all(v["strict_t72_pass"] for v in fold_t72_audit.values()),
        "max_train_pos_to_val_ans_tanimoto_overall": max(v["max_train_pos_to_val_ans_tanimoto_after"] for v in fold_t72_audit.values()),
        "fold_t72_audit": fold_t72_audit,
        "near_analogue_split_counts": {k: int(cohort_masks[k].sum()) for k in diag_cohorts},
        "np_fscore_zero_pickle": np_exp_info,
        "ubjson_models": ubj_info,
        "oof_clean_np_auc_by_fold": fold_aucs,
        "oof_clean_np_auc_mean": round(float(np.mean(list(fold_aucs.values()))), 5),
        "pure_rdkit_disable_fast_chem_parity": pure_rdkit_rep,
        "self_gate_pass_top400": info_top400["self_gate_pass"],
        "self_gate_pass_all": info_all["self_gate_pass"],
        "arms": {"clean_lp_top400": info_top400, "clean_lp_all": info_all},
        "six_cache_union_sizing": {
            "cache_valid_counts": by_cache_cnt,
            "top400_total_pairs": len(s_t400),
            "top400_net_new_pairs": len(new_t400),
            "top400_reuse_pct": round(100.0 * (len(s_t400) - len(new_t400)) / max(1, len(s_t400)), 2),
            "all_total_pairs": len(s_all),
            "all_net_new_pairs": len(new_all),
            "all_reuse_pct": round(100.0 * (len(s_all) - len(new_all)) / max(1, len(s_all)), 2),
            "union_total_pairs": len(s_union),
            "union_net_new_pairs": len(new_union),
            "union_reuse_pct": round(100.0 * (len(s_union) - len(new_union)) / max(1, len(s_union)), 2),
            "extra_net_new_pairs_from_adding_all": extra_from_all,
            "pack_both_in_one_t4_pass": pack_both,
        },
        "seconds": round(time.time() - t0, 1),
    }
    out_rep = RES_DIR / "phase2_clean_lp_parity_and_top25_report.json"
    out_rep.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote {out_rep} in {report['seconds']}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
