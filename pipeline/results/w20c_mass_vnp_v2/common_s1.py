"""Shared Stage-1 scoring, Numba shifted-ModCos, convex 5-fold OOF fitting, and
tautomer-canonical evaluation utilities for Wave 20C (`w20c-mass-vnp-v2`).

Zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1.txt` leakage.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from numba import njit
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
import torch

from pipeline import fast_chem
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import contrastive, scorers as rank_scorers
from pipeline.paths import INPUTS, OUT

W19A_INPUT_DIR = INPUTS / "w19a_mass_vnp"
RANKER_DIR = INPUTS / "isomer_rank" / "ranker"
OUT_DIR = OUT / "w20c_mass_vnp_v2"

TAU_CLUSTER = float(BAD.DEFAULT_TAU_CLUSTER)  # 0.72
MODCOS_TOL_DA = 0.02
MODCOS_MIN_MATCHED = 4
MAX_PRODUCTS_PER_PARENT = 16

RXNS = list(VNG.CURATED_REACTIONS)
RXN_NAME_TO_IDX = {r.name: i for i, r in enumerate(RXNS)}
UNIQUE_DELTAS = list(VNG.UNIQUE_DELTAS)
DELTA_VECS = [np.asarray(d, dtype=np.int64) for d in UNIQUE_DELTAS]
DELTA_MASSES = np.array([float(VNG.DELTA_MASSES[d]) for d in UNIQUE_DELTAS], dtype=np.float64)
DELTA_RXN_INDICES = [
    [RXN_NAME_TO_IDX[r.name] for r in VNG.REACTIONS_BY_DELTA[d]]
    for d in UNIQUE_DELTAS
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@njit(cache=True)
def cons_shifted_modcos_one(
    am: np.ndarray,
    ai: np.ndarray,
    bm: np.ndarray,
    bi: np.ndarray,
    shift: float,
    tol: float,
    min_matched: int,
) -> float:
    """Exact W19A greedy 1-to-1 shifted modified cosine on pre-sqrt, unit-L2 consensus spectra."""
    na = am.shape[0]
    nb = bm.shape[0]
    if na == 0 or nb == 0:
        return 0.0
    use_shift = abs(shift) > 1e-6
    slack = 1e-9

    n = 0
    j0 = 0
    for i in range(na):
        lo = am[i] - tol - slack
        hi = am[i] + tol + slack
        while j0 < nb and bm[j0] < lo:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= hi:
            if abs(am[i] - bm[j]) <= tol:
                n += 1
            j += 1
    if use_shift:
        j0 = 0
        for i in range(na):
            target = am[i] - shift
            lo = target - tol - slack
            hi = target + tol + slack
            while j0 < nb and bm[j0] < lo:
                j0 += 1
            j = j0
            while j < nb and bm[j] <= hi:
                if abs(target - bm[j]) <= tol and abs(am[i] - bm[j]) > tol:
                    n += 1
                j += 1
    if n < min_matched:
        return 0.0

    pi = np.empty(n, np.int64)
    pj = np.empty(n, np.int64)
    w = np.empty(n, np.float64)
    k = 0
    j0 = 0
    for i in range(na):
        lo = am[i] - tol - slack
        hi = am[i] + tol + slack
        while j0 < nb and bm[j0] < lo:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= hi:
            if abs(am[i] - bm[j]) <= tol:
                pi[k] = i
                pj[k] = j
                w[k] = float(ai[i]) * float(bi[j])
                k += 1
            j += 1
    if use_shift:
        j0 = 0
        for i in range(na):
            target = am[i] - shift
            lo = target - tol - slack
            hi = target + tol + slack
            while j0 < nb and bm[j0] < lo:
                j0 += 1
            j = j0
            while j < nb and bm[j] <= hi:
                if abs(target - bm[j]) <= tol and abs(am[i] - bm[j]) > tol:
                    pi[k] = i
                    pj[k] = j
                    w[k] = float(ai[i]) * float(bi[j])
                    k += 1
                j += 1

    order = np.argsort(-w, kind="mergesort")
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    s = 0.0
    matched = 0
    for t in range(k):
        p = order[t]
        ia = pi[p]
        jb = pj[p]
        if used_a[ia] or used_b[jb]:
            continue
        if w[p] <= 0.0:
            continue
        used_a[ia] = True
        used_b[jb] = True
        s += w[p]
        matched += 1
    if matched < min_matched:
        return 0.0
    if s > 1.0:
        s = 1.0
    return s


def warmup_numba() -> None:
    _ = cons_shifted_modcos_one(
        np.array([100.0, 150.0, 200.0, 250.0], dtype=np.float32),
        np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
        np.array([100.0, 150.0, 200.0, 250.0], dtype=np.float32),
        np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
        14.01565,
        MODCOS_TOL_DA,
        MODCOS_MIN_MATCHED,
    )


def ps_modcos_query_vs_lib(
    qi: int,
    lib_kidx: int,
    q_cons: Mapping[str, np.ndarray],
    l_cons: Mapping[str, np.ndarray],
) -> float:
    qa, qb = int(q_cons["off"][qi]), int(q_cons["off"][qi + 1])
    if qb <= qa or lib_kidx < 0:
        return 0.0
    la, lb = int(l_cons["off"][lib_kidx]), int(l_cons["off"][lib_kidx + 1])
    if lb <= la:
        return 0.0
    best = 0.0
    for qe in range(qa, qb):
        aid = int(q_cons["add"][qe])
        q0, q1 = int(q_cons["poff"][qe]), int(q_cons["poff"][qe + 1])
        if q1 - q0 < MODCOS_MIN_MATCHED:
            continue
        am = q_cons["pmz"][q0:q1]
        ai = q_cons["pit"][q0:q1]
        qp = float(q_cons["prec"][qe])
        for le in range(la, lb):
            if int(l_cons["add"][le]) != aid:
                continue
            l0, l1 = int(l_cons["poff"][le]), int(l_cons["poff"][le + 1])
            if l1 - l0 < MODCOS_MIN_MATCHED:
                continue
            sc = cons_shifted_modcos_one(
                am,
                ai,
                l_cons["pmz"][l0:l1],
                l_cons["pit"][l0:l1],
                qp - float(l_cons["prec"][le]),
                MODCOS_TOL_DA,
                MODCOS_MIN_MATCHED,
            )
            if sc > best:
                best = sc
    return float(best)


def batch_ps_modcos_query_pair(
    qi_a: int,
    qi_b: int,
    q_cons: Mapping[str, np.ndarray],
    *,
    shift_override: float | None = None,
) -> float:
    """Same-adduct greedy shifted modified cosine between two batch queries A and B."""
    aa, ab = int(q_cons["off"][qi_a]), int(q_cons["off"][qi_a + 1])
    ba, bb = int(q_cons["off"][qi_b]), int(q_cons["off"][qi_b + 1])
    if ab <= aa or bb <= ba:
        return 0.0
    best = 0.0
    for ae in range(aa, ab):
        aid = int(q_cons["add"][ae])
        a0, a1 = int(q_cons["poff"][ae]), int(q_cons["poff"][ae + 1])
        if a1 - a0 < MODCOS_MIN_MATCHED:
            continue
        am = q_cons["pmz"][a0:a1]
        ai = q_cons["pit"][a0:a1]
        ap = float(q_cons["prec"][ae])
        for be in range(ba, bb):
            if int(q_cons["add"][be]) != aid:
                continue
            b0, b1 = int(q_cons["poff"][be]), int(q_cons["poff"][be + 1])
            if b1 - b0 < MODCOS_MIN_MATCHED:
                continue
            sh = float(shift_override) if shift_override is not None else (ap - float(q_cons["prec"][be]))
            sc = cons_shifted_modcos_one(
                am,
                ai,
                q_cons["pmz"][b0:b1],
                q_cons["pit"][b0:b1],
                sh,
                MODCOS_TOL_DA,
                MODCOS_MIN_MATCHED,
            )
            if sc > best:
                best = sc
    return float(best)


def load_dev23_bundle(work_dir: Path = OUT_DIR) -> dict[str, Any]:
    """Load canonical `dev_2_3` (`n=1,175`) blind query caches + W19A library consensus & logodds."""
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    queries = pq.read_table(work_dir / "queries_dev23.parquet").to_pandas()
    BAD.assert_no_casmi(queries["dataset"].astype(str).unique().tolist())
    assert len(queries) == 1175
    assert (queries["board_split"] == "dev_2_3").all()

    prot_keys = BAD.load_final_slice_t1_keys()
    q_excl_3a: list[frozenset[str]] = []
    q_accepted_sets: list[frozenset[str]] = []
    q_true_fks: list[set[int]] = []
    for r in queries.itertuples(index=False):
        acc = {str(r.primary_key)}
        if r.accepted_keys_csv:
            for k in str(r.accepted_keys_csv).split(","):
                k = k.strip()
                if k:
                    acc.add(k)
        assert len(acc & prot_keys) == 0, "LEAK: protected key in dev_2_3!"
        q_accepted_sets.append(frozenset(acc))
        excl = set(acc)
        if getattr(r, "primary_plain_ik14", ""):
            excl.add(str(r.primary_plain_ik14))
        q_excl_3a.append(frozenset(excl))

        fks: set[int] = set()
        if int(r.true_formula_key) > 0:
            fks.add(int(r.true_formula_key))
        if r.formula:
            parsed = rules.parse_formula(str(r.formula))
            if parsed is not None:
                fks.add(int(rules.pack_keys(parsed.reshape(1, -1))[0]))
        q_true_fks.append(fks)

    with np.load(W19A_INPUT_DIR / "lib_consensus.npz", allow_pickle=False) as lz:
        lib_ck_list = [x.decode("ascii") for x in lz["comp_keys"].tolist()]
        l_cons = {
            "off": lz["key_offsets"].copy(),
            "add": lz["entry_adduct_id"].copy(),
            "prec": lz["entry_prec_mz"].copy(),
            "poff": lz["peak_offsets"].copy(),
            "pmz": lz["peak_mz"].copy(),
            "pit": lz["peak_it"].copy(),
        }
    assert len(set(lib_ck_list) & prot_keys) == 0

    with np.load(work_dir / "query_consensus.npz", allow_pickle=False) as qz:
        q_cons = {
            "off": qz["query_offsets"].copy(),
            "add": qz["entry_adduct_id"].copy(),
            "prec": qz["entry_prec_mz"].copy(),
            "poff": qz["peak_offsets"].copy(),
            "pmz": qz["peak_mz"].copy(),
            "pit": qz["peak_it"].copy(),
        }

    with np.load(work_dir / "query_ens4_embs.npz", allow_pickle=False) as ez:
        ens4 = {
            "q_embs": ez["q_embs"].copy(),
            "spec_weight": ez["spec_weight"].copy(),
            "spec_has_peaks": ez["spec_has_peaks"].copy(),
            "spec_finite": ez["spec_finite"].copy(),
            "mol_spec_offsets": ez["mol_spec_offsets"].copy(),
            "lse_tau": float(ez["lse_tau"]),
            "ranker_files": [x.decode("ascii") for x in ez["ranker_files"].tolist()],
            "ranker_shas": [x.decode("ascii") for x in ez["ranker_sha256s"].tolist()],
        }

    with np.load(work_dir / "query_w13c1_h1.npz", allow_pickle=False) as wz:
        q_h1_logits = wz["fp_logits"].copy()

    rxn_lo_data = json.loads((W19A_INPUT_DIR / "rxn_logodds.json").read_text(encoding="utf-8"))
    rxn_logodds = np.array([float(rxn_lo_data["logodds"][r.name]) for r in RXNS], dtype=np.float64)

    ds_arr = queries["dataset"].astype(str).to_numpy()
    st_arr = queries["stratum_source"].astype(str).to_numpy()
    fold_arr = queries["fold"].astype(str).to_numpy()
    n_q = len(queries)
    cohort_masks: dict[str, np.ndarray] = {
        "overall_dev_2_3": np.ones(n_q, dtype=bool),
        "real_np_637": (ds_arr == "enveda_natural_products") | (ds_arr == "timsbench_plant_standards") | (st_arr == "gnps_timstof_coconut"),
        "enveda_natural_products": ds_arr == "enveda_natural_products",
        "timsbench_plant_standards": ds_arr == "timsbench_plant_standards",
        "gnps_timstof_stress": ds_arr == "gnps_timstof_stress",
        "gnps_timstof_coconut": st_arr == "gnps_timstof_coconut",
        "gnps_timstof_np_analog": st_arr == "gnps_timstof_np_analog",
    }

    return {
        "queries": queries,
        "n_q": n_q,
        "prot_keys": prot_keys,
        "q_excl_3a": q_excl_3a,
        "q_accepted_sets": q_accepted_sets,
        "q_true_fks": q_true_fks,
        "lib_ck_list": lib_ck_list,
        "lib_ck_to_idx": {ck: i for i, ck in enumerate(lib_ck_list)},
        "l_cons": l_cons,
        "q_cons": q_cons,
        "ens4": ens4,
        "q_h1_logits": q_h1_logits,
        "rxn_logodds": rxn_logodds,
        "fold_arr": fold_arr,
        "cohort_masks": cohort_masks,
    }


def score_candidates_ens4_h1(
    unique_smiles: Sequence[str],
    row_q: np.ndarray,
    row_uid: np.ndarray,
    ens4_bundle: Mapping[str, Any],
    q_h1_logits: np.ndarray,
    *,
    torch_threads: int = 14,
    chunk_u: int = 65536,
    fp_batch: int = 4096,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Exact W19A Stage-3B batched `ens4` (4 checkpoints) + `W13-C1 H1` scoring on CPU."""
    t0 = time.time()
    n_tot = len(row_q)
    n_uniq = len(unique_smiles)
    n_q = int(q_h1_logits.shape[0])
    raw_ens4_ckpt = np.full((4, n_tot), np.nan, dtype=np.float32)
    raw_h1 = np.full(n_tot, np.nan, dtype=np.float32)
    if n_tot == 0 or n_uniq == 0:
        return raw_ens4_ckpt, raw_h1, {"score_wall_s": 0.0, "feat_s": 0.0, "emb_s": 0.0, "dot_s": 0.0}

    torch.set_num_threads(torch_threads)
    rankers = [
        contrastive.Ranker(
            RANKER_DIR / fn,
            threads=torch_threads,
            expected_sha256=sha,
            device="cpu",
            log=lambda *_: None,
        )
        for fn, sha in zip(ens4_bundle["ranker_files"], ens4_bundle["ranker_shas"])
    ]

    q_embs = ens4_bundle["q_embs"]
    spec_weight = ens4_bundle["spec_weight"]
    spec_has_peaks = ens4_bundle["spec_has_peaks"]
    spec_finite = ens4_bundle["spec_finite"]
    mol_spec_offsets = ens4_bundle["mol_spec_offsets"]
    lse_tau = float(ens4_bundle["lse_tau"])

    used_masks: list[list[np.ndarray]] = []
    for ci in range(4):
        um_c: list[np.ndarray] = []
        for qi in range(n_q):
            sa, sb = int(mol_spec_offsets[qi]), int(mol_spec_offsets[qi + 1])
            um_c.append(contrastive.used_spectra(spec_has_peaks[sa:sb], spec_finite[ci, sa:sb]))
        used_masks.append(um_c)

    by_uid = np.argsort(row_uid, kind="mergesort")
    uid_starts = np.searchsorted(row_uid[by_uid], np.arange(n_uniq + 1))

    t_feat_acc = 0.0
    t_emb_acc = 0.0
    t_dot_acc = 0.0
    for a in range(0, n_uniq, chunk_u):
        b = min(a + chunk_u, n_uniq)
        m_chunk = b - a
        t1 = time.time()
        feat = fast_chem.batch_tier1_featurize(
            list(unique_smiles[a:b]),
            include_compkey=False,
            n_threads=torch_threads,
        )
        e_lens, e_idx, e_cnt = feat["ens4"]
        fp_packed, fp_ok = feat["fp5286"]
        e_ok = e_lens >= 0
        e_off = np.r_[0, np.cumsum(np.maximum(e_lens, 0))]
        t_feat_acc += time.time() - t1

        t2 = time.time()
        embs = np.empty((4, m_chunk, 1024), dtype=np.float32)
        for s0 in range(0, m_chunk, fp_batch):
            s1 = min(s0 + fp_batch, m_chunk)
            bs = s1 - s0
            dense = np.zeros((bs, 4096), dtype=np.float32)
            for loc in range(bs):
                gi = s0 + loc
                if e_ok[gi]:
                    p0, p1 = int(e_off[gi]), int(e_off[gi + 1])
                    if p1 > p0:
                        dense[loc, e_idx[p0:p1]] = e_cnt[p0:p1]
            for ci, rk in enumerate(rankers):
                embs[ci, s0:s1] = rk.embed_dense(dense, batch_size=bs)
        if not e_ok.all():
            embs[:, ~e_ok, :] = np.nan
        t_emb_acc += time.time() - t2

        t3 = time.time()
        rows_c = by_uid[int(uid_starts[a]) : int(uid_starts[b])]
        if len(rows_c) > 0:
            rows_c = rows_c[np.argsort(row_q[rows_c], kind="mergesort")]
            q_c = row_q[rows_c]
            seg = np.flatnonzero(np.r_[True, q_c[1:] != q_c[:-1], True])
            for lo_s, hi_s in zip(seg[:-1], seg[1:]):
                rr = rows_c[lo_s:hi_s]
                qi = int(q_c[lo_s])
                loc_u = row_uid[rr] - a
                sa, sb = int(mol_spec_offsets[qi]), int(mol_spec_offsets[qi + 1])
                w_q = spec_weight[sa:sb]
                for ci in range(4):
                    use = used_masks[ci][qi]
                    if use.any():
                        sims_all = q_embs[ci, sa:sb] @ embs[ci, loc_u].T
                        raw_ens4_ckpt[ci, rr] = contrastive.weighted_lse(
                            sims_all[use], w_q[use], lse_tau
                        ).astype(np.float32)
                h1_s = fast_chem.score_fp5286_packed(fp_packed[loc_u], q_h1_logits[qi], n_threads=1)
                ok_u = fp_ok[loc_u]
                if not ok_u.all():
                    h1_s = np.where(ok_u, h1_s, np.nan)
                raw_h1[rr] = h1_s.astype(np.float32)
        t_dot_acc += time.time() - t3
        log(
            f"  scored {b:,}/{n_uniq:,} unique SMILES "
            f"(feat={t_feat_acc:.1f}s, emb={t_emb_acc:.1f}s, dot={t_dot_acc:.1f}s)"
        )

    del rankers
    return raw_ens4_ckpt, raw_h1, {
        "score_wall_s": round(time.time() - t0, 2),
        "feat_s": round(t_feat_acc, 2),
        "emb_s": round(t_emb_acc, 2),
        "dot_s": round(t_dot_acc, 2),
    }


def zscore_per_query(vals: np.ndarray, q_ids: np.ndarray, n_q: int) -> np.ndarray:
    out = np.zeros(len(vals), dtype=np.float64)
    if len(vals) == 0:
        return out
    fin = np.isfinite(vals)
    if not fin.any():
        return out
    qf = q_ids[fin]
    vf = vals[fin].astype(np.float64, copy=False)
    cnt = np.bincount(qf, minlength=n_q).astype(np.float64)
    mu = np.bincount(qf, weights=vf, minlength=n_q) / np.maximum(cnt, 1.0)
    diff = vf - mu[qf]
    var = np.bincount(qf, weights=diff * diff, minlength=n_q) / np.maximum(cnt, 1.0)
    sd = np.sqrt(np.maximum(var, 0.0))
    ok = (cnt >= 2.0) & (sd > 1e-12)
    out[fin] = np.where(ok[qf], diff / np.where(ok[qf], sd[qf], 1.0), 0.0)
    return out


def fit_nonneg_listwise_weights(
    feats: np.ndarray,
    is_ans: np.ndarray,
    mol_ids: np.ndarray,
    train_mol_mask: np.ndarray,
    *,
    l2_reg: float = 1e-3,
    init_w: Sequence[float] | None = None,
) -> np.ndarray:
    """Convex L2-regularized listwise softmax cross-entropy with `w >= 0`."""
    d = feats.shape[1]
    w0 = np.ones(d, dtype=np.float64) * 0.5 if init_w is None else np.asarray(init_w, dtype=np.float64)
    order = np.argsort(mol_ids, kind="mergesort")
    m_sorted = mol_ids[order]
    cuts = np.flatnonzero(np.r_[True, m_sorted[1:] != m_sorted[:-1], True]) if len(m_sorted) else np.zeros(1, np.int64)

    q_xs: list[np.ndarray] = []
    q_ans_masks: list[np.ndarray] = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        rows = order[a:b]
        mi = int(mol_ids[rows[0]])
        if not train_mol_mask[mi] or len(rows) < 2:
            continue
        am = is_ans[rows]
        if not am.any() or am.all():
            continue
        q_xs.append(feats[rows].astype(np.float64, copy=False))
        q_ans_masks.append(am)

    if not q_xs:
        return w0.copy()

    inv_nq = 1.0 / float(len(q_xs))

    def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        loss = 0.0
        grad = np.zeros_like(w)
        for x, am in zip(q_xs, q_ans_masks):
            s = x @ w
            mx = float(s.max())
            ex = np.exp(np.clip(s - mx, -500.0, 0.0))
            z_all = float(ex.sum())
            p_all = ex / z_all
            ex_pos = ex[am]
            z_pos = float(ex_pos.sum())
            loss -= math.log(max(z_pos, 1e-300)) - math.log(max(z_all, 1e-300))
            p_pos = ex_pos / max(z_pos, 1e-300)
            grad += (p_all @ x) - (p_pos @ x[am])
        loss = loss * inv_nq + 0.5 * l2_reg * float(np.dot(w, w))
        grad = grad * inv_nq + l2_reg * w
        return loss, grad

    res = minimize(
        _loss_and_grad,
        w0,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, 20.0)] * d,
        options={"maxiter": 200, "ftol": 1e-10},
    )
    w_opt = np.maximum(res.x.astype(np.float64), 0.0)
    if w_opt[0] > 1e-6:
        w_opt = w_opt / w_opt[0]
    return w_opt


def fit_5fold_oof_scores(
    X: np.ndarray,
    ans: np.ndarray,
    q_ids: np.ndarray,
    fold_arr: np.ndarray,
    *,
    init_w: Sequence[float] | None = None,
    l2_reg: float = 1e-3,
) -> tuple[np.ndarray, dict[str, list[float]], list[float]]:
    uniq_folds = sorted(set(fold_arr.tolist()))
    sc_oof = np.zeros(len(q_ids), dtype=np.float64)
    w_by_fold: dict[str, list[float]] = {}
    for f in uniq_folds:
        tr_m = fold_arr != f
        te_m = fold_arr == f
        w_f = fit_nonneg_listwise_weights(X, ans, q_ids, tr_m, l2_reg=l2_reg, init_w=init_w)
        w_by_fold[f] = [round(float(v), 5) for v in w_f]
        if len(q_ids):
            in_te = te_m[q_ids]
            sc_oof[in_te] = X[in_te] @ w_f
    w_mean = [
        round(float(np.mean([w_by_fold[f][k] for f in uniq_folds])), 5)
        for k in range(X.shape[1])
    ]
    return sc_oof, w_by_fold, w_mean


def compute_comp_keys_for_uids(
    uids: Sequence[int],
    unique_smiles: Sequence[str],
    uid_to_ck: dict[int, str],
    *,
    n_threads: int = 14,
) -> None:
    need = sorted({int(u) for u in uids if int(u) not in uid_to_ck})
    if not need:
        return
    ck_chunk = 100_000
    for ca in range(0, len(need), ck_chunk):
        cb = min(ca + ck_chunk, len(need))
        sub = need[ca:cb]
        cks = fast_chem.batch_competition_keys([unique_smiles[u] for u in sub], n_threads=n_threads)
        for u, ck in zip(sub, cks):
            if ck:
                uid_to_ck[u] = ck


def collect_top_uids(scores: np.ndarray, q_ids: np.ndarray, row_uids: np.ndarray, top_k: int = 100) -> set[int]:
    out: set[int] = set()
    if len(scores) == 0:
        return out
    ord_a = np.lexsort((row_uids, -np.nan_to_num(scores, nan=-1e30), q_ids))
    qo = q_ids[ord_a]
    cuts = np.flatnonzero(np.r_[True, qo[1:] != qo[:-1], True])
    for ca, cb in zip(cuts[:-1], cuts[1:]):
        sl = ord_a[ca : min(cb, ca + top_k)]
        out.update(row_uids[sl].tolist())
    return out


def eval_stage1_dedup(
    scores: np.ndarray,
    q_ids: np.ndarray,
    row_uids: np.ndarray,
    is_ans_row: np.ndarray,
    n_q: int,
    uid_to_ck: Mapping[int, str],
    q_accepted_sets: Sequence[frozenset[str]],
    cohort_masks: Mapping[str, np.ndarray],
    *,
    top_pre_dedup: int = 100,
    top_post_dedup: int = 50,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Exact tautomer-canonicalized Stage-1 evaluation returning
    `(metrics_by_cohort, rr25_per_q, first_rank_per_q, pool_hit_per_q)`."""
    n_rows = len(scores)
    pool_hit = np.zeros(n_q, dtype=bool)
    first_rank = np.zeros(n_q, dtype=np.int32)

    if n_rows > 0:
        ans_qs = np.unique(q_ids[is_ans_row])
        pool_hit[ans_qs] = True

        order = np.lexsort((row_uids, -np.nan_to_num(scores, nan=-1e30), q_ids))
        q_ord = q_ids[order]
        cuts = np.flatnonzero(np.r_[True, q_ord[1:] != q_ord[:-1], True])
        for a, b in zip(cuts[:-1], cuts[1:]):
            rows = order[a : min(b, a + top_pre_dedup)]
            qi = int(q_ids[rows[0]])
            acc = q_accepted_sets[qi]
            seen_ck: set[str] = set()
            rank_i = 0
            for r in rows:
                uid = int(row_uids[r])
                ck = uid_to_ck.get(uid) or f"__UID_{uid}"
                if ck in seen_ck:
                    continue
                seen_ck.add(ck)
                rank_i += 1
                if ck in acc or bool(is_ans_row[r]):
                    first_rank[qi] = rank_i
                    break
                if rank_i >= top_post_dedup:
                    break

    rr25 = np.where((first_rank >= 1) & (first_rank <= 25), 1.0 / np.maximum(first_rank, 1), 0.0)
    by_cohort: dict[str, Any] = {}
    for cname, cmask in cohort_masks.items():
        n_c = int(cmask.sum())
        if n_c == 0:
            by_cohort[cname] = {"n": 0}
            continue
        fr_c = first_rank[cmask]
        ph_c = pool_hit[cmask]
        entry: dict[str, Any] = {
            "n": n_c,
            "recall_pool": round(float(ph_c.mean()), 5),
            "hits_pool": int(ph_c.sum()),
            "mrr_at_25": round(float(rr25[cmask].mean()), 5),
        }
        for k in (1, 5, 10, 25, 40, 50):
            hk = (fr_c >= 1) & (fr_c <= k)
            entry[f"recall_at_{k}"] = round(float(hk.mean()), 5)
            entry[f"hits_at_{k}"] = int(hk.sum())
        by_cohort[cname] = entry
    return by_cohort, rr25, first_rank, pool_hit


def paired_bootstrap_ci(
    cand_vec: np.ndarray,
    base_vec: np.ndarray,
    cluster_ids: Sequence[str],
    mask: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261212,
) -> dict[str, Any]:
    """Cluster-paired bootstrap 95% CI for `mean(cand - base)` over `mask`."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return {"n": 0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    diff = (cand_vec[idx] - base_vec[idx]).astype(np.float64)
    delta = float(diff.mean())
    cids = [str(cluster_ids[i]) for i in idx.tolist()]
    by_c: dict[str, list[float]] = {}
    for c, d in zip(cids, diff.tolist()):
        by_c.setdefault(c, []).append(d)
    c_sums = np.array([sum(v) for v in by_c.values()], dtype=np.float64)
    c_cnts = np.array([len(v) for v in by_c.values()], dtype=np.float64)
    nc = len(c_sums)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, nc, size=(n_boot, nc))
    boot_vals = c_sums[draws].sum(axis=1) / np.maximum(c_cnts[draws].sum(axis=1), 1.0)
    return {
        "n": int(len(idx)),
        "n_clusters": int(nc),
        "mean_base": round(float(base_vec[idx].mean()), 5),
        "mean_cand": round(float(cand_vec[idx].mean()), 5),
        "delta": round(delta, 5),
        "ci_lo": round(float(np.quantile(boot_vals, 0.025)), 5),
        "ci_hi": round(float(np.quantile(boot_vals, 0.975)), 5),
    }


def dist_summary(arr: np.ndarray) -> dict[str, float]:
    if len(arr) == 0:
        return {"min": 0.0, "median": 0.0, "mean": 0.0, "p90": 0.0, "max": 0.0}
    return {
        "min": round(float(np.min(arr)), 3),
        "median": round(float(np.median(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
        "p90": round(float(np.quantile(arr, 0.90)), 3),
        "max": round(float(np.max(arr)), 3),
    }
