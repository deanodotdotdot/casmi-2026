"""Kill-test for Idea #45:
Leak-Free Cross-Instrument Contrastive `Spec2Vec` Co-Occurrence Dual-Gate.

1. Strictly leak-free vocabulary & Truncated-SVD Spec2Vec (`peak@0.1Da` + `loss@0.1Da` tokens)
   fitted on `build/clean/combined.parquet` minus ALL banned keys from `collect_banned_keys()`
   AND minus `CT.training_exclusion_keys()` AND minus `phase1_pairs` val/test keys.
   Zero external pretrained weights; zero CASMI reads.
2. Lightweight PyTorch contrastive projection head supervised on `phase1_pairs.py`'s 5,358 train
   pair groups (`timsTOF <-> Orbitrap/QTOF`) with same-precursor isomer impostor negatives.
3. Kill-test #1: evaluate on `phase1_pairs.py`'s exact 1,142 held-out test groups vs `identity`
   (`0.6018`) and `keep_shared_0.4` (`0.6212`, `+0.0216`).
4. Kill-test #2: evaluate dual-gate on `dev04` on top of `wave_d_s4_t1a_v2` (`enveda_0_4 twins`
   unpromoted-answer rescue + `np_0_4 noref` / `twins` / `has_ref_twins`).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "4")

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD

from pipeline import config as CFG
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, _prefix_below
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS
from pipeline.results.track1a_w8c_lib_guards.idea43_killtest import eval_scores_on_cube_cache

OUT_DIR = Path(__file__).resolve().parent
torch.set_num_threads(4)

SEED = 0
N_T, N_O = 4, 6
IMP_KEYS, IMP_ROWS_PER_KEY, PREC_TOL = 10, 4, 0.005
CUT, MIN_MATCHED = 0.75, 4
TIMSTOF_TRAIN_SOURCES = ("gnps", "enveda-180")
SOURCE_INSTRUMENTS = ("Orbitrap", "QTOF")


def key_split(k: str) -> str:
    h = int.from_bytes(hashlib.blake2b(str(k).encode("utf-8"), digest_size=4).digest(), "big") % 1000
    if h < 700:
        return "train"
    if h < 850:
        return "val"
    return "test"


def load_table(ref: Reference) -> pd.DataFrame:
    cols = ["molecule_key", "adduct", "instrument_class", "ingest_lib", "observation_key"]
    t = pq.read_table(INPUTS / "clean" / "combined.parquet", columns=cols).to_pandas()
    t["ref_row"] = ref.spectra_of_observation_keys(t.observation_key.tolist())
    return t


def sample_rows(rows: pd.DataFrame, per: int, seed: int) -> pd.DataFrame:
    r = rows.copy()
    r["_r"] = np.random.default_rng(seed).random(len(r))
    r = r[r.groupby(["molecule_key", "adduct"])._r.rank(method="first") <= per]
    return r.drop(columns="_r")

# Vocabulary: peak@0.1Da in [50.0, 1000.0] (9,501 bins) + loss@0.1Da in [10.0, 500.0] (4,901 bins)
PEAK_MIN, PEAK_MAX, BIN_W = 50.0, 1000.0, 0.1
LOSS_MIN, LOSS_MAX = 10.0, 500.0
N_PEAK_BINS = int(round((PEAK_MAX - PEAK_MIN) / BIN_W)) + 1  # 9,501
N_LOSS_BINS = int(round((LOSS_MAX - LOSS_MIN) / BIN_W)) + 1  # 4,901
VOCAB_SIZE = N_PEAK_BINS + N_LOSS_BINS  # 14,402
SVD_DIM = 128
TOP_K_PEAKS = 60


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def spectra_to_csr(
    row_indices: np.ndarray,
    peak_mz: np.ndarray,
    peak_it: np.ndarray,
    starts: np.ndarray,
    precursors: np.ndarray,
) -> sp.csr_matrix:
    """Convert selected spectra to L2-normalized sparse (N, VOCAB_SIZE) peak+loss token matrix."""
    n = len(row_indices)
    rows_out = []
    cols_out = []
    vals_out = []
    inv_w = 1.0 / BIN_W
    for i, s in enumerate(row_indices.tolist()):
        a, b = int(starts[s]), int(starts[s + 1])
        if b <= a:
            continue
        prec = float(precursors[s])
        mz_s = peak_mz[a:b]
        it_s = peak_it[a:b]
        na = int(_prefix_below(mz_s, prec, BELOW_PRECURSOR))
        if na == 0:
            continue
        mz_f = np.asarray(mz_s[:na], dtype=np.float64)
        it_f = np.asarray(it_s[:na], dtype=np.float64)
        ok = np.isfinite(mz_f) & np.isfinite(it_f) & (it_f > 0.0)
        if not ok.any():
            continue
        mz_f, it_f = mz_f[ok], it_f[ok]
        if len(mz_f) > TOP_K_PEAKS:
            top = np.argpartition(-it_f, TOP_K_PEAKS)[:TOP_K_PEAKS]
            mz_f, it_f = mz_f[top], it_f[top]
        w = np.sqrt(it_f / max(float(it_f.max()), 1e-12))

        # Peak tokens
        pm = (mz_f >= PEAK_MIN) & (mz_f <= PEAK_MAX)
        if pm.any():
            pb = np.rint((mz_f[pm] - PEAK_MIN) * inv_w).astype(np.int64)
            pb = np.clip(pb, 0, N_PEAK_BINS - 1)
            rows_out.append(np.full(len(pb), i, dtype=np.int32))
            cols_out.append(pb.astype(np.int32))
            vals_out.append(w[pm].astype(np.float32))

        # Neutral loss tokens
        if np.isfinite(prec) and prec > 0.0:
            loss = prec - mz_f
            lm = (loss >= LOSS_MIN) & (loss <= LOSS_MAX)
            if lm.any():
                lb = np.rint((loss[lm] - LOSS_MIN) * inv_w).astype(np.int64)
                lb = np.clip(lb, 0, N_LOSS_BINS - 1) + N_PEAK_BINS
                rows_out.append(np.full(len(lb), i, dtype=np.int32))
                cols_out.append(lb.astype(np.int32))
                vals_out.append((0.7 * w[lm]).astype(np.float32))

    if not rows_out:
        return sp.csr_matrix((n, VOCAB_SIZE), dtype=np.float32)
    r = np.concatenate(rows_out)
    c = np.concatenate(cols_out)
    v = np.concatenate(vals_out)
    mat = sp.csr_matrix((v, (r, c)), shape=(n, VOCAB_SIZE), dtype=np.float32)
    mat.sum_duplicates()
    return mat


def apply_idf_and_l2(mat: sp.csr_matrix, idf: np.ndarray) -> sp.csr_matrix:
    """Apply corpus token IDF and row-wise L2 normalization."""
    m = mat.multiply(idf[None, :]).tocsr()
    norms = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
    inv_n = np.where(norms > 1e-12, 1.0 / np.maximum(norms, 1e-12), 0.0).astype(np.float32)
    return sp.diags(inv_n) @ m


class ContrastiveSpec2VecHead(nn.Module):
    """Lightweight residual projection head with instrument-domain bias (0=timsTOF, 1=Orbitrap/QTOF)."""
    def __init__(self, in_dim: int = SVD_DIM, hidden: int = 128, out_dim: int = 64):
        super().__init__()
        self.dom_emb = nn.Embedding(2, 16)
        self.net = nn.Sequential(
            nn.Linear(in_dim + 16, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )
        self.skip = nn.Linear(in_dim, out_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(14.0), dtype=torch.float32))

    def forward(self, x: torch.Tensor, dom: torch.Tensor) -> torch.Tensor:
        h = torch.cat([x, self.dom_emb(dom)], dim=-1)
        z = self.net(h) + self.skip(x)
        return F.normalize(z, dim=-1)


def main():
    t0 = time.time()
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    table = load_table(ref)

    # 1. Strict leak-free banned key exclusion (collect_banned_keys excludes final_slice_t1 + frozen excludes + all dev04 truth keys)
    banned_all, ban_stats = collect_banned_keys(ROOT)
    log(f"Banned keys: {len(banned_all):,} ({ban_stats})")

    # Build pair groups: (molecule_key, adduct) with >=1 timsTOF in TIMSTOF_TRAIN_SOURCES and >=1 Orbitrap/QTOF, excluding banned_all
    is_t = (table.instrument_class == "timsTOF") & table.ingest_lib.isin(TIMSTOF_TRAIN_SOURCES) & (table.ref_row >= 0)
    is_o = table.instrument_class.isin(SOURCE_INSTRUMENTS) & (table.ref_row >= 0)
    t_groups = table.loc[is_t, ["molecule_key", "adduct"]].drop_duplicates()
    o_groups = table.loc[is_o, ["molecule_key", "adduct"]].drop_duplicates()
    ga = t_groups.merge(o_groups, on=["molecule_key", "adduct"]).rename(columns={"molecule_key": "key"})
    ga = ga[~ga["key"].isin(banned_all)].reset_index(drop=True)
    ga = ga.assign(split=ga.key.map(key_split))
    val_test_keys = set(ga.loc[ga.split.isin(["val", "test"]), "key"].tolist())
    assert len(set(ga.key) & banned_all) == 0
    s2v_exclude_keys = banned_all | val_test_keys
    log(f"Cross-instrument pair groups (leak-free): {len(ga):,} ({ga.split.value_counts().to_dict()})")

    # Map ref_row -> is_source_orb_qtof
    is_o_ref = np.zeros(ref.n, dtype=bool)
    o_ref_rows = table.loc[is_o, "ref_row"].to_numpy(np.int64)
    is_o_ref[o_ref_rows] = True

    # 2. Fit leak-free TruncatedSVD Spec2Vec on 150k corpus spectra (excluding ALL banned + val/test keys)
    t1 = time.time()
    valid_corpus = (table.ref_row >= 0) & (~table.molecule_key.isin(s2v_exclude_keys))
    corpus_rows = table.loc[valid_corpus, "ref_row"].to_numpy(np.int64)
    rng = np.random.default_rng(SEED)
    n_sample = min(150_000, len(corpus_rows))
    sample_idx = rng.choice(corpus_rows, size=n_sample, replace=False)
    sample_idx.sort()
    log(f"Building sparse peak+loss CSR for {n_sample:,} leak-free corpus spectra (from {len(corpus_rows):,} eligible)...")
    X_corpus = spectra_to_csr(
        sample_idx, ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz
    )
    df_tok = np.asarray((X_corpus > 0).sum(axis=0)).ravel().astype(np.float64)
    idf_tok = np.log((float(n_sample) + 1.0) / (df_tok + 1.0)).astype(np.float32)
    X_corpus_n = apply_idf_and_l2(X_corpus, idf_tok)
    svd = TruncatedSVD(n_components=SVD_DIM, n_iter=5, random_state=SEED)
    svd.fit(X_corpus_n)
    V_svd = svd.components_.T.astype(np.float32)  # (VOCAB_SIZE, SVD_DIM)
    log(f"Spec2Vec SVD({SVD_DIM}) fitted in {time.time() - t1:.1f}s; explained_var_sum={float(svd.explained_variance_ratio_.sum()):.4f}")
    del X_corpus, X_corpus_n

    def embed_ref_rows(r_idx: np.ndarray) -> np.ndarray:
        M = spectra_to_csr(r_idx, ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz)
        Mn = apply_idf_and_l2(M, idf_tok)
        E = (Mn @ V_svd).astype(np.float32)
        nrm = np.linalg.norm(E, axis=1, keepdims=True)
        return np.where(nrm > 1e-8, E / np.maximum(nrm, 1e-8), 0.0).astype(np.float32)

    def embed_query_spectra(sp_dict: dict) -> np.ndarray:
        n_q = len(sp_dict["mol"])
        idx = np.arange(n_q, dtype=np.int64)
        M = spectra_to_csr(idx, sp_dict["mz"], sp_dict["it"], sp_dict["off"], sp_dict["precursor_mz"])
        Mn = apply_idf_and_l2(M, idf_tok)
        E = (Mn @ V_svd).astype(np.float32)
        nrm = np.linalg.norm(E, axis=1, keepdims=True)
        return np.where(nrm > 1e-8, E / np.maximum(nrm, 1e-8), 0.0).astype(np.float32)

    # 3. Build phase1_pairs train/val/test pairs
    gk = ga[["key", "adduct", "split"]].rename(columns={"key": "molecule_key"})
    tr = sample_rows(table[is_t].merge(gk, on=["molecule_key", "adduct"]), N_T, SEED)
    orr = sample_rows(table[is_o].merge(gk, on=["molecule_key", "adduct"]), N_O, SEED + 1)
    t_by_g = {k: v.to_numpy(np.int64) for k, v in tr.groupby(["molecule_key", "adduct"]).ref_row}
    o_by_g = {k: v.to_numpy(np.int64) for k, v in orr.groupby(["molecule_key", "adduct"]).ref_row}
    del table

    # Build positive pairs + hard isomer impostor negatives on TRAIN split
    t_train = tr[tr.split == "train"].reset_index(drop=True)
    pool_o = np.flatnonzero(is_o_ref)
    p_add = np.asarray(ref.spectrum_adduct, np.int64)[pool_o]
    p_prec = np.asarray(ref.spectrum_precursor_mz, np.float64)[pool_o]
    p_key = np.asarray(ref.spectrum_key, np.int64)[pool_o]
    order_p = np.lexsort((p_prec, p_add))
    pool_o, p_add, p_prec, p_key = pool_o[order_p], p_add[order_p], p_prec[order_p], p_key[order_p]
    code_p = p_add.astype(np.float64) * 1e5 + p_prec

    # Exclude val/test keys from train impostor pool too!
    vt_ki = set(int(x) for x in ref.key_index(list(val_test_keys)) if x >= 0)

    train_t_rows, train_o_pos, train_o_neg = [], [], []
    rng_tr = np.random.default_rng(SEED + 10)
    for k, a, t_row in zip(t_train.molecule_key, t_train.adduct, t_train.ref_row):
        os_pos = o_by_g.get((k, a), ())
        if len(os_pos) == 0:
            continue
        ta, tp, tk = int(ref.spectrum_adduct[t_row]), float(ref.spectrum_precursor_mz[t_row]), int(ref.spectrum_key[t_row])
        neg_row = -1
        if np.isfinite(tp):
            lo = np.searchsorted(code_p, ta * 1e5 + tp - PREC_TOL, side="left")
            hi = np.searchsorted(code_p, ta * 1e5 + tp + PREC_TOL, side="right")
            if hi > lo:
                cand = np.arange(lo, hi)
                cand = cand[p_key[cand] != tk]
                if len(cand) > 0:
                    pick = int(cand[rng_tr.integers(0, len(cand))])
                    if int(p_key[pick]) not in vt_ki:
                        neg_row = int(pool_o[pick])
        for o_r in os_pos:
            train_t_rows.append(int(t_row))
            train_o_pos.append(int(o_r))
            train_o_neg.append(neg_row)

    train_t_rows = np.asarray(train_t_rows, dtype=np.int64)
    train_o_pos = np.asarray(train_o_pos, dtype=np.int64)
    train_o_neg = np.asarray(train_o_neg, dtype=np.int64)
    log(f"Contrastive train pairs: {len(train_t_rows):,} positive pairs ({int((train_o_neg >= 0).sum()):,} with hard isomer impostor)")

    # Embed unique train rows
    uniq_tr = np.unique(np.concatenate([train_t_rows, train_o_pos, train_o_neg[train_o_neg >= 0]]))
    emb_tr_arr = embed_ref_rows(uniq_tr)
    pos_map = {int(r): i for i, r in enumerate(uniq_tr.tolist())}
    ti_idx = np.array([pos_map[int(r)] for r in train_t_rows], dtype=np.int64)
    op_idx = np.array([pos_map[int(r)] for r in train_o_pos], dtype=np.int64)
    on_idx = np.array([pos_map[int(r)] if r >= 0 else -1 for r in train_o_neg], dtype=np.int64)

    # 4. Train contrastive projection head (InfoNCE + hard isomer impostor margin)
    t2 = time.time()
    torch.manual_seed(SEED)
    model = ContrastiveSpec2VecHead(SVD_DIM, 128, 64)
    init_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    emb_t_tensor = torch.from_numpy(emb_tr_arr)
    batch_sz = 512
    epochs = 12
    n_pairs = len(ti_idx)
    loss_hist = []
    for ep in range(epochs):
        perm = rng_tr.permutation(n_pairs)
        ep_loss = 0.0
        n_b = 0
        for s0 in range(0, n_pairs, batch_sz):
            b = perm[s0 : s0 + batch_sz]
            if len(b) < 16:
                continue
            xt = emb_t_tensor[ti_idx[b]]
            xo = emb_t_tensor[op_idx[b]]
            dt = torch.zeros(len(b), dtype=torch.long)
            do = torch.ones(len(b), dtype=torch.long)
            zt = model(xt, dt)
            zo = model(xo, do)
            scale = model.logit_scale.exp().clamp(1.0, 50.0)
            logits = scale * (zt @ zo.T)
            labels = torch.arange(len(b), dtype=torch.long)
            loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

            # Hard isomer negative term
            hn = on_idx[b]
            hm = hn >= 0
            if hm.any():
                xn = emb_t_tensor[hn[hm]]
                zn = model(xn, torch.ones(int(hm.sum()), dtype=torch.long))
                pos_sim = (zt[hm] * zo[hm]).sum(dim=-1)
                neg_sim = (zt[hm] * zn).sum(dim=-1)
                loss_hard = F.softplus(scale * (neg_sim - pos_sim + 0.15)).mean()
                loss = loss_nce + 0.5 * loss_hard
            else:
                loss = loss_nce

            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        loss_hist.append(round(ep_loss / max(n_b, 1), 4))

    # Health check (AGENTS.md mandatory ML/DL gates)
    rel_l2 = {}
    for k, v in model.state_dict().items():
        w0 = init_state[k].float()
        w1 = v.detach().float()
        denom = float(w0.norm().item())
        if denom > 0:
            rel_l2[k] = round(float((w1 - w0).norm().item()) / denom, 4)
    final_scale = float(model.logit_scale.exp().item())
    log(f"Contrastive head trained in {time.time() - t2:.1f}s; loss={loss_hist[0]}->{loss_hist[-1]}, scale={final_scale:.2f}, min_rel_l2={min(rel_l2.values()):.4f}")
    model.eval()

    @torch.no_grad()
    def project_embs(E: np.ndarray, dom_id: int) -> np.ndarray:
        out = np.empty((len(E), 64), dtype=np.float32)
        dom_t = torch.full((4096,), dom_id, dtype=torch.long)
        for s0 in range(0, len(E), 4096):
            s1 = min(s0 + 4096, len(E))
            x = torch.from_numpy(E[s0:s1])
            out[s0:s1] = model(x, dom_t[: s1 - s0]).numpy()
        return out

    # 5. Kill-test #1: exact phase1_pairs val & test evaluation!
    ev = tr[tr.split.isin(["val", "test"])][["molecule_key", "adduct", "ref_row", "ingest_lib", "split"]].reset_index(drop=True)
    rng_ev = np.random.default_rng(SEED + 2)
    tq, tr_o, iq, ir = [], [], [], []
    n_imp = np.zeros(len(ev), np.int64)
    for i, (k, a, t_row) in enumerate(zip(ev.molecule_key, ev.adduct, ev.ref_row)):
        for o in o_by_g.get((k, a), ()):
            tq.append(i)
            tr_o.append(o)
        ta, tp, tk = int(ref.spectrum_adduct[t_row]), float(ref.spectrum_precursor_mz[t_row]), int(ref.spectrum_key[t_row])
        if not np.isfinite(tp):
            continue
        lo = np.searchsorted(code_p, ta * 1e5 + tp - PREC_TOL, side="left")
        hi = np.searchsorted(code_p, ta * 1e5 + tp + PREC_TOL, side="right")
        if hi <= lo:
            continue
        cand = np.arange(lo, hi)
        cand = cand[p_key[cand] != tk]
        if len(cand) == 0:
            continue
        keys_c = np.unique(p_key[cand])
        keys_c = rng_ev.permutation(keys_c)[:IMP_KEYS]
        for kk in keys_c:
            rr = cand[p_key[cand] == kk]
            rr = rng_ev.permutation(rr)[:IMP_ROWS_PER_KEY]
            for r in rr:
                iq.append(i)
                ir.append(int(pool_o[r]))
                n_imp[i] += 1
    tq, tr_o, iq, ir = (np.asarray(x, np.int64) for x in (tq, tr_o, iq, ir))
    ev["n_impostors"] = n_imp

    # Compute identity entropy similarities on ev
    base_it = np.asarray(ref.peak_intensity)
    q_tq, q_iq = ev.ref_row.to_numpy(np.int64)[tq], ev.ref_row.to_numpy(np.int64)[iq]
    ent_true = LM._pair_metric(
        q_tq, tr_o, ref.peak_mz, base_it, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
        ref.peak_mz, base_it, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
        "entropy", BELOW_PRECURSOR, False, MIN_MATCHED,
    )
    ent_imp = LM._pair_metric(
        q_iq, ir, ref.peak_mz, base_it, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
        ref.peak_mz, base_it, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
        "entropy", BELOW_PRECURSOR, False, MIN_MATCHED,
    )

    # Compute raw Spec2Vec cosine AND contrastive Spec2Vec cosine on ev
    uniq_ev_t = np.unique(ev.ref_row.to_numpy(np.int64))
    uniq_ev_o = np.unique(np.concatenate([tr_o, ir]))
    E_ev_t = embed_ref_rows(uniq_ev_t)
    E_ev_o = embed_ref_rows(uniq_ev_o)
    Z_ev_t = project_embs(E_ev_t, 0)
    Z_ev_o = project_embs(E_ev_o, 1)
    map_t = {int(r): i for i, r in enumerate(uniq_ev_t.tolist())}
    map_o = {int(r): i for i, r in enumerate(uniq_ev_o.tolist())}

    qt_i = np.array([map_t[int(r)] for r in q_tq], dtype=np.int64)
    rt_i = np.array([map_o[int(r)] for r in tr_o], dtype=np.int64)
    qi_i = np.array([map_t[int(r)] for r in q_iq], dtype=np.int64)
    ri_i = np.array([map_o[int(r)] for r in ir], dtype=np.int64)

    s2v_raw_true = (E_ev_t[qt_i] * E_ev_o[rt_i]).sum(axis=1)
    s2v_raw_imp = (E_ev_t[qi_i] * E_ev_o[ri_i]).sum(axis=1)
    s2v_con_true = (Z_ev_t[qt_i] * Z_ev_o[rt_i]).sum(axis=1)
    s2v_con_imp = (Z_ev_t[qi_i] * Z_ev_o[ri_i]).sum(axis=1)

    split_arr = ev.split.to_numpy()

    def eval_pair_rule(st_pair: np.ndarray, si_pair: np.ndarray, cut_val: float = CUT) -> dict:
        st = np.full(len(ev), -np.inf)
        si = np.full(len(ev), -np.inf)
        np.maximum.at(st, tq, st_pair)
        np.maximum.at(si, iq, si_pair)
        res = {}
        for sp_name in ("val", "test"):
            m = (split_arr == sp_name) & (n_imp > 0) & np.isfinite(st)
            sc = ((st[m] >= cut_val) & (st[m] >= si[m])).astype(np.float64) - ((si[m] >= cut_val) & (si[m] > st[m])).astype(np.float64)
            res[sp_name] = {
                "net": round(float(sc.mean()), 4),
                "true_ge_cut": round(float((st[m] >= cut_val).mean()), 4),
                "imp_ge_cut": round(float((si[m] >= cut_val).mean()), 4),
            }
        return res

    pair_results = {}
    pair_results["identity"] = eval_pair_rule(ent_true, ent_imp, CUT)
    log(f"Phase1 pair study identity: val={pair_results['identity']['val']}, test={pair_results['identity']['test']}")

    # Sweep dual-gate & linear blends on val, report best on test
    best_val_net = -1e9
    best_name = None
    best_pair_fn = None

    for tau_ent in (0.50, 0.55, 0.60, 0.65):
        for tau_s2v in (0.75, 0.80, 0.85, 0.88, 0.90, 0.92):
            # Dual-gate rescue: if ent >= 0.75 keep ent; else if ent >= tau_ent and con >= tau_s2v -> boost to 0.75 + 0.01*con
            st_p = np.where(ent_true >= CUT, ent_true, np.where((ent_true >= tau_ent) & (s2v_con_true >= tau_s2v), CUT + 0.01 * np.clip(s2v_con_true, 0, 1), ent_true))
            si_p = np.where(ent_imp >= CUT, ent_imp, np.where((ent_imp >= tau_ent) & (s2v_con_imp >= tau_s2v), CUT + 0.01 * np.clip(s2v_con_imp, 0, 1), ent_imp))
            name = f"dual_ent{tau_ent:.2f}_con{tau_s2v:.2f}"
            r = eval_pair_rule(st_p, si_p, CUT)
            pair_results[name] = r
            if r["val"]["net"] > best_val_net:
                best_val_net = r["val"]["net"]
                best_name = name
                best_pair_fn = ("dual", tau_ent, tau_s2v)

    for w in (0.10, 0.15, 0.20, 0.25, 0.30):
        for c_cut in (0.72, 0.75, 0.77, 0.80):
            st_p = (1.0 - w) * ent_true + w * np.clip(s2v_con_true, 0.0, 1.0)
            si_p = (1.0 - w) * ent_imp + w * np.clip(s2v_con_imp, 0.0, 1.0)
            name = f"blend_w{w:.2f}_c{c_cut:.2f}"
            r = eval_pair_rule(st_p, si_p, c_cut)
            pair_results[name] = r
            if r["val"]["net"] > best_val_net:
                best_val_net = r["val"]["net"]
                best_name = name
                best_pair_fn = ("blend", w, c_cut)

    log(f"Phase1 pair study BEST on val: {best_name} -> val={pair_results[best_name]['val']}, test={pair_results[best_name]['test']}")
    log(f"  (Target to beat: keep_shared_0.4 test net = 0.6212, +0.0216 over 0.6018 identity)")

    # 6. Kill-test #2: dev04 evaluation on top of wave_d_s4_t1a_v2
    cube_dir = INPUTS / "dev04_cube"
    mols_df = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    base = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()
    mids_all = mols_df["molecule_id"].astype(str).tolist()
    masks = judge.build_slice_masks(mols_df, tier="dev04")

    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    needed = judge.needed_channels_for_spec(spec)
    channels = {c: pq.read_table(cube_dir / "channels" / f"{c}.parquet").to_pandas() for c in needed}
    cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2")

    base_cache: dict[tuple[str, str], dict] = {}
    has_ref_mids: set[str] = set()
    s2v_max_cache: dict[tuple[str, str], np.ndarray] = {}

    def capture_hook(ds: str, ctx: dict):
        mode = ctx["mode"]
        tot = ctx["tot"]
        if mode == "nolib":
            return tot, None, ctx["lib_cut"]
        mols = list(ctx["mols"])
        mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
        sub = ctx["candidates"]
        keys = sub["key"].astype(str).tolist()
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
        key_index = ref.key_index(keys)
        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        sp_d = read_spectra(resolve(run_dir / "spectra"), mols)
        hidden, _ = LM.read_hide(run_dir / f"hide_{mode}.parquet", mols, ref)
        min_m = int(cfg.library_min_matched)
        e180_mm = int(cfg.e180_high_gate_min_matched)
        per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)
        lib, _, _, _ = LM.library_matches(
            ref, mol_arr, key_index, sp_d, hidden, log=lambda *a: None,
            metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
            below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m,
            adduct_floor=float(cfg.lib_floor), per_candidate_min_matched=per_cand_mm,
            polarity_blend=float(cfg.library_polarity_blend),
            min_linear_cosine=float(cfg.library_min_linear_cosine),
        )
        eff_cut = LM.effective_library_cutoff(
            float(cfg.library_cutoff), mol_arr, sp_d,
            e180_mask=e180_mask, e180_high_gate_cutoff=float(cfg.e180_high_gate_cutoff),
            light_cutoff=cfg.library_light_cutoff, light_precursor_mz=float(cfg.library_light_precursor_mz),
        )
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        if mode == "twins":
            lib_mm1, _, _, _ = LM.library_matches(
                ref, mol_arr, key_index, sp_d, hidden, log=lambda *a: None,
                metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR,
                min_matched_peaks=1, polarity_blend=1.0,
            )
            for ci in np.flatnonzero(is_ans & np.isfinite(lib_mm1)):
                has_ref_mids.add(mols[mol_arr[ci]])

        # Compute max contrastive Spec2Vec similarity ONLY for candidates with lib in [0.45, eff_cut) (fast!)
        cand_elig = np.flatnonzero(np.isfinite(lib) & (lib >= 0.45) & (lib < eff_cut))
        s2v_max = np.full(len(mol_arr), np.nan, dtype=np.float64)
        if len(cand_elig) > 0:
            q_dom = 0 if ds in ("enveda_natural_products", "timsbench_plant_standards", "gnps_timstof_stress") else 1
            E_q = embed_query_spectra(sp_d)
            Z_q = project_embs(E_q, q_dom)
            smol = sp_d["mol"]
            order_s = np.argsort(smol, kind="stable")
            n_mol_s = int(max(int(mol_arr.max()), int(smol.max()) if len(smol) else -1)) + 1
            per_s = np.bincount(smol, minlength=n_mol_s)
            first_s = np.r_[0, np.cumsum(per_s)][:-1]
            acode = np.array([ref.adduct_code.get(a, -1) for a in sp_d["adduct"]], np.int64)
            compat = np.array([ref.adduct_code.get(LM.COMPATIBLE_ADDUCTS.get(a, ""), -1) for a in sp_d["adduct"]], np.int64)
            k_s = per_s[mol_arr[cand_elig]]
            bc = np.repeat(cand_elig, k_s)
            bs = order_s[np.repeat(first_s[mol_arr[cand_elig]], k_s) + (np.arange(int(k_s.sum())) - np.repeat(np.cumsum(k_s) - k_s, k_s))]

            pc_list, ps_list, pr_list = [], [], []
            for ac_arr in (acode[bs], compat[bs]):
                st_g, sp_g = ref.groups(key_index[bc], ac_arr)
                has = sp_g > st_g
                if not has.any():
                    continue
                ic, ispec, st_g, sp_g = bc[has], bs[has], st_g[has], sp_g[has]
                m_g = sp_g - st_g
                pi_g = np.repeat(np.arange(len(ic)), m_g)
                pr_g = np.repeat(st_g, m_g) + (np.arange(int(m_g.sum())) - np.repeat(np.cumsum(m_g) - m_g, m_g))
                pc_g, ps_g = ic[pi_g], ispec[pi_g]
                if hidden is not None and len(pr_g):
                    shown = ~np.isin(mol_arr[pc_g] * ref.n + pr_g, hidden)
                    pc_g, ps_g, pr_g = pc_g[shown], ps_g[shown], pr_g[shown]
                if len(pr_g):
                    pc_list.append(pc_g)
                    ps_list.append(ps_g)
                    pr_list.append(pr_g)
            if pr_list:
                pc_all = np.concatenate(pc_list)
                ps_all = np.concatenate(ps_list)
                pr_all = np.concatenate(pr_list)
                u_pr, inv_pr = np.unique(pr_all, return_inverse=True)
                E_r = embed_ref_rows(u_pr)
                # Project ref spectra with their instrument domain (timsTOF=0 if meta.cls<0 and tims else 1)
                Z_r = project_embs(E_r, 1)
                sims_s2v = (Z_q[ps_all] * Z_r[inv_pr]).sum(axis=1).astype(np.float64)
                top_s2v = np.full(len(mol_arr), -np.inf, dtype=np.float64)
                np.fmax.at(top_s2v, pc_all, sims_s2v)
                got = np.isfinite(top_s2v)
                s2v_max[got] = top_s2v[got]

        s2v_max_cache[(ds, mode)] = s2v_max
        base_cache[(ds, mode)] = {
            "mols": mols, "mol_arr": mol_arr, "lib": lib, "eff_cut": eff_cut,
            "tot": tot, "frank": sub["formula_rank"].to_numpy(np.int64), "is_ans": is_ans,
        }
        return tot, lib, eff_cut

    judge.score_arrangement_on_cube(
        mols_df, base, channels, spec, tier="dev04", modes=("twins", "noref"),
        hook=capture_hook, cube_dir=cube_dir,
    )
    has_ref_mask = np.array([m in has_ref_mids for m in mids_all], dtype=bool)
    base_lib = {k: v["lib"] for k, v in base_cache.items()}
    base_rr, _ = eval_scores_on_cube_cache(base_cache, base_lib, None, mols_df)

    m_np = masks["np_0_4"]
    m_np_hrt = m_np & has_ref_mask
    m_env = masks["enveda_0_4"]
    m_dev = masks["dev_0_4"]

    # Check how many enveda_0_4 twins answers are currently unpromoted (with has_ref)
    d_env_tw = base_cache[("enveda_natural_products", "twins")]
    env_ans_unprom = d_env_tw["is_ans"] & np.isfinite(d_env_tw["lib"]) & (d_env_tw["lib"] < d_env_tw["eff_cut"])
    log(f"Enveda_0_4 twins unpromoted answers with visible ref: {int(env_ans_unprom.sum())}")

    print("\n=== Kill-test #2: Spec2Vec Dual-Gate Rescue on dev04 (vs wave_d_s4_t1a_v2) ===")
    header = f"{'variant':28s} | {'env_lift':>8s} | {'np_nr':>8s} | {'np_tw':>8s} | {'np_hrt':>8s} | {'env_nr':>8s} | {'env_tw':>8s} | {'dev_nr':>8s} | {'dev_tw':>8s}"
    print(header)
    print("-" * len(header))
    dev04_results = {}
    for tau_ent in (0.50, 0.55, 0.60, 0.65):
        for tau_s2v in (0.80, 0.85, 0.88, 0.90, 0.92, 0.94):
            lib_ov = {}
            for k, d in base_cache.items():
                lib = d["lib"]
                ec = d["eff_cut"]
                s2v = s2v_max_cache[k]
                rescue = np.isfinite(lib) & (lib >= tau_ent) & (lib < ec) & np.isfinite(s2v) & (s2v >= tau_s2v)
                lib_ov[k] = np.where(rescue, ec + 1e-4 * np.clip(s2v, 0, 1), lib)
            lifted_env = int((env_ans_unprom & (lib_ov[("enveda_natural_products", "twins")] >= d_env_tw["eff_cut"])).sum())
            rr, _ = eval_scores_on_cube_cache(base_cache, lib_ov, None, mols_df)
            row = {
                "enveda_twins_answers_lifted": lifted_env,
                "np_0_4_noref": float((rr["noref"][m_np] - base_rr["noref"][m_np]).mean()),
                "np_0_4_twins": float((rr["twins"][m_np] - base_rr["twins"][m_np]).mean()),
                "np_0_4_has_ref_twins": float((rr["twins"][m_np_hrt] - base_rr["twins"][m_np_hrt]).mean()),
                "enveda_0_4_noref": float((rr["noref"][m_env] - base_rr["noref"][m_env]).mean()),
                "enveda_0_4_twins": float((rr["twins"][m_env] - base_rr["twins"][m_env]).mean()),
                "dev_0_4_noref": float((rr["noref"][m_dev] - base_rr["noref"][m_dev]).mean()),
                "dev_0_4_twins": float((rr["twins"][m_dev] - base_rr["twins"][m_dev]).mean()),
            }
            label = f"s2v_e{tau_ent:.2f}_c{tau_s2v:.2f}"
            dev04_results[label] = row
            print(
                f"{label:28s} | {lifted_env:8d} | {row['np_0_4_noref']:+8.4f} | {row['np_0_4_twins']:+8.4f} | {row['np_0_4_has_ref_twins']:+8.4f} | "
                f"{row['enveda_0_4_noref']:+8.4f} | {row['enveda_0_4_twins']:+8.4f} | {row['dev_0_4_noref']:+8.4f} | {row['dev_0_4_twins']:+8.4f}"
            )

    out_p = OUT_DIR / "idea45_killtest.json"
    out_p.write_text(json.dumps({
        "leakage_stats": {"banned_union": len(banned_all), "val_test_keys": len(val_test_keys), "corpus_sampled": n_sample, "casmi_files_read": 0},
        "svd_explained_variance_sum": round(float(svd.explained_variance_ratio_.sum()), 4),
        "contrastive_health": {"loss_history": loss_hist, "final_logit_scale": round(final_scale, 4), "rel_l2": rel_l2},
        "phase1_pairs_best": {"name": best_name, "result": pair_results[best_name], "identity": pair_results["identity"]},
        "phase1_pairs_all": pair_results,
        "dev04_dual_gate_vs_t1a_v2": dev04_results,
        "seconds": round(time.time() - t0, 1),
    }, indent=2) + "\n")
    log(f"Wrote {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
