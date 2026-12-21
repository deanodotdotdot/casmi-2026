#!/usr/bin/env python3
"""Train Wave 34A `PeakFragCross` with Exposure-Neutral Same-Formula Hard-Decoy Slates.

Features:
  - One-time parallel pure-RDKit stereo-free CSR graph caching (`mols_csr.npz`, `ext_csr.npz`)
    eliminating RDKit overhead inside the training loop.
  - Balanced 50% non-e180 / 50% e180 timsTOF epoch sampling + adduct rebalancing + 3-5%
    `unknown`/`missing` conditioning dropout so EVERY conditioning embedding adapts cleanly.
  - Same-formula in-slate InfoNCE / ListNet ranking loss (`1` pos + `15` hard same-formula
    decoys: up to `7` in-corpus + `8+` external biological/PubChem) + explicit exposure-neutral
    negative-gap regularizer `L_exp = lambda_exp * (mean_in - mean_ext)^2`.
  - Live per-epoch held-out validation (`val_mrr16`, `val_r1`, AND live `val_exposure_gap_z`!)
    + `pipeline/model_health.py` `.record.json` tracking + clean `--resume` for Phase-0 -> Full.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from pipeline import model_health as MH  # noqa: E402
from pipeline.results.w34a_peak_frag_cross.fragment_match import (  # noqa: E402
    CSRGraphStore,
    MAX_PEAKS,
    featurize_compact_graph,
    prepare_query_peaks,
)
from pipeline.results.w34a_peak_frag_cross.model_peak_frag_cross import (  # noqa: E402
    PeakFragCross,
    PeakFragCrossConfig,
    compute_health_record,
    load_checkpoint,
    save_checkpoint,
    snapshot_module_weights,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _featurize_chunk(smiles_list: list[str]) -> list[Any]:
    return [featurize_compact_graph(s) for s in smiles_list]


def build_or_load_csr_cache(
    smiles_list: list[str],
    cache_path: Path,
    *,
    workers: int = 8,
    active_indices: np.ndarray | None = None,
) -> CSRGraphStore:
    """Build or load a flat `CSRGraphStore` `.npz` (supporting sparse active subset for fast CPU smoke)."""
    if cache_path.is_file():
        st = CSRGraphStore.load_npz(cache_path)
        if st.n_mols == len(smiles_list):
            _log(f"Loaded cached CSR store {cache_path.name}: n={st.n_mols:,}, valid={int(st.valid.sum()):,}")
            return st

    t0 = time.perf_counter()
    n_total = len(smiles_list)
    host_cpus = os.cpu_count() or 1
    _log(f"CSR build start ({cache_path.name}): host_vCPUs={host_cpus}, workers={workers}, total_smiles={n_total:,}")
    graphs: list[Any] = [None] * n_total
    if active_indices is not None:
        act = np.unique(active_indices[(active_indices >= 0) & (active_indices < n_total)])
        sub_smis = [smiles_list[int(i)] for i in act]
        _log(f"Featurizing active subset {len(sub_smis):,}/{n_total:,} SMILES for {cache_path.name} ({workers} workers)...")
        if workers <= 1 or len(sub_smis) < 256:
            sub_g = _featurize_chunk(sub_smis)
        else:
            csz = max(64, (len(sub_smis) + workers * 4 - 1) // (workers * 4))
            chunks = [sub_smis[i : i + csz] for i in range(0, len(sub_smis), csz)]
            sub_g = []
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for out_c in ex.map(_featurize_chunk, chunks):
                    sub_g.extend(out_c)
        for idx_i, g in zip(act.tolist(), sub_g):
            graphs[idx_i] = g
    else:
        _log(f"Featurizing all {n_total:,} SMILES for {cache_path.name} ({workers} workers)...")
        if workers <= 1 or n_total < 256:
            graphs = _featurize_chunk(smiles_list)
        else:
            csz = max(128, (n_total + workers * 8 - 1) // (workers * 8))
            chunks = [smiles_list[i : i + csz] for i in range(0, n_total, csz)]
            graphs = []
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for out_c in ex.map(_featurize_chunk, chunks):
                    graphs.extend(out_c)

    store = CSRGraphStore(graphs)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    store.save_npz(cache_path)
    _log(
        f"Built & saved {cache_path.name}: valid={int(store.valid.sum()):,}/{n_total:,} "
        f"in {time.perf_counter()-t0:.1f}s ({cache_path.stat().st_size/1e6:.1f} MB)"
    )
    return store


class CombinedGraphBank:
    """Unified accessor mapping positive/in-corpus `mol_idx >= 0` and external `-(ext_id+1) < 0` into one CSR collation."""

    def __init__(self, mol_store: CSRGraphStore, ext_store: CSRGraphStore) -> None:
        self.mol_store = mol_store
        self.ext_store = ext_store
        # Merge into one contiguous CSR table in RAM for single-array ultra-fast slicing!
        self.n_mols = mol_store.n_mols
        self.n_ext = ext_store.n_mols
        self.total = self.n_mols + self.n_ext

        merged = CSRGraphStore.__new__(CSRGraphStore)
        merged.n_mols = self.total
        merged.valid = np.concatenate([mol_store.valid, ext_store.valid])
        merged.mol_mass = np.concatenate([mol_store.mol_mass, ext_store.mol_mass])
        merged.atom_ptr = np.concatenate([mol_store.atom_ptr[:-1], ext_store.atom_ptr + mol_store.atom_ptr[-1]])
        merged.bond_ptr = np.concatenate([mol_store.bond_ptr[:-1], ext_store.bond_ptr + mol_store.bond_ptr[-1]])
        merged.frag_ptr = np.concatenate([mol_store.frag_ptr[:-1], ext_store.frag_ptr + mol_store.frag_ptr[-1]])
        merged.atom_cat = np.concatenate([mol_store.atom_cat, ext_store.atom_cat], axis=0)
        merged.atom_cont = np.concatenate([mol_store.atom_cont, ext_store.atom_cont], axis=0)
        merged.bond_u = np.concatenate([mol_store.bond_u, ext_store.bond_u])
        merged.bond_v = np.concatenate([mol_store.bond_v, ext_store.bond_v])
        merged.bond_cat = np.concatenate([mol_store.bond_cat, ext_store.bond_cat], axis=0)
        merged.frag_type = np.concatenate([mol_store.frag_type, ext_store.frag_type])
        merged.frag_mask_lo = np.concatenate([mol_store.frag_mask_lo, ext_store.frag_mask_lo])
        merged.frag_mask_hi = np.concatenate([mol_store.frag_mask_hi, ext_store.frag_mask_hi])
        merged.frag_cut_b1 = np.concatenate([mol_store.frag_cut_b1, ext_store.frag_cut_b1])
        merged.frag_cut_b2 = np.concatenate([mol_store.frag_cut_b2, ext_store.frag_cut_b2])
        merged.frag_mass = np.concatenate([mol_store.frag_mass, ext_store.frag_mass])
        merged.frag_elem = np.concatenate([mol_store.frag_elem, ext_store.frag_elem], axis=0)
        self.merged = merged

    def encode_id(self, cand_id: np.ndarray) -> np.ndarray:
        """Map signed candidate IDs (`>=0` -> mol_idx, `<0` -> `n_mols + (-id - 1)`) to merged CSR index."""
        cid = np.asarray(cand_id, dtype=np.int64)
        return np.where(cid >= 0, cid, self.n_mols + (-cid - 1))

    def is_valid_id(self, cand_id: int) -> bool:
        idx = cand_id if cand_id >= 0 else (self.n_mols + (-cand_id - 1))
        return 0 <= idx < self.total and bool(self.merged.valid[idx])

    def collate_signed(self, cand_ids: np.ndarray) -> dict[str, torch.Tensor]:
        return self.merged.collate_indices(self.encode_id(cand_ids))


def assemble_slate_batch(
    spec_ids: np.ndarray,         # [B_s]
    cand_ids: np.ndarray,         # [B_s, C] signed IDs
    cand_roles: np.ndarray,       # [B_s, C] int8 (0=pos, 1=in_train, 2=ext)
    bank: CombinedGraphBank,
    spec_npz: dict[str, np.ndarray],
    *,
    rng: np.random.Generator | None = None,
    cond_dropout: bool = False,
) -> dict[str, torch.Tensor]:
    """Assemble `[B_s * C]` flat pair tensors for one slate batch."""
    B_s, C = cand_ids.shape
    B = B_s * C
    batch = bank.collate_signed(cand_ids.reshape(-1))

    peak_ptr = spec_npz["peak_ptr"]
    peak_mz = spec_npz["peak_mz"]
    peak_int = spec_npz["peak_int"]

    q_mz = np.full((B_s, MAX_PEAKS), 1e9, dtype=np.float32)
    q_int = np.zeros((B_s, MAX_PEAKS), dtype=np.float32)
    q_mask = np.zeros((B_s, MAX_PEAKS), dtype=np.bool_)
    adduct_s = np.zeros(B_s, dtype=np.int64)
    inst_s = np.zeros(B_s, dtype=np.int64)
    ce_kind_s = np.zeros(B_s, dtype=np.int64)
    ce_cont_s = np.zeros((B_s, 4), dtype=np.float32)
    prec_s = np.zeros(B_s, dtype=np.float32)

    for bi, sid in enumerate(spec_ids.tolist()):
        p0, p1 = int(peak_ptr[sid]), int(peak_ptr[sid + 1])
        a, b, c = prepare_query_peaks(peak_mz[p0:p1], peak_int[p0:p1].astype(np.float32), max_peaks=MAX_PEAKS)
        q_mz[bi], q_int[bi], q_mask[bi] = a, b, c
        aid = int(spec_npz["adduct"][sid])
        iid = int(spec_npz["instrument"][sid])
        ck = int(spec_npz["ce_kind"][sid])
        ckn = bool(spec_npz["ce_known"][sid])
        cmin = float(spec_npz["ce_min"][sid]) / 100.0 if ckn else 0.0
        cev = float(spec_npz["ce_ev"][sid]) / 100.0 if ckn else 0.0
        cmax = float(spec_npz["ce_max"][sid]) / 100.0 if ckn else 0.0
        if cond_dropout and rng is not None:
            if rng.random() < 0.03:
                aid = 0
            if rng.random() < 0.03:
                iid = 0
            if rng.random() < 0.05:
                ck = 0
                ckn = False
                cmin = cev = cmax = 0.0
        adduct_s[bi] = aid
        inst_s[bi] = iid
        ce_kind_s[bi] = ck
        ce_cont_s[bi] = (cmin, cev, cmax, 1.0 if ckn else 0.0)
        prec_s[bi] = float(spec_npz["prec_mz"][sid])

    # Tile per-query tensors across C candidates
    batch["q_mz"] = torch.from_numpy(np.repeat(q_mz, C, axis=0))
    batch["q_int"] = torch.from_numpy(np.repeat(q_int, C, axis=0))
    batch["q_mask"] = torch.from_numpy(np.repeat(q_mask, C, axis=0))
    batch["adduct_id"] = torch.from_numpy(np.repeat(adduct_s, C, axis=0))
    batch["inst_id"] = torch.from_numpy(np.repeat(inst_s, C, axis=0))
    batch["ce_kind"] = torch.from_numpy(np.repeat(ce_kind_s, C, axis=0))
    batch["ce_cont"] = torch.from_numpy(np.repeat(ce_cont_s, C, axis=0))
    batch["prec_mz"] = torch.from_numpy(np.repeat(prec_s, C, axis=0))
    batch["cand_role"] = torch.from_numpy(cand_roles.astype(np.int64))
    batch["n_slates"] = torch.tensor(B_s, dtype=torch.long)
    batch["slate_size"] = torch.tensor(C, dtype=torch.long)
    return batch


def sample_epoch_slates(
    *,
    epoch: int,
    n_slates: int,
    n_decoys: int,
    mol_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    spec_npz: dict[str, np.ndarray],
    mol_to_specs: dict[int, np.ndarray],
    tr_fk_map: dict[int, np.ndarray],
    ext_fk_map: dict[int, np.ndarray],
    bank: CombinedGraphBank,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Sample balanced 50% non-e180 / 50% e180 training slates with STRICT B2/Cleanup-#4/#6 hygiene:
      - Exact same `formula_key` ONLY (zero mass-differing nearby fallback!).
      - Exact formal-charge match (`has_formal_charge == pos_chg`) across pos, in-corpus, and ext decoys.
      - Zero duplicate IK14s within any slate (fixes duplicate-IK14 self-decoys!).
    """
    rng = np.random.default_rng(seed + 1009 * epoch)

    mol_ik14_arr = mol_df["ik14"].astype(str).to_numpy()
    mol_sik14_arr = mol_df["smiles_ik14"].astype(str).to_numpy() if "smiles_ik14" in mol_df.columns else mol_ik14_arr
    mol_chg_arr = mol_df["has_formal_charge"].to_numpy(dtype=bool)
    mol_bio_arr = mol_df["is_bio"].to_numpy(dtype=bool) if "is_bio" in mol_df.columns else np.ones(len(mol_df), dtype=bool)
    ext_ik14_arr = ext_df["ik14"].astype(str).to_numpy()
    ext_sik14_arr = ext_df["smiles_ik14"].astype(str).to_numpy() if "smiles_ik14" in ext_df.columns else ext_ik14_arr
    ext_chg_arr = ext_df["has_formal_charge"].to_numpy(dtype=bool)

    tr_df = mol_df[(~mol_df["is_val"].astype(bool)) & mol_df["has_valid_fk"].astype(bool)].copy()
    valid_m = np.fromiter((bank.is_valid_id(int(m)) and (int(m) in mol_to_specs) for m in tr_df["mol_idx"]), dtype=bool, count=len(tr_df))
    tr_df = tr_df.loc[valid_m].reset_index(drop=True)

    # Oversample slightly to absorb formulas with < n_decoys charge-matched exact same-formula isomers
    n_draw = int(n_slates * 1.6) + 256
    non_e = tr_df[tr_df["has_non_e180"].astype(bool)]
    only_e = tr_df[~tr_df["has_non_e180"].astype(bool)]
    n_half = n_draw // 2
    sel_non = non_e.sample(n=n_half, replace=(len(non_e) < n_half), random_state=int(rng.integers(1 << 31))) if len(non_e) else tr_df.iloc[:0]
    sel_e = only_e.sample(n=n_draw - len(sel_non), replace=(len(only_e) < (n_draw - len(sel_non))), random_state=int(rng.integers(1 << 31))) if len(only_e) else tr_df.sample(n=n_draw - len(sel_non), replace=True, random_state=int(rng.integers(1 << 31)))
    chosen = pd.concat([sel_non, sel_e], ignore_index=True).sample(frac=1.0, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)

    spec_ids = np.zeros(n_slates, dtype=np.int32)
    cand_ids = np.zeros((n_slates, n_decoys + 1), dtype=np.int32)
    cand_roles = np.zeros((n_slates, n_decoys + 1), dtype=np.int8)

    spec_adduct = spec_npz["adduct"]
    adduct_pref = np.array([1.0, 1.0, 1.5, 2.0, 2.5, 2.0, 2.0, 2.5, 1.8, 2.0, 2.5], dtype=np.float64)

    n_ok = 0
    pos_chg_sum = in_chg_sum = ex_chg_sum = 0
    pos_bio_sum = in_bio_sum = ex_bio_sum = 0
    in_tot = ex_tot = 0
    for r in chosen.itertuples():
        if n_ok >= n_slates:
            break
        midx = int(r.mol_idx)
        pik = mol_ik14_arr[midx]
        psik = mol_sik14_arr[midx]
        pchg = bool(mol_chg_arr[midx])
        pbio = bool(mol_bio_arr[midx])
        s_arr = mol_to_specs[midx]
        if len(s_arr) == 1:
            sid = int(s_arr[0])
        else:
            w = adduct_pref[np.clip(spec_adduct[s_arr], 0, 10)]
            w = w / w.sum()
            sid = int(rng.choice(s_arr, p=w))

        fk = int(r.formula_key)
        in_pool_raw = tr_fk_map.get(fk)
        ex_pool_raw = ext_fk_map.get(fk)

        seen_iks = {pik, psik}
        in_cands: list[int] = []
        if in_pool_raw is not None and len(in_pool_raw) > 1:
            for c in in_pool_raw:
                ci = int(c)
                cik = mol_ik14_arr[ci]
                csik = mol_sik14_arr[ci]
                if cik in seen_iks or csik in seen_iks or bool(mol_chg_arr[ci]) != pchg or bool(mol_bio_arr[ci]) != pbio or not bank.is_valid_id(ci):
                    continue
                seen_iks.add(cik)
                seen_iks.add(csik)
                in_cands.append(ci)

        ex_cands: list[int] = []
        if ex_pool_raw is not None and len(ex_pool_raw) > 0 and pbio:
            for e in ex_pool_raw:
                ei = int(e)
                eik = ext_ik14_arr[ei]
                esik = ext_sik14_arr[ei]
                se = -(ei + 1)
                if eik in seen_iks or esik in seen_iks or bool(ext_chg_arr[ei]) != pchg or not bank.is_valid_id(se):
                    continue
                seen_iks.add(eik)
                seen_iks.add(esik)
                ex_cands.append(se)

        # STRICT exact same-formula charge-matched biological decoys ONLY (zero mass-differing fallback!)
        if len(in_cands) + len(ex_cands) < n_decoys:
            continue

        take_in = min(len(in_cands), n_decoys // 2)
        take_ex = min(len(ex_cands), n_decoys - take_in)
        if take_in + take_ex < n_decoys:
            take_in = min(len(in_cands), n_decoys - take_ex)
        if take_in + take_ex < n_decoys:
            continue

        sel_in = rng.choice(in_cands, size=take_in, replace=False).tolist() if take_in > 0 else []
        sel_ex = rng.choice(ex_cands, size=take_ex, replace=False).tolist() if take_ex > 0 else []

        pos_chg_sum += int(pchg)
        in_chg_sum += sum(int(mol_chg_arr[c]) for c in sel_in)
        ex_chg_sum += sum(int(ext_chg_arr[-e - 1]) for e in sel_ex)
        pos_bio_sum += int(pbio)
        in_bio_sum += sum(int(mol_bio_arr[c]) for c in sel_in)
        ex_bio_sum += len(sel_ex)
        in_tot += len(sel_in)
        ex_tot += len(sel_ex)

        row_c = [midx] + sel_in + sel_ex
        row_t = [0] + [1] * len(sel_in) + [2] * len(sel_ex)
        perm = rng.permutation(n_decoys + 1)
        spec_ids[n_ok] = sid
        cand_ids[n_ok] = np.asarray(row_c, dtype=np.int32)[perm]
        cand_roles[n_ok] = np.asarray(row_t, dtype=np.int8)[perm]
        n_ok += 1

    balance = {
        "n_slates_sampled": int(n_ok),
        "pos_bio_pct": round(100.0 * pos_bio_sum / max(n_ok, 1), 2),
        "in_dec_bio_pct": round(100.0 * in_bio_sum / max(in_tot, 1), 2),
        "ext_dec_bio_pct": round(100.0 * ex_bio_sum / max(ex_tot, 1), 2),
        "pos_chg_pct": round(100.0 * pos_chg_sum / max(n_ok, 1), 2),
        "in_dec_chg_pct": round(100.0 * in_chg_sum / max(in_tot, 1), 2),
        "ext_dec_chg_pct": round(100.0 * ex_chg_sum / max(ex_tot, 1), 2),
        "ext_dec_share_pct": round(100.0 * ex_tot / max(in_tot + ex_tot, 1), 2),
    }
    return spec_ids[:n_ok], cand_ids[:n_ok], cand_roles[:n_ok], balance


def build_same_precursor_shuffled_specs(
    val_spec_ids: np.ndarray,
    val_fks: np.ndarray | None,
    val_cand_ids: np.ndarray,
    spec_npz: dict[str, np.ndarray],
    *,
    seed: int = 20261213,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Build same-precursor shuffled-spectrum control (Opus B2): swap query spectrum with a DIFFERENT molecule
    sharing exact `(formula_key, adduct)` -> exact `formula_key` -> nearest `prec_mz` within 0.05 Da & same adduct
    (plus <= 2.0 Da fallback ONLY on tiny smoke subsets with < 16 matched slates)."""
    n = len(val_spec_ids)
    rng = np.random.default_rng(seed)
    pos_mids = val_cand_ids[:, 0]
    prec_mz = spec_npz["prec_mz"][val_spec_ids].astype(np.float64)
    adducts = spec_npz["adduct"][val_spec_ids].astype(np.int64)
    shuf_specs = np.full(n, -1, dtype=np.int32)
    matched_mask = np.zeros(n, dtype=bool)
    n_exact_fk = 0

    # Pass 1: Exact same (formula_key, adduct) derangement (0.0 Da mass diff AND identical adduct!)
    if val_fks is not None and len(val_fks) == n:
        by_fka: dict[tuple[int, int], list[int]] = {}
        for i in range(n):
            by_fka.setdefault((int(val_fks[i]), int(adducts[i])), []).append(i)
        for idxs in by_fka.values():
            if len(idxs) >= 2:
                arr = np.array(idxs, dtype=np.int64)
                rng.shuffle(arr)
                for k_i in range(len(arr)):
                    src, dst = int(arr[k_i]), int(arr[(k_i + 1) % len(arr)])
                    if pos_mids[src] != pos_mids[dst]:
                        shuf_specs[src] = val_spec_ids[dst]
                        matched_mask[src] = True
                        n_exact_fk += 1

        # Pass 2: Exact same formula_key (any adduct, still 0.0 Da exact neutral mass!)
        by_fk: dict[int, list[int]] = {}
        for i in range(n):
            if not matched_mask[i]:
                by_fk.setdefault(int(val_fks[i]), []).append(i)
        for idxs in by_fk.values():
            if len(idxs) >= 2:
                arr = np.array(idxs, dtype=np.int64)
                rng.shuffle(arr)
                for k_i in range(len(arr)):
                    src, dst = int(arr[k_i]), int(arr[(k_i + 1) % len(arr)])
                    if pos_mids[src] != pos_mids[dst]:
                        shuf_specs[src] = val_spec_ids[dst]
                        matched_mask[src] = True
                        n_exact_fk += 1

    # Pass 3: Nearest precursor m/z within 0.05 Da AND same adduct (distinct molecule)
    def _nearest_fallback(max_da: float) -> int:
        cnt = 0
        unmatched = np.flatnonzero(~matched_mask)
        if not len(unmatched):
            return 0
        ord_p = np.argsort(prec_mz)
        p_sorted = prec_mz[ord_p]
        for i in unmatched.tolist():
            pos_p = int(np.searchsorted(p_sorted, prec_mz[i]))
            best_j = -1
            best_d = max_da
            for off in range(-8, 9):
                q = pos_p + off
                if 0 <= q < n:
                    j = int(ord_p[q])
                    if j != i and pos_mids[j] != pos_mids[i] and adducts[j] == adducts[i]:
                        d = abs(prec_mz[j] - prec_mz[i])
                        if d < best_d:
                            best_d = d
                            best_j = j
            if best_j >= 0:
                shuf_specs[i] = val_spec_ids[best_j]
                matched_mask[i] = True
                cnt += 1
        return cnt

    n_005da = _nearest_fallback(0.05)
    n_smoke_fb = 0
    if int(matched_mask.sum()) < min(16, n // 2):
        n_smoke_fb = _nearest_fallback(2.0)

    stats = {
        "n_total": int(n),
        "n_matched": int(matched_mask.sum()),
        "n_exact_fk": int(n_exact_fk),
        "n_within_005da": int(n_005da),
        "n_smoke_2da_fallback": int(n_smoke_fb),
    }
    return shuf_specs, matched_mask, stats


@torch.no_grad()
def evaluate_val_slates(
    model: PeakFragCross,
    val_spec_ids: np.ndarray,
    val_cand_ids: np.ndarray,
    val_cand_roles: np.ndarray,
    bank: CombinedGraphBank,
    spec_npz: dict[str, np.ndarray],
    *,
    val_fks: np.ndarray | None = None,
    device: torch.device,
    batch_slates: int = 16,
    use_amp: bool = False,
) -> dict[str, float]:
    """Evaluate held-out IK14-disjoint val slates: conservative tie-safe `val_mrr16`, `val_r1`,
    live `val_exposure_gap_z`, same-precursor shuffled-spectrum control `val_shuf_mrr16`, and `P3 blind`."""
    model.eval()

    def _score_slates(s_ids: np.ndarray, c_ids: np.ndarray, c_roles: np.ndarray, check_blind: bool) -> tuple[list[float], list[float], list[float], list[float], float]:
        n = len(s_ids)
        rr_l: list[float] = []
        r1_l: list[float] = []
        eg_z: list[float] = []
        eg_r: list[float] = []
        p3_b = 0.0
        for a in range(0, n, batch_slates):
            b = min(n, a + batch_slates)
            batch = assemble_slate_batch(s_ids[a:b], c_ids[a:b], c_roles[a:b], bank, spec_npz)
            B_s = int(batch["n_slates"].item())
            C = int(batch["slate_size"].item())
            dev_b = {k: v.to(device, non_blocking=True) for k, v in batch.items() if isinstance(v, torch.Tensor) and k not in ("n_slates", "slate_size", "cand_role")}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_amp and device.type == "cuda")):
                sc = model(dev_b)["score"].float().view(B_s, C).cpu().numpy()

            if check_blind and a == 0:
                bl_b = dict(dev_b)
                bl_b["q_mask"] = torch.zeros_like(dev_b["q_mask"])
                bl_b["q_int"] = torch.zeros_like(dev_b["q_int"])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_amp and device.type == "cuda")):
                    bl_sc = model(bl_b)["score"].float()
                p3_b = float(bl_sc.abs().max().item())

            roles = c_roles[a:b]
            for i in range(B_s):
                s_row = sc[i]
                r_row = roles[i]
                pos_i = int(np.argmax(r_row == 0))
                # Cleanup #5: conservative pessimistic tie-safe rank (exact ties NEVER help the answer!)
                rk = int(np.sum(s_row >= s_row[pos_i]))
                rr_l.append(1.0 / max(rk, 1))
                r1_l.append(1.0 if rk == 1 else 0.0)
                in_m = r_row == 1
                ex_m = r_row == 2
                if in_m.any() and ex_m.any():
                    sd = float(np.std(s_row))
                    mu = float(np.mean(s_row))
                    z = (s_row - mu) / max(sd, 1e-6)
                    eg_z.append(float(z[in_m].mean() - z[ex_m].mean()))
                    eg_r.append(float(s_row[in_m].mean() - s_row[ex_m].mean()))
        return rr_l, r1_l, eg_z, eg_r, p3_b

    rr_list, r1_list, exp_gaps_z, exp_gaps_raw, p3_blind_max = _score_slates(
        val_spec_ids, val_cand_ids, val_cand_roles, check_blind=True
    )

    # B2 Mandatory Control: Same-precursor shuffled-spectrum MRR (must collapse near ~0.211 chance!)
    shuf_specs, shuf_ok, shuf_stats = build_same_precursor_shuffled_specs(val_spec_ids, val_fks, val_cand_ids, spec_npz)
    shuf_idx = np.flatnonzero(shuf_ok)[: min(1000, int(shuf_ok.sum()))]
    if len(shuf_idx) > 0:
        shuf_rr, _, _, _, _ = _score_slates(
            shuf_specs[shuf_idx], val_cand_ids[shuf_idx], val_cand_roles[shuf_idx], check_blind=False
        )
        val_shuf_mrr = float(np.mean(shuf_rr))
    else:
        val_shuf_mrr = float("nan")

    return {
        "n_val_slates": int(len(rr_list)),
        "val_mrr16": round(float(np.mean(rr_list)) if rr_list else 0.0, 5),
        "val_r1": round(float(np.mean(r1_list)) if r1_list else 0.0, 5),
        "val_shuf_n": int(len(shuf_idx)),
        "val_shuf_exact_fk_n": int(shuf_stats["n_exact_fk"]),
        "val_shuf_mrr16": round(val_shuf_mrr, 5) if math.isfinite(val_shuf_mrr) else None,
        "val_exposure_gap_z": round(float(np.mean(exp_gaps_z)) if exp_gaps_z else 0.0, 5),
        "val_exposure_gap_raw": round(float(np.mean(exp_gaps_raw)) if exp_gaps_raw else 0.0, 5),
        "p3_blind_max_abs": p3_blind_max,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train Wave 34A PeakFragCross.")
    ap.add_argument("--pack-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--start-epoch", type=int, default=1)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--epoch-slates", type=int, default=65536)
    ap.add_argument("--n-decoys", type=int, default=15)
    ap.add_argument("--batch-slates", type=int, default=16)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--lambda-exp", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--use-amp", action="store_true")
    ap.add_argument("--cpu-smoke", action="store_true", help="Fast full-size local CPU smoke (small active subset, 2 epochs).")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu_smoke else "cpu")
    use_amp = bool(args.use_amp and device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    _log(f"Device={device} | AMP_BF16={use_amp} | epochs={args.start_epoch}..{args.epochs} | slates/ep={args.epoch_slates:,} | B_slates={args.batch_slates}")

    # Load pack metadata
    mol_df = pq.read_table(args.pack_dir / "molecules.parquet").to_pandas()
    ext_df = pq.read_table(args.pack_dir / "ext_decoys.parquet").to_pandas()
    with np.load(args.pack_dir / "spectra.npz", allow_pickle=False) as z:
        spec_npz = {k: z[k] for k in z.files}
    with np.load(args.pack_dir / "train_fk_csr.npz", allow_pickle=False) as z:
        tr_fk_keys, tr_fk_ptr, tr_fk_mols = z["fk_keys"], z["fk_ptr"], z["mol_idx"]
    with np.load(args.pack_dir / "ext_fk_csr.npz", allow_pickle=False) as z:
        ex_fk_keys, ex_fk_ptr, ex_fk_ids = z["fk_keys"], z["fk_ptr"], z["ext_id"]
    with np.load(args.pack_dir / "val_slates.npz", allow_pickle=False) as z:
        val_spec_ids = z["spec_idx"]
        val_fks = z["formula_key"] if "formula_key" in z.files else None
        val_cand_ids = z["cand_id"]
        val_cand_roles = z["cand_role"]

    if args.cpu_smoke:
        val_spec_ids = val_spec_ids[:48]
        val_fks = val_fks[:48] if val_fks is not None else None
        val_cand_ids = val_cand_ids[:48]
        val_cand_roles = val_cand_roles[:48]
        # Build tiny active molecule + ext subset for instant CPU smoke (512 mols + their decoys)
        tr_fk_map = {int(k): tr_fk_mols[int(tr_fk_ptr[i]) : int(tr_fk_ptr[i + 1])] for i, k in enumerate(tr_fk_keys)}
        ext_fk_map = {int(k): ex_fk_ids[int(ex_fk_ptr[i]) : int(ex_fk_ptr[i + 1])] for i, k in enumerate(ex_fk_keys)}
        tr_sub = mol_df[(~mol_df["is_val"].astype(bool)) & mol_df["has_valid_fk"].astype(bool)].head(512)
        act_mols: set[int] = set(tr_sub["mol_idx"].astype(int).tolist())
        act_exts: set[int] = set()
        for fk in tr_sub["formula_key"].astype(int).tolist():
            if fk in tr_fk_map:
                act_mols.update(int(x) for x in tr_fk_map[fk][:16])
            if fk in ext_fk_map:
                act_exts.update(int(x) for x in ext_fk_map[fk][:16])
        for cid in val_cand_ids.ravel().tolist():
            if cid >= 0:
                act_mols.add(int(cid))
            else:
                act_exts.add(-int(cid) - 1)
        mol_store = build_or_load_csr_cache(
            mol_df["canonical_smiles"].astype(str).tolist(),
            args.cache_dir / "smoke_mols_csr.npz",
            workers=min(args.workers, 4),
            active_indices=np.array(sorted(act_mols), dtype=np.int64),
        )
        ext_store = build_or_load_csr_cache(
            ext_df["smiles"].astype(str).tolist(),
            args.cache_dir / "smoke_ext_csr.npz",
            workers=min(args.workers, 4),
            active_indices=np.array(sorted(act_exts), dtype=np.int64),
        )
    else:
        tr_fk_map = {int(k): tr_fk_mols[int(tr_fk_ptr[i]) : int(tr_fk_ptr[i + 1])] for i, k in enumerate(tr_fk_keys)}
        ext_fk_map = {int(k): ex_fk_ids[int(ex_fk_ptr[i]) : int(ex_fk_ptr[i + 1])] for i, k in enumerate(ex_fk_keys)}
        mol_store = build_or_load_csr_cache(
            mol_df["canonical_smiles"].astype(str).tolist(),
            args.cache_dir / "mols_csr.npz",
            workers=args.workers,
        )
        ext_store = build_or_load_csr_cache(
            ext_df["smiles"].astype(str).tolist(),
            args.cache_dir / "ext_csr.npz",
            workers=args.workers,
        )

    bank = CombinedGraphBank(mol_store, ext_store)

    # Filter val slates to those with 100% valid graphs
    v_keep = np.array([all(bank.is_valid_id(int(c)) for c in row) for row in val_cand_ids], dtype=bool)
    val_spec_ids = val_spec_ids[v_keep]
    val_fks = val_fks[v_keep] if val_fks is not None else None
    val_cand_ids = val_cand_ids[v_keep]
    val_cand_roles = val_cand_roles[v_keep]

    # Build mol_idx -> train spectrum indices lookup
    tr_s_idx = np.flatnonzero(~spec_npz["is_val"])
    tr_s_m = spec_npz["mol_idx"][tr_s_idx]
    ord_sm = np.argsort(tr_s_m, kind="mergesort")
    m_sorted = tr_s_m[ord_sm]
    s_sorted = tr_s_idx[ord_sm]
    uniq_m, m_starts = np.unique(m_sorted, return_index=True)
    m_ends = np.append(m_starts[1:], len(m_sorted))
    mol_to_specs = {int(m): s_sorted[int(a) : int(b)] for m, a, b in zip(uniq_m, m_starts, m_ends)}

    # Initialize or resume model
    init_snaps_path = args.out_dir / "init_weight_snaps.pt"
    best_score = -1.0
    best_ep = 0
    best_metrics: dict[str, Any] = {}
    if args.resume is not None and args.resume.is_file():
        model, meta = load_checkpoint(args.resume, map_location="cpu")
        global_step = int(meta.get("global_step", 0))
        init_snaps = torch.load(init_snaps_path, map_location="cpu", weights_only=True) if init_snaps_path.is_file() else snapshot_module_weights(model)
        # Preserve prior best selection metric so resuming never overwrites a better best.pt!
        prev_best_p = args.out_dir / "peak_frag_cross_best.pt"
        if prev_best_p.is_file():
            _, prev_bmeta = load_checkpoint(prev_best_p, map_location="cpu")
            pm_m = prev_bmeta.get("metrics") or {}
            if "val_mrr16" in pm_m:
                best_score = float(pm_m["val_mrr16"]) - max(0.0, abs(float(pm_m.get("val_exposure_gap_z", 0.0))) - 0.08) * 0.5
                best_ep = int(prev_bmeta.get("epoch", 0))
                best_metrics = dict(pm_m)
        _log(f"Resumed {args.resume.name} (ep={meta.get('epoch')}, step={global_step}, prev_best={best_score:.5f}@ep{best_ep})")
    else:
        model = PeakFragCross(PeakFragCrossConfig())
        global_step = 0
        init_snaps = snapshot_module_weights(model)
        torch.save(init_snaps, init_snaps_path)
        _log(f"Initialized PeakFragCross ({sum(p.numel() for p in model.parameters()):,} params)")
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, (args.epochs - args.start_epoch + 1) * max(1, args.epoch_slates // args.batch_slates))
    warmup_steps = min(300, max(2, total_steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    history: list[dict[str, Any]] = []
    rng_drop = np.random.default_rng(args.seed + 777)

    for ep in range(args.start_epoch, args.epochs + 1):
        t_ep = time.perf_counter()
        ep_spec, ep_cand, ep_roles, ep_bal = sample_epoch_slates(
            epoch=ep,
            n_slates=args.epoch_slates,
            n_decoys=args.n_decoys,
            mol_df=mol_df,
            ext_df=ext_df,
            spec_npz=spec_npz,
            mol_to_specs=mol_to_specs,
            tr_fk_map=tr_fk_map,
            ext_fk_map=ext_fk_map,
            bank=bank,
            seed=args.seed,
        )
        model.train()
        n_ep = len(ep_spec)
        loss_sum = rank_sum = exp_sum = 0.0
        n_steps = 0

        for a in range(0, n_ep, args.batch_slates):
            b = min(n_ep, a + args.batch_slates)
            if b - a < 2:
                continue
            batch = assemble_slate_batch(
                ep_spec[a:b], ep_cand[a:b], ep_roles[a:b], bank, spec_npz, rng=rng_drop, cond_dropout=True
            )
            B_s = int(batch["n_slates"].item())
            C = int(batch["slate_size"].item())
            roles_t = batch["cand_role"].to(device, non_blocking=True)  # [B_s, C]
            dev_b = {
                k: v.to(device, non_blocking=True)
                for k, v in batch.items()
                if isinstance(v, torch.Tensor) and k not in ("n_slates", "slate_size", "cand_role")
            }

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(dev_b)
                logits = out["score"].float().view(B_s, C)
                targets = torch.argmax((roles_t == 0).long(), dim=1)
                loss_rank = F.cross_entropy(logits, targets)

                # Exposure-neutral negative-gap regularizer (ONLY on training negatives, ZERO eval data!)
                in_m = (roles_t == 1).float()
                ex_m = (roles_t == 2).float()
                has_both = (in_m.sum(dim=1) > 0.5) & (ex_m.sum(dim=1) > 0.5)
                if has_both.any():
                    mu_in = (logits * in_m).sum(dim=1) / in_m.sum(dim=1).clamp(min=1.0)
                    mu_ex = (logits * ex_m).sum(dim=1) / ex_m.sum(dim=1).clamp(min=1.0)
                    loss_exp = ((mu_in - mu_ex)[has_both] ** 2).mean()
                else:
                    loss_exp = logits.new_zeros(())

                loss_reg = 1e-4 * (logits ** 2).mean()
                loss = loss_rank + float(args.lambda_exp) * loss_exp + loss_reg

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1

            loss_sum += float(loss.detach().cpu().item())
            rank_sum += float(loss_rank.detach().cpu().item())
            exp_sum += float(loss_exp.detach().cpu().item())
            n_steps += 1
            if n_steps % 500 == 0:
                _log(f"  [ep {ep:02d} step {n_steps:4d}] loss={loss_sum/n_steps:.4f} rank={rank_sum/n_steps:.4f} exp={exp_sum/n_steps:.5f} lr={sched.get_last_lr()[0]:.2e}")

        val_m = evaluate_val_slates(
            model, val_spec_ids, val_cand_ids, val_cand_roles, bank, spec_npz,
            val_fks=val_fks, device=device, batch_slates=args.batch_slates, use_amp=use_amp,
        )
        ep_s = time.perf_counter() - t_ep
        rec_ep = {
            "epoch": ep,
            "global_step": global_step,
            "train_loss": round(loss_sum / max(n_steps, 1), 5),
            "train_rank_loss": round(rank_sum / max(n_steps, 1), 5),
            "train_exp_loss": round(exp_sum / max(n_steps, 1), 6),
            "epoch_slate_balance": ep_bal,
            "seconds": round(ep_s, 1),
            **val_m,
            "scalars": model.get_health_scalars(),
        }
        history.append(rec_ep)
        _log(
            f"[ep {ep:02d}/{args.epochs:02d}] {ep_s:.1f}s | loss={rec_ep['train_loss']:.4f} | "
            f"val_mrr16={val_m['val_mrr16']:.5f} val_shuf={val_m['val_shuf_mrr16']} | "
            f"val_exp_gap_z={val_m['val_exposure_gap_z']:+.5f} | p3_blind={val_m['p3_blind_max_abs']:.1e} | bal={ep_bal}"
        )

        # Save last + best checkpoint (penalize exposure gap > 0.08 z)
        save_checkpoint(args.out_dir / "peak_frag_cross_last.pt", model, epoch=ep, global_step=global_step, metrics=rec_ep)
        sel_metric = val_m["val_mrr16"] - max(0.0, abs(val_m["val_exposure_gap_z"]) - 0.08) * 0.5
        if sel_metric > best_score:
            best_score = sel_metric
            best_ep = ep
            best_metrics = rec_ep
            save_checkpoint(args.out_dir / "peak_frag_cross_best.pt", model, epoch=ep, global_step=global_step, metrics=rec_ep)

    # Compute & write model_health.py-compliant .record.json on best checkpoint!
    best_model, best_meta = load_checkpoint(args.out_dir / "peak_frag_cross_best.pt", map_location="cpu")
    health_rec = compute_health_record(
        best_model,
        init_snaps,
        extra={
            "checkpoint": "peak_frag_cross_best.pt",
            "best_epoch": best_ep,
            "global_step": int(best_meta["global_step"]),
            "best_metrics": best_metrics,
        },
    )
    rec_path = args.out_dir / "peak_frag_cross_best.record.json"
    rec_path.write_text(json.dumps(health_rec, indent=2) + "\n", encoding="utf-8")
    mh_failures = MH.check_record(health_rec)
    _log(f"model_health.py check on {rec_path.name}: {'PASS' if not mh_failures else 'FAIL ' + str(mh_failures)}")

    summary = {
        "schema_version": "w34a_train_summary/v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(device),
        "use_amp": use_amp,
        "cpu_smoke": bool(args.cpu_smoke),
        "best_epoch": best_ep,
        "best_metrics": best_metrics,
        "model_health_pass": len(mh_failures) == 0,
        "model_health_failures": mh_failures,
        "min_rel_l2": round(float(min(health_rec["rel_l2"].values())), 6),
        "total_seconds": round(time.perf_counter() - t_start, 2),
        "history": history,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
