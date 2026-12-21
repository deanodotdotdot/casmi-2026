#!/usr/bin/env python3
"""GPU/CPU evaluation & full leak-free `dev04` + `MetaSci` + `S0-2` + `combiner_v2` audit for Wave 34A (`PeakFragCross`).

Two clean modes:
  1. `--mode score-gpu`: Runs on Colab GPU (or local CPU for smoke/parity):
       - `--scope phase0`: `Enveda 168 + TIMS Bench 17` (`u16`) + `MetaSci 499` strict zero-shot +
         `P3 blind == 0.0` + `P3 stereo == 0.0` + `200`-row GPU-vs-CPU parity + live `Enveda` &
         `MetaSci` rival exposure z-shift (`in_train - unseen`).
       - `--scope full`: ALL `3,370` `dev04` molecules (`u16` + `u3`) + `MetaSci 499` + `P3` + parity.
     Writes candidate-level score parquet (`pfc_mean`, `pfc_lse`, `pfc_max`) & JSON report.
  2. `--mode audit-local`: Runs locally at `0.0 CU` on downloaded `dev04_scores_full.parquet`:
       - Exact standalone MRR@25 (`Enveda 168`, `TIMS Bench 17`, `Public NP`, `GNPS`, `pos`/`neg`/`has_na_k`).
       - Exact `S0-2` Exposure DiD (`SS.exposure_did(..., 'flare_v2', n_boot=2000)`) across ALL 4 dev04 cohorts.
       - Architectural orthogonality (per-mol Spearman all & same-formula vs `GLACIER v2`, `FIORA v2`, `FLARE v2`).
       - Variance-locked (`stdR == 1.0`, `0%` prior shrinkage, `w >= 0`) nested 5-fold OOF blend into
         BOTH `0.501` and `w22b` (testing BOTH discriminative ranker-slot AND forward-slot!).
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
from scipy.stats import spearmanr  # noqa: E402
import torch  # noqa: E402

from pipeline import model_health as MH  # noqa: E402
from pipeline.fiora_g3 import chemistry as FG3  # noqa: E402
from pipeline.results.w34a_peak_frag_cross.fragment_match import (  # noqa: E402
    CSRGraphStore,
    MAX_PEAKS,
    featurize_compact_graph,
    prepare_query_peaks,
)
from pipeline.results.w34a_peak_frag_cross.model_peak_frag_cross import (  # noqa: E402
    PeakFragCross,
    load_checkpoint,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _featurize_chunk(smiles_list: list[str]) -> list[Any]:
    return [featurize_compact_graph(s) for s in smiles_list]


def build_unique_smiles_store(smiles_list: list[str], *, workers: int = 8) -> tuple[dict[str, int], CSRGraphStore]:
    """Featurize unique SMILES once (preserving exact order) into a `CSRGraphStore`."""
    uniq = sorted({str(s) for s in smiles_list if isinstance(s, str) and s.strip()})
    smi_to_id = {s: i for i, s in enumerate(uniq)}
    t0 = time.perf_counter()
    if workers <= 1 or len(uniq) < 256:
        graphs = _featurize_chunk(uniq)
    else:
        csz = max(64, (len(uniq) + workers * 4 - 1) // (workers * 4))
        chunks = [uniq[i : i + csz] for i in range(0, len(uniq), csz)]
        graphs = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for out_c in ex.map(_featurize_chunk, chunks):
                graphs.extend(out_c)
    store = CSRGraphStore(graphs)
    _log(f"Featurized {len(uniq):,} unique SMILES (valid={int(store.valid.sum()):,}) in {time.perf_counter()-t0:.1f}s")
    return smi_to_id, store


def _encode_query_row(r: Any) -> dict[str, Any]:
    mz_a = np.asarray(r.ms2_mzs, dtype=np.float32)
    in_a = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
    qmz, qin, qmk = prepare_query_peaks(mz_a, in_a, max_peaks=MAX_PEAKS)
    aid = FG3.adduct_id(getattr(r, "adduct", None))
    iid = FG3.instrument_id(getattr(r, "instrument_type", None))
    ck, cmin, cev, cmax, ckn = FG3.ce_features(getattr(r, "collision_energy_ev", None))
    pmz = float(getattr(r, "precursor_mz", 0.0) or 0.0)
    return {
        "q_mz": qmz,
        "q_int": qin,
        "q_mask": qmk,
        "adduct_id": int(aid),
        "inst_id": int(iid),
        "ce_kind": int(ck),
        "ce_cont": np.array([cmin / 100.0, cev / 100.0, cmax / 100.0, 1.0 if ckn else 0.0], dtype=np.float32),
        "prec_mz": pmz,
    }


@torch.no_grad()
def score_candidate_table(
    model: PeakFragCross,
    cand_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    *,
    id_col: str,
    smi_to_id: dict[str, int],
    store: CSRGraphStore,
    device: torch.device,
    batch_size: int = 256,
    use_amp: bool = False,
    lse_beta: float = 2.0,
) -> pd.DataFrame:
    """Score every `(candidate, spectrum)` pair and pool across spectra (`mean`, `lse`, `max`)."""
    model.eval()
    # Pre-encode queries per molecule id
    q_by_mid: dict[str, list[dict[str, Any]]] = {}
    for r in queries_df.itertuples():
        mid = str(getattr(r, id_col))
        q_by_mid.setdefault(mid, []).append(_encode_query_row(r))

    n_rows = len(cand_df)
    pfc_mean = np.full(n_rows, np.nan, dtype=np.float32)
    pfc_zmean = np.full(n_rows, np.nan, dtype=np.float32)
    pfc_lse = np.full(n_rows, np.nan, dtype=np.float32)
    pfc_max = np.full(n_rows, np.nan, dtype=np.float32)
    n_spec_scored = np.zeros(n_rows, dtype=np.int16)

    # Flatten (row_idx, smi_id, spec_gid, q_dict) pairs grouped by molecule for cache locality
    pair_row: list[int] = []
    pair_gid: list[int] = []
    pair_sid: list[int] = []
    pair_q: list[dict[str, Any]] = []

    q_sid_by_mid: dict[str, list[int]] = {}
    sid_counter = 0
    for mid, qs in q_by_mid.items():
        sids = list(range(sid_counter, sid_counter + len(qs)))
        q_sid_by_mid[mid] = sids
        sid_counter += len(qs)

    row_mids = cand_df[id_col].astype(str).tolist()
    row_smis = cand_df["smiles"].astype(str).tolist()
    for ri, (mid, smi) in enumerate(zip(row_mids, row_smis)):
        qs = q_by_mid.get(mid)
        sids = q_sid_by_mid.get(mid)
        gid = smi_to_id.get(smi, -1)
        if not qs or not sids or gid < 0 or not store.valid[gid]:
            continue
        for sid, qd in zip(sids, qs):
            pair_row.append(ri)
            pair_gid.append(gid)
            pair_sid.append(sid)
            pair_q.append(qd)

    n_pairs = len(pair_row)
    if n_pairs == 0:
        out_df = pd.DataFrame({
            "pfc_mean": pfc_mean, "pfc_zmean": pfc_zmean, "pfc_lse": pfc_lse, "pfc_max": pfc_max, "n_spec": n_spec_scored,
        })
        return out_df

    pair_scores = np.zeros(n_pairs, dtype=np.float32)
    t0 = time.perf_counter()
    for a in range(0, n_pairs, batch_size):
        b = min(n_pairs, a + batch_size)
        batch = store.collate_indices(pair_gid[a:b])
        qs_b = pair_q[a:b]
        batch["q_mz"] = torch.from_numpy(np.stack([q["q_mz"] for q in qs_b]))
        batch["q_int"] = torch.from_numpy(np.stack([q["q_int"] for q in qs_b]))
        batch["q_mask"] = torch.from_numpy(np.stack([q["q_mask"] for q in qs_b]))
        batch["adduct_id"] = torch.tensor([q["adduct_id"] for q in qs_b], dtype=torch.long)
        batch["inst_id"] = torch.tensor([q["inst_id"] for q in qs_b], dtype=torch.long)
        batch["ce_kind"] = torch.tensor([q["ce_kind"] for q in qs_b], dtype=torch.long)
        batch["ce_cont"] = torch.from_numpy(np.stack([q["ce_cont"] for q in qs_b]))
        batch["prec_mz"] = torch.tensor([q["prec_mz"] for q in qs_b], dtype=torch.float32)

        dev_b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_amp and device.type == "cuda")):
            sc = model(dev_b)["score"].float().cpu().numpy()
        pair_scores[a:b] = sc

    dt = time.perf_counter() - t0
    _log(f"Scored {n_pairs:,} (cand, spec) pairs for {n_rows:,} rows in {dt:.2f}s ({1000*dt/max(n_pairs,1):.3f} ms/pair)")

    # Compute per-spectrum z-scores across candidates of the same spectrum before pooling (calibration-safe!)
    ps_arr = np.asarray(pair_sid, dtype=np.int64)
    pair_z = np.zeros(n_pairs, dtype=np.float32)
    ord_s = np.argsort(ps_arr, kind="mergesort")
    ps_s = ps_arr[ord_s]
    _, s_starts = np.unique(ps_s, return_index=True)
    s_ends = np.append(s_starts[1:], len(ps_s))
    for sa, sb in zip(s_starts.tolist(), s_ends.tolist()):
        idxs = ord_s[sa:sb]
        v = pair_scores[idxs].astype(np.float64)
        sd = float(np.std(v))
        if sd > 1e-8 and len(v) >= 2:
            pair_z[idxs] = ((v - float(np.mean(v))) / sd).astype(np.float32)

    # Pool per candidate row (mean, zmean, LSE, max)
    pr_arr = np.asarray(pair_row, dtype=np.int64)
    ord_r = np.argsort(pr_arr, kind="mergesort")
    pr_s = pr_arr[ord_r]
    sc_s = pair_scores[ord_r]
    z_s = pair_z[ord_r]
    uniq_r, starts = np.unique(pr_s, return_index=True)
    ends = np.append(starts[1:], len(pr_s))
    for ri, a, b in zip(uniq_r.tolist(), starts.tolist(), ends.tolist()):
        vals = sc_s[a:b].astype(np.float64)
        zvals = z_s[a:b].astype(np.float64)
        n_spec_scored[ri] = len(vals)
        pfc_mean[ri] = float(vals.mean())
        pfc_zmean[ri] = float(zvals.mean())
        pfc_max[ri] = float(vals.max())
        mx = float(vals.max())
        pfc_lse[ri] = float(mx + math.log(float(np.mean(np.exp(lse_beta * (vals - mx))))) / lse_beta)

    return pd.DataFrame({
        "pfc_mean": pfc_mean, "pfc_zmean": pfc_zmean, "pfc_lse": pfc_lse, "pfc_max": pfc_max, "n_spec": n_spec_scored,
    })


def compute_mrr25_by_group(df: pd.DataFrame, score_col: str, id_col: str = "molecule_id") -> dict[str, Any]:
    """Cleanup #5: conservative pessimistic tie-safe MRR@25 (exact ties NEVER help the true answer!)."""
    rrs: list[float] = []
    r1s: list[float] = []
    for _mid, grp in df.groupby(id_col, sort=False):
        sc = grp[score_col].to_numpy(dtype=np.float64)
        ans = grp["is_answer"].to_numpy(dtype=bool)
        if not ans.any():
            continue
        sc_clean = np.where(np.isfinite(sc), sc, -1e9)
        ans_sc = float(sc_clean[ans].max())
        # Count every candidate (including ties!) scoring >= ans_sc; subtract extra true copies if >1
        n_ans = int(ans.sum())
        rk = int(np.sum(sc_clean >= ans_sc)) - max(0, n_ans - 1)
        rk = max(1, rk)
        rrs.append(1.0 / rk if rk <= 25 else 0.0)
        r1s.append(1.0 if rk == 1 else 0.0)
    return {
        "n_mols": len(rrs),
        "mrr25": round(float(np.mean(rrs)) if rrs else 0.0, 5),
        "r1": round(float(np.mean(r1s)) if r1s else 0.0, 5),
    }


def compute_raw_rival_exposure_z(
    df: pd.DataFrame,
    score_col: str,
    train_ik14: set[str],
    *,
    control_col: str | None = None,
    id_col: str = "molecule_id",
    key_col: str = "key",
) -> dict[str, Any]:
    """Rival z-score shift (`in_train - unseen`) plus optional paired DiD vs zero-exposure control (e.g. `glacier_v2_bf`)."""
    gaps: list[float] = []
    dids: list[float] = []
    ctrl_gaps: list[float] = []
    n_seen = 0
    for _mid, grp in df.groupby(id_col, sort=False):
        sc = grp[score_col].to_numpy(dtype=np.float64)
        ans = grp["is_answer"].to_numpy(dtype=bool)
        fin = np.isfinite(sc)
        if fin.sum() < 5:
            continue
        sd = float(np.std(sc[fin]))
        if sd <= 1e-9:
            continue
        z = (sc - float(np.mean(sc[fin]))) / sd
        iks = grp[key_col].astype(str).str[:14].to_numpy()
        is_tr = np.array([(k in train_ik14) for k in iks], dtype=bool)
        seen = is_tr & (~ans) & fin
        unseen = (~is_tr) & (~ans) & fin
        if seen.any() and unseen.any():
            n_seen += int(seen.sum())
            g_sig = float(z[seen].mean() - z[unseen].mean())
            gaps.append(g_sig)
            if control_col is not None and control_col in grp.columns:
                cc = grp[control_col].to_numpy(dtype=np.float64)
                cfin = np.isfinite(cc) & fin
                c_seen = is_tr & (~ans) & cfin
                c_un = (~is_tr) & (~ans) & cfin
                if c_seen.any() and c_un.any() and float(np.std(cc[cfin])) > 1e-9:
                    zc = (cc - float(np.mean(cc[cfin]))) / float(np.std(cc[cfin]))
                    g_ctrl = float(zc[c_seen].mean() - zc[c_un].mean())
                    ctrl_gaps.append(g_ctrl)
                    dids.append(g_sig - g_ctrl)
    out = {
        "n_mols_with_both": len(gaps),
        "n_seen_rivals": n_seen,
        "mean_rival_z_shift": round(float(np.mean(gaps)) if gaps else 0.0, 5),
    }
    if control_col is not None:
        out["control_col"] = control_col
        out["control_rival_z_shift"] = round(float(np.mean(ctrl_gaps)) if ctrl_gaps else 0.0, 5)
        out["did_vs_control_z"] = round(float(np.mean(dids)) if dids else 0.0, 5)
    return out


@torch.no_grad()
def run_p3_and_parity_checks(
    model: PeakFragCross,
    cand_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    *,
    device: torch.device,
    use_amp: bool,
    n_check: int = 200,
) -> dict[str, Any]:
    """Run B3-safe exact P3 checks + GPU-vs-CPU parity:
      - `P3 blind == 0.0` verified on BOTH device (GPU/AMP) and CPU FP32.
      - `P3 stereo == 0.0`: asserts bit-identical (`torch.equal`) graph & matcher tensors on
        unstripped chiral SMILES vs stereo-stripped SMILES AND runs exact `== 0.0` forward
        check on deterministic CPU FP32 (immune to CUDA BF16 `scatter_add_` 1-ULP atomic diffs!),
        while also logging `gpu_stereo_max_abs_diff` diagnostically!
    """
    model.eval()
    q_first: dict[str, dict[str, Any]] = {}
    for r in queries_df.itertuples():
        mid = str(r.molecule_id)
        if mid not in q_first:
            q_first[mid] = _encode_query_row(r)

    sub = cand_df[cand_df["molecule_id"].astype(str).isin(q_first)].copy()
    is_chiral = sub["smiles"].astype(str).str.contains(r"[@/\\]", regex=True)
    chiral_rows = sub[is_chiral].head(n_check)
    if len(chiral_rows) < 20:
        chiral_rows = sub.head(n_check)

    smis_raw = chiral_rows["smiles"].astype(str).tolist()
    smis_strip = [FG3.strip_stereo(s) or s for s in smis_raw]
    mids_chk = chiral_rows["molecule_id"].astype(str).tolist()

    g_raw = [featurize_compact_graph(s) for s in smis_raw]
    g_strip = [featurize_compact_graph(s) for s in smis_strip]
    keep = [i for i in range(len(g_raw)) if g_raw[i] is not None and g_strip[i] is not None]
    g_raw = [g_raw[i] for i in keep]
    g_strip = [g_strip[i] for i in keep]
    qs_chk = [q_first[mids_chk[i]] for i in keep]
    B = len(g_raw)

    def _mk_batch(gs_list: list[Any], blank: bool = False) -> dict[str, torch.Tensor]:
        b = CSRGraphStore(gs_list).collate_indices(np.arange(len(gs_list), dtype=np.int64))
        b["q_mz"] = torch.from_numpy(np.stack([q["q_mz"] for q in qs_chk]))
        b["q_int"] = torch.from_numpy(np.stack([q["q_int"] for q in qs_chk]))
        b["q_mask"] = torch.from_numpy(np.stack([q["q_mask"] for q in qs_chk]))
        if blank:
            b["q_mask"] = torch.zeros_like(b["q_mask"])
            b["q_int"] = torch.zeros_like(b["q_int"])
        b["adduct_id"] = torch.tensor([q["adduct_id"] for q in qs_chk], dtype=torch.long)
        b["inst_id"] = torch.tensor([q["inst_id"] for q in qs_chk], dtype=torch.long)
        b["ce_kind"] = torch.tensor([q["ce_kind"] for q in qs_chk], dtype=torch.long)
        b["ce_cont"] = torch.from_numpy(np.stack([q["ce_cont"] for q in qs_chk]))
        b["prec_mz"] = torch.tensor([q["prec_mz"] for q in qs_chk], dtype=torch.float32)
        return b

    b_raw = _mk_batch(g_raw, blank=False)
    b_str = _mk_batch(g_strip, blank=False)
    b_blk = _mk_batch(g_raw, blank=True)

    # CPU FP32 reference model (used for BOTH bit-exact P3 stereo AND GPU-vs-CPU parity!)
    cpu_model = PeakFragCross(model.cfg).eval()
    cpu_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()}, strict=True)

    # B3 Fix: assert bit-identical (`torch.equal`) graph + matcher tensors across raw chiral vs stripped SMILES!
    stereo_graph_bit_exact = all(torch.equal(b_raw[k], b_str[k]) for k in b_raw)
    m_raw = cpu_model.matcher(
        mol_mass=b_raw["mol_mass"], atom_mask=b_raw["atom_mask"], bond_mask=b_raw["bond_mask"],
        frag_type=b_raw["frag_type"], frag_atom_mask=b_raw["frag_atom_mask"],
        frag_cut_b1=b_raw["frag_cut_b1"], frag_cut_b2=b_raw["frag_cut_b2"],
        frag_mass=b_raw["frag_mass"], frag_elem=b_raw["frag_elem"], frag_valid=b_raw["frag_valid"],
        adduct_id=b_raw["adduct_id"], prec_mz=b_raw["prec_mz"],
        q_mz=b_raw["q_mz"], q_int=b_raw["q_int"], q_mask=b_raw["q_mask"],
    )
    m_str = cpu_model.matcher(
        mol_mass=b_str["mol_mass"], atom_mask=b_str["atom_mask"], bond_mask=b_str["bond_mask"],
        frag_type=b_str["frag_type"], frag_atom_mask=b_str["frag_atom_mask"],
        frag_cut_b1=b_str["frag_cut_b1"], frag_cut_b2=b_str["frag_cut_b2"],
        frag_mass=b_str["frag_mass"], frag_elem=b_str["frag_elem"], frag_valid=b_str["frag_valid"],
        adduct_id=b_str["adduct_id"], prec_mz=b_str["prec_mz"],
        q_mz=b_str["q_mz"], q_int=b_str["q_int"], q_mask=b_str["q_mask"],
    )
    stereo_matcher_bit_exact = all(torch.equal(m_raw[k], m_str[k]) for k in m_raw)

    # Deterministic CPU FP32 stereo check + blank check
    sc_raw_cpu = cpu_model(b_raw)["score"].float().numpy()
    sc_str_cpu = cpu_model(b_str)["score"].float().numpy()
    sc_blk_cpu = cpu_model(b_blk)["score"].float().numpy()
    p3_stereo_cpu_max = float(np.max(np.abs(sc_raw_cpu - sc_str_cpu))) if B else 0.0
    p3_blind_cpu_max = float(np.max(np.abs(sc_blk_cpu))) if B else 0.0

    # Device (GPU/AMP or CPU) inference
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_amp and device.type == "cuda")):
        sc_raw_dev = model({k: v.to(device) for k, v in b_raw.items()})["score"].float().cpu().numpy()
        sc_str_dev = model({k: v.to(device) for k, v in b_str.items()})["score"].float().cpu().numpy()
        sc_blk_dev = model({k: v.to(device) for k, v in b_blk.items()})["score"].float().cpu().numpy()

    p3_blind_dev_max = float(np.max(np.abs(sc_blk_dev))) if B else 0.0
    p3_blind_max = max(p3_blind_dev_max, p3_blind_cpu_max)
    gpu_stereo_diag = float(np.max(np.abs(sc_raw_dev - sc_str_dev))) if B else 0.0

    diff = np.abs(sc_raw_dev - sc_raw_cpu)
    r_val = float(np.corrcoef(sc_raw_dev, sc_raw_cpu)[0, 1]) if (B > 2 and np.std(sc_raw_cpu) > 1e-9) else 1.0
    mean_abs = float(diff.mean()) if B else 0.0
    max_abs = float(diff.max()) if B else 0.0
    parity_pass = bool(r_val >= 0.999 and mean_abs <= 0.05)

    p3_stereo_pass = bool(stereo_graph_bit_exact and stereo_matcher_bit_exact and (p3_stereo_cpu_max == 0.0))
    return {
        "n_checked": B,
        "p3_blind_max_abs": p3_blind_max,
        "p3_blind_pass": bool(p3_blind_max == 0.0),
        "p3_stereo_graph_bit_exact": stereo_graph_bit_exact,
        "p3_stereo_matcher_bit_exact": stereo_matcher_bit_exact,
        "p3_stereo_max_abs_diff": p3_stereo_cpu_max,
        "p3_stereo_gpu_diag_max_abs_diff": round(gpu_stereo_diag, 7),
        "p3_stereo_pass": p3_stereo_pass,
        "p3_pass": bool((p3_blind_max == 0.0) and p3_stereo_pass),
        "gpu_cpu_parity": {
            "n_rows": B,
            "pearson_r": round(r_val, 6),
            "mean_abs_diff": round(mean_abs, 6),
            "max_abs_diff": round(max_abs, 6),
            "use_amp_bf16": bool(use_amp and device.type == "cuda"),
            "passed": parity_pass,
        },
        "parity_pass": parity_pass,
    }


def run_score_gpu(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_amp = bool(args.use_amp and device.type == "cuda")
    model, ckpt_meta = load_checkpoint(args.ckpt, map_location=device)
    model.to(device).eval()

    dev_dir = args.dev04_dir
    pack_dir = args.pack_dir
    args.out_dir.mkdir(parents=True, exist_ok=True)

    mols = pd.read_parquet(dev_dir / "molecules.parquet")
    cand = pd.read_parquet(dev_dir / "candidates.parquet")
    q16 = pd.read_parquet(dev_dir / "queries_up_to_16_spectra.parquet")

    if args.scope == "phase0":
        keep_ds = {"enveda_natural_products", "timsbench_plant_standards"}
        mols = mols[mols["dataset"].isin(keep_ds)].reset_index(drop=True)
        keep_mids = set(mols["molecule_id"].astype(str))
        cand = cand[cand["molecule_id"].astype(str).isin(keep_mids)].reset_index(drop=True)
        q16 = q16[q16["molecule_id"].astype(str).isin(keep_mids)].reset_index(drop=True)
    elif args.scope == "smoke":
        keep_mids = set(mols[mols["dataset"] == "enveda_natural_products"]["molecule_id"].astype(str).head(6))
        mols = mols[mols["molecule_id"].astype(str).isin(keep_mids)].reset_index(drop=True)
        cand = cand[cand["molecule_id"].astype(str).isin(keep_mids)].reset_index(drop=True)
        q16 = q16[q16["molecule_id"].astype(str).isin(keep_mids)].reset_index(drop=True)

    # Build unique SMILES store once for dev04 candidates
    smi_to_id, store = build_unique_smiles_store(cand["smiles"].astype(str).tolist(), workers=args.workers)
    sc_u16 = score_candidate_table(
        model, cand, q16, id_col="molecule_id", smi_to_id=smi_to_id, store=store,
        device=device, batch_size=args.batch_size, use_amp=use_amp,
    )
    out_cand = cand[["dataset", "molecule_id", "key", "orig_row", "is_answer"]].copy()
    for col in ("pfc_mean", "pfc_zmean", "pfc_lse", "pfc_max", "n_spec"):
        out_cand[f"u16_{col}"] = sc_u16[col].to_numpy()

    if args.scope == "full" and (dev_dir / "queries_up_to_3_spectra.parquet").is_file():
        q3 = pd.read_parquet(dev_dir / "queries_up_to_3_spectra.parquet")
        sc_u3 = score_candidate_table(
            model, cand, q3, id_col="molecule_id", smi_to_id=smi_to_id, store=store,
            device=device, batch_size=args.batch_size, use_amp=use_amp,
        )
        for col in ("pfc_mean", "pfc_zmean", "pfc_lse", "pfc_max", "n_spec"):
            out_cand[f"u3_{col}"] = sc_u3[col].to_numpy()

    scores_pq = args.out_dir / f"dev04_scores_{args.scope}.parquet"
    out_cand.to_parquet(scores_pq, index=False)

    # Standalone MRR@25 by dataset + Spearman vs glacier_v2_bf
    by_ds: dict[str, Any] = {}
    for ds_name, grp in out_cand.groupby("dataset", sort=True):
        by_ds[str(ds_name)] = {
            "u16_zmean": compute_mrr25_by_group(grp, "u16_pfc_zmean"),
            "u16_mean": compute_mrr25_by_group(grp, "u16_pfc_mean"),
            "u16_lse": compute_mrr25_by_group(grp, "u16_pfc_lse"),
            "u16_max": compute_mrr25_by_group(grp, "u16_pfc_max"),
        }

    # Spearman vs glacier_v2_bf & paired DiD exposure check vs glacier_v2_bf on Enveda!
    sp_ev: list[float] = []
    ev_with_g2 = out_cand[out_cand["dataset"] == "enveda_natural_products"].copy()
    if "glacier_v2_bf" in cand.columns:
        ev_with_g2["glacier_v2_bf"] = cand.loc[cand["dataset"] == "enveda_natural_products", "glacier_v2_bf"].to_numpy()
        for _mid, grp in ev_with_g2.groupby("molecule_id", sort=False):
            a = grp["u16_pfc_zmean"].to_numpy(dtype=np.float64)
            b = grp["glacier_v2_bf"].to_numpy(dtype=np.float64)
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() >= 5 and np.std(a[ok]) > 1e-9 and np.std(b[ok]) > 1e-9:
                r = spearmanr(a[ok], b[ok]).statistic
                if np.isfinite(r):
                    sp_ev.append(float(r))

    # Rival exposure check against train IK14s (BOTH stored & recomputed smiles_ik14; paired DiD vs zero-exposure glacier_v2_bf!)
    train_ik14: set[str] = set()
    if pack_dir is not None and (pack_dir / "molecules.parquet").is_file():
        pm_cols = pq.read_schema(pack_dir / "molecules.parquet").names
        want_cols = [c for c in ("ik14", "smiles_ik14", "is_val") if c in pm_cols]
        pm = pq.read_table(pack_dir / "molecules.parquet", columns=want_cols).to_pandas()
        tr_pm = pm.loc[~pm["is_val"].astype(bool)]
        train_ik14 = set(tr_pm["ik14"].astype(str).str[:14].tolist())
        if "smiles_ik14" in tr_pm.columns:
            train_ik14 |= set(tr_pm["smiles_ik14"].astype(str).str[:14].tolist())
    enveda_exp = compute_raw_rival_exposure_z(
        ev_with_g2, "u16_pfc_zmean", train_ik14,
        control_col="glacier_v2_bf" if "glacier_v2_bf" in ev_with_g2.columns else None,
    ) if train_ik14 else {}

    # MetaSci 100%-unseen zero-shot evaluation
    metasci_rep: dict[str, Any] = {}
    if pack_dir is not None and (pack_dir / "metasci_zs_candidates.parquet").is_file() and args.scope != "smoke":
        ms_c = pd.read_parquet(pack_dir / "metasci_zs_candidates.parquet")
        ms_q = pd.read_parquet(pack_dir / "metasci_zs_spectra.parquet")
        ms_s2i, ms_st = build_unique_smiles_store(ms_c["smiles"].astype(str).tolist(), workers=args.workers)
        ms_sc = score_candidate_table(
            model, ms_c, ms_q, id_col="ik14", smi_to_id=ms_s2i, store=ms_st,
            device=device, batch_size=args.batch_size, use_amp=use_amp,
        )
        ms_c["pfc_zmean"] = ms_sc["pfc_zmean"].to_numpy()
        ms_c["pfc_lse"] = ms_sc["pfc_lse"].to_numpy()
        ms_c["pfc_mean"] = ms_sc["pfc_mean"].to_numpy()
        metasci_rep = {
            "u16_zmean": compute_mrr25_by_group(ms_c, "pfc_zmean", id_col="ik14"),
            "u16_mean": compute_mrr25_by_group(ms_c, "pfc_mean", id_col="ik14"),
            "u16_lse": compute_mrr25_by_group(ms_c, "pfc_lse", id_col="ik14"),
            "raw_rival_exposure_z": compute_raw_rival_exposure_z(
                ms_c, "pfc_zmean", train_ik14, id_col="ik14", key_col="cand_ik14"
            ) if train_ik14 else {},
        }
        ms_c.to_parquet(args.out_dir / f"metasci_scores_{args.scope}.parquet", index=False)

    # P3 blind, P3 stereo, and GPU-vs-CPU parity
    p3_par = run_p3_and_parity_checks(model, cand, q16, device=device, use_amp=use_amp, n_check=min(200, len(cand)))

    # Model health record check — FAIL-CLOSED if companion .record.json is missing! (Cleanup #3)
    rec_p = args.ckpt.with_suffix(".record.json")
    health_ok = False
    health_failures: list[str] = []
    if rec_p.is_file():
        health_failures = MH.check_record(json.loads(rec_p.read_text(encoding="utf-8")))
        health_ok = len(health_failures) == 0
    else:
        health_failures = [f"Missing required model health record: {rec_p}"]

    # B2 Mandatory Same-Precursor Shuffled-Spectrum Control (prefer ckpt's own ckpt_meta['metrics'], fail-closed if missing!)
    shuf_mrr: float | None = None
    ckpt_m = ckpt_meta.get("metrics") or {}
    if ckpt_m.get("val_shuf_mrr16") is not None:
        shuf_mrr = float(ckpt_m["val_shuf_mrr16"])
    else:
        ts_p = args.ckpt.parent / "train_summary.json"
        if ts_p.is_file():
            ts_d = json.loads(ts_p.read_text(encoding="utf-8"))
            bm = ts_d.get("best_metrics") or {}
            if bm.get("val_shuf_mrr16") is not None:
                shuf_mrr = float(bm["val_shuf_mrr16"])
    shuf_pass = bool(shuf_mrr is not None and math.isfinite(shuf_mrr) and shuf_mrr <= args.phase0_max_shuf_mrr)

    # Single pre-registered primary Phase-0 metric: u16_zmean + paired DiD vs GLACIER v2 + shuffled-spectrum control!
    ev_mrr = by_ds.get("enveda_natural_products", {}).get("u16_zmean", {}).get("mrr25", 0.0)
    ev_did_z = float(enveda_exp.get("did_vs_control_z", enveda_exp.get("mean_rival_z_shift", float("inf")))) if enveda_exp else float("inf")
    phase0_gate_pass = bool(
        (ev_mrr >= args.phase0_min_enveda_mrr)
        and (ev_did_z <= args.phase0_max_rival_z)
        and shuf_pass
        and bool(p3_par["p3_pass"])
        and bool(p3_par["parity_pass"])
        and (health_ok is True)
    )

    rep = {
        "schema_version": "w34a_gpu_eval_report/v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": args.scope,
        "checkpoint": str(args.ckpt.name),
        "epoch": ckpt_meta.get("epoch"),
        "global_step": ckpt_meta.get("global_step"),
        "device": str(device),
        "use_amp_bf16": use_amp,
        "casmi_files_read": 0,
        "scores_parquet": str(scores_pq),
        "by_dataset": by_ds,
        "enveda_median_spearman_vs_glacier_v2": round(float(np.median(sp_ev)), 4) if sp_ev else None,
        "enveda_rival_exposure_vs_glacier_v2": enveda_exp,
        "metasci_zs": metasci_rep,
        **p3_par,
        "model_health_pass": health_ok,
        "model_health_failures": health_failures,
        "shuffled_spectrum_control": {
            "val_shuf_mrr16": shuf_mrr,
            "chance_mrr16_ref": 0.2113,
            "max_allowed": args.phase0_max_shuf_mrr,
            "passed": shuf_pass,
        },
        "phase0_gate": {
            "primary_metric": "u16_zmean",
            "min_enveda_mrr25": args.phase0_min_enveda_mrr,
            "max_did_vs_glacier_v2_z": args.phase0_max_rival_z,
            "max_val_shuf_mrr16": args.phase0_max_shuf_mrr,
            "enveda_u16_zmean_mrr25": ev_mrr,
            "enveda_did_vs_glacier_v2_z": ev_did_z,
            "val_shuf_mrr16": shuf_mrr,
            "model_health_pass": health_ok,
            "passed": phase0_gate_pass,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    rep_p = args.out_dir / f"eval_{args.scope}_report.json"
    rep_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    _log(
        f"Eval ({args.scope}) DONE in {rep['elapsed_seconds']}s | Enveda u16_zmean={ev_mrr:.5f} "
        f"| Ev_DiD_vs_G2={ev_did_z:+.4f} | Shuf_MRR16={shuf_mrr} | P3={p3_par['p3_pass']} "
        f"| Parity={p3_par['parity_pass']} | Health={health_ok} | Phase0_Gate={'PASS' if phase0_gate_pass else 'FAIL'}"
    )
    return 0


def run_audit_local(args: argparse.Namespace) -> int:
    """Full 0.0-CU local `dev04` audit reusing `w28a`'s verified `S0-2`, `0.501`, and `w22b` stack replay."""
    from pipeline.results.w28a_massformer_bidir_np import eval_w28a_stage1 as W28E

    t0 = time.perf_counter()
    ctx = W28E.load_stack_context(
        up16_pack_dir=args.up16_pack,
        up16_scored_dir=args.up16_scored,
        w18b_scores_pq=args.w18b_scores,
    )
    sl_full = ctx["sl_full"]
    mols = ctx["mols"]
    n_mol = ctx["n_mol"]
    s_mol = ctx["s_mol"]
    slices = ctx["slices"]
    fiora_u16 = ctx["w18b_cols"].get("fiora_hybrid", ctx["w18b_cols"][next(iter(ctx["w18b_cols"]))])

    aligned = ctx["align_parquet"](args.scores_parquet, "u16_pfc_")
    sig_zmean = aligned["u16_pfc_zmean"]
    sig_lse = aligned["u16_pfc_lse"]
    sig_mean = aligned["u16_pfc_mean"]
    cov_pct = float(np.isfinite(sig_zmean).mean() * 100.0)
    _log(f"Aligned PeakFragCross scores to dev04 sl_full ({len(sl_full):,} rows): coverage={cov_pct:.2f}%")

    # 1. Exact S0-2 Exposure DiD vs FLARE v2 across ALL 4 leak-free dev04 cohorts
    s0_2 = W28E.compute_exposure_did(sl_full, mols, sig_zmean, ctx["f2_v"], args.pack_dir / "molecules.parquet")

    # 2. Orthogonality vs GLACIER v2, FIORA v2, and FLARE v2
    orth = {
        "vs_glacier_v2": W28E.compute_spearman_orthogonality(sl_full, sig_zmean, ctx["g2_bf"], slices),
        "vs_fiora_v2": W28E.compute_spearman_orthogonality(sl_full, sig_zmean, fiora_u16, slices),
        "vs_flare_v2": W28E.compute_spearman_orthogonality(sl_full, sig_zmean, ctx["f2_v"], slices),
    }

    # 3. Standalone MRR@25 across all dev04 slices
    rr_zm, _ = W28E.compute_standalone_mrr(sl_full, sig_zmean, n_mol)
    rr_lse, _ = W28E.compute_standalone_mrr(sl_full, sig_lse, n_mol)
    rr_mean, _ = W28E.compute_standalone_mrr(sl_full, sig_mean, n_mol)
    standalone = {
        "pfc_u16_zmean": {sl: round(float(rr_zm[m].mean()), 5) for sl, m in slices.items()},
        "pfc_u16_mean": {sl: round(float(rr_mean[m].mean()), 5) for sl, m in slices.items()},
        "pfc_u16_lse": {sl: round(float(rr_lse[m].mean()), 5) for sl, m in slices.items()},
    }

    # 4. Exact 0.501 + w22b baseline (`w_pfc = 0.0`) & variance-locked (`stdR == 1.0`, `0%` prior shrinkage) sweeps
    sp_base_0501, _ = ctx["build_sp_forward"](fiora_u16, None, w_fiora=0.14, w_mf=0.0)
    base_stacks = ctx["eval_sp_stacks"](sp_base_0501)

    def _summarize_vs_base(cand_stacks: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
        out_s: dict[str, Any] = {}
        for st_name in ("stack_0501", "stack_w22b"):
            out_s[st_name] = {}
            for mode in ("noref", "twins", "nolib"):
                out_s[st_name][mode] = {
                    sl: W28E.paired_ci(cand_stacks[st_name][mode], base_stacks[st_name][mode], m, n_boot=2000)
                    for sl, m in slices.items()
                    if sl in ("enveda_168", "timsbench_17", "public_np", "gnps_timstof", "dev04_all")
                }
        return out_s

    # (A) Post-AnaCross variance-locked additive sweep (`stdR == 1.0`, natural slot for discriminative scorer!)
    sweep_post: dict[str, Any] = {}
    for w_pfc in (0.02, 0.04, 0.08, 0.12, 0.16):
        sp_blend, bstats = W28E.blend_three_forward_into_glacier_slot(
            sp_base_0501, sig_zmean, None, s_mol, n_mol, w_fiora=w_pfc, w_mf=0.0, fill_na_k=False
        )
        sweep_post[f"w_{w_pfc:.2f}"] = {"blend_stats": bstats, "vs_base": _summarize_vs_base(ctx["eval_sp_stacks"](sp_blend))}

    # (B) Forward-slot sweep alongside GLACIER v2 + FIORA v2
    sweep_fwd: dict[str, Any] = {}
    for w_pfc in (0.04, 0.08, 0.12, 0.16):
        sp_fwd, bstats = ctx["build_sp_forward"](fiora_u16, sig_zmean, w_fiora=0.14, w_mf=w_pfc)
        sweep_fwd[f"w_{w_pfc:.2f}"] = {"blend_stats": bstats, "vs_base": _summarize_vs_base(ctx["eval_sp_stacks"](sp_fwd))}

    rep = {
        "schema_version": "w34a_full_local_audit/v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "casmi_files_read": 0,
        "coverage_pct": round(cov_pct, 3),
        "standalone_mrr25": standalone,
        "orthogonality": orth,
        "exposure_did_s0_2": s0_2,
        "post_anacross_sweep": sweep_post,
        "forward_slot_sweep": sweep_fwd,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    out_p = args.out_dir / "eval_full_local_audit.json"
    out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote full local audit -> {out_p} in {rep['elapsed_seconds']}s")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate Wave 34A PeakFragCross.")
    ap.add_argument("--mode", choices=("score-gpu", "audit-local"), required=True)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--dev04-dir", type=Path, default=None)
    ap.add_argument("--pack-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--scope", choices=("smoke", "phase0", "full"), default="phase0")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--use-amp", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--phase0-min-enveda-mrr", type=float, default=0.25)
    ap.add_argument("--phase0-max-rival-z", type=float, default=0.08)
    ap.add_argument("--phase0-max-shuf-mrr", type=float, default=0.30)
    # audit-local paths
    ap.add_argument("--scores-parquet", type=Path, default=None)
    ap.add_argument("--up16-pack", type=Path, default=Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_pack"))
    ap.add_argument("--up16-scored", type=Path, default=Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_scored"))
    ap.add_argument("--w18b-scores", type=Path, default=Path("/home/dean/mass-spec-w18b-c2a-fiora-ik14-v2/build/w18b_c2a_fiora_ik14_v2/colab_out/full/dev04_scores_full_best.parquet"))
    args = ap.parse_args(argv)

    if args.mode == "score-gpu":
        if args.ckpt is None or args.dev04_dir is None:
            raise ValueError("--ckpt and --dev04-dir are required for --mode score-gpu")
        return run_score_gpu(args)
    if args.scores_parquet is None or args.pack_dir is None:
        raise ValueError("--scores-parquet and --pack-dir are required for --mode audit-local")
    return run_audit_local(args)


if __name__ == "__main__":
    raise SystemExit(main())
