"""Fast GPU/CPU inference for FLARE on strictly dev folds 0-4 unseen top-100 shortlists (ZERO CASMI!).

Scores one or more FLARE checkpoints (e.g. best.pt and last.pt) in a single pass over unique SMILES
using adduct-weighted spectrum pooling identical to `pipeline/isomer_rank/contrastive.py`.
Also records exact GPU timing (mol/s, spec/s) and a 100-molecule parity sample for local CPU verification.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_THIS = Path(__file__).resolve()
_ROOT = _THIS.parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.flare.data import featurize_smiles_parallel, move_spec_batch  # noqa: E402
from pipeline.flare.graph_data import collate_compact_graphs, move_graph_batch  # noqa: E402
from pipeline.flare.model import FlareMaxSimModel, score_candidates  # noqa: E402
from pipeline.flare.scorer import (  # noqa: E402
    _build_spectrum_conditions,
    _collect_needed_mol_cond_pairs,
    _encode_conditioned_molecules_on_model,
    _score_conditioned_chunk,
)
from pipeline.isomer_rank.featurise import query_batch  # noqa: E402

# Identical to pipeline/isomer_rank/contrastive.py (self-contained for Colab/Kaggle inference)
ADDUCT_WEIGHTS = {
    "[M+H]+": 1.0, "[M-H]-": 1.0, "[M+NH4]+": 0.4, "[M+CH2O2-H]-": 0.3,
    "[M-2H2O+H]+": 0.3, "[M+Na]+": 0.2, "[M+K]+": 0.2, "[M+Cl]-": 0.2,
    "[M-H2O+H]+": 0.2, "[M-H2O-H]-": 0.2,
}
DEFAULT_ADDUCT_WEIGHT = 1.0


def used_spectra(has_peaks: np.ndarray, finite: np.ndarray | None = None) -> np.ndarray:
    has_peaks = np.asarray(has_peaks, bool)
    ok = np.ones(len(has_peaks), bool) if finite is None else np.asarray(finite, bool)
    with_peaks = has_peaks & ok
    return with_peaks if with_peaks.any() else ok


def weighted_mean(sims: np.ndarray, w: np.ndarray, capped: bool = False) -> np.ndarray:
    sims = np.asarray(sims, np.float32)
    w = np.asarray(w, np.float32)
    acc = np.zeros(sims.shape[1], np.float32)
    for j in range(len(w)):
        acc += w[j] * sims[j]
    den = w.sum(dtype=np.float32)
    if capped:
        den = np.maximum(den, np.float32(1.0))
    return (acc / den).astype(np.float32).astype(np.float64)

DEV_DATASETS = frozenset({
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
})


def _assert_dev_only(datasets: set[str]) -> None:
    bad = [d for d in datasets if d not in DEV_DATASETS or "casmi" in d.lower()]
    if bad:
        raise RuntimeError(f"STRICT CASMI LOCK: refusing to infer on non-dev dataset(s): {bad}")


@torch.no_grad()
def run_dev_inference(
    candidates_parquet: Path,
    spectra_parquet: Path,
    checkpoints: dict[str, Path],
    out_dir: Path,
    device_str: str = "auto",
    spec_batch_size: int = 256,
    mol_batch_size: int = 256,
    chunk_smis: int = 32768,
    workers: int = 8,
    parity_molecules: int = 100,
) -> dict:
    t_all = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str)
    )
    if device.type == "cuda":
        # Non-TF32 FP32 during inference for tight GPU-vs-CPU parity!
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    cand_df = pq.read_table(candidates_parquet).to_pandas()
    spec_df = pq.read_table(spectra_parquet).to_pandas()
    _assert_dev_only(set(cand_df["dataset"].unique().tolist()))
    _assert_dev_only(set(spec_df["dataset"].unique().tolist()))

    # Build unique (dataset, molecule_id) index
    cand_df["dm_key"] = cand_df["dataset"].astype(str) + "::" + cand_df["molecule_id"].astype(str)
    spec_df["dm_key"] = spec_df["dataset"].astype(str) + "::" + spec_df["molecule_id"].astype(str)
    uniq_dm = sorted(cand_df["dm_key"].unique().tolist())
    dm_to_id = {k: i for i, k in enumerate(uniq_dm)}
    n_mol = len(uniq_dm)
    row_mol = cand_df["dm_key"].map(dm_to_id).to_numpy(np.int64)

    # Filter spectra to candidate molecules
    spec_df = spec_df[spec_df["dm_key"].isin(dm_to_id)].reset_index(drop=True)
    spec_mol = spec_df["dm_key"].map(dm_to_id).to_numpy(np.int64)
    mzs = [np.asarray(x, dtype=np.float64) for x in spec_df["ms2_mzs"].tolist()]
    its = [np.asarray(x, dtype=np.float64) for x in spec_df["ms2_normalized_intensities"].tolist()]
    precs = spec_df["precursor_mz"].to_numpy(np.float64).tolist()
    adducts = [norm_adduct(a) for a in spec_df["adduct"].tolist()]
    insts = spec_df["instrument_type"].tolist() if "instrument_type" in spec_df.columns else ["timsTOF"] * len(spec_df)
    energies = spec_df["collision_energy_ev"].tolist() if "collision_energy_ev" in spec_df.columns else [None] * len(spec_df)
    has_peaks = np.array([len(m) > 0 for m in mzs], dtype=bool)
    w_all = np.array([float(ADDUCT_WEIGHTS.get(a, DEFAULT_ADDUCT_WEIGHT)) for a in adducts], dtype=np.float32)

    order_s = np.argsort(spec_mol, kind="stable")
    per_s = np.bincount(spec_mol, minlength=n_mol)
    first_s = np.r_[0, np.cumsum(per_s)]
    spec_of = [order_s[first_s[m] : first_s[m + 1]] for m in range(n_mol)]

    # Unique SMILES map
    smis_col = cand_df["smiles"].fillna("").astype(str).tolist()
    uniq_smis = sorted(set(smis_col))
    smi_to_cid = {s: i for i, s in enumerate(uniq_smis)}
    row_cid = np.fromiter((smi_to_cid[s] for s in smis_col), dtype=np.int64, count=len(smis_col))
    n_c = len(uniq_smis)
    n_rows = len(cand_df)
    print(f"[infer_dev] {n_rows:,} rows, {n_mol:,} unseen dev mols, {len(spec_df):,} query spectra, {n_c:,} unique SMILES on {device}", flush=True)

    # Load all checkpoints and encode query spectra once per checkpoint
    models: dict[str, FlareMaxSimModel] = {}
    eff_strips: dict[str, bool] = {}
    spec_encoded: dict[str, dict[str, torch.Tensor]] = {}
    used_masks: dict[str, list[np.ndarray]] = {}
    scores_out: dict[str, dict[str, np.ndarray]] = {}
    simulable_by_tag: dict[str, np.ndarray] = {}
    timing: dict[str, dict[str, float | bool]] = {}

    for tag, ckpt_path in checkpoints.items():
        m, rec = FlareMaxSimModel.load(ckpt_path, device=device)
        m.configure_fast_path(sparse_front_end=True, ff_fourier_bf16=False, use_sdpa=True, compile_dreams=False, compile_graphormer=False)
        models[tag] = m
        eff_strips[tag] = bool(m.strip_stereo)
        itf = str(rec.get("intensity_transform", "linear"))
        t_s0 = time.monotonic()
        parts = []
        with torch.autocast(device_type=device.type, enabled=False):
            for i in range(0, len(mzs), spec_batch_size):
                sl = slice(i, i + spec_batch_size)
                qb = query_batch(mzs[sl], its[sl], precs[sl], adducts[sl], insts[sl], energies[sl], intensity_transform=itf)
                so = m.encode_spectra(move_spec_batch(qb, device))
                parts.append({k: v.cpu() for k, v in so.items()})
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_spec = time.monotonic() - t_s0

        max_p = max(p["peak_tokens"].shape[1] for p in parts)
        d = parts[0]["peak_tokens"].shape[2]
        n_s = len(mzs)
        pt = torch.zeros((n_s, max_p, d), dtype=torch.float32)
        pm = torch.zeros((n_s, max_p), dtype=torch.bool)
        pw = torch.zeros((n_s, max_p), dtype=torch.float32)
        pg = torch.zeros((n_s, d), dtype=torch.float32)
        cur = 0
        for p in parts:
            b, np_c, _ = p["peak_tokens"].shape
            pt[cur : cur + b, :np_c] = p["peak_tokens"]
            pm[cur : cur + b, :np_c] = p["peak_mask"]
            pw[cur : cur + b, :np_c] = p["peak_weights"]
            pg[cur : cur + b] = p["global_vec"]
            cur += b
        finite = (
            torch.isfinite(pg).all(dim=1)
            & torch.isfinite(pt).all(dim=(1, 2))
            & torch.isfinite(pw).all(dim=1)
        ).numpy()
        spec_encoded[tag] = {"p": pt, "pm": pm, "pw": pw, "pg": pg, "alpha": float(m.scorer.alpha.item()), "gamma": float(m.scorer.gamma.item())}
        used_masks[tag] = [used_spectra(has_peaks[sp], finite[sp]) for sp in spec_of]
        scores_out[tag] = {
            "flare_score": np.full(n_rows, np.nan, dtype=np.float32),
            "flare_maxsim": np.full(n_rows, np.nan, dtype=np.float32),
            "flare_p2a": np.full(n_rows, np.nan, dtype=np.float32),
            "flare_a2p": np.full(n_rows, np.nan, dtype=np.float32),
            "flare_global": np.full(n_rows, np.nan, dtype=np.float32),
        }
        simulable_by_tag[tag] = np.zeros(n_rows, dtype=bool)
        timing[tag] = {
            "embed_spectra_s": round(dt_spec, 2),
            "embed_mols_s": 0.0,
            "score_s": 0.0,
            "strip_stereo": eff_strips[tag],
            "condition_molecule": bool(m.is_molecule_conditioned),
            "use_simulated_inst_token": bool(m.use_simulated_inst_token),
        }
        print(
            f"  [{tag}] embedded {n_s:,} spectra in {dt_spec:.2f}s ({n_s/max(dt_spec,1e-6):.0f} spec/s, "
            f"strip_stereo={eff_strips[tag]}, cond_mol={m.is_molecule_conditioned})",
            flush=True,
        )

    any_cond = any(m.is_molecule_conditioned for m in models.values())
    spec_cond_ids, u_adduct, u_inst, u_energy = (
        _build_spectrum_conditions(adducts, insts, energies)
        if any_cond
        else (None, None, None, None)
    )

    # Index candidate rows by unique SMILES id for chunked encoding (partitioned by distinct checkpoint strip_stereo)
    by_cid = np.argsort(row_cid, kind="stable")
    cid_bounds = np.searchsorted(row_cid[by_cid], np.arange(n_c + 1))
    uniq_ss_vals = sorted(set(eff_strips.values()))
    feat_total_s = 0.0

    for c0 in range(0, n_c, chunk_smis):
        c1 = min(c0 + chunk_smis, n_c)
        rows_chunk = by_cid[cid_bounds[c0] : cid_bounds[c1]]
        rows_chunk = rows_chunk[np.argsort(row_mol[rows_chunk], kind="stable")]
        local_cids = row_cid[rows_chunk] - c0

        chunk_by_ss: dict[bool, tuple[list, list[int], np.ndarray, np.ndarray, np.ndarray]] = {}
        for ss_val in uniq_ss_vals:
            t_f0 = time.monotonic()
            g_ss = featurize_smiles_parallel(uniq_smis[c0:c1], processes=workers, canonicalized=False, strip_stereo=ss_val)
            feat_total_s += time.monotonic() - t_f0
            valid_local = [i for i, g in enumerate(g_ss) if g is not None]
            valid_set = set(valid_local)
            valid_sorted = sorted(valid_local, key=lambda i: int(g_ss[i]["num_atoms"]))
            is_ok_row = np.fromiter((int(lc) in valid_set for lc in local_cids), dtype=bool, count=len(local_cids))
            ok_rows = rows_chunk[is_ok_row]
            seg = np.flatnonzero(np.r_[True, row_mol[ok_rows][1:] != row_mol[ok_rows][:-1]]) if len(ok_rows) else np.zeros(0, np.int64)
            chunk_by_ss[ss_val] = (g_ss, valid_sorted, is_ok_row, ok_rows, seg)

        for tag, m in models.items():
            graphs, valid_sorted, is_ok_row, ok_rows, seg = chunk_by_ss[eff_strips[tag]]
            simulable_by_tag[tag][rows_chunk] = is_ok_row
            if len(ok_rows) == 0:
                continue
            d = m.spec_encoder.d_int
            se = spec_encoded[tag]
            alpha, gamma = se["alpha"], se["gamma"]
            out_d = scores_out[tag]

            if m.is_molecule_conditioned:
                assert spec_cond_ids is not None and u_adduct is not None and u_inst is not None and u_energy is not None
                t_m0 = time.monotonic()
                pairs_needed = _collect_needed_mol_cond_pairs(
                    ok_rows, seg, row_mol, row_cid, c0, spec_of, used_masks[tag], spec_cond_ids
                )
                pairs_sorted = sorted(pairs_needed, key=lambda pair: int(graphs[pair[0]]["num_atoms"]))
                enc_cond_map = _encode_conditioned_molecules_on_model(
                    m, device, graphs, pairs_sorted, u_adduct, u_inst, u_energy, mol_batch_size
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                timing[tag]["embed_mols_s"] = float(timing[tag]["embed_mols_s"]) + (time.monotonic() - t_m0)

                t_sc0 = time.monotonic()
                _score_conditioned_chunk(
                    ok_rows, seg, row_mol, row_cid, c0, graphs, enc_cond_map,
                    spec_of, used_masks[tag], spec_cond_ids, w_all,
                    se["p"], se["pm"], se["pw"], se["pg"],
                    d, alpha, gamma, False, device, out_d,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                timing[tag]["score_s"] = float(timing[tag]["score_s"]) + (time.monotonic() - t_sc0)
            else:
                t_m0 = time.monotonic()
                atom_toks: list[torch.Tensor | None] = [None] * (c1 - c0)
                mol_globs = torch.zeros((c1 - c0, d), dtype=torch.float32)
                with torch.autocast(device_type=device.type, enabled=False):
                    for bi in range(0, len(valid_sorted), mol_batch_size):
                        b_loc = valid_sorted[bi : bi + mol_batch_size]
                        gb = move_graph_batch(collate_compact_graphs([graphs[i] for i in b_loc]), device)
                        mo = m.encode_molecules(gb)
                        at_cpu = mo["atom_tokens"].cpu().to(torch.float16)
                        gv_cpu = mo["global_vec"].cpu()
                        for j, loc_i in enumerate(b_loc):
                            na = int(graphs[loc_i]["num_atoms"])
                            atom_toks[loc_i] = at_cpu[j, :na]
                            mol_globs[loc_i] = gv_cpu[j]
                if device.type == "cuda":
                    torch.cuda.synchronize()
                timing[tag]["embed_mols_s"] = float(timing[tag]["embed_mols_s"]) + (time.monotonic() - t_m0)

                t_sc0 = time.monotonic()
                for lo, hi in zip(seg, np.r_[seg[1:], len(ok_rows)]):
                    rr = ok_rows[lo:hi]
                    mi = int(row_mol[rr[0]])
                    sp_idx = spec_of[mi]
                    if not len(sp_idx):
                        continue
                    use = used_masks[tag][mi]
                    if not use.any():
                        continue
                    sp_u = sp_idx[use]
                    w_u = w_all[sp_u]

                    lcs = (row_cid[rr] - c0).tolist()
                    max_na = max(int(graphs[lc]["num_atoms"]) for lc in lcs)
                    k_r = len(lcs)
                    a_t = torch.zeros((k_r, max_na, d), dtype=torch.float32)
                    a_m = torch.zeros((k_r, max_na), dtype=torch.bool)
                    for j, lc in enumerate(lcs):
                        t_a = atom_toks[lc]
                        assert t_a is not None
                        na = t_a.shape[0]
                        a_t[j, :na] = t_a.float()
                        a_m[j, :na] = True
                    a_g = mol_globs[lcs]

                    pm_u = se["pm"][sp_u]
                    col_any = pm_u.any(dim=0)
                    last_p = int(torch.nonzero(col_any, as_tuple=False)[-1].item()) + 1 if col_any.any() else 1
                    res = score_candidates(
                        se["p"][sp_u, :last_p].to(device),
                        pm_u[:, :last_p].to(device),
                        se["pw"][sp_u, :last_p].to(device),
                        se["pg"][sp_u].to(device),
                        a_t.to(device),
                        a_m.to(device),
                        a_g.to(device),
                        alpha=alpha,
                        gamma=gamma,
                    )
                    for out_k, res_k in (
                        ("flare_score", "score"),
                        ("flare_maxsim", "maxsim"),
                        ("flare_p2a", "p2a"),
                        ("flare_a2p", "a2p"),
                        ("flare_global", "global"),
                    ):
                        mat = res[res_k].detach().cpu().numpy().astype(np.float32)  # (n_spec_used, k_r)
                        out_d[out_k][rr] = weighted_mean(mat, w_u, capped=False).astype(np.float32)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                timing[tag]["score_s"] = float(timing[tag]["score_s"]) + (time.monotonic() - t_sc0)
        print(f"  chunk {c1:,}/{n_c:,} SMILES done (elapsed {time.monotonic() - t_all:.1f}s)", flush=True)

    # Save per-checkpoint score parquets + parity sample
    saved_files = {}
    for tag in checkpoints:
        sim_tag = simulable_by_tag[tag]
        df_out = pd.DataFrame({
            "dataset": cand_df["dataset"].astype(str),
            "molecule_id": cand_df["molecule_id"].astype(str),
            "key": cand_df["key"].astype(str),
            "orig_row": cand_df["orig_row"].to_numpy(np.int64),
            "simulable": sim_tag,
            **scores_out[tag],
        })
        p = out_dir / f"dev_unseen_flare_{tag}.parquet"
        pq.write_table(pa.Table.from_pandas(df_out, preserve_index=False), p, compression="zstd")
        saved_files[tag] = str(p)
        timing[tag]["embed_mols_s"] = round(float(timing[tag]["embed_mols_s"]), 2)
        timing[tag]["score_s"] = round(float(timing[tag]["score_s"]), 2)
        timing[tag]["mols_per_s"] = round(n_c / max(float(timing[tag]["embed_mols_s"]), 1e-6), 1)
        print(f"  wrote {p} ({p.stat().st_size / 1e6:.2f} MB), unsimulable={int((~sim_tag).sum()):,}", flush=True)

    # Save compact 100-row parity sample for local CPU strict parity verification
    first_tag = next(iter(checkpoints))
    simulable_row = simulable_by_tag[first_tag]
    env_mask = (cand_df["dataset"] == "enveda_natural_products").to_numpy() & simulable_row
    sample_idx = np.flatnonzero(env_mask)[:parity_molecules] if env_mask.any() else np.flatnonzero(simulable_row)[:parity_molecules]
    parity_df = pd.DataFrame({
        "dataset": cand_df["dataset"].iloc[sample_idx].astype(str).tolist(),
        "molecule_id": cand_df["molecule_id"].iloc[sample_idx].astype(str).tolist(),
        "key": cand_df["key"].iloc[sample_idx].astype(str).tolist(),
        "smiles": cand_df["smiles"].iloc[sample_idx].astype(str).tolist(),
        "orig_row": cand_df["orig_row"].iloc[sample_idx].to_numpy(np.int64),
        "tag": first_tag,
        "flare_score": scores_out[first_tag]["flare_score"][sample_idx],
        "flare_maxsim": scores_out[first_tag]["flare_maxsim"][sample_idx],
        "flare_p2a": scores_out[first_tag]["flare_p2a"][sample_idx],
        "flare_a2p": scores_out[first_tag]["flare_a2p"][sample_idx],
        "flare_global": scores_out[first_tag]["flare_global"][sample_idx],
    })
    pq.write_table(pa.Table.from_pandas(parity_df, preserve_index=False), out_dir / "gpu_parity_sample.parquet")

    summary = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "rows": int(n_rows),
        "molecules": int(n_mol),
        "spectra": int(len(spec_df)),
        "unique_smiles": int(n_c),
        "unsimulable_rows": int((~simulable_row).sum()),
        "featurize_smiles_s": round(feat_total_s, 2),
        "total_s": round(time.monotonic() - t_all, 2),
        "checkpoints": timing,
        "files": saved_files,
    }
    (out_dir / "timing_benchmark.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[infer_dev] DONE in {summary['total_s']}s: {json.dumps(timing)}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="FLARE Dev Folds 0-4 Unseen Top-100 Inference (ZERO CASMI)")
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--spectra", required=True)
    ap.add_argument("--ckpt", action="append", required=True, help="tag=/path/to/ckpt.pt (repeatable)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--spec-batch-size", type=int, default=256)
    ap.add_argument("--mol-batch-size", type=int, default=256)
    ap.add_argument("--chunk-smis", type=int, default=32768)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    ckpts = {}
    for item in args.ckpt:
        tag, sep, p = item.partition("=")
        if not sep:
            raise ValueError(f"--ckpt expects tag=/path/to/ckpt.pt, got {item!r}")
        ckpts[tag.strip()] = Path(p.strip())

    run_dev_inference(
        Path(args.candidates),
        Path(args.spectra),
        ckpts,
        Path(args.out_dir),
        device_str=args.device,
        spec_batch_size=args.spec_batch_size,
        mol_batch_size=args.mol_batch_size,
        chunk_smis=args.chunk_smis,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
