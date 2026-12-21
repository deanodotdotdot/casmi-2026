"""Fast GPU/CPU inference for FLARE v2 on strictly dev folds 0-4 unseen top-100 shortlists (ZERO CASMI!).

Scores one or more FLARE v2 checkpoints (e.g. best_ema.pt, best.pt, last.pt, ema.pt) in a single
pass over unique SMILES, pooling per-spectrum scores under ALL THREE adduct-weight presets
(`legacy`, `formate_equal`, `multi_adduct`) in one pass so dev evaluation can compare them cleanly!
Runs strict FP32 (`allow_tf32=False`, `autocast(enabled=False)`) for tight GPU-vs-CPU parity (< 1e-4),
pre-filters SMILES with `check_simulable_smiles` + CPU graph validation, and exports a 100-molecule
parity sample (`gpu_parity_sample.parquet`) plus exact GPU timing (`timing_benchmark.json`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

_THIS = Path(__file__).resolve()
for _cand in (_THIS.parents[4] if len(_THIS.parents) >= 5 else None, _THIS.parents[1] if len(_THIS.parents) >= 2 else None, Path("/content/work")):
    if _cand is not None and (_cand / "pipeline").is_dir():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.flare.data import featurize_smiles_parallel, move_spec_batch  # noqa: E402
from pipeline.flare.graph_data import (  # noqa: E402
    collate_compact_graphs,
    move_graph_batch,
    validate_compact_graph_batch,
)
from pipeline.flare.model import FlareMaxSimModel, score_candidates  # noqa: E402
from pipeline.isomer_rank import contrastive  # noqa: E402
from pipeline.isomer_rank.featurise import query_batch  # noqa: E402

DEV_DATASETS = frozenset({
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
})
PRESET_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("legacy", "legacy"),
    ("formate_equal", "fe"),
    ("multi_adduct", "ma"),
)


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
    *,
    device_str: str = "auto",
    spec_batch_size: int = 256,
    mol_batch_size: int = 256,
    chunk_smis: int = 32768,
    workers: int = 8,
    parity_molecules: int = 100,
    parity_tag: str | None = None,
    primary_adduct_weights: str = "formate_equal",
) -> dict[str, Any]:
    t_all = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    contrastive.resolve_adduct_weights(primary_adduct_weights)
    if not checkpoints:
        raise ValueError("checkpoints must be non-empty")
    if parity_tag is not None and parity_tag not in checkpoints:
        raise ValueError(f"--parity-tag {parity_tag!r} not in checkpoints {list(checkpoints.keys())}")

    device = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str)
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    cand_df = pq.read_table(candidates_parquet).to_pandas()
    spec_df = pq.read_table(spectra_parquet).to_pandas()
    _assert_dev_only(set(cand_df["dataset"].unique().tolist()))
    _assert_dev_only(set(spec_df["dataset"].unique().tolist()))

    cand_df["dm_key"] = cand_df["dataset"].astype(str) + "::" + cand_df["molecule_id"].astype(str)
    spec_df["dm_key"] = spec_df["dataset"].astype(str) + "::" + spec_df["molecule_id"].astype(str)
    uniq_dm = sorted(cand_df["dm_key"].unique().tolist())
    dm_to_id = {k: i for i, k in enumerate(uniq_dm)}
    n_mol = len(uniq_dm)
    row_mol = cand_df["dm_key"].map(dm_to_id).to_numpy(np.int64)

    spec_df = spec_df[spec_df["dm_key"].isin(dm_to_id)].reset_index(drop=True)
    spec_mol = spec_df["dm_key"].map(dm_to_id).to_numpy(np.int64)
    mzs = [np.asarray(x, dtype=np.float64) for x in spec_df["ms2_mzs"].tolist()]
    its = [np.asarray(x, dtype=np.float64) for x in spec_df["ms2_normalized_intensities"].tolist()]
    precs = spec_df["precursor_mz"].to_numpy(np.float64).tolist()
    adducts = [norm_adduct(a) for a in spec_df["adduct"].tolist()]
    insts = spec_df["instrument_type"].tolist() if "instrument_type" in spec_df.columns else ["timsTOF"] * len(spec_df)
    energies = spec_df["collision_energy_ev"].tolist() if "collision_energy_ev" in spec_df.columns else [None] * len(spec_df)
    has_peaks = np.array([len(m) > 0 for m in mzs], dtype=bool)
    w_by_preset = {pname: contrastive.adduct_weights(adducts, pname) for pname, _ in PRESET_SUFFIXES}

    order_s = np.argsort(spec_mol, kind="stable")
    per_s = np.bincount(spec_mol, minlength=n_mol)
    first_s = np.r_[0, np.cumsum(per_s)]
    spec_of = [order_s[first_s[m] : first_s[m + 1]] for m in range(n_mol)]

    smis_col = cand_df["smiles"].fillna("").astype(str).tolist()
    uniq_smis = sorted(set(smis_col))
    smi_to_cid = {s: i for i, s in enumerate(uniq_smis)}
    row_cid = np.fromiter((smi_to_cid[s] for s in smis_col), dtype=np.int64, count=len(smis_col))
    n_c = len(uniq_smis)
    n_rows = len(cand_df)
    print(
        f"[infer_flare_v2] {n_rows:,} rows, {n_mol:,} unseen dev mols, {len(spec_df):,} spectra, "
        f"{n_c:,} unique SMILES on {device}",
        flush=True,
    )

    models: dict[str, FlareMaxSimModel] = {}
    spec_encoded: dict[str, dict[str, Any]] = {}
    used_masks: dict[str, list[np.ndarray]] = {}
    scores_out: dict[str, dict[str, np.ndarray]] = {}
    timing: dict[str, dict[str, float]] = {}

    for tag, ckpt_path in checkpoints.items():
        m, rec = FlareMaxSimModel.load(ckpt_path, device=device)
        m.configure_fast_path(
            sparse_front_end=True, ff_fourier_bf16=False, use_sdpa=True,
            compile_dreams=False, compile_graphormer=False,
        )
        models[tag] = m
        itf = str(rec.get("intensity_transform", "linear"))
        t_s0 = time.monotonic()
        parts: list[dict[str, torch.Tensor]] = []
        with torch.autocast(device_type=device.type, enabled=False):
            for i in range(0, len(mzs), spec_batch_size):
                sl = slice(i, i + spec_batch_size)
                qb = query_batch(mzs[sl], its[sl], precs[sl], adducts[sl], insts[sl], energies[sl], intensity_transform=itf)
                so = m.encode_spectra(move_spec_batch(qb, device))
                parts.append({k: v.detach().cpu() for k, v in so.items()})
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_spec = time.monotonic() - t_s0

        max_p = max(int(p["peak_tokens"].shape[1]) for p in parts)
        d = int(parts[0]["peak_tokens"].shape[2])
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
        spec_encoded[tag] = {
            "p": pt, "pm": pm, "pw": pw, "pg": pg,
            "alpha": float(m.scorer.alpha.item()),
            "gamma": float(m.scorer.gamma.item()),
        }
        used_masks[tag] = [contrastive.used_spectra(has_peaks[sp], finite[sp]) for sp in spec_of]
        col_dict: dict[str, np.ndarray] = {
            "flare_score": np.full(n_rows, np.nan, dtype=np.float32),
            "flare_maxsim": np.full(n_rows, np.nan, dtype=np.float32),
            "flare_p2a": np.full(n_rows, np.nan, dtype=np.float32),
            "flare_a2p": np.full(n_rows, np.nan, dtype=np.float32),
            "flare_global": np.full(n_rows, np.nan, dtype=np.float32),
        }
        for _, suf in PRESET_SUFFIXES:
            col_dict[f"flare_score_{suf}"] = np.full(n_rows, np.nan, dtype=np.float32)
            col_dict[f"flare_maxsim_{suf}"] = np.full(n_rows, np.nan, dtype=np.float32)
        scores_out[tag] = col_dict
        timing[tag] = {"embed_spectra_s": round(dt_spec, 2), "embed_mols_s": 0.0, "score_s": 0.0}
        print(f"  [{tag}] embedded {n_s:,} spectra in {dt_spec:.2f}s ({n_s / max(dt_spec, 1e-6):.0f} spec/s)", flush=True)

    by_cid = np.argsort(row_cid, kind="stable")
    cid_bounds = np.searchsorted(row_cid[by_cid], np.arange(n_c + 1))
    simulable_row = np.zeros(n_rows, dtype=bool)
    feat_total_s = 0.0

    for c0 in range(0, n_c, chunk_smis):
        c1 = min(c0 + chunk_smis, n_c)
        t_f0 = time.monotonic()
        graphs = featurize_smiles_parallel(uniq_smis[c0:c1], processes=workers, canonicalized=False)
        feat_total_s += time.monotonic() - t_f0

        valid_local = [i for i, g in enumerate(graphs) if g is not None]
        valid_set = set(valid_local)
        valid_sorted = sorted(valid_local, key=lambda i: int(graphs[i]["num_atoms"]))

        rows_chunk = by_cid[cid_bounds[c0] : cid_bounds[c1]]
        rows_chunk = rows_chunk[np.argsort(row_mol[rows_chunk], kind="stable")]
        local_cids = row_cid[rows_chunk] - c0
        is_ok_row = np.fromiter((int(lc) in valid_set for lc in local_cids), dtype=bool, count=len(local_cids))
        simulable_row[rows_chunk] = is_ok_row
        ok_rows = rows_chunk[is_ok_row]
        seg = np.flatnonzero(np.r_[True, row_mol[ok_rows][1:] != row_mol[ok_rows][:-1]]) if len(ok_rows) else np.zeros(0, np.int64)

        for tag, m in models.items():
            t_m0 = time.monotonic()
            d = m.spec_encoder.d_int
            atom_toks: list[torch.Tensor | None] = [None] * (c1 - c0)
            mol_globs = torch.zeros((c1 - c0, d), dtype=torch.float32)
            with torch.autocast(device_type=device.type, enabled=False):
                for bi in range(0, len(valid_sorted), mol_batch_size):
                    b_loc = valid_sorted[bi : bi + mol_batch_size]
                    gb_cpu = collate_compact_graphs([graphs[i] for i in b_loc])
                    validate_compact_graph_batch(gb_cpu)
                    mo = m.encode_molecules(move_graph_batch(gb_cpu, device))
                    at_cpu = mo["atom_tokens"].detach().cpu().to(torch.float16)
                    gv_cpu = mo["global_vec"].detach().cpu().float()
                    for j, loc_i in enumerate(b_loc):
                        na = int(graphs[loc_i]["num_atoms"])
                        atom_toks[loc_i] = at_cpu[j, :na]
                        mol_globs[loc_i] = gv_cpu[j]
            if device.type == "cuda":
                torch.cuda.synchronize()
            timing[tag]["embed_mols_s"] += time.monotonic() - t_m0

            t_sc0 = time.monotonic()
            se = spec_encoded[tag]
            alpha, gamma = se["alpha"], se["gamma"]
            out_d = scores_out[tag]
            with torch.autocast(device_type=device.type, enabled=False):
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

                    lcs = (row_cid[rr] - c0).tolist()
                    max_na = max(int(graphs[lc]["num_atoms"]) for lc in lcs)
                    k_r = len(lcs)
                    a_t = torch.zeros((k_r, max_na, d), dtype=torch.float32)
                    a_m = torch.zeros((k_r, max_na), dtype=torch.bool)
                    for j, lc in enumerate(lcs):
                        t_a = atom_toks[lc]
                        assert t_a is not None
                        na = int(t_a.shape[0])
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
                    w_prim = w_by_preset[primary_adduct_weights][sp_u]
                    for out_k, res_k in (
                        ("flare_score", "score"),
                        ("flare_maxsim", "maxsim"),
                        ("flare_p2a", "p2a"),
                        ("flare_a2p", "a2p"),
                        ("flare_global", "global"),
                    ):
                        mat = res[res_k].detach().cpu().numpy().astype(np.float32)
                        out_d[out_k][rr] = contrastive.weighted_mean(mat, w_prim, capped=False).astype(np.float32)
                        if res_k in ("score", "maxsim"):
                            pref = "flare_score" if res_k == "score" else "flare_maxsim"
                            for pname, suf in PRESET_SUFFIXES:
                                w_p = w_by_preset[pname][sp_u]
                                out_d[f"{pref}_{suf}"][rr] = contrastive.weighted_mean(mat, w_p, capped=False).astype(np.float32)
            if device.type == "cuda":
                torch.cuda.synchronize()
            timing[tag]["score_s"] += time.monotonic() - t_sc0
        print(f"  chunk {c1:,}/{n_c:,} SMILES done (elapsed {time.monotonic() - t_all:.1f}s)", flush=True)

    saved_files: dict[str, str] = {}
    for tag in checkpoints:
        df_out = pd.DataFrame({
            "dataset": cand_df["dataset"].astype(str),
            "molecule_id": cand_df["molecule_id"].astype(str),
            "key": cand_df["key"].astype(str),
            "orig_row": cand_df["orig_row"].to_numpy(np.int64),
            "simulable": simulable_row,
            **scores_out[tag],
        })
        p = out_dir / f"dev_unseen_flare_v2_{tag}.parquet"
        pq.write_table(pa.Table.from_pandas(df_out, preserve_index=False), p, compression="zstd")
        saved_files[tag] = str(p)
        timing[tag]["embed_mols_s"] = round(timing[tag]["embed_mols_s"], 2)
        timing[tag]["score_s"] = round(timing[tag]["score_s"], 2)
        timing[tag]["mols_per_s"] = round(n_c / max(timing[tag]["embed_mols_s"], 1e-6), 1)
        print(f"  wrote {p} ({p.stat().st_size / 1e6:.2f} MB), unsimulable={int((~simulable_row).sum()):,}", flush=True)

    # Save 100-molecule parity sample (1 candidate row per Enveda molecule, up to 100 distinct molecules!)
    first_tag = parity_tag if parity_tag else next(iter(checkpoints))
    env_df = cand_df[(cand_df["dataset"] == "enveda_natural_products") & simulable_row]
    picked_idx: list[int] = []
    seen_m: set[str] = set()
    for idx_r, mid in zip(env_df.index.tolist(), env_df["molecule_id"].tolist()):
        if mid not in seen_m:
            seen_m.add(mid)
            picked_idx.append(int(idx_r))
            if len(picked_idx) >= parity_molecules:
                break
    sample_idx = np.asarray(picked_idx, dtype=np.int64)
    parity_df = pd.DataFrame({
        "dataset": cand_df["dataset"].iloc[sample_idx].astype(str).tolist(),
        "molecule_id": cand_df["molecule_id"].iloc[sample_idx].astype(str).tolist(),
        "key": cand_df["key"].iloc[sample_idx].astype(str).tolist(),
        "smiles": cand_df["smiles"].iloc[sample_idx].astype(str).tolist(),
        "orig_row": cand_df["orig_row"].iloc[sample_idx].to_numpy(np.int64),
        "tag": first_tag,
        "primary_adduct_weights": primary_adduct_weights,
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
        "primary_adduct_weights": primary_adduct_weights,
        "rows": int(n_rows),
        "molecules": int(n_mol),
        "spectra": int(len(spec_df)),
        "unique_smiles": int(n_c),
        "unsimulable_rows": int((~simulable_row).sum()),
        "parity_molecules": int(len(sample_idx)),
        "featurize_smiles_s": round(feat_total_s, 2),
        "total_s": round(time.monotonic() - t_all, 2),
        "checkpoints": timing,
        "files": saved_files,
    }
    (out_dir / "timing_benchmark.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[infer_flare_v2] DONE in {summary['total_s']}s: {json.dumps(timing)}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="FLARE v2 Dev Folds 0-4 Unseen Top-100 Inference (ZERO CASMI)")
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--spectra", required=True)
    ap.add_argument("--ckpt", action="append", required=True, help="tag=/path/to/ckpt.pt (repeatable)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--primary-adduct-weights", default="formate_equal", choices=sorted(contrastive.ADDUCT_WEIGHTS_TABLES))
    ap.add_argument("--spec-batch-size", type=int, default=256)
    ap.add_argument("--mol-batch-size", type=int, default=256)
    ap.add_argument("--chunk-smis", type=int, default=32768)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--parity-molecules", type=int, default=100)
    ap.add_argument("--parity-tag", default=None, help="checkpoint tag to export into gpu_parity_sample.parquet (default: first --ckpt)")
    args = ap.parse_args()

    ckpts: dict[str, Path] = {}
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
        parity_molecules=args.parity_molecules,
        parity_tag=args.parity_tag,
        primary_adduct_weights=args.primary_adduct_weights,
    )


if __name__ == "__main__":
    main()
