"""0-CU CPU pilot for Wave 4-A Idea #14b: Unsupervised Test-Batch Adaptation (TTT-MSMS)
on the ens4_AB_ema DreaMS spectrum tower.

Strictly zero-label, zero-candidate, zero-simulator, and strictly isolated per dataset batch
(NEVER pools across datasets, NEVER touches CASMI).

Parallelizes cleanly across the 4 ens4_AB_ema checkpoints using 4 worker processes
(1 thread per process via pipeline/threading_guard.py, respecting cpu-budget=4).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from pipeline.evaluation.dev04_cube import _spectra_parquet_for  # noqa: E402
from pipeline.isomer_rank import RANKER_DIR  # noqa: E402
from pipeline.isomer_rank.batch_ttt import (  # noqa: E402
    TTTConfig,
    _precompute_frozen_frontend,
    adapt_and_embed_batch,
)
from pipeline.isomer_rank.contrastive import (  # noqa: E402
    SPECTRUM_BATCH,
    STRUCTURE_BATCH,
    Ranker,
    adduct_weights,
    query_inputs,
    used_spectra,
    weighted_mean,
)
from pipeline.isomer_rank.featurise import query_batch  # noqa: E402
from pipeline.isomer_rank.fingerprint import Workers  # noqa: E402
from pipeline.isomer_rank.scorers import combine_checkpoint_cosines  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.threading_guard import mp_worker_initializer  # noqa: E402

ENS4_CKPTS = [
    ("A_ema", "ranker_v2_v2_A_best_ema.pt", "cos_A_ema"),
    ("B_ema", "ranker_v2_v2_B_best_ema.pt", "cos_B_ema"),
    ("sim67", "sim67.pt", "cos_sim67"),
    ("final30B", "final30B.pt", "cos_final30B"),
]
ADDUCT_TABLE = "formate_equal"
CUBE_DIR = INPUTS / "dev04_cube"
CACHE_DIR = OUT / "track3_batch_ttt" / "frozen_struct_embs"
FE_CACHE_DIR = OUT / "track3_batch_ttt" / "frontends"


def load_dataset_context(ds: str) -> dict:
    """Load dev04_cube candidates, molecule metadata, and cleaned query spectra for ONE dataset."""
    mols_df = pd.read_parquet(CUBE_DIR / "molecules.parquet")
    mols_ds = mols_df[mols_df["dataset"].astype(str) == ds].copy().reset_index(drop=True)
    base = pd.read_parquet(
        CUBE_DIR / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "smiles", "formula_rank", "is_answer", "in_shortlist"],
    )
    ens4 = pd.read_parquet(CUBE_DIR / "channels" / "ranker_ens4.parquet")
    mask = base["dataset"].astype(str).to_numpy() == ds
    sub = base.loc[mask].copy().reset_index(drop=True)
    ens4_sub = ens4.loc[mask].copy().reset_index(drop=True)

    mids = sorted(sub["molecule_id"].astype(str).unique().tolist())
    mp = {m: i for i, m in enumerate(mids)}
    mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)

    uniq_keys, first_idx, key_codes = np.unique(
        sub["key"].astype(str).to_numpy(), return_index=True, return_inverse=True
    )
    uniq_smiles = sub["smiles"].astype(str).to_numpy()[first_idx].tolist()
    spec = read_spectra(_spectra_parquet_for(ds), mids, ranker_columns=True)

    meta_by_id = mols_ds.set_index(mols_ds["molecule_id"].astype(str))
    is_dev04 = np.array([str(meta_by_id.at[m, "fold"]) != "external_check" for m in mids], dtype=bool)
    return {
        "dataset": ds,
        "mids": mids,
        "mol_arr": mol_arr,
        "n_mols": len(mids),
        "is_dev04": is_dev04,
        "key_codes": key_codes.astype(np.int64),
        "uniq_keys": uniq_keys,
        "uniq_smiles": uniq_smiles,
        "formula_rank": sub["formula_rank"].to_numpy(np.int64),
        "is_answer": sub["is_answer"].to_numpy(dtype=bool),
        "spectra": spec,
        "ref_ens4": ens4_sub,
    }


def ensure_frozen_struct_embs(ctx: dict, threads: int = 4, fp_procs: int = 4) -> dict[str, np.ndarray]:
    ds = ctx["dataset"]
    ds_dir = CACHE_DIR / ds
    ds_dir.mkdir(parents=True, exist_ok=True)
    meta_p = ds_dir / "meta.json"
    all_exist = meta_p.is_file() and all((ds_dir / f"{tag}.npy").is_file() for tag, _, _ in ENS4_CKPTS)
    if all_exist:
        meta = json.loads(meta_p.read_text())
        if meta.get("n_unique_keys") == len(ctx["uniq_smiles"]):
            return {tag: np.load(ds_dir / f"{tag}.npy") for tag, _, _ in ENS4_CKPTS}

    print(f"[{ds}] Computing frozen fingerprints for {len(ctx['uniq_smiles']):,} unique structures ({fp_procs} procs)...", flush=True)
    t0 = time.time()
    with Workers(fp_procs, strip_stereo=False) as workers:
        fps = workers.submit(ctx["uniq_smiles"]).get()
    print(f"[{ds}] Fingerprinted in {time.time() - t0:.1f}s (ok={int(fps.ok.sum()):,}/{len(fps):,})", flush=True)

    out: dict[str, np.ndarray] = {}
    for tag, fname, _ in ENS4_CKPTS:
        t1 = time.time()
        rk = Ranker(RANKER_DIR / fname, threads=threads, device="cpu", log=lambda _: None)
        emb = np.empty((len(fps), rk.model.spectrum_encoder.d_model), dtype=np.float32)
        for s in range(0, len(fps), STRUCTURE_BATCH * 4):
            e = min(s + STRUCTURE_BATCH * 4, len(fps))
            emb[s:e] = rk.embed_dense(fps.dense(s, e))
        emb[~fps.ok] = np.nan
        np.save(ds_dir / f"{tag}.npy", emb)
        out[tag] = emb
        print(f"[{ds}] Cached frozen structure embeddings for {tag} ({fname}) in {time.time() - t1:.1f}s", flush=True)
    meta_p.write_text(json.dumps({"dataset": ds, "n_unique_keys": len(ctx["uniq_smiles"])}, indent=2))
    return out


def pool_cosines_from_query_vecs(query_vectors: np.ndarray, struct_embs: np.ndarray, ctx: dict) -> np.ndarray:
    mol = ctx["mol_arr"]
    key_codes = ctx["key_codes"]
    spec = ctx["spectra"]
    n_mols = ctx["n_mols"]
    n_rows = len(mol)

    q = np.asarray(query_vectors, np.float32)
    smol = np.asarray(spec["mol"], np.int64)
    has_peaks = np.diff(spec["off"]) > 0
    finite = np.isfinite(q).all(axis=1) if len(q) else np.zeros(0, bool)

    order = np.argsort(smol, kind="stable")
    per = np.bincount(smol, minlength=n_mols)
    first = np.r_[0, np.cumsum(per)]
    spec_of = [order[first[m]:first[m + 1]] for m in range(n_mols)]
    w_all = adduct_weights(spec["adduct"], ADDUCT_TABLE)
    used_mask = [used_spectra(has_peaks[s], finite[s]) for s in spec_of]

    row_order = np.argsort(mol, kind="stable")
    row_counts = np.bincount(mol, minlength=n_mols)
    row_starts = np.r_[0, np.cumsum(row_counts)]

    out = np.full(n_rows, np.nan, dtype=np.float64)
    for m in range(n_mols):
        a, b = int(row_starts[m]), int(row_starts[m + 1])
        if a == b:
            continue
        rows_m = row_order[a:b]
        s_idx = spec_of[m][used_mask[m]]
        if len(s_idx) == 0:
            continue
        qm = q[s_idx]
        wm = w_all[s_idx]
        sm = struct_embs[key_codes[rows_m]]
        sims = qm @ sm.T
        out[rows_m] = weighted_mean(sims, wm, capped=False)
    return out


def fill_missing_per_mol(cos: np.ndarray, mol: np.ndarray, n_mols: int) -> np.ndarray:
    out = np.asarray(cos, dtype=np.float64).copy()
    fin = np.isfinite(out)
    if fin.all():
        return out
    for m in range(n_mols):
        idx = np.flatnonzero(mol == m)
        if len(idx) == 0:
            continue
        f = fin[idx]
        if f.any() and not f.all():
            out[idx[~f]] = float(np.min(out[idx[f]]))
    return out


def standalone_mrr25(scores: np.ndarray, ctx: dict, dev04_only: bool = True) -> dict[str, float]:
    mol = ctx["mol_arr"]
    frank = ctx["formula_rank"]
    is_ans = ctx["is_answer"]
    n_mols = ctx["n_mols"]
    safe = np.nan_to_num(scores, nan=-1e9)

    order = np.argsort(mol, kind="stable")
    counts = np.bincount(mol, minlength=n_mols)
    starts = np.r_[0, np.cumsum(counts)]

    rrs = np.zeros(n_mols, dtype=np.float64)
    hit1 = np.zeros(n_mols, dtype=np.float64)
    hit25 = np.zeros(n_mols, dtype=np.float64)
    for m in range(n_mols):
        rows = order[int(starts[m]):int(starts[m + 1])]
        if len(rows) == 0:
            continue
        perm = np.lexsort((frank[rows], -safe[rows]))
        top = rows[perm[:25]]
        ans_pos = np.flatnonzero(is_ans[top])
        if len(ans_pos) > 0:
            place = int(ans_pos[0]) + 1
            rrs[m] = 1.0 / place
            hit25[m] = 1.0
            if place == 1:
                hit1[m] = 1.0

    mask = ctx["is_dev04"] if dev04_only else np.ones(n_mols, dtype=bool)
    return {
        "n_mols": int(mask.sum()),
        "mrr25": float(np.mean(rrs[mask])),
        "hit1": float(np.mean(hit1[mask])),
        "hit25": float(np.mean(hit25[mask])),
    }


def _worker_run_checkpoint(args_tuple: tuple) -> dict:
    """Worker running ALL variants for ONE checkpoint across the requested datasets (1 thread/proc)."""
    tag, fname, datasets, variants_dicts = args_tuple
    mp_worker_initializer()
    torch.set_num_threads(1)

    rk = Ranker(RANKER_DIR / fname, threads=1, device="cpu", log=lambda _: None)
    digest_before = rk.structure_digest()

    out_by_ds: dict[str, dict] = {}
    for ds in datasets:
        ctx = load_dataset_context(ds)
        struct_emb = np.load(CACHE_DIR / ds / f"{tag}.npy")
        ds_fe_dir = FE_CACHE_DIR / ds
        ds_fe_dir.mkdir(parents=True, exist_ok=True)
        fe_p = ds_fe_dir / f"{tag}.pt"
        if fe_p.is_file():
            fe = torch.load(fe_p, map_location="cpu", weights_only=True)
        else:
            mzs, its, precs, adds, insts, ens = query_inputs(ctx["spectra"])
            fb = query_batch(mzs, its, precs, adds, insts, ens, intensity_transform=rk.intensity_transform)
            fe = _precompute_frozen_frontend(rk.model.spectrum_encoder, fb, rk.device, batch_size=SPECTRUM_BATCH)
            torch.save(fe, fe_p)

        z0_np = fe["z0"].numpy().astype(np.float32, copy=False)
        ds_res = {}
        for name, cfg_d in variants_dicts:
            cfg = TTTConfig(**cfg_d)
            q_vec, st = adapt_and_embed_batch(rk, ctx["spectra"], cfg, precomputed_frontend=fe)
            cos = fill_missing_per_mol(pool_cosines_from_query_vecs(q_vec, struct_emb, ctx), ctx["mol_arr"], ctx["n_mols"])
            ds_res[name] = {"cos": cos, "stats": st}
            if cfg.steps > 0:
                # Free 50/50 L2-normalized blend with z0
                q_b = 0.5 * q_vec + 0.5 * z0_np
                q_b = q_b / np.maximum(np.linalg.norm(q_b, axis=1, keepdims=True), 1e-12)
                cos_b = fill_missing_per_mol(pool_cosines_from_query_vecs(q_b, struct_emb, ctx), ctx["mol_arr"], ctx["n_mols"])
                st_b = {**st, "adapt_blend": 0.5}
                ds_res[f"{name}__b05"] = {"cos": cos_b, "stats": st_b}
        out_by_ds[ds] = ds_res

    digest_after = rk.structure_digest()
    assert digest_before == digest_after, f"structure_digest changed for {tag}!"
    return {"tag": tag, "digest_unchanged": True, "by_ds": out_by_ds}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp-procs", type=int, default=4)
    ap.add_argument("--out-json", default=str(ROOT / "pipeline/results/track3_batch_ttt/pilot_results.json"))
    args = ap.parse_args()

    datasets = ["enveda_natural_products", "timsbench_plant_standards"]
    ctxs = {ds: load_dataset_context(ds) for ds in datasets}
    for ds in datasets:
        ensure_frozen_struct_embs(ctxs[ds], threads=4, fp_procs=args.fp_procs)

    variants: list[tuple[str, TTTConfig]] = [
        ("baseline_s0", TTTConfig(steps=0)),
        # Signal 1: Multi-spectrum self-consistency (InfoNCE & cosine)
        ("S1_multi_ln_lr1e3_s10", TTTConfig(steps=10, lr=1e-3, adapt_mode="layernorm", objective="multi_infonce", l2_anchor=1.0, emb_anchor=0.5, batch_size=32)),
        ("S1_multi_ln_lr3e3_s15", TTTConfig(steps=15, lr=3e-3, adapt_mode="layernorm", objective="multi_infonce", l2_anchor=0.5, emb_anchor=0.2, batch_size=32)),
        ("S1_multi_cos_lntop3_lr2e3", TTTConfig(steps=15, lr=2e-3, adapt_mode="layernorm_top", top_k_layers=3, objective="multi_cos_anchor", l2_anchor=1.0, emb_anchor=1.0, batch_size=32)),
        # Signal 2: Masked-peak invariance (InfoNCE & cosine)
        ("S2_mask15_lntop3_lr1e3", TTTConfig(steps=10, lr=1e-3, adapt_mode="layernorm_top", top_k_layers=3, objective="mask_infonce", mask_frac=0.15, l2_anchor=1.0, emb_anchor=0.5, batch_size=32)),
        ("S2_mask25_ln_lr2e3_s10", TTTConfig(steps=10, lr=2e-3, adapt_mode="layernorm", objective="mask_infonce", mask_frac=0.25, l2_anchor=1.0, emb_anchor=0.5, batch_size=32)),
        ("S2_mask15_cos_lntop3_lr2e3", TTTConfig(steps=15, lr=2e-3, adapt_mode="layernorm_top", top_k_layers=3, objective="mask_cos_anchor", mask_frac=0.15, l2_anchor=1.0, emb_anchor=1.0, batch_size=32)),
        # Signal 1 + 2: Combined Multi-spectrum + Masked-peak InfoNCE (LayerNorm & LoRA)
        ("S12_both_ln_lr1e3_s10", TTTConfig(steps=10, lr=1e-3, adapt_mode="layernorm", objective="multi_and_mask", mask_frac=0.15, l2_anchor=1.0, emb_anchor=0.5, batch_size=32)),
        ("S12_both_lora_lr2e3_s15", TTTConfig(steps=15, lr=2e-3, adapt_mode="lora", top_k_layers=3, lora_rank=4, objective="multi_and_mask", mask_frac=0.15, l2_anchor=1.0, emb_anchor=0.5, batch_size=32)),
    ]
    variants_dicts = [(name, asdict(cfg)) for name, cfg in variants]

    print(f"Launching 4 parallel checkpoint workers (1 thread/proc) for {len(variants)} configs across {datasets}...", flush=True)
    t0 = time.time()
    tasks = [(tag, fname, datasets, variants_dicts) for tag, fname, _ in ENS4_CKPTS]
    worker_out: dict[str, dict] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_worker_run_checkpoint, tasks):
            worker_out[res["tag"]] = res
            print(f"  checkpoint {res['tag']} finished in {time.time() - t0:.1f}s (digest_unchanged={res['digest_unchanged']})", flush=True)

    # Assemble ens4_AB_ema zscore_mean results & parity check
    all_names = list(worker_out["A_ema"]["by_ds"]["enveda_natural_products"].keys())
    parity_report = {}
    base_mrrs = {}
    for ds in datasets:
        ctx = ctxs[ds]
        parts = [worker_out[tag]["by_ds"][ds]["baseline_s0"]["cos"] for tag, _, _ in ENS4_CKPTS]
        ens_z = combine_checkpoint_cosines(parts, ctx["mol_arr"], mode="zscore_mean")
        ref = ctx["ref_ens4"]
        diffs = {}
        for (tag, _, ref_col), p in zip(ENS4_CKPTS, parts):
            r = ref[ref_col].to_numpy(np.float64)
            ok = np.isfinite(p) & np.isfinite(r)
            diffs[tag] = float(np.max(np.abs(p[ok] - r[ok]))) if ok.any() else 0.0
        r_ens = ref["cos_ens4_zscore_mean"].to_numpy(np.float64)
        ok = np.isfinite(ens_z) & np.isfinite(r_ens)
        diffs["ens4_zscore_mean"] = float(np.max(np.abs(ens_z[ok] - r_ens[ok]))) if ok.any() else 0.0
        m0 = standalone_mrr25(ens_z, ctx, dev04_only=True)
        base_mrrs[ds] = m0["mrr25"]
        parity_report[ds] = {"max_abs_diff": diffs, "baseline": m0}
        print(f"[PARITY {ds}] max_abs_diff={diffs} | base ens4_zscore MRR@25={m0['mrr25']:.4f} (Hit@1={m0['hit1']:.4f}, Hit@25={m0['hit25']:.4f})", flush=True)

    print("\n" + "=" * 116)
    print(f"{'Variant':32s} | {'Enveda MRR':>10s} {'dEnv':>8s} | {'TIMS MRR':>9s} {'dTIMS':>8s} | {'relL2':>7s} {'cos0':>7s} {'same0->1':>13s}")
    print("-" * 116)
    results = []
    for name in all_names:
        if name == "baseline_s0":
            continue
        row = {"name": name}
        for ds in datasets:
            ctx = ctxs[ds]
            parts = [worker_out[tag]["by_ds"][ds][name]["cos"] for tag, _, _ in ENS4_CKPTS]
            ens_z = combine_checkpoint_cosines(parts, ctx["mol_arr"], mode="zscore_mean")
            m = standalone_mrr25(ens_z, ctx, dev04_only=True)
            ckpt_mrrs = {tag: round(standalone_mrr25(p, ctx, dev04_only=True)["mrr25"], 6) for (tag, _, _), p in zip(ENS4_CKPTS, parts)}
            sts = {tag: worker_out[tag]["by_ds"][ds][name]["stats"] for tag, _, _ in ENS4_CKPTS}
            row[ds] = {
                "ens4_zscore_mrr25": round(m["mrr25"], 6),
                "ens4_zscore_hit1": round(m["hit1"], 6),
                "ens4_zscore_hit25": round(m["hit25"], 6),
                "per_ckpt_mrr25": ckpt_mrrs,
                "mean_rel_l2": round(float(np.mean([s["rel_l2_movement"] for s in sts.values()])), 6),
                "mean_cos_to_init": round(float(np.mean([s["mean_cos_to_init"] for s in sts.values()])), 6),
                "same_mol_cos_before": sts["A_ema"].get("same_mol_cos_before"),
                "same_mol_cos_after": sts["A_ema"].get("same_mol_cos_after"),
                "elapsed_s_mean_ckpt": round(float(np.mean([s["elapsed_s"] for s in sts.values()])), 2),
                "config": sts["A_ema"]["config"],
            }
        d_env = row["enveda_natural_products"]["ens4_zscore_mrr25"] - base_mrrs["enveda_natural_products"]
        d_tim = row["timsbench_plant_standards"]["ens4_zscore_mrr25"] - base_mrrs["timsbench_plant_standards"]
        row["d_enveda_0_4"] = round(d_env, 6)
        row["d_timsbench"] = round(d_tim, 6)
        s0 = row["enveda_natural_products"]["same_mol_cos_before"]
        s1 = row["enveda_natural_products"]["same_mol_cos_after"]
        same_str = f"{s0:.3f}->{s1:.3f}" if (s0 is not None and s1 is not None) else "n/a"
        print(
            f"{name:32s} | {row['enveda_natural_products']['ens4_zscore_mrr25']:10.4f} {d_env:+8.4f} | "
            f"{row['timsbench_plant_standards']['ens4_zscore_mrr25']:9.4f} {d_tim:+8.4f} | "
            f"{row['enveda_natural_products']['mean_rel_l2']:7.4f} {row['enveda_natural_products']['mean_cos_to_init']:7.4f} {same_str:>13s}",
            flush=True,
        )
        results.append(row)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "total_wall_seconds": round(time.time() - t0, 2),
        "parity": parity_report,
        "structure_digests_unchanged": True,
        "variants": results,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {len(results)} pilot results in {time.time() - t0:.1f}s to {out_path}", flush=True)


if __name__ == "__main__":
    main()
