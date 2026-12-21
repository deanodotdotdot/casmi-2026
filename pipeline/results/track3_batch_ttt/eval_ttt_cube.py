"""Full 4-dataset dev04_cube evaluation of Wave 4-A Idea #14b (Unsupervised Masked-Peak Batch TTT)
via official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a` (noref, twins, nolib, 0% shrinkage).

STRICT ISOLATION & ZERO-LEAKAGE RULES:
  - Evaluates strictly ONE dataset batch at a time (`enveda_natural_products`,
    `timsbench_plant_standards`, `public_natural_products`, `gnps_timstof_stress`).
  - NEVER pools spectra across datasets.
  - NEVER touches CASMI 2022 transfer or CASMI 2017.
  - NEVER uses candidate structures, labels, libraries, or simulator outputs inside TTT.
  - Clones `dev04_cube` into worktree `build/track3_batch_ttt/dev04_cube_local` (zero symlinks,
    never writes to `/home/dean/mass-spec/build/`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.isomer_rank import RANKER_DIR  # noqa: E402
from pipeline.isomer_rank.batch_ttt import (  # noqa: E402
    TTTConfig,
    _precompute_frozen_frontend,
    adapt_and_embed_batch,
)
from pipeline.isomer_rank.contrastive import SPECTRUM_BATCH, Ranker, query_inputs  # noqa: E402
from pipeline.isomer_rank.featurise import query_batch  # noqa: E402
from pipeline.isomer_rank.scorers import combine_checkpoint_cosines  # noqa: E402
from pipeline.paths import DEV04_CUBE, OUT  # noqa: E402
from pipeline.results.track3_batch_ttt.pilot_eval import (  # noqa: E402
    CACHE_DIR,
    ENS4_CKPTS,
    FE_CACHE_DIR,
    ensure_frozen_struct_embs,
    fill_missing_per_mol,
    load_dataset_context,
    pool_cosines_from_query_vecs,
    standalone_mrr25,
)
from pipeline.threading_guard import mp_worker_initializer  # noqa: E402


DEV04_DATASETS = [
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
]


def _worker_score_ckpt_all_ds(args_tuple: tuple) -> dict:
    """Worker running the selected TTT configs for ONE checkpoint across all 4 dev04 datasets
    (strictly one dataset batch at a time, 1 thread/proc)."""
    tag, fname, datasets, variants_dicts = args_tuple
    mp_worker_initializer()
    torch.set_num_threads(1)

    rk = Ranker(RANKER_DIR / fname, threads=1, device="cpu", log=lambda _: None)
    digest_before = rk.structure_digest()

    out_by_ds: dict[str, dict] = {}
    for ds in datasets:
        t_ds = time.time()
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
        ds_res: dict[str, Any] = {}
        for name, cfg_d in variants_dicts:
            cfg = TTTConfig(**cfg_d)
            q_vec, st = adapt_and_embed_batch(rk, ctx["spectra"], cfg, precomputed_frontend=fe)
            cos = fill_missing_per_mol(pool_cosines_from_query_vecs(q_vec, struct_emb, ctx), ctx["mol_arr"], ctx["n_mols"])
            ds_res[name] = {"cos": cos.astype(np.float32), "stats": st}
            if cfg.steps > 0:
                q_b = 0.5 * q_vec + 0.5 * z0_np
                q_b = q_b / np.maximum(np.linalg.norm(q_b, axis=1, keepdims=True), 1e-12)
                cos_b = fill_missing_per_mol(pool_cosines_from_query_vecs(q_b, struct_emb, ctx), ctx["mol_arr"], ctx["n_mols"])
                ds_res[f"{name}__b05"] = {"cos": cos_b.astype(np.float32), "stats": {**st, "adapt_blend": 0.5}}
        out_by_ds[ds] = ds_res
        print(f"  [{tag}] finished {ds} in {time.time() - t_ds:.1f}s", flush=True)

    digest_after = rk.structure_digest()
    assert digest_before == digest_after, f"structure_digest changed for {tag}!"
    return {"tag": tag, "digest_unchanged": True, "by_ds": out_by_ds}


def clone_cube_writable(src_cube: Path, dst_cube: Path) -> Path:
    if dst_cube.exists():
        shutil.rmtree(dst_cube)
    shutil.copytree(src_cube, dst_cube)
    for p in [dst_cube] + list(dst_cube.rglob("*")):
        try:
            mode = p.stat().st_mode
            p.chmod(mode | 0o200 | (0o100 if p.is_dir() else 0))
        except OSError:
            pass
    return dst_cube


def run_judge_cube(
    local_cube: Path,
    col_name: str,
    out_json: Path,
    *,
    no_log: bool = False,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-I",
        str(ROOT / "pipeline/evaluation/judge.py"),
        "cube",
        "--cube",
        str(local_cube),
        "--tier",
        "dev04",
        "--baseline",
        "wave_d_s4_t1a",
        "--preset",
        "wave_d_s4_t1a",
        "--override",
        f'ranker_cols=[["batch_ttt", "{col_name}"]]',
        "--branch",
        "exp-w4-batch-ttt",
        "--track",
        "track3",
        "--out-json",
        str(out_json),
    ]
    if no_log:
        cmd.append("--no-log")
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=True)
    if proc.stdout.strip():
        print(proc.stdout.strip(), flush=True)
    return json.loads(out_json.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp-procs", type=int, default=4)
    ap.add_argument("--out-dir", default=str(ROOT / "pipeline/results/track3_batch_ttt"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    DC.assert_no_casmi(DEV04_DATASETS)

    t0 = time.time()
    ctxs = {ds: load_dataset_context(ds) for ds in DEV04_DATASETS}
    for ds in DEV04_DATASETS:
        ensure_frozen_struct_embs(ctxs[ds], threads=4, fp_procs=args.fp_procs)

    # Top 2 pilot winners (+ baseline_s0 for full 4-dataset parity check + free b05 blends)
    variants: list[tuple[str, TTTConfig]] = [
        ("baseline_s0", TTTConfig(steps=0)),
        (
            "S2_mask15_lntop3_lr1e3",
            TTTConfig(
                steps=10,
                lr=1e-3,
                adapt_mode="layernorm_top",
                top_k_layers=3,
                objective="mask_infonce",
                mask_frac=0.15,
                l2_anchor=1.0,
                emb_anchor=0.5,
                batch_size=32,
            ),
        ),
        (
            "S2_mask25_ln_lr2e3_s10",
            TTTConfig(
                steps=10,
                lr=2e-3,
                adapt_mode="layernorm",
                objective="mask_infonce",
                mask_frac=0.25,
                l2_anchor=1.0,
                emb_anchor=0.5,
                batch_size=32,
            ),
        ),
    ]
    variants_dicts = [(name, asdict(cfg)) for name, cfg in variants]

    print(f"Launching 4 parallel checkpoint workers across ALL 4 dev04 datasets ({len(variants)} configs)...", flush=True)
    tasks = [(tag, fname, DEV04_DATASETS, variants_dicts) for tag, fname, _ in ENS4_CKPTS]
    worker_out: dict[str, dict] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_worker_score_ckpt_all_ds, tasks):
            worker_out[res["tag"]] = res
            print(f"  worker {res['tag']} finished all 4 datasets in {time.time() - t0:.1f}s", flush=True)

    # Align onto full dev04_cube base_candidates.parquet row order
    base = pq.read_table(DEV04_CUBE / "base_candidates.parquet", columns=["dataset", "molecule_id", "key", "orig_row"]).to_pandas()
    ref_ens4 = pq.read_table(DEV04_CUBE / "channels" / "ranker_ens4.parquet").to_pandas()
    ds_col = base["dataset"].astype(str).to_numpy()

    all_variant_names = [
        "baseline_s0",
        "S2_mask15_lntop3_lr1e3",
        "S2_mask15_lntop3_lr1e3__b05",
        "S2_mask25_ln_lr2e3_s10",
        "S2_mask25_ln_lr2e3_s10__b05",
    ]
    chan_cols: dict[str, np.ndarray] = {name: np.full(len(base), np.nan, dtype=np.float64) for name in all_variant_names}
    standalone_report: dict[str, dict] = {name: {} for name in all_variant_names}
    ttt_stats_by_variant: dict[str, dict] = {name: {} for name in all_variant_names}

    for ds in DEV04_DATASETS:
        ctx = ctxs[ds]
        ds_idx = np.flatnonzero(ds_col == ds)
        assert len(ds_idx) == len(ctx["mol_arr"]), f"row count mismatch on {ds}"
        for name in all_variant_names:
            parts = [worker_out[tag]["by_ds"][ds][name]["cos"].astype(np.float64) for tag, _, _ in ENS4_CKPTS]
            ens_z = combine_checkpoint_cosines(parts, ctx["mol_arr"], mode="zscore_mean")
            chan_cols[name][ds_idx] = ens_z
            standalone_report[name][ds] = standalone_mrr25(ens_z, ctx, dev04_only=True)
            sts = {tag: worker_out[tag]["by_ds"][ds][name]["stats"] for tag, _, _ in ENS4_CKPTS}
            ttt_stats_by_variant[name][ds] = {
                "mean_rel_l2": round(float(np.mean([s["rel_l2_movement"] for s in sts.values()])), 6),
                "mean_cos_to_init": round(float(np.mean([s["mean_cos_to_init"] for s in sts.values()])), 6),
                "elapsed_s_mean_ckpt": round(float(np.mean([s["elapsed_s"] for s in sts.values()])), 2),
                "n_spectra": sts["A_ema"]["n_spectra"],
                "n_unique_mols": sts["A_ema"].get("n_unique_mols"),
            }

    # Verify exact steps=0 parity across ALL 4 dev04 datasets
    ref_z = ref_ens4["cos_ens4_zscore_mean"].to_numpy(np.float64)
    ok = np.isfinite(chan_cols["baseline_s0"]) & np.isfinite(ref_z)
    full_parity_diff = float(np.max(np.abs(chan_cols["baseline_s0"][ok] - ref_z[ok])))
    print(f"\n[FULL DEV04 PARITY] max_abs_diff(baseline_s0 vs ranker_ens4.cos_ens4_zscore_mean) = {full_parity_diff:.3e}", flush=True)
    assert full_parity_diff < 1e-5, f"Parity check failed: {full_parity_diff}"

    # Print standalone MRR@25 table across all 4 datasets
    print("\nStandalone ens4_zscore_mean MRR@25 (pure spectral, no priors/library):")
    print(f"{'Variant':30s} | {'enveda_0_4':>10s} | {'timsbench':>9s} | {'public_np':>9s} | {'gnps_0_4':>9s}")
    print("-" * 80)
    for name in all_variant_names:
        sr = standalone_report[name]
        print(
            f"{name:30s} | {sr['enveda_natural_products']['mrr25']:10.4f} | "
            f"{sr['timsbench_plant_standards']['mrr25']:9.4f} | "
            f"{sr['public_natural_products']['mrr25']:9.4f} | "
            f"{sr['gnps_timstof_stress']['mrr25']:9.4f}",
            flush=True,
        )

    # Register batch_ttt channel into local writable copy of dev04_cube (zero symlinks!)
    local_cube = clone_cube_writable(DEV04_CUBE, OUT / "track3_batch_ttt" / "dev04_cube_local")
    chan_df = base.copy()
    for name in all_variant_names:
        chan_df[name] = chan_cols[name]
    chan_pq = OUT / "track3_batch_ttt" / "batch_ttt_dev04_channel.parquet"
    pq.write_table(pa.Table.from_pandas(chan_df, preserve_index=False), chan_pq)
    DC.register_channel(local_cube, "batch_ttt", chan_pq, source="exp-w4-batch-ttt:unsupervised_masked_peak_ttt")

    # Judge baseline_s0 (--no-log) to confirm exact +0.0000 judge parity, then judge all 4 TTT variants
    judge_results: dict[str, Any] = {}
    parity_judge = run_judge_cube(local_cube, "baseline_s0", OUT / "track3_batch_ttt" / "judge_parity_s0.json", no_log=True)
    print(f"[JUDGE PARITY s0] verdict={parity_judge.get('verdict')}", flush=True)

    eval_variants = [n for n in all_variant_names if n != "baseline_s0"]
    for name in eval_variants:
        out_j = out_dir / f"judge_cube_{name}.json"
        print(f"\n=== Official judge.py cube --tier dev04: {name} ===", flush=True)
        jres = run_judge_cube(local_cube, name, out_j, no_log=False)
        judge_results[name] = jres

    # Pick best variant by noref np_0_4 diff (tie-break enveda_0_4) and copy to canonical judge_cube_dev04.json
    def _score_key(vname: str) -> tuple[float, float]:
        rep = judge_results[vname]["report"]["noref"]
        return (float(rep["np_0_4"]["diff"]), float(rep["enveda_0_4"]["diff"]))

    best_name = max(eval_variants, key=_score_key)
    shutil.copy2(out_dir / f"judge_cube_{best_name}.json", out_dir / "judge_cube_dev04.json")
    print(f"\nBest variant on dev04_cube (noref np_0_4): {best_name} -> copied to judge_cube_dev04.json", flush=True)

    summary_payload = {
        "total_wall_seconds": round(time.time() - t0, 2),
        "full_dev04_parity_max_abs_diff": full_parity_diff,
        "best_variant": best_name,
        "standalone_mrr25": standalone_report,
        "ttt_stats": ttt_stats_by_variant,
        "judge_verdicts": {k: judge_results[k].get("verdict") for k in eval_variants},
    }
    (out_dir / "dev04_eval_summary.json").write_text(json.dumps(summary_payload, indent=2))
    print(f"Wrote {out_dir / 'dev04_eval_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
