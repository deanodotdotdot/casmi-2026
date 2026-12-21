"""Build exact depth-<=3 MAGMa Stage 2 breakpoint labels for GLACIER v2 positive and negative tables.

Positive (`build/glacier_v2/pos_labels/labels.parquet`):
  - Uses `stage2_label.py`'s Numba depth-<=3 MAGMa engine (`[F+H]+`, `[F]+.`, `-H2O`, `-2H2O`) across all 4 positive
    protonated H-family adducts (`[M+H]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`).
  - Includes 100% of `val`, 100% of `cho_only`, 100% of `is_steroid_terpene`, 100% of `is_lipid`, 100% of `is_high_mw`,
    100% of `heavy_atoms > 30`, 100% of non-`[M+H]+` positive adducts, plus molecule-balanced NP/other/enveda-180 train rows.

Negative (`build/glacier_v2/neg_labels/labels.parquet`):
  - Uses `stage2_neg_label.py`'s exact 4-loss Numba engine (`[F-H]-`, `[F]-.`, `-H2O`, `-2H2O`, `-CO2`, `-CO`)
    across 100% of `train + val` negative spectra on the contaminant-cleaned v2 negative table.

Usage:
  .venv/bin/python -I pipeline/results/glacier_v2/scripts/build_v2_labels.py --polarity both --processes 24
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "glacier_neg" / "scripts"))

import stage2_label as POS_L  # noqa: E402
import stage2_neg_label as NEG_L  # noqa: E402
import v2_common as V2  # noqa: E402
from pipeline.paths import lock  # noqa: E402


def build_pos_labels_v2(
    table_dir: Path,
    out_dir: Path,
    processes: int = 24,
    max_bp: int = 200,
    max_np_train: int = 60000,
    max_other_train: int = 35000,
    max_env_train: int = 65000,
    seed: int = 0,
) -> dict:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    with lock(out_dir):
        df = pd.read_parquet(table_dir / "spectra.parquet")
        assert set(df["split"].unique()) <= {"train", "val"}, "Unexpected split in pos_table/spectra.parquet"
        peaks_mz = np.load(table_dir / "peaks_mz.npy", mmap_mode="r")
        peaks_it = np.load(table_dir / "peaks_it.npy", mmap_mode="r")
        offsets = np.load(table_dir / "offsets.npy")

        rng = np.random.default_rng(seed)
        valid = (df["n_peaks_full"] > 0).to_numpy() & df["split"].isin(["train", "val"]).to_numpy()
        is_val = (df["split"] == "val").to_numpy()
        is_tr = (df["split"] == "train").to_numpy()
        is_env = (df["ingest_lib"] == "enveda-180").to_numpy()
        is_np = df["ingest_lib"].isin(list(V2.NP_LIBS)).to_numpy() & (~is_env)

        # 100% coverage on val + ALL priority blind spots (steroid/terpene, lipid, high-MW, CHO, heavy>30, non-[M+H]+)
        priority = (
            is_val
            | (is_tr & df["cho_only"].to_numpy(dtype=bool))
            | (is_tr & df["is_steroid_terpene"].to_numpy(dtype=bool))
            | (is_tr & df["is_lipid"].to_numpy(dtype=bool))
            | (is_tr & df["is_high_mw"].to_numpy(dtype=bool))
            | (is_tr & (df["adduct"].astype(str).to_numpy() != "[M+H]+"))
            | (is_tr & (~is_env) & (df["heavy_atoms"].to_numpy() > 30))
        )
        pick_mask = valid & priority

        def _add_mol_balanced(cand_mask: np.ndarray, cap: int) -> None:
            cands = np.flatnonzero(cand_mask & (~pick_mask))
            if len(cands) == 0 or cap <= 0:
                return
            if len(cands) <= cap:
                pick_mask[cands] = True
                return
            mkeys = df["molecule_key"].to_numpy()[cands]
            uniq_m = np.unique(mkeys)
            rng.shuffle(uniq_m)
            mol_to_rows: dict[str, list[int]] = {}
            for r, mk in zip(cands, mkeys):
                mol_to_rows.setdefault(str(mk), []).append(int(r))
            chosen: list[int] = []
            for mk in uniq_m:
                chosen.extend(mol_to_rows[str(mk)])
                if len(chosen) >= cap:
                    break
            pick_mask[np.asarray(chosen[:cap], dtype=np.int64)] = True

        _add_mol_balanced(valid & is_tr & is_np, max_np_train)
        _add_mol_balanced(valid & is_tr & (~is_env) & (~is_np), max_other_train)
        _add_mol_balanced(valid & is_tr & is_env, max_env_train)

        picks = np.flatnonzero(pick_mask)
        sub = df.iloc[picks].copy()
        sub["row_idx"] = picks

        V2.log(
            f"[pos_labels] Labelling {len(sub):,} spectra ({sub['glacier_smiles'].nunique():,} unique mols) | "
            f"steroid/terp={sub['is_steroid_terpene'].sum():,}, lipid={sub['is_lipid'].sum():,}, "
            f"high_mw={sub['is_high_mw'].sum():,}, non_mh={(sub['adduct'] != '[M+H]+').sum():,}"
        )
        POS_L._warmup_numba()

        mol_groups: dict[str, list] = {}
        row_idxs = sub["row_idx"].to_numpy(dtype=np.int64)
        smis = sub["glacier_smiles"].astype(str).tolist()
        pmzs = sub["precursor_mz"].to_numpy(dtype=np.float64)
        adds = sub["adduct"].astype(str).tolist()
        splits = sub["split"].astype(str).tolist()
        for ri, smi, pmz, ad, sp in zip(row_idxs, smis, pmzs, adds, splits):
            a, b = int(offsets[ri]), int(offsets[ri + 1])
            rmz = np.asarray(peaks_mz[a:b], dtype=np.float64)
            rit = np.asarray(peaks_it[a:b], dtype=np.float64)
            # Pass compared_precursor_mz so [M+NH4]+ uses [M+H]+ reference cut identically to full_peaks_for_adduct
            cmp_pmz = V2.compared_precursor_mz(float(pmz), ad)
            mol_groups.setdefault(smi, []).append((int(ri), cmp_pmz, rmz, rit, sp))

        tasks = [
            (smi, items, True, V2.TOL_DA, V2.TOL_PPM, max_bp, False)
            for smi, items in mol_groups.items()
        ]
        n_workers = max(1, min(processes, os.cpu_count() or 1))
        all_rows = []
        done_mols = 0
        t_last = time.perf_counter()
        if n_workers <= 1 or len(tasks) <= 16:
            for t in tasks:
                rr, _ = POS_L._label_molecule_group(t)
                all_rows.extend(rr)
        else:
            with get_context("fork").Pool(n_workers) as pool:
                for rr, _ in pool.imap_unordered(POS_L._label_molecule_group, tasks, chunksize=8):
                    all_rows.extend(rr)
                    done_mols += 1
                    if time.perf_counter() - t_last >= 15.0 or done_mols == len(tasks):
                        el = time.perf_counter() - t0
                        V2.log(f"[pos_labels]   {done_mols:,}/{len(tasks):,} mols ({len(all_rows):,} spectra, {done_mols / max(el, 1e-6):.1f} mols/s)")
                        t_last = time.perf_counter()

        lab_df = pd.DataFrame(all_rows).sort_values("row_idx").reset_index(drop=True)
        keep_cols = [
            "row_idx", "n_atoms", "n_peaks_full", "n_matched_full", "n_water_matched_full",
            "n_bp_targets", "n_bp_k1", "n_bp_k2", "n_bp_k3", "cov_full_depth3", "bp_cards", "bp_atoms", "bp_weights",
        ]
        out_pq = out_dir / "labels.parquet"
        pq.write_table(pa.Table.from_pandas(lab_df[keep_cols], preserve_index=False), out_pq, compression="zstd")

        joined = lab_df[["row_idx", "cov_full_depth3", "n_bp_targets"]].merge(
            df[["adduct", "is_steroid_terpene", "is_lipid", "is_high_mw", "cho_only"]].reset_index().rename(columns={"index": "row_idx"}),
            on="row_idx",
            how="left",
        )
        by_adduct = {
            str(ad): {"n": int(len(g)), "mean_cov_full": round(float(g["cov_full_depth3"].mean()), 4)}
            for ad, g in joined.groupby("adduct")
        }
        rec = {
            "what": "GLACIER v2 positive exact depth-<=3 MAGMa breakpoint labels (all 4 H-family adducts, train/val only)",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "git_commit": V2.git_commit(),
            "n_spectra": int(len(lab_df)),
            "n_molecules": int(len(tasks)),
            "overflow_rows": int(lab_df["overflow"].sum()),
            "disk_mb": round(out_pq.stat().st_size / (1024 * 1024), 2),
            "mean_cov_full_depth3": round(float(lab_df["cov_full_depth3"].mean()), 4),
            "by_adduct": by_adduct,
            "mean_cov_steroid_terpene": round(float(joined.loc[joined["is_steroid_terpene"], "cov_full_depth3"].mean()), 4) if joined["is_steroid_terpene"].any() else None,
            "mean_cov_lipid": round(float(joined.loc[joined["is_lipid"], "cov_full_depth3"].mean()), 4) if joined["is_lipid"].any() else None,
            "mean_cov_high_mw": round(float(joined.loc[joined["is_high_mw"], "cov_full_depth3"].mean()), 4) if joined["is_high_mw"].any() else None,
            "seconds": round(time.perf_counter() - t0, 1),
        }
        V2.write_json(rec, out_dir / "record.json")
        V2.log(f"[pos_labels] Done in {rec['seconds']}s -> {V2.shown(out_pq)} ({rec['disk_mb']} MB, cov={rec['mean_cov_full_depth3']:.4f})")
        return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--polarity", choices=("positive", "negative", "both"), default="both")
    ap.add_argument("--pos-table", default=str(V2.POS_TABLE_DIR))
    ap.add_argument("--pos-out", default=str(V2.POS_LABELS_DIR))
    ap.add_argument("--neg-table", default=str(V2.NEG_TABLE_DIR))
    ap.add_argument("--neg-out", default=str(V2.NEG_LABELS_DIR))
    ap.add_argument("--processes", type=int, default=min(24, max(1, os.cpu_count() or 4)))
    ap.add_argument("--max-bp", type=int, default=200)
    ap.add_argument("--max-np-train", type=int, default=60000)
    ap.add_argument("--max-other-train", type=int, default=35000)
    ap.add_argument("--max-env-train", type=int, default=65000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.polarity in ("positive", "both"):
        build_pos_labels_v2(
            Path(args.pos_table),
            Path(args.pos_out),
            processes=args.processes,
            max_bp=args.max_bp,
            max_np_train=args.max_np_train,
            max_other_train=args.max_other_train,
            max_env_train=args.max_env_train,
            seed=args.seed,
        )
    if args.polarity in ("negative", "both"):
        NEG_L.build_labels(
            Path(args.neg_table),
            Path(args.neg_out),
            processes=args.processes,
            max_bp=args.max_bp,
        )


if __name__ == "__main__":
    main()
