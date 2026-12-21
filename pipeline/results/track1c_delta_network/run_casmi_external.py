"""Run the SINGLE locked external CASMI check (`casmi2022_transfer`, `casmi2017`) for Track 1C (`batch_delta_net`).

Strictly requires `--reviewer-pass-record` containing `VERDICT: PASS` (enforced via `judge.enforce_casmi_guard`).
Zero tuning, zero parameter changes: uses locked `BDN.RECOMMENDED_CONFIG` directly on live `wave_d_s4_t1a`
ranked outputs, treating each CASMI dataset strictly as one isolated batch (zero cross-dataset links).
Writes all intermediate and ranked files ONLY to this worktree's `OUT/casmi_external/`.

Usage:
  nice -n 10 .venv/bin/python -I pipeline/results/track1c_delta_network/run_casmi_external.py \
      --datasets casmi2022_transfer,casmi2017 \
      --reviewer-pass-record pipeline/results/track1c_delta_network/reviewer_pass_record.md \
      --processes 6 --threads 6
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline import config as CFG
from pipeline.evaluation import judge
from pipeline.formula import stage as formula_stage
from pipeline.formula_rank import stage as formula_rank_stage
from pipeline.formula_to_isomer import stage as formula_to_isomer_stage
from pipeline.formula_to_isomer.index import KEYS_FILE
from pipeline.isomer_rank import analogue as A
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import score as S
from pipeline.isomer_rank import stage as isomer_rank_stage
from pipeline.paths import INPUTS, OUT
from pipeline.spectra import stage as spectra_stage

INDEX_DIR = INPUTS / "formula_to_isomer" / "index"
REFERENCE_DIR = INPUTS / "isomer_rank" / "reference"


def _apply_t1c_to_ranked_dir(
    base_dir: Path,
    out_dir: Path,
    sp_map: dict[str, list[tuple]],
    ds: str,
    mode: str,
) -> dict:
    """Apply locked `BDN.RECOMMENDED_CONFIG` to a live `wave_d_s4_t1a` `ranked.parquet` strictly as one isolated batch."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(base_dir / "ranked.parquet")
    mols = df["molecule_id"].astype(str).drop_duplicates().tolist()
    mol_to_idx = {m: i for i, m in enumerate(mols)}
    mol_arr = df["molecule_id"].astype(str).map(mol_to_idx).to_numpy(np.int32)
    tot = df["score"].to_numpy(np.float64)
    frank = df["formula_rank"].to_numpy(np.int32)
    keys = df["key"].astype(str).to_numpy()
    smiles = df["smiles"].astype(str).to_numpy()
    fk = df["formula_key"].to_numpy()
    promoted = df["promoted"].to_numpy(bool)
    lib_cos = df["library_cosine"].to_numpy(np.float64)

    # Preserve exact wave_d_s4_t1a promotion mask (already respects e180 high_gate=0.90 & cutoff=0.75)
    if mode == "nolib" or not promoted.any():
        lib_sim_eff = None
        lib_cut_eff = 0.75
    else:
        lib_sim_eff = np.where(promoted, lib_cos, np.nan)
        lib_cut_eff = 0.0

    # Sanity check: identity score reproduces exact baseline order
    perm_id, _ = S.order(mol_arr, np.nan_to_num(tot, nan=-1e9), frank, lib_sim_eff, lib_cut_eff)
    assert np.array_equal(mol_arr[perm_id], mol_arr), "Identity order changed molecule grouping"

    spectra = [sp_map.get(m, []) for m in mols]
    tot_new, info = BDN.apply_batch_delta_network(
        mol_arr=mol_arr,
        n_mol=len(mols),
        mol_ids=mols,
        tot=tot,
        frank=frank,
        keys=keys,
        smiles=smiles,
        formula_key=fk,
        spectra=spectra,
        lib_sim=lib_sim_eff,
        lib_cut=lib_cut_eff,
        batch_ids=None,  # strictly this CASMI dataset as one isolated batch
        config=BDN.RECOMMENDED_CONFIG,
    )

    perm_new, prom_new = S.order(mol_arr, np.nan_to_num(tot_new, nan=-1e9), frank, lib_sim_eff, lib_cut_eff)
    df_new = df.iloc[perm_new].copy()
    df_new["score"] = tot_new[perm_new]
    df_new["promoted"] = prom_new[perm_new]
    # Recompute 1-based rank per molecule
    pm = mol_arr[perm_new]
    starts = np.searchsorted(pm, np.arange(len(mols)))
    ranks = np.arange(len(perm_new), dtype=np.int32) - starts[pm] + 1
    df_new["rank"] = ranks

    pq.write_table(pa.Table.from_pandas(df_new, preserve_index=False), out_dir / "ranked.parquet")
    if (base_dir / "molecules.parquet").is_file():
        shutil.copy2(base_dir / "molecules.parquet", out_dir / "molecules.parquet")
    rec = {
        "dataset": ds,
        "mode": mode,
        "source_base": str(base_dir),
        "config": BDN.RECOMMENDED_CONFIG.__dict__,
        "stats": info,
    }
    (out_dir / "record.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True, help="comma-separated CASMI datasets (casmi2022_transfer,casmi2017)")
    ap.add_argument("--reviewer-pass-record", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, default=OUT / "casmi_external")
    ap.add_argument("--processes", type=int, default=6)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    judge.enforce_casmi_guard(ds_list, casmi_locked=True, reviewer_pass_record=args.reviewer_pass_record)

    t1a_cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a")
    f_kw = t1a_cfg.to_formula_kwargs()
    fr_kw = t1a_cfg.to_formula_rank_kwargs()
    iso_kw = t1a_cfg.to_isomer_kwargs()

    out_root = Path(args.out_root)
    t_all = time.time()

    for ds in ds_list:
        t_ds = time.time()
        print(f"\n================ {ds} (LOCKED EXTERNAL CHECK: wave_d_s4_t1a + Track 1C) ================", flush=True)
        eval_run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        ds_prep = out_root / "prep" / ds
        cand_dir = ds_prep / "formula_to_isomer"
        cleaned_dir = ds_prep / "spectra"
        if not (cand_dir / "record.json").is_file():
            src_cleaned = eval_run_dir / "spectra" / "spectra.parquet"
            spectra_stage.run(src_cleaned, cleaned_dir, "cleaned")
            formula_stage.run(cleaned_dir, ds_prep / "formula", processes=args.processes, **f_kw)
            formula_rank_stage.run(
                ds_prep / "formula",
                cleaned_dir,
                ds_prep / "formula_rank",
                restrict_to=Path(INDEX_DIR) / KEYS_FILE,
                processes=args.processes,
                **fr_kw,
            )
            formula_to_isomer_stage.run(ds_prep / "formula_rank", cand_dir, index=INDEX_DIR, **iso_kw)
        else:
            print(f"  reusing prepared candidates: {cand_dir}", flush=True)

        hide_noref = eval_run_dir / "hide_noref.parquet"
        hide_twins = eval_run_dir / "hide_twins.parquet"
        g_pos_cache = out_root / "glacier_cache" / ds / "pos"
        g_neg_cache = out_root / "glacier_cache" / ds / "neg"

        base_nr = out_root / "base_noref" / ds
        base_tw = out_root / "base_twins" / ds
        base_nl = out_root / "base_nolib" / ds
        if not ((base_nr / "record.json").is_file() and (base_tw / "record.json").is_file() and (base_nl / "record.json").is_file()):
            print(f"  running live isomer_rank [wave_d_s4_t1a] for {ds}...", flush=True)
            isomer_rank_stage.run(
                cand_dir,
                cleaned_dir,
                base_nr,
                reference=REFERENCE_DIR,
                hide=hide_noref,
                profile=t1a_cfg,
                glacier_pos_cache=g_pos_cache,
                glacier_neg_cache=g_neg_cache,
                threads=args.threads,
                processes=args.processes,
                extra_hides={
                    "twins": (hide_twins, base_tw),
                    "nolib": (False, base_nl),
                },
            )
        else:
            print(f"  reusing live wave_d_s4_t1a baseline for {ds}", flush=True)

        # Load cleaned spectra for this CASMI dataset ONLY (isolated batch)
        sp_df = pd.read_parquet(
            eval_run_dir / "spectra" / "spectra.parquet",
            columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "adduct", "precursor_mz"],
        )
        sp_map = A.molecule_spectra(sp_df)

        for mode, bdir in (("noref", base_nr), ("twins", base_tw), ("nolib", base_nl)):
            t1c_dir = out_root / f"t1c_{mode}" / ds
            info = _apply_t1c_to_ranked_dir(bdir, t1c_dir, sp_map, ds, mode)
            print(f"  applied Track 1C [{ds} {mode}]: {info}", flush=True)

        print(f"  finished {ds} in {time.time() - t_ds:.1f} s", flush=True)

    print(f"\nLocked external CASMI run complete in {time.time() - t_all:.1f} s -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
