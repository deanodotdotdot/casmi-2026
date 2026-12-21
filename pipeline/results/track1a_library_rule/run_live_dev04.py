"""Run live Wave D + S4 baseline vs Track 1A (`wave_d_s4_t1a`) on dev folds 0-4 across all 4 dev datasets.

Uses `stage.run(..., extra_hides=...)` for `noref`, `twins`, `nolib` in one pass per profile, reading shared
GLACIER/FLARE/ICEBERG caches read-only from `/home/dean/mass-spec/build/` and writing outputs strictly inside
this worktree's `build/t1a_live/`. Never reads CASMI or `fold == 'external_check'`.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pipeline import config as CFG
from pipeline.evaluation import catalog, dev04_cube as DC
from pipeline.formula import stage as formula_stage
from pipeline.formula_rank import stage as formula_rank_stage
from pipeline.formula_to_isomer import stage as formula_to_isomer_stage
from pipeline.formula_to_isomer.index import KEYS_FILE
from pipeline.isomer_rank import stage as isomer_rank_stage
from pipeline.paths import INPUTS, OUT
INDEX_DIR = INPUTS / "formula_to_isomer" / "index"
REFERENCE_DIR = INPUTS / "isomer_rank" / "reference"
from pipeline.spectra import stage as spectra_stage


def filter_raw_spectra(raw_path: Path, keep_mids: list[str], out_parquet: Path) -> Path:
    t = pq.read_table(raw_path)
    mask = pc.is_in(t.column("molecule_id").cast(pa.string()), value_set=pa.array(keep_mids, pa.string()))
    sub = t.filter(mask)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(sub, out_parquet, compression="zstd")
    return out_parquet


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=OUT / "t1a_live")
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--datasets", default=",".join(DC.DEV_DATASETS))
    args = ap.parse_args()

    ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    DC.assert_no_casmi(ds_list)

    mols_df = pq.read_table(INPUTS / "dev04_cube" / "molecules.parquet").to_pandas()
    dev_mols = mols_df[mols_df["fold"].astype(str) != "external_check"]

    base_cfg = CFG.PipelineConfig.from_profile("wave_d_s4")
    t1a_cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a")

    f_kw = base_cfg.to_formula_kwargs()
    fr_kw = base_cfg.to_formula_rank_kwargs()
    iso_kw = base_cfg.to_isomer_kwargs()

    out_root = Path(args.out_root)
    t_all = time.time()

    for ds in ds_list:
        t_ds = time.time()
        keep_mids = sorted(dev_mols.loc[dev_mols["dataset"] == ds, "molecule_id"].astype(str).unique().tolist())
        print(f"\n================ {ds} ({len(keep_mids):,} dev04 molecules) ================", flush=True)

        eval_run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        ds_prep = out_root / "prep" / ds
        cand_dir = ds_prep / "formula_to_isomer"
        cleaned_dir = ds_prep / "spectra"
        if not (cand_dir / "record.json").is_file():
            src_cleaned = eval_run_dir / "spectra" / "spectra.parquet"
            sub_clean = filter_raw_spectra(src_cleaned, keep_mids, ds_prep / "cleaned_dev04.parquet")
            spectra_stage.run(sub_clean, cleaned_dir, "cleaned")
            formula_stage.run(cleaned_dir, ds_prep / "formula", processes=args.processes, **f_kw)
            formula_rank_stage.run(
                ds_prep / "formula", cleaned_dir, ds_prep / "formula_rank",
                restrict_to=Path(INDEX_DIR) / KEYS_FILE, processes=args.processes, **fr_kw,
            )
            formula_to_isomer_stage.run(ds_prep / "formula_rank", cand_dir, index=INDEX_DIR, **iso_kw)
        else:
            print(f"  reusing prepared candidates: {cand_dir}", flush=True)

        hide_noref = eval_run_dir / "hide_noref.parquet"
        hide_twins = eval_run_dir / "hide_twins.parquet"

        for tag, pcfg in (("base", base_cfg), ("t1a", t1a_cfg)):
            out_nr = out_root / f"{tag}_noref" / ds
            out_tw = out_root / f"{tag}_twins" / ds
            out_nl = out_root / f"{tag}_nolib" / ds
            if (out_nr / "record.json").is_file() and (out_tw / "record.json").is_file() and (out_nl / "record.json").is_file():
                print(f"  reusing {tag} outputs for {ds}", flush=True)
                continue
            print(f"  running live isomer_rank [{tag}] ({pcfg.profile_name}) for {ds}...", flush=True)
            isomer_rank_stage.run(
                cand_dir,
                cleaned_dir,
                out_nr,
                reference=REFERENCE_DIR,
                hide=hide_noref,
                profile=pcfg,
                threads=args.threads,
                processes=args.processes,
                extra_hides={
                    "twins": (hide_twins, out_tw),
                    "nolib": (False, out_nl),
                },
            )
        print(f"  finished {ds} in {time.time() - t_ds:.1f} s", flush=True)

    print(f"\nAll datasets complete in {time.time() - t_all:.1f} s -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
