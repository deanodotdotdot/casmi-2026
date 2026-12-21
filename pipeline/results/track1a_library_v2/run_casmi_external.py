"""Run the ONE locked external check (`casmi2022_transfer`, `casmi2017`) for `wave_d_s4_t1a` vs `wave_d_s4_t1a_v2`.

Strictly requires `--reviewer-pass-record` containing `VERDICT: PASS`. Uses local worktree GLACIER caches under
`OUT/casmi_external/` so `v2` reuses `t1a`'s simulated spectra with 100% cache hit while never writing to main's `build/`.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import config as CFG
from pipeline.evaluation import judge
from pipeline.formula import stage as formula_stage
from pipeline.formula_rank import stage as formula_rank_stage
from pipeline.formula_to_isomer import stage as formula_to_isomer_stage
from pipeline.formula_to_isomer.index import KEYS_FILE
from pipeline.isomer_rank import stage as isomer_rank_stage
from pipeline.paths import INPUTS, OUT
from pipeline.spectra import stage as spectra_stage

INDEX_DIR = INPUTS / "formula_to_isomer" / "index"
REFERENCE_DIR = INPUTS / "isomer_rank" / "reference"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True, help="comma-separated CASMI datasets (casmi2022_transfer, casmi2017)")
    ap.add_argument("--reviewer-pass-record", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, default=OUT / "casmi_external")
    ap.add_argument("--processes", type=int, default=6)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    judge.enforce_casmi_guard(ds_list, casmi_locked=True, reviewer_pass_record=args.reviewer_pass_record)

    t1a_cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a")
    v2_cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2")

    f_kw = t1a_cfg.to_formula_kwargs()
    fr_kw = t1a_cfg.to_formula_rank_kwargs()
    iso_kw = t1a_cfg.to_isomer_kwargs()

    out_root = Path(args.out_root)
    t_all = time.time()

    for ds in ds_list:
        t_ds = time.time()
        print(f"\n================ {ds} (LOCKED EXTERNAL CHECK) ================", flush=True)
        eval_run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        ds_prep = out_root / "prep" / ds
        cand_dir = ds_prep / "formula_to_isomer"
        cleaned_dir = ds_prep / "spectra"
        if not (cand_dir / "record.json").is_file():
            src_cleaned = eval_run_dir / "spectra" / "spectra.parquet"
            spectra_stage.run(src_cleaned, cleaned_dir, "cleaned")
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
        g_pos_cache = out_root / "glacier_cache" / ds / "pos"
        g_neg_cache = out_root / "glacier_cache" / ds / "neg"

        for tag, pcfg in (("t1a", t1a_cfg), ("v2", v2_cfg)):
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
                glacier_pos_cache=g_pos_cache,
                glacier_neg_cache=g_neg_cache,
                threads=args.threads,
                processes=args.processes,
                extra_hides={
                    "twins": (hide_twins, out_tw),
                    "nolib": (False, out_nl),
                },
            )
        print(f"  finished {ds} in {time.time() - t_ds:.1f} s", flush=True)

    print(f"\nExternal CASMI run complete in {time.time() - t_all:.1f} s -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
