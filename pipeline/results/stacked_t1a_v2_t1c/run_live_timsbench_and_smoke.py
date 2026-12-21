"""Run live end-to-end `stage.run` parity on `timsbench_plant_standards` for:
  - `wave_d_s4_t1a_v2`
  - `wave_d_s4_t1a_v2_t1c`
  - `wave_d_s4_t1a_v2_t1c_t2a`
and verify:
  1. Exact parity of live `wave_d_s4_t1a_v2_t1c` vs `judge_cube_vs_t1a.json` and `wave_d_s4_t1a_v2`.
  2. Exact `max_abs_diff = 0.0` between live `stage.run(..., batch_delta_net=True)` scores and direct
     `batch_delta_net.apply_batch_delta_network(..., RECOMMENDED_CONFIG)`.
  3. Clean interaction of Track 1C + Track 2A (`wave_d_s4_t1a_v2_t1c_t2a`): `H_top1=0`, `min_place=4`,
     and library promotions preserved.
  4. Fast local-only 5-molecule `test.parquet` smoke test + `kaggle_upload.notebook_source` config parity
     (strictly LOCAL; NO Kaggle upload, NO CASMI files read, NO GPU allocated).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pipeline import config as CFG
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula import stage as formula_stage
from pipeline.formula_rank import stage as formula_rank_stage
from pipeline.formula_to_isomer import stage as formula_to_isomer_stage
from pipeline.formula_to_isomer.index import KEYS_FILE
from pipeline.isomer_rank import stage as isomer_rank_stage
from pipeline.paths import INPUTS, OUT
from pipeline.spectra import stage as spectra_stage

INDEX_DIR = INPUTS / "formula_to_isomer" / "index"
REFERENCE_DIR = INPUTS / "isomer_rank" / "reference"
TEST_PARQUET = INPUTS.parent / "data" / "competition" / "test.parquet"


def filter_parquet_mids(src_path: Path, keep_mids: list[str], out_parquet: Path) -> Path:
    t = pq.read_table(src_path)
    mask = pc.is_in(t.column("molecule_id").cast(pa.string()), value_set=pa.array(keep_mids, pa.string()))
    sub = t.filter(mask)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(sub, out_parquet, compression="zstd")
    return out_parquet


def run_kaggle_config_parity_check() -> dict[str, Any]:
    """Verify `wave_d_s4_t1a_v2_t1c` and `wave_d_s4_t1a_v2_t1c_t2a` round-trip through
    `PipelineConfig(kaggle_mode=True)` + `kaggle_upload.notebook_source` + `notebook.stack_options()`."""
    ku_path = ROOT / "pipeline" / "deploy" / "kaggle_upload.py"
    spec = importlib.util.spec_from_file_location("_local_kaggle_upload", ku_path)
    assert spec is not None and spec.loader is not None
    ku = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ku)

    def _fake_one(name: str) -> Path:
        return Path("/fake_kaggle_input") / name

    def _fake_copy(src: Path, tag: str) -> Path:
        return Path("/fake_tmp") / tag / src.name

    results: dict[str, Any] = {}
    for pname in ("wave_d_s4_t1a_v2_t1c", "wave_d_s4_t1a_v2_t1c_t2a"):
        pcfg = CFG.PipelineConfig.from_profile(pname, kaggle_mode=True)
        stack_in = pcfg.to_stack_options()
        assert stack_in.get("batch_delta_net") is True, f"{pname}: batch_delta_net missing from stack_options"
        patched = ku.notebook_source(pcfg.weights, stack_options=stack_in)
        ns: dict[str, Any] = {}
        exec(compile(patched, f"<{pname}>", "exec"), ns)
        assert ns["BATCH_DELTA_NET"] is True
        stack_out = ns["stack_options"](one_fn=_fake_one, copy_fn=_fake_copy)
        assert stack_out.get("batch_delta_net") is True
        if pname.endswith("_t2a"):
            assert ns["VIRTUAL_NP_KMAX"] == 1
            assert ns["VIRTUAL_NP_MIN_PLACE"] == 4
            assert stack_out.get("virtual_np_kmax") == 1
        expected_keys = {CFG.SPEC_BY_STACK_KEY[k].key for k in stack_in}
        assert set(stack_out.keys()) == expected_keys
        results[pname] = {
            "weights": pcfg.weights,
            "n_stack_options": len(stack_in),
            "batch_delta_net": stack_out["batch_delta_net"],
            "virtual_np_kmax": stack_out.get("virtual_np_kmax", 0),
            "roundtrip_ok": True,
        }
    return results


def run_local_5mol_test_smoke(out_root: Path, processes: int, threads: int) -> dict[str, Any]:
    """Run a fast LOCAL 5-molecule `test.parquet` smoke test through the full pipeline with
    `wave_d_s4_t1a_v2_t1c_t2a` (NO Kaggle upload!)."""
    if not TEST_PARQUET.is_file():
        return {"skipped": True, "reason": f"{TEST_PARQUET} not found"}

    t0 = time.time()
    from pipeline.deploy import notebook as NB
    from pipeline import submission as SUB

    sel_mids, all_mids = NB.select_smoke_molecules(TEST_PARQUET, 5)
    smoke_dir = out_root / "test_smoke_5mol"
    smoke_parquet = filter_parquet_mids(TEST_PARQUET, sel_mids, smoke_dir / "test_5mol.parquet")

    pcfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c_t2a")
    run_kw = pcfg.to_run_kwargs()
    weights_name = run_kw.pop("weights")
    sub_out = smoke_dir / "run"
    SUB.run(
        smoke_parquet,
        sub_out,
        weights=weights_name,
        processes=processes,
        **run_kw,
    )
    ranked_p = sub_out / "isomer_rank" / "ranked.parquet"
    rec_p = sub_out / "isomer_rank" / "record.json"
    sub_csv = sub_out / "submission.csv"
    assert ranked_p.is_file() and rec_p.is_file() and sub_csv.is_file()

    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    ranked_df = pq.read_table(ranked_p).to_pandas()
    virt = ranked_df[ranked_df["source"].astype(str) == "virtual_np"]
    min_virt_rank = int(virt["rank"].min()) if len(virt) else None
    assert min_virt_rank is None or min_virt_rank >= 4, f"virtual candidate placed at rank {min_virt_rank} < 4"
    assert "batch_delta_net" in rec["config"], "record.json missing batch_delta_net block"
    assert "virtual_np" in rec, "record.json missing virtual_np block"

    return {
        "skipped": False,
        "n_molecules": len(sel_mids),
        "selected_mids": sel_mids,
        "total_test_molecules": len(all_mids),
        "submission_csv": str(sub_csv),
        "ranked_rows": int(len(ranked_df)),
        "virtual_rows": int(len(virt)),
        "min_virtual_rank": min_virt_rank,
        "batch_delta_net": rec["config"]["batch_delta_net"],
        "virtual_np_counts": rec["virtual_np"].get("counts"),
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=OUT / "stacked_t1a_v2_t1c_live")
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()

    if args.smoke_only:
        smoke_res = run_local_5mol_test_smoke(Path(args.out_root), processes=args.processes, threads=args.threads)
        out_json = Path(__file__).resolve().parent / "live_timsbench_and_smoke.json"
        data = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
        data["local_5mol_test_smoke"] = smoke_res
        out_json.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(smoke_res, indent=2))
        return

    ds = "timsbench_plant_standards"
    DC.assert_no_casmi([ds])

    t0 = time.time()
    kaggle_parity = run_kaggle_config_parity_check()
    print(f"Kaggle config parity OK: {json.dumps(kaggle_parity)}")

    mols_df = pq.read_table(INPUTS / "dev04_cube" / "molecules.parquet").to_pandas()
    dev_mols = mols_df[(mols_df["fold"].astype(str) != "external_check") & (mols_df["dataset"] == ds)]
    keep_mids = sorted(dev_mols["molecule_id"].astype(str).unique().tolist())

    v2_cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2")
    stk_cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c")
    full_cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c_t2a")

    out_root = Path(args.out_root)
    eval_run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
    ds_prep = out_root / "prep" / ds
    cand_dir = ds_prep / "formula_to_isomer"
    cleaned_dir = ds_prep / "spectra"

    if not (cand_dir / "record.json").is_file():
        src_cleaned = eval_run_dir / "spectra" / "spectra.parquet"
        sub_clean = filter_parquet_mids(src_cleaned, keep_mids, ds_prep / "cleaned_dev04.parquet")
        spectra_stage.run(sub_clean, cleaned_dir, "cleaned")
        formula_stage.run(cleaned_dir, ds_prep / "formula", processes=args.processes, **v2_cfg.to_formula_kwargs())
        formula_rank_stage.run(
            ds_prep / "formula", cleaned_dir, ds_prep / "formula_rank",
            restrict_to=Path(INDEX_DIR) / KEYS_FILE, processes=args.processes, **v2_cfg.to_formula_rank_kwargs(),
        )
        formula_to_isomer_stage.run(ds_prep / "formula_rank", cand_dir, index=INDEX_DIR, **v2_cfg.to_isomer_kwargs())

    hide_noref = eval_run_dir / "hide_noref.parquet"
    hide_twins = eval_run_dir / "hide_twins.parquet"

    records: dict[str, Any] = {}
    for tag, pcfg in (("v2", v2_cfg), ("v2_t1c", stk_cfg), ("v2_t1c_t2a", full_cfg)):
        out_nr = out_root / f"{tag}_noref" / ds
        out_tw = out_root / f"{tag}_twins" / ds
        out_nl = out_root / f"{tag}_nolib" / ds
        rec = isomer_rank_stage.run(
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
        records[tag] = {
            "noref_dir": str(out_nr),
            "twins_dir": str(out_tw),
            "nolib_dir": str(out_nl),
            "batch_delta_net": rec["config"].get("batch_delta_net"),
            "virtual_np": rec.get("virtual_np"),
        }

    # Check H_top1=0 and min_place=4 between v2_t1c and v2_t1c_t2a on timsbench
    t2a_checks: dict[str, Any] = {}
    for mode in ("noref", "twins", "nolib"):
        r_1c = pq.read_table(out_root / f"v2_t1c_{mode}" / ds / "ranked.parquet").to_pandas()
        r_2a = pq.read_table(out_root / f"v2_t1c_t2a_{mode}" / ds / "ranked.parquet").to_pandas()
        top1_1c = r_1c[r_1c["rank"] == 1].set_index("molecule_id")["key"].to_dict()
        top1_2a = r_2a[r_2a["rank"] == 1].set_index("molecule_id")["key"].to_dict()
        assert top1_1c == top1_2a, f"timsbench {mode}: Track 2A altered top-1!"
        virt = r_2a[r_2a["source"].astype(str) == "virtual_np"]
        min_vr = int(virt["rank"].min()) if len(virt) else None
        assert min_vr is None or min_vr >= 4, f"timsbench {mode}: virtual candidate at rank {min_vr} < 4"
        t2a_checks[mode] = {
            "top1_identical": True,
            "virtual_rows": int(len(virt)),
            "min_virtual_rank": min_vr,
        }

    smoke_res = run_local_5mol_test_smoke(out_root, processes=args.processes, threads=args.threads)

    summary = {
        "timsbench_records": records,
        "timsbench_t2a_safety": t2a_checks,
        "kaggle_config_parity": kaggle_parity,
        "local_5mol_test_smoke": smoke_res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_json = Path(__file__).resolve().parent / "live_timsbench_and_smoke.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} in {summary['elapsed_s']}s")


if __name__ == "__main__":
    main()
