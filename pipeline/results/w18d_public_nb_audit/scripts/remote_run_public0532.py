"""Run the chosen 0.532 public pipeline (`cosmorin/how-to-reach-silver-casmi26-0-532-reproduction`) faithfully on Colab GPU.

Executes every code cell of the exact unmodified `.ipynb` under `/kaggle/input` and `/kaggle/working`
with `KAGGLE_IS_COMPETITION_RERUN=1` (`IS_RERUN=True`, `SHOW=False`), saving:
  - Stage-by-stage `submission.csv` snapshots across all 10 major pipeline layers
  - Final 0.532 `submission.csv`
  - `frozen_candidate_evidence.parquet`, `pc_lists.json`, `eng_lists.json`, `c2a` & `neon17` audits
  - Clean `raw` (exact competition reference libraries), `twins` (Enveda cross-instrument: `enveda-np-examples`
    removed from `train.parquet`), and `noref` (eval `inchikey14`s masked from ALL 4 reference libraries:
    `train.parquet`, `extlib-gnps-full`, `MassBank-harmonized`, and `np-knowledge-table/external_reference_spectra`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ORIG_COMP = Path("/content/orig/comp")
ORIG_PUB = Path("/content/orig/pub")
EVAL_ROOT = Path("/content/eval_sets")
NB_PATH = Path("/content/public_0532.ipynb")
KAGGLE_IN = Path("/content/k_in")
KAGGLE_WORK = Path("/kaggle/working")
OUT_ROOT = Path("/content/preds/public0532")
MASKED_CACHE = Path("/content/masked_refs_cache")

# Milestone cells (0-based indices into `cosmorin/how-to-reach-silver-casmi26-0-532-reproduction.ipynb`)
# Let's snapshot submission.csv after each milestone code cell for full waterfall attribution!
SNAPSHOT_AFTER_CELL = {
    10: "01_base0465_plus_dual_neural",
    11: "02_physical_metfrag",
    14: "03_v8_mass_docprior_k14",
    15: "04_molnet_n1c",
    16: "05_molnet_dl1",
    17: "06_dual_mode_mass_sync",
    18: "07_extlib_gnps_massbank",
    19: "08_p5_tail",
    20: "09_fr3to25",
    21: "10_aprior",
    22: "11_uniq",
    23: "12_npx",
    24: "13_npf",
    25: "14_e180x",
    33: "15_analog_nb12",
    35: "16_vt0_47m_and_vt_analog",
    37: "17_e160_overlay_an2_6model",
    39: "18_strat_weak_rollback",
    40: "19_c2a_rank1_swap_0531",
    41: "20_neon17_12model_0532_final",
}


def log(msg: str) -> None:
    print(f"[pub0532 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_eval_keys(eval_dir: Path) -> set[str]:
    p = eval_dir / "eval_keys.txt"
    return {line.strip() for line in p.read_text().splitlines() if line.strip()}


def _build_masked_refs(ds_name: str, mode: str, eval_dir: Path) -> dict[str, Path]:
    """Create mode-specific views of the 4 reference spectral sources without mutating `/content/orig`."""
    if mode == "raw":
        return {
            "train_parquet": ORIG_COMP / "train.parquet",
            "extlib_dir": ORIG_PUB / "casmi26-extlib-gnps-full",
            "massbank_dir": ORIG_PUB / "casmi-2026-spectral-library-massbankharmonized",
            "nptable_dir": ORIG_PUB / "casmi26-natural-product-knowledge-table",
        }

    eval_keys = _load_eval_keys(eval_dir)
    cache_dir = MASKED_CACHE / f"{ds_name}__{mode}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    done_marker = cache_dir / ".ready"

    tr_out = cache_dir / "train.parquet"
    ext_dir_out = cache_dir / "casmi26-extlib-gnps-full"
    mb_dir_out = cache_dir / "casmi-2026-spectral-library-massbankharmonized"
    np_dir_out = cache_dir / "casmi26-natural-product-knowledge-table"

    if done_marker.is_file():
        return {
            "train_parquet": tr_out,
            "extlib_dir": ext_dir_out,
            "massbank_dir": mb_dir_out,
            "nptable_dir": np_dir_out,
        }

    t0 = time.time()
    # 1. Filter train.parquet
    log(f"[{ds_name}|{mode}] Filtering train.parquet ({len(eval_keys)} eval keys)...")
    import pyarrow as pa
    import pyarrow.compute as pc

    pf = pq.ParquetFile(ORIG_COMP / "train.parquet")
    writer = None
    kept_rows = 0
    dropped_rows = 0
    key_pa = pa.array(sorted(eval_keys))
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg)
        if mode == "twins":
            # For Enveda cross-instrument twins: strip ONLY the eval query copies from enveda-np-examples
            # (leaving non-eval enveda-np-examples rows so NPX's >=50 gate behaves identically to noref)
            is_env_ex = pc.equal(tbl["ingest_lib"], "enveda-np-examples")
            is_eval_k = pc.fill_null(pc.is_in(tbl["inchikey14"], value_set=key_pa), False)
            mask = pc.invert(pc.and_(is_env_ex, is_eval_k))
        elif mode == "noref":
            mask = pc.invert(pc.is_in(tbl["inchikey14"], value_set=key_pa))
            mask = pc.fill_null(mask, True)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        sub = tbl.filter(mask)
        kept_rows += len(sub)
        dropped_rows += len(tbl) - len(sub)
        if writer is None:
            writer = pq.ParquetWriter(tr_out, tbl.schema, compression="snappy")
        if len(sub) > 0:
            writer.write_table(sub)
    if writer is not None:
        writer.close()
    log(f"  train.parquet filtered: kept={kept_rows:,}, dropped={dropped_rows:,} ({time.time()-t0:.1f}s)")

    # 2. Mask extlib-gnps-full (keep row index alignment with ext_mz.npy & ext_in.npy by marking masked rows!)
    if ext_dir_out.exists():
        shutil.rmtree(ext_dir_out)
    ext_dir_out.mkdir(parents=True, exist_ok=True)
    src_ext = ORIG_PUB / "casmi26-extlib-gnps-full"
    for item in src_ext.iterdir():
        if item.name == "ext_meta.parquet":
            df = pd.read_parquet(item)
            if mode == "noref" and "inchikey14" in df.columns:
                hit = df["inchikey14"].astype(str).isin(eval_keys)
                if "source_library" in df.columns:
                    df.loc[hit, "source_library"] = "NIST_MASKED_EVAL"
                if "exact_mass" in df.columns:
                    df.loc[hit, "exact_mass"] = -1.0
                df.loc[hit, "precursor_mz"] = -999.0
                log(f"  extlib-gnps-full masked rows: {int(hit.sum()):,}")
            df.to_parquet(ext_dir_out / item.name, index=False)
        else:
            os.symlink(item, ext_dir_out / item.name)

    # 3. Mask MassBank harmonized (mark matching rows is_casmi_subset=True so Cell 18 cleanly skips them)
    if mb_dir_out.exists():
        shutil.rmtree(mb_dir_out)
    mb_dir_out.mkdir(parents=True, exist_ok=True)
    src_mb = ORIG_PUB / "casmi-2026-spectral-library-massbankharmonized"
    for item in src_mb.iterdir():
        if item.name == "spectra.parquet" and mode == "noref":
            df = pd.read_parquet(item)
            # Determine ik14 from inchikey column or smiles
            if "inchikey14" in df.columns:
                hit = df["inchikey14"].astype(str).str[:14].isin(eval_keys)
            elif "inchikey" in df.columns:
                hit = df["inchikey"].astype(str).str[:14].isin(eval_keys)
            else:
                from rdkit import Chem, RDLogger
                RDLogger.DisableLog("rdApp.*")
                smi_hit = set()
                for s in df["smiles"].dropna().unique():
                    m = Chem.MolFromSmiles(str(s))
                    if m is not None:
                        ik = Chem.MolToInchiKey(m)
                        if ik and ik[:14] in eval_keys:
                            smi_hit.add(s)
                hit = df["smiles"].isin(smi_hit)
            df.loc[hit, "is_casmi_subset"] = True
            log(f"  massbank-harmonized masked rows: {int(hit.sum()):,}")
            df.to_parquet(mb_dir_out / item.name, index=False)
        else:
            os.symlink(item, mb_dir_out / item.name)

    # 4. Mask np-knowledge-table external_reference_spectra (used by Frozen Cell 36!)
    if np_dir_out.exists():
        shutil.rmtree(np_dir_out)
    np_dir_out.mkdir(parents=True, exist_ok=True)
    src_np = ORIG_PUB / "casmi26-natural-product-knowledge-table"
    for item in src_np.iterdir():
        if item.is_dir() and "external" in item.name.lower() and mode == "noref":
            sub_out = np_dir_out / item.name
            sub_out.mkdir(parents=True, exist_ok=True)
            for f in item.iterdir():
                if f.suffix == ".parquet":
                    df = pd.read_parquet(f)
                    hit = pd.Series(False, index=df.index)
                    for col in ("inchikey14", "ik14", "scorer_key", "key"):
                        if col in df.columns:
                            hit |= df[col].astype(str).str[:14].isin(eval_keys)
                    if hit.any():
                        log(f"  np-knowledge-table/{item.name}/{f.name} masked rows: {int(hit.sum()):,}")
                    df[~hit].to_parquet(sub_out / f.name, index=False)
                else:
                    os.symlink(f, sub_out / f.name)
        else:
            os.symlink(item, np_dir_out / item.name)

    done_marker.write_text("ok\n")
    return {
        "train_parquet": tr_out,
        "extlib_dir": ext_dir_out,
        "massbank_dir": mb_dir_out,
        "nptable_dir": np_dir_out,
    }


def _mirror_dir_with_file_symlinks(src: Path, dst: Path) -> None:
    """Create real dirs under `dst`; symlink binary files and remap `/kaggle/input` in `.py` files."""
    dst.mkdir(parents=True, exist_ok=True)
    kin = str(KAGGLE_IN)
    for root, dirs, files in os.walk(src, followlinks=True):
        rel = Path(root).relative_to(src)
        cur_dst = dst / rel
        cur_dst.mkdir(parents=True, exist_ok=True)
        for fn in files:
            s = Path(root) / fn
            t = cur_dst / fn
            if t.exists() or t.is_symlink():
                continue
            if fn.endswith(".py"):
                txt = s.read_text(errors="replace")
                if "/kaggle/input" in txt:
                    t.write_text(txt.replace("/kaggle/input", kin))
                    continue
            os.symlink(s.resolve(), t)


def _unpack_and_remap_cell(src: str, idx: int) -> str:
    """Verify original hash on compressed cells, unpack, and remap `/kaggle/input` -> `/content/k_in`."""
    import base64, lzma, re, zlib
    kin = str(KAGGLE_IN)
    if "_v66ag_body = _v66ag_lz.decompress(_v66ag_b64.b85decode(" in src:
        m = re.search(r"_v66ag_body\s*=\s*_v66ag_lz\.decompress\(_v66ag_b64\.b85decode\('([^']+)'\)\)", src)
        mh = re.search(r"hexdigest\(\)\s*==\s*'([0-9a-f]{64})'", src)
        if m is not None:
            body = lzma.decompress(base64.b85decode(m.group(1)))
            if mh is not None:
                assert hashlib.sha256(body).hexdigest() == mh.group(1), f"SHA256 mismatch in cell {idx}"
            return body.decode("utf-8").replace("/kaggle/input", kin)
    if "_E160_CELL35_Z = '" in src:
        m = re.search(r"_E160_CELL35_Z\s*=\s*'([^']+)'", src)
        assert m is not None, f"Failed to parse zlib payload in cell {idx}"
        body = zlib.decompress(base64.b64decode(m.group(1))).decode("utf-8")
        return body.replace("/kaggle/input", kin)
    return src.replace("/kaggle/input", kin)


def _clear_dir(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for child in list(d.iterdir()):
        if child.is_symlink() or child.is_file():
            child.unlink()
        elif child.is_dir():
            shutil.rmtree(child)


def mount_kaggle_input(ds_name: str, mode: str, eval_dir: Path) -> list[str]:
    """Populate clean `/kaggle/input` with exact competition + 24 public datasets + v80 kernel.

    Returns the full denominator `sample_ids` list (including any 0-spectra molecules).
    If `sample_submission.csv` contains 0-spectra molecules absent from `test.parquet` (e.g.
    `ev-08845653671037ac` in CASMI 2022), mounts a spectra-present `sample_submission.csv` so
    `frozen_0465` preflight `assert set(sample.molecule_id) == set(ids)` succeeds, and the
    caller pads those 0-spectra rows back with `"C"` (MRR=0, matching `remote_run_ours.py`).
    """
    _clear_dir(KAGGLE_IN)

    refs = _build_masked_refs(ds_name, mode, eval_dir)

    # Competition folder
    comp = KAGGLE_IN / "enveda-CASMI26-molecule-id-mass-spectra"
    comp.mkdir(parents=True, exist_ok=True)
    os.symlink(eval_dir / "test.parquet", comp / "test.parquet")
    full_sample = pd.read_csv(eval_dir / "sample_submission.csv", dtype=str)
    full_ids = full_sample["molecule_id"].tolist()
    test_ids = set(pd.read_parquet(eval_dir / "test.parquet", columns=["molecule_id"])["molecule_id"].astype(str))
    missing_ids = [m for m in full_ids if m not in test_ids]
    if missing_ids:
        log(f"[{ds_name}|{mode}] Filtering {len(missing_ids)} zero-spectra mol(s) from mounted sample_submission.csv: {missing_ids}")
        active_sample = full_sample[full_sample["molecule_id"].isin(test_ids)].reset_index(drop=True)
        active_sample.to_csv(comp / "sample_submission.csv", index=False)
    else:
        os.symlink(eval_dir / "sample_submission.csv", comp / "sample_submission.csv")
    os.symlink(refs["train_parquet"], comp / "train.parquet")

    overrides = {
        "casmi26-extlib-gnps-full": refs["extlib_dir"],
        "casmi-2026-spectral-library-massbankharmonized": refs["massbank_dir"],
        "casmi26-natural-product-knowledge-table": refs["nptable_dir"],
    }
    for d in sorted(ORIG_PUB.iterdir()):
        if not d.is_dir():
            continue
        target = overrides.get(d.name, d)
        _mirror_dir_with_file_symlinks(target, KAGGLE_IN / d.name)
    return full_ids


def _save_reindexed_submission(src_csv: Path, dst_csv: Path, full_ids: list[str]) -> None:
    df = pd.read_csv(src_csv, dtype=str, keep_default_na=False)
    if df["molecule_id"].tolist() == full_ids:
        shutil.copy2(src_csv, dst_csv)
        return
    m = dict(zip(df["molecule_id"].astype(str), df["smiles"].astype(str)))
    rows = [{"molecule_id": mid, "smiles": m.get(mid, "C")} for mid in full_ids]
    pd.DataFrame(rows).to_csv(dst_csv, index=False)


def run_one(ds_name: str, mode: str, pc_workers: int = 4) -> None:
    eval_dir = EVAL_ROOT / ds_name
    out_dir = OUT_ROOT / f"{ds_name}__{mode}"
    if (out_dir / "submission.csv").is_file() and (out_dir / "run_summary.json").is_file():
        log(f"[{ds_name}|{mode}] Already complete, skipping.")
        return

    t0 = time.time()
    full_ids = mount_kaggle_input(ds_name, mode, eval_dir)

    # Clean /kaggle/working completely (required by runner.py assert!)
    _clear_dir(KAGGLE_WORK)
    os.chdir(KAGGLE_WORK)

    # Clean output stage directory
    snap_dir = out_dir / "stage_snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    # Force competition rerun behavior (exact hidden-test path: IS_RERUN=True, SHOW=False, no 12-mol smoke cap)
    os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "1"
    os.environ["PYTHONHASHSEED"] = "0"

    nb = json.loads(NB_PATH.read_text())
    scope: dict = {"__name__": "__main__"}
    cell_timings: list[dict] = []
    stage_files: dict[str, str] = {}

    log(f"=== START Public 0.532 on {ds_name} ({mode}, pc_workers={pc_workers}) ===")
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        # Skip pure matplotlib figure cells (cells 4, 5, 6, 27, 28, 29, 30, 31) — they guard on SHOW=False anyway
        tc = time.time()
        try:
            eff_src = _unpack_and_remap_cell(src, idx)
            exec(compile(eff_src, f"cosmorin_0532_cell_{idx:02d}", "exec"), scope)
            # After cell 07 defines FROZEN_B64 & FROZEN_SHA256, verify original SHA and remap /kaggle/input inside FROZEN_B64
            if idx == 7 and "FROZEN_B64" in scope and "FROZEN_SHA256" in scope:
                import base64
                raw_fr = base64.b64decode(scope["FROZEN_B64"])
                assert hashlib.sha256(raw_fr).hexdigest() == scope["FROZEN_SHA256"], "Original FROZEN_SHA256 mismatch!"
                remapped_txt = raw_fr.decode("utf-8").replace("/kaggle/input", str(KAGGLE_IN))
                if pc_workers != 4:
                    old_arg = "'/kaggle/working/pc_lists.json', '4']"
                    new_arg = f"'/kaggle/working/pc_lists.json', '{int(pc_workers)}']"
                    if old_arg in remapped_txt:
                        remapped_txt = remapped_txt.replace(old_arg, new_arg, 1)
                        log(f"  Set pc_runner worker pool to {pc_workers} (bit-identical imap_unordered)")
                remapped_fr = remapped_txt.encode("utf-8")
                scope["FROZEN_B64"] = base64.b64encode(remapped_fr).decode("ascii")
                scope["FROZEN_SHA256"] = hashlib.sha256(remapped_fr).hexdigest()
                log(f"  Verified original FROZEN_SHA256 and remapped /kaggle/input -> {KAGGLE_IN}")
            dt = round(time.time() - tc, 2)
            cell_timings.append({"cell": idx, "seconds": dt, "status": "ok"})
            if dt >= 2.0 or idx in SNAPSHOT_AFTER_CELL:
                log(f"  [{ds_name}|{mode}] cell {idx:02d} DONE in {dt:.1f}s")
        except Exception as exc:
            dt = round(time.time() - tc, 2)
            tb = traceback.format_exc()
            cell_timings.append({"cell": idx, "seconds": dt, "status": f"ERROR: {type(exc).__name__}: {exc}"})
            log(f"  [{ds_name}|{mode}] cell {idx:02d} FAILED in {dt:.1f}s: {exc}\n{tb[-1500:]}")
            # Save partial diagnostics before raising
            (out_dir / "cell_timings_failed.json").write_text(json.dumps(cell_timings, indent=2) + "\n")
            raise

        # Snapshot submission.csv after milestone cells
        if idx in SNAPSHOT_AFTER_CELL:
            sub_p = KAGGLE_WORK / "submission.csv"
            if sub_p.is_file():
                sname = SNAPSHOT_AFTER_CELL[idx]
                dst = snap_dir / f"{sname}.csv"
                _save_reindexed_submission(sub_p, dst, full_ids)
                stage_files[sname] = hashlib.sha256(dst.read_bytes()).hexdigest()[:16]

    # Save final submission.csv and key forensic diagnostic files from /kaggle/working
    final_sub = KAGGLE_WORK / "submission.csv"
    assert final_sub.is_file(), f"Final submission.csv missing for {ds_name}|{mode}!"
    _save_reindexed_submission(final_sub, out_dir / "submission.csv", full_ids)

    for diag_fn in (
        "frozen_candidate_evidence.parquet",
        "effective_query_spectra.parquet",
        "submission_baseline0465.csv",
        "submission_pre_overlay.csv",
        "pc_lists.json",
        "eng_lists.json",
        "execution_receipt.json",
        "000-v66ag-proof.json",
        "c2_real_audit.json",
        "neon17_audit.json",
    ):
        src_p = KAGGLE_WORK / diag_fn
        if src_p.is_file():
            shutil.copy2(src_p, out_dir / diag_fn)

    # Also capture any JSON audit files emitted by late cells (e160, c2, neon17, vt, analog, extlib, etc.)
    audits_dir = out_dir / "working_audits"
    audits_dir.mkdir(exist_ok=True)
    for p in KAGGLE_WORK.glob("*.json"):
        if p.stat().st_size <= 20_000_000 and p.name not in ("pc_lists.json", "eng_lists.json"):
            shutil.copy2(p, audits_dir / p.name)

    total_s = round(time.time() - t0, 1)
    summary = {
        "dataset": ds_name,
        "mode": mode,
        "total_seconds": total_s,
        "n_cells_executed": len(cell_timings),
        "stage_snapshots": stage_files,
        "cell_timings": cell_timings,
        "final_sha256": hashlib.sha256((out_dir / "submission.csv").read_bytes()).hexdigest(),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log(f"=== COMPLETE Public 0.532 on {ds_name} ({mode}) in {total_s:.1f}s ({total_s/60:.1f} min) ===")


def main() -> None:
    import subprocess
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="", help="Comma-separated ds:mode pairs, e.g. timsbench:raw,timsbench:noref")
    ap.add_argument("--single", default="", help="Run a single ds:mode pair in-process")
    ap.add_argument("--pc-workers", type=int, default=4, help="Worker count for bit-identical pc_runner.py pool")
    args = ap.parse_args()
    if args.single:
        ds_name, mode = args.single.split(":", 1)
        run_one(ds_name.strip(), mode.strip(), pc_workers=args.pc_workers)
        return
    for item in [x.strip() for x in args.runs.split(",") if x.strip()]:
        log(f"Launching isolated subprocess for {item}...")
        subprocess.run([sys.executable, __file__, "--single", item, "--pc-workers", str(args.pc_workers)], check=True)
    log("PUBLIC0532_ALL_DONE")


if __name__ == "__main__":
    main()
