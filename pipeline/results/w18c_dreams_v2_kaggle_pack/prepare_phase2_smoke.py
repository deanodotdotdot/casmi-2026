#!/usr/bin/env python3
"""Prepare exact Phase 2 live 16-molecule GPU stage.py smoke assets (0 CU local prep).

Builds:
  1. An exact formula-sliced `formula_to_isomer/index/` (`< 50 MB`) preserving ALL 2,857,800 sorted
     `formula_keys.npy` (so `known_formula_keys=idx.keys` in `deep_reach_stage.py` is 100% identical
     to the full 9.5 GB index!) plus the exact full `index.arrow` rows for every formula key in
     `gpu_smoke_16mol/{candidates,formulas}.parquet` and every formula within +/-0.05 Da of any
     of the 16 smoke molecules' neutral masses.
  2. Clears hardcoded local `index.path` in `gpu_smoke_16mol/formula_to_isomer/record.json` so
     `deep_reach_stage.py` resolves `INDEX_DIR = $MASS_SPEC_INPUTS/formula_to_isomer/index`.
  3. Repacks `stage_ref_small.tar.zst` (including the exact sliced `formula_to_isomer/index/`) and
     `stage_models_p2.tar` (including the clean `embedding_model.ckpt` + `ms2deepscore_v4.pt` +
     `ms2ds_v4_settings.json` + `dreams_ana_v2_config.json`) so Phase 2 skips Pool C embedding
     completely and runs ONLY the 4-arm 16-mol live GPU `stage.py` smoke!
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clean.adducts import ADDUCTS, norm_adduct  # noqa: E402
from pipeline.formula import rules  # noqa: E402
from pipeline.formula_to_isomer.index import INDEX_FILE, KEYS_FILE, RECORD_FILE, SCHEMA, STARTS_FILE  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

WORK_DIR = OUT / "w18c_dreams_v2_kaggle_pack"
STAGE_DIR = WORK_DIR / "staging"
SMOKE_DIR = STAGE_DIR / "gpu_smoke_16mol"
MINI_IDX_DIR = STAGE_DIR / "mini_formula_index"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_exact_mini_index() -> dict[str, int]:
    t0 = time.time()
    if MINI_IDX_DIR.exists():
        shutil.rmtree(MINI_IDX_DIR)
    MINI_IDX_DIR.mkdir(parents=True, exist_ok=True)

    full_idx = Index(INPUTS / "formula_to_isomer" / "index")
    c_fks = set(pq.read_table(SMOKE_DIR / "formula_to_isomer" / "candidates.parquet", columns=["formula_key"]).column("formula_key").to_pylist())
    f_fks = set(pq.read_table(SMOKE_DIR / "formula_to_isomer" / "formulas.parquet", columns=["formula_key"]).column("formula_key").to_pylist())
    want_fks: set[int] = {int(x) for x in (c_fks | f_fks)}

    # Also add all formulas in the index within +/-0.05 Da of any smoke molecule's neutral mass
    spec_df = pd.read_parquet(SMOKE_DIR / "spectra.parquet", columns=["adduct", "precursor_mz"])
    nmasses: list[float] = []
    for ad_raw, prec in zip(spec_df["adduct"].astype(str), spec_df["precursor_mz"]):
        ad = norm_adduct(ad_raw) or ad_raw.strip()
        z, nm, shift = ADDUCTS.get(ad, (0, 0, 0.0))
        if nm == 1 and abs(z) == 1 and pd.notna(prec) and float(prec) > 0:
            nmasses.append(float(prec) - shift)
    nm_arr = np.unique(np.round(np.asarray(nmasses, dtype=np.float64), 3))

    all_keys = full_idx.keys
    # Compute exact mass of all index keys (vectorized unpack of u64-C7H11N7O7P6S6F6Cl6Br4I4-v1)
    counts = rules.unpack_keys(all_keys) if hasattr(rules, "unpack_keys") else None
    if counts is not None:
        masses = counts.astype(np.float64) @ rules.MASSES
        for m in nm_arr:
            hits = np.flatnonzero(np.abs(masses - m) <= 0.05)
            for hi in hits.tolist():
                want_fks.add(int(all_keys[hi]))

    want_sorted = np.array(sorted(want_fks), dtype=np.uint64)
    spans = full_idx.spans(want_sorted)

    # Build new starts array preserving ALL 2,857,800 formula keys
    new_starts = np.zeros(len(all_keys) + 1, dtype=np.int64)
    slices: list[pa.Table] = []
    pos_map = np.searchsorted(all_keys, want_sorted)
    lengths_by_pos: dict[int, int] = {}
    for fk, pos, (a, b) in zip(want_sorted.tolist(), pos_map.tolist(), spans.tolist()):
        if pos < len(all_keys) and int(all_keys[pos]) == fk and b > a:
            lengths_by_pos[pos] = b - a
            slices.append(full_idx.table.slice(a, b - a))

    # Order slices strictly in all_keys order!
    ordered_pos = sorted(lengths_by_pos.keys())
    ordered_slices: list[pa.Table] = []
    cur = 0
    pos_set = set(ordered_pos)
    for pi in range(len(all_keys)):
        new_starts[pi] = cur
        if pi in pos_set:
            a, b = full_idx.span(int(all_keys[pi]))
            ordered_slices.append(full_idx.table.slice(a, b - a))
            cur += (b - a)
    new_starts[len(all_keys)] = cur

    tbl = pa.concat_tables(ordered_slices).combine_chunks() if ordered_slices else SCHEMA.empty_table()
    assert tbl.num_rows == cur and tbl.schema == SCHEMA

    np.save(MINI_IDX_DIR / KEYS_FILE, all_keys)
    np.save(MINI_IDX_DIR / STARTS_FILE, new_starts)
    with pa.OSFile(str(MINI_IDX_DIR / INDEX_FILE), "wb") as sink:
        with pa.ipc.new_file(sink, SCHEMA) as writer:
            writer.write_table(tbl)
    shutil.copy2(INPUTS / "formula_to_isomer" / "index" / RECORD_FILE, MINI_IDX_DIR / RECORD_FILE)

    # Verify via lookup.Index!
    chk = Index(MINI_IDX_DIR)
    assert len(chk.keys) == len(all_keys) and chk.table.num_rows == cur
    for fk in list(want_sorted[:20]):
        assert chk.entries(int(fk)).num_rows == full_idx.entries(int(fk)).num_rows
    del chk

    # Clear hardcoded local index path & wire relative upstream formula_rank/formula records
    fr_src = INPUTS / "evaluation_runs" / "enveda_natural_products" / "up_to_3_spectra" / "formula_rank" / "record.json"
    f_src = INPUTS / "evaluation_runs" / "enveda_natural_products" / "up_to_3_spectra" / "formula" / "record.json"
    (SMOKE_DIR / "formula_rank").mkdir(parents=True, exist_ok=True)
    (SMOKE_DIR / "formula").mkdir(parents=True, exist_ok=True)
    shutil.copy2(f_src, SMOKE_DIR / "formula" / "record.json")
    fr_rec = json.loads(fr_src.read_text(encoding="utf-8"))
    if isinstance(fr_rec.get("input"), dict):
        fr_rec["input"]["formulas"] = "build/gpu_smoke_16mol/formula"
    (SMOKE_DIR / "formula_rank" / "record.json").write_text(json.dumps(fr_rec, indent=1) + "\n", encoding="utf-8")

    rec_p = SMOKE_DIR / "formula_to_isomer" / "record.json"
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    if isinstance(rec.get("index"), dict):
        rec["index"].pop("path", None)
    if isinstance(rec.get("input"), dict):
        rec["input"]["scores"] = "build/gpu_smoke_16mol/formula_rank"
    rec_p.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")

    sz_mb = sum(p.stat().st_size for p in MINI_IDX_DIR.iterdir() if p.is_file()) / (1024 * 1024)
    log(
        f"Built exact mini formula index: {len(ordered_pos):,} populated formulas / {len(all_keys):,} total keys, "
        f"{cur:,} rows, {sz_mb:.1f} MB in {time.time() - t0:.1f}s"
    )
    return {"populated_formulas": len(ordered_pos), "total_keys": len(all_keys), "rows": cur}


def repack_phase2_tarballs() -> None:
    t0 = time.time()
    # 1. stage_ref_small_p2.tar.zst (reference + analogue + obtainable + small files + mini formula index + gpu_smoke_16mol)
    ref_zst = STAGE_DIR / "stage_ref_small_p2.tar.zst"
    ref_tmp = STAGE_DIR / "_stage_ref_small_p2.tar"
    entries: list[tuple[Path, str]] = []
    for p in sorted((INPUTS / "isomer_rank" / "reference").iterdir()):
        if p.is_file() and p.name != "dataset-metadata.json":
            entries.append((p, f"isomer_rank/reference/{p.name}"))
    for name in ("structures.parquet", "structures.json"):
        entries.append((INPUTS / "isomer_rank" / "analogue" / name, f"isomer_rank/analogue/{name}"))
    entries.append((INPUTS / "isomer_rank" / "coconut_obtainable.parquet", "isomer_rank/coconut_obtainable.parquet"))
    entries.append((INPUTS / "isomer_rank" / "e180_only_keys.npy", "isomer_rank/e180_only_keys.npy"))
    entries.append((INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet", "track1_w9g_metasci_timstof/metasci_clean.parquet"))
    entries.append((INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json", "track2_mmp_edit/coconut_mmp_lib.json"))
    for p in sorted((INPUTS / "track2_reach_v3_placement" / "production_specialist_live_tiered").iterdir()):
        if p.is_file():
            entries.append((p, f"track2_reach_v3_placement/production_specialist_live_tiered/{p.name}"))
    for p in sorted((INPUTS / "track2_w12_idea36_parent_shift" / "production_specialist_v1_shift").iterdir()):
        if p.is_file():
            entries.append((p, f"track2_w12_idea36_parent_shift/production_specialist_v1_shift/{p.name}"))
    entries.append((INPUTS / "orth_anacross" / "ref_structs_v1.parquet", "orth_anacross/ref_structs_v1.parquet"))
    entries.append((INPUTS / "orth_anacross" / "ref_meta.npz", "orth_anacross/ref_meta.npz"))
    entries.append((INPUTS / "w18b_c2a_idf_modcos_ana" / "idf_tables.npz", "w18b_c2a_idf_modcos_ana/idf_tables.npz"))
    for p in sorted(MINI_IDX_DIR.iterdir()):
        if p.is_file():
            entries.append((p, f"formula_to_isomer/index/{p.name}"))
    for p in sorted(SMOKE_DIR.rglob("*")):
        if p.is_file():
            entries.append((p, f"gpu_smoke_16mol/{p.relative_to(SMOKE_DIR).as_posix()}"))

    with tarfile.open(ref_tmp, "w") as tf:
        for src_p, arc in entries:
            assert src_p.is_file(), f"Missing: {src_p}"
            tf.add(src_p, arcname=arc)
    subprocess.run(["zstd", "-3", "-T0", "-f", str(ref_tmp), "-o", str(ref_zst)], check=True)
    ref_tmp.unlink(missing_ok=True)
    log(f"Built {ref_zst.name} ({ref_zst.stat().st_size / (1024 * 1024):.1f} MB in {time.time() - t0:.1f}s)")

    # 2. stage_models_p2.tar (0.494 models + clean DreaMS ckpt + MS2DS2 ckpt + settings + config)
    t1 = time.time()
    models_tar = STAGE_DIR / "stage_models_p2.tar"
    model_entries: list[tuple[Path, str]] = [
        (INPUTS / "isomer_rank" / "ranker" / "sim67.pt", "isomer_rank/ranker/sim67.pt"),
        (INPUTS / "isomer_rank" / "ranker" / "sim67.record.json", "isomer_rank/ranker/sim67.record.json"),
        (INPUTS / "isomer_rank" / "ranker" / "final30B.pt", "isomer_rank/ranker/final30B.pt"),
        (INPUTS / "isomer_rank" / "ranker" / "final30B.record.json", "isomer_rank/ranker/final30B.record.json"),
        (INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_A_best_ema.pt", "isomer_rank/ranker/ranker_v2_v2_A_best_ema.pt"),
        (INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt", "isomer_rank/ranker/ranker_v2_v2_B_best_ema.pt"),
        (INPUTS / "glacier" / "s3_arm3_v2.pt", "glacier/s3_arm3_v2.pt"),
        (INPUTS / "glacier" / "s3_neg_v2.pt", "glacier/s3_neg_v2.pt"),
        (INPUTS / "flare" / "flare_v1_last.pt", "flare/flare_v1_last.pt"),
        (INPUTS / "flare" / "flare_v2_ema.pt", "flare/flare_v2_ema.pt"),
        (INPUTS / "iceberg" / "iceberg_timstof_inten_best.pt", "iceberg/iceberg_timstof_inten_best.pt"),
        (INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt", "w13c1_subformula_v2/w13c1_subformula_v2_last.pt"),
        (INPUTS / "orth_anacross" / "anacross_seed1.pt", "orth_anacross/anacross_seed1.pt"),
        (INPUTS / "orth_anacross" / "anacross_seed2.pt", "orth_anacross/anacross_seed2.pt"),
        (INPUTS / "w12_coconut_glacier_parents" / "coconut_glacier_parents.parquet", "w12_coconut_glacier_parents/coconut_glacier_parents.parquet"),
        # DreaMS-Ana v2 pack assets (extracted into /content/pack_out later or symlinked/moved)
        (WORK_DIR / "embedding_model.ckpt", "dreams_ana_pack/embedding_model.ckpt"),
        (WORK_DIR / "ms2deepscore_v4.pt", "dreams_ana_pack/ms2deepscore_v4.pt"),
        (WORK_DIR / "ms2ds_v4_settings.json", "dreams_ana_pack/ms2ds_v4_settings.json"),
        (WORK_DIR / "dreams_ana_v2_config.json", "dreams_ana_pack/dreams_ana_v2_config.json"),
    ]
    with tarfile.open(models_tar, "w") as tf:
        for src_p, arc in model_entries:
            assert src_p.is_file(), f"Missing: {src_p}"
            tf.add(src_p, arcname=arc)
    log(f"Built {models_tar.name} ({models_tar.stat().st_size / (1024 * 1024):.1f} MB in {time.time() - t1:.1f}s)")


def main() -> None:
    build_exact_mini_index()
    repack_phase2_tarballs()


if __name__ == "__main__":
    main()
