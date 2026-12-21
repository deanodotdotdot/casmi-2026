#!/usr/bin/env python3
"""Local 0-CU preparation for Wave 18C Workstream B (DreaMS-Ana v2 Kaggle Pack + 16-mol GPU Smoke).

Does all local CPU/network work BEFORE allocating any Colab GPU:
  1. Downloads & MD5/SHA-256-verifies DreaMS (`embedding_model.ckpt`) and MS2DeepScore 2 v4
     (`ms2deepscore_v4.pt`, `ms2ds_v4_settings.json`), strips Lightning Adam optimizer states from
     DreaMS into a pure `weights_only=True` fp32 inference checkpoint (`~332 MB` vs `1,241 MB`),
     and verifies bit-exact (`max_abs_diff == 0.0`, `min_cos == 1.0`) parity on 8 real Enveda scans.
  2. Verifies Exp 1 & Exp 6 read-only build assets (SHA-256) and packs:
       - `staging/pool_ab_slim.npz`: Pool A (`real_pos`, `real_neg`) + Pool B (`pool_b_pos`, `pool_b_neg`)
         with fixed-width byte strings (`allow_pickle=False` verified).
       - `staging/pool_c_embed_pack.npz`: Pool C (`419,221` pos + `419,221` neg) spectra + metadata +
         73 repaired timsbench parity scans + exact verified `offline_scales`.
  3. Builds the 16-molecule multi-scan (`up_to_16`) Enveda (12) + TIMS Bench (4) `dev04` live
     `stage.py` smoke tree (`staging/gpu_smoke_16mol/`), repairing `timsbench` `up_to_16` adducts
     via `acquisitions.parquet` (44/44 exact match vs `up_to_3`), with ZERO CASMI / ZERO `sealed_1_3`.
  4. Packs the exact `0.494` (`w15_0492_anacross`) + `Exp 8` (`idf_tables.npz`) runtime assets into
     compact tarballs for the single Colab L4 session.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clean.adducts import ADDUCTS, norm_adduct  # noqa: E402
from pipeline.dreams_ana import models as MDL  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

EXP1_ROOT = Path("/home/dean/mass-spec-w18-c2a-dreams-ana/build/w18_c2a_dreams_ana")
EXP6_ROOT = Path("/home/dean/mass-spec-w18b-c2a-dreams-ana-v2/build/w18b_c2a_dreams_ana_v2")

WORK_DIR = OUT / "w18c_dreams_v2_kaggle_pack"
STAGE_DIR = WORK_DIR / "staging"
REC_DIR = ROOT / "pipeline" / "results" / "w18c_dreams_v2_kaggle_pack" / "records"

CHECKPOINTS = {
    "dreams_emb": {
        "urls": [
            "https://huggingface.co/roman-bushuiev/DreaMS/resolve/main/embedding_model.ckpt",
            "https://zenodo.org/records/10997887/files/embedding_model.ckpt?download=1",
        ],
        "expected_md5": "4f6913c242b219b75e667dd1ed5add59",
        "expected_sha256": "630ba2e5fd0d2ac288fe32772ed73f9bc7d0f4c45759490cc856a96087dd12f4",
    },
    "ms2ds_v4": {
        "urls": [
            "https://zenodo.org/records/17826815/files/ms2deepscore_model.pt?download=1",
        ],
        "expected_md5": "2150e186969862e276287b2b958b9273",
        "expected_sha256": "d62426d95a0d167f638643a90ea09ccb6d7f4340be7588bc8e65a052f46cd6f0",
    },
    "ms2ds_settings": {
        "urls": [
            "https://zenodo.org/records/17826815/files/settings.json?download=1",
        ],
        "expected_md5": "518d5479e50ac9f7bc91b7baa7b49136",
        "expected_sha256": "f760fad9f72dcb75ae35fad2797ab2a4b3c556cbcb0dcfc1d157799b13082d65",
    },
}

# 16 multi-scan dev04 molecules for live GPU stage.py smoke (12 Enveda + 4 TIMS Bench; ZERO CASMI / ZERO sealed_1_3)
SMOKE_16_ENVEDA: tuple[str, ...] = (
    # 7 multi-scan dual-polarity (incl. Exp 6 parity anchors + multi-formula)
    "ev-063458a3cb126738",  # 6p/2n, 30 formulas
    "ev-0837142fe3333c30",  # 5p/5n
    "ev-094a8dcf313cf975",  # 5p/2n
    "ev-cb06a61b40c49d88",  # 10p/3n
    "ev-295891ed5a641c01",  # 4p/8n
    "ev-5bb8fff1f725d171",  # 5p/7n
    "ev-b261856a0ef0c738",  # 7p/5n
    # 3 multi-scan pos-only
    "ev-fac230b6c31838b1",  # 9p/0n
    "ev-349c999c540bb1f8",  # 7p/0n
    "ev-0676489579f48737",  # 5p/0n
    # 2 multi-scan neg-only
    "ev-f69ec44121aecf5c",  # 0p/5n
    "ev-03653726e405c630",  # 0p/3n
)
SMOKE_16_TIMS: tuple[str, ...] = (
    # 2 multi-scan dual-polarity
    "ev-d2220b60ee7a63d7",  # 11p/2n
    "ev-2a7dad58ce8ed0e3",  # 3p/2n
    # 2 multi-scan pos-only
    "ev-17db81917eaeb260",  # 7p/0n
    "ev-eb20b0f246017b35",  # 7p/0n
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def hash_file(path: Path) -> tuple[str, str, int]:
    h_md5 = hashlib.md5()
    h_sha = hashlib.sha256()
    nbytes = 0
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h_md5.update(blk)
            h_sha.update(blk)
            nbytes += len(blk)
    return h_md5.hexdigest(), h_sha.hexdigest(), nbytes


def download_checked(urls: list[str], dst: Path, expected_md5: str, expected_sha256: str) -> dict[str, Any]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 100:
        md5, sha, sz = hash_file(dst)
        if md5 == expected_md5 and sha == expected_sha256:
            log(f"  reusing verified {dst.name} ({sz / (1024 * 1024):.2f} MB, sha256={sha[:12]})")
            return {"url": "cached", "bytes": sz, "md5": md5, "sha256": sha}
        dst.unlink(missing_ok=True)
    last_err = None
    for url in urls:
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        tmp.unlink(missing_ok=True)
        t0 = time.time()
        log(f"  downloading {dst.name} from {url} ...")
        try:
            subprocess.run(
                ["curl", "-fSL", "--retry", "3", "--retry-delay", "3", "--connect-timeout", "30", "-o", str(tmp), url],
                check=True,
                timeout=900,
            )
            md5, sha, sz = hash_file(tmp)
            if md5 != expected_md5:
                raise RuntimeError(f"MD5 mismatch for {url}: got {md5}, expected {expected_md5}")
            if sha != expected_sha256:
                raise RuntimeError(f"SHA256 mismatch for {url}: got {sha}, expected {expected_sha256}")
            tmp.replace(dst)
            log(f"  downloaded {dst.name} ({sz / (1024 * 1024):.2f} MB in {time.time() - t0:.1f}s, sha256={sha[:16]})")
            return {"url": url, "bytes": sz, "md5": md5, "sha256": sha}
        except Exception as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
            log(f"  download failed from {url}: {exc}")
    raise RuntimeError(f"Failed to download {dst.name}: {last_err}")


def _to_ascii_bytes(vals: list[str] | np.ndarray) -> np.ndarray:
    arr = [str(v) for v in vals]
    max_len = max((len(s.encode("ascii")) for s in arr), default=1)
    max_len = max(max_len, 1)
    return np.array([s.encode("ascii") for s in arr], dtype=f"S{max_len}")


def _write_mixed_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write allow_pickle=False .npz with ZIP_STORED for `*__emb` and ZIP_DEFLATED for metadata/peaks."""
    tmp = path.with_suffix(".npz.tmp")
    tmp.unlink(missing_ok=True)
    try:
        with zipfile.ZipFile(tmp, "w", allowZip64=True) as zf:
            for key, arr in arrays.items():
                ct = zipfile.ZIP_STORED if key.endswith("__emb") else zipfile.ZIP_DEFLATED
                zi = zipfile.ZipInfo(filename=f"{key}.npy", date_time=(2026, 12, 11, 0, 0, 0))
                zi.compress_type = ct
                with zf.open(zi, "w", force_zip64=True) as fh:
                    np.lib.format.write_array(fh, np.asanyarray(arr), allow_pickle=False)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def prepare_checkpoints() -> dict[str, Any]:
    log("=== [1/4] Preparing verified weights_only=True checkpoints ===")
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    # 1a. MS2DeepScore 2 v4 + settings.json (exact Zenodo files)
    ms_ckpt = WORK_DIR / "ms2deepscore_v4.pt"
    ms_set = WORK_DIR / "ms2ds_v4_settings.json"
    dl_ms = download_checked(
        CHECKPOINTS["ms2ds_v4"]["urls"],
        ms_ckpt,
        CHECKPOINTS["ms2ds_v4"]["expected_md5"],
        CHECKPOINTS["ms2ds_v4"]["expected_sha256"],
    )
    dl_set = download_checked(
        CHECKPOINTS["ms2ds_settings"]["urls"],
        ms_set,
        CHECKPOINTS["ms2ds_settings"]["expected_md5"],
        CHECKPOINTS["ms2ds_settings"]["expected_sha256"],
    )
    m_ms, info_ms = MDL.load_ms2ds_model(ms_ckpt, ms_set, torch.device("cpu"))
    assert info_ms["loaded_keys"] == 4 and not info_ms["dropped_keys"]
    del m_ms
    log(f"  verified ms2deepscore_v4.pt safe load (loaded_keys={info_ms['loaded_keys']})")

    # 1b. DreaMS embedding_model.ckpt -> strip optimizer states into pure fp32 weights_only=True checkpoint
    dreams_clean = WORK_DIR / "embedding_model.ckpt"
    dreams_rec_cache = STAGE_DIR / "dreams_ckpt_prep.json"
    if dreams_clean.is_file() and dreams_rec_cache.is_file():
        rec_d = json.loads(dreams_rec_cache.read_text(encoding="utf-8"))
        _, cur_sha, cur_sz = hash_file(dreams_clean)
        if cur_sha == rec_d["clean_sha256"] and cur_sz == rec_d["clean_bytes"]:
            # Re-verify pure native torch.load(weights_only=True) with ZERO safe_globals!
            raw_loaded = torch.load(str(dreams_clean), map_location="cpu", weights_only=True)
            assert isinstance(raw_loaded, dict) and "state_dict" in raw_loaded
            del raw_loaded
            log(f"  reusing verified clean inference-only {dreams_clean.name} ({cur_sz / (1024 * 1024):.1f} MB, sha256={cur_sha[:12]})")
            return {
                "embedding_model.ckpt": rec_d,
                "ms2deepscore_v4.pt": dl_ms,
                "ms2ds_v4_settings.json": dl_set,
            }

    raw_tmp = STAGE_DIR / "_raw_dreams_embedding_model.ckpt"
    dl_raw = download_checked(
        CHECKPOINTS["dreams_emb"]["urls"],
        raw_tmp,
        CHECKPOINTS["dreams_emb"]["expected_md5"],
        CHECKPOINTS["dreams_emb"]["expected_sha256"],
    )
    d_args, d_state = MDL.read_dreams_ckpt_safe(raw_tmp)
    m_raw = MDL.DreamsEmbeddingModel(d_args).eval()
    linfo_raw = m_raw.load_contrastive_state(d_state)
    del d_state

    clean_payload = {
        "schema_version": "dreams_embedding_inference_fp32/v1",
        "source_raw_sha256": dl_raw["sha256"],
        "source_raw_md5": dl_raw["md5"],
        "hyper_parameters": {"args": dict(d_args)},
        "state_dict": {k: v.detach().cpu().contiguous() for k, v in m_raw.state_dict().items()},
    }
    tmp_out = dreams_clean.with_suffix(".ckpt.tmp")
    torch.save(clean_payload, tmp_out)
    tmp_out.replace(dreams_clean)

    # Verify native torch.load(weights_only=True) with ZERO safe_globals!
    native_obj = torch.load(str(dreams_clean), map_location="cpu", weights_only=True)
    assert isinstance(native_obj, dict) and len(native_obj["state_dict"]) == linfo_raw["loaded_keys"]
    del native_obj

    # Verify bit-exact 0.0 diff vs raw checkpoint on 8 real Enveda positive spectra!
    ev_spec = pq.read_table(
        Path(catalog.entry("enveda_natural_products")["dir"]) / "queries" / "up_to_16_spectra.parquet",
        columns=["adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
    ).to_pandas()
    pos_rows = ev_spec[ev_spec["adduct"].astype(str).str.endswith("+")].head(8)
    specs = [
        (np.asarray(r["ms2_mzs"], dtype=np.float32), np.asarray(r["ms2_normalized_intensities"], dtype=np.float32), float(r["precursor_mz"]))
        for _, r in pos_rows.iterrows()
    ]
    m_clean, linfo_clean = MDL.load_dreams_model(dreams_clean, torch.device("cpu"))
    e_raw = MDL.embed_dreams_spectra(m_raw, specs, torch.device("cpu"))
    e_clean = MDL.embed_dreams_spectra(m_clean, specs, torch.device("cpu"))
    max_diff = float(np.max(np.abs(e_raw - e_clean)))
    min_cos = float(np.min(np.sum(e_raw * e_clean, axis=1)))
    assert max_diff == 0.0 and min_cos >= 0.999999, f"Clean DreaMS parity failed: max_diff={max_diff}, min_cos={min_cos}"
    del m_raw, m_clean
    raw_tmp.unlink(missing_ok=True)

    c_md5, c_sha, c_sz = hash_file(dreams_clean)
    rec_d = {
        "source_raw_bytes": dl_raw["bytes"],
        "source_raw_md5": dl_raw["md5"],
        "source_raw_sha256": dl_raw["sha256"],
        "clean_bytes": c_sz,
        "clean_md5": c_md5,
        "clean_sha256": c_sha,
        "loaded_keys": linfo_clean["loaded_keys"],
        "native_weights_only_zero_safe_globals": True,
        "parity_vs_raw_8_enveda_max_abs_diff": max_diff,
        "parity_vs_raw_8_enveda_min_cos": min_cos,
    }
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    dreams_rec_cache.write_text(json.dumps(rec_d, indent=2) + "\n", encoding="utf-8")
    log(
        f"  exported clean inference-only embedding_model.ckpt ({c_sz / (1024 * 1024):.1f} MB vs "
        f"{dl_raw['bytes'] / (1024 * 1024):.1f} MB raw, max_diff={max_diff}, sha256={c_sha[:16]})"
    )
    return {
        "embedding_model.ckpt": rec_d,
        "ms2deepscore_v4.pt": dl_ms,
        "ms2ds_v4_settings.json": dl_set,
    }


def build_pool_ab_and_c_packs() -> dict[str, Any]:
    log("=== [2/4] Building Pool A+B slim int8 pack & Pool C Colab embed pack ===")
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    ab_path = STAGE_DIR / "pool_ab_slim.npz"
    pc_path = STAGE_DIR / "pool_c_embed_pack.npz"

    # Load verified offline scales from Exp 6
    scales_doc = json.loads((EXP6_ROOT / "offline_scales.json").read_text(encoding="utf-8"))
    scales = scales_doc["scales"]
    assert float(scales_doc["recomputed_vs_npz_max_abs_diff"]) < 1e-5

    # Pool A (read-only from Exp 1 + INPUTS)
    rs = pq.read_table(INPUTS / "orth_anacross" / "ref_structs_v1.parquet", columns=["key", "smiles"]).to_pandas()
    key_to_smi = dict(zip(rs["key"].astype(str), rs["smiles"].fillna("").astype(str)))
    rfp1 = np.load(EXP1_ROOT / "fps" / "ref_multiscale_fps.npz", allow_pickle=False)
    key_to_ik14 = {k.decode(): ik.decode() for k, ik in zip(rfp1["key"], rfp1["ik14"])}
    rfp1.close()

    pa_meta = pd.read_parquet(EXP1_ROOT / "pack" / "ref_meta.parquet")
    pa_mk = pa_meta["molecule_key"].astype(str).to_numpy()
    pa_smi = [key_to_smi.get(k, "") for k in pa_mk]
    pa_ik14 = [key_to_ik14.get(k, k[:14]) for k in pa_mk]
    pa_pol = pa_meta["polarity"].to_numpy(dtype=np.int8)
    pa_e180 = pa_meta["is_e180_key"].to_numpy(dtype=bool)
    pa_mass = pa_meta["neutral_mass"].to_numpy(dtype=np.float32)
    pa_pos = pa_meta["ref_pos"].to_numpy(dtype=np.int64)
    pa_has = np.array([bool(s) for s in pa_smi], dtype=bool)

    sel_a_pos = np.flatnonzero((pa_pol > 0) & pa_has)
    sel_a_neg = np.flatnonzero((pa_pol < 0) & (~pa_e180) & pa_has)

    d_ref_z = np.load(EXP1_ROOT / "embeddings" / "dreams_emb_ref_i8.npz", allow_pickle=False)
    m_ref_z = np.load(EXP1_ROOT / "embeddings" / "ms2ds_v4_ref_i8.npz", allow_pickle=False)

    # Pool B (read-only from Exp 6)
    pb_meta = pd.read_parquet(EXP6_ROOT / "pack" / "pool_b_meta.parquet")
    pb_pol = pb_meta["polarity"].to_numpy(dtype=np.int8)
    pb_mk = pb_meta["molecule_key"].astype(str).to_numpy()
    pb_ik14 = pb_meta["ik14"].astype(str).to_numpy()
    pb_smi = pb_meta["smiles"].fillna("").astype(str).to_numpy()
    pb_mass = pb_meta["neutral_mass"].to_numpy(dtype=np.float32)
    pb_ok = np.array([bool(s) for s in pb_smi], dtype=bool)
    sel_b_pos = np.flatnonzero((pb_pol > 0) & pb_ok)
    sel_b_neg = np.flatnonzero((pb_pol < 0) & pb_ok)

    pbd_z = np.load(EXP6_ROOT / "embeddings" / "pool_b_dreams_emb_i8.npz", allow_pickle=False)
    pbm_z = np.load(EXP6_ROOT / "embeddings" / "pool_b_ms2ds_v4_i8.npz", allow_pickle=False)

    ab_payload = {
        "real_pos__emb": d_ref_z["emb"][sel_a_pos],
        "real_pos__scale": d_ref_z["scale"][sel_a_pos],
        "real_pos__neutral_mass": pa_mass[sel_a_pos],
        "real_pos__molecule_key": _to_ascii_bytes(pa_mk[sel_a_pos]),
        "real_pos__ik14": _to_ascii_bytes([pa_ik14[i] for i in sel_a_pos]),
        "real_pos__smiles": _to_ascii_bytes([pa_smi[i] for i in sel_a_pos]),
        "real_pos__ref_pos": pa_pos[sel_a_pos],
        "real_neg__emb": m_ref_z["emb"][sel_a_neg],
        "real_neg__scale": m_ref_z["scale"][sel_a_neg],
        "real_neg__neutral_mass": pa_mass[sel_a_neg],
        "real_neg__molecule_key": _to_ascii_bytes(pa_mk[sel_a_neg]),
        "real_neg__ik14": _to_ascii_bytes([pa_ik14[i] for i in sel_a_neg]),
        "real_neg__smiles": _to_ascii_bytes([pa_smi[i] for i in sel_a_neg]),
        "real_neg__ref_pos": pa_pos[sel_a_neg],
        "pool_b_pos__emb": pbd_z["emb"][sel_b_pos],
        "pool_b_pos__scale": pbd_z["scale"][sel_b_pos],
        "pool_b_pos__neutral_mass": pb_mass[sel_b_pos],
        "pool_b_pos__molecule_key": _to_ascii_bytes(pb_mk[sel_b_pos]),
        "pool_b_pos__ik14": _to_ascii_bytes(pb_ik14[sel_b_pos]),
        "pool_b_pos__smiles": _to_ascii_bytes(pb_smi[sel_b_pos]),
        "pool_b_neg__emb": pbm_z["emb"][sel_b_neg],
        "pool_b_neg__scale": pbm_z["scale"][sel_b_neg],
        "pool_b_neg__neutral_mass": pb_mass[sel_b_neg],
        "pool_b_neg__molecule_key": _to_ascii_bytes(pb_mk[sel_b_neg]),
        "pool_b_neg__ik14": _to_ascii_bytes(pb_ik14[sel_b_neg]),
        "pool_b_neg__smiles": _to_ascii_bytes(pb_smi[sel_b_neg]),
    }
    d_ref_z.close()
    m_ref_z.close()
    pbd_z.close()
    pbm_z.close()

    t0 = time.time()
    _write_mixed_npz(ab_path, ab_payload)
    # Verify allow_pickle=False load
    zchk = np.load(ab_path, allow_pickle=False)
    assert len(zchk.files) == len(ab_payload)
    zchk.close()
    log(f"  wrote {ab_path.name} ({ab_path.stat().st_size / (1024 * 1024):.1f} MB in {time.time() - t0:.1f}s)")

    # Pool C slim embed pack + metadata + tb parity check + offline_scales
    pc_meta = pd.read_parquet(EXP6_ROOT / "pack" / "pool_c_meta.parquet", columns=["ik14", "smiles", "polarity", "neutral_mass"])
    dp = np.load(EXP6_ROOT / "pack" / "delta_spectra_pack.npz", allow_pickle=False)
    pc_pol = dp["pool_c_polarity"]
    pc_mass = dp["pool_c_neutral_mass"]
    assert np.array_equal(pc_pol, pc_meta["polarity"].to_numpy(dtype=np.int8))
    assert np.allclose(pc_mass, pc_meta["neutral_mass"].to_numpy(dtype=np.float32), atol=1e-5, equal_nan=True)

    sel_c_pos = np.flatnonzero(pc_pol > 0)
    sel_c_neg = np.flatnonzero(pc_pol < 0)
    pc_ik = pc_meta["ik14"].astype(str).to_numpy()
    pc_smi = pc_meta["smiles"].fillna("").astype(str).to_numpy()
    assert all(bool(s) for s in pc_smi), "Unexpected empty SMILES in Pool C"

    d1_q_all = np.load(EXP1_ROOT / "embeddings" / "dreams_emb_q_f16.npy", allow_pickle=False)
    tb_q_idx = dp["tb_q_idx"]
    tb_d1_exp1 = d1_q_all[tb_q_idx].copy()

    # Exact unique structure count across all pools (matching Exp 6 definition)
    uniq_all_keys = (
        set(pa_mk[sel_a_pos])
        | set(pa_mk[sel_a_neg])
        | set(pb_mk[sel_b_pos])
        | set(pb_mk[sel_b_neg])
        | set(pc_ik)
    )
    uniq_all_ik14 = (
        {pa_ik14[i] for i in sel_a_pos}
        | {pa_ik14[i] for i in sel_a_neg}
        | set(pb_ik14[sel_b_pos])
        | set(pb_ik14[sel_b_neg])
        | set(pc_ik)
    )
    meta_bundle = {
        "schema_version": "dreams_ana_v2_index/v1",
        "zero_svd": True,
        "dreams_dim": 1024,
        "ms2ds_dim": 500,
        "quantization": "per_row_int8_fp16_scale",
        "nist_free": True,
        "casmi_free": True,
        "component_stds": scales["component_stds"],
        "pos_pair_std": scales["pos_pair_std"],
        "neg_pair_std": scales["neg_pair_std"],
        "final_std": scales["final_std"],
        "pool_counts": {
            "real_pos": int(len(sel_a_pos)),
            "pool_b_pos": int(len(sel_b_pos)),
            "coc_pos": int(len(sel_c_pos)),
            "real_neg": int(len(sel_a_neg)),
            "pool_b_neg": int(len(sel_b_neg)),
            "coc_neg": int(len(sel_c_neg)),
            "total_pos_spectra": int(len(sel_a_pos) + len(sel_b_pos) + len(sel_c_pos)),
            "total_neg_spectra": int(len(sel_a_neg) + len(sel_b_neg) + len(sel_c_neg)),
            "unique_keys_indexed": int(len(uniq_all_keys)),
            "unique_ik14_indexed": int(len(uniq_all_ik14)),
            "unique_keys_pool_abc_full": 694185,
        },
        "offline_scales_recomputed_vs_npz_max_abs_diff": float(scales_doc["recomputed_vs_npz_max_abs_diff"]),
    }

    t1 = time.time()
    _write_mixed_npz(
        pc_path,
        {
            "meta_json": np.array([json.dumps(meta_bundle)]),
            "pool_c_precursor_mz": dp["pool_c_precursor_mz"],
            "pool_c_neutral_mass": pc_mass,
            "pool_c_polarity": pc_pol,
            "pool_c_peak_ptr": dp["pool_c_peak_ptr"],
            "pool_c_peak_mz": dp["pool_c_peak_mz"],
            "pool_c_peak_it": dp["pool_c_peak_it"],
            "coc_pos__neutral_mass": pc_mass[sel_c_pos],
            "coc_pos__molecule_key": _to_ascii_bytes(pc_ik[sel_c_pos]),
            "coc_pos__ik14": _to_ascii_bytes(pc_ik[sel_c_pos]),
            "coc_pos__smiles": _to_ascii_bytes(pc_smi[sel_c_pos]),
            "coc_neg__neutral_mass": pc_mass[sel_c_neg],
            "coc_neg__molecule_key": _to_ascii_bytes(pc_ik[sel_c_neg]),
            "coc_neg__ik14": _to_ascii_bytes(pc_ik[sel_c_neg]),
            "coc_neg__smiles": _to_ascii_bytes(pc_smi[sel_c_neg]),
            "tb_precursor_mz": dp["tb_precursor_mz"],
            "tb_polarity": dp["tb_polarity"],
            "tb_peak_ptr": dp["tb_peak_ptr"],
            "tb_peak_mz": dp["tb_peak_mz"],
            "tb_peak_it": dp["tb_peak_it"],
            "tb_d1_exp1_f16": tb_d1_exp1,
        },
    )
    dp.close()
    log(
        f"  wrote {pc_path.name} ({pc_path.stat().st_size / (1024 * 1024):.1f} MB in {time.time() - t1:.1f}s), "
        f"pool_counts={meta_bundle['pool_counts']}"
    )
    return {
        "pool_ab_slim_bytes": ab_path.stat().st_size,
        "pool_c_embed_pack_bytes": pc_path.stat().st_size,
        "meta_bundle": meta_bundle,
    }


def _load_repaired_up16_spectra(ds: str, mids: Sequence[str]) -> pd.DataFrame:
    """Load up_to_16 spectra for `ds` & `mids`, repairing timsbench NaN adducts via acquisitions.parquet."""
    ds_dir = Path(catalog.entry(ds)["dir"])
    p16 = ds_dir / "queries" / "up_to_16_spectra.parquet"
    df = pq.read_table(p16, filters=[("molecule_id", "in", list(mids))]).to_pandas()
    if ds == "timsbench_plant_standards" and df["adduct"].isna().any():
        acq = pq.read_table(ds_dir / "acquisitions.parquet", columns=["spectrum_id", "query_adduct"]).to_pandas()
        sid_to_ad = dict(zip(acq["spectrum_id"].astype(str), acq["query_adduct"].astype(str)))
        repaired_ads = []
        repaired_modes = []
        for sid, ad_raw in zip(df["spectrum_id"].astype(str), df["adduct"]):
            ad = sid_to_ad.get(sid, "" if pd.isna(ad_raw) else str(ad_raw))
            ad_norm = norm_adduct(ad) or ad.strip()
            z, _, _ = ADDUCTS.get(ad_norm, (0, 0, 0.0))
            repaired_ads.append(ad_norm)
            repaired_modes.append("positive" if z > 0 else ("negative" if z < 0 else ""))
        df = df.copy()
        df["adduct"] = repaired_ads
        df["ionization_mode"] = repaired_modes
        assert df["adduct"].notna().all() and (df["adduct"] != "").all()
        # Cross-verify against up_to_3 spectra for the same molecule_ids
        src3 = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        df3 = pq.read_table(src3, columns=["spectrum_id", "adduct"], filters=[("molecule_id", "in", list(mids))]).to_pandas()
        m_chk = df3.merge(df[["spectrum_id", "adduct"]], on="spectrum_id", suffixes=("_u3", "_u16"))
        assert len(m_chk) == len(df3) and bool((m_chk["adduct_u3"] == m_chk["adduct_u16"]).all()), "timsbench adduct repair mismatch!"
    return df


def build_smoke_16mol_tree() -> dict[str, Any]:
    log("=== [3/4] Building unified 16-molecule multi-scan (up_to_16) dev04 smoke tree ===")
    smoke_dir = STAGE_DIR / "gpu_smoke_16mol"
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    (smoke_dir / "formula_to_isomer").mkdir(parents=True, exist_ok=True)

    cands_list, mols_list, forms_list, specs_list, hides_list = [], [], [], [], []
    answers: dict[str, dict[str, str]] = {}
    rec_template = None

    for ds, mids in (("enveda_natural_products", SMOKE_16_ENVEDA), ("timsbench_plant_standards", SMOKE_16_TIMS)):
        ans_df = pd.read_parquet(catalog.entry(ds)["answers"], columns=["case_id", "plain_ik14"])
        ans_map = {str(m): str(k) for m, k in zip(ans_df["case_id"], ans_df["plain_ik14"])}
        src = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        flt = [("molecule_id", "in", list(mids))]

        cand = pq.read_table(src / "formula_to_isomer" / "candidates.parquet", filters=flt).to_pandas()
        cube = pq.read_table(
            INPUTS / "dev04_cube" / "base_candidates.parquet",
            columns=["dataset", "molecule_id", "key", "formula_llr_fix3"],
            filters=[("dataset", "==", ds), ("molecule_id", "in", list(mids))],
        ).to_pandas()
        f3 = {(str(m), str(k)): float(v) for m, k, v in zip(cube["molecule_id"], cube["key"], cube["formula_llr_fix3"])}
        in_cube = np.array([(str(m), str(k)) in f3 for m, k in zip(cand["molecule_id"], cand["key"])])
        cand = cand[in_cube].reset_index(drop=True)
        cand["formula_llr"] = np.nan_to_num(
            np.array([f3[(str(m), str(k))] for m, k in zip(cand["molecule_id"], cand["key"])], dtype=np.float64),
            nan=0.0,
        )
        mols = pq.read_table(src / "formula_to_isomer" / "molecules.parquet", filters=flt).to_pandas()
        mols["n_candidates"] = mols["molecule_id"].map(cand.groupby("molecule_id").size()).fillna(0).astype(mols["n_candidates"].dtype)
        forms = pq.read_table(src / "formula_to_isomer" / "formulas.parquet", filters=flt).to_pandas()
        hide = pq.read_table(src / "hide_noref.parquet", filters=flt).to_pandas()
        spec16 = _load_repaired_up16_spectra(ds, mids)

        if rec_template is None:
            rec_template = json.loads((src / "formula_to_isomer" / "record.json").read_text(encoding="utf-8"))

        cands_list.append(cand)
        mols_list.append(mols)
        forms_list.append(forms)
        specs_list.append(spec16)
        hides_list.append(hide)
        for m in mids:
            sub_s = spec16[spec16["molecule_id"].astype(str) == m]
            n_p = int(sub_s["adduct"].astype(str).str.endswith("+").sum())
            n_n = int(sub_s["adduct"].astype(str).str.endswith("-").sum())
            answers[m] = {"dataset": ds, "plain_ik14": ans_map[m], "n_pos_scans": n_p, "n_neg_scans": n_n, "n_scans": len(sub_s)}

    cand_all = pd.concat(cands_list, ignore_index=True).sort_values("molecule_id", kind="mergesort").reset_index(drop=True)
    mols_all = pd.concat(mols_list, ignore_index=True).sort_values("molecule_id", kind="mergesort").reset_index(drop=True)
    forms_all = pd.concat(forms_list, ignore_index=True).sort_values("molecule_id", kind="mergesort").reset_index(drop=True)
    spec_all = pd.concat(specs_list, ignore_index=True).sort_values("molecule_id", kind="mergesort").reset_index(drop=True)
    hide_all = pd.concat(hides_list, ignore_index=True).sort_values("molecule_id", kind="mergesort").reset_index(drop=True)

    assert len(mols_all) == 16 and mols_all["molecule_id"].nunique() == 16
    assert spec_all["adduct"].notna().all()
    mol_order = {m: i for i, m in enumerate(mols_all["molecule_id"].astype(str))}
    cand_mol_idx = np.array([mol_order[m] for m in cand_all["molecule_id"].astype(str)], dtype=np.int64)
    assert not (np.diff(cand_mol_idx) < 0).any(), "candidates.parquet not sorted in molecules.parquet order!"

    cand_all.to_parquet(smoke_dir / "formula_to_isomer" / "candidates.parquet", index=False)
    mols_all.to_parquet(smoke_dir / "formula_to_isomer" / "molecules.parquet", index=False)
    forms_all.to_parquet(smoke_dir / "formula_to_isomer" / "formulas.parquet", index=False)
    spec_all.to_parquet(smoke_dir / "spectra.parquet", index=False)
    hide_all.to_parquet(smoke_dir / "hide_noref.parquet", index=False)

    _, spec_sha, _ = hash_file(smoke_dir / "spectra.parquet")
    assert rec_template is not None
    rec_template["input"]["spectra"] = str(smoke_dir / "spectra.parquet")
    rec_template["input"]["spectra_sha256"] = spec_sha
    (smoke_dir / "formula_to_isomer" / "record.json").write_text(json.dumps(rec_template, indent=1) + "\n", encoding="utf-8")
    (smoke_dir / "answers.json").write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")

    n_scans = len(spec_all)
    n_cands = len(cand_all)
    log(
        f"  built 16-mol smoke tree: 16 mols (12 Enveda + 4 TIMS Bench), "
        f"{n_scans} up_to_16 scans, {n_cands:,} candidate rows, {len(hide_all):,} hide_noref rows"
    )
    return {
        "n_molecules": 16,
        "n_enveda": len(SMOKE_16_ENVEDA),
        "n_timsbench": len(SMOKE_16_TIMS),
        "n_scans": n_scans,
        "n_candidates": n_cands,
        "answers": answers,
    }


def build_stage_runtime_tarballs() -> dict[str, Any]:
    log("=== [4/4] Packing 0.494 + Exp 8 runtime assets for Colab L4 stage.py smoke ===")
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    # 4a. Reference + analogue + obtainable + small config/specialist/idf files (compressed with zstd -3)
    ref_zst = STAGE_DIR / "stage_ref_small.tar.zst"
    ref_tar_tmp = STAGE_DIR / "_stage_ref_small.tar"
    small_entries: list[tuple[Path, str]] = []
    for p in sorted((INPUTS / "isomer_rank" / "reference").iterdir()):
        if p.is_file() and p.name != "dataset-metadata.json":
            small_entries.append((p, f"isomer_rank/reference/{p.name}"))
    for name in ("structures.parquet", "structures.json"):
        small_entries.append((INPUTS / "isomer_rank" / "analogue" / name, f"isomer_rank/analogue/{name}"))
    small_entries.append((INPUTS / "isomer_rank" / "coconut_obtainable.parquet", "isomer_rank/coconut_obtainable.parquet"))
    small_entries.append((INPUTS / "isomer_rank" / "e180_only_keys.npy", "isomer_rank/e180_only_keys.npy"))
    small_entries.append((INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet", "track1_w9g_metasci_timstof/metasci_clean.parquet"))
    small_entries.append((INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json", "track2_mmp_edit/coconut_mmp_lib.json"))
    for p in sorted((INPUTS / "track2_reach_v3_placement" / "production_specialist_live_tiered").iterdir()):
        if p.is_file():
            small_entries.append((p, f"track2_reach_v3_placement/production_specialist_live_tiered/{p.name}"))
    for p in sorted((INPUTS / "track2_w12_idea36_parent_shift" / "production_specialist_v1_shift").iterdir()):
        if p.is_file():
            small_entries.append((p, f"track2_w12_idea36_parent_shift/production_specialist_v1_shift/{p.name}"))
    small_entries.append((INPUTS / "orth_anacross" / "ref_structs_v1.parquet", "orth_anacross/ref_structs_v1.parquet"))
    small_entries.append((INPUTS / "orth_anacross" / "ref_meta.npz", "orth_anacross/ref_meta.npz"))
    small_entries.append((INPUTS / "w18b_c2a_idf_modcos_ana" / "idf_tables.npz", "w18b_c2a_idf_modcos_ana/idf_tables.npz"))
    if (INPUTS / "fast_chem" / "_fast_chem_native.so").is_file():
        small_entries.append((INPUTS / "fast_chem" / "_fast_chem_native.so", "fast_chem/_fast_chem_native.so"))
    for p in sorted((STAGE_DIR / "gpu_smoke_16mol").rglob("*")):
        if p.is_file():
            small_entries.append((p, f"gpu_smoke_16mol/{p.relative_to(STAGE_DIR / 'gpu_smoke_16mol').as_posix()}"))

    t0 = time.time()
    with tarfile.open(ref_tar_tmp, "w") as tf:
        for src_p, arc in small_entries:
            assert src_p.is_file(), f"Missing stage asset: {src_p}"
            tf.add(src_p, arcname=arc)
    subprocess.run(["zstd", "-3", "-T0", "-f", str(ref_tar_tmp), "-o", str(ref_zst)], check=True)
    ref_tar_tmp.unlink(missing_ok=True)
    log(f"  built {ref_zst.name} ({ref_zst.stat().st_size / (1024 * 1024):.1f} MB in {time.time() - t0:.1f}s)")

    # 4b. Incompressible neural checkpoints + COCONUT predicted parent parquet (uncompressed tar for speed)
    models_tar = STAGE_DIR / "stage_models.tar"
    model_entries: list[tuple[Path, str]] = [
        # ens4 ranker checkpoints + records
        (INPUTS / "isomer_rank" / "ranker" / "sim67.pt", "isomer_rank/ranker/sim67.pt"),
        (INPUTS / "isomer_rank" / "ranker" / "sim67.record.json", "isomer_rank/ranker/sim67.record.json"),
        (INPUTS / "isomer_rank" / "ranker" / "final30B.pt", "isomer_rank/ranker/final30B.pt"),
        (INPUTS / "isomer_rank" / "ranker" / "final30B.record.json", "isomer_rank/ranker/final30B.record.json"),
        (INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_A_best_ema.pt", "isomer_rank/ranker/ranker_v2_v2_A_best_ema.pt"),
        (INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_A_best_ema.record.json", "isomer_rank/ranker/ranker_v2_v2_A_best_ema.record.json"),
        (INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt", "isomer_rank/ranker/ranker_v2_v2_B_best_ema.pt"),
        (INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.record.json", "isomer_rank/ranker/ranker_v2_v2_B_best_ema.record.json"),
        # GLACIER v2 pos + neg
        (INPUTS / "glacier" / "s3_arm3_v2.pt", "glacier/s3_arm3_v2.pt"),
        (INPUTS / "glacier" / "s3_neg_v2.pt", "glacier/s3_neg_v2.pt"),
        # FLARE v1 + v2
        (INPUTS / "flare" / "flare_v1_last.pt", "flare/flare_v1_last.pt"),
        (INPUTS / "flare" / "flare_v2_ema.pt", "flare/flare_v2_ema.pt"),
        # ICEBERG backfill
        (INPUTS / "iceberg" / "iceberg_timstof_inten_best.pt", "iceberg/iceberg_timstof_inten_best.pt"),
        # W13-C1 subformula ranker
        (INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt", "w13c1_subformula_v2/w13c1_subformula_v2_last.pt"),
        # F7-AnaCross 2-seed checkpoints
        (INPUTS / "orth_anacross" / "anacross_seed1.pt", "orth_anacross/anacross_seed1.pt"),
        (INPUTS / "orth_anacross" / "anacross_seed2.pt", "orth_anacross/anacross_seed2.pt"),
        # COCONUT GLACIER predicted parent store
        (INPUTS / "w12_coconut_glacier_parents" / "coconut_glacier_parents.parquet", "w12_coconut_glacier_parents/coconut_glacier_parents.parquet"),
        # Pre-verified local MS2DeepScore 2 v4 + settings (avoids 5-min Zenodo throttling on Colab!)
        (WORK_DIR / "ms2deepscore_v4.pt", "ms2ds_v4/ms2deepscore_v4.pt"),
        (WORK_DIR / "ms2ds_v4_settings.json", "ms2ds_v4/ms2ds_v4_settings.json"),
    ]
    t1 = time.time()
    with tarfile.open(models_tar, "w") as tf:
        for src_p, arc in model_entries:
            if not src_p.is_file() and arc.endswith(".record.json"):
                continue
            assert src_p.is_file(), f"Missing model asset: {src_p}"
            tf.add(src_p, arcname=arc)
    log(f"  built {models_tar.name} ({models_tar.stat().st_size / (1024 * 1024):.1f} MB in {time.time() - t1:.1f}s)")

    # 4c. Code tarball containing full production pipeline/ + clean/ + combiner_v2.json + worker script
    code_tgz = STAGE_DIR / "code_bundle.tar.gz"
    code_files = sorted([
        *(f for d in ("pipeline", "clean") for f in (ROOT / d).rglob("*.py")),
        *(ROOT / "pipeline" / "isomer_rank" / "weight_sets").glob("*.json"),
        *(ROOT / "pipeline" / "profiles").glob("*.json"),
        ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json",
    ])
    t2 = time.time()
    with tarfile.open(code_tgz, "w:gz") as tf:
        for f in code_files:
            rel = f.relative_to(ROOT).as_posix()
            if rel.startswith(("pipeline/tests/", "pipeline/results/")) and rel != "pipeline/results/combiner_v2/combiner_v2.json":
                continue
            tf.add(f, arcname=rel)
        worker_p = Path(__file__).resolve().with_name("colab_pack_and_smoke_worker.py")
        if worker_p.is_file():
            tf.add(worker_p, arcname="colab_pack_and_smoke_worker.py")
    log(f"  built {code_tgz.name} ({code_tgz.stat().st_size / 1024:.1f} KB in {time.time() - t2:.1f}s)")
    return {
        "stage_ref_small_bytes": ref_zst.stat().st_size,
        "stage_models_bytes": models_tar.stat().st_size,
        "code_bundle_bytes": code_tgz.stat().st_size,
    }


def main() -> None:
    t0 = time.time()
    ckpts = prepare_checkpoints()
    pools = build_pool_ab_and_c_packs()
    smoke = build_smoke_16mol_tree()
    stage_tars = build_stage_runtime_tarballs()

    rec = {
        "schema_version": "w18c_dreams_v2_local_prep/v1",
        "casmi_files_read": 0,
        "sealed_1_3_reads": 0,
        "checkpoints": ckpts,
        "pools": pools,
        "smoke_16mol": smoke,
        "stage_tarballs": stage_tars,
        "seconds": round(time.time() - t0, 2),
    }
    REC_DIR.mkdir(parents=True, exist_ok=True)
    out_p = REC_DIR / "local_prep_record.json"
    out_p.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    log(f"Local 0-CU prep complete in {rec['seconds']}s -> {out_p}")


if __name__ == "__main__":
    main()
