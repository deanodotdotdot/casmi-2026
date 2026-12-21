"""Build the W13-B 44-target benchmark (36 MSG-unseen + 14 hard timsTOF) and leak-free COCONUT 2.0 fine-tune pack.

Strict anti-leakage & hygiene:
  - ZERO CASMI files read (`casmi_files_read == 0`).
  - Excludes ALL `collect_banned_keys()` (15,330 keys: `final_slice_t1.txt`, frozen excludes,
    and all `dev04` evaluation answers) PLUS all 44 kill-test targets.
  - Writes built tables ONLY to worktree `OUT / "msbart"` (never `main/build/`).
  - Uses `pipeline.threading_guard.mp_worker_initializer` (`OMP_NUM_THREADS=1`) in MP workers.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.denovo.fingerprints import (
    corrupt_fp_to_tanimoto,
    pack_fp4096,
    smiles_to_morgan4096,
)
from pipeline.denovo.formula_constraints import parse_heavy_counts
from pipeline.denovo.safetensors_reader import sha256_file
from pipeline.denovo.selfies_codec import encode_smiles_to_selfies, split_selfies_tokens
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula.rules import formula_string, pack_keys, parse_formula, rdbe, unpack_keys
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.formula_to_isomer.structures import competition_key, neutral_form
from pipeline.paths import INPUTS, OUT
from pipeline.threading_guard import mp_worker_initializer

RESULTS_DIR = Path(__file__).resolve().parent
MS_BART_BUILD_DIR = OUT / "msbart"

_WORKER_BANNED: frozenset[str] = frozenset()
_WORKER_WHEEL: str | None = None


def _init_pack_worker(banned_list: list[str], wheel_path: str | None) -> None:
    mp_worker_initializer()
    global _WORKER_BANNED, _WORKER_WHEEL
    _WORKER_BANNED = frozenset(banned_list)
    _WORKER_WHEEL = wheel_path


def _process_chunk(rows: list[tuple[str, str]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Process `(pool_key, smiles)` rows into leak-free SELFIES + Morgan-4096 records."""
    out: list[dict[str, Any]] = []
    stats = {
        "n_in": len(rows),
        "drop_pre_ban": 0,
        "drop_neutral_form": 0,
        "drop_heavy_gt80": 0,
        "drop_post_ban": 0,
        "drop_selfies": 0,
        "drop_fp": 0,
        "kept": 0,
    }
    banned = _WORKER_BANNED
    whl = _WORKER_WHEEL

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    for pool_key, smi in rows:
        ik14 = pool_key[:14] if pool_key else ""
        if not ik14 or ik14 in banned:
            stats["drop_pre_ban"] += 1
            continue
        filed = neutral_form(smi)
        if filed.drop is not None or filed.smiles is None:
            stats["drop_neutral_form"] += 1
            continue
        counts = unpack_keys(np.array([filed.formula_key], dtype=np.uint64))[0]
        fstr = formula_string(counts)
        heavy = parse_heavy_counts(fstr)
        n_heavy = int(heavy.sum())
        if n_heavy < 4 or n_heavy > 80:
            stats["drop_heavy_gt80"] += 1
            continue
        # Fast secondary InChIKey14 check (pool.parquet molecule_key is already competition_key)
        mol = Chem.MolFromSmiles(filed.smiles)
        if mol is None:
            stats["drop_neutral_form"] += 1
            continue
        try:
            raw_ik14 = Chem.MolToInchiKey(mol)[:14]
        except Exception:  # noqa: BLE001
            raw_ik14 = ""
        if raw_ik14 and raw_ik14 in banned:
            stats["drop_post_ban"] += 1
            continue
        sf_str = encode_smiles_to_selfies(filed.smiles, wheel_path=whl)
        if not sf_str:
            stats["drop_selfies"] += 1
            continue
        toks = split_selfies_tokens(sf_str)
        if len(toks) == 0 or len(toks) > 256:
            stats["drop_selfies"] += 1
            continue
        fp = smiles_to_morgan4096(filed.smiles)
        if fp is None:
            stats["drop_fp"] += 1
            continue

        # Deterministic 98/2 train/val split by SHA-256 of ik14
        h = int(hashlib.sha256(ik14.encode("ascii")).hexdigest()[:8], 16)
        split = "val" if (h % 50) == 0 else "train"
        out.append({
            "ik14": ik14,
            "smiles": filed.smiles,
            "formula": fstr,
            "formula_key": int(filed.formula_key),
            "rdbe": int(round(float(rdbe(counts)[0]))),
            "n_heavy": n_heavy,
            "selfies": sf_str,
            "n_selfies_tokens": len(toks),
            "fp4096_packed": pack_fp4096(fp),
            "split": split,
        })
        stats["kept"] += 1
    return out, stats


def build_targets_44(wheel_path: str | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract the exact 36 MSG-unseen + 14 hard timsTOF (44 union) kill-test targets."""
    d36 = json.loads((REPO_ROOT / "pipeline/results/track2_w9b_safegpt/killtest_36_unseen.json").read_text())
    d59 = json.loads(
        (REPO_ROOT / "pipeline/results/track2_w12_coconut_glacier_parents/eval_21_pos_neg_vnp1_only.json").read_text()
    )

    unseen_meta = {m["molecule_id"]: m for m in d36["molecules"] if not m["in_msg_train_val"]}
    assert len(unseen_meta) == 36, f"Expected 36 MSG-unseen targets, got {len(unseen_meta)}"

    hard_timstof_meta = {
        m["molecule_id"]: m for m in d59["molecules"] if not m["grid"]["mc60_mp4"]["hit"]
    }
    assert len(hard_timstof_meta) == 14, f"Expected 14 hard timsTOF misses after #59, got {len(hard_timstof_meta)}"

    all_mids = sorted(set(unseen_meta.keys()) | set(hard_timstof_meta.keys()))
    assert len(all_mids) == 44, f"Expected 44 union targets, got {len(all_mids)}"

    # Load ground-truth SMILES strictly from non-CASMI dev04 datasets
    datasets = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
    cdir = DC.resolve_cube_dir()
    _, _, base, _ = DC.load_cube(cdir, channels=[])
    truth_keys = J._load_truth_keys(datasets, base=base)

    ans_by_mid: dict[str, tuple[str, str, str]] = {}
    for ds in datasets:
        ans_files = sorted((INPUTS / "evaluation" / ds).glob("*/answers.parquet"))
        assert ans_files, f"No answers.parquet found for {ds}"
        adf = pq.read_table(ans_files[-1]).to_pandas()
        for r in adf.itertuples(index=False):
            mid = str(getattr(r, "case_id", getattr(r, "molecule_id", "")))
            smi = str(getattr(r, "answer_smiles", getattr(r, "smiles", "")) or "")
            form = str(getattr(r, "formula", "") or "")
            ans_by_mid[mid] = (ds, smi, form)

    rows: list[dict[str, Any]] = []
    noisy_tans_bin: list[float] = []
    noisy_tans_cont: list[float] = []
    for idx, mid in enumerate(all_mids):
        ds, smi, raw_form = ans_by_mid[mid]
        filed = neutral_form(smi)
        assert filed.drop is None and filed.smiles is not None, f"Target {mid} failed neutral_form: {filed.drop}"
        counts = unpack_keys(np.array([filed.formula_key], dtype=np.uint64))[0]
        fstr = formula_string(counts)
        heavy = parse_heavy_counts(fstr)
        ik14 = competition_key(filed.smiles)
        assert ik14 is not None, f"Target {mid} failed competition_key"
        sf_str = encode_smiles_to_selfies(filed.smiles, wheel_path=wheel_path)
        assert sf_str is not None, f"Target {mid} failed SELFIES encode"
        fp = smiles_to_morgan4096(filed.smiles)
        assert fp is not None, f"Target {mid} failed Morgan-4096"

        # Verify noisy-FP calibration across 3 fixed seeds (101, 102, 103) at target Tanimoto = 0.60
        for s in (101, 102, 103):
            _, tb = corrupt_fp_to_tanimoto(fp, 0.60, np.random.default_rng(s * 1000 + idx), mode="binary")
            _, tc = corrupt_fp_to_tanimoto(fp, 0.60, np.random.default_rng(s * 1000 + idx), mode="continuous")
            noisy_tans_bin.append(tb)
            noisy_tans_cont.append(tc)

        in_msg_tv = not (mid in unseen_meta)
        rows.append({
            "molecule_id": mid,
            "dataset": ds,
            "formula": fstr,
            "formula_key": int(filed.formula_key),
            "rdbe": int(round(float(rdbe(counts)[0]))),
            "n_heavy": int(heavy.sum()),
            "ik14": ik14,
            "truth_keys_json": json.dumps(sorted(truth_keys.get(mid, {ik14}))),
            "smiles": filed.smiles,
            "selfies": sf_str,
            "n_selfies_tokens": len(split_selfies_tokens(sf_str)),
            "is_unseen_36": mid in unseen_meta,
            "is_hard_timstof_14": mid in hard_timstof_meta,
            "in_msg_train_val": in_msg_tv,
            "fp4096_packed": pack_fp4096(fp),
        })

    MS_BART_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    out_pq = MS_BART_BUILD_DIR / "targets_44.parquet"
    targets_schema = pa.schema([
        pa.field("molecule_id", pa.string()),
        pa.field("dataset", pa.string()),
        pa.field("formula", pa.string()),
        pa.field("formula_key", pa.uint64()),
        pa.field("rdbe", pa.int32()),
        pa.field("n_heavy", pa.int32()),
        pa.field("ik14", pa.string()),
        pa.field("truth_keys_json", pa.string()),
        pa.field("smiles", pa.string()),
        pa.field("selfies", pa.string()),
        pa.field("n_selfies_tokens", pa.int32()),
        pa.field("is_unseen_36", pa.bool_()),
        pa.field("is_hard_timstof_14", pa.bool_()),
        pa.field("in_msg_train_val", pa.bool_()),
        pa.field("fp4096_packed", pa.binary(512)),
    ])
    pq.write_table(pa.Table.from_pylist(rows, schema=targets_schema), out_pq, compression="zstd")

    manifest = {
        "schema_version": "w13b_targets_44/v1",
        "casmi_files_read": 0,
        "n_union": len(rows),
        "n_unseen_36": sum(1 for r in rows if r["is_unseen_36"]),
        "n_hard_timstof_14": sum(1 for r in rows if r["is_hard_timstof_14"]),
        "n_overlap": sum(1 for r in rows if r["is_unseen_36"] and r["is_hard_timstof_14"]),
        "parquet_path": str(out_pq),
        "parquet_bytes": out_pq.stat().st_size,
        "parquet_sha256": sha256_file(out_pq),
        "noisy_fp_calibration_t60": {
            "seeds": [101, 102, 103],
            "binary_mean_tanimoto": round(float(np.mean(noisy_tans_bin)), 4),
            "binary_min_tanimoto": round(float(np.min(noisy_tans_bin)), 4),
            "binary_max_tanimoto": round(float(np.max(noisy_tans_bin)), 4),
            "continuous_mean_tanimoto": round(float(np.mean(noisy_tans_cont)), 4),
        },
        "molecules": [
            {
                "molecule_id": r["molecule_id"],
                "dataset": r["dataset"],
                "formula": r["formula"],
                "rdbe": r["rdbe"],
                "n_heavy": r["n_heavy"],
                "ik14": r["ik14"],
                "n_selfies_tokens": r["n_selfies_tokens"],
                "is_unseen_36": r["is_unseen_36"],
                "is_hard_timstof_14": r["is_hard_timstof_14"],
                "in_msg_train_val": r["in_msg_train_val"],
            }
            for r in rows
        ],
    }
    (RESULTS_DIR / "targets_44_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return rows, manifest


def build_coconut_pack(
    target_rows: list[dict[str, Any]],
    *,
    n_workers: int,
    max_molecules: int | None,
    wheel_path: str | None,
) -> dict[str, Any]:
    """Build leak-free COCONUT 2.0 fine-tuning pack in worktree `build/msbart/`."""
    t0 = time.time()
    banned_keys, ban_stats = collect_banned_keys(REPO_ROOT)
    assert ban_stats.get("casmi_files_read", 0) == 0
    target_ik14s = {r["ik14"] for r in target_rows}
    for r in target_rows:
        for k in json.loads(r["truth_keys_json"]):
            target_ik14s.add(str(k)[:14])
    full_ban = banned_keys | target_ik14s

    # Read only in_coconut == True rows from build/pool/pool.parquet (streaming row groups)
    pool_pq = INPUTS / "pool" / "pool.parquet"
    pf = pq.ParquetFile(pool_pq)
    raw_pairs: list[tuple[str, str]] = []
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["molecule_key", "smiles", "in_coconut"])
        mask = tbl["in_coconut"].to_numpy(zero_copy_only=False)
        if not mask.any():
            continue
        keys = tbl["molecule_key"].to_pylist()
        smis = tbl["smiles"].to_pylist()
        for k, s, flag in zip(keys, smis, mask):
            if flag and s:
                raw_pairs.append((str(k or ""), str(s)))
    if max_molecules is not None and len(raw_pairs) > max_molecules:
        raw_pairs = raw_pairs[:max_molecules]

    chunk_size = max(500, min(4000, len(raw_pairs) // max(1, n_workers * 4)))
    chunks = [raw_pairs[i : i + chunk_size] for i in range(0, len(raw_pairs), chunk_size)]

    agg_stats: dict[str, int] = {}
    dedup_by_ik14: dict[str, dict[str, Any]] = {}
    banned_list = sorted(full_ban)

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_pack_worker,
        initargs=(banned_list, wheel_path),
    ) as ex:
        for out_rows, st in ex.map(_process_chunk, chunks):
            for k, v in st.items():
                agg_stats[k] = agg_stats.get(k, 0) + v
            for r in out_rows:
                ik = r["ik14"]
                if ik not in dedup_by_ik14:
                    dedup_by_ik14[ik] = r

    # Hard anti-leakage assertions
    pack_ik14s = set(dedup_by_ik14.keys())
    assert len(pack_ik14s & banned_keys) == 0, "LEAK: banned key found in COCONUT pack!"
    assert len(pack_ik14s & target_ik14s) == 0, "LEAK: kill-test target found in COCONUT pack!"

    records = list(dedup_by_ik14.values())
    records.sort(key=lambda r: r["ik14"])

    # Collect SELFIES vocabulary across the pack + targets (no target leakage in counts: vocab only)
    vocab_counts: dict[str, int] = {}
    for r in records:
        for tok in split_selfies_tokens(r["selfies"]):
            vocab_counts[tok] = vocab_counts.get(tok, 0) + 1
    vocab_tokens = ["<s>", "<pad>", "</s>", "<unk>"] + [
        t for t, _ in sorted(vocab_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    vocab_set = set(vocab_tokens)
    target_oov = sum(
        1
        for r in target_rows
        for tok in split_selfies_tokens(r["selfies"])
        if tok not in vocab_set
    )

    out_pq = MS_BART_BUILD_DIR / "coconut_leakfree_finetune.parquet"
    pack_schema = pa.schema([
        pa.field("ik14", pa.string()),
        pa.field("smiles", pa.string()),
        pa.field("formula", pa.string()),
        pa.field("formula_key", pa.uint64()),
        pa.field("rdbe", pa.int32()),
        pa.field("n_heavy", pa.int32()),
        pa.field("selfies", pa.string()),
        pa.field("n_selfies_tokens", pa.int32()),
        pa.field("fp4096_packed", pa.binary(512)),
        pa.field("split", pa.string()),
    ])
    pq.write_table(pa.Table.from_pylist(records, schema=pack_schema), out_pq, compression="zstd")

    vocab_path = MS_BART_BUILD_DIR / "coconut_selfies_vocab.json"
    vocab_path.write_text(json.dumps(vocab_tokens, indent=2) + "\n", encoding="utf-8")

    n_train = sum(1 for r in records if r["split"] == "train")
    n_val = sum(1 for r in records if r["split"] == "val")

    manifest = {
        "schema_version": "w13b_coconut_pack/v1",
        "casmi_files_read": 0,
        "elapsed_s": round(time.time() - t0, 2),
        "n_workers": n_workers,
        "ban_stats": ban_stats,
        "n_total_banned_incl_targets": len(full_ban),
        "n_coconut_raw": len(raw_pairs),
        "filter_stats": agg_stats,
        "n_unique_ik14": len(records),
        "n_train": n_train,
        "n_val": n_val,
        "zero_banned_overlap": True,
        "zero_target_overlap": True,
        "selfies_vocab_size": len(vocab_tokens),
        "target_44_oov_tokens": target_oov,
        "parquet_path": str(out_pq),
        "parquet_bytes": out_pq.stat().st_size,
        "parquet_sha256": sha256_file(out_pq),
        "vocab_path": str(vocab_path),
        "vocab_sha256": sha256_file(vocab_path),
    }
    (RESULTS_DIR / "pack_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(12, max(1, os.cpu_count() or 4)))
    ap.add_argument("--max-molecules", type=int, default=None)
    args = ap.parse_args()

    wheels = sorted((MS_BART_BUILD_DIR / "wheels").glob("selfies-*.whl"), reverse=True)
    wheel_path = str(wheels[0].resolve()) if wheels else None

    print(f"[W13-B] Building 44-target manifest (wheel={wheel_path})...", flush=True)
    target_rows, t_man = build_targets_44(wheel_path)
    print(
        f"[W13-B] targets_44 built: {t_man['n_union']} union "
        f"({t_man['n_unseen_36']} unseen + {t_man['n_hard_timstof_14']} hard timsTOF, "
        f"overlap={t_man['n_overlap']}), noisy_bin_T={t_man['noisy_fp_calibration_t60']['binary_mean_tanimoto']}",
        flush=True,
    )

    print(f"[W13-B] Building leak-free COCONUT 2.0 pack with {args.workers} workers...", flush=True)
    p_man = build_coconut_pack(
        target_rows,
        n_workers=args.workers,
        max_molecules=args.max_molecules,
        wheel_path=wheel_path,
    )
    print(
        f"[W13-B] COCONUT pack built in {p_man['elapsed_s']}s: "
        f"{p_man['n_unique_ik14']} unique IK14 ({p_man['n_train']} train / {p_man['n_val']} val), "
        f"vocab={p_man['selfies_vocab_size']}, target_oov={p_man['target_44_oov_tokens']}, "
        f"size={p_man['parquet_bytes']/1e6:.1f} MB, 0 leaks verified!",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
