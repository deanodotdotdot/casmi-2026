"""Evaluate W9-A GLACIER v2 50k pilot checkpoints on `dev04_cube` via official `judge.py cube --tier dev04`.

STRICT CASMI LOCK: refuses any CASMI dataset (`DC.assert_no_casmi`).
Evaluates `--ranker-ckpt`, `--flare-ckpt`, or BOTH jointly:
  1. Scores `dev04_cube` with `strip_stereo=False`, `adduct_weights="formate_equal"`, `pooling="weighted-mean"`.
  2. Checks Gate #4 score std parity (`<= 1.25x` ratio vs `ranker_v2_v2_B_best_ema.pt` / `flare_v2_ema.pt`).
  3. Builds 0%-shrinkage variance-matched drop-in channels AND a 5-fold non-negative OOF added-channel
     blend (Gate #5 `weight >= 0` enforced, 0% shrinkage relative to baseline spread).
  4. Clones read-only `dev04_cube` into worktree `build/track3_w9a_g2pack_pilot/dev04_cube`, registers
     channel `w9a_pilot`, and runs official `judge.py cube --tier dev04`.
  5. Evaluates the W9-A pilot gate:
       - `verdict == "KEEP"`
       - `np_cho >= +0.0080`
       - `enveda_0_4 >= +0.0030`
       - `np_chno >= -0.005`
       - `timsbench >= 0.0`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.flare import scorer as flare_scorer  # noqa: E402
from pipeline.isomer_rank import contrastive, scorers  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from pipeline.paths import DEV04_CUBE, OUT  # noqa: E402

W9A_NP_CHO_GATE = 0.0080
W9A_ENVEDA_GATE = 0.0030
W9A_NP_CHNO_FLOOR = -0.0050
W9A_TIMSBENCH_FLOOR = 0.0
GATE4_MAX_STD_RATIO = 1.25


PRIMARY_VARIANTS: frozenset[str] = frozenset({
    "ranker_ens5_vm",
    "flare_blend50_vm",
    "joint_ens5_blend50_vm",
})


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def mean_within_mol_std(scores: np.ndarray, mol: np.ndarray) -> float:
    x = np.asarray(scores, dtype=np.float64)
    m = np.asarray(mol, dtype=np.int64)
    fin = np.isfinite(x)
    if not fin.any():
        return 0.0
    mf = m[fin]
    xf = x[fin]
    n_mol = int(mf.max()) + 1
    cnt = np.bincount(mf, minlength=n_mol).astype(np.float64)
    valid = cnt >= 2.0
    if not valid.any():
        return 0.0
    mu = np.bincount(mf, weights=xf, minlength=n_mol) / np.maximum(cnt, 1.0)
    diff = xf - mu[mf]
    var = np.bincount(mf, weights=diff * diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0)
    return float(np.mean(np.sqrt(np.maximum(var[valid], 0.0))))


def _per_mol_zscore(x: np.ndarray, m: np.ndarray, n_mol: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    fin = np.isfinite(x)
    if not fin.any():
        return out
    mf = m[fin]
    xf = x[fin]
    cnt = np.bincount(mf, minlength=n_mol).astype(np.float64)
    mu = np.bincount(mf, weights=xf, minlength=n_mol) / np.maximum(cnt, 1.0)
    diff = xf - mu[mf]
    var = np.bincount(mf, weights=diff * diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0)
    sd = np.sqrt(np.maximum(var, 0.0))
    ok = (cnt >= 2.0) & (sd > 1e-12)
    out[fin] = np.where(ok[mf], diff / np.where(ok[mf], sd[mf], 1.0), 0.0)
    return out


def _match_per_mol_mean_std(raw: np.ndarray, ref: np.ndarray, mol: np.ndarray) -> np.ndarray:
    m = np.asarray(mol, dtype=np.int64)
    if len(raw) == 0:
        return raw.copy()
    n_mol = int(m.max()) + 1
    fin = np.isfinite(raw) & np.isfinite(ref)
    if not fin.any():
        return ref.copy()

    mf = m[fin]
    cnt = np.bincount(mf, minlength=n_mol).astype(np.float64)
    valid = cnt >= 2.0

    rf = ref[fin]
    r_mean = np.bincount(mf, weights=rf, minlength=n_mol) / np.maximum(cnt, 1.0)
    r_diff = rf - r_mean[mf]
    r_std = np.sqrt(np.maximum(np.bincount(mf, weights=r_diff * r_diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0), 0.0))

    xf = raw[fin]
    x_mean = np.bincount(mf, weights=xf, minlength=n_mol) / np.maximum(cnt, 1.0)
    x_diff = xf - x_mean[mf]
    x_std = np.sqrt(np.maximum(np.bincount(mf, weights=x_diff * x_diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0), 0.0))

    ok = valid & (r_std > 1e-12) & (x_std > 1e-12)
    scale = np.where(ok, r_std / np.where(ok, x_std, 1.0), 1.0)
    matched = np.where(ok[mf], r_mean[mf] + x_diff * scale[mf], rf)
    out = ref.copy()
    out[fin] = matched
    return out


def variance_matched_zscore_mean(parts: list[np.ndarray], ref_cos: np.ndarray, mol: np.ndarray) -> np.ndarray:
    raw = scorers.combine_checkpoint_cosines(parts, mol, mode="zscore_mean")
    return _match_per_mol_mean_std(raw, np.asarray(ref_cos, dtype=np.float64), mol)


def variance_matched_blend(ref_scores: np.ndarray, new_scores: np.ndarray, mol: np.ndarray, *, w_new: float) -> np.ndarray:
    ref = np.asarray(ref_scores, dtype=np.float64)
    new = np.asarray(new_scores, dtype=np.float64)
    m = np.asarray(mol, dtype=np.int64)
    n_mol = int(m.max()) + 1 if len(m) else 0
    z_ref = _per_mol_zscore(ref, m, n_mol)
    z_new = _per_mol_zscore(new, m, n_mol)
    both = np.isfinite(z_ref) & np.isfinite(z_new)
    raw = np.where(both, (1.0 - float(w_new)) * z_ref + float(w_new) * z_new, np.where(np.isfinite(z_ref), z_ref, z_new))
    return _match_per_mol_mean_std(raw, ref, m)


def oof_nonneg_added_channel(
    ref_scores: np.ndarray,
    new_scores: np.ndarray,
    is_answer: np.ndarray,
    mol_keys: np.ndarray,
    mol_idx: np.ndarray,
    *,
    n_folds: int = 5,
    grid: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.0),
) -> tuple[np.ndarray, dict[str, float]]:
    """5-fold OOF non-negative (Gate #5) added-channel blend with exact 0% per-molecule variance matching."""
    ref = np.asarray(ref_scores, dtype=np.float64)
    new = np.asarray(new_scores, dtype=np.float64)
    ans = np.asarray(is_answer, dtype=bool)
    m = np.asarray(mol_idx, dtype=np.int64)
    n_mol = int(m.max()) + 1 if len(m) else 0
    z_ref = _per_mol_zscore(ref, m, n_mol)
    z_new = _per_mol_zscore(new, m, n_mol)

    # Deterministic fold assignment by molecule string key
    uniq_mols = np.unique(mol_keys)
    mol_fold = {
        str(k): int.from_bytes(hashlib.blake2b(str(k).encode("utf-8"), digest_size=4).digest(), "little") % n_folds
        for k in uniq_mols
    }
    row_fold = np.array([mol_fold[str(k)] for k in mol_keys], dtype=np.int64)

    oof_raw = np.full(len(ref), np.nan, dtype=np.float64)
    fold_weights: dict[str, float] = {}

    for f in range(n_folds):
        tr = row_fold != f
        va = row_fold == f
        best_w = 0.0
        best_mrr = -1.0
        tr_m = m[tr]
        tr_ans = ans[tr]
        tr_zr = z_ref[tr]
        tr_zn = z_new[tr]
        both_tr = np.isfinite(tr_zr) & np.isfinite(tr_zn)
        for w in grid:
            sc = np.where(both_tr, (1.0 - w) * tr_zr + w * tr_zn, np.where(np.isfinite(tr_zr), tr_zr, tr_zn))
            # Fast MRR over training molecules with an answer
            ans_pos = np.flatnonzero(tr_ans & np.isfinite(sc))
            if len(ans_pos) == 0:
                continue
            mrr_sum = 0.0
            for ap in ans_pos:
                mi = tr_m[ap]
                row_s = sc[tr_m == mi]
                rank = 1 + int(np.sum(row_s > sc[ap]))
                mrr_sum += 1.0 / rank
            mrr = mrr_sum / len(ans_pos)
            if mrr > best_mrr:
                best_mrr = mrr
                best_w = float(w)
        fold_weights[f"fold_{f}"] = best_w
        both_va = np.isfinite(z_ref[va]) & np.isfinite(z_new[va])
        oof_raw[va] = np.where(
            both_va,
            (1.0 - best_w) * z_ref[va] + best_w * z_new[va],
            np.where(np.isfinite(z_ref[va]), z_ref[va], z_new[va]),
        )

    matched = _match_per_mol_mean_std(oof_raw, ref, m)
    return matched, fold_weights


def check_gate4_std_parity(new_std: float, base_std: float) -> dict[str, Any]:
    ratio = float(new_std) / max(float(base_std), 1e-12)
    inv_ratio = max(ratio, 1.0 / max(ratio, 1e-12))
    return {
        "new_std": round(float(new_std), 6),
        "base_std": round(float(base_std), 6),
        "ratio": round(ratio, 4),
        "max_skew_ratio": round(inv_ratio, 4),
        "passed": bool(inv_ratio <= GATE4_MAX_STD_RATIO),
    }


def check_w9a_pilot_gate(judge_res: dict[str, Any]) -> dict[str, Any]:
    verdict = str(judge_res.get("verdict", ""))
    rep = judge_res.get("report", {})
    noref = rep.get("noref") if isinstance(rep, dict) and "noref" in rep else rep
    if not isinstance(noref, dict):
        raise ValueError("judge_res['report'] must contain slice readings")

    def _sl(name: str) -> tuple[float, float, float]:
        s = noref[name]
        return float(s["diff"]), float(s["ci95"][0]), float(s["ci95"][1])

    cho_d, cho_lo, cho_hi = _sl("np_cho")
    chno_d, chno_lo, chno_hi = _sl("np_chno")
    env_d, env_lo, env_hi = _sl("enveda_0_4")
    tims_d, tims_lo, tims_hi = _sl("timsbench")

    checks = {
        "judge_keep": verdict == "KEEP",
        "np_cho_ge_00080": cho_d >= W9A_NP_CHO_GATE,
        "enveda_0_4_ge_00030": env_d >= W9A_ENVEDA_GATE,
        "np_chno_ge_neg0005": chno_d >= W9A_NP_CHNO_FLOOR,
        "timsbench_no_fall": tims_d >= W9A_TIMSBENCH_FLOOR,
    }
    return {
        "passed": all(checks.values()),
        "verdict": verdict,
        "checks": checks,
        "slices": {
            "np_cho": {"diff": cho_d, "ci95": [cho_lo, cho_hi]},
            "np_chno": {"diff": chno_d, "ci95": [chno_lo, chno_hi]},
            "enveda_0_4": {"diff": env_d, "ci95": [env_lo, env_hi]},
            "timsbench": {"diff": tims_d, "ci95": [tims_lo, tims_hi]},
        },
    }


def score_ranker_on_cube(ckpt_path: Path, base: pd.DataFrame, *, device: str, threads: int, processes: int) -> np.ndarray:
    DC.assert_no_casmi(base["dataset"].astype(str).unique().tolist())
    ranker = contrastive.Ranker(ckpt_path, device=device, threads=threads)
    adduct_tbl = contrastive.resolve_adduct_weights("formate_equal")
    out = np.full(len(base), np.nan, dtype=np.float64)
    ds_col = base["dataset"].astype(str).to_numpy()

    for ds in DC.DEV_DATASETS:
        idx = np.flatnonzero(ds_col == ds)
        if len(idx) == 0:
            continue
        sub = base.iloc[idx]
        spec_path = catalog.query_path(ds, conditional=(ds == "timsbench_plant_standards"))
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mol_map = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mol_map).to_numpy(dtype=np.int64)
        spec_tbl = read_spectra(spec_path, mols, ranker_columns=True)

        keys = sub["key"].astype(str).to_numpy()
        smiles = sub["smiles"].astype(str).to_numpy()
        uniq_keys, inv = np.unique(keys, return_inverse=True)
        first_pos = np.empty(len(uniq_keys), dtype=np.int64)
        for pos, uk_i in enumerate(inv):
            first_pos[uk_i] = pos
        uniq_smiles = smiles[first_pos]

        log(f"  Ranker scoring {ds}: {len(mols):,} mols, {len(idx):,} rows...")
        res = contrastive.cosines(
            ranker,
            mol_arr,
            inv.astype(np.int64),
            lambda codes, us=uniq_smiles: us[np.asarray(codes, dtype=np.int64)].tolist(),
            spec_tbl,
            len(mols),
            weights=adduct_tbl,
            processes=processes,
            pooling="weighted-mean",
            strip_stereo=False,
        )
        out[idx] = res["cosine"]
    return out


def score_flare_on_cube(ckpt_path: Path, base: pd.DataFrame, *, device: str, threads: int, processes: int) -> np.ndarray:
    DC.assert_no_casmi(base["dataset"].astype(str).unique().tolist())
    out = np.full(len(base), np.nan, dtype=np.float64)
    ds_col = base["dataset"].astype(str).to_numpy()
    sl_col = base["in_shortlist"].to_numpy(dtype=bool)

    for ds in DC.DEV_DATASETS:
        idx = np.flatnonzero((ds_col == ds) & sl_col)
        if len(idx) == 0:
            continue
        sub = base.iloc[idx]
        spec_path = DC._spectra_parquet_for(ds)
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mol_map = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mol_map).to_numpy(dtype=np.int64)
        short_arr = np.arange(len(idx), dtype=np.int64)
        smis = sub["smiles"].astype(str).tolist()
        spec_tbl = read_spectra(spec_path, mols, ranker_columns=True)

        log(f"  FLARE scoring {ds}: {len(mols):,} mols, {len(idx):,} shortlisted rows...")
        res = flare_scorer.score_shortlist(
            ckpt_path,
            mol_arr,
            short_arr,
            smis,
            spec_tbl,
            len(mols),
            adduct_weights_table="formate_equal",
            pooling="weighted-mean",
            flare_mode="combined",
            strip_stereo=False,
            device=device,
            threads=threads,
            processes=processes,
            cache_dir=False,
        )
        out[idx] = res["flare_score"]
    return out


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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate W9-A pilot checkpoints on dev04_cube (ZERO CASMI reads!).")
    ap.add_argument("--ranker-ckpt", type=Path, default=None)
    ap.add_argument("--flare-ckpt", type=Path, default=None)
    ap.add_argument("--work-cube", type=Path, default=OUT / "track3_w9a_g2pack_pilot" / "dev04_cube")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=ROOT / "pipeline" / "results" / "track3_w9a_g2pack_pilot" / "judge_cube_dev04.json",
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--processes", type=int, default=4)
    args = ap.parse_args(argv)

    if args.ranker_ckpt is None and args.flare_ckpt is None:
        raise ValueError("Specify at least one of --ranker-ckpt or --flare-ckpt")

    base = pq.read_table(DEV04_CUBE / "base_candidates.parquet").to_pandas()
    DC.assert_no_casmi(base["dataset"].astype(str).unique().tolist())
    mols_all = (base["dataset"].astype(str) + "::" + base["molecule_id"].astype(str)).to_numpy()
    _, mol_idx = np.unique(mols_all, return_inverse=True)
    is_ans = base["is_answer"].to_numpy(dtype=bool)

    chan_cols: dict[str, Any] = {
        "dataset": base["dataset"],
        "molecule_id": base["molecule_id"],
        "key": base["key"],
        "orig_row": base["orig_row"],
    }
    scale_checks: dict[str, Any] = {}
    oof_weights: dict[str, Any] = {}
    variants: dict[str, list[str]] = {}

    if args.ranker_ckpt is not None:
        ens4 = pq.read_table(DEV04_CUBE / "channels" / "ranker_ens4.parquet").to_pandas()
        cos_new = score_ranker_on_cube(
            args.ranker_ckpt, base, device=args.device, threads=args.threads, processes=args.processes
        )
        c_A = ens4["cos_A_ema"].to_numpy(np.float64)
        c_B = ens4["cos_B_ema"].to_numpy(np.float64)
        c_s67 = ens4["cos_sim67"].to_numpy(np.float64)
        c_f30 = ens4["cos_final30B"].to_numpy(np.float64)
        c_ref = ens4["cos_ens4_zscore_mean"].to_numpy(np.float64)

        scale_checks["ranker_b_vs_base_B"] = check_gate4_std_parity(
            mean_within_mol_std(cos_new, mol_idx), mean_within_mol_std(c_B, mol_idx)
        )
        cos_replaceB_vm = variance_matched_zscore_mean([c_A, cos_new, c_s67, c_f30], c_ref, mol_idx)
        cos_ens5_vm = variance_matched_zscore_mean([c_A, c_B, c_s67, c_f30, cos_new], c_ref, mol_idx)
        cos_oof_vm, rw = oof_nonneg_added_channel(c_ref, cos_new, is_ans, mols_all, mol_idx)
        oof_weights["ranker_oof_weights"] = rw

        chan_cols["cos_ranker_pilot_raw"] = cos_new
        chan_cols["cos_replaceB_vm"] = cos_replaceB_vm
        chan_cols["cos_ens5_vm"] = cos_ens5_vm
        chan_cols["cos_ranker_oof_vm"] = cos_oof_vm

        variants["ranker_replaceB_vm"] = ['ranker_cols=[["w9a_pilot","cos_replaceB_vm"]]', "ranker_combine=mean"]
        variants["ranker_ens5_vm"] = ['ranker_cols=[["w9a_pilot","cos_ens5_vm"]]', "ranker_combine=mean"]
        variants["ranker_added_oof_vm"] = ['ranker_cols=[["w9a_pilot","cos_ranker_oof_vm"]]', "ranker_combine=mean"]

    if args.flare_ckpt is not None:
        fl12 = pq.read_table(DEV04_CUBE / "channels" / "flare_v1_v2.parquet").to_pandas()
        fl_v2 = fl12["flare_v2_score_fe"].to_numpy(np.float64)
        fl_new = score_flare_on_cube(
            args.flare_ckpt, base, device=args.device, threads=args.threads, processes=args.processes
        )
        scale_checks["flare_v2_vs_base_v2"] = check_gate4_std_parity(
            mean_within_mol_std(fl_new, mol_idx), mean_within_mol_std(fl_v2, mol_idx)
        )
        fl_replace_vm = variance_matched_blend(fl_v2, fl_new, mol_idx, w_new=1.0)
        fl_blend50_vm = variance_matched_blend(fl_v2, fl_new, mol_idx, w_new=0.50)
        fl_oof_vm, fw = oof_nonneg_added_channel(fl_v2, fl_new, is_ans, mols_all, mol_idx)
        oof_weights["flare_oof_weights"] = fw

        chan_cols["flare_pilot_raw"] = fl_new
        chan_cols["flare_replace_vm"] = fl_replace_vm
        chan_cols["flare_blend50_vm"] = fl_blend50_vm
        chan_cols["flare_oof_vm"] = fl_oof_vm

        variants["flare_replace_vm"] = ['flare_v2_col=["w9a_pilot","flare_replace_vm"]']
        variants["flare_blend50_vm"] = ['flare_v2_col=["w9a_pilot","flare_blend50_vm"]']
        variants["flare_added_oof_vm"] = ['flare_v2_col=["w9a_pilot","flare_oof_vm"]']

    if args.ranker_ckpt is not None and args.flare_ckpt is not None:
        variants["joint_ens5_blend50_vm"] = [
            'ranker_cols=[["w9a_pilot","cos_ens5_vm"]]',
            "ranker_combine=mean",
            'flare_v2_col=["w9a_pilot","flare_blend50_vm"]',
        ]
        variants["joint_added_oof_vm"] = [
            'ranker_cols=[["w9a_pilot","cos_ranker_oof_vm"]]',
            "ranker_combine=mean",
            'flare_v2_col=["w9a_pilot","flare_oof_vm"]',
        ]

    work_cube = clone_cube_writable(DEV04_CUBE, args.work_cube)
    chan_path = work_cube.parent / "w9a_pilot_channel.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(chan_cols), preserve_index=False), chan_path, compression="zstd")

    subprocess.run(
        [
            sys.executable,
            "-I",
            str(ROOT / "pipeline" / "evaluation" / "dev04_cube.py"),
            "register-channel",
            "--cube",
            str(work_cube),
            "--name",
            "w9a_pilot",
            "--parquet",
            str(chan_path),
        ],
        check=True,
    )

    results: dict[str, Any] = {
        "schema_version": "w9a_g2pack_pilot_eval/v1",
        "casmi_files_read": 0,
        "ranker_ckpt": str(args.ranker_ckpt) if args.ranker_ckpt else None,
        "flare_ckpt": str(args.flare_ckpt) if args.flare_ckpt else None,
        "gate4_scale_checks": scale_checks,
        "oof_weights": oof_weights,
        "variants": {},
    }

    for vname, ovs in variants.items():
        v_out = work_cube.parent / f"judge_{vname}.json"
        cmd = [
            sys.executable,
            "-I",
            str(ROOT / "pipeline" / "evaluation" / "judge.py"),
            "cube",
            "--cube",
            str(work_cube),
            "--tier",
            "dev04",
            "--baseline",
            "wave_d_s4_t1a",
            "--preset",
            "wave_d_s4_t1a",
            "--branch",
            "exp-w9a-g2pack-pilot",
            "--track",
            "track3",
            "--out-json",
            str(v_out),
        ]
        for ov in ovs:
            cmd.extend(["--override", ov])
        log(f"Running judge.py cube ({vname})...")
        subprocess.run(cmd, check=True)
        jres = json.loads(v_out.read_text(encoding="utf-8"))
        gate = check_w9a_pilot_gate(jres)
        results["variants"][vname] = {
            "is_primary": vname in PRIMARY_VARIANTS,
            "judge": jres,
            "w9a_pilot_gate": gate,
        }
        tag = "PRIMARY" if vname in PRIMARY_VARIANTS else "diagnostic"
        log(f"  [{vname} ({tag})] verdict={gate['verdict']} passed={gate['passed']} slices={gate['slices']}")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote W9-A pilot evaluation report -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
