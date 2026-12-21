"""Batched ICEBERG 2.1 Dev Folds 0-4 Unseen Top-100 Inference Script (STRICTLY NO CASMI).

Runs the EXACT production `pipeline.iceberg.scorer` engine on the dev-only unseen shortlist bundle
(`dev_unseen_candidates.parquet` + `dev_unseen_spectra.parquet`) so Phase-3 GPU inference and
local CPU parity tests exercise identical code paths.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.iceberg import _chem as C  # noqa: E402
from pipeline.iceberg import scorer as S  # noqa: E402

DEV_DATASETS = frozenset({
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
})


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _parse_ckpt_arg(raw: str) -> tuple[str, Path]:
    if "=" in raw:
        tag, path = raw.split("=", 1)
        return tag.strip(), Path(path.strip())
    p = Path(raw.strip())
    return p.stem, p


def _write_parquet_atomic(df: pd.DataFrame, dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".tmp")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
    tmp.replace(dest)


def _write_json_atomic(obj: dict[str, Any], dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(dest)


def run_dev_inference(
    candidates_path: Path,
    spectra_path: Path,
    ckpts: list[tuple[str, Path]],
    out_dir: Path,
    *,
    instrument: str = "timsTOF",
    energy_match: bool = True,
    null_energy: str = "merge204060",
    entropy_weight: float = 0.5,
    max_nodes: int = 100,
    device: str = "auto",
    threads: int | None = None,
    batch_size: int | None = None,
    parity_n: int = 32,
    max_wall_seconds: float = 0.0,
) -> dict[str, Any]:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)

    cand_df = pq.read_table(candidates_path).to_pandas()
    ds_seen = set(cand_df["dataset"].astype(str).unique().tolist())
    if any("casmi" in d.lower() for d in ds_seen) or not ds_seen.issubset(DEV_DATASETS):
        raise RuntimeError(f"STRICT CASMI LOCK violated: unexpected datasets {sorted(ds_seen)}")

    if "in_shortlist" in cand_df.columns:
        in_sl = cand_df["in_shortlist"].to_numpy(bool)
    else:
        in_sl = np.ones(len(cand_df), dtype=bool)

    mols = sorted(cand_df["molecule_id"].astype(str).unique().tolist())
    mol_to_code = {m: i for i, m in enumerate(mols)}
    mol_arr = cand_df["molecule_id"].astype(str).map(mol_to_code).to_numpy(np.int64)
    sl_idx = np.flatnonzero(in_sl)
    smis_sl = cand_df["smiles"].iloc[sl_idx].fillna("").astype(str).tolist()
    mol_sl = mol_arr[sl_idx]

    q_spec, spec_counts = S.query_spectra_iceberg(
        spectra_path,
        mols,
        energy_match=energy_match,
        null_energy=null_energy,
        merge_mode="bpi",
        instrument=instrument,
    )
    log(
        f"Loaded dev bundle: {len(cand_df):,} rows ({len(sl_idx):,} shortlisted), "
        f"{len(mols):,} molecules, {spec_counts['compared']:,} comparable spectra "
        f"({spec_counts['molecules_with_a_comparable_spectrum']:,} mols; adducts={spec_counts['by_adduct']})"
    )

    need_by_key: dict[tuple[str, float, str], set[str]] = {}
    scored_pos: list[int] = []
    for pos_i, (mc, smi) in enumerate(zip(mol_sl.tolist(), smis_sl)):
        entries = q_spec.get(mc)
        if not entries:
            continue
        scored_pos.append(pos_i)
        for _cut, _mmz, _mw, ad, inst_use, plan in entries:
            for ev, _wt in plan:
                need_by_key.setdefault((ad, float(ev), inst_use), set()).add(smi)

    miss_by_key = {k: sorted(v) for k, v in sorted(need_by_key.items())}
    want_n = {k: len(v) for k, v in miss_by_key.items()}
    unique_smis = sorted({s for vs in miss_by_key.values() for s in vs})
    simulable_map = {s: (C.simulable_smiles(s) is not None) for s in unique_smis}
    sim_flag_all = np.zeros(len(cand_df), dtype=bool)
    sim_flag_all[sl_idx] = np.array([simulable_map.get(s, C.simulable_smiles(s) is not None) for s in smis_sl], dtype=bool)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    timing: dict[str, Any] = {
        "strict_dev_folds_0_4_only": True,
        "casmi_read": False,
        "gpu_name": gpu_name,
        "n_rows": int(len(cand_df)),
        "n_shortlist": int(len(sl_idx)),
        "n_molecules": int(len(mols)),
        "unique_smiles": int(len(unique_smis)),
        "unique_jobs": int(sum(want_n.values())),
        "settings": {f"{ad}|{int(round(ev))}|{inst}": int(n) for (ad, ev, inst), n in want_n.items()},
        "spectra_counts": spec_counts,
        "max_wall_seconds": float(max_wall_seconds),
        "stopped_early_wall_cap": False,
        "skipped_wall_cap": [],
        "checkpoints": {},
    }

    # Share RDKit + graph featurization across all checkpoints (saves ~4x identical CPU work!)
    mol_cache: dict[str, tuple[str | None, dict[str, Any] | None, Any]] = {}
    parity_parts: list[pd.DataFrame] = []
    for idx, (tag, ckpt_path) in enumerate(ckpts):
        elapsed = time.monotonic() - t0
        if max_wall_seconds > 0.0 and elapsed >= max_wall_seconds:
            remaining_tags = [t for t, _ in ckpts[idx:]]
            timing["stopped_early_wall_cap"] = True
            timing["skipped_wall_cap"] = remaining_tags
            log(
                f"Wall cap reached before checkpoint `{tag}` ({elapsed:.1f}s >= {max_wall_seconds:.1f}s); "
                f"stopping cleanly (skipped={remaining_tags})."
            )
            break
        if not ckpt_path.is_file():
            log(f"Skipping missing checkpoint {tag}={ckpt_path}")
            continue
        tc0 = time.monotonic()
        log(f"Scoring checkpoint `{tag}` ({ckpt_path.name}) across {len(unique_smis):,} unique SMILES / {sum(want_n.values()):,} jobs...")
        sims_by_key, sim_counts = S.simulate_missing_multi(
            miss_by_key,
            ckpt_path,
            max_nodes=max_nodes,
            device=device,
            threads=threads,
            batch_size=batch_size,
            of_by_setting=want_n,
            mol_cache=mol_cache,
            log=log,
        )

        t_sc0 = time.monotonic()
        hyb_all = np.full(len(cand_df), np.nan, dtype=np.float64)
        cos_all = np.full(len(cand_df), np.nan, dtype=np.float64)
        ent_all = np.full(len(cand_df), np.nan, dtype=np.float64)
        nspec_all = np.zeros(len(cand_df), dtype=np.int32)

        for pos_i in scored_pos:
            row_i = int(sl_idx[pos_i])
            mc = int(mol_sl[pos_i])
            smi = smis_sl[pos_i]
            entries = q_spec[mc]
            nspec_all[row_i] = len(entries)
            hyb_all[row_i] = S._candidate_similarity(entries, smi, sims_by_key, metric="hybrid", entropy_weight=entropy_weight)
            cos_all[row_i] = S._candidate_similarity(entries, smi, sims_by_key, metric="cosine", entropy_weight=entropy_weight)
            ent_all[row_i] = S._candidate_similarity(entries, smi, sims_by_key, metric="entropy", entropy_weight=entropy_weight)

        score_s = round(time.monotonic() - t_sc0, 2)
        tot_s = round(time.monotonic() - tc0, 2)

        out_df = pd.DataFrame({
            "dataset": cand_df["dataset"].astype(str),
            "molecule_id": cand_df["molecule_id"].astype(str),
            "key": cand_df["key"].astype(str),
            "orig_row": cand_df["orig_row"].to_numpy(np.int64),
            "in_shortlist": in_sl,
            "simulable": sim_flag_all,
            "iceberg_hybrid": hyb_all,
            "iceberg_cosine": cos_all,
            "iceberg_entropy": ent_all,
            "iceberg_n_spectra": nspec_all,
        })
        out_p = out_dir / f"dev_unseen_iceberg_{tag}.parquet"
        _write_parquet_atomic(out_df, out_p)
        log(
            f"  [{tag}] wrote {out_p.name} ({out_p.stat().st_size / 1e6:.2f} MB) in {tot_s}s "
            f"(sim={sim_counts['seconds']}s, score={score_s}s, finite={int(np.isfinite(hyb_all).sum()):,})"
        )

        # Record an Enveda shortlisted parity sample for EVERY checkpoint tag (filtered by winner_tag in eval_dev.py)
        p_mask = (cand_df["dataset"] == "enveda_natural_products") & in_sl & np.isfinite(hyb_all)
        p_sub = cand_df.loc[p_mask, ["dataset", "molecule_id", "key", "orig_row", "smiles"]].head(parity_n).copy()
        if len(p_sub):
            p_idx = p_sub.index.to_numpy()
            p_sub["checkpoint_tag"] = tag
            p_sub["iceberg_hybrid"] = hyb_all[p_idx]
            p_sub["iceberg_cosine"] = cos_all[p_idx]
            p_sub["iceberg_entropy"] = ent_all[p_idx]
            parity_parts.append(p_sub.reset_index(drop=True))
            _write_parquet_atomic(pd.concat(parity_parts, ignore_index=True), out_dir / "gpu_parity_sample.parquet")

        timing["checkpoints"][tag] = {
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": sim_counts["checkpoint_sha256"],
            "sim_seconds": sim_counts["seconds"],
            "score_seconds": score_s,
            "total_seconds": tot_s,
            "unique_smiles_per_s": round(len(unique_smis) / max(float(sim_counts["seconds"]), 1e-3), 2),
            "jobs_per_s": round(sum(want_n.values()) / max(float(sim_counts["seconds"]), 1e-3), 2),
            "empty": sim_counts["empty"],
            "raised": sim_counts["raised"],
            "finite_rows": int(np.isfinite(hyb_all).sum()),
        }
        timing["total_s"] = round(time.monotonic() - t0, 2)
        _write_json_atomic(timing, out_dir / "timing_benchmark.json")

    timing["total_s"] = round(time.monotonic() - t0, 2)
    _write_json_atomic(timing, out_dir / "timing_benchmark.json")
    log(f"All dev inference finished in {timing['total_s']}s -> {out_dir / 'timing_benchmark.json'}")
    return timing


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Batched ICEBERG dev folds 0-4 unseen top-100 inference (ZERO CASMI)")
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--spectra", required=True)
    ap.add_argument("--ckpt", action="append", required=True, help="tag=/path/to/ckpt.pt (repeatable)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--instrument", default="timsTOF")
    ap.add_argument("--energy-match", action="store_true", default=True)
    ap.add_argument("--no-energy-match", dest="energy_match", action="store_false")
    ap.add_argument("--null-energy", default="merge204060")
    ap.add_argument("--entropy-weight", type=float, default=0.5)
    ap.add_argument("--max-nodes", type=int, default=100)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--parity-n", type=int, default=32)
    ap.add_argument("--max-wall-seconds", type=float, default=0.0, help="Stop cleanly between checkpoints when elapsed >= limit (0=no limit)")
    return ap.parse_args(argv)


def main() -> None:
    a = parse_args()
    ckpts = [_parse_ckpt_arg(c) for c in a.ckpt]
    run_dev_inference(
        Path(a.candidates),
        Path(a.spectra),
        ckpts,
        Path(a.out_dir),
        instrument=a.instrument,
        energy_match=a.energy_match,
        null_energy=a.null_energy,
        entropy_weight=a.entropy_weight,
        max_nodes=a.max_nodes,
        device=a.device,
        threads=a.threads,
        batch_size=a.batch_size,
        parity_n=a.parity_n,
        max_wall_seconds=a.max_wall_seconds,
    )


if __name__ == "__main__":
    main()
