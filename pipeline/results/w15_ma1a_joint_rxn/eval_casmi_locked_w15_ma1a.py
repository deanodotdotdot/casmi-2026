"""Single locked external CASMI check for Wave 15 Multi-Adduct W13-C1 (`MA-1A-Joint-Rxn` / calibrated ensemble).

Enforces `judge.enforce_casmi_guard(..., casmi_locked=True, reviewer_pass_record=...)` BEFORE reading any CASMI file.
Runs exact production `SubformulaRankerScorer` (`per_candidate_formula=True, infer_missing_adduct=True`) +
`combine_multiseed_zscores` (when `--extra-ckpt` is passed) + `apply_conditional_variance_locked_blend`
(`mode="mol_top1_pubchem"`, `w_base=0.02`, `w_pub=0.35`, `h1_frac`, exact `stdR == 1.0`, `0%` prior shrinkage) on
`CASMI 2022 transfer` (468) and `CASMI 2017` (164) across `noref`, `twins`, `nolib`.

Reads real index annotation flags from `INPUTS/formula_to_isomer/index/index.arrow` for live production parity on
`is_pubchem_only`. Evaluates paired `judge.py dirs --casmi-locked` against BOTH:
  1. `base_no_w13c1` (`w = 0.000`)
  2. shipped `W13-C1 v2 + T07/T08` (`w13c1_subformula_v2_last.pt`, `per_candidate_formula=True`,
     `infer_missing_adduct=True`, `mol_top1_pubchem`, `w_base=0.02`, `w_pub=0.35`, `h1_frac=0.25`)

Zero fitting or tuning on CASMI; 0.0 CU CPU-only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.ipc as pa_ipc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import judge  # noqa: E402
from pipeline.isomer_rank import colab_batch_score as CBS  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.subformula_ranker.conditional_blend import blend_from_raw_w13c1  # noqa: E402
from pipeline.subformula_ranker.scorer import (  # noqa: E402
    SubformulaRankerScorer,
    combine_multiseed_zscores,
    sha256_file,
)

CASMI_DATASETS: tuple[str, ...] = ("casmi2022_transfer", "casmi2017")
STAGE_BASE = INPUTS / "casmi_reach_v2_cache" / "stage_base"
SHIPPED_V2_CKPT = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
INDEX_ARROW = INPUTS / "formula_to_isomer" / "index" / "index.arrow"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_real_annotated_keys(target_keys: set[str]) -> set[str]:
    """Stream `index.arrow` for `target_keys` and return those with any `ANNOTATION_FLAGS` set (live production parity)."""
    ann_keys: set[str] = set()
    if not target_keys:
        return ann_keys
    with open(INDEX_ARROW, "rb") as fh:
        reader = pa_ipc.open_file(fh)
        flag_cols = [c for c in rank_score.ANNOTATION_FLAGS if c in reader.schema.names]
        keep_cols = ["key", *flag_cols]
        col_indices = [reader.schema.get_field_index(c) for c in keep_cols]
        for bi in range(reader.num_record_batches):
            batch = reader.get_batch(bi)
            keys = batch.column(col_indices[0]).to_pylist()
            hits = [i for i, k in enumerate(keys) if k in target_keys]
            if not hits:
                continue
            ann = np.zeros(len(hits), dtype=bool)
            for ci in col_indices[1:]:
                arr = batch.column(ci).take(pa.array(hits, type=pa.int32())).to_numpy(zero_copy_only=False)
                ann |= np.asarray(pd.Series(arr).fillna(False).to_numpy(), dtype=bool)
            for idx_local, is_ann in enumerate(ann):
                if is_ann:
                    ann_keys.add(str(keys[hits[idx_local]]))
    return ann_keys


def _rerank_df(df: pd.DataFrame, *, use_promoted: bool) -> pd.DataFrame:
    out = df.copy()
    if not use_promoted:
        out["promoted"] = False
    prom = out["promoted"].to_numpy(dtype=bool)
    lib_cos = np.nan_to_num(out["library_cosine"].to_numpy(dtype=np.float64), nan=-1e9)
    sc = np.nan_to_num(out["score"].to_numpy(dtype=np.float64), nan=-1e9)
    frank = out["formula_rank"].to_numpy(dtype=np.int64)

    out["_sort_prom"] = np.where(prom, 0, 1)
    out["_sort_lib"] = np.where(prom, -lib_cos, 0.0)
    out["_sort_sc"] = -sc
    out["_sort_fr"] = frank
    out = out.sort_values(
        ["molecule_id", "_sort_prom", "_sort_lib", "_sort_sc", "_sort_fr"],
        kind="mergesort",
    ).reset_index(drop=True)
    out["rank"] = out.groupby("molecule_id", sort=False).cumcount().astype(np.int32) + 1
    return out.drop(columns=["_sort_prom", "_sort_lib", "_sort_sc", "_sort_fr"])


def _score_ensemble(
    ckpts: list[Path],
    *,
    mol_short: np.ndarray,
    smiles_short: list[str],
    mol_spectra: dict[int, list[dict[str, Any]]],
    n_mol: int,
) -> dict[str, np.ndarray]:
    raw_list = []
    for p in ckpts:
        scorer = SubformulaRankerScorer(p, device="cpu", use_amp=False)
        raw_list.append(
            scorer.score_shortlist(
                mol_short=mol_short,
                smiles_short=smiles_short,
                mol_spectra=mol_spectra,
                n_mol=n_mol,
                per_candidate_formula=True,
                infer_missing_adduct=True,
            )
        )
        del scorer
    if len(raw_list) == 1:
        return raw_list[0]
    return combine_multiseed_zscores(raw_list, mol_short, n_mol)


def _apply_blend_and_write(
    df_mode: pd.DataFrame,
    *,
    mid_to_idx: dict[str, int],
    n_mol: int,
    z_map: dict[tuple[str, str], tuple[float, float]] | None,
    ann_keys: set[str],
    w_base: float,
    w_pub: float,
    h1_frac: float,
    use_promoted: bool,
    out_dir: Path,
    molecules_pq: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    df_out = df_mode.copy()
    b_st: dict[str, Any] = {"noop": True}
    if z_map is not None:
        m_idx = df_out["molecule_id"].astype(str).map(mid_to_idx).to_numpy(dtype=np.int64)
        h2_arr = np.full(len(df_out), np.nan, dtype=np.float64)
        h1_arr = np.full(len(df_out), np.nan, dtype=np.float64)
        is_pub = np.zeros(len(df_out), dtype=bool)
        for i, (m, k) in enumerate(zip(df_out["molecule_id"].astype(str), df_out["key"].astype(str))):
            pair = z_map.get((m, k))
            if pair is not None:
                h2_arr[i], h1_arr[i] = pair
            is_pub[i] = k not in ann_keys
        prior = np.nan_to_num(df_out["prior"].to_numpy(dtype=np.float64), nan=0.0)
        formula = np.nan_to_num(df_out["formula"].to_numpy(dtype=np.float64), nan=0.0)
        score_base = np.nan_to_num(df_out["score"].to_numpy(dtype=np.float64), nan=0.0)
        sp_base = score_base - prior - formula
        sp_new, b_st = blend_from_raw_w13c1(
            sp_base,
            h2_arr,
            h1_arr,
            m_idx,
            n_mol,
            base_score=score_base,
            is_pubchem_only=is_pub,
            mode="mol_top1_pubchem",
            w_base=w_base,
            w_pub=w_pub,
            h1_frac=h1_frac,
        )
        assert abs(float(b_st["mean_std_ratio"]) - 1.0) < 1e-6, f"stdR drift: {b_st}"
        df_out["score"] = score_base + (sp_new - sp_base)
    df_out = _rerank_df(df_out, use_promoted=use_promoted)
    pq.write_table(pa.Table.from_pandas(df_out, preserve_index=False), out_dir / "ranked.parquet")
    shutil.copyfile(molecules_pq, out_dir / "molecules.parquet")
    return b_st


def _run_judge(
    work: Path,
    *,
    base_prefix: str,
    var_prefix: str,
    reviewer_pass_record: Path,
    out_json: Path,
    branch: str,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(ROOT / "pipeline/evaluation/judge.py"),
        "dirs",
        "--casmi-locked",
        "--reviewer-pass-record", str(reviewer_pass_record),
        "--datasets", ",".join(CASMI_DATASETS),
        "--base-noref-dir", str(work / f"{base_prefix}_noref"),
        "--base-twins-dir", str(work / f"{base_prefix}_twins"),
        "--base-nolib-dir", str(work / f"{base_prefix}_nolib"),
        "--noref-dir", str(work / f"{var_prefix}_noref"),
        "--twins-dir", str(work / f"{var_prefix}_twins"),
        "--nolib-dir", str(work / f"{var_prefix}_nolib"),
        "--branch", branch,
        "--track", "track3",
        "--no-log",
        "--out-json", str(out_json),
    ]
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise SystemExit(res.returncode)
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Single locked external CASMI check for Wave 15 Multi-Adduct W13-C1")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--extra-ckpt", type=Path, action="append", default=[])
    ap.add_argument("--w-base", type=float, default=0.02)
    ap.add_argument("--w-pub", type=float, default=0.35)
    ap.add_argument("--h1-frac", type=float, default=0.25)
    ap.add_argument("--reviewer-pass-record", type=Path, required=True)
    ap.add_argument("--casmi-locked", action="store_true")
    ap.add_argument("--work-dir", type=Path, default=OUT / "w15_ma1a_joint_rxn" / "casmi_locked_dirs")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--branch", type=str, default="w15-ma1a-integrate")
    args = ap.parse_args()

    # Enforce strict CASMI guard BEFORE touching any CASMI file
    judge.enforce_casmi_guard(
        CASMI_DATASETS,
        casmi_locked=bool(args.casmi_locked),
        reviewer_pass_record=args.reviewer_pass_record,
    )
    for ds in CASMI_DATASETS:
        CBS.enforce_casmi_lock(
            dataset=ds,
            casmi_locked=bool(args.casmi_locked),
            reviewer_pass_record=args.reviewer_pass_record,
        )

    t0 = time.time()
    cand_ckpts = [args.ckpt.resolve(), *[p.resolve() for p in args.extra_ckpt]]
    for p in (*cand_ckpts, SHIPPED_V2_CKPT):
        if not p.is_file():
            raise FileNotFoundError(f"missing checkpoint: {p}")

    work = args.work_dir
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for prefix in ("base", "v2_t07", "w15_ma1a"):
        for mode in ("noref", "twins", "nolib"):
            (work / f"{prefix}_{mode}").mkdir(parents=True, exist_ok=True)

    # First collect all unique candidate keys across the two CASMI datasets so index.arrow streams ONCE
    all_keys: set[str] = set()
    ds_frames: dict[str, tuple[pd.DataFrame, pd.DataFrame, Path, Path]] = {}
    for ds in CASMI_DATASETS:
        noref_dir = STAGE_BASE / ds / "noref"
        twins_dir = STAGE_BASE / ds / "twins"
        rec = json.loads((noref_dir / "record.json").read_text(encoding="utf-8"))
        spectra_path = Path(rec["input"]["spectra"])
        df_nr = pd.read_parquet(noref_dir / "ranked.parquet")
        df_tw = pd.read_parquet(twins_dir / "ranked.parquet")
        all_keys.update(df_nr["key"].astype(str).tolist())
        all_keys.update(df_tw["key"].astype(str).tolist())
        ds_frames[ds] = (df_nr, df_tw, spectra_path, noref_dir / "molecules.parquet")

    _log(f"Streaming real index.arrow annotation flags for {len(all_keys):,} unique CASMI candidate keys...")
    ann_keys = _load_real_annotated_keys(all_keys)
    _log(f"Found {len(ann_keys):,} annotated keys ({100.0 * len(ann_keys) / max(1, len(all_keys)):.1f}%)")

    stats_by_ds: dict[str, Any] = {}
    for ds in CASMI_DATASETS:
        t_ds = time.time()
        df_nr, df_tw, spectra_path, mols_pq = ds_frames[ds]
        mols = sorted(df_nr["molecule_id"].astype(str).unique().tolist())
        mid_to_idx = {m: i for i, m in enumerate(mols)}
        n_mol = len(mols)

        sfr_spec = read_spectra(spectra_path, mols, ranker_columns=True)
        mol_spectra: dict[int, list[dict[str, Any]]] = {i: [] for i in range(n_mol)}
        s_off = sfr_spec["off"]
        energies = sfr_spec.get("energies")
        polarities = sfr_spec.get("polarity")
        for si in range(len(sfr_spec["mol"])):
            mi = int(sfr_spec["mol"][si])
            a0, a1 = int(s_off[si]), int(s_off[si + 1])
            add_s = str(sfr_spec["adduct"][si])
            pol_v = None
            if polarities is not None:
                pv = str(polarities[si] or "").strip().lower()
                if pv in ("pos", "positive", "+"):
                    pol_v = "pos"
                elif pv in ("neg", "negative", "-"):
                    pol_v = "neg"
            if pol_v is None and add_s:
                pol_v = "pos" if add_s.endswith("+") else ("neg" if add_s.endswith("-") else None)
            mol_spectra[mi].append({
                "mzs": sfr_spec["mz"][a0:a1],
                "intensities": sfr_spec["it"][a0:a1],
                "precursor_mz": float(sfr_spec["precursor_mz"][si]),
                "adduct": add_s,
                "polarity": pol_v,
                "collision_energy_ev": energies[si] if energies is not None else None,
            })

        mol_short = df_nr["molecule_id"].astype(str).map(mid_to_idx).to_numpy(dtype=np.int64)
        smiles_short = df_nr["smiles"].astype(str).tolist()

        _log(f"Scoring shipped W13-C1 v2+T07 on {ds} ({n_mol} mols, {len(df_nr):,} rows)...")
        raw_v2 = _score_ensemble([SHIPPED_V2_CKPT], mol_short=mol_short, smiles_short=smiles_short,
                                 mol_spectra=mol_spectra, n_mol=n_mol)
        _log(f"Scoring Wave 15 Multi-Adduct ({len(cand_ckpts)} ckpt) on {ds}...")
        raw_w15 = _score_ensemble(cand_ckpts, mol_short=mol_short, smiles_short=smiles_short,
                                  mol_spectra=mol_spectra, n_mol=n_mol)

        # Single checkpoint uses raw (h2, h1_bce) for exact stage.py parity; multi-ckpt uses z-calibrated ensemble
        v2_h2, v2_h1 = raw_v2["h2"], raw_v2["h1_bce"]
        w15_h2 = raw_w15["h2"] if len(cand_ckpts) == 1 else raw_w15["z_h2"]
        w15_h1 = raw_w15["h1_bce"] if len(cand_ckpts) == 1 else raw_w15["z_h1_bce"]
        z_v2 = {(str(m), str(k)): (float(a), float(b))
                for m, k, a, b in zip(df_nr["molecule_id"], df_nr["key"], v2_h2, v2_h1)}
        z_w15 = {(str(m), str(k)): (float(a), float(b))
                 for m, k, a, b in zip(df_nr["molecule_id"], df_nr["key"], w15_h2, w15_h1)}

        # Standalone MRR@25 (pure W13-C1 z-blend)
        truth = judge._load_truth_keys([ds])
        standalone: dict[str, float] = {}
        for tag, rdict, hf in (("v2_t07", raw_v2, 0.25), ("w15_ma1a", raw_w15, args.h1_frac)):
            zb = (1.0 - hf) * rdict["z_h2"] + hf * rdict["z_h1_bce"]
            mrrs = []
            for m_id in mols:
                tkeys = truth.get(m_id, set())
                mask = (df_nr["molecule_id"].astype(str) == m_id).to_numpy()
                ks = df_nr.loc[mask, "key"].astype(str).to_numpy()
                vs = zb[mask]
                ans_mask = np.array([k in tkeys for k in ks], dtype=bool)
                if not ans_mask.any():
                    mrrs.append(0.0)
                    continue
                av = float(np.max(vs[ans_mask]))
                r = 1 + int(np.sum(vs > av))
                mrrs.append((1.0 / r) if r <= 25 else 0.0)
            standalone[tag] = round(float(np.mean(mrrs)), 6)

        mode_stats: dict[str, Any] = {}
        for mode_name, df_mode, use_prom in (("noref", df_nr, True), ("twins", df_tw, True), ("nolib", df_nr, False)):
            _apply_blend_and_write(df_mode, mid_to_idx=mid_to_idx, n_mol=n_mol, z_map=None, ann_keys=ann_keys,
                                   w_base=0.0, w_pub=0.0, h1_frac=0.25, use_promoted=use_prom,
                                   out_dir=work / f"base_{mode_name}" / ds, molecules_pq=mols_pq)
            st_v2 = _apply_blend_and_write(df_mode, mid_to_idx=mid_to_idx, n_mol=n_mol, z_map=z_v2, ann_keys=ann_keys,
                                           w_base=args.w_base, w_pub=args.w_pub, h1_frac=0.25, use_promoted=use_prom,
                                           out_dir=work / f"v2_t07_{mode_name}" / ds, molecules_pq=mols_pq)
            st_w15 = _apply_blend_and_write(df_mode, mid_to_idx=mid_to_idx, n_mol=n_mol, z_map=z_w15, ann_keys=ann_keys,
                                            w_base=args.w_base, w_pub=args.w_pub, h1_frac=args.h1_frac, use_promoted=use_prom,
                                            out_dir=work / f"w15_ma1a_{mode_name}" / ds, molecules_pq=mols_pq)
            mode_stats[mode_name] = {"v2_t07": st_v2, "w15_ma1a": st_w15}

        stats_by_ds[ds] = {
            "n_molecules": n_mol,
            "n_candidates": len(df_nr),
            "standalone_mrr25": standalone,
            "standalone_diff": round(standalone["w15_ma1a"] - standalone["v2_t07"], 6),
            "seconds": round(time.time() - t_ds, 2),
            "blend_stats": mode_stats,
        }
        _log(f"  {ds}: standalone v2_t07={standalone['v2_t07']:.4f} w15_ma1a={standalone['w15_ma1a']:.4f} "
             f"({stats_by_ds[ds]['standalone_diff']:+.4f}) in {stats_by_ds[ds]['seconds']} s")

    _log("Running official judge.py dirs --casmi-locked (vs base_no_w13c1 and vs shipped v2_t07)...")
    j_vs_base = _run_judge(work, base_prefix="base", var_prefix="w15_ma1a",
                           reviewer_pass_record=args.reviewer_pass_record,
                           out_json=args.out_dir / "casmi_locked_judge_vs_base.json", branch=args.branch)
    j_vs_v2 = _run_judge(work, base_prefix="v2_t07", var_prefix="w15_ma1a",
                         reviewer_pass_record=args.reviewer_pass_record,
                         out_json=args.out_dir / "casmi_locked_judge_vs_v2_t07.json", branch=args.branch)

    summary = {
        "schema_version": "w15_ma1a_casmi_locked/v1",
        "ckpts": [{"path": str(p), "sha256": sha256_file(p)} for p in cand_ckpts],
        "shipped_v2_ckpt": {"path": str(SHIPPED_V2_CKPT), "sha256": sha256_file(SHIPPED_V2_CKPT)},
        "blend": {"mode": "mol_top1_pubchem", "w_base": args.w_base, "w_pub": args.w_pub, "h1_frac": args.h1_frac},
        "reviewer_pass_record": str(args.reviewer_pass_record),
        "datasets": stats_by_ds,
        "judge_vs_base_verdict": j_vs_base.get("verdict"),
        "judge_vs_v2_t07_verdict": j_vs_v2.get("verdict"),
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_summary = args.out_dir / "casmi_locked_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _log(f"Done in {summary['elapsed_s']} s -> {out_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
