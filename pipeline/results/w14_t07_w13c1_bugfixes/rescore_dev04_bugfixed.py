"""Re-score affected `dev04_cube` molecules with W13-C1 Bugfixes (#82 per_candidate_formula + Probe 3 infer_missing_adduct).

Optimization (mathematically exact):
  - In `w13c1_v2_dev04_scores.parquet`, every candidate of molecule `m` was scored against
    Candidate `#0`'s neutral formula `F_0` (`base_candidates.parquet` first row per molecule).
  - Therefore, any shortlisted candidate with `F_k == F_0` and valid adduct ALREADY has its
    exact `(h2, h1_bce)` in `w13c1_v2_dev04_scores.parquet` (verified to `< 1e-4` on a sanity sample).
  - Only shortlisted rows with `F_k != F_0` OR belonging to a molecule with unknown adduct
    (`adduct_id < 0`, i.e. all 17 `timsbench_plant_standards` molecules) need re-scoring.
  - Shards affected molecules across `<= 4` MP workers (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`).

STRICT CASMI LOCK:
  - Calls `assert_no_casmi(...)` on all datasets.
  - NEVER reads `build/evaluation/casmi*` or `fold == "external_check"`.
  - Writes output parquet to this worktree's `build/w14_t07_w13c1_bugfixes/` (never `/home/dean/mass-spec/build/`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import rdMolDescriptors  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402
import torch  # noqa: E402

from pipeline.evaluation.dev04_cube import DEFAULT_SHARED_CUBE, DEV_DATASETS, assert_no_casmi  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.subformula_ranker.scorer import SubformulaRankerScorer  # noqa: E402
from pipeline.subformula_ranker.tokenizer import (  # noqa: E402
    ADDUCT_TO_ID,
    infer_adduct_from_precursor,
    tokenize_spectrum,
)

RESULTS_DIR = Path(__file__).resolve().parent
CKPT_PATH = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
OLD_SCORES_PATH = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
NEW_SCORES_PATH = OUT / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _score_shard(payload: dict[str, Any]) -> list[tuple[str, str, str, int, float, float]]:
    """Worker function: score one shard of `(ds, mid)` molecules on 1 CPU thread."""
    torch.set_num_threads(1)
    shard_id = int(payload["shard_id"])
    ckpt_path = Path(payload["ckpt_path"])
    pairs: list[tuple[str, str]] = payload["pairs"]
    mol_short: np.ndarray = payload["mol_short"]
    smiles_short: list[str] = payload["smiles_short"]
    row_keys: list[tuple[str, str, str, int]] = payload["row_keys"]
    mol_spectra: dict[int, list[dict[str, Any]]] = payload["mol_spectra"]

    t0 = time.time()
    scorer = SubformulaRankerScorer(
        ckpt_path, device="cpu", use_amp=False, mol_batch_size=256, spec_batch_size=128
    )
    raw = scorer.score_shortlist(
        mol_short=mol_short,
        smiles_short=smiles_short,
        mol_spectra=mol_spectra,
        n_mol=len(pairs),
        per_candidate_formula=True,
        infer_missing_adduct=True,
    )
    print(
        f"[{time.strftime('%H:%M:%S')}] shard {shard_id}: scored {len(smiles_short):,} rows "
        f"({len(scorer._smi_cache):,} uniq SMILES, {len(pairs):,} mols) in {time.time() - t0:.1f} s",
        flush=True,
    )
    out: list[tuple[str, str, str, int, float, float]] = []
    h2 = raw["h2"]
    h1 = raw["h1_bce"]
    for i, (ds_v, mid_v, key_v, row_v) in enumerate(row_keys):
        out.append((ds_v, mid_v, key_v, row_v, float(h2[i]), float(h1[i])))
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--patch-charged-only",
        action="store_true",
        help="Fast incremental patch: re-score only formally charged shortlist rows in existing NEW_SCORES_PATH",
    )
    ap.add_argument(
        "--strip-external-check-only",
        action="store_true",
        help="Filter existing NEW_SCORES_PATH strictly to dev04 folds 0..4 (0 external_check rows) and refresh diagnostic",
    )
    args = ap.parse_args()
    t0 = time.time()
    mols_df = pq.read_table(DEFAULT_SHARED_CUBE / "molecules.parquet").to_pandas()
    cands_df = pq.read_table(
        DEFAULT_SHARED_CUBE / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "in_shortlist", "is_answer"],
    ).to_pandas()
    assert_no_casmi(mols_df["dataset"].unique().tolist())
    assert_no_casmi(cands_df["dataset"].unique().tolist())

    # STRICT EXTERNAL_CHECK EXCLUSION (exact match to eval_w13c1_dev04.py:234-236)
    if "fold" in mols_df.columns:
        mols_df = mols_df[mols_df["fold"].astype(str).isin({"0", "1", "2", "3", "4"})].copy()
    allowed_pairs = set(zip(mols_df["dataset"].astype(str), mols_df["molecule_id"].astype(str)))
    cands_df = cands_df[
        [
            (str(d), str(m)) in allowed_pairs
            for d, m in zip(cands_df["dataset"].astype(str), cands_df["molecule_id"].astype(str))
        ]
    ].reset_index(drop=True)

    use_existing = (args.patch_charged_only or args.strip_external_check_only) and NEW_SCORES_PATH.is_file()
    base_scores_path = NEW_SCORES_PATH if use_existing else OLD_SCORES_PATH
    old_df = pq.read_table(base_scores_path).to_pandas()
    assert_no_casmi(old_df["dataset"].unique().tolist())
    old_df = old_df[
        [
            (str(d), str(m)) in allowed_pairs
            for d, m in zip(old_df["dataset"].astype(str), old_df["molecule_id"].astype(str))
        ]
    ].reset_index(drop=True)

    # Load dev04 spectra from evaluation/index.json (0 CASMI reads)
    with open(INPUTS / "evaluation" / "index.json", encoding="utf-8") as fh:
        eval_idx = json.load(fh)
    spec_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    has_unknown_adduct: set[tuple[str, str]] = set()
    for ds in DEV_DATASETS:
        sp = Path(eval_idx["datasets"][ds]["dir"]) / "queries" / "up_to_16_spectra.parquet"
        sdf = pq.read_table(
            sp,
            columns=[
                "molecule_id",
                "ms2_mzs",
                "ms2_normalized_intensities",
                "precursor_mz",
                "adduct",
                "collision_energy_ev",
            ],
        ).to_pandas()
        ds_ids = set(mols_df[mols_df["dataset"] == ds]["molecule_id"].astype(str))
        sdf["molecule_id"] = sdf["molecule_id"].astype(str)
        sdf = sdf[sdf["molecule_id"].isin(ds_ids)]
        for _, r in sdf.iterrows():
            pair = (ds, str(r["molecule_id"]))
            adduct_s = str(r["adduct"])
            if ADDUCT_TO_ID.get(adduct_s, -1) < 0:
                has_unknown_adduct.add(pair)
            spec_by_pair.setdefault(pair, []).append({
                "mzs": np.asarray(r["ms2_mzs"], dtype=np.float64),
                "intensities": np.asarray(r["ms2_normalized_intensities"], dtype=np.float64),
                "precursor_mz": float(r["precursor_mz"]),
                "adduct": adduct_s,
                "collision_energy_ev": r["collision_energy_ev"],
            })

    # Compute exact RDKit formula (raw & neutralized) per SMILES and Candidate #0 formula F_0
    smi_raw_cache: dict[str, str] = {}
    smi_neut_cache: dict[str, str] = {}
    uncharger = rdMolStandardize.Uncharger()

    def _get_f_raw(smi: str) -> str:
        if smi not in smi_raw_cache:
            m = Chem.MolFromSmiles(smi) if smi else None
            smi_raw_cache[smi] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ""
        return smi_raw_cache[smi]

    def _get_f_neut(smi: str) -> str:
        if smi not in smi_neut_cache:
            m = Chem.MolFromSmiles(smi) if smi else None
            if m is None:
                smi_neut_cache[smi] = ""
            else:
                f = rdMolDescriptors.CalcMolFormula(m)
                if "+" in f or "-" in f:
                    try:
                        u = uncharger.uncharge(m)
                        if u is not None:
                            f = rdMolDescriptors.CalcMolFormula(u)
                    except Exception:  # noqa: BLE001
                        pass
                    f = re.sub(r"[+-]\d*$", "", f)
                smi_neut_cache[smi] = f
        return smi_neut_cache[smi]

    f0_by_pair: dict[tuple[str, str], str] = {}
    for (ds, mid), grp in cands_df.groupby(["dataset", "molecule_id"], sort=False):
        f0_by_pair[(str(ds), str(mid))] = _get_f_raw(str(grp["smiles"].iloc[0]))

    sl_df = cands_df[cands_df["in_shortlist"].astype(bool)].copy()
    sl_df["_form_raw"] = [_get_f_raw(s) for s in sl_df["smiles"].astype(str)]
    sl_df["_form"] = [_get_f_neut(s) for s in sl_df["smiles"].astype(str)]
    sl_df["_f0"] = [
        f0_by_pair.get((str(d), str(m)), "")
        for d, m in zip(sl_df["dataset"].astype(str), sl_df["molecule_id"].astype(str))
    ]
    sl_df["_pair"] = list(zip(sl_df["dataset"].astype(str), sl_df["molecule_id"].astype(str)))

    if args.strip_external_check_only:
        need_mask = np.zeros(len(sl_df), dtype=bool)
    elif args.patch_charged_only:
        is_charged = sl_df["_form_raw"].str.contains(r"[+-]", regex=True, na=False)
        need_mask = is_charged & sl_df["_pair"].isin(spec_by_pair)
    else:
        # Only rows with F_k != F_0 OR unknown adduct need re-scoring
        need_mask = (
            ((sl_df["_form"] != sl_df["_f0"]) | sl_df["_pair"].isin(has_unknown_adduct))
            & sl_df["_pair"].isin(spec_by_pair)
        )
    need_df = sl_df[need_mask].reset_index(drop=True)
    affected_pairs = sorted(set(need_df["_pair"].tolist()))

    new_map: dict[tuple[str, str, str, int], tuple[float, float]] = {}
    if len(affected_pairs) > 0:
        _log(
            f"Exact delta re-score: {len(affected_pairs):,} mols, "
            f"{len(need_df):,} shortlist rows (F!=F0 or unknown_adduct), "
            f"{need_df['smiles'].nunique():,} unique SMILES across 4 MP workers"
        )

        # Shard affected_pairs round-robin into 4 balanced shards
        n_workers = 4
        shard_pairs: list[list[tuple[str, str]]] = [[] for _ in range(n_workers)]
        for idx, p in enumerate(affected_pairs):
            shard_pairs[idx % n_workers].append(p)

        payloads: list[dict[str, Any]] = []
        for wid in range(n_workers):
            spairs = shard_pairs[wid]
            if not spairs:
                continue
            p_set = set(spairs)
            p_to_i = {p: i for i, p in enumerate(spairs)}
            sub = need_df[need_df["_pair"].isin(p_set)]
            payloads.append({
                "shard_id": wid,
                "ckpt_path": str(CKPT_PATH),
                "pairs": spairs,
                "mol_short": np.array([p_to_i[p] for p in sub["_pair"]], dtype=np.int64),
                "smiles_short": sub["smiles"].astype(str).tolist(),
                "row_keys": list(
                    zip(
                        sub["dataset"].astype(str),
                        sub["molecule_id"].astype(str),
                        sub["key"].astype(str),
                        sub["orig_row"].to_numpy(dtype=np.int64).tolist(),
                    )
                ),
                "mol_spectra": {i: spec_by_pair[p] for i, p in enumerate(spairs)},
            })

        with ProcessPoolExecutor(max_workers=min(n_workers, len(payloads))) as ex:
            for shard_res in ex.map(_score_shard, payloads):
                for ds_v, mid_v, key_v, row_v, h2_v, h1_v in shard_res:
                    new_map[(ds_v, mid_v, key_v, row_v)] = (h2_v, h1_v)

    # Merge updated raw h2 & h1_bce into copy of old_df
    out_df = old_df.copy()
    h2_arr = out_df["h2"].to_numpy(dtype=np.float64).copy()
    h1_arr = out_df["h1_bce"].to_numpy(dtype=np.float64).copy()
    n_updated = 0
    for i, (ds_v, mid_v, key_v, row_v) in enumerate(
        zip(
            out_df["dataset"].astype(str),
            out_df["molecule_id"].astype(str),
            out_df["key"].astype(str),
            out_df["orig_row"].to_numpy(dtype=np.int64),
        )
    ):
        hit = new_map.get((ds_v, mid_v, key_v, int(row_v)))
        if hit is not None:
            h2_arr[i] = hit[0]
            h1_arr[i] = hit[1]
            n_updated += 1
    out_df["h2"] = h2_arr.astype(np.float32)
    out_df["h1_bce"] = h1_arr.astype(np.float32)

    NEW_SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), NEW_SCORES_PATH)
    pq_size = int(NEW_SCORES_PATH.stat().st_size)
    pq_sha = _sha256_file(NEW_SCORES_PATH)
    _log(
        f"Wrote {NEW_SCORES_PATH} ({len(out_df):,} rows, 0 external_check rows, "
        f"{n_updated:,} shortlist rows updated, {pq_size:,} bytes, sha256={pq_sha})"
    )

    # Detailed Probe 3 verification on all 17 timsbench molecules (especially ev-70f7877841ae4d90)
    scorer_diag = SubformulaRankerScorer(CKPT_PATH, device="cpu", use_amp=False)
    tb_diag: list[dict[str, Any]] = []
    tb_sl = sl_df[sl_df["dataset"] == "timsbench_plant_standards"]
    for mid, grp in tb_sl.groupby("molecule_id", sort=True):
        mid_s = str(mid)
        pair = ("timsbench_plant_standards", mid_s)
        ans = grp[grp["is_answer"].astype(bool)]
        truth_form = str(ans["_form"].iloc[0]) if len(ans) else ""
        recs = spec_by_pair[pair]
        spec_infos = []
        for rec in recs:
            inferred = infer_adduct_from_precursor(rec["precursor_mz"], truth_form)
            tok_old = tokenize_spectrum(
                rec["mzs"], rec["intensities"], rec["precursor_mz"], truth_form, rec["adduct"],
                cfg=scorer_diag.tok_cfg, infer_missing_adduct=False,
            )
            tok_new = tokenize_spectrum(
                rec["mzs"], rec["intensities"], rec["precursor_mz"], truth_form, rec["adduct"],
                cfg=scorer_diag.tok_cfg, infer_missing_adduct=True,
            )
            spec_infos.append({
                "precursor_mz": round(float(rec["precursor_mz"]), 6),
                "raw_adduct": rec["adduct"],
                "inferred_adduct": inferred,
                "num_peaks": int(tok_new["num_peaks"]),
                "assigned_old": int(tok_old["assigned_flag"].sum()),
                "assigned_new": int(tok_new["assigned_flag"].sum()),
            })
        tb_diag.append({
            "molecule_id": mid_s,
            "truth_formula": truth_form,
            "n_spectra": len(recs),
            "total_peaks": sum(x["num_peaks"] for x in spec_infos),
            "total_assigned_old": sum(x["assigned_old"] for x in spec_infos),
            "total_assigned_new": sum(x["assigned_new"] for x in spec_infos),
            "inferred_adducts": sorted({str(x["inferred_adduct"]) for x in spec_infos}),
            "spectra": spec_infos,
        })

    diag_report = {
        "casmi_files_read": 0,
        "external_check_rows_written": 0,
        "dev04_fold04_rows_written": len(out_df),
        "elapsed_seconds": round(time.time() - t0, 2),
        "n_affected_molecules": len(affected_pairs),
        "n_shortlist_rows_rescored": len(need_df),
        "n_shortlist_rows_updated": n_updated,
        "output_parquet": str(NEW_SCORES_PATH),
        "output_parquet_size_bytes": pq_size,
        "output_parquet_sha256": pq_sha,
        "timsbench_probe3_recovery": tb_diag,
    }
    diag_path = RESULTS_DIR / "rescore_diagnostic.json"
    diag_path.write_text(json.dumps(diag_report, indent=2), encoding="utf-8")
    _log(f"Wrote {diag_path}")
    ev_row = next((x for x in tb_diag if x["molecule_id"] == "ev-70f7877841ae4d90"), None)
    if ev_row:
        _log(
            f"ev-70f7877841ae4d90: inferred={ev_row['inferred_adducts']}, "
            f"assigned_peaks {ev_row['total_assigned_old']}/{ev_row['total_peaks']} -> "
            f"{ev_row['total_assigned_new']}/{ev_row['total_peaks']}"
        )
    tot_p = sum(x["total_peaks"] for x in tb_diag)
    tot_old = sum(x["total_assigned_old"] for x in tb_diag)
    tot_new = sum(x["total_assigned_new"] for x in tb_diag)
    _log(f"All 17 timsbench mols: assigned peaks {tot_old}/{tot_p} -> {tot_new}/{tot_p}")


if __name__ == "__main__":
    main()
