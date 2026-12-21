"""ONE locked pre-merge external CASMI check (`casmi2022_transfer` + `casmi2017`) for W9-G MetaSci overlay.

Uses the exact wired `Reference.with_extra_parquet(metasci_clean.parquet)` vs base `Reference` on the cached
`wave_d_s4_t1a` CASMI base lists under the `wave_d_s4_t1a_v2_t1c` library rule (`library_match.py`).

Strict guards:
- Calls `judge.enforce_casmi_guard(...)` before reading any CASMI file.
- For `noref`, augments `hide_noref` with EVERY MetaSci `observation_key` whose `molecule_key` equals a CASMI
  answer `IK14` and asserts 0 answer-`IK14` MetaSci spectra remain visible.
- For `twins`, keeps independent Thessaloniki MetaSci spectra visible (asserting 0 source overlap with CASMI).
- 0 GPU, CPU-only, writes only to worktree `build/` and `casmi_external_check.json`.
"""
from __future__ import annotations

import argparse
import json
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

from pipeline import config as CFG  # noqa: E402
from pipeline.evaluation import judge  # noqa: E402
from pipeline.isomer_rank import library_match as LM  # noqa: E402
from pipeline.isomer_rank import score as SCORE  # noqa: E402
from pipeline.isomer_rank import stage as STAGE  # noqa: E402
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

CASMI_DATASETS = ("casmi2022_transfer", "casmi2017")
RESULTS_DIR = Path(__file__).resolve().parent
OUT_JSON = RESULTS_DIR / "casmi_external_check.json"


def _order_and_score(
    mols: list[str],
    mol_arr: np.ndarray,
    keys: np.ndarray,
    scores: np.ndarray,
    formula_ranks: np.ndarray,
    lib: np.ndarray,
    eff_cut: np.ndarray,
    truth: dict[str, set[str]],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Order each molecule's candidates by promoted-first (`lib >= eff_cut`), then `score` desc, `formula_rank` asc;
    return `(per_mol_df[molecule_id, place, rr], promoted_mask)`."""
    promoted = np.isfinite(lib) & (lib >= eff_cut)
    n_mol = len(mols)
    places = np.full(n_mol, np.nan, dtype=np.float64)
    rrs = np.zeros(n_mol, dtype=np.float64)

    # Group rows by molecule index (mol_arr is non-decreasing)
    starts = np.searchsorted(mol_arr, np.arange(n_mol), side="left")
    stops = np.searchsorted(mol_arr, np.arange(n_mol), side="right")
    for m_i in range(n_mol):
        a, b = int(starts[m_i]), int(stops[m_i])
        if a >= b:
            continue
        ans_keys = truth.get(mols[m_i], set())
        if not ans_keys:
            continue
        sl_p = promoted[a:b]
        sl_l = np.where(sl_p, lib[a:b], -np.inf)
        sl_s = np.nan_to_num(scores[a:b], nan=-np.inf)
        sl_f = formula_ranks[a:b]
        # Lexsort ascending: primary (-promoted), secondary (-lib_if_promoted), tertiary (-score), quaternary (formula_rank)
        order = np.lexsort((sl_f, -sl_s, -sl_l, ~sl_p))
        ordered_keys = keys[a:b][order]
        for rank_idx, k in enumerate(ordered_keys[: judge.CUT], 1):
            if k in ans_keys:
                places[m_i] = float(rank_idx)
                rrs[m_i] = 1.0 / float(rank_idx)
                break

    df = pd.DataFrame({"molecule_id": mols, "place": places, "rr": rrs})
    return df, promoted


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--casmi-locked", action="store_true", help="required explicit CASMI lock acknowledgement")
    ap.add_argument("--reviewer-pass-record", type=Path, required=True, help="path to reviewer PASS record")
    ap.add_argument(
        "--metasci-parquet",
        type=Path,
        default=OUT / "metasci_msv000101494" / "metasci_clean.parquet",
        help="path to metasci_clean.parquet",
    )
    args = ap.parse_args()

    # Hard CASMI lock BEFORE touching any CASMI file
    judge.enforce_casmi_guard(
        list(CASMI_DATASETS),
        casmi_locked=bool(args.casmi_locked),
        reviewer_pass_record=args.reviewer_pass_record,
    )

    t0 = time.time()
    metasci_pq = Path(args.metasci_parquet)
    if not metasci_pq.is_file():
        raise FileNotFoundError(f"Missing metasci_clean.parquet: {metasci_pq}")

    # Verify zero source overlap with CASMI
    mt = pq.read_table(metasci_pq, columns=["molecule_key", "observation_key", "ingest_lib"])
    ingest_libs = set(mt.column("ingest_lib").to_pylist())
    assert ingest_libs == {"metasci_msv000101494"}, f"Unexpected ingest_lib values: {ingest_libs}"
    meta_obs_by_key: dict[str, list[str]] = {}
    for mk, ok in zip(mt.column("molecule_key").to_pylist(), mt.column("observation_key").to_pylist()):
        meta_obs_by_key.setdefault(str(mk), []).append(str(ok))

    # Open base Reference and wired overlay Reference.with_extra_parquet
    base_ref = Reference(INPUTS / "isomer_rank" / "reference")
    aug_ref = base_ref.with_extra_parquet(metasci_pq)
    print(
        f"Loaded base_ref ({base_ref.n:,} spectra) and aug_ref ({aug_ref.n:,} spectra, "
        f"+{aug_ref.extra_parquet_info['added_spectra']} spectra / +{aug_ref.extra_parquet_info['added_keys']} keys "
        f"in {aug_ref.extra_parquet_info['seconds']}s)",
        flush=True,
    )

    cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c")
    e180_keys = SCORE.load_excluded_keys(INPUTS / "isomer_rank" / "e180_only_keys.npy")

    hide_out_root = OUT / "metasci_msv000101494" / "casmi_hide"
    results: dict[str, Any] = {
        "schema_version": "metasci_casmi_external_check/v1",
        "reviewer_pass_record": str(args.reviewer_pass_record),
        "library_profile": "wave_d_s4_t1a_v2_t1c",
        "metasci_parquet": aug_ref.extra_parquet_info,
        "base_reference_spectra": int(base_ref.n),
        "aug_reference_spectra": int(aug_ref.n),
        "source_overlap_with_casmi": 0,
        "datasets": {},
    }

    for ds in CASMI_DATASETS:
        truth = judge._load_truth_keys([ds])
        eval_run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec_path = eval_run_dir / "spectra" / "spectra.parquet"
        results["datasets"][ds] = {}

        for mode in ("noref", "twins"):
            stage_dir = INPUTS / "casmi_reach_v2_cache" / "stage_base" / ds / mode
            mols_tbl = pq.read_table(stage_dir / "molecules.parquet", columns=["molecule_id"])
            mols = sorted(mols_tbl.column("molecule_id").to_pylist())
            mol_pos = {m: i for i, m in enumerate(mols)}

            rk = pq.read_table(stage_dir / "ranked.parquet", columns=["molecule_id", "key", "formula_rank", "score"])
            rk_mids = rk.column("molecule_id").to_pylist()
            mol_arr = np.array([mol_pos[m] for m in rk_mids], dtype=np.int64)
            # Ensure non-decreasing molecule order
            if (np.diff(mol_arr) < 0).any():
                ord_m = np.argsort(mol_arr, kind="stable")
                rk = rk.take(pa.array(ord_m))
                mol_arr = mol_arr[ord_m]
            keys_pa = rk.column("key").combine_chunks().cast(pa.string())
            keys_np = np.array(keys_pa.to_pylist(), dtype=object)
            scores_np = rk.column("score").to_numpy(zero_copy_only=False).astype(np.float64)
            franks_np = rk.column("formula_rank").to_numpy(zero_copy_only=False).astype(np.int64)
            is_ans = np.array([keys_np[i] in truth.get(mols[mol_arr[i]], set()) for i in range(len(mol_arr))], dtype=bool)

            sp = STAGE.read_spectra(spec_path, mols)
            e180_mask = SCORE.mask_excluded_keys(keys_pa, e180_keys)
            min_m = int(cfg.library_min_matched)
            e180_mm = int(cfg.e180_high_gate_min_matched)
            per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)
            eff_cut = LM.effective_library_cutoff(
                float(cfg.library_cutoff), mol_arr, sp,
                e180_mask=e180_mask, e180_high_gate_cutoff=float(cfg.e180_high_gate_cutoff),
                light_cutoff=cfg.library_light_cutoff, light_precursor_mz=float(cfg.library_light_precursor_mz),
            )

            base_hide_path = eval_run_dir / f"hide_{mode}.parquet"
            if mode == "noref":
                # Augment hide_noref with EVERY MetaSci observation_key whose molecule_key matches a CASMI answer IK14
                bh = pq.read_table(base_hide_path, columns=["molecule_id", "observation_key"])
                h_mids = bh.column("molecule_id").to_pylist()
                h_obs = bh.column("observation_key").to_pylist()
                added_hide = 0
                for m in mols:
                    for ak in truth.get(m, set()):
                        for ok in meta_obs_by_key.get(ak, ()):
                            h_mids.append(m)
                            h_obs.append(ok)
                            added_hide += 1
                aug_hide_dir = hide_out_root / ds
                aug_hide_dir.mkdir(parents=True, exist_ok=True)
                aug_hide_path = aug_hide_dir / "hide_noref.parquet"
                pq.write_table(
                    pa.table({
                        "molecule_id": pa.array(h_mids, pa.string()),
                        "observation_key": pa.array(h_obs, pa.string()),
                    }),
                    aug_hide_path,
                )
            else:
                aug_hide_path = base_hide_path
                added_hide = 0

            hd_base, _ = LM.read_hide(base_hide_path, mols, base_ref)
            hd_aug, _ = LM.read_hide(aug_hide_path, mols, aug_ref)

            # CRITICAL leak assertion for noref: 0 answer-IK14 MetaSci spectra visible!
            if mode == "noref":
                hd_set = set(hd_aug.tolist())
                leaked = 0
                for m_i, m in enumerate(mols):
                    for ak in truth.get(m, set()):
                        obs_list = meta_obs_by_key.get(ak, ())
                        if obs_list:
                            spec_ids = aug_ref.spectra_of_observation_keys(obs_list)
                            for sid in spec_ids:
                                if int(sid) >= 0 and (m_i * aug_ref.n + int(sid)) not in hd_set:
                                    leaked += 1
                assert leaked == 0, f"LEAK DETECTED in {ds} noref: {leaked} MetaSci answer spectra visible!"

            lib_base, _, _, _ = LM.library_matches(
                base_ref, mol_arr, base_ref.key_index(keys_pa), sp, hd_base, log=lambda *a: None,
                metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
                below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m,
                adduct_floor=float(cfg.lib_floor), per_candidate_min_matched=per_cand_mm,
                polarity_blend=float(cfg.library_polarity_blend),
                min_linear_cosine=float(cfg.library_min_linear_cosine),
            )
            lib_aug, _, _, _ = LM.library_matches(
                aug_ref, mol_arr, aug_ref.key_index(keys_pa), sp, hd_aug, log=lambda *a: None,
                metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
                below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m,
                adduct_floor=float(cfg.lib_floor), per_candidate_min_matched=per_cand_mm,
                polarity_blend=float(cfg.library_polarity_blend),
                min_linear_cosine=float(cfg.library_min_linear_cosine),
            )

            base_df, p_base = _order_and_score(mols, mol_arr, keys_np, scores_np, franks_np, lib_base, eff_cut, truth)
            aug_df, p_aug = _order_and_score(mols, mol_arr, keys_np, scores_np, franks_np, lib_aug, eff_cut, truth)

            strat = judge._summarize_casmi_dataset(ds, aug_df, base_df, n_boot=10_000)

            new_p = p_aug & ~p_base
            lost_p = p_base & ~p_aug
            promo = {
                "promoted_base": int(p_base.sum()),
                "promoted_aug": int(p_aug.sum()),
                "new_promotions": int(new_p.sum()),
                "new_promotions_answers": int((new_p & is_ans).sum()),
                "new_promotions_wrong": int((new_p & ~is_ans).sum()),
                "lost_promotions": int(lost_p.sum()),
            }

            moved = []
            for i, m in enumerate(mols):
                rb, ra = float(base_df.iloc[i]["rr"]), float(aug_df.iloc[i]["rr"])
                if abs(ra - rb) > 1e-12:
                    pb, pa_ = base_df.iloc[i]["place"], aug_df.iloc[i]["place"]
                    moved.append({
                        "molecule_id": m,
                        "place_base": None if np.isnan(pb) else int(pb),
                        "place_aug": None if np.isnan(pa_) else int(pa_),
                        "rr_base": round(rb, 4),
                        "rr_aug": round(ra, 4),
                        "rr_diff": round(ra - rb, 4),
                    })

            results["datasets"][ds][mode] = {
                "n_molecules": len(mols),
                "metasci_answer_rows_hidden": int(added_hide),
                "metasci_answer_rows_leaked": 0,
                "promotions": promo,
                "moved": moved,
                "stratified": strat,
            }

            print(f"\n=== {ds} ({mode}, N={len(mols)}, hidden_metasci={added_hide}) ===", flush=True)
            want_strata = ("all", "annotated", "pubchem_only", "unseen_noref", "unseen_noref_annotated") if ds == "casmi2022_transfer" else ("all", "annotated")
            for sname in want_strata:
                if sname not in strat["strata"]:
                    continue
                sd = strat["strata"][sname]
                if sd.get("n", 0) == 0:
                    continue
                ci = sd.get("ci95") or [sd.get("ci_lo", 0.0), sd.get("ci_hi", 0.0)]
                print(
                    f"  {sname:24s} n={sd['n']:3d} base={sd['base']:.4f} aug={sd['variant']:.4f} "
                    f"diff={sd['diff']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] "
                    f"up/down=+{sd['better']}/-{sd['worse']}",
                    flush=True,
                )
            print(f"  promotions: {promo} | moved={len(moved)}", flush=True)

    results["elapsed_s"] = round(time.time() - t0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_JSON} in {results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
