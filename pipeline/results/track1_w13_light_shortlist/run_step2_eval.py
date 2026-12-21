"""W13-A2 Step 2: Post-GPU Full dev04 Evaluator (`judge.py dirs --tier dev04`).

Merges the 6 Colab L4 `colab_batch_score.py` score parquets (`scores_shard_{0..5}/scores.parquet`)
with `dev04_cube` base channels and local cached `ens4_cosines`, scores all 4 `dev04` datasets
(`timsbench_plant_standards`, `enveda_natural_products`, `public_natural_products`,
`gnps_timstof_stress`) under exact `wave_d_s4_t1a_v2_t1c + metasci_clean.parquet` parity
(100% frozen post-shortlist priors, `0.0%` prior shrinkage, exact `fusion.apply_combiner_v2_and_aprior`,
exact `fusion.apply_batch_delta_net_post_stage`), writes `ranked.parquet` + `molecules.parquet`
for `base_K100` and all target W13-A2 variants in both `noref` and `twins` modes, and runs official
`pipeline/evaluation/judge.py dirs --tier dev04 --out-json ...`.

STRICT RULES:
  - ZERO CASMI reads (hard-enforced).
  - ZERO GPU allocations (100% local CPU under `nice -n 10`, `OMP_NUM_THREADS=1`).
  - Post-shortlist ranking priors (`prior`, `npflag`, `npobt`, `combiner_v2.json`) remain 100% frozen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.isomer_rank import (
    REFERENCE_DIR,
    annotation_kind,
    combiner,
    fusion,
    library_match,
    score,
    scorers,
    shortlist,
    spectral_combiner_v2 as scv2,
    stage as rstage,
    structure_prior,
)
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT
from pipeline.threading_guard import configure_worker_threads

DEV_DATASETS: tuple[str, ...] = (
    "timsbench_plant_standards",
    "enveda_natural_products",
    "public_natural_products",
    "gnps_timstof_stress",
)
ENS4_WEIGHT_SET = (
    "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"
)
COMBINER_V2_JSON = ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"
METASCI_PARQUET = INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet"
E180_KEYS_PATH = INPUTS / "isomer_rank" / "e180_only_keys.npy"
DEV04_CUBE_DIR = INPUTS / "dev04_cube"

WORK_OUT = OUT / "w13a2_shortlist"
DEV04_CAND_ROOT = WORK_OUT / "dev04_candidates"
ENS4_CACHE_ROOT = WORK_OUT / "ens4_cosines"
COLAB_BATCH_DIR = WORK_OUT / "colab_batch"
SHARD_DIR = COLAB_BATCH_DIR / "shards"
STEP2_DIRS_ROOT = WORK_OUT / "step2_dirs"
RESULT_DIR = ROOT / "pipeline" / "results" / "track1_w13_light_shortlist"

# Target variants evaluated in Step 2: (name, K, use_soft, aq, selector)
STEP2_VARIANTS: tuple[tuple[str, int, bool, int | None, str], ...] = (
    ("base_K100", 100, False, None, "global"),
    ("global_K200_half_noobt_aq100", 200, True, 100, "global"),
    ("global_K200_half_noobt", 200, True, None, "global"),
    ("unpromoted_K200_half_noobt_aq100", 200, True, 100, "unpromoted"),
    ("light350_K200_half_noobt_aq100", 200, True, 100, "light350"),
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def assert_no_casmi(items) -> None:
    for x in items:
        if "casmi" in str(x).lower():
            raise PermissionError(f"STRICT CASMI LOCK violated: {x!r}")


def resolve_shard_score_path(si: int, scores_root: Path | None = None) -> Path:
    """Resolve `scores_shard_{si}/scores.parquet` across explicit root, colab_batch/, or colab_batch/shards/."""
    candidates = []
    if scores_root is not None:
        candidates.append(scores_root / f"scores_shard_{si}" / "scores.parquet")
    candidates.extend([
        COLAB_BATCH_DIR / f"scores_shard_{si}" / "scores.parquet",
        SHARD_DIR / f"scores_shard_{si}" / "scores.parquet",
    ])
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"Missing Colab shard {si} scores.parquet; checked: {[str(c) for c in candidates]}")


def load_merged_neural_scores(
    scores_root: Path | None = None,
    n_shards: int = 6,
    *,
    include_cube: bool = True,
    cube_dir: Path = DEV04_CUBE_DIR,
    backfill_root: Path | None = None,
) -> dict[tuple[str, str], tuple[float, float, float, float]]:
    """Load and merge dev04_cube base scores + all Colab shard scores.parquet into
    `(molecule_id, key) -> (glacier_v2_hybrid, flare_v1_score, flare_v2_score, iceberg_hybrid)`.

    Strictly verifies exact `colab_batch_score.py` column names (`glacier_v2_hybrid`,
    `flare_v1_score`, `flare_v2_score`, `iceberg_hybrid`) and asserts non-null finite counts > 0
    so a missing or renamed column can NEVER silently fill NaNs.
    """
    merged: dict[tuple[str, str], tuple[float, float, float, float]] = {}

    if include_cube:
        bc = pq.read_table(cube_dir / "base_candidates.parquet", columns=["molecule_id", "key"])
        g2 = pq.read_table(cube_dir / "channels" / "glacier_v2.parquet", columns=["g2_hybrid"])
        fl = pq.read_table(
            cube_dir / "channels" / "flare_v1_v2.parquet",
            columns=["flare_v1_score_legacy", "flare_v2_score_fe"],
        )
        ice = pq.read_table(cube_dir / "channels" / "iceberg_backfill.parquet", columns=["iceberg_hybrid"])
        for m, k, gv, f1, f2, iv in zip(
            bc.column("molecule_id").to_pylist(),
            bc.column("key").to_pylist(),
            g2.column("g2_hybrid").to_numpy(zero_copy_only=False).tolist(),
            fl.column("flare_v1_score_legacy").to_numpy(zero_copy_only=False).tolist(),
            fl.column("flare_v2_score_fe").to_numpy(zero_copy_only=False).tolist(),
            ice.column("iceberg_hybrid").to_numpy(zero_copy_only=False).tolist(),
        ):
            merged[(str(m), str(k))] = (float(gv), float(f1), float(f2), float(iv))

    n_shard_rows = 0
    n_g2_finite = 0
    n_fl1_finite = 0
    n_fl2_finite = 0
    n_ice_finite = 0

    for si in range(n_shards):
        sp = resolve_shard_score_path(si, scores_root)
        t = pq.read_table(sp)
        cols = set(t.column_names)
        required = ("molecule_id", "key", "glacier_v2_hybrid", "flare_v1_score", "flare_v2_score", "iceberg_hybrid")
        missing_cols = [c for c in required if c not in cols]
        if missing_cols:
            raise ValueError(f"{sp}: missing expected colab_batch_score columns {missing_cols}; got {sorted(cols)}")

        mids = t.column("molecule_id").to_pylist()
        keys = t.column("key").to_pylist()
        gvs = t.column("glacier_v2_hybrid").to_numpy(zero_copy_only=False).astype(np.float64)
        f1s = t.column("flare_v1_score").to_numpy(zero_copy_only=False).astype(np.float64)
        f2s = t.column("flare_v2_score").to_numpy(zero_copy_only=False).astype(np.float64)
        ics = t.column("iceberg_hybrid").to_numpy(zero_copy_only=False).astype(np.float64)

        n_g2_finite += int(np.isfinite(gvs).sum())
        n_fl1_finite += int(np.isfinite(f1s).sum())
        n_fl2_finite += int(np.isfinite(f2s).sum())
        n_ice_finite += int(np.isfinite(ics).sum())

        for m, k, gv, f1, f2, iv in zip(mids, keys, gvs.tolist(), f1s.tolist(), f2s.tolist(), ics.tolist()):
            merged[(str(m), str(k))] = (float(gv), float(f1), float(f2), float(iv))
        n_shard_rows += len(mids)

    if n_shards > 0:
        if n_g2_finite == 0 or n_fl1_finite == 0 or n_fl2_finite == 0:
            raise ValueError(
                f"Silent NaN guard triggered on Colab shards: g2_finite={n_g2_finite}, "
                f"fl1_finite={n_fl1_finite}, fl2_finite={n_fl2_finite}, ice_finite={n_ice_finite}"
            )
    # Optional base_K100 backfill shards (eliminates legacy dev04_cube missing-base artifact)
    bf_dirs = []
    if backfill_root is not None:
        bf_dirs.append(backfill_root)
    elif include_cube:
        bf_dirs.append(COLAB_BATCH_DIR / "base_backfill")
    bf_paths: list[Path] = []
    for bd in bf_dirs:
        if bd.is_dir():
            cand_bf = sorted(bd.glob("scores_backfill_*/scores.parquet"))
            if cand_bf:
                bf_paths = cand_bf
                break
    n_bf_rows = 0
    for sp in bf_paths:
        t = pq.read_table(sp)
        mids = t.column("molecule_id").to_pylist()
        keys = t.column("key").to_pylist()
        gvs = t.column("glacier_v2_hybrid").to_numpy(zero_copy_only=False).astype(np.float64)
        f1s = t.column("flare_v1_score").to_numpy(zero_copy_only=False).astype(np.float64)
        f2s = t.column("flare_v2_score").to_numpy(zero_copy_only=False).astype(np.float64)
        ics = t.column("iceberg_hybrid").to_numpy(zero_copy_only=False).astype(np.float64)
        for m, k, gv, f1, f2, iv in zip(mids, keys, gvs.tolist(), f1s.tolist(), f2s.tolist(), ics.tolist()):
            merged[(str(m), str(k))] = (float(gv), float(f1), float(f2), float(iv))
        n_bf_rows += len(mids)

    log(
        f"Merged neural scores: {len(merged):,} unique (molecule_id, key) pairs "
        f"({n_shard_rows:,} from {n_shards} Colab shards + {n_bf_rows:,} from {len(bf_paths)} backfill shards; "
        f"finite: g2={n_g2_finite:,}, fl1={n_fl1_finite:,}, fl2={n_fl2_finite:,}, ice={n_ice_finite:,})"
    )
    return merged


def select_shortlist_variant(
    mol: np.ndarray,
    s1_base: np.ndarray,
    s1_soft: np.ndarray,
    formula_rank: np.ndarray,
    ann: np.ndarray,
    mol_mask: np.ndarray | None,
    k_var: int,
    use_soft: bool,
    annotated_quota: int | None,
) -> np.ndarray:
    if mol_mask is None or bool(mol_mask.all()):
        s1_use = s1_soft if use_soft else s1_base
        return shortlist.rows(
            mol, s1_use, formula_rank, n=k_var,
            annotated=ann if annotated_quota is not None else None,
            annotated_quota=annotated_quota,
        )
    row_in = mol_mask[mol]
    idx_in = np.flatnonzero(row_in)
    idx_out = np.flatnonzero(~row_in)
    parts = []
    if len(idx_in):
        s1_use = s1_soft[idx_in] if use_soft else s1_base[idx_in]
        sel_in = shortlist.rows(
            mol[idx_in], s1_use, formula_rank[idx_in], n=k_var,
            annotated=ann[idx_in] if annotated_quota is not None else None,
            annotated_quota=annotated_quota,
        )
        parts.append(idx_in[sel_in])
    if len(idx_out):
        sel_out = shortlist.rows(mol[idx_out], s1_base[idx_out], formula_rank[idx_out], n=100)
        parts.append(idx_out[sel_out])
    if not parts:
        return np.zeros(0, dtype=np.int64)
    return np.sort(np.concatenate(parts)).astype(np.int64)


def write_ranked_dir(
    out_dir: Path,
    molecules: list[str],
    mol: np.ndarray,
    keys_arr: np.ndarray,
    formula_rank: np.ndarray,
    total_score: np.ndarray,
    library: np.ndarray,
    order_cutoff: np.ndarray,
    keep: int = 100,
) -> None:
    """Order candidates per molecule matching stage.py/fusion.py and write ranked.parquet + molecules.parquet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    perm, promoted = score.order(mol, total_score, formula_rank, library, order_cutoff)
    pm = mol[perm]
    starts = np.searchsorted(pm, pm)
    rk = np.arange(len(perm)) - starts
    kept = perm[rk < keep]
    k_mol = mol[kept]
    k_starts = np.searchsorted(k_mol, k_mol)
    k_rank = (np.arange(len(kept)) - k_starts + 1).astype(np.int32)

    df_ranked = pd.DataFrame({
        "molecule_id": [molecules[i] for i in k_mol.tolist()],
        "key": keys_arr[kept].tolist(),
        "rank": k_rank,
        "score": total_score[kept].astype(np.float64),
        "promoted": promoted[kept].astype(bool),
    })
    df_ranked.to_parquet(out_dir / "ranked.parquet", index=False)
    pd.DataFrame({"molecule_id": molecules}).to_parquet(out_dir / "molecules.parquet", index=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--scores-root", type=Path, default=None, help="Optional root directory containing scores_shard_{0..5}/scores.parquet")
    ap.add_argument("--backfill-root", type=Path, default=None, help="Optional root directory containing scores_backfill_{0,1}/scores.parquet")
    ap.add_argument("--dry-run", action="store_true", help="Validate inputs and print planned judge.py dirs commands without requiring Colab scores")
    args = ap.parse_args(argv)
    configure_worker_threads(1)
    assert_no_casmi(DEV_DATASETS)

    if args.dry_run:
        plan_path = RESULT_DIR / "colab_batch_plan_6shards.json"
        if not plan_path.is_file():
            raise FileNotFoundError(f"Missing {plan_path}")
        plan = json.loads(plan_path.read_text())
        assert plan["n_shards"] == 6
        assert plan["all_shards_within_budget"] is True
        assert plan["all_shards_fit_timeout"] is True
        cv2_cfg, _ = scv2.load_config(COMBINER_V2_JSON)
        print(json.dumps({
            "dry_run": True,
            "n_shards": plan["n_shards"],
            "total_rows": plan["total_rows"],
            "combiner_v2_family": cv2_cfg["family"],
            "combiner_v2_channels": list(cv2_cfg["channels"]),
            "variants": [v[0] for v in STEP2_VARIANTS],
            "judge_target_root": str(STEP2_DIRS_ROOT),
        }, indent=2))
        return 0

    neural_map = load_merged_neural_scores(args.scores_root, n_shards=6, backfill_root=args.backfill_root)
    mol_meta = pd.read_parquet(DEV04_CUBE_DIR / "molecules.parquet")
    cv2_cfg, cv2_sha = scv2.load_config(COMBINER_V2_JSON)
    cfg_base = combiner.configure(
        ENS4_WEIGHT_SET, [], score.Q, log=lambda _m: None,
        npflag_before_shortlist=True, npobt_before_shortlist=True,
        loss_weight_floor=0.0, fragment_rules_v2=True,
    )
    sw = cfg_base.shortlist_weights
    base_fo = combiner.resolve(combiner.FORMULA_ONLY)
    ref_full = Reference(REFERENCE_DIR).with_extra_parquet(METASCI_PARQUET)

    for ds in DEV_DATASETS:
        log(f"=== Step 2 Scoring {ds} ===")
        ds_meta = mol_meta[mol_meta["dataset"] == ds].copy()
        meta_by_mid = ds_meta.set_index("molecule_id").to_dict(orient="index")
        cand_dir = DEV04_CAND_ROOT / ds
        spec_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        analogue_hide_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet"

        t_cand = pq.read_table(
            cand_dir / "candidates.parquet",
            columns=[
                "molecule_id", "formula_key", "formula_rank", "formula_llr", "key", "smiles",
                "pmid_count", "patent_count", "n_taxa", "np_score", *score.ANNOTATION_FLAGS,
            ],
        )
        molecules = pq.read_table(cand_dir / "molecules.parquet", columns=["molecule_id"]).column("molecule_id").to_pylist()
        n_mol = len(molecules)
        mid_to_idx = {m: i for i, m in enumerate(molecules)}
        mol = np.array([mid_to_idx[m] for m in t_cand.column("molecule_id").to_pylist()], dtype=np.int64)
        rows = np.arange(len(mol), dtype=np.int64)
        keys = t_cand.column("key").combine_chunks().cast(pa.string())
        keys_arr = np.asarray(keys.to_pylist(), dtype=object)

        col = {
            "formula_key": t_cand.column("formula_key").to_numpy(zero_copy_only=False).astype(np.uint64),
            "formula_rank": t_cand.column("formula_rank").to_numpy(zero_copy_only=False).astype(np.int64),
            "formula_llr": t_cand.column("formula_llr").to_numpy(zero_copy_only=False).astype(np.float64),
            "pmid_count": t_cand.column("pmid_count").to_numpy(zero_copy_only=False).astype(np.float64),
            "patent_count": t_cand.column("patent_count").to_numpy(zero_copy_only=False).astype(np.float64),
            "n_taxa": t_cand.column("n_taxa").to_numpy(zero_copy_only=False).astype(np.float64),
        }
        for fl_name in score.ANNOTATION_FLAGS:
            col[fl_name] = t_cand.column(fl_name).to_numpy(zero_copy_only=False).astype(bool)

        z = np.load(ENS4_CACHE_ROOT / f"{ds}.npz")
        cos, without_cosine = z["cos"], z["without_cosine"]
        spec = rstage.read_spectra(spec_path, molecules, ranker_columns=True)

        # Frozen post-shortlist prior (100% identical across all variants!)
        ann = score.annotated(col)
        np_vals = t_cand.column("np_score").to_numpy(zero_copy_only=False).astype(np.float64)
        wa, wp = float(cfg_base.weights["np_annotated"]), float(cfg_base.weights["np_pubchem_only"])
        share = structure_prior.share_spread(mol, ann, np_vals, wa, wp)
        fl = annotation_kind.flagged(col)
        flag_np = annotation_kind.spread(ann, fl, cfg_base.weights["npflag"])
        ob = annotation_kind.obtainable(keys, annotation_kind.default_table())
        flag_obt = annotation_kind.spread(ann, ob, cfg_base.weights["npobt"])

        prior_frozen = score.prior(
            ann, mol, col["pmid_count"], col["patent_count"],
            cfg_base.lam, score.Q, n_mol, n_taxa=col["n_taxa"], organism=0.0,
            spread=share * flag_np * flag_obt,
        )

        # Pre-shortlist s1 scores
        a_arr = np.where(without_cosine, float(base_fo["a"]), float(sw["a"]))
        lam_arr = np.where(without_cosine, float(base_fo["lambda"]), float(sw["lambda"]))
        b_arr = np.where(without_cosine, 0.0, float(sw["b"]))
        c_clean = np.where(without_cosine[mol], 0.0, cos)

        s1_base = score.terms(
            ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"],
            a_arr, lam_arr, score.Q, n_mol,
            cosine=c_clean, b=b_arr, n_taxa=col["n_taxa"], organism=0.0,
            spread=share * flag_np * flag_obt,
        )["score"]
        s1_soft = score.terms(
            ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"],
            a_arr, lam_arr, score.Q, n_mol,
            cosine=c_clean, b=b_arr, n_taxa=col["n_taxa"], organism=0.0,
            spread=share * (flag_np ** 0.5),
        )["score"]

        # Library matching for both noref and twins (computed once per dataset!)
        lib_by_mode: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for mode_name in ("noref", "twins"):
            hide_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode_name}.parquet"
            lres = library_match.apply_library_matching(
                reference=ref_full, mol=mol, keys=keys, molecules=molecules, spec=spec,
                hide=hide_path, total_score=np.zeros(len(mol), dtype=np.float64),
                library_mode="fragment_max", library_metric="entropy", library_cross_adduct=True,
                library_min_matched=4, library_polarity_blend=0.75, library_min_linear_cosine=0.50,
                lib_weight=0.0, lib_floor=0.0, multi_adduct_bonus=0.0,
                e180_exclude_keys=E180_KEYS_PATH, eff_e180_policy="high_gate",
                e180_high_gate_cutoff=0.90, e180_high_gate_min_matched=4,
                listnet_cfg=None, log=lambda _m: None,
            )
            ocut = library_match.effective_library_cutoff(
                0.75, mol, spec, light_cutoff=0.80, light_precursor_mz=350.0,
                e180_mask=lres["e180_mask"], e180_high_gate_cutoff=0.90,
            )
            lib_by_mode[mode_name] = (lres["library"], ocut)

        # Noref promoted mask for selective variants
        nr_lib, nr_cut = lib_by_mode["noref"]
        mol_promoted = np.zeros(n_mol, dtype=bool)
        prom_rows = np.isfinite(nr_lib) & (nr_lib >= nr_cut)
        if prom_rows.any():
            mol_promoted[np.unique(mol[prom_rows])] = True
        mol_light350 = np.array([float(meta_by_mid[m]["neutral_mass"]) <= 350.0 for m in molecules], dtype=bool)
        selector_masks = {"global": None, "light350": mol_light350, "unpromoted": ~mol_promoted}

        # Precompute query spectra for frag_v2 & analogues once (exact stage.py signature)
        fspec, of_mol, _ = scorers.query_spectra(spec_path, molecules)
        bdn_cache: dict[str, Any] = {}

        for vname, k_var, use_soft, aq, sel_name in STEP2_VARIANTS:
            short = select_shortlist_variant(
                mol, s1_base, s1_soft, col["formula_rank"], ann,
                selector_masks[sel_name], k_var, use_soft, aq,
            )
            s1_for_centre = s1_soft if use_soft else s1_base
            centre = shortlist.centring_weights(mol, short, s1_for_centre, cfg_base.centring)

            # Populate shortlisted neural channels from merged Colab + dev04_cube map
            g2_arr = np.full(len(mol), np.nan, dtype=np.float64)
            fl1_short = np.full(len(short), np.nan, dtype=np.float64)
            fl2_short = np.full(len(short), np.nan, dtype=np.float64)
            ice_short = np.full(len(short), np.nan, dtype=np.float64)
            missing_neural = 0
            for j, r in enumerate(short.tolist()):
                rec = neural_map.get((molecules[int(mol[r])], str(keys_arr[r])))
                if rec is None:
                    missing_neural += 1
                else:
                    g2_arr[r], fl1_short[j], fl2_short[j], ice_short[j] = rec
            if missing_neural > 0:
                log(f"  [WARN] {ds}/{vname}: {missing_neural} shortlisted rows missing from neural_map")

            # Compute frag_v2 & substructure analogues on this shortlist (exact stage.py calls!)
            frag_sc, loss_sc, _ = scorers.fragments(
                cand_dir, rows, mol, short, centre, col["formula_key"], fspec, of_mol,
                k_var, cfg_base.eps["frag"], args.processes, lambda _m: None,
                water=cfg_base.eps.get("frag_water", 0), rules_v2=True,
            )
            ana_sc, _ = scorers.analogues(
                cand_dir, rows, mol, short, centre, col["formula_key"], keys_arr, molecules,
                fspec, of_mol, ref_full, analogue_hide_path, None,
                k_var, cfg_base.eps["ana"], args.processes, lambda _m: None,
                form=cfg_base.eps.get("ana_form"),
            )

            # Combine with frozen combiner_v2.json via exact fusion.apply_combiner_v2_and_aprior!
            sp_scores = {
                "formula": scorers.formula_fit(col),
                "cosine": c_clean,
                "glacier": g2_arr,
                "frag": frag_sc,
                "loss": loss_sc,
                "ana": ana_sc,
            }
            s_dict, base_tot = combiner.combine(cfg_base, prior_frozen, sp_scores, mol, without_cosine)
            fusion.apply_combiner_v2_and_aprior(
                combiner_v2_cfg=cv2_cfg,
                combiner_v2_path=COMBINER_V2_JSON,
                combiner_v2_sha=cv2_sha,
                s=s_dict,
                prior=prior_frozen,
                total=base_tot,
                mol=mol,
                short=short,
                n_mol=n_mol,
                spec=spec,
                scores=sp_scores,
                raw_ranker_cos_before_flare=c_clean,
                raw_glacier_before_iceberg=g2_arr,
                raw_fl_v1_short=fl1_short,
                raw_fl_v2_short=fl2_short,
                raw_ice_short=ice_short,
                without_cosine=without_cosine,
                aprior_centered_short=None,
                aprior_weight=None,
                log=lambda _m: None,
            )
            tot_cv2 = s_dict["score"]

            for mode_name in ("noref", "twins"):
                lib_arr, ocut = lib_by_mode[mode_name]
                # Apply Track 1C batch_delta_net identically to wave_d_s4_t1a_v2_t1c!
                tot_mode, _, _ = fusion.apply_batch_delta_net_post_stage(
                    mol=mol,
                    n_mol=n_mol,
                    molecules=molecules,
                    rows=rows,
                    keys=keys,
                    col=col,
                    s_score=tot_cv2,
                    order_lib=lib_arr,
                    order_cutoff=ocut,
                    candidates=cand_dir,
                    spectra=spec_path,
                    smiles_loader=rstage.smiles_of,
                    bdn_cache=bdn_cache,
                    log=lambda _m: None,
                )
                out_dir = STEP2_DIRS_ROOT / vname / mode_name / ds
                write_ranked_dir(out_dir, molecules, mol, keys_arr, col["formula_rank"], tot_mode, lib_arr, ocut)
            log(f"  [{ds}] wrote {vname} (shortlist={len(short):,})")

    # Run official judge.py dirs --tier dev04 for every variant vs live base_K100
    base_noref = STEP2_DIRS_ROOT / "base_K100" / "noref"
    base_twins = STEP2_DIRS_ROOT / "base_K100" / "twins"
    for vname, *_ in STEP2_VARIANTS:
        if vname == "base_K100":
            continue
        out_json = RESULT_DIR / f"judge_dirs_{vname}.json"
        cmd = [
            sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"),
            "dirs",
            "--tier", "dev04",
            "--base-noref-dir", str(base_noref),
            "--base-twins-dir", str(base_twins),
            "--noref-dir", str(STEP2_DIRS_ROOT / vname / "noref"),
            "--twins-dir", str(STEP2_DIRS_ROOT / vname / "twins"),
            "--branch", "exp-w13a-light-pubonly-shortlist",
            "--track", "track1",
            "--out-json", str(out_json),
        ]
        log(f"Running official judge.py dirs for {vname}...")
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
