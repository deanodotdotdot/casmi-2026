"""ONE Locked External Check of Wave B ICEBERG 2.1 on CASMI 2022 transfer (468) and CASMI 2017 (164).

STRICT EVALUATION DISCIPLINE (AGENTS.md):
  - Reads ONLY the dev-folds-0-4 locked config (`build/iceberg_timstof/eval/dev_locked.json`)
    produced by `eval_dev.py` — refuses to run if missing or unverified.
  - ZERO tuning, ZERO weight sweeping, ZERO checkpoint selection on CASMI.
  - Evaluates the single locked ICEBERG configuration on top of BOTH:
    1. Wave 1 `W1_t2_ae_ts` (0.461 public board), AND
    2. Wave 3 Champion `W1_t2_vp_flare_w50` (0.473 public board, using `/home/dean/mass-spec/build/flare/flare_v1_last.pt`),
    plus a `backfill`-only diagnostic read so `[M+Na]+`/`[M+K]+` rescue is cleanly separated from
    full-adduct ensembling!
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
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.flare.scorer import blend_shortlist_cosines, score_shortlist as flare_score_shortlist  # noqa: E402
from pipeline.formula_rank.stage import sha256  # noqa: E402
from pipeline.iceberg import scorer as IS  # noqa: E402
from pipeline.isomer_rank import combiner, score, stage  # noqa: E402
from pipeline.isomer_rank import setrank as SR  # noqa: E402
from pipeline.isomer_rank import weights as W  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.flare.scripts import eval_flare_external as FE  # noqa: E402

EXTERNAL_DATASETS = ("casmi2022_transfer", "casmi2017")
DEFAULT_SET = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
FLARE_CKPT = INPUTS / "flare" / "flare_v1_last.pt"
LOCKED_DEFAULT = OUT / "iceberg_timstof" / "eval" / "dev_locked.json"

FLARE_LOCKED_W = 0.50
FLARE_LOCKED_SCALE = 1.7380
FLARE_LOCKED_RENORM = 1.1110


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _external_adduct_slices(ds: str, base_df: pd.DataFrame, spectra_path: Path, dfp: pd.DataFrame, gx: np.ndarray) -> dict[str, pd.Index]:
    slices = FE._external_slices(ds, base_df)
    sp = pq.read_table(spectra_path, columns=["molecule_id", "adduct"]).to_pandas()
    ad_sets: dict[str, set[str]] = {}
    for mid, ad in zip(sp["molecule_id"].astype(str), sp["adduct"].tolist()):
        ad_sets.setdefault(mid, set()).add(norm_adduct(ad))

    sl_df = dfp[dfp["in_shortlist"].astype(bool)].copy()
    sl_df["g_ok"] = np.isfinite(gx[dfp["in_shortlist"].to_numpy(bool)])
    has_gl_map = sl_df.groupby("molecule_id")["g_ok"].any().to_dict()

    na_k_only = base_df.index[[bool(ad_sets.get(str(m), set()) and ad_sets[str(m)] <= {"[M+Na]+", "[M+K]+"}) for m in base_df.index]]
    has_na_k = base_df.index[[bool(ad_sets.get(str(m), set()) & {"[M+Na]+", "[M+K]+"}) for m in base_df.index]]
    no_glacier = base_df.index[[not bool(has_gl_map.get(str(m), False)) for m in base_df.index]]

    if len(na_k_only):
        slices["na_k_only"] = na_k_only
    if len(has_na_k):
        slices["has_na_or_k"] = has_na_k
    if len(no_glacier):
        slices["no_glacier_covered"] = no_glacier
    return slices


def main() -> None:
    ap = argparse.ArgumentParser(description="ONE Locked External Check of Wave B ICEBERG on CASMI 2022 & CASMI 2017")
    ap.add_argument("--locked-json", default=str(LOCKED_DEFAULT))
    ap.add_argument("--flare-checkpoint", default=str(FLARE_CKPT))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--processes", type=int, default=12)
    ap.add_argument("--out-json", default=str(ROOT / "pipeline" / "results" / "iceberg_timstof" / "iceberg_external.json"))
    a = ap.parse_args()

    t0 = time.monotonic()
    locked_p = Path(a.locked_json)
    if not locked_p.is_file():
        raise FileNotFoundError(f"Refusing to run external check without dev-locked config: {locked_p}")
    locked = json.loads(locked_p.read_text())
    if not locked.get("strict_dev_folds_0_4_only") or locked.get("casmi_read"):
        raise RuntimeError(f"Invalid dev_locked.json provenance: {locked_p}")
    ckpt_p = Path(locked["checkpoint"])
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Locked ICEBERG checkpoint missing: {ckpt_p}")
    ckpt_sha = IS.file_sha256(ckpt_p)
    if locked.get("checkpoint_sha256") and ckpt_sha != locked["checkpoint_sha256"]:
        raise RuntimeError(f"Locked checkpoint SHA-256 mismatch: {ckpt_sha} != {locked['checkpoint_sha256']}")

    flare_ckpt = Path(a.flare_checkpoint)
    has_flare = flare_ckpt.is_file()

    ref = Reference()
    neg_master = FE._load_casmi_neg_sims()
    s3_sha = sha256(FE.CKPT_S3_ARM3)
    rel_sha = W.COMBINER["ranker-glacier"]["glacier_sha256"]
    e180_keys = SR.load_excluded_keys(FE.E180_KEYS_PATH) if FE.E180_KEYS_PATH.is_file() else None
    cfg = combiner.configure(DEFAULT_SET, ["dummy"], score.Q, log=lambda *x: None)
    a_w, b_w, c_w = float(cfg.weights["formula"]), float(cfg.weights["cosine"]), float(cfg.weights["glacier"])
    rng = np.random.default_rng(0)

    log(
        f"ONE LOCKED EXTERNAL CHECK (Wave B ICEBERG): {ckpt_p.name} ({ckpt_sha[:12]}...), "
        f"mode={locked['mode']}, w={locked['weight']}, scale={locked['scale']}"
    )

    report: dict[str, Any] = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "strict_locked_no_casmi_tuning": True,
        "locked_config": locked,
        "flare_checkpoint": str(flare_ckpt) if has_flare else None,
        "datasets": {},
    }

    for ds in EXTERNAL_DATASETS:
        log(f"=== Evaluating LOCKED ICEBERG ONCE on {ds} ===")
        inp = json.loads((FE.CAPTURES / ds / "capture.json").read_text())["inputs"]
        spectra_path = Path(inp["spectra"])

        base_df = pd.read_parquet(FE.EXT_BASELINE_DIR / f"ext_casmi_clean_w1__{ds}.parquet")
        if "case_id" in base_df.columns:
            base_df = base_df.set_index("case_id")
        pop_index = base_df.index
        accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()

        df_t2 = FE._load_t2_cross_pack(ds, a.processes)
        g_t2, libs_t2, info_t2 = FE._compute_glacier_and_libs(
            ds, df_t2, ref, neg_master, s3_sha, rel_sha, e180_keys, a.processes
        )
        slices = _external_adduct_slices(ds, base_df, spectra_path, df_t2, g_t2)

        mols = sorted(df_t2["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df_t2["molecule_id"].map(mp).to_numpy(np.int64)
        fr = df_t2["formula_rank"].to_numpy(np.int64)
        in_sl = df_t2["in_shortlist"].to_numpy(bool)
        sl_idx = np.flatnonzero(in_sl)
        is_ans = np.array([k in accepted.get(m, ()) for m, k in zip(df_t2["molecule_id"].tolist(), df_t2["key"].tolist())], dtype=bool)

        # Score ICEBERG once on shortlisted rows needed by locked mode (`backfill` skips GLACIER-covered mols!)
        raw_ice_sl, ice_info = IS.score_shortlist(
            ckpt_p,
            spectra_path,
            mols,
            mol_arr,
            sl_idx,
            df_t2["smiles"].iloc[sl_idx].fillna("").astype(str).tolist(),
            mode=str(locked["mode"]),
            glacier_scores=g_t2,
            instrument=str(locked["instrument"]),
            metric=str(locked["metric"]),
            entropy_weight=float(locked["entropy_weight"]),
            energy_match=bool(locked["energy_match"]),
            null_energy=str(locked["null_energy"]),
            max_nodes=int(locked["max_nodes"]),
            device=a.device,
            threads=a.threads,
            log=log,
        )

        # Score Wave 3 Champion FLARE (0.473) on the exact same shortlist if checkpoint is present
        t2_cos = df_t2["t2_ens"].to_numpy(np.float64)
        if has_flare:
            spec_r = stage.read_spectra(spectra_path, mols, ranker_columns=True)
            fl_res = flare_score_shortlist(
                flare_ckpt, mol_arr, sl_idx, df_t2["smiles"].iloc[sl_idx].fillna("").astype(str).tolist(),
                spec_r, len(mols), adduct_weights_table="legacy", pooling="weighted-mean",
                device="cpu", threads=a.threads, processes=a.processes, log=log,
            )
            champ_cos, _ = blend_shortlist_cosines(
                t2_cos, mol_arr, sl_idx, fl_res["flare_score"], len(mols),
                weight=FLARE_LOCKED_W, scale=FLARE_LOCKED_SCALE, renorm=FLARE_LOCKED_RENORM,
                preserve_shortlist_mean=True,
            )
        else:
            champ_cos = t2_cos

        def _eval_combo(cos_v: np.ndarray, g_v: np.ndarray) -> dict[str, tuple[pd.Series, pd.Series]]:
            g_term = np.where(np.isfinite(g_v), c_w * g_v, 0.0)
            pfs_v = df_t2["prior"].to_numpy(np.float64) + a_w * df_t2["formula_llr"].to_numpy(np.float64) + b_w * cos_v
            tot = ((pfs_v + g_term) + df_t2["frag"].to_numpy(np.float64)) + df_t2["ana"].to_numpy(np.float64)
            return {
                "nolib": FE._rank_scores(mol_arr, mols, tot, fr, is_ans, pop_index, lib_v=None),
                "twins": FE._rank_scores(mol_arr, mols, tot, fr, is_ans, pop_index, lib_v=libs_t2["twins_raw"]),
                "noref": FE._rank_scores(mol_arr, mols, tot, fr, is_ans, pop_index, lib_v=libs_t2["noref_raw"]),
            }

        w1_base = _eval_combo(t2_cos, g_t2)
        champ_base = _eval_combo(champ_cos, g_t2)

        # Verify exact Wave 1 baseline parity (`< 1e-6`)
        parity = {}
        for cnd, ref_col in (("nolib", "rr_W1_t2_ae_ts_nolib"), ("twins", "rr_W1_t2_ae_ts_twins_fmax_ent"), ("noref", "rr_W1_t2_ae_ts_noref_fmax_ent")):
            diff = float(np.max(np.abs(w1_base[cnd][1].to_numpy() - base_df[ref_col].to_numpy())))
            parity[f"W1_t2_ae_ts_{cnd}_max_abs_rr_diff"] = diff
            assert diff < 1e-6, f"[{ds}] W1_t2 parity failed on {cnd}: {diff}"

        g_locked, blend_locked_st = IS.blend_with_glacier(
            g_t2, sl_idx, raw_ice_sl,
            mode=str(locked["mode"]), weight=float(locked["weight"]), scale=float(locked["scale"]),
        )
        g_backfill, blend_bf_st = IS.blend_with_glacier(
            g_t2, sl_idx, raw_ice_sl,
            mode="backfill", weight=1.0, scale=float(locked["scale"]),
        )

        w1_locked = _eval_combo(t2_cos, g_locked)
        champ_locked = _eval_combo(champ_cos, g_locked)
        champ_backfill = _eval_combo(champ_cos, g_backfill)

        def _cmp(b_map, v_map):
            return {
                cnd: {
                    sn: FE._paired_summary(b_map[cnd][1].reindex(sidx), v_map[cnd][1].reindex(sidx), b_map[cnd][0].reindex(sidx), v_map[cnd][0].reindex(sidx), rng)
                    for sn, sidx in slices.items()
                }
                for cnd in ("nolib", "twins", "noref")
            }

        report["datasets"][ds] = {
            "slice_counts": {k: int(len(v)) for k, v in slices.items()},
            "parity_checks": parity,
            "iceberg_inference": ice_info,
            "blend_stats": {"locked": blend_locked_st, "backfill_diagnostic": blend_bf_st},
            "comparisons": {
                "W1_t2_plus_locked_iceberg_vs_W1_t2": _cmp(w1_base, w1_locked),
                "W3_champ_plus_locked_iceberg_vs_W3_champ": _cmp(champ_base, champ_locked),
                "W3_champ_plus_locked_iceberg_vs_W1_t2": _cmp(w1_base, champ_locked),
                "W3_champ_plus_backfill_iceberg_vs_W3_champ": _cmp(champ_base, champ_backfill),
            },
        }

    report["total_seconds"] = round(time.monotonic() - t0, 1)
    out_p = Path(a.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    log(f"External check DONE in {report['total_seconds']}s -> {out_p}")


if __name__ == "__main__":
    main()
