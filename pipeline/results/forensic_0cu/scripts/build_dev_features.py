"""Build dev-fold (0-4) precomputed feature caches for the 0-CU forensic audit ablations.

STRICT CASMI LOCK: reads ONLY `enveda_natural_products`, `timsbench_plant_standards`,
`public_natural_products`, and `gnps_timstof_stress`! NEVER reads `casmi2022_transfer` or `casmi2017`.

Writes strictly inside `/home/dean/mass-spec-exp-forensic-0cu/build/forensic_0cu/`:
  1. `ranker_4ckpt_dev.parquet`   : per-checkpoint cosines (`cos_A_ema`, `cos_B_ema`, `cos_sim67`, `cos_final30B`)
                                    + `cos_mean` and `cos_zscore_mean` for ALL 396,292 dev rows (exact parity check!).
  2. `glacier_v2_rich_dev.parquet`: rich GLACIER v2 features (`cos`, `ent`, `fwd_cov`, `rev_miss`, `hybrid`)
                                    from 0-miss dev stores (`s3_arm3_v2_from_s3v1_dev`, `s3_neg_v2_from_v1_dev`).
  3. `frag_v2_dev.parquet`        : `raw_frag_v2` and `raw_loss_v2` (`--fragment-rules-v2`, `water=2`, equal centring)
                                    on all shortlisted dev rows.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.formula_rank.stage import sha256 as file_sha256
from pipeline.isomer_rank import (
    combiner,
    contrastive,
    cosine_cache,
    fragment_term,
    scorers,
    setrank as SR,
    simulated,
    stage,
)
from pipeline.paths import INPUTS, OUT

DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)

SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
DEV_CANDS = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle/dev_unseen_candidates.parquet")
DEV_SPECTRA = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle/dev_unseen_spectra.parquet")
EVAL_RUNS = INPUTS / "evaluation_runs"
EVAL_RUNS_SIM67 = INPUTS / "evaluation_runs_sim67"
RV22_COSINES = Path("/home/dean/mass-spec-exp-ranker-v2-v2/build/ranker_v2_v2/cosines")
SIM67_COSINES = INPUTS / "evaluation_cosines" / "sim67"
FINAL30B_COSINES = Path("/home/dean/mass-spec-read-water-final30b/build/water_final30b_reading/cosines/final30B")
FV2_GNPS_ENS4 = Path("/home/dean/mass-spec-exp-flare-v2/build/flare_v2/eval_cache/ens4_AB_ema_fe__gnps_timstof_stress.npy")
GLACIER_V2_DEV_POS_STORE = Path("/home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/downstream/stores/s3_arm3_v2_from_s3v1_dev")
GLACIER_V2_DEV_NEG_STORE = Path("/home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/downstream/stores/s3_neg_v2_from_v1_dev")
GLACIER_V2_DEV_SCORES = Path("/home/dean/mass-spec-exp-spectral-combiner-v2/build/combiner_v2/glacier_v2_dev_scores.parquet")

CKPT_A_EMA = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_A_best_ema.pt"
CKPT_B_EMA = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt"
CKPT_F30B = INPUTS / "isomer_rank" / "ranker" / "final30B.pt"
CKPT_G2_POS = INPUTS / "glacier" / "s3_arm3_v2.pt"
CKPT_G2_NEG = INPUTS / "glacier" / "s3_neg_v2.pt"

WORK_DIR = OUT / "forensic_0cu"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def assert_no_casmi(names) -> None:
    bad = [x for x in names if "casmi" in str(x).lower()]
    if bad:
        raise SystemExit(f"STRICT CASMI LOCK violated: {bad}")


def load_dev_packs() -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame]:
    assert_no_casmi(DEV_DATASETS)
    meta = pq.read_table(SETRANK_DEV_CACHE / "meta.parquet").to_pandas()
    assert_no_casmi(meta["dataset"].unique().tolist())
    cands = pq.read_table(DEV_CANDS).to_pandas()
    dfs: dict[str, pd.DataFrame] = {}
    off = 0
    for ds in DEV_DATASETS:
        df = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet").to_pandas()
        sub_c = cands.iloc[off : off + len(df)].reset_index(drop=True)
        assert (sub_c["orig_row"].to_numpy() == df["orig_row"].to_numpy()).all(), f"orig_row mismatch on {ds}"
        assert (sub_c["key"].to_numpy() == df["key"].to_numpy()).all(), f"key mismatch on {ds}"
        df["smiles"] = sub_c["smiles"].astype(str).to_numpy()
        dfs[ds] = df
        off += len(df)
    assert off == len(cands)
    return meta, dfs, cands


def build_ranker_4ckpt(dfs: dict[str, pd.DataFrame], out_path: Path, processes: int = 16) -> None:
    if out_path.is_file():
        log(f"[1/3] ranker_4ckpt already cached: {out_path}")
        return
    t0 = time.time()
    log("[1/3] Building 4-checkpoint ranker cosines (formate_equal) + zscore_mean for all 4 dev datasets...")
    aw_fe = contrastive.resolve_adduct_weights("formate_equal")
    parts_df = []

    for ds in DEV_DATASETS:
        df = dfs[ds]
        orig_rows = df["orig_row"].to_numpy(np.int64)
        mols = sorted(df["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)

        # sim67 always from precomputed cosine caches (formate_equal)
        c_s67 = cosine_cache.Cache(SIM67_COSINES / ds).combine(aw_fe, pooling="weighted-mean")[orig_rows]

        if ds in NP_DATASETS:
            c_f30 = cosine_cache.Cache(FINAL30B_COSINES / ds).combine(aw_fe, pooling="weighted-mean")[orig_rows]
            c_a = cosine_cache.Cache(RV22_COSINES / "v2v2_A_best_ema" / ds).combine(aw_fe, pooling="weighted-mean")[orig_rows]
            c_b = cosine_cache.Cache(RV22_COSINES / "v2v2_B_best_ema" / ds).combine(aw_fe, pooling="weighted-mean")[orig_rows]
        else:
            # GNPS: compute A_best_ema, B_best_ema, and final30B in one shared-fingerprint pass on CPU!
            log(f"  Computing A_best_ema, B_best_ema, final30B on {ds} ({len(df):,} rows, {len(mols):,} mols)...")
            spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
            spec = stage.read_spectra(spec_p, mols, ranker_columns=True)
            smis = df["smiles"].astype(str).to_numpy()
            uniq_smis, ki = np.unique(smis, return_inverse=True)
            uniq_list = uniq_smis.tolist()
            rk_a = contrastive.Ranker(CKPT_A_EMA, threads=processes, log=lambda *a: None)
            rk_b = contrastive.Ranker(CKPT_B_EMA, threads=processes, log=lambda *a: None)
            rk_f = contrastive.Ranker(CKPT_F30B, threads=processes, log=lambda *a: None)
            res = contrastive.cosines_of_several(
                [rk_a, rk_b, rk_f], mol_arr, ki.astype(np.int64),
                lambda codes: [uniq_list[int(c)] for c in codes],
                spec, len(mols), aw_fe, processes=processes, log=log, pooling="weighted-mean",
            )
            c_a = res[0]["cosine"]
            c_b = res[1]["cosine"]
            c_f30 = res[2]["cosine"]
            # Sanity-check parity against precomputed GNPS ens4_AB_ema_fe cache!
            if FV2_GNPS_ENS4.is_file():
                ref_ens4 = np.load(FV2_GNPS_ENS4)
                got_ens4 = 0.25 * (c_a + c_b + c_s67 + c_f30)
                fin = np.isfinite(ref_ens4) & np.isfinite(got_ens4)
                max_err = float(np.max(np.abs(ref_ens4[fin] - got_ens4[fin])))
                log(f"  GNPS ens4_AB_ema parity vs precomputed cache: max_abs_err = {max_err:.2e}")

        # Fill missing cosines per checkpoint independently? No: stage.py combines first then fills missing.
        raw_mean = scorers.combine_checkpoint_cosines([c_a, c_b, c_s67, c_f30], mol_arr, mode="mean")
        z_mean = scorers.combine_checkpoint_cosines([c_a, c_b, c_s67, c_f30], mol_arr, mode="zscore_mean")
        # Also verify fill_missing_cosines cleanly
        raw_mean_f, _, _ = scorers.fill_missing_cosines(raw_mean, mol_arr, len(mols))
        z_mean_f, _, _ = scorers.fill_missing_cosines(z_mean, mol_arr, len(mols))

        # Verify 0% std shrinkage
        from pipeline.isomer_rank.meta_reranker import per_molecule_std
        sb = per_molecule_std(raw_mean_f, mol_arr, len(mols))
        sz = per_molecule_std(z_mean_f, mol_arr, len(mols))
        ok = np.isfinite(sb) & np.isfinite(sz) & (sb > 1e-12)
        max_std_diff = float(np.max(np.abs(sb[ok] - sz[ok])))
        log(f"  {ds}: stds=(A={np.nanstd(c_a):.4f}, B={np.nanstd(c_b):.4f}, s67={np.nanstd(c_s67):.4f}, f30B={np.nanstd(c_f30):.4f}) "
            f"zscore_mean per-mol std max_err={max_std_diff:.2e}")

        parts_df.append(pd.DataFrame({
            "dataset": ds,
            "molecule_id": df["molecule_id"].to_numpy(),
            "key": df["key"].to_numpy(),
            "orig_row": orig_rows,
            "cos_A_ema": c_a.astype(np.float64),
            "cos_B_ema": c_b.astype(np.float64),
            "cos_sim67": c_s67.astype(np.float64),
            "cos_final30B": c_f30.astype(np.float64),
            "cos_ens4_mean": raw_mean_f.astype(np.float64),
            "cos_ens4_zscore_mean": z_mean_f.astype(np.float64),
        }))

    out = pd.concat(parts_df, ignore_index=True)
    pq.write_table(pa.Table.from_pandas(out, preserve_index=False), out_path, compression="zstd")
    log(f"[1/3] Saved {out_path} ({len(out):,} rows in {time.time() - t0:.1f} s)")


def build_glacier_v2_rich(dfs: dict[str, pd.DataFrame], out_path: Path, processes: int = 16) -> None:
    if out_path.is_file():
        log(f"[2/3] glacier_v2_rich already cached: {out_path}")
        return
    t0 = time.time()
    log("[2/3] Computing rich GLACIER v2 metrics (cos, ent, fwd_cov, rev_miss) from 0-miss dev stores...")
    pos_sha = file_sha256(CKPT_G2_POS)
    neg_sha = file_sha256(CKPT_G2_NEG)
    ref_g2 = pq.read_table(GLACIER_V2_DEV_SCORES, columns=["dataset", "glacier_v2_hybrid"]).to_pandas()

    parts_df = []
    off = 0
    for ds in DEV_DATASETS:
        df = dfs[ds]
        n = len(df)
        smis_arr = df["smiles"].astype(str).to_numpy()
        mols = sorted(df["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
        in_sl = df["in_shortlist"].to_numpy(bool)

        spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        null_pol = "35ev" if ds == "gnps_timstof_stress" else "merge204060"
        em = False if ds == "gnps_timstof_stress" else True
        q_routed, _ = simulated.query_spectra_routed(
            spec_p, mols, null_policy=null_pol, merge_mode="bpi",
            energy_match=em, neg_mode="adduct_energy", neg_instrument="timsTOF", pos_mode="mh",
        )
        has_sp = np.zeros(len(mols), dtype=bool)
        has_sp[list(q_routed)] = True
        sel = np.flatnonzero(in_sl & has_sp[mol_arr])
        sl_mol = mol_arr[sel]
        sl_smis = smis_arr[sel]

        pos_need_e: dict[float, set[str]] = {}
        neg_need_k: dict[tuple[str, float, str], set[str]] = {}
        for m_c, s_v in zip(sl_mol.tolist(), sl_smis.tolist()):
            for ent in q_routed.get(m_c, ()):
                fam, plan = ent[4], ent[5]
                if fam == "N":
                    for ev, _ in plan:
                        neg_need_k.setdefault((ent[6], float(ev), ent[7]), set()).add(s_v)
                else:
                    for ev, _ in plan:
                        pos_need_e.setdefault(float(ev), set()).add(s_v)

        pos_sims_by_e = {}
        for ev, need in sorted(pos_need_e.items()):
            got = simulated.store_lookup(
                [GLACIER_V2_DEV_POS_STORE], need, glacier_sha256=pos_sha, log=lambda *a: None,
                adduct="[M+H]+", energy=ev, instrument="timsTOF",
            )
            assert not (need - set(got)), f"pos store miss on {ds} {ev}"
            pos_sims_by_e[ev] = got

        neg_sims_by_k = {}
        for k, need in sorted(neg_need_k.items()):
            got = simulated.store_lookup(
                [GLACIER_V2_DEV_NEG_STORE], need, glacier_sha256=neg_sha, log=lambda *a: None,
                adduct=k[0], energy=k[1], instrument=k[2],
            )
            assert not (need - set(got)), f"neg store miss on {ds} {k}"
            neg_sims_by_k[k] = got

        rich_sel = SR.routed_rich_metrics(
            sl_mol, sl_smis, q_routed, pos_sims_by_e, {},
            processes=processes, neg_sims_by_key=neg_sims_by_k, entropy_weight=0.5,
        )
        rich_all = np.full((n, len(SR.RICH_GLACIER_COLS)), np.nan, dtype=np.float64)
        rich_all[sel] = rich_sel
        ci = {c: idx for idx, c in enumerate(SR.RICH_GLACIER_COLS)}

        p_pres = np.nan_to_num(rich_all[:, ci["glacier_pos_present"]], nan=0.0)
        n_pres = np.nan_to_num(rich_all[:, ci["glacier_neg_present"]], nan=0.0)
        tot_p = p_pres + n_pres
        has_any = tot_p > 0.0
        p_cos = np.nan_to_num(rich_all[:, ci["glacier_pos_cos"]], nan=0.0)
        n_cos = np.nan_to_num(rich_all[:, ci["glacier_neg_cos"]], nan=0.0)
        p_ent = np.nan_to_num(rich_all[:, ci["glacier_pos_ent"]], nan=0.0)
        n_ent = np.nan_to_num(rich_all[:, ci["glacier_neg_ent"]], nan=0.0)
        g_cos = np.where(has_any, (p_cos * p_pres + n_cos * n_pres) / np.maximum(tot_p, 1.0), np.nan)
        g_ent = np.where(has_any, (p_ent * p_pres + n_ent * n_pres) / np.maximum(tot_p, 1.0), np.nan)
        g_hyb = np.where(has_any, rich_all[:, ci["glacier_hybrid"]], np.nan)
        g_fwd = np.where(has_any, rich_all[:, ci["glacier_fwd_cov"]], np.nan)
        g_rev = np.where(has_any, rich_all[:, ci["glacier_rev_miss"]], np.nan)

        # Verify parity vs glacier_v2_dev_scores.parquet
        ref_h = ref_g2["glacier_v2_hybrid"].iloc[off : off + n].to_numpy(np.float64)
        fin = np.isfinite(ref_h) & np.isfinite(g_hyb)
        max_err = float(np.max(np.abs(ref_h[fin] - g_hyb[fin]))) if fin.any() else 0.0
        log(f"  {ds}: scored {len(sel):,} rows, parity vs glacier_v2_dev_scores max_err={max_err:.2e}")
        off += n

        parts_df.append(pd.DataFrame({
            "dataset": ds,
            "molecule_id": df["molecule_id"].to_numpy(),
            "key": df["key"].to_numpy(),
            "orig_row": df["orig_row"].to_numpy(np.int64),
            "g2_hybrid": g_hyb,
            "g2_cos": g_cos,
            "g2_ent": g_ent,
            "g2_fwd_cov": g_fwd,
            "g2_rev_miss": g_rev,
            "g2_pos_cos": rich_all[:, ci["glacier_pos_cos"]],
            "g2_pos_ent": rich_all[:, ci["glacier_pos_ent"]],
            "g2_neg_cos": rich_all[:, ci["glacier_neg_cos"]],
            "g2_neg_ent": rich_all[:, ci["glacier_neg_ent"]],
        }))

    out = pd.concat(parts_df, ignore_index=True)
    pq.write_table(pa.Table.from_pandas(out, preserve_index=False), out_path, compression="zstd")
    log(f"[2/3] Saved {out_path} ({len(out):,} rows in {time.time() - t0:.1f} s)")


def build_frag_v2(dfs: dict[str, pd.DataFrame], out_path: Path, processes: int = 16) -> None:
    if out_path.is_file():
        log(f"[3/3] frag_v2_dev already cached: {out_path}")
        return
    t0 = time.time()
    log("[3/3] Computing fragments.py --fragment-rules-v2 (water=2, equal centring) on all 4 dev datasets...")
    parts_df = []
    for ds in DEV_DATASETS:
        df = dfs[ds]
        mols = sorted(df["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
        short = np.flatnonzero(df["in_shortlist"].to_numpy(bool))
        centre = np.ones(len(short), dtype=np.float64)  # equal centring matching shipped weight sets
        fk = df["formula_key"].to_numpy(np.uint64)
        smis = df["smiles"].astype(str).to_numpy()
        spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        fspec, of_mol, _ = scorers.query_spectra(spec_p, mols)
        f_off = fspec["off"]

        def spectra_of(m):
            return [
                (fspec["mz"][f_off[i] : f_off[i + 1]], fspec["it"][f_off[i] : f_off[i + 1]], fspec["precursor"][i], fspec["adduct"][i])
                for i in of_mol.get(m, [])
            ]

        frag_v2, loss_v2, _ = fragment_term.terms(
            mol_arr, short, centre, fk, lambda r: smis[r], spectra_of,
            n_scope=100, eps=fragment_term.EPS, processes=processes, log=lambda *a: None,
            water=2, rules_v2=True,
        )
        # Quick diff vs v1
        df_f = float(np.max(np.abs(frag_v2[short] - df["raw_frag_water"].to_numpy(float)[short])))
        df_l = float(np.max(np.abs(loss_v2[short] - df["raw_loss"].to_numpy(float)[short])))
        changed_f = float(np.mean(np.abs(frag_v2[short] - df["raw_frag_water"].to_numpy(float)[short]) > 1e-9))
        changed_l = float(np.mean(np.abs(loss_v2[short] - df["raw_loss"].to_numpy(float)[short]) > 1e-9))
        log(f"  {ds}: {len(short):,} sl rows, changed(frag={changed_f:.1%}, loss={changed_l:.1%}), max_diff=({df_f:.3f}, {df_l:.3f})")

        parts_df.append(pd.DataFrame({
            "dataset": ds,
            "molecule_id": df["molecule_id"].to_numpy(),
            "key": df["key"].to_numpy(),
            "orig_row": df["orig_row"].to_numpy(np.int64),
            "raw_frag_v2": frag_v2.astype(np.float64),
            "raw_loss_v2": loss_v2.astype(np.float64),
        }))

    out = pd.concat(parts_df, ignore_index=True)
    pq.write_table(pa.Table.from_pandas(out, preserve_index=False), out_path, compression="zstd")
    log(f"[3/3] Saved {out_path} ({len(out):,} rows in {time.time() - t0:.1f} s)")


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    meta, dfs, _ = load_dev_packs()
    log(f"Loaded {len(meta):,} dev molecules ({int((meta['fold'].astype(str) != 'external_check').sum()):,} in folds 0-4) — STRICT CASMI LOCK ACTIVE")
    build_ranker_4ckpt(dfs, WORK_DIR / "ranker_4ckpt_dev.parquet", processes=16)
    build_glacier_v2_rich(dfs, WORK_DIR / "glacier_v2_rich_dev.parquet", processes=16)
    build_frag_v2(dfs, WORK_DIR / "frag_v2_dev.parquet", processes=16)
    log("ALL DEV FEATURE CACHES BUILT CLEANLY.")


if __name__ == "__main__":
    main()
