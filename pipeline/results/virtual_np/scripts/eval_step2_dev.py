"""Step 2 Full-Stack Dev Folds 0-4 Scoring & Class-3 Prior Calibration.

STRICT ZERO CASMI LEAKAGE:
  - Evaluates ONLY unseen dev folds 0-4 (fold != 'external_check', 0 overlap with final_slice_t1.txt):
      * enveda_natural_products: ALL 168
      * timsbench_plant_standards: ALL 17
      * public_natural_products: 200 stratified (40 per fold 0-4)
      * gnps_timstof_stress: 150 stratified (30 per fold 0-4)
  - NEVER reads CASMI 2022 or CASMI 2017.
  - Honest Simulated Class-3 Leave-One-Out:
      * True competition_key(s) masked out of index.arrow, parent lookup, known candidates, and library/analogue lookup (hide_noref).
      * Virtual candidates ALWAYS have in_library=False, library_cosine=NaN.
  - Scores virtual candidates with the EXACT real Wave 3 stack:
      t2_ens (sim67 + sim67_timstof + final30B) + NP_Score + FLARE (flare_v1_last.pt) +
      routed GLACIER (s3_arm3.pt energy_match merge204060 + s2_neg.pt adduct_energy, hybrid) +
      frag_water (water=2) + loss + ana (substructure=5, top3, hide_noref).

Writes:
  build/virtual_np/dev04_scored_<ds>.parquet   (reusable scored virtual candidates, <20 MB total)
  pipeline/results/virtual_np/dev_step2_calibration.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.flare import scorer as flare_scorer  # noqa: E402
from pipeline.formula_to_isomer import virtual_np as vnp  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.isomer_rank import analogue as A  # noqa: E402
from pipeline.isomer_rank import analogue_term, combiner, contrastive, fragment_term, score, scorers, stage as rstage, structure_prior  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

DEV_META = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache/meta.parquet")
SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
FLARE_DEV_CACHE = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/dev_unseen_flare_scores.parquet")
CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
EVAL_RUNS = INPUTS / "evaluation_runs"
RANKER_DIR = INPUTS / "isomer_rank" / "ranker"
REFERENCE_DIR = INPUTS / "isomer_rank" / "reference"
GLACIER_POS = INPUTS / "glacier" / "s3_arm3.pt"
GLACIER_NEG = INPUTS / "glacier" / "s2_neg.pt"
FLARE_CKPT = INPUTS / "flare" / "flare_v1_last.pt"
DEFAULT_SET = "ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"

BUILD_VNP = OUT / "virtual_np"
OUT_JSON = ROOT / "pipeline" / "results" / "virtual_np" / "dev_step2_calibration.json"

DATASET_CAPS = {
    "enveda_natural_products": None,      # ALL 168
    "timsbench_plant_standards": None,    # ALL 17
    "public_natural_products": 200,       # 40 per fold 0-4
    "gnps_timstof_stress": 150,           # 30 per fold 0-4
}

TOP_FORMULAS = 3
MAX_PARENTS_PER_DELTA = 20
MAX_VIRTUAL_PER_FORMULA = 120
MAX_VIRTUAL_PER_MOL = 180
VIRTUAL_SHORTLIST_POOL = 25

CUT = 25
BOOT = 5000

_W_CACHE: vnp.ParentLookupCache | None = None


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _init_gen_worker(idx_path: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    global _W_CACHE
    _W_CACHE = vnp.ParentLookupCache(Index(idx_path))


def _gen_loo_chunk(args):
    """Generate LOO virtual candidates for a chunk of molecules."""
    items, top_f, max_p, max_vf, max_vm = args
    assert _W_CACHE is not None
    rows = []
    for mid, fks, frs, llrs, true_keys, known_excl in items:
        tks = frozenset(true_keys)
        excl = frozenset(known_excl) - tks
        # Temporarily remove true_keys from known_keys_at for honest LOO
        saved = {}
        for fk in fks:
            kk = _W_CACHE.known_keys_at(int(fk))
            if kk & tks:
                saved[int(fk)] = kk
                _W_CACHE._known_keys[int(fk)] = kk - tks
        cands = vnp.generate_for_molecule(
            fks, frs, llrs, _W_CACHE,
            top_formulas=top_f, max_parents_per_delta=max_p,
            max_virtual_per_formula=max_vf, max_virtual_per_mol=max_vm,
            exclude_keys=excl, mask_parent_keys=tks,
        )
        for fk, orig in saved.items():
            _W_CACHE._known_keys[fk] = orig
        for fr, llr, c in cands:
            rows.append({
                "molecule_id": mid,
                "key": c.key,
                "smiles": c.smiles,
                "formula_key": int(c.formula_key),
                "formula_rank": int(fr),
                "formula_llr": float(llr),
                "n_routes": int(c.n_routes),
                "n_parents": int(c.n_parents),
                "parent_n_taxa": int(c.parent_n_taxa),
                "parent_pop": float(c.parent_pop),
                "parent_in_coconut": bool(c.parent_in_coconut),
                "best_reaction": c.best_reaction,
                "is_answer": c.key in tks,
            })
    return rows


def select_molecules(meta: pd.DataFrame) -> dict[str, list[str]]:
    """Deterministically select strict dev folds 0-4 molecules per dataset."""
    dev04 = meta[meta["fold"] != "external_check"].copy()
    assert not any("casmi" in str(d).lower() for d in dev04["dataset"].unique())
    frozen = set((ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt").read_text().split())
    assert len(set(dev04["molecule_id"]) & frozen) == 0

    selected: dict[str, list[str]] = {}
    for ds, cap in DATASET_CAPS.items():
        sub = dev04[dev04["dataset"] == ds].sort_values(["fold", "pubchem_only", "molecule_id"])
        if cap is None or len(sub) <= cap:
            selected[ds] = sorted(sub["molecule_id"].tolist())
        else:
            per_fold = cap // 5
            picks = []
            for f in sorted(sub["fold"].unique()):
                fsub = sub[sub["fold"] == f].reset_index(drop=True)
                idx = np.linspace(0, len(fsub) - 1, per_fold, dtype=int)
                picks.extend(fsub.iloc[idx]["molecule_id"].tolist())
            selected[ds] = sorted(picks)
    return selected


def build_and_score_dataset(
    ds: str,
    mids: list[str],
    cfg: combiner.Configuration,
    rankers: list,
    aidx: A.AnalogueIndex,
    st_ana: A.Structures,
    ref: Reference,
    idx_path: Path,
) -> pd.DataFrame:
    """Generate and full-stack score virtual candidates for one dataset (cached on disk)."""
    cache_file = BUILD_VNP / f"dev04_scored_{ds}.parquet"
    if cache_file.is_file():
        df_c = pq.read_table(cache_file).to_pandas()
        if set(df_c["molecule_id"].unique()) <= set(mids) and len(df_c) > 0:
            log(f"[{ds}] Loaded cached scored virtual candidates ({len(df_c):,} rows) from {cache_file}")
            return df_c

    t0 = time.time()
    cap_inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
    cand_dir = Path(cap_inp["candidates"])
    spec_path = Path(cap_inp["spectra"])
    hide_noref = EVAL_RUNS / ds / "up_to_3_spectra" / "hide_noref.parquet"
    fr_path = EVAL_RUNS / ds / "up_to_3_spectra" / "formula_rank" / "scores.parquet"

    ans = catalog.answers(ds)
    ans_sub = ans[ans["case_id"].isin(set(mids))]
    true_keys_map = ans_sub.groupby("case_id")["metric_key"].apply(lambda s: sorted(set(s.tolist()))).to_dict()

    # Load top-3 formulas from formula_rank
    fr = pq.read_table(fr_path, columns=["molecule_id", "formula_key", "llr"]).to_pandas()
    fr = fr[fr["molecule_id"].isin(set(mids)) & np.isfinite(fr["llr"])].copy()
    fr["rank"] = fr.groupby("molecule_id", sort=False).cumcount() + 1
    fr_top = fr[fr["rank"] <= TOP_FORMULAS]

    # Known keys per molecule from dev_cache so virtual never collides with known candidates in any formula
    kc = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet").to_pandas()
    kc = kc[kc["molecule_id"].isin(set(mids))].copy()
    known_keys_by_mol = kc.groupby("molecule_id")["key"].apply(lambda s: sorted(set(s.tolist()))).to_dict()

    items = []
    for mid, grp in fr_top.groupby("molecule_id", sort=False):
        items.append((
            mid,
            grp["formula_key"].astype(np.uint64).tolist(),
            grp["rank"].astype(int).tolist(),
            grp["llr"].astype(float).tolist(),
            true_keys_map.get(mid, []),
            known_keys_by_mol.get(mid, []),
        ))

    # 1. Parallel LOO generation
    n_workers = min(24, os.cpu_count() or 1)
    chunk_size = max(1, (len(items) + n_workers * 2 - 1) // (n_workers * 2))
    chunks = [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]
    vrows = []
    with ProcessPoolExecutor(
        max_workers=n_workers, mp_context=get_context("spawn"),
        initializer=_init_gen_worker, initargs=(str(idx_path),),
    ) as ex:
        futs = [ex.submit(_gen_loo_chunk, (ch, TOP_FORMULAS, MAX_PARENTS_PER_DELTA, MAX_VIRTUAL_PER_FORMULA, MAX_VIRTUAL_PER_MOL)) for ch in chunks]
        for fut in as_completed(futs):
            vrows.extend(fut.result())

    vdf = pd.DataFrame(vrows)
    if len(vdf) == 0:
        log(f"[{ds}] Generated 0 virtual rows!")
        return vdf
    vdf = vdf.sort_values(["molecule_id", "formula_rank", "key"]).reset_index(drop=True)
    n_hits = int(vdf.groupby("molecule_id")["is_answer"].any().sum())
    log(f"[{ds}] Generated {len(vdf):,} virtual candidates for {vdf['molecule_id'].nunique()}/{len(mids)} mols "
        f"(LOO hits={n_hits}/{len(mids)} = {100*n_hits/len(mids):.1f}%) in {time.time()-t0:.1f}s")

    # 2. NP_Score on all virtual SMILES
    t1 = time.time()
    np_vals = structure_prior.columns(vdf["smiles"].tolist(), processes=min(24, os.cpu_count() or 1), sa=False)[:, 0]
    vdf["np_score"] = np_vals.astype(np.float32)
    log(f"[{ds}] NP_Score on {len(vdf):,} virtual rows in {time.time()-t1:.1f}s")

    # 3. 3-checkpoint t2_ens cosines on ALL virtual rows
    t1 = time.time()
    v_mols = sorted(vdf["molecule_id"].unique().tolist())
    v_pos = {m: i for i, m in enumerate(v_mols)}
    v_mol_arr = vdf["molecule_id"].map(v_pos).to_numpy(np.int64)
    uniq_smis, inv_smi = np.unique(vdf["smiles"].to_numpy(object), return_inverse=True)
    spec_r = rstage.read_spectra(spec_path, v_mols, ranker_columns=True)
    table_aw = cfg.ranker.get("adduct_weights_table")
    pooling = cfg.ranker.get("pooling") or scorers.POOLING_BEFORE
    res_r = contrastive.cosines_of_several(
        rankers, v_mol_arr, inv_smi.astype(np.int64),
        lambda codes: uniq_smis[np.asarray(codes, np.int64)].tolist(),
        spec_r, len(v_mols), table_aw, processes=min(24, os.cpu_count() or 1),
        log=lambda *a: None, pooling=pooling,
    )
    cos_parts = [np.asarray(x["cosine"], np.float64) for x in res_r]
    t2_cos = np.mean(np.stack(cos_parts), axis=0)
    vdf["cos_sim67"] = cos_parts[0].astype(np.float32)
    vdf["cos_sim67_timstof"] = cos_parts[1].astype(np.float32)
    vdf["cos_final30b"] = cos_parts[2].astype(np.float32)
    vdf["t2_ens"] = t2_cos.astype(np.float32)
    log(f"[{ds}] t2_ens cosines on {len(vdf):,} virtual rows ({len(uniq_smis):,} unique SMILES) in {time.time()-t1:.1f}s")

    # 4. Select top VIRTUAL_SHORTLIST_POOL (25) virtual rows per molecule for full-stack scoring
    a_w, b_w = float(cfg.weights["formula"]), float(cfg.weights["cosine"])
    np_fill = np.where(np.isfinite(np_vals), np_vals, 0.0)
    # Pre-shortlist virtual ranking proxy: formula + spectral + NP-likeness + mild route support
    pre_v = a_w * vdf["formula_llr"].to_numpy(np.float64) + b_w * np.nan_to_num(t2_cos, nan=-1.0) + 0.5654 * np_fill
    vdf["_pre"] = pre_v
    vdf["v_pre_rank"] = vdf.groupby("molecule_id")["_pre"].rank(ascending=False, method="first").astype(np.int32)
    in_vsl = (vdf["v_pre_rank"] <= VIRTUAL_SHORTLIST_POOL).to_numpy(bool)
    vdf["in_vsl"] = in_vsl
    vsl_idx = np.flatnonzero(in_vsl)
    vsl_hits = int(vdf.loc[in_vsl].groupby("molecule_id")["is_answer"].any().sum())
    log(f"[{ds}] Virtual shortlist (top {VIRTUAL_SHORTLIST_POOL}/mol): {len(vsl_idx):,} rows "
        f"(LOO hits in vsl={vsl_hits}/{n_hits} of generated = {100*vsl_hits/len(mids):.1f}% of {len(mids)})")

    # 5. FLARE on virtual shortlist rows
    t1 = time.time()
    fl_res = flare_scorer.score_shortlist(
        FLARE_CKPT, v_mol_arr, vsl_idx, vdf["smiles"].to_numpy(object)[vsl_idx],
        spec_r, len(v_mols), adduct_weights_table=table_aw, pooling=pooling,
        threads=16, processes=16, log=lambda *a: None,
    )
    flare_col = np.full(len(vdf), np.nan, dtype=np.float32)
    flare_col[vsl_idx] = fl_res["flare_score"].astype(np.float32)
    vdf["flare_score"] = flare_col
    log(f"[{ds}] FLARE on {len(vsl_idx):,} virtual shortlist rows in {time.time()-t1:.1f}s "
        f"(unsimulable={fl_res['info']['counts'].get('rows_unsimulable', 0)})")

    # 6. Routed GLACIER (s3_arm3 + s2_neg, energy_match, merge204060, adduct_energy, hybrid) on virtual shortlist rows
    t1 = time.time()
    tmp_dir = BUILD_VNP / f"tmp_vcand_{ds}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({
            "molecule_id": pa.array(vdf["molecule_id"].tolist(), pa.string()),
            "key": pa.array(vdf["key"].tolist(), pa.string()),
            "smiles": pa.array(vdf["smiles"].tolist(), pa.string()),
        }),
        tmp_dir / "candidates.parquet",
    )
    g_cache_root = BUILD_VNP / "glacier_cache"
    g_scores, g_info = scorers.glacier_routed(
        cfg.glacier, tmp_dir, spec_path, v_mols, v_mol_arr, np.arange(len(vdf), dtype=np.int64),
        vsl_idx, [], None, processes=min(28, os.cpu_count() or 1), log=lambda m: log(f"  [{ds}] {m}"),
        cache=None,
        pos_checkpoint=GLACIER_POS, pos_instrument="timsTOF", pos_cache=g_cache_root / "pos_s3_arm3",
        neg_checkpoint=GLACIER_NEG, neg_instrument="timsTOF", neg_cache=g_cache_root / "neg_s2_neg",
        neg_mode="adduct_energy", energy_match=True, null_energy="merge204060",
        merge_mode="bpi", metric="hybrid", metric_scope="all", entropy_weight=0.5,
    )
    vdf["glacier_hybrid"] = g_scores.astype(np.float32)
    vdf["has_glacier"] = np.isfinite(g_scores)
    log(f"[{ds}] Routed GLACIER on {len(vsl_idx):,} virtual shortlist rows in {time.time()-t1:.1f}s")

    # 7. Exact frag_water (water=2) + loss + ana (substructure=5, top3, hide_noref), centred strictly on KNOWN shortlist!
    t1 = time.time()
    kc_sl = kc[kc["in_shortlist"].astype(bool) & kc["molecule_id"].isin(set(v_mols))].copy()
    orig_rows = kc_sl["orig_row"].to_numpy(np.int64)
    ord_o = np.argsort(orig_rows, kind="stable")
    k_smis = np.empty(len(orig_rows), object)
    k_smis[ord_o] = rstage.smiles_of(cand_dir / "candidates.parquet", orig_rows[ord_o])

    k_mol_arr = kc_sl["molecule_id"].map(v_pos).to_numpy(np.int64)
    k_fk_arr = kc_sl["formula_key"].to_numpy(np.uint64)
    k_key_arr = kc_sl["key"].to_numpy(object)

    v_sl_mol = v_mol_arr[vsl_idx]
    v_sl_fk = vdf["formula_key"].to_numpy(np.uint64)[vsl_idx]
    v_sl_key = vdf["key"].to_numpy(object)[vsl_idx]
    v_sl_smi = vdf["smiles"].to_numpy(object)[vsl_idx]

    n_k = len(k_mol_arr)
    n_v = len(vsl_idx)
    comb_mol = np.concatenate([k_mol_arr, v_sl_mol])
    comb_fk = np.concatenate([k_fk_arr, v_sl_fk])
    comb_key = np.concatenate([k_key_arr, v_sl_key])
    comb_smi = np.concatenate([k_smis, v_sl_smi])
    comb_is_v = np.concatenate([np.zeros(n_k, dtype=bool), np.ones(n_v, dtype=bool)])
    comb_short = np.arange(n_k + n_v, dtype=np.int64)

    # Centre weight: 1.0 on known rows, 1e-12 on virtual rows (zero perturbation to known baseline;
    # automatically falls back to exact equal centring when a (mol, formula) has only virtual rows!)
    comb_centre = np.where(comb_is_v, 1e-12, 1.0)

    fspec, of_mol, _ = scorers.query_spectra(spec_path, v_mols)
    f_off = fspec["off"]

    def spectra_of(m):
        return [(fspec["mz"][f_off[i]:f_off[i + 1]], fspec["it"][f_off[i]:f_off[i + 1]], fspec["precursor"][i], fspec["adduct"][i]) for i in of_mol.get(m, [])]

    frag_all, loss_all, _ = fragment_term.terms(
        comb_mol, comb_short, comb_centre, comb_fk,
        lambda r: comb_smi[r], spectra_of, n_scope=100, eps=cfg.eps["frag"],
        processes=min(24, os.cpu_count() or 1), log=lambda *a: None, water=cfg.eps.get("frag_water", 2),
    )

    def query_of(m):
        ii = of_mol.get(m, [])
        return A.query_spectra({
            "ms2_mzs": [fspec["mz"][f_off[i]:f_off[i + 1]] for i in ii],
            "ms2_normalized_intensities": [fspec["it"][f_off[i]:f_off[i + 1]] for i in ii],
            "precursor_mz": [fspec["precursor"][i] for i in ii],
            "adduct": [fspec["adduct"][i] for i in ii],
        })

    a_hidden, _ = A.read_hide(hide_noref, ref, molecules=set(v_mols))
    ana_all, _ = analogue_term.terms(
        comb_mol, comb_short, comb_centre, comb_fk, comb_key,
        lambda r: comb_smi[r], query_of, v_mols, aidx, st_ana, a_hidden,
        n_scope=100, eps=cfg.eps["ana"], processes=min(24, os.cpu_count() or 1),
        log=lambda *a: None, form=cfg.eps.get("ana_form"),
    )

    f_w, l_w, an_w = float(cfg.weights["frag"]), float(cfg.weights["loss"]), float(cfg.weights["ana"])
    frag_term_v = np.zeros(len(vdf), dtype=np.float32)
    ana_term_v = np.zeros(len(vdf), dtype=np.float32)
    frag_term_v[vsl_idx] = (f_w * frag_all[n_k:] + l_w * loss_all[n_k:]).astype(np.float32)
    ana_term_v[vsl_idx] = (an_w * ana_all[n_k:]).astype(np.float32)
    vdf["frag"] = frag_term_v
    vdf["ana"] = ana_term_v
    log(f"[{ds}] frag_water + loss + ana (hide_noref) on {len(vsl_idx):,} virtual shortlist rows in {time.time()-t1:.1f}s")

    vdf.drop(columns=["_pre"], inplace=True)
    BUILD_VNP.mkdir(parents=True, exist_ok=True)
    vdf.to_parquet(cache_file, index=False, compression="zstd")
    log(f"[{ds}] Saved {cache_file} ({len(vdf):,} rows, {cache_file.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s total")
    return vdf


def mrr_from_ranks(ranks: np.ndarray) -> float:
    return float(np.where((ranks >= 1) & (ranks <= CUT), 1.0 / np.maximum(ranks, 1), 0.0).mean())


def paired_ci(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    diff = b - a
    d = float(diff.mean())
    if np.all(np.abs(diff) <= 1e-15):
        return d, 0.0, 0.0
    boots = rng.choice(diff, size=(BOOT, len(diff))).mean(axis=1)
    return d, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def build_known_packs(selected: dict[str, list[str]], cfg: combiner.Configuration) -> dict[str, pd.DataFrame]:
    """Load precomputed Wave 3 W1_t2 + FLARE known candidate tables for selected dev04 molecules."""
    flare_all = pq.read_table(FLARE_DEV_CACHE).to_pandas()
    a_w, b_w, c_w = float(cfg.weights["formula"]), float(cfg.weights["cosine"]), float(cfg.weights["glacier"])

    packs = {}
    for ds, mids in selected.items():
        mid_set = set(mids)
        df = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet").to_pandas()
        fl = flare_all[flare_all["dataset"] == ds].reset_index(drop=True)
        assert len(df) == len(fl) and (df["orig_row"].to_numpy() == fl["orig_row"].to_numpy()).all()
        df["flare_score"] = fl["flare_score"].to_numpy(np.float64)
        df = df[df["molecule_id"].isin(mid_set)].reset_index(drop=True)
        df["t2_ens"] = (df["cos_sim67"] + df["cos_sim67_timstof"] + df["cos_final30b"]) / 3.0

        mols = sorted(df["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
        in_sl = df["in_shortlist"].to_numpy(bool)
        sl_idx = np.flatnonzero(in_sl)

        fl_v = df["flare_score"].to_numpy(np.float64).copy()
        if not np.isfinite(fl_v).all():
            mu_map = pd.Series(fl_v, index=df.index)[in_sl & np.isfinite(fl_v)].groupby(df["molecule_id"]).mean()
            mu = df["molecule_id"].map(mu_map).fillna(0.0).to_numpy(np.float64)
            fl_v = np.where(np.isfinite(fl_v), fl_v, mu)

        # Compute exact shift_m from known shortlist so virtual FLARE uses exact same additive alignment
        t2_arr = df["t2_ens"].to_numpy(np.float64)
        cos_bl, _ = flare_scorer.blend_shortlist_cosines(
            t2_arr, mol_arr, sl_idx, fl_v[sl_idx], len(mols),
            weight=0.50, scale=1.7380, renorm=1.1110, preserve_shortlist_mean=True,
        )
        raw_bl_sl = (0.50 * t2_arr[sl_idx] + 0.50 * 1.7380 * fl_v[sl_idx]) * 1.1110
        shift_sl = cos_bl[sl_idx] - raw_bl_sl
        shift_by_mol = pd.Series(shift_sl).groupby(df["molecule_id"].iloc[sl_idx].to_numpy()).mean().to_dict()

        g_term = np.where(df["has_glacier"].to_numpy(bool), c_w * df["glacier_hybrid"].to_numpy(np.float64), 0.0)
        df["tot_nolib"] = (
            df["prior"].to_numpy(np.float64)
            + a_w * df["formula_llr"].to_numpy(np.float64)
            + b_w * cos_bl
            + g_term
            + df["frag"].to_numpy(np.float64)
            + df["ana"].to_numpy(np.float64)
        )
        # Pre-shortlist score (for margin gating evaluation)
        df["s1_known"] = df["prior"].to_numpy(np.float64) + a_w * df["formula_llr"].to_numpy(np.float64) + b_w * t2_arr
        # Fix-1 continuous library bonus (w=15, fl=0.75, ma=0) on noref & twins
        lib_nr = df["lib_noref_any"].to_numpy(np.float64)
        lib_tw = df["lib_twins_any"].to_numpy(np.float64)
        df["tot_fix1_noref"] = df["tot_nolib"] + score.continuous_library_bonus(lib_nr, None, lib_weight=15.0, lib_floor=0.75, multi_adduct_bonus=0.0)
        df["tot_fix1_twins"] = df["tot_nolib"] + score.continuous_library_bonus(lib_tw, None, lib_weight=15.0, lib_floor=0.75, multi_adduct_bonus=0.0)
        df.attrs["flare_shift_by_mol"] = shift_by_mol
        packs[ds] = df
    return packs


def evaluate_config(
    known_packs: dict[str, pd.DataFrame],
    virt_packs: dict[str, pd.DataFrame],
    selected: dict[str, list[str]],
    cfg: combiner.Configuration,
    *,
    q_virtual: float,
    w_np_virt: float,
    w_route: float,
    m_virt: int,
    margin_gate: float | None,
) -> dict:
    """Evaluate ONE Virtual NP prior/gating config across both Simulated Class-3 (LOO) and Normal Class-1/2."""
    a_w, b_w, c_w = float(cfg.weights["formula"]), float(cfg.weights["cosine"]), float(cfg.weights["glacier"])
    odds_log = float(np.log(q_virtual / (1.0 - q_virtual)))

    per_mol_records = []
    for ds, mids in selected.items():
        kdf = known_packs[ds]
        vdf = virt_packs[ds]
        shift_map = kdf.attrs["flare_shift_by_mol"]

        # Group known and virtual by molecule_id for ultra-fast exact evaluation
        k_groups = {m: g for m, g in kdf.groupby("molecule_id", sort=False)}
        v_groups = {m: g for m, g in vdf.groupby("molecule_id", sort=False)} if len(vdf) else {}

        for mid in mids:
            kg = k_groups.get(mid)
            vg = v_groups.get(mid)
            if kg is None or len(kg) == 0:
                continue

            # Baseline known scores (Normal Class-1/2)
            k_is_ans = kg["is_answer"].to_numpy(bool)
            k_tot_nolib = kg["tot_nolib"].to_numpy(np.float64)
            k_tot_nr = kg["tot_fix1_noref"].to_numpy(np.float64)
            k_tot_tw = kg["tot_fix1_twins"].to_numpy(np.float64)
            k_s1 = kg["s1_known"].to_numpy(np.float64)
            k_max_s1_all = float(np.nanmax(k_s1)) if len(k_s1) else -1e9
            k_non_ans = ~k_is_ans
            k_max_s1_loo = float(np.nanmax(k_s1[k_non_ans])) if k_non_ans.any() else -1e9

            # Compute baseline normal ranks (without virtual)
            def rank_of_ans(scores_arr, ans_mask):
                if not ans_mask.any():
                    return 0
                ord_i = np.argsort(-np.nan_to_num(scores_arr, nan=-1e9), kind="stable")
                hits = np.flatnonzero(ans_mask[ord_i])
                return int(hits[0] + 1) if len(hits) else 0

            base_r_nolib = rank_of_ans(k_tot_nolib, k_is_ans)
            base_r_nr = rank_of_ans(k_tot_nr, k_is_ans)
            base_r_tw = rank_of_ans(k_tot_tw, k_is_ans)

            if vg is None or len(vg) == 0:
                per_mol_records.append({
                    "dataset": ds, "molecule_id": mid,
                    "base_rr_nolib": 1.0 / base_r_nolib if 1 <= base_r_nolib <= CUT else 0.0,
                    "norm_rr_nolib": 1.0 / base_r_nolib if 1 <= base_r_nolib <= CUT else 0.0,
                    "base_rr_nr": 1.0 / base_r_nr if 1 <= base_r_nr <= CUT else 0.0,
                    "norm_rr_nr": 1.0 / base_r_nr if 1 <= base_r_nr <= CUT else 0.0,
                    "base_rr_tw": 1.0 / base_r_tw if 1 <= base_r_tw <= CUT else 0.0,
                    "norm_rr_tw": 1.0 / base_r_tw if 1 <= base_r_tw <= CUT else 0.0,
                    "c3_rank_nolib": 0, "c3_rr_nolib": 0.0,
                    "c3_rank_nr": 0, "c3_rr_nr": 0.0,
                    "n_vsl_norm": 0, "n_vsl_c3": 0,
                })
                continue

            # Compute 3-class virtual prior over molecule's virtual candidates
            v_is_ans = vg["is_answer"].to_numpy(bool)
            v_np = vg["np_score"].to_numpy(np.float64)
            v_np = np.where(np.isfinite(v_np), v_np, float(np.nanmean(v_np)) if np.isfinite(v_np).any() else 0.0)
            v_lp = np.log1p(vg["n_parents"].to_numpy(np.float64))
            v_t2 = vg["t2_ens"].to_numpy(np.float64)
            v_fllr = vg["formula_llr"].to_numpy(np.float64)
            v_fl = vg["flare_score"].to_numpy(np.float64)
            v_gl = vg["glacier_hybrid"].to_numpy(np.float64)
            v_has_gl = vg["has_glacier"].to_numpy(bool)
            v_frag = vg["frag"].to_numpy(np.float64)
            v_ana = vg["ana"].to_numpy(np.float64)
            v_pre_r = vg["v_pre_rank"].to_numpy(np.int32)

            shift_m = float(shift_map.get(mid, 0.0))

            def score_virtual_subset(mask_sub: np.ndarray, k_best_s1: float) -> tuple[np.ndarray, int]:
                if not mask_sub.any():
                    return np.zeros(0, np.float64), 0
                np_s = v_np[mask_sub]
                lp_s = v_lp[mask_sub]
                t2_s = v_t2[mask_sub]
                fllr_s = v_fllr[mask_sub]
                fl_s = v_fl[mask_sub]
                gl_s = v_gl[mask_sub]
                hgl_s = v_has_gl[mask_sub]
                fr_s = v_frag[mask_sub]
                an_s = v_ana[mask_sub]
                pr_s = v_pre_r[mask_sub]

                x = w_np_virt * np_s + w_route * lp_s
                x_shift = x - np.max(x)
                log_Z = float(np.log(np.sum(np.exp(x_shift))))
                prior_v = odds_log + (x_shift - log_Z)
                s1_v = prior_v + a_w * fllr_s + b_w * t2_s

                # Which virtual rows receive full shortlist scoring (top m_virt AND optional margin_gate)?
                # We have real FLARE/GLACIER/frag/ana for pr_s <= VIRTUAL_SHORTLIST_POOL (25)
                elig = (pr_s <= min(m_virt, VIRTUAL_SHORTLIST_POOL))
                if margin_gate is not None:
                    elig = elig & (s1_v >= k_best_s1 - float(margin_gate))
                n_sl = int(elig.sum())

                cos_use = t2_s.copy()
                if n_sl > 0:
                    fl_ok = elig & np.isfinite(fl_s)
                    if fl_ok.any():
                        cos_use[fl_ok] = (0.50 * t2_s[fl_ok] + 0.50 * 1.7380 * fl_s[fl_ok]) * 1.1110 + shift_m
                g_use = np.where(elig & hgl_s, c_w * gl_s, 0.0)
                f_use = np.where(elig, fr_s, 0.0)
                a_use = np.where(elig, an_s, 0.0)
                tot_v = prior_v + a_w * fllr_s + b_w * cos_use + g_use + f_use + a_use
                return tot_v, n_sl

            # Condition B: Normal Class-1/2 (exclude true_key from virtual because it is already in index!)
            v_norm_mask = ~v_is_ans
            v_tot_norm, n_vsl_norm = score_virtual_subset(v_norm_mask, k_max_s1_all)
            norm_r_nolib = rank_of_ans(
                np.concatenate([k_tot_nolib, v_tot_norm]),
                np.concatenate([k_is_ans, np.zeros(len(v_tot_norm), dtype=bool)]),
            )
            norm_r_nr = rank_of_ans(
                np.concatenate([k_tot_nr, v_tot_norm]),
                np.concatenate([k_is_ans, np.zeros(len(v_tot_norm), dtype=bool)]),
            )
            norm_r_tw = rank_of_ans(
                np.concatenate([k_tot_tw, v_tot_norm]),
                np.concatenate([k_is_ans, np.zeros(len(v_tot_norm), dtype=bool)]),
            )

            # Condition A: Honest Simulated Class-3 LOO (drop true_key from known, keep all LOO virtual!)
            v_all_mask = np.ones(len(vg), dtype=bool)
            v_tot_c3, n_vsl_c3 = score_virtual_subset(v_all_mask, k_max_s1_loo)
            c3_r_nolib = rank_of_ans(
                np.concatenate([k_tot_nolib[k_non_ans], v_tot_c3]),
                np.concatenate([np.zeros(int(k_non_ans.sum()), dtype=bool), v_is_ans]),
            )
            c3_r_nr = rank_of_ans(
                np.concatenate([k_tot_nr[k_non_ans], v_tot_c3]),
                np.concatenate([np.zeros(int(k_non_ans.sum()), dtype=bool), v_is_ans]),
            )

            per_mol_records.append({
                "dataset": ds, "molecule_id": mid,
                "base_rr_nolib": 1.0 / base_r_nolib if 1 <= base_r_nolib <= CUT else 0.0,
                "norm_rr_nolib": 1.0 / norm_r_nolib if 1 <= norm_r_nolib <= CUT else 0.0,
                "base_rr_nr": 1.0 / base_r_nr if 1 <= base_r_nr <= CUT else 0.0,
                "norm_rr_nr": 1.0 / norm_r_nr if 1 <= norm_r_nr <= CUT else 0.0,
                "base_rr_tw": 1.0 / base_r_tw if 1 <= base_r_tw <= CUT else 0.0,
                "norm_rr_tw": 1.0 / norm_r_tw if 1 <= norm_r_tw <= CUT else 0.0,
                "c3_rank_nolib": c3_r_nolib,
                "c3_rr_nolib": 1.0 / c3_r_nolib if 1 <= c3_r_nolib <= CUT else 0.0,
                "c3_rank_nr": c3_r_nr,
                "c3_rr_nr": 1.0 / c3_r_nr if 1 <= c3_r_nr <= CUT else 0.0,
                "n_vsl_norm": n_vsl_norm, "n_vsl_c3": n_vsl_c3,
            })

    rdf = pd.DataFrame(per_mol_records)
    rng = np.random.default_rng(0)

    def agg(sub: pd.DataFrame) -> dict:
        if len(sub) == 0:
            return {}
        d_nl, lo_nl, hi_nl = paired_ci(sub["base_rr_nolib"].to_numpy(), sub["norm_rr_nolib"].to_numpy(), rng)
        d_nr, lo_nr, hi_nr = paired_ci(sub["base_rr_nr"].to_numpy(), sub["norm_rr_nr"].to_numpy(), rng)
        d_tw, lo_tw, hi_tw = paired_ci(sub["base_rr_tw"].to_numpy(), sub["norm_rr_tw"].to_numpy(), rng)
        c3_r = sub["c3_rank_nr"].to_numpy()
        c3_mrr = float(sub["c3_rr_nr"].mean())
        c3_mrr_nl = float(sub["c3_rr_nolib"].mean())
        out = {
            "n": int(len(sub)),
            "base_mrr_nr": round(float(sub["base_rr_nr"].mean()), 5),
            "norm_delta_nolib": round(d_nl, 5),
            "norm_delta_nr": round(d_nr, 5),
            "norm_delta_nr_ci": [round(lo_nr, 5), round(hi_nr, 5)],
            "norm_delta_tw": round(d_tw, 5),
            "c3_mrr_nolib": round(c3_mrr_nl, 5),
            "c3_mrr_nr": round(c3_mrr, 5),
            "c3_top1_nr": round(float((c3_r == 1).mean()), 4),
            "c3_top5_nr": round(float(((c3_r >= 1) & (c3_r <= 5)).mean()), 4),
            "c3_top25_nr": round(float(((c3_r >= 1) & (c3_r <= 25)).mean()), 4),
            "mean_vsl_norm": round(float(sub["n_vsl_norm"].mean()), 2),
            "mean_vsl_c3": round(float(sub["n_vsl_c3"].mean()), 2),
        }
        for p_c3 in (0.10, 0.20, 0.33):
            # Expected mixed Class-1/2/3 MRR gain over baseline (where Class-3 baseline = 0.0)
            mix_gain = (1.0 - p_c3) * d_nr + p_c3 * c3_mrr
            out[f"mix_gain_c3_{int(round(p_c3*100))}pct"] = round(float(mix_gain), 5)
        return out

    np_sub = rdf[rdf["dataset"].isin(["enveda_natural_products", "timsbench_plant_standards", "public_natural_products"])]
    return {
        "params": {
            "q_virtual": q_virtual, "w_np_virt": w_np_virt, "w_route": w_route,
            "m_virt": m_virt, "margin_gate": margin_gate,
        },
        "enveda_168": agg(rdf[rdf["dataset"] == "enveda_natural_products"]),
        "timsbench_17": agg(rdf[rdf["dataset"] == "timsbench_plant_standards"]),
        "public_np_200": agg(rdf[rdf["dataset"] == "public_natural_products"]),
        "np_pooled_385": agg(np_sub),
        "gnps_150": agg(rdf[rdf["dataset"] == "gnps_timstof_stress"]),
        "all_535": agg(rdf),
    }


def main() -> None:
    t0 = time.time()
    meta = pq.read_table(DEV_META).to_pandas()
    selected = select_molecules(meta)
    log("Selected dev04 molecules: " + str({k: len(v) for k, v in selected.items()}))

    cfg = combiner.configure(DEFAULT_SET, ["dummy"], score.Q, log=lambda *a: None)
    idx_path = INPUTS / "formula_to_isomer" / "index"

    # Load shared rankers + analogue index ONLY if any dataset needs scoring
    need_score = any(not (BUILD_VNP / f"dev04_scored_{ds}.parquet").is_file() for ds in selected)
    rankers, aidx, st_ana, ref = [], None, None, None
    if need_score:
        log("Loading 3 contrastive rankers (sim67, sim67_timstof, final30B) and AnalogueIndex...")
        rankers = [
            contrastive.Ranker(RANKER_DIR / fn, threads=16, expected_sha256=sha, log=lambda *a: None)
            for fn, sha in zip(cfg.ranker["ranker_files"], cfg.ranker["ranker_sha256s"])
        ]
        ref = Reference(REFERENCE_DIR)
        aidx = A.AnalogueIndex(ref, log=lambda *a: None)
        st_ana = A.Structures()

    virt_packs = {}
    for ds, mids in selected.items():
        virt_packs[ds] = build_and_score_dataset(ds, mids, cfg, rankers, aidx, st_ana, ref, idx_path)

    del rankers, aidx, st_ana, ref
    log("Loading precomputed known Wave 3 W1_t2 + FLARE packs...")
    known_packs = build_known_packs(selected, cfg)

    # Calibration sweep on strictly dev folds 0-4
    log("Running Class-3 prior & gating calibration sweep on dev folds 0-4...")
    sweep = []
    # 1. Core q_virtual sweep (with w_np_virt=0.5654, w_route=0.5, m_virt=25, margin_gate=None)
    for qv in (0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.20, 0.30):
        sweep.append(evaluate_config(known_packs, virt_packs, selected, cfg, q_virtual=qv, w_np_virt=0.5654, w_route=0.5, m_virt=25, margin_gate=None))

    # 2. Spread weights (w_np_virt, w_route) ablation at q_virtual in (0.04, 0.08, 0.12)
    for qv in (0.04, 0.08, 0.12):
        for wnp in (0.0, 0.5654, 1.5, 2.47):
            for wr in (0.0, 0.5, 1.0, 1.5):
                if wnp == 0.5654 and wr == 0.5:
                    continue
                sweep.append(evaluate_config(known_packs, virt_packs, selected, cfg, q_virtual=qv, w_np_virt=wnp, w_route=wr, m_virt=25, margin_gate=None))

    # 3. Shortlist cap M_virt & margin_gate ablation around best prior region
    for qv in (0.04, 0.08, 0.12):
        for mv in (10, 15, 20, 25):
            for mg in (4.0, 6.0, 8.0, None):
                if mv == 25 and mg is None:
                    continue
                sweep.append(evaluate_config(known_packs, virt_packs, selected, cfg, q_virtual=qv, w_np_virt=0.5654, w_route=1.0, m_virt=mv, margin_gate=mg))

    # Print summary table of key configs
    print("\n=== STEP 2 DEV04 CALIBRATION: q_virtual SWEEP (w_np=0.5654, w_route=0.5, M=25, gate=None) ===")
    print(f"{'q_virt':>7s} | {'NP385 C3 MRR':>12s} {'Top1':>6s} {'Top5':>6s} {'Top25':>6s} | {'NP385 NormΔ':>11s} {'EnvΔ':>8s} {'GNPSΔ':>8s} | {'Mix10%':>8s} {'Mix20%':>8s} {'Mix33%':>8s}")
    for rec in sweep[:10]:
        p = rec["params"]
        np_d, ev_d, gn_d = rec["np_pooled_385"], rec["enveda_168"], rec["gnps_150"]
        print(f"{p['q_virtual']:7.3f} | {np_d['c3_mrr_nr']:12.5f} {np_d['c3_top1_nr']:6.3f} {np_d['c3_top5_nr']:6.3f} {np_d['c3_top25_nr']:6.3f} | "
              f"{np_d['norm_delta_nr']:+11.5f} {ev_d['norm_delta_nr']:+8.5f} {gn_d['norm_delta_nr']:+8.5f} | "
              f"{np_d['mix_gain_c3_10pct']:+8.5f} {np_d['mix_gain_c3_20pct']:+8.5f} {np_d['mix_gain_c3_33pct']:+8.5f}")

    # Filter safe configs: NP385 norm_delta_nr >= -0.001 AND Enveda norm_delta_nr >= -0.002 AND GNPS norm_delta_nr >= -0.001
    safe = [
        r for r in sweep
        if r["np_pooled_385"]["norm_delta_nr"] >= -0.0010
        and r["enveda_168"]["norm_delta_nr"] >= -0.0025
        and r["gnps_150"]["norm_delta_nr"] >= -0.0010
    ]
    safe.sort(key=lambda r: -r["np_pooled_385"]["mix_gain_c3_20pct"])
    print(f"\n=== TOP 15 SAFE CONFIGS (NP385 NormΔ >= -0.001, GNPS NormΔ >= -0.001; {len(safe)}/{len(sweep)} safe) ===")
    for r in safe[:15]:
        p = r["params"]
        np_d, ev_d, gn_d = r["np_pooled_385"], r["enveda_168"], r["gnps_150"]
        print(f"qv={p['q_virtual']:.3f} wnp={p['w_np_virt']:.2f} wr={p['w_route']:.1f} M={p['m_virt']:2d} gate={str(p['margin_gate']):>4s} | "
              f"NP385 C3={np_d['c3_mrr_nr']:.4f} (Env={ev_d['c3_mrr_nr']:.4f}, Top1={np_d['c3_top1_nr']:.3f}, Top5={np_d['c3_top5_nr']:.3f}) | "
              f"NormΔ NP={np_d['norm_delta_nr']:+.5f} Env={ev_d['norm_delta_nr']:+.5f} GNPS={gn_d['norm_delta_nr']:+.5f} | "
              f"Mix20%={np_d['mix_gain_c3_20pct']:+.5f} vsl_norm={np_d['mean_vsl_norm']:.1f}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"selected_counts": {k: len(v) for k, v in selected.items()}, "sweep": sweep, "top_safe": safe[:20]}, indent=2) + "\n")
    log(f"Wrote {OUT_JSON} in {time.time()-t0:.1f}s total")


if __name__ == "__main__":
    main()
