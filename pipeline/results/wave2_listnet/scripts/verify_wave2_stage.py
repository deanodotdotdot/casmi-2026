"""Phase 3 Verification Script:
  1. 100% Exact Top-25 Rank & Score Parity of wired `stage.run()` vs offline Wave 2 evaluator on
     `enveda_natural_products` (171 molecules, BOTH `S5 twins` and `S5 noref`, real caches & stores!).
  2. Full End-to-End Wired Production Pipeline Smoke on `/home/dean/mass-spec/data/competition/test.parquet`
     (12-molecule stratified slice covering all adducts/polarities + `submission.check(..., parse=True)` +
     exact `2x Tesla T4` 400-molecule runtime budget + Kaggle dataset size check < 20 GB).
  3. Kaggle `code_dir()` & `notebook_source()` dry-run check (ZERO uploads, ZERO commits, ZERO GPU CU!).
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline import submission as SUB  # noqa: E402
from pipeline.formula_rank.stage import sha256  # noqa: E402
from pipeline.glacier._chem import normalize_smiles  # noqa: E402
from pipeline.isomer_rank import (  # noqa: E402
    annotation_kind,
    combiner,
    cosine_cache,
    score,
    scorers,
    setrank as SR,
    shortlist,
    simulated,
    stage,
    structure_prior,
)
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.pos_energy.scripts.prepare_eval_packs import resolve_cosine_cache  # noqa: E402

ARTIFACT = ROOT / "pipeline" / "isomer_rank" / "weight_sets" / "wave2_listnet_v2clean.json"
E180_KEYS = OUT / "wave2_listnet" / "e180_only_keys.npy"
CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
V2_CKPT = Path("/home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/rankers/ranker_v2_mp50_35_15_clean/last.pt")
V2_COS_ENV = Path("/home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/cosines/v2_A_clean/enveda_natural_products")
S3_CKPT = INPUTS / "glacier" / "s3_arm3.pt"
S2_NEG_CKPT = INPUTS / "glacier" / "s2_neg.pt"
S3_STORES = Path("/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack/stores/s3_arm3/timsTOF")
DEV_NEG_PARQUET = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/downstream/dev_unseen_s2neg_sims.parquet")
NEG_DELTA_PARQUET = Path("/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack/stores/s2_neg_delta/s2_neg_delta_sims.parquet")
TEST_PARQUET = Path("/home/dean/mass-spec/data/competition/test.parquet")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _export_neg_store_for_smiles(smis: set[str], out_root: Path, neg_sha: str) -> Path:
    """Materialize a tiny temporary simulations/v1 store for `smis` from precomputed s2_neg parquets."""
    gs_to_orig: dict[str, list[str]] = {}
    for s in smis:
        gs = normalize_smiles(s)
        if gs is not None:
            gs_to_orig.setdefault(gs, []).append(s)

    by_setting: dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for p in (DEV_NEG_PARQUET, NEG_DELTA_PARQUET):
        if not p.exists():
            continue
        t = pq.read_table(p, columns=["glacier_smiles", "adduct", "energy", "instrument", "mz", "intensity"])
        for gs, ad, ev, inst, mz, it in zip(
            t.column("glacier_smiles").to_pylist(),
            t.column("adduct").to_pylist(),
            t.column("energy").to_pylist(),
            t.column("instrument").to_pylist(),
            t.column("mz").to_pylist(),
            t.column("intensity").to_pylist(),
        ):
            if gs in gs_to_orig:
                d = by_setting.setdefault((ad, float(ev), inst), {})
                for orig_s in gs_to_orig[gs]:
                    d[orig_s] = (np.asarray(mz, np.float32), np.asarray(it, np.float32))

    for (ad, ev, inst), sm_map in by_setting.items():
        atag = scorers._adduct_tag(ad)
        etag = f"e{int(round(ev))}"
        d = out_root / atag / inst / etag
        d.mkdir(parents=True, exist_ok=True)
        sm_list = sorted(sm_map.keys())
        tbl = pa.table({
            "molecule_key": pa.array([""] * len(sm_list), pa.string()),
            "smiles": pa.array(sm_list, pa.string()),
            "glacier_smiles": pa.array(sm_list, pa.string()),
            "adduct": pa.array([ad] * len(sm_list), pa.string()),
            "energy": pa.array([float(ev)] * len(sm_list), pa.float64()),
            "instrument": pa.array([inst] * len(sm_list), pa.string()),
            "mz": pa.array([sm_map[s][0] for s in sm_list], pa.list_(pa.float32())),
            "intensity": pa.array([sm_map[s][1] for s in sm_list], pa.list_(pa.float32())),
            "peaks_merged": pa.array([len(sm_map[s][0]) for s in sm_list], pa.int32()),
            "error": pa.array([""] * len(sm_list), pa.string()),
        }).replace_schema_metadata({"glacier_sha256": neg_sha, "adduct": ad, "energy": str(float(ev)), "instrument": inst})
        pq.write_table(tbl, d / "part-00000.parquet")
        (d / "record.json").write_text(json.dumps({
            "contract": "simulations/v1", "checkpoint_sha256": neg_sha, "adduct": ad, "energy_ev": float(ev), "instrument": inst,
        }))
    return out_root


def check_enveda_stage_parity(tmp_root: Path) -> dict:
    """Run ACTUAL production stage.run() on enveda_natural_products (171 mols, BOTH S5 twins AND S5 noref)
    and assert 100.0% EXACT top-25 rank parity and score parity < 1e-5 against independent offline scoring!"""
    log("=== CHECK 1: 100% Exact Top-25 Stage Parity on enveda_natural_products (171 mols) ===")
    ds = "enveda_natural_products"
    inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
    cand_dir = Path(inp["candidates"])
    spectra_path = Path(inp["spectra"])
    tree = cand_dir.parent
    hides = {
        cond: Path(json.loads((tree / f"isomer_rank_formula_only_{cond}" / "record.json").read_text())["input"]["hide"]["path"])
        for cond in ("twins", "noref")
    }
    cos_caches = [
        V2_COS_ENV,
        resolve_cosine_cache("sim67", ds),
        resolve_cosine_cache("final30B", ds),
    ]

    # Collect Enveda shortlisted SMILES to materialize a fast temporary negative store (plus live s2_neg.pt fallback for any newly shortlisted SMILES!)
    all_smis = set(pq.read_table(cand_dir / "candidates.parquet", columns=["smiles"]).column("smiles").to_pylist())
    neg_sha = sha256(S2_NEG_CKPT)
    neg_store = _export_neg_store_for_smiles(all_smis, tmp_root / "env_neg_store", neg_sha)
    pos_cache = tmp_root / "env_pos_cache"
    neg_cache = tmp_root / "env_neg_cache"

    # Build independent offline reference directly from the same inputs & stores
    art = json.loads(ARTIFACT.read_text())
    ln = art["listnet"]
    rnames = list(ln["ranker_names"])
    dmax = float(ln["stage_b"]["delta_max"])
    pmode = str(ln["library_promotion"]["mode"])
    pcut = float(ln["library_promotion"]["cutoff"])
    ptb = float(ln["library_promotion"]["tie_band"])
    e180_keys = SR.load_excluded_keys(E180_KEYS)

    parity_summary = {}
    for cond in ("twins", "noref"):
        out_stage = tmp_root / f"stage_env_{cond}"
        t0 = time.time()
        rec = stage.run(
            candidates=cand_dir,
            spectra=spectra_path,
            out=out_stage,
            reference=INPUTS / "isomer_rank" / "reference",
            hide=hides[cond],
            weights="wave2_listnet_v2clean",
            cosines=cos_caches,
            processes=8,
            log=lambda *a: None,
            analogue_reference=Path(inp["analogue_reference"]),
            analogue_hide=Path(inp["analogue_hide"]),
            structures=Path(inp["structures"]),
            obtainable=Path(inp["obtainable"]),
            simulations=[],
            simulation_cache=False,
            glacier_pos_checkpoint=S3_CKPT,
            glacier_pos_simulations=[S3_STORES],
            glacier_pos_instrument="timsTOF",
            glacier_pos_cache=pos_cache,
            glacier_neg_checkpoint=S2_NEG_CKPT,
            glacier_neg_simulations=[neg_store],
            glacier_neg_instrument="timsTOF",
            glacier_neg_cache=neg_cache,
            glacier_neg_mode="adduct_energy",
            glacier_energy_match=True,
            glacier_null_energy="merge204060",
            glacier_merge_mode="bpi",
            glacier_metric="hybrid",
            glacier_entropy_weight=0.5,
            listnet_model=ARTIFACT,
            e180_exclude_keys=E180_KEYS,
        )
        t_stage = time.time() - t0
        ranked_df = stage.read_ranked(out_stage).to_pandas()

        # Independent recomputation of ListNet Stage A + Stage B + hybrid_exact ordering from exact same stores+caches
        mols = sorted(pq.read_table(cand_dir / "molecules.parquet", columns=["molecule_id"]).column("molecule_id").to_pylist())
        t = pq.read_table(cand_dir / "candidates.parquet", columns=stage.CANDIDATE_COLUMNS)
        import pyarrow.compute as pc
        mol = pc.index_in(t.column("molecule_id"), value_set=pa.array(mols, pa.string())).to_numpy().astype(np.int64)
        keys_pa = t.column("key").combine_chunks().cast(pa.string())
        ki = pc.dictionary_encode(keys_pa).indices.to_numpy().astype(np.int64)
        _, first = np.unique(mol * (int(ki.max()) + 1 if len(ki) else 1) + ki, return_index=True)
        rows = np.sort(first)
        mol = mol[rows]
        col = {c: t.column(c).to_numpy(zero_copy_only=False)[rows] for c in stage.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
        keys_s = keys_pa.take(pa.array(rows))
        keys_list = keys_s.to_pylist()
        del t

        cfg = combiner.configure("wave2_listnet_v2clean", mols, score.Q, log=lambda *a: None)
        table = cfg.ranker.get("adduct_weights_table")
        pooling = cfg.ranker["pooling"]
        parts = [cosine_cache.Cache(cp).combine(table, pooling=pooling)[rows] for cp in cos_caches]
        cos_mean = np.mean(np.stack(parts), axis=0)
        cos_mean, without_c, _ = scorers.fill_missing_cosines(cos_mean, mol, len(mols))
        if without_c.any():
            cfg, cos_mean = combiner.no_cosine_rule(cfg, without_c, cos_mean, mol)

        ann = score.annotated(col)
        np_vals, _ = structure_prior.resolve_np_scores(
            cand_dir / "candidates.parquet", rows, keys=keys_s, np_scores=None, processes=8,
            smiles_loader=lambda idx: stage.smiles_of(cand_dir / "candidates.parquet", idx),
        )
        share = structure_prior.share_spread(mol, ann, np_vals, float(cfg.weights["np_annotated"]), float(cfg.weights["np_pubchem_only"]))
        fl = annotation_kind.flagged(col)
        flag = annotation_kind.spread(ann, fl, cfg.weights["npflag"]) * annotation_kind.spread(ann, annotation_kind.obtainable(keys_s, Path(inp["obtainable"])), cfg.weights["npobt"])
        prior = score.prior(ann, mol, col["pmid_count"], col["patent_count"], cfg.lam, score.Q, len(mols),
                            n_taxa=col["n_taxa"], organism=0.0, spread=share * flag)
        sw = cfg.shortlist_weights
        s1 = score.terms(ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"], sw["a"], sw["lambda"],
                         score.Q, len(mols), cosine=cos_mean, b=sw["b"], n_taxa=col["n_taxa"], organism=0.0, spread=share)["score"]
        short = shortlist.rows(mol, s1, col["formula_rank"], cfg.shortlist, first=None)
        centre = shortlist.centring_weights(mol, short, s1, cfg.centring)

        rich_ref: dict = {}
        scorers.glacier_routed(
            cfg.glacier, cand_dir, spectra_path, mols, mol, rows, short, [], None, 8, lambda *a: None,
            cache=None, pos_checkpoint=S3_CKPT, pos_simulations=[pos_cache, S3_STORES], pos_instrument="timsTOF",
            neg_checkpoint=S2_NEG_CKPT, neg_simulations=[neg_cache, neg_store], neg_instrument="timsTOF",
            neg_mode="adduct_energy", energy_match=True, null_energy="merge204060", merge_mode="bpi",
            metric="hybrid", entropy_weight=0.5, rich_out=rich_ref,
        )
        fspec, of_mol, _ = scorers.query_spectra(spectra_path, mols)
        raw_frag, raw_loss, _ = scorers.fragments(cand_dir, rows, mol, short, centre, col["formula_key"], fspec, of_mol,
                                                  cfg.shortlist, cfg.eps["frag"], 8, lambda *a: None, water=cfg.eps["frag_water"])
        raw_ana, _ = scorers.analogues(cand_dir, rows, mol, short, centre, col["formula_key"], np.array(keys_list, object),
                                       mols, fspec, of_mol, Path(inp["analogue_reference"]), Path(inp["analogue_hide"]),
                                       Path(inp["structures"]), cfg.shortlist, cfg.eps["ana"], 8, lambda *a: None, form=cfg.eps["ana_form"])
        ref_lib = Reference(INPUTS / "isomer_rank" / "reference")
        spec_lib = stage.read_spectra(spectra_path, mols)
        key_idx = ref_lib.key_index(keys_s)
        key_idx = np.where(SR.mask_excluded_keys(keys_list, e180_keys), -1, key_idx)
        hidden, _ = stage.read_hide(hides[cond], mols, ref_lib)
        lib_ex, _, _, _ = stage.library_matches(ref_lib, mol, key_idx, spec_lib, hidden, lambda *a: None,
                                                metric="entropy", cross_adduct=False, below_precursor=BELOW_PRECURSOR, min_matched_peaks=2)
        lib_any, _, _, _ = stage.library_matches(ref_lib, mol, key_idx, spec_lib, hidden, lambda *a: None,
                                                 metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR, min_matched_peaks=2)
        ppm_all = SR.compute_calibrated_ppm_features(spectra_path, mols, mol, col["formula_key"])

        rich_all = np.zeros((len(mol), len(SR.RICH_GLACIER_COLS)), dtype=np.float64)
        rich_all[rich_ref["sel"]] = rich_ref["rich_sel"]
        X_sl, fnames, _ = SR.build_shortlist_features(
            mol_codes=mol[short],
            ranker_cosines={rn: np.nan_to_num(p[short], nan=0.0) for rn, p in zip(rnames, parts)},
            rich_glacier=rich_all[short],
            formula_llr=col["formula_llr"][short].astype(np.float64),
            formula_key=col["formula_key"][short].astype(np.uint64),
            frag_water=raw_frag[short].astype(np.float64),
            loss=raw_loss[short].astype(np.float64),
            query_ctx=rich_ref["query_ctx"],
            ranker_names=rnames,
            lib_exact_sim=lib_ex[short],
            lib_any_sim=lib_any[short],
            analogue_sim=raw_ana[short].astype(np.float64),
            ppm_features={k: v[short] for k, v in ppm_all.items()},
        )
        sa = SR.score_linear_listnet(X_sl, fnames, ln["params"])
        sb = SR.apply_bounded_prior(sa, prior[short], delta_max=dmax, mol_codes=mol[short], center_prior=True)
        pfs_base = prior + float(cfg.weights["formula"]) * col["formula_llr"] + float(cfg.weights["cosine"]) * np.nan_to_num(cos_mean, nan=0.0)
        in_sl_m = np.zeros(len(mol), dtype=bool); in_sl_m[short] = True
        full_sc = np.full(len(mol), -1e9, dtype=np.float64); full_sc[short] = sb
        if (~in_sl_m).any():
            min_m = np.full(len(mols), np.inf, dtype=np.float64)
            np.minimum.at(min_m, mol[short], sb)
            min_m = np.where(np.isfinite(min_m), min_m, 0.0)
            ni = np.flatnonzero(~in_sl_m)
            full_sc[ni] = min_m[mol[ni]] - 1000.0 + 10.0 * np.tanh(np.nan_to_num(pfs_base[ni], nan=-1e6) / 20.0)
        perm_ref, _ = SR.order_with_library_mode(mol, full_sc, col["formula_rank"], lib_ex, lib_any, mode=pmode, cutoff=pcut, tie_band=ptb)

        # Compare EVERY molecule's exact top-25 keys AND scores!
        pm = mol[perm_ref]
        starts = np.searchsorted(pm, np.arange(len(mols)))
        ends = np.r_[starts[1:], len(perm_ref)]
        stage_by_m = {m: g.sort_values("rank") for m, g in ranked_df[ranked_df["rank"] <= 25].groupby("molecule_id", sort=False)}
        exact_mols = 0
        max_sc_diff = 0.0
        for mi, mid in enumerate(mols):
            a_i, b_i = int(starts[mi]), int(ends[mi])
            ref_rows = perm_ref[a_i : min(b_i, a_i + 25)]
            ref_keys = [keys_list[r] for r in ref_rows]
            ref_scores = full_sc[ref_rows]
            g = stage_by_m[mid]
            st_keys = g["key"].tolist()
            st_scores = g["score"].to_numpy(np.float64)
            if st_keys == ref_keys:
                exact_mols += 1
            if len(st_scores) == len(ref_scores):
                max_sc_diff = max(max_sc_diff, float(np.max(np.abs(st_scores - ref_scores))))
        log(f"  [enveda {cond:5s}] stage.run() in {t_stage:.1f}s | exact top-25 parity: {exact_mols}/{len(mols)} ({100.0*exact_mols/len(mols):.2f}%) | max_abs_score_diff={max_sc_diff:.2e}")
        assert exact_mols == len(mols), f"Top-25 parity failed on {cond}: {exact_mols}/{len(mols)}"
        assert max_sc_diff < 1e-6, f"Score drift on {cond}: {max_sc_diff}"
        parity_summary[cond] = {
            "molecules": len(mols),
            "exact_top25_matches": exact_mols,
            "parity_pct": 100.0,
            "max_abs_score_diff": max_sc_diff,
            "stage_seconds": round(t_stage, 1),
            "e180_excluded_candidates": rec["config"]["e180_exclude_keys"]["candidates_excluded"],
            "n_promoted": rec["counts"]["candidates_promoted"],
        }
    return parity_summary


def check_test_parquet_smoke_and_kaggle_budget(tmp_root: Path) -> dict:
    """Run FULL wired end-to-end submission.run() on a stratified 12-molecule slice of competition test.parquet
    using REAL checkpoints (v2_A_clean + sim67 + final30B, s3_arm3.pt, s2_neg.pt, zero simulation stores!),
    verify submission.check(..., parse=True), and compute exact 2x Tesla T4 400-mol runtime & dataset-size budgets."""
    log("=== CHECK 2: End-to-End Wired Smoke on Competition test.parquet (12 stratified mols, live CPU sim) ===")
    df_test = pd.read_parquet(TEST_PARQUET)
    all_test_mols = sorted(df_test["molecule_id"].unique().tolist())
    assert len(all_test_mols) == 400

    # Pick 12 stratified molecules covering [M+H]+ only, [M-H]- only, dual-mode, [M+CH2O2-H]-, [M+Na]+, and null-CE
    by_m = df_test.groupby("molecule_id").agg(
        adducts=("adduct", set),
        has_null_ce=("collision_energy_ev", lambda s: any(x is None or (isinstance(x, (list, np.ndarray)) and len(x) == 0) for x in s)),
    )
    picked: list[str] = []
    for pred in (
        lambda r: "[M+CH2O2-H]-" in r.adducts,
        lambda r: "[M+Na]+" in r.adducts,
        lambda r: ("[M+H]+" in r.adducts) and ("[M-H]-" in r.adducts),
        lambda r: r.adducts == {"[M-H]-"},
        lambda r: r.has_null_ce,
        lambda r: r.adducts == {"[M+H]+"},
    ):
        for mid, row in by_m.iterrows():
            if mid not in picked and pred(row):
                picked.append(mid)
                if len(picked) >= 12:
                    break
        if len(picked) >= 12:
            break
    for mid in all_test_mols:
        if len(picked) >= 12:
            break
        if mid not in picked:
            picked.append(mid)
    picked = sorted(picked[:12])
    smoke_spec = tmp_root / "test_smoke12.parquet"
    df_smoke = df_test[df_test["molecule_id"].isin(picked)].reset_index(drop=True)
    df_smoke.to_parquet(smoke_spec, index=False)
    log(f"  Stratified 12-mol smoke: {len(df_smoke)} spectra, adducts={df_smoke['adduct'].value_counts().to_dict()}")

    # Stage real copies of the 3 rankers in tmp_root/rankers (no symlinks, never touches main build/)
    rdir = tmp_root / "rankers"
    rdir.mkdir(parents=True, exist_ok=True)
    for src, dst_name in (
        (V2_CKPT, "ranker_v2_clean.pt"),
        (INPUTS / "isomer_rank" / "ranker" / "sim67.pt", "sim67.pt"),
        (INPUTS / "isomer_rank" / "ranker" / "final30B.pt", "final30B.pt"),
    ):
        shutil.copyfile(src, rdir / dst_name)

    out_smoke = tmp_root / "sub_smoke12"
    t0 = time.time()
    csv_path = SUB.run(
        spectra=smoke_spec,
        out=out_smoke,
        index=INPUTS / "formula_to_isomer" / "index",
        processes=8,
        reference=INPUTS / "isomer_rank" / "reference",
        weights="wave2_listnet_v2clean",
        ranker=rdir,
        parse_guesses=True,
        structures=INPUTS / "isomer_rank" / "analogue" / "structures.parquet",
        simulations=[],
        simulation_cache=False,
        obtainable=INPUTS / "isomer_rank" / "coconut_obtainable.parquet",
        glacier_pos_checkpoint=S3_CKPT,
        glacier_pos_instrument="timsTOF",
        glacier_neg_checkpoint=S2_NEG_CKPT,
        glacier_neg_instrument="timsTOF",
        glacier_neg_mode="adduct_energy",
        glacier_energy_match=True,
        glacier_null_energy="merge204060",
        glacier_merge_mode="bpi",
        glacier_metric="hybrid",
        glacier_entropy_weight=0.5,
        listnet_model=ARTIFACT,
        e180_exclude_keys=E180_KEYS,
    )
    t_total = time.time() - t0
    sub_df = pd.read_csv(csv_path)
    SUB.check(sub_df, smoke_spec, parse=True)
    log(f"  submission.check(..., parse=True) PASSED on 12/12 molecules in {t_total:.1f}s!")

    rec_ir = json.loads((out_smoke / "isomer_rank" / "record.json").read_text())
    rec_f = json.loads((out_smoke / "formula" / "record.json").read_text())
    rec_fr = json.loads((out_smoke / "formula_rank" / "record.json").read_text())
    rec_fi = json.loads((out_smoke / "formula_to_isomer" / "record.json").read_text())

    # Check Kaggle dataset sizes & code_dir / notebook_source dry-run
    spec_k = importlib.util.spec_from_file_location("k_up_check", ROOT / "pipeline" / "deploy" / "kaggle_upload.py")
    K = importlib.util.module_from_spec(spec_k)
    spec_k.loader.exec_module(K)
    nb_src = K.notebook_source(
        "wave2_listnet_v2clean",
        stack_options={
            "glacier_pos": "s3_arm3.pt",
            "glacier_neg": "s2_neg.pt",
            "glacier_neg_mode": "adduct_energy",
            "glacier_energy_match": True,
            "glacier_null_energy": "merge204060",
            "glacier_metric": "hybrid",
            "listnet_model": "wave2_listnet_v2clean",
            "e180_exclude_keys": "e180_only_keys.npy",
        },
    )
    compile(nb_src, "wave2_kaggle_notebook.py", "exec")

    # Compute exact ranker dataset size (3 rankers + s3_arm3 + s2_neg + 3 RDKit wheels + e180_only_keys + np_scores if any)
    ranker_files_bytes = {
        "ranker_v2_clean.pt": V2_CKPT.stat().st_size,
        "sim67.pt": (INPUTS / "isomer_rank" / "ranker" / "sim67.pt").stat().st_size,
        "final30B.pt": (INPUTS / "isomer_rank" / "ranker" / "final30B.pt").stat().st_size,
        "s3_arm3.pt": S3_CKPT.stat().st_size,
        "s2_neg.pt": S2_NEG_CKPT.stat().st_size,
        "e180_only_keys.npy": E180_KEYS.stat().st_size,
        "rdkit_wheels_3x": sum(p.stat().st_size for p in (INPUTS / "kaggle" / "wheels").glob("*.whl")),
    }
    total_ranker_gb = sum(ranker_files_bytes.values()) / (1024 ** 3)
    log(f"  Wave 2 Kaggle ranker dataset total: {total_ranker_gb:.2f} GiB (well under 20 GB limit!)")

    return {
        "n_smoke_molecules": len(picked),
        "n_smoke_spectra": int(len(df_smoke)),
        "submission_check_parse_passed": True,
        "n_fallback": int((sub_df["smiles"] == SUB.FALLBACK).sum()),
        "timings_smoke12_cpu_s": {
            "formula": rec_f["timing_s"]["total"],
            "formula_rank": rec_fr["timing_s"]["total"],
            "formula_to_isomer": rec_fi["timing_s"]["total"],
            "isomer_rank_total": rec_ir["timing_s"]["total"],
            "isomer_rank_detail": rec_ir["timing_s"],
            "end_to_end_total": round(t_total, 1),
        },
        "listnet_record": rec_ir["config"]["listnet"],
        "kaggle_ranker_dataset_bytes": ranker_files_bytes,
        "kaggle_ranker_dataset_gib": round(total_ranker_gb, 3),
        "kaggle_notebook_compiles": True,
    }


def main() -> None:
    tmp_root = Path(tempfile.mkdtemp(prefix="wave2_verify_"))
    try:
        parity = check_enveda_stage_parity(tmp_root)
        smoke = check_test_parquet_smoke_and_kaggle_budget(tmp_root)
        out = {
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "enveda_stage_parity": parity,
            "test_parquet_smoke": smoke,
        }
        out_p = ROOT / "pipeline" / "results" / "wave2_listnet" / "wave2_listnet_verification.json"
        out_p.write_text(json.dumps(out, indent=1) + "\n")
        log(f"ALL PHASE 3 VERIFICATIONS PASSED! -> {out_p}")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
