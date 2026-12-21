"""Phase 2: ONE Locked External Check on CASMI 2022 transfer & CASMI 2017.

STRICT EVALUATION LOCK:
  - Loads ONLY the frozen Phase 1 dev-locked artifact:
    `pipeline/isomer_rank/weight_sets/wave2_listnet_v2clean.json`
  - ZERO refitting, ZERO threshold/weight/hyperparameter tuning on CASMI.
  - Compares head-to-head (paired 95% bootstrap CIs, 10,000 resamples) against:
      1. `S0_baseline_0425` (shipped 21 Nov 2026 default, public board 0.425)
      2. `W1_t2_ae_ts` (Wave 1 Champion, public board 0.461)
      3. `Mega_ens3_v2A_clean_w1_ae_ts` (v2_A_clean + sim67 + final30B on Wave 1 fixed 0.425 weights)
  - Runs 100% on CPU (0 Colab/Modal GPU CU).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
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
from pipeline.isomer_rank import weights as W  # noqa: E402
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.pos_energy.scripts.prepare_eval_packs import resolve_cosine_cache  # noqa: E402

EXTERNAL_DATASETS = ("casmi2022_transfer", "casmi2017")
DEFAULT_SET = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
C_WEIGHT = float(W.COMBINER["ranker-glacier"]["c"])

CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
EXTRA_GLACIER_STORE = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/glacier/cache/MH_35eV")
EXP0_BUILD = Path("/home/dean/mass-spec-exp-pos-energy/build/pos_energy")
W1_S3_STORES = Path("/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack/stores/s3_arm3/timsTOF")
W1_NEG_DELTA = Path("/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack/stores/s2_neg_delta/s2_neg_delta_sims.parquet")
EXP3_NEG_CASMI = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/downstream/casmi_s2neg_sims.parquet")
EXP3_NEG_DEV = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/downstream/dev_unseen_s2neg_sims.parquet")
CKPT_S3_ARM3 = Path("/home/dean/mass-spec/build/glacier/s3_arm3.pt")
V2_CLEAN_COS = Path("/home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/cosines/v2_A_clean")
EXT_BASELINE_DIR = Path("/home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/wave1_stack")
E180_KEYS_PATH = OUT / "wave2_listnet" / "e180_only_keys.npy"
ARTIFACT_PATH = ROOT / "pipeline" / "isomer_rank" / "weight_sets" / "wave2_listnet_v2clean.json"

CUT = 25
BOOT = 10000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _hide_path(ds: str, cond: str) -> Path:
    inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
    tree = Path(inp["candidates"]).parent
    rec = json.loads((tree / f"isomer_rank_formula_only_{cond}" / "record.json").read_text())
    return Path(rec["input"]["hide"]["path"])


def _load_casmi_neg_sims() -> dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]]:
    out: dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]] = {}
    for p in (EXP3_NEG_DEV, EXP3_NEG_CASMI, W1_NEG_DELTA):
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
            out[(gs, ad, float(ev), inst)] = (np.asarray(mz, np.float64), np.asarray(it, np.float64))
    return out


def _build_neg_sims_by_key(
    want_by_key: dict[tuple[str, float, str], set[str]],
    neg_master: dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]],
    gs_map: dict[str, str | None],
) -> tuple[dict[tuple[str, float, str], dict], dict]:
    empty = (np.zeros(0, np.float64), np.zeros(0, np.float64))
    neg_by_key: dict[tuple[str, float, str], dict] = {}
    nhit = nmiss = nunsim = 0
    for (ad, ev, inst), smis in want_by_key.items():
        d_k: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for s in smis:
            gs = gs_map.get(s)
            if gs is None:
                d_k[s] = empty
                nunsim += 1
                continue
            v = neg_master.get((gs, ad, ev, inst))
            if v is not None:
                d_k[s] = v
                nhit += 1
            else:
                v2 = neg_master.get((gs, "[M-H]-", 35.0, inst)) or neg_master.get((gs, "[M-H]-", 35.0, "timsTOF"))
                d_k[s] = v2 if v2 is not None else empty
                nmiss += 1
        neg_by_key[(ad, ev, inst)] = d_k
    stats = {"hits": nhit, "misses": nmiss, "unsimulable": nunsim, "hit_rate": round(nhit / max(nhit + nmiss, 1), 4)}
    return neg_by_key, stats


def _paired_summary(
    rr_base: pd.Series,
    rr_var: pd.Series,
    p_base: pd.Series,
    p_var: pd.Series,
    rng: np.random.Generator,
) -> dict:
    a = rr_base.to_numpy(np.float64)
    b = rr_var.to_numpy(np.float64)
    x = b - a
    if len(x) == 0:
        return {"molecules": 0}
    if np.all(np.abs(x) <= 1e-15):
        ci = [0.0, 0.0]
    else:
        boot = rng.choice(x, (BOOT, len(x))).mean(1)
        ci = [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)]
    return {
        "molecules": int(len(x)),
        "base": round(float(a.mean()), 4),
        "variant": round(float(b.mean()), 4),
        "difference": round(float(x.mean()), 4),
        "interval": ci,
        "better": int((x > 1e-12).sum()),
        "worse": int((x < -1e-12).sum()),
        "first_place_base": int((p_base == 1).sum()),
        "first_place_variant": int((p_var == 1).sum()),
    }


def _build_v2_own_pack(
    ds: str,
    ranker_names: list[str],
    ref: Reference,
    processes: int,
) -> pd.DataFrame:
    """Build exact production top-100 shortlist pack using the locked 3-ranker mean (`v2_a_clean + sim67 + final30b`)."""
    inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
    cand_dir = Path(inp["candidates"])
    spectra_path = Path(inp["spectra"])

    mols_df = pq.read_table(cand_dir / "molecules.parquet", columns=["molecule_id"]).to_pandas()
    molecules = sorted(mols_df.molecule_id.tolist())
    n_mol = len(molecules)

    t = pq.read_table(cand_dir / "candidates.parquet", columns=stage.CANDIDATE_COLUMNS)
    full_mol = pc.index_in(t.column("molecule_id"), value_set=pa.array(molecules, pa.string())).to_numpy().astype(np.int64)
    full_keys = t.column("key").combine_chunks().cast(pa.string())
    full_ki = pc.dictionary_encode(full_keys).indices.to_numpy().astype(np.int64)
    _, first = np.unique(full_mol * (int(full_ki.max()) + 1 if len(full_ki) else 1) + full_ki, return_index=True)
    rows = np.sort(first)
    mol = full_mol[rows]
    col = {c: t.column(c).to_numpy(zero_copy_only=False)[rows] for c in stage.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
    keys = full_keys.take(pa.array(rows))
    del t, full_mol, full_keys, full_ki

    cfg = combiner.configure(DEFAULT_SET, molecules, score.Q, log=lambda *a: None)
    ann = score.annotated(col)
    np_vals, _ = structure_prior.resolve_np_scores(
        cand_dir / "candidates.parquet", rows, keys=keys, np_scores=None, processes=processes,
        smiles_loader=lambda idx: stage.smiles_of(cand_dir / "candidates.parquet", idx),
    )
    share = structure_prior.share_spread(mol, ann, np_vals, float(cfg.weights["np_annotated"]), float(cfg.weights["np_pubchem_only"]))
    del np_vals

    fl = annotation_kind.flagged(col)
    flag = annotation_kind.spread(ann, fl, cfg.weights["npflag"])
    ob = annotation_kind.obtainable(keys, Path(inp["obtainable"]))
    flag = flag * annotation_kind.spread(ann, ob, cfg.weights["npobt"])
    prior = score.prior(ann, mol, col["pmid_count"], col["patent_count"], cfg.lam, score.Q, n_mol,
                        n_taxa=col["n_taxa"], organism=0.0, spread=share * flag)
    has_ref = ref.key_index(keys) >= 0

    table = cfg.ranker.get("adduct_weights_table")
    pooling = cfg.ranker["pooling"]
    cos_by_r = {}
    for rn in ranker_names:
        if rn == "v2_a_clean":
            cp = V2_CLEAN_COS / ds
        elif rn == "final30b":
            cp = resolve_cosine_cache("final30B", ds)
        else:
            cp = resolve_cosine_cache(rn, ds)
        cos_by_r[rn] = cosine_cache.Cache(cp).combine(table, pooling=pooling)[rows]

    raw_cos = np.mean(np.stack([cos_by_r[rn] for rn in ranker_names]), axis=0)
    cos, without_cosine, _ = scorers.fill_missing_cosines(raw_cos, mol, n_mol)
    if without_cosine.any():
        cfg, cos = combiner.no_cosine_rule(cfg, without_cosine, cos, mol)

    sw = cfg.shortlist_weights
    s1 = score.terms(ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"],
                     sw["a"], sw["lambda"], score.Q, n_mol, cosine=cos, b=sw["b"],
                     n_taxa=col["n_taxa"], organism=0.0, spread=share)["score"]
    short = shortlist.rows(mol, s1, col["formula_rank"], cfg.shortlist, first=None)
    centre = shortlist.centring_weights(mol, short, s1, cfg.centring)

    fspec, of_mol, _ = scorers.query_spectra(spectra_path, molecules)
    raw_frag, raw_loss, _ = scorers.fragments(
        cand_dir, rows, mol, short, centre, col["formula_key"], fspec, of_mol,
        cfg.shortlist, cfg.eps["frag"], processes, log=lambda *a: None, water=cfg.eps.get("frag_water", 0),
    )
    raw_ana, _ = scorers.analogues(
        cand_dir, rows, mol, short, centre, col["formula_key"], keys.to_numpy(zero_copy_only=False),
        molecules, fspec, of_mol, Path(inp["analogue_reference"]), Path(inp["analogue_hide"]),
        Path(inp["structures"]), cfg.shortlist, cfg.eps["ana"], processes,
        log=lambda *a: None, form=cfg.eps.get("ana_form"),
    )

    pfs = prior + float(cfg.weights["formula"]) * col["formula_llr"] + float(cfg.weights["cosine"]) * np.nan_to_num(cos, nan=0.0)
    in_short = np.zeros(len(rows), dtype=bool)
    in_short[short] = True
    # Keep shortlist + any ref candidates (and top-50 by pfs)
    perm0, _ = score.order(mol, pfs, col["formula_rank"], None, score.CUTOFF)
    pm0 = mol[perm0]
    st0 = np.searchsorted(pm0, np.arange(n_mol))
    rk0 = np.arange(len(perm0)) - st0[pm0] + 1
    in_top50 = np.zeros(len(rows), dtype=bool)
    in_top50[perm0[rk0 <= 50]] = True
    keep = np.flatnonzero(in_short | has_ref | in_top50)

    kept_orig = rows[keep]
    smis = stage.smiles_of(cand_dir / "candidates.parquet", kept_orig)
    names_arr = np.array(molecules, object)
    out = pd.DataFrame({
        "molecule_id": names_arr[mol[keep]].tolist(),
        "key": keys.take(pa.array(keep)).to_pylist(),
        "smiles": smis.tolist(),
        "formula_key": col["formula_key"][keep].astype(np.uint64),
        "formula_rank": col["formula_rank"][keep].astype(np.int32),
        "formula_llr": col["formula_llr"][keep].astype(np.float64),
        "orig_row": kept_orig.astype(np.int64),
        "in_shortlist": in_short[keep],
        "has_ref": has_ref[keep],
        "prior": prior[keep].astype(np.float64),
        "pfs": pfs[keep].astype(np.float64),
        "raw_frag_water": raw_frag[keep].astype(np.float64),
        "raw_loss": raw_loss[keep].astype(np.float64),
        "raw_ana": raw_ana[keep].astype(np.float64),
    })
    for rn in ranker_names:
        out[f"cos_{rn}"] = np.nan_to_num(cos_by_r[rn][keep].astype(np.float64), nan=0.0)
    return out


def _enrich_t2_cross_pack(ds: str, ranker_names: list[str], processes: int) -> pd.DataFrame:
    """Enrich Wave 1 `t2_cross` pack with exact prior, formula_llr, formula_key, raw_frag_water, raw_loss, raw_ana, and ranker cosines."""
    inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
    cand_dir = Path(inp["candidates"])
    spectra_path = Path(inp["spectra"])
    dfp = pq.read_table(EXP0_BUILD / "packs" / "t2_cross" / f"{ds}.parquet").to_pandas()

    mols = sorted(dfp["molecule_id"].unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol_arr = dfp["molecule_id"].map(mp).to_numpy(np.int64)
    orig_rows = dfp["orig_row"].to_numpy(np.int64)
    cfg = combiner.configure(DEFAULT_SET, mols, score.Q, log=lambda *a: None)

    # Exact prior, formula_llr, formula_key from candidates.parquet
    all_mols = sorted(pq.read_table(cand_dir / "molecules.parquet", columns=["molecule_id"]).column("molecule_id").to_pylist())
    t = pq.read_table(cand_dir / "candidates.parquet", columns=stage.CANDIDATE_COLUMNS)
    fm = pc.index_in(t.column("molecule_id"), value_set=pa.array(all_mols, pa.string())).to_numpy().astype(np.int64)
    fk = t.column("key").combine_chunks().cast(pa.string())
    fki = pc.dictionary_encode(fk).indices.to_numpy().astype(np.int64)
    _, first = np.unique(fm * (int(fki.max()) + 1 if len(fki) else 1) + fki, return_index=True)
    frows = np.sort(first)
    tset = set(mols)
    tcodes = {i for i, m in enumerate(all_mols) if m in tset}
    rows = frows[np.isin(fm[frows], list(tcodes))]
    cmap = {oi: ni for ni, oi in enumerate(sorted(tcodes))}
    ms = np.array([cmap[int(x)] for x in fm[rows]], dtype=np.int64)
    col = {c: t.column(c).to_numpy(zero_copy_only=False)[rows] for c in stage.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
    ks = fk.take(pa.array(rows))
    del t, fm, fk, fki, frows

    ann = score.annotated(col)
    np_vals, _ = structure_prior.resolve_np_scores(
        cand_dir / "candidates.parquet", rows, keys=ks, np_scores=None, processes=processes,
        smiles_loader=lambda idx: stage.smiles_of(cand_dir / "candidates.parquet", idx),
    )
    share = structure_prior.share_spread(ms, ann, np_vals, float(cfg.weights["np_annotated"]), float(cfg.weights["np_pubchem_only"]))
    del np_vals
    fl = annotation_kind.flagged(col)
    flag = annotation_kind.spread(ann, fl, cfg.weights["npflag"])
    ob = annotation_kind.obtainable(ks, Path(inp["obtainable"]))
    flag = flag * annotation_kind.spread(ann, ob, cfg.weights["npobt"])
    pr_all = score.prior(ann, ms, col["pmid_count"], col["patent_count"], cfg.lam, score.Q, len(tcodes),
                         n_taxa=col["n_taxa"], organism=0.0, spread=share * flag)
    idx_in = np.searchsorted(rows, orig_rows)
    assert (rows[idx_in] == orig_rows).all()

    dfp["prior"] = pr_all[idx_in].astype(np.float64)
    dfp["formula_llr"] = col["formula_llr"][idx_in].astype(np.float64)
    dfp["formula_key"] = col["formula_key"][idx_in].astype(np.uint64)

    fspec, of_mol, _ = scorers.query_spectra(spectra_path, mols)
    short = np.flatnonzero(dfp["in_shortlist"].to_numpy(bool))
    centre = np.ones(len(short), dtype=np.float64)
    raw_frag, raw_loss, _ = scorers.fragments(
        cand_dir, orig_rows, mol_arr, short, centre, dfp["formula_key"].to_numpy(np.uint64), fspec, of_mol,
        cfg.shortlist, cfg.eps["frag"], processes, log=lambda *a: None, water=cfg.eps["frag_water"],
    )
    f_w, l_w, an_w = float(cfg.weights["frag"]), float(cfg.weights["loss"]), float(cfg.weights["ana"])
    frag_err = float(np.max(np.abs((f_w * raw_frag + l_w * raw_loss) - dfp["frag"].to_numpy(np.float64))))
    assert frag_err < 1e-9, f"[{ds}] frag reconstruction drift {frag_err}"
    dfp["raw_frag_water"] = raw_frag.astype(np.float64)
    dfp["raw_loss"] = raw_loss.astype(np.float64)
    dfp["raw_ana"] = dfp["ana"].to_numpy(np.float64) / an_w

    table = cfg.ranker.get("adduct_weights_table")
    pooling = cfg.ranker["pooling"]
    for rn in sorted(set(ranker_names) | {"sim67", "sim67_timstof", "final30b"}):
        if rn == "v2_a_clean":
            cp = V2_CLEAN_COS / ds
        elif rn == "final30b":
            cp = resolve_cosine_cache("final30B", ds)
        else:
            cp = resolve_cosine_cache(rn, ds)
        dfp[f"cos_{rn}"] = np.nan_to_num(cosine_cache.Cache(cp).combine(table, pooling=pooling)[orig_rows].astype(np.float64), nan=0.0)
    return dfp


def _score_pack_with_locked_artifact(
    ds: str,
    dfp: pd.DataFrame,
    artifact: dict,
    e180_keys: np.ndarray,
    ref: Reference,
    neg_master: dict,
    s3_sha: str,
    rel_sha: str,
    processes: int,
    accepted: dict[str, set[str]],
    pop_index: pd.Index,
) -> tuple[dict[str, tuple[pd.Series, pd.Series]], dict]:
    """Score a CASMI pack using ONLY the locked ListNet artifact (zero tuning!)."""
    ln = artifact["listnet"]
    rnames = list(ln["ranker_names"])
    dmax = float("inf") if ln["stage_b"]["delta_max"] is None else float(ln["stage_b"]["delta_max"])
    pmode = str(ln["library_promotion"]["mode"])
    pcut = float(ln["library_promotion"]["cutoff"])
    ptb = float(ln["library_promotion"]["tie_band"])
    params = ln["params"]
    fnames_want = list(params["feature_names"])

    inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
    spectra_path = Path(inp["spectra"])
    mols = sorted(dfp["molecule_id"].unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol_arr = dfp["molecule_id"].map(mp).to_numpy(np.int64)
    keys = dfp["key"].tolist()
    fr = dfp["formula_rank"].to_numpy(np.int64)
    is_ans = np.array([k in accepted.get(m, ()) for m, k in zip(dfp["molecule_id"].tolist(), keys)], dtype=bool)

    # 1. Rich GLACIER metrics (exact Wave 1 routing: s3_arm3 pos energy-matched merge204060 + s2_neg adduct_energy timsTOF)
    spectra_routed, _ = simulated.query_spectra_routed(
        spectra_path, mols, null_policy="merge204060", merge_mode="bpi",
        energy_match=True, neg_mode="adduct_energy", neg_instrument="timsTOF",
    )
    in_sl = dfp["in_shortlist"].to_numpy(bool)
    has_sp = np.zeros(len(mols), dtype=bool)
    has_sp[list(spectra_routed)] = True
    sel = np.flatnonzero(in_sl & has_sp[mol_arr])
    sm_sel = dfp["smiles"].to_numpy(object)[sel]

    need_pos_es: set[float] = set()
    pos_smis: set[str] = set()
    want_neg: dict[tuple[str, float, str], set[str]] = {}
    neg_smis: set[str] = set()
    for m_code, s_val in zip(mol_arr[sel].tolist(), sm_sel.tolist()):
        for entry in spectra_routed[m_code]:
            if entry[4] == "H":
                pos_smis.add(s_val)
                for ev, _ in entry[5]:
                    need_pos_es.add(float(ev))
            else:
                neg_smis.add(s_val)
                for ev, _ in entry[5]:
                    want_neg.setdefault((entry[6], float(ev), entry[7]), set()).add(s_val)

    # Release fallback ONLY for newly shortlisted SMILES absent from s3_arm3 (matching eval_ranker_v2.py)
    raw_rel = [Path(d) for d in inp["simulations"]] + [EXTRA_GLACIER_STORE, EXP0_BUILD / "release_glacier_cache" / "MH_35eV"]
    rel_dirs = [d for d in dict.fromkeys(raw_rel) if d.is_dir()]
    rel_sims = simulated.store_lookup(rel_dirs, pos_smis, glacier_sha256=rel_sha, adduct="[M+H]+", energy=35.0, instrument="QTOF")
    empty_sim = (np.zeros(0, np.float64), np.zeros(0, np.float64))

    pos_sims: dict[float, dict] = {}
    pos_hit_stats = {}
    for ev in sorted(need_pos_es):
        etag = f"e{int(round(ev))}"
        got = simulated.store_lookup([W1_S3_STORES / etag], pos_smis, glacier_sha256=s3_sha, adduct="[M+H]+", energy=ev, instrument="timsTOF")
        miss = pos_smis - set(got)
        pos_hit_stats[etag] = {"hits": len(got), "misses": len(miss), "hit_rate": round(len(got) / max(len(pos_smis), 1), 4)}
        for s in miss:
            got[s] = rel_sims.get(s, empty_sim)
        pos_sims[ev] = got

    gs_map = {s: normalize_smiles(s) for s in neg_smis}
    neg_by_key, neg_hit_stats = _build_neg_sims_by_key(want_neg, neg_master, gs_map)

    rich_sel = SR.routed_rich_metrics(
        mol_arr[sel], sm_sel, spectra_routed, pos_sims, {},
        processes=processes, neg_sims_by_key=neg_by_key, entropy_weight=0.5,
    )
    rich_all = np.zeros((len(dfp), len(SR.RICH_GLACIER_COLS)), dtype=np.float64)
    rich_all[sel] = rich_sel

    # 2. Library similarities (S5 fragment_max + entropy, exact & cross-adduct, twins & noref, raw & e180-clean)
    spec_lib = stage.read_spectra(spectra_path, mols)
    key_index = ref.key_index(keys)
    is_e180 = SR.mask_excluded_keys(keys, e180_keys)
    libs = {}
    for cond in ("twins", "noref"):
        hidden, _ = stage.read_hide(_hide_path(ds, cond), mols, ref)
        lib_ex, _, _, _ = stage.library_matches(
            ref, mol_arr, key_index, spec_lib, hidden, log=lambda *a: None,
            metric="entropy", cross_adduct=False, below_precursor=BELOW_PRECURSOR, min_matched_peaks=2,
        )
        lib_any, _, _, _ = stage.library_matches(
            ref, mol_arr, key_index, spec_lib, hidden, log=lambda *a: None,
            metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR, min_matched_peaks=2,
        )
        libs[f"{cond}_exact_raw"] = lib_ex
        libs[f"{cond}_any_raw"] = lib_any
        ex_e = lib_ex.copy(); ex_e[is_e180] = np.nan
        an_e = lib_any.copy(); an_e[is_e180] = np.nan
        libs[f"{cond}_exact_e180"] = ex_e
        libs[f"{cond}_any_e180"] = an_e

    # 3. Calibrated MS1 precursor ppm features (Orbitrap / QTOF -> 0.0 center automatically)
    inst_ov = "Orbitrap" if ds == "casmi2022_transfer" else ("QTOF" if ds == "casmi2017" else None)
    ppm_all = SR.compute_calibrated_ppm_features(
        spectra_path, mols, mol_arr, dfp["formula_key"].to_numpy(np.uint64),
        dataset_instrument_override=inst_ov,
    )

    # 4. Query context per molecule (aligned to `mols`)
    qctx_mols = SR.extract_query_context_per_molecule(spectra_routed, len(mols))

    # 5. Build shortlist features & score via pure-NumPy locked L=0 ListNet + Stage B delta_max=8
    sl_idx = np.flatnonzero(in_sl)
    sl_mol = mol_arr[sl_idx]
    rcos_sl = {rn: dfp[f"cos_{rn}"].to_numpy(np.float64)[sl_idx] for rn in rnames}
    rich_sl = rich_all[sl_idx]
    fllr_sl = dfp["formula_llr"].to_numpy(np.float64)[sl_idx]
    fkey_sl = dfp["formula_key"].to_numpy(np.uint64)[sl_idx]
    frag_sl = dfp["raw_frag_water"].to_numpy(np.float64)[sl_idx]
    loss_sl = dfp["raw_loss"].to_numpy(np.float64)[sl_idx]
    ana_sl = dfp["raw_ana"].to_numpy(np.float64)[sl_idx]
    ppm_sl = {k: v[sl_idx] for k, v in ppm_all.items()} if ln["include_ppm"] else None
    prior_sl = dfp["prior"].to_numpy(np.float64)[sl_idx]
    pfs_all = dfp["pfs"].to_numpy(np.float64)

    def _embed_and_eval(
        lib_ex_all: np.ndarray | None,
        lib_any_all: np.ndarray | None,
        promo_mode: str,
        cut_v: float,
        tb_v: float,
    ) -> tuple[pd.Series, pd.Series]:
        if ln["include_library"]:
            lex_s = np.zeros(len(sl_idx), dtype=np.float64) if lib_ex_all is None else lib_ex_all[sl_idx]
            lany_s = np.zeros(len(sl_idx), dtype=np.float64) if lib_any_all is None else lib_any_all[sl_idx]
        else:
            lex_s = lany_s = None
        X_sl, fnames, _ = SR.build_shortlist_features(
            mol_codes=sl_mol,
            ranker_cosines=rcos_sl,
            rich_glacier=rich_sl,
            formula_llr=fllr_sl,
            formula_key=fkey_sl,
            frag_water=frag_sl,
            loss=loss_sl,
            query_ctx=qctx_mols,
            ranker_names=rnames,
            lib_exact_sim=lex_s,
            lib_any_sim=lany_s,
            analogue_sim=ana_sl if ln["include_analogue"] else None,
            ppm_features=ppm_sl,
        )
        assert fnames == fnames_want, f"Feature schema mismatch: {fnames[:5]} vs {fnames_want[:5]}"
        sa = SR.score_linear_listnet(X_sl, fnames, params)
        sb = SR.apply_bounded_prior(sa, prior_sl, delta_max=dmax, mol_codes=sl_mol, center_prior=bool(ln["stage_b"]["center_prior"]))

        # Embed shortlist scores strictly above non-shortlist rows
        full_sc = np.full(len(dfp), -1e9, dtype=np.float64)
        full_sc[sl_idx] = sb
        if (~in_sl).any():
            min_by_m = np.full(len(mols), np.inf, dtype=np.float64)
            np.minimum.at(min_by_m, sl_mol, sb)
            min_by_m = np.where(np.isfinite(min_by_m), min_by_m, 0.0)
            non_i = np.flatnonzero(~in_sl)
            fb_sc = 10.0 * np.tanh(np.nan_to_num(pfs_all[non_i], nan=-1e6) / 20.0)
            full_sc[non_i] = min_by_m[mol_arr[non_i]] - 1000.0 + fb_sc

        if lib_ex_all is None or promo_mode == "continuous":
            perm, _ = score.order(mol_arr, full_sc, fr, None, score.CUTOFF)
        else:
            perm, _ = SR.order_with_library_mode(
                mol_arr, full_sc, fr, lib_ex_all, lib_any_all,
                mode=promo_mode, cutoff=cut_v, tie_band=tb_v,
            )
        pm = mol_arr[perm]
        starts = np.searchsorted(pm, np.arange(len(mols)))
        ends = np.r_[starts[1:], len(perm)]
        place = {}
        for mi, mid in enumerate(mols):
            a_i, b_i = int(starts[mi]), int(ends[mi])
            p_v = np.nan
            for k_i, r_i in enumerate(perm[a_i : min(b_i, a_i + CUT)]):
                if is_ans[r_i]:
                    p_v = float(k_i + 1)
                    break
            place[mid] = p_v
        p_s = pd.Series(place).reindex(pop_index)
        rr_s = (1.0 / p_s.where(p_s <= CUT)).fillna(0.0)
        return p_s, rr_s

    out_eval: dict[str, tuple[pd.Series, pd.Series]] = {}
    out_eval["nolib"] = _embed_and_eval(None, None, "continuous", 1.0, 0.0)
    out_eval["twins_e180"] = _embed_and_eval(libs["twins_exact_e180"], libs["twins_any_e180"], pmode, pcut, ptb)
    out_eval["noref_e180"] = _embed_and_eval(libs["noref_exact_e180"], libs["noref_any_e180"], pmode, pcut, ptb)
    out_eval["twins_raw"] = _embed_and_eval(libs["twins_exact_raw"], libs["twins_any_raw"], pmode, pcut, ptb)
    out_eval["noref_raw"] = _embed_and_eval(libs["noref_exact_raw"], libs["noref_any_raw"], pmode, pcut, ptb)

    # Also recompute exact W1_t2_ae_ts on t2_cross (when present) to verify 4-decimal parity!
    parity = None
    if "frag" in dfp.columns and "ana" in dfp.columns:
        hyb_col_i = SR.RICH_GLACIER_COLS.index("glacier_hybrid")
        g_term = np.zeros(len(dfp), dtype=np.float64)
        g_term[sel] = C_WEIGHT * rich_all[sel, hyb_col_i]
        s_w1 = ((pfs_all + g_term) + dfp["frag"].to_numpy(np.float64)) + dfp["ana"].to_numpy(np.float64)
        parity = {}
        for cnd, lib_v in (("nolib", None), ("twins_fmax_ent", libs["twins_any_raw"]), ("noref_fmax_ent", libs["noref_any_raw"])):
            perm_w, _ = score.order(mol_arr, s_w1, fr, lib_v, score.CUTOFF)
            pm = mol_arr[perm_w]
            starts = np.searchsorted(pm, np.arange(len(mols)))
            ends = np.r_[starts[1:], len(perm_w)]
            pl = {}
            for mi, mid in enumerate(mols):
                a_i, b_i = int(starts[mi]), int(ends[mi])
                pv = np.nan
                for k_i, r_i in enumerate(perm_w[a_i : min(b_i, a_i + CUT)]):
                    if is_ans[r_i]:
                        pv = float(k_i + 1)
                        break
                pl[mid] = pv
            ps = pd.Series(pl).reindex(pop_index)
            parity[cnd] = (ps, (1.0 / ps.where(ps <= CUT)).fillna(0.0))

    meta_info = {
        "n_rows": int(len(dfp)),
        "n_shortlist_rows": int(in_sl.sum()),
        "e180_zeroed_twins_rows": int((is_e180 & np.isfinite(libs["twins_any_raw"])).sum()),
        "e180_zeroed_noref_rows": int((is_e180 & np.isfinite(libs["noref_any_raw"])).sum()),
        "pos_s3_arm3_hits": pos_hit_stats,
        "neg_s2_neg_hits": neg_hit_stats,
        "w1_parity": parity,
    }
    return out_eval, meta_info


def _external_slices(ds: str, base_df: pd.DataFrame) -> dict[str, pd.Index]:
    m = base_df
    slices: dict[str, pd.Index] = {"all": m.index}
    unseen = ~m["trained_on"].astype(bool)
    slices["unseen_all"] = m.index[unseen]
    if ds == "casmi2022_transfer":
        key172 = unseen & m["reachable"].astype(bool) & m["no_reference_left"].astype(bool) & (~m["pubchem_only"].astype(bool))
        pub201 = unseen & m["reachable"].astype(bool) & m["no_reference_left"].astype(bool) & m["pubchem_only"].astype(bool)
        slices["key172"] = m.index[key172]
        slices["pubchem_201"] = m.index[pub201]
        for pol in ("pos_only", "neg_only", "both"):
            idx = m.index[m["polarity"] == pol]
            if len(idx):
                slices[f"all_{pol}"] = idx
            idx_k = m.index[key172 & (m["polarity"] == pol)]
            if len(idx_k):
                slices[f"key172_{pol}"] = idx_k
    else:
        for pol in ("pos_only", "both", "neg_only"):
            idx = m.index[m["polarity"] == pol]
            if len(idx):
                slices[f"all_{pol}"] = idx
            idx_u = m.index[unseen & (m["polarity"] == pol)]
            if len(idx_u):
                slices[f"unseen_{pol}"] = idx_u
    return slices


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--artifact", default=str(ARTIFACT_PATH))
    ap.add_argument("--processes", type=int, default=12)
    ap.add_argument("--out-json", default=str(ROOT / "pipeline" / "results" / "wave2_listnet" / "wave2_listnet_external.json"))
    args = ap.parse_args()

    t0 = time.time()
    art_path = Path(args.artifact)
    artifact = json.loads(art_path.read_text())
    rnames = list(artifact["listnet"]["ranker_names"])
    e180_keys = SR.load_excluded_keys(E180_KEYS_PATH)
    ref = Reference()
    neg_master = _load_casmi_neg_sims()
    s3_sha = sha256(CKPT_S3_ARM3)
    rel_sha = W.COMBINER["ranker-glacier"]["glacier_sha256"]
    rng = np.random.default_rng(0)

    log(f"Loaded LOCKED artifact {art_path} (D={artifact['listnet']['n_params']}, rankers={rnames}, "
        f"d_max={artifact['listnet']['stage_b']['delta_max']}, promo={artifact['listnet']['library_promotion']['mode']}@{artifact['listnet']['library_promotion']['cutoff']})")

    out_report: dict = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "artifact": str(art_path),
        "artifact_sha256": sha256(art_path),
        "listnet_config": {
            k: v for k, v in artifact["listnet"].items() if k != "params"
        },
        "datasets": {},
    }

    for ds in EXTERNAL_DATASETS:
        log(f"=== Evaluating LOCKED artifact ONCE on {ds} ===")
        base_df = pd.read_parquet(EXT_BASELINE_DIR / f"ext_casmi_clean_w1__{ds}.parquet")
        if "case_id" in base_df.columns:
            base_df = base_df.set_index("case_id")
        pop_index = base_df.index
        accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        slices = _external_slices(ds, base_df)

        # 1. Fixed Wave 1 (t2_cross) shortlist
        log(f"  [{ds}] Preparing t2_cross shortlist pack...")
        df_t2 = _enrich_t2_cross_pack(ds, rnames, args.processes)
        res_t2, info_t2 = _score_pack_with_locked_artifact(
            ds, df_t2, artifact, e180_keys, ref, neg_master, s3_sha, rel_sha, args.processes, accepted, pop_index,
        )
        # Assert exact W1_t2_ae_ts parity vs reference parquet!
        for cnd in ("nolib", "twins_fmax_ent", "noref_fmax_ent"):
            rec_rr = info_t2["w1_parity"][cnd][1]
            ref_rr = base_df[f"rr_W1_t2_ae_ts_{cnd}"]
            diff = float(np.max(np.abs(rec_rr.to_numpy() - ref_rr.to_numpy())))
            log(f"  [{ds}] W1_t2_ae_ts parity check ({cnd}): max_abs_rr_diff={diff:.2e} (mean={rec_rr.mean():.4f} vs {ref_rr.mean():.4f})")
            assert diff < 1e-6, f"[{ds}] W1 parity mismatch on {cnd}: {diff}"

        # 2. Production v2_A_clean own 3-ranker shortlist
        log(f"  [{ds}] Preparing production v2_A_clean own 3-ranker shortlist pack...")
        df_own = _build_v2_own_pack(ds, rnames, ref, args.processes)
        res_own, info_own = _score_pack_with_locked_artifact(
            ds, df_own, artifact, e180_keys, ref, neg_master, s3_sha, rel_sha, args.processes, accepted, pop_index,
        )
        log(f"  [{ds}] own-shortlist store hits: pos_s3_arm3={info_own['pos_s3_arm3_hits']} | neg_s2_neg={info_own['neg_s2_neg_hits']}")

        # Compare both shortlist variants against S0_baseline_0425, W1_t2_ae_ts, Mega_ens3_v2A_clean_w1_ae_ts
        ds_out: dict = {
            "slice_counts": {k: int(len(v)) for k, v in slices.items()},
            "store_coverage": {
                "t2_cross_shortlist": {k: v for k, v in info_t2.items() if k != "w1_parity"},
                "v2_own_shortlist": {k: v for k, v in info_own.items() if k != "w1_parity"},
            },
            "comparisons": {},
        }

        baseline_map = {
            "nolib": [
                ("vs_S0_0425", "S0_baseline_0425_nolib"),
                ("vs_W1_0461", "W1_t2_ae_ts_nolib"),
                ("vs_Mega_v2A_clean_w1", "Mega_ens3_v2A_clean_w1_ae_ts_nolib"),
            ],
            "twins_e180": [
                ("vs_S0_0425_legacy", "S0_baseline_0425_twins_legacy"),
                ("vs_W1_0461_S5", "W1_t2_ae_ts_twins_fmax_ent"),
                ("vs_Mega_v2A_clean_w1_S5", "Mega_ens3_v2A_clean_w1_ae_ts_twins_fmax_ent"),
            ],
            "noref_e180": [
                ("vs_S0_0425_legacy", "S0_baseline_0425_noref_legacy"),
                ("vs_W1_0461_S5", "W1_t2_ae_ts_noref_fmax_ent"),
                ("vs_Mega_v2A_clean_w1_S5", "Mega_ens3_v2A_clean_w1_ae_ts_noref_fmax_ent"),
            ],
            "twins_raw": [
                ("vs_W1_0461_S5", "W1_t2_ae_ts_twins_fmax_ent"),
                ("vs_Mega_v2A_clean_w1_S5", "Mega_ens3_v2A_clean_w1_ae_ts_twins_fmax_ent"),
            ],
            "noref_raw": [
                ("vs_W1_0461_S5", "W1_t2_ae_ts_noref_fmax_ent"),
                ("vs_Mega_v2A_clean_w1_S5", "Mega_ens3_v2A_clean_w1_ae_ts_noref_fmax_ent"),
            ],
        }

        for sl_tag, res_pack in (("v2_own_shortlist", res_own), ("t2_cross_shortlist", res_t2)):
            ds_out["comparisons"][sl_tag] = {}
            for cond_key, blist in baseline_map.items():
                p_v, rr_v = res_pack[cond_key]
                ds_out["comparisons"][sl_tag][cond_key] = {}
                for btag, bcol in blist:
                    p_b = base_df[f"place_{bcol}"]
                    rr_b = base_df[f"rr_{bcol}"]
                    ds_out["comparisons"][sl_tag][cond_key][btag] = {
                        sname: _paired_summary(rr_b.reindex(sidx), rr_v.reindex(sidx), p_b.reindex(sidx), p_v.reindex(sidx), rng)
                        for sname, sidx in slices.items()
                    }
        out_report["datasets"][ds] = ds_out

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_report, indent=1) + "\n")
    log(f"External check complete in {time.time() - t0:.1f}s -> {out_p}")

    # Crisp headline summary table
    print("\n================ PHASE 2 LOCKED EXTERNAL CHECK SUMMARY ================")
    for sl_tag in ("v2_own_shortlist", "t2_cross_shortlist"):
        print(f"\n*** Shortlist: {sl_tag} ***")
        c22 = out_report["datasets"]["casmi2022_transfer"]["comparisons"][sl_tag]
        c17 = out_report["datasets"]["casmi2017"]["comparisons"][sl_tag]
        for cond, b_w1, b_mg, b_s0 in (
            ("nolib", "vs_W1_0461", "vs_Mega_v2A_clean_w1", "vs_S0_0425"),
            ("twins_e180", "vs_W1_0461_S5", "vs_Mega_v2A_clean_w1_S5", "vs_S0_0425_legacy"),
            ("noref_e180", "vs_W1_0461_S5", "vs_Mega_v2A_clean_w1_S5", "vs_S0_0425_legacy"),
        ):
            print(f"  [{cond}]")
            for ds_name, cdict, sl_list in (
                ("CASMI22", c22, ("key172", "pubchem_201", "all", "key172_pos_only", "key172_neg_only")),
                ("CASMI17", c17, ("all", "unseen_all", "all_pos_only", "all_both", "all_neg_only")),
            ):
                for sl_n in sl_list:
                    if sl_n not in cdict[cond][b_w1]:
                        continue
                    r_s0 = cdict[cond][b_s0][sl_n]
                    r_w1 = cdict[cond][b_w1][sl_n]
                    r_mg = cdict[cond][b_mg][sl_n]
                    print(
                        f"    {ds_name} {sl_n:15s} (n={r_w1['molecules']:3d}): "
                        f"Wave2={r_w1['variant']:.4f} | "
                        f"vs S0({r_s0['base']:.4f})={r_s0['difference']:+.4f} {r_s0['interval']} | "
                        f"vs W1({r_w1['base']:.4f})={r_w1['difference']:+.4f} {r_w1['interval']} | "
                        f"vs Mega({r_mg['base']:.4f})={r_mg['difference']:+.4f} {r_mg['interval']}"
                    )


if __name__ == "__main__":
    main()
