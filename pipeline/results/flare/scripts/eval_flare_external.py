"""ONE Locked External Check of FLARE on CASMI 2022 transfer (468) and CASMI 2017 (164).

STRICT EVALUATION DISCIPLINE (AGENTS.md):
  - Uses ONLY the dev-folds-0-4 locked checkpoint (`build/flare/checkpoints/flare_v1/last.pt`) and
    pre-locked variance-preserving blend parameters (w=0.50, scale=1.7380 combined / 1.7828 maxsim,
    renorm=1.111 for t2_ens / 1.099 for ens3_v2A_clean) at fixed shipped 0.425 weights (0% shrinkage).
  - ZERO tuning, ZERO weight sweeping, ZERO refitting on CASMI.
  - Runs 100% on CPU (0 Colab/Modal GPU CU), reusing Wave 1 GLACIER/ranker caches read-only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.flare.scorer import (  # noqa: E402
    blend_shortlist_cosines,
    file_sha256,
    score_shortlist,
)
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
RV2_GLACIER_CACHE = Path("/home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/glacier_cache/MH_35eV")
EXT_BASELINE_DIR = Path("/home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/wave1_stack")
E180_KEYS_PATH = Path("/home/dean/mass-spec-exp-wave2-listnet/build/wave2_listnet/e180_only_keys.npy")
FLARE_CKPT = OUT / "flare" / "checkpoints" / "flare_v1" / "last.pt"

# Pre-locked dev-folds-0-4 parameters (ZERO tuning on CASMI)
LOCKED_VARIANTS = {
    "W1_t2_vp_flare_w50": {
        "base": "t2_ens",
        "shortlist": "t2_cross",
        "weight": 0.50,
        "scale": 1.7380,
        "renorm": 1.1110,
        "mode": "combined",
    },
    "W1_t2_vp_flare_maxsim_w50": {
        "base": "t2_ens",
        "shortlist": "t2_cross",
        "weight": 0.50,
        "scale": 1.7828,
        "renorm": 1.1110,
        "mode": "maxsim",
    },
    "W1_ens3_v2A_clean_vp_flare_w50": {
        "base": "ens3_v2A_clean",
        "shortlist": "v2_own",
        "weight": 0.50,
        "scale": 1.7380,
        "renorm": 1.0990,
        "mode": "combined",
    },
    "W1_ens3_v2A_clean_vp_flare_maxsim_w50": {
        "base": "ens3_v2A_clean",
        "shortlist": "v2_own",
        "weight": 0.50,
        "scale": 1.7828,
        "renorm": 1.0990,
        "mode": "maxsim",
    },
    # Apples-to-apples check of ens3_v2A_clean + FLARE on the fixed t2_cross shortlist (matching eval_dev.py)
    "W1_ens3_v2A_clean_t2sl_vp_flare_w50": {
        "base": "ens3_v2A_clean",
        "shortlist": "t2_cross",
        "weight": 0.50,
        "scale": 1.7380,
        "renorm": 1.0990,
        "mode": "combined",
    },
}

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
) -> dict[str, Any]:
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


def _rank_scores(
    mol_arr: np.ndarray,
    mols: list[str],
    tot_scores: np.ndarray,
    fr: np.ndarray,
    is_ans: np.ndarray,
    pop_index: pd.Index,
    lib_v: np.ndarray | None = None,
    cutoff: float = score.CUTOFF,
) -> tuple[pd.Series, pd.Series]:
    perm, _ = score.order(mol_arr, np.nan_to_num(tot_scores, nan=-1e9), fr, lib_v, cutoff)
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, np.arange(len(mols)))
    ends = np.r_[starts[1:], len(perm)]
    place = {}
    for mi, mid in enumerate(mols):
        a_i, b_i = int(starts[mi]), int(ends[mi])
        pv = np.nan
        for k_i, r_i in enumerate(perm[a_i : min(b_i, a_i + CUT)]):
            if is_ans[r_i]:
                pv = float(k_i + 1)
                break
        place[mid] = pv
    ps = pd.Series(place).reindex(pop_index)
    rr = (1.0 / ps.where(ps <= CUT)).fillna(0.0)
    return ps, rr


def _rank_shortlist_pure_spectral(
    mol_arr: np.ndarray,
    mols: list[str],
    in_sl: np.ndarray,
    raw_scores: np.ndarray,
    is_ans: np.ndarray,
    pop_index: pd.Index,
) -> tuple[pd.Series, pd.Series]:
    sl_idx = np.flatnonzero(in_sl)
    sm = mol_arr[sl_idx]
    sc = np.asarray(raw_scores, dtype=np.float64)[sl_idx]
    ans_sl = is_ans[sl_idx]
    order_m = np.argsort(sm, kind="stable")
    starts = np.searchsorted(sm[order_m], np.arange(len(mols)))
    ends = np.r_[starts[1:], len(order_m)]
    place = {}
    for mi, mid in enumerate(mols):
        rows = order_m[starts[mi] : ends[mi]]
        s = np.where(np.isfinite(sc[rows]), sc[rows], -np.inf)
        ord_r = np.argsort(-s, kind="stable")
        pv = np.nan
        for k_i, j in enumerate(ord_r[:CUT]):
            if ans_sl[rows[j]]:
                pv = float(k_i + 1)
                break
        place[mid] = pv
    ps = pd.Series(place).reindex(pop_index)
    rr = (1.0 / ps.where(ps <= CUT)).fillna(0.0)
    return ps, rr


def _load_t2_cross_pack(ds: str, processes: int) -> pd.DataFrame:
    """Load Wave 1 `t2_cross` pack enriched with exact prior, formula_llr, and ranker cosines."""
    inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
    cand_dir = Path(inp["candidates"])
    dfp = pq.read_table(EXP0_BUILD / "packs" / "t2_cross" / f"{ds}.parquet").to_pandas()

    mols = sorted(dfp["molecule_id"].unique().tolist())
    orig_rows = dfp["orig_row"].to_numpy(np.int64)
    cfg = combiner.configure(DEFAULT_SET, mols, score.Q, log=lambda *a: None)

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

    table = cfg.ranker.get("adduct_weights_table")
    pooling = cfg.ranker["pooling"]
    for rn in ("sim67", "sim67_timstof", "final30b", "v2_a_clean"):
        if rn == "v2_a_clean":
            cp = V2_CLEAN_COS / ds
        elif rn == "final30b":
            cp = resolve_cosine_cache("final30B", ds)
        else:
            cp = resolve_cosine_cache(rn, ds)
        dfp[f"cos_{rn}"] = np.nan_to_num(cosine_cache.Cache(cp).combine(table, pooling=pooling)[orig_rows].astype(np.float64), nan=0.0)
    dfp["t2_ens"] = (dfp["cos_sim67"] + dfp["cos_sim67_timstof"] + dfp["cos_final30b"]) / 3.0
    dfp["ens3_v2A_clean"] = (dfp["cos_v2_a_clean"] + dfp["cos_sim67"] + dfp["cos_final30b"]) / 3.0
    return dfp


def _build_v2_own_pack(ds: str, ref: Reference, processes: int) -> pd.DataFrame:
    """Build exact production `ens3_v2A_clean` top-100 shortlist pack (matching `Mega_ens3_v2A_clean_w1_ae_ts`)."""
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
    rnames = ("v2_a_clean", "sim67", "final30b")
    cos_by_r = {}
    for rn in rnames:
        if rn == "v2_a_clean":
            cp = V2_CLEAN_COS / ds
        elif rn == "final30b":
            cp = resolve_cosine_cache("final30B", ds)
        else:
            cp = resolve_cosine_cache(rn, ds)
        cos_by_r[rn] = cosine_cache.Cache(cp).combine(table, pooling=pooling)[rows]

    raw_cos = np.mean(np.stack([cos_by_r[rn] for rn in rnames]), axis=0)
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
    f_w, l_w, an_w = float(cfg.weights["frag"]), float(cfg.weights["loss"]), float(cfg.weights["ana"])
    frag_term = f_w * raw_frag + l_w * raw_loss
    ana_term = an_w * raw_ana
    pfs = prior + float(cfg.weights["formula"]) * col["formula_llr"] + float(cfg.weights["cosine"]) * np.nan_to_num(cos, nan=0.0)

    in_short = np.zeros(len(rows), dtype=bool)
    in_short[short] = True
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
    return pd.DataFrame({
        "molecule_id": names_arr[mol[keep]].tolist(),
        "key": keys.take(pa.array(keep)).to_pylist(),
        "smiles": smis.tolist(),
        "formula_rank": col["formula_rank"][keep].astype(np.int32),
        "formula_llr": col["formula_llr"][keep].astype(np.float64),
        "orig_row": kept_orig.astype(np.int64),
        "in_shortlist": in_short[keep],
        "has_ref": has_ref[keep],
        "prior": prior[keep].astype(np.float64),
        "pfs": pfs[keep].astype(np.float64),
        "frag": frag_term[keep].astype(np.float64),
        "ana": ana_term[keep].astype(np.float64),
        "ens3_v2A_clean": np.nan_to_num(cos[keep].astype(np.float64), nan=0.0),
    })


def _compute_glacier_and_libs(
    ds: str,
    dfp: pd.DataFrame,
    ref: Reference,
    neg_master: dict,
    s3_sha: str,
    rel_sha: str,
    e180_keys: np.ndarray | None,
    processes: int,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Compute Wave 1 GLACIER hybrid scores + S5 library similarities on `dfp`."""
    inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
    spectra_path = Path(inp["spectra"])
    mols = sorted(dfp["molecule_id"].unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol_arr = dfp["molecule_id"].map(mp).to_numpy(np.int64)
    keys = dfp["key"].tolist()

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

    raw_rel = [Path(d) for d in inp["simulations"]] + [EXTRA_GLACIER_STORE, EXP0_BUILD / "release_glacier_cache" / "MH_35eV", RV2_GLACIER_CACHE]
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

    g_sel = simulated.routed_cosines(
        mol_arr[sel], sm_sel, spectra_routed, pos_sims, {},
        processes=processes, metric="hybrid", metric_scope="all", entropy_weight=0.5,
        neg_sims_by_key=neg_by_key,
    )
    glacier_hyb = np.full(len(dfp), np.nan, dtype=np.float64)
    glacier_hyb[sel] = g_sel

    spec_lib = stage.read_spectra(spectra_path, mols)
    key_index = ref.key_index(keys)
    is_e180 = SR.mask_excluded_keys(keys, e180_keys) if e180_keys is not None else np.zeros(len(keys), dtype=bool)
    libs: dict[str, np.ndarray] = {}
    e180_counts: dict[str, int] = {}
    for cond in ("twins", "noref"):
        hidden, _ = stage.read_hide(_hide_path(ds, cond), mols, ref)
        lib_any, _, _, _ = stage.library_matches(
            ref, mol_arr, key_index, spec_lib, hidden, log=lambda *a: None,
            metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR, min_matched_peaks=2,
        )
        libs[f"{cond}_raw"] = lib_any
        lib_e = lib_any.copy()
        e180_counts[cond] = int((is_e180 & np.isfinite(lib_any)).sum())
        lib_e[is_e180] = np.nan
        libs[f"{cond}_e180"] = lib_e

    info = {
        "n_rows": int(len(dfp)),
        "n_shortlist_rows": int(in_sl.sum()),
        "pos_s3_arm3_hits": pos_hit_stats,
        "neg_s2_neg_hits": neg_hit_stats,
        "e180_excluded_ref_rows": e180_counts,
    }
    return glacier_hyb, libs, info


def _score_flare_on_shortlists(
    ds: str,
    df_t2: pd.DataFrame,
    df_own: pd.DataFrame,
    ckpt: Path,
    threads: int,
    processes: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Run live CPU FLARE inference once on the union of shortlisted `(molecule_id, smiles)` across `df_t2` and `df_own`."""
    inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
    spectra_path = Path(inp["spectra"])
    mols = sorted(set(df_t2["molecule_id"].unique().tolist()) | set(df_own["molecule_id"].unique().tolist()))
    mp = {m: i for i, m in enumerate(mols)}
    spec_r = stage.read_spectra(spectra_path, mols, ranker_columns=True)

    # Deduplicate (mol_code, smiles) pairs across both shortlists so every unique candidate is scored once!
    t2_sl = np.flatnonzero(df_t2["in_shortlist"].to_numpy(bool))
    own_sl = np.flatnonzero(df_own["in_shortlist"].to_numpy(bool))
    pairs: dict[tuple[int, str], int] = {}
    pair_mols: list[int] = []
    pair_smis: list[str] = []
    for df_x, idx_x in ((df_t2, t2_sl), (df_own, own_sl)):
        ms_x = df_x["molecule_id"].iloc[idx_x].map(mp).to_numpy(np.int64).tolist()
        sm_x = df_x["smiles"].iloc[idx_x].astype(str).tolist()
        for m_c, s_v in zip(ms_x, sm_x):
            k = (m_c, s_v)
            if k not in pairs:
                pairs[k] = len(pair_mols)
                pair_mols.append(m_c)
                pair_smis.append(s_v)

    u_mol = np.asarray(pair_mols, dtype=np.int64)
    u_short = np.arange(len(pair_mols), dtype=np.int64)
    res = score_shortlist(
        ckpt, u_mol, u_short, pair_smis, spec_r, len(mols),
        adduct_weights_table="legacy", pooling="weighted-mean",
        device="cpu", threads=threads, processes=processes, log=log,
    )

    cols = ("flare_score", "flare_maxsim", "flare_p2a", "flare_a2p", "flare_global")
    def _unpack(df_x: pd.DataFrame, idx_x: np.ndarray) -> dict[str, np.ndarray]:
        out = {c: np.full(len(df_x), np.nan, dtype=np.float64) for c in cols}
        ms_x = df_x["molecule_id"].iloc[idx_x].map(mp).to_numpy(np.int64).tolist()
        sm_x = df_x["smiles"].iloc[idx_x].astype(str).tolist()
        u_ids = np.array([pairs[(m_c, s_v)] for m_c, s_v in zip(ms_x, sm_x)], dtype=np.int64)
        for c in cols:
            out[c][idx_x] = res[c][u_ids]
        return out

    return _unpack(df_t2, t2_sl), _unpack(df_own, own_sl), res["info"]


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
        for pol in ("pos_only", "both", "neg_only"):
            idx = m.index[m["polarity"] == pol]
            if len(idx):
                slices[f"all_{pol}"] = idx
            idx_k = m.index[key172 & (m["polarity"] == pol)]
            if len(idx_k):
                slices[f"key172_{pol}"] = idx_k
            idx_p = m.index[pub201 & (m["polarity"] == pol)]
            if len(idx_p):
                slices[f"pubchem_201_{pol}"] = idx_p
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
    ap.add_argument("--checkpoint", default=str(FLARE_CKPT))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--processes", type=int, default=12)
    ap.add_argument("--out-json", default=str(ROOT / "pipeline" / "results" / "flare" / "flare_external.json"))
    args = ap.parse_args()

    t0 = time.monotonic()
    ckpt = Path(args.checkpoint)
    assert ckpt.is_file(), f"FLARE checkpoint missing: {ckpt}"
    ckpt_sha = file_sha256(ckpt)
    e180_keys = SR.load_excluded_keys(E180_KEYS_PATH) if E180_KEYS_PATH.is_file() else None
    ref = Reference()
    neg_master = _load_casmi_neg_sims()
    s3_sha = sha256(CKPT_S3_ARM3)
    rel_sha = W.COMBINER["ranker-glacier"]["glacier_sha256"]
    cfg = combiner.configure(DEFAULT_SET, ["dummy"], score.Q, log=lambda *a: None)
    a_w, b_w, c_w = float(cfg.weights["formula"]), float(cfg.weights["cosine"]), float(cfg.weights["glacier"])
    rng = np.random.default_rng(0)

    log(f"ONE LOCKED EXTERNAL CHECK: {ckpt.name} (SHA-256 {ckpt_sha[:12]}...), threads={args.threads}, procs={args.processes}")

    report: dict[str, Any] = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "strict_locked_no_casmi_tuning": True,
        "checkpoint": str(ckpt),
        "checkpoint_sha256": ckpt_sha,
        "e180_keys_path": str(E180_KEYS_PATH) if e180_keys is not None else None,
        "e180_keys_count": int(len(e180_keys)) if e180_keys is not None else 0,
        "locked_variants": LOCKED_VARIANTS,
        "datasets": {},
    }

    for ds in EXTERNAL_DATASETS:
        log(f"=== Evaluating LOCKED FLARE ONCE on {ds} ===")
        base_df = pd.read_parquet(EXT_BASELINE_DIR / f"ext_casmi_clean_w1__{ds}.parquet")
        if "case_id" in base_df.columns:
            base_df = base_df.set_index("case_id")
        pop_index = base_df.index
        accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        slices = _external_slices(ds, base_df)

        log(f"  [{ds}] Loading t2_cross and v2_own packs...")
        df_t2 = _load_t2_cross_pack(ds, args.processes)
        df_own = _build_v2_own_pack(ds, ref, args.processes)

        log(f"  [{ds}] Computing Wave 1 GLACIER hybrid + S5 library similarities...")
        g_t2, libs_t2, info_t2 = _compute_glacier_and_libs(ds, df_t2, ref, neg_master, s3_sha, rel_sha, e180_keys, args.processes)
        g_own, libs_own, info_own = _compute_glacier_and_libs(ds, df_own, ref, neg_master, s3_sha, rel_sha, e180_keys, args.processes)

        log(f"  [{ds}] Running live CPU FLARE inference on shortlisted candidates...")
        fl_t2, fl_own, fl_info = _score_flare_on_shortlists(ds, df_t2, df_own, ckpt, args.threads, args.processes)

        # Helper per pack
        def _pack_ctx(dfx: pd.DataFrame, gx: np.ndarray, libsx: dict[str, np.ndarray], flx: dict[str, np.ndarray]):
            mols = sorted(dfx["molecule_id"].unique().tolist())
            mp = {m: i for i, m in enumerate(mols)}
            mol_arr = dfx["molecule_id"].map(mp).to_numpy(np.int64)
            fr = dfx["formula_rank"].to_numpy(np.int64)
            in_sl = dfx["in_shortlist"].to_numpy(bool)
            sl_idx = np.flatnonzero(in_sl)
            is_ans = np.array([k in accepted.get(m, ()) for m, k in zip(dfx["molecule_id"].tolist(), dfx["key"].tolist())], dtype=bool)
            g_term = np.where(np.isfinite(gx), c_w * gx, 0.0)
            return {
                "df": dfx, "mols": mols, "mol_arr": mol_arr, "fr": fr, "in_sl": in_sl, "sl_idx": sl_idx,
                "is_ans": is_ans, "glacier_hyb": gx, "g_term": g_term, "libs": libsx, "flare": flx,
            }

        ctx_t2 = _pack_ctx(df_t2, g_t2, libs_t2, fl_t2)
        ctx_own = _pack_ctx(df_own, g_own, libs_own, fl_own)

        # 1. Exact baseline parity assertions against ext_casmi_clean_w1__{ds}.parquet!
        def _eval_full_w1(ctx: dict, cos_v: np.ndarray, lib_key: str | None) -> tuple[pd.Series, pd.Series]:
            dfx = ctx["df"]
            pfs_v = dfx["prior"].to_numpy(np.float64) + a_w * dfx["formula_llr"].to_numpy(np.float64) + b_w * cos_v
            tot = ((pfs_v + ctx["g_term"]) + dfx["frag"].to_numpy(np.float64)) + dfx["ana"].to_numpy(np.float64)
            lib_v = None if lib_key is None else ctx["libs"][lib_key]
            return _rank_scores(ctx["mol_arr"], ctx["mols"], tot, ctx["fr"], ctx["is_ans"], pop_index, lib_v=lib_v)

        w1_rec = {
            "nolib": _eval_full_w1(ctx_t2, df_t2["t2_ens"].to_numpy(np.float64), None),
            "twins": _eval_full_w1(ctx_t2, df_t2["t2_ens"].to_numpy(np.float64), "twins_raw"),
            "noref": _eval_full_w1(ctx_t2, df_t2["t2_ens"].to_numpy(np.float64), "noref_raw"),
        }
        parity_checks = {}
        for cnd, ref_col in (("nolib", "rr_W1_t2_ae_ts_nolib"), ("twins", "rr_W1_t2_ae_ts_twins_fmax_ent"), ("noref", "rr_W1_t2_ae_ts_noref_fmax_ent")):
            diff = float(np.max(np.abs(w1_rec[cnd][1].to_numpy() - base_df[ref_col].to_numpy())))
            parity_checks[f"W1_t2_ae_ts_{cnd}_max_abs_rr_diff"] = diff
            log(f"  [{ds}] Parity W1_t2_ae_ts ({cnd}): max_abs_rr_diff={diff:.2e}")
            assert diff < 1e-6, f"[{ds}] W1_t2_ae_ts parity failed on {cnd}: {diff}"

        mega_rec = {
            "nolib": _eval_full_w1(ctx_own, df_own["ens3_v2A_clean"].to_numpy(np.float64), None),
            "twins": _eval_full_w1(ctx_own, df_own["ens3_v2A_clean"].to_numpy(np.float64), "twins_raw"),
            "noref": _eval_full_w1(ctx_own, df_own["ens3_v2A_clean"].to_numpy(np.float64), "noref_raw"),
        }
        for cnd, ref_col in (
            ("nolib", "rr_Mega_ens3_v2A_clean_w1_ae_ts_nolib"),
            ("twins", "rr_Mega_ens3_v2A_clean_w1_ae_ts_twins_fmax_ent"),
            ("noref", "rr_Mega_ens3_v2A_clean_w1_ae_ts_noref_fmax_ent"),
        ):
            diff = float(np.max(np.abs(mega_rec[cnd][1].to_numpy() - base_df[ref_col].to_numpy())))
            parity_checks[f"Mega_ens3_v2A_clean_{cnd}_max_abs_rr_diff"] = diff
            log(f"  [{ds}] Parity Mega_ens3_v2A_clean ({cnd}): max_abs_rr_diff={diff:.2e}")
            assert diff < 1e-6, f"[{ds}] Mega_ens3 parity failed on {cnd}: {diff}"

        # 2. Pure-spectral standalone & W1_spectral_only + FLARE (ZERO priors, ZERO library, ZERO analogue)
        pure_raw: dict[str, tuple[pd.Series, pd.Series]] = {}
        t2_cos_arr = df_t2["t2_ens"].to_numpy(np.float64)
        ens3_t2sl_arr = df_t2["ens3_v2A_clean"].to_numpy(np.float64)
        t2_fl_comb = ctx_t2["flare"]["flare_score"]
        t2_fl_ms = ctx_t2["flare"]["flare_maxsim"]
        t2_blend_cos, _ = blend_shortlist_cosines(
            t2_cos_arr, ctx_t2["mol_arr"], ctx_t2["sl_idx"], t2_fl_comb[ctx_t2["sl_idx"]], len(ctx_t2["mols"]),
            weight=0.50, scale=1.7380, renorm=1.1110, preserve_shortlist_mean=True,
        )
        ens3_t2sl_blend_cos, _ = blend_shortlist_cosines(
            ens3_t2sl_arr, ctx_t2["mol_arr"], ctx_t2["sl_idx"], t2_fl_comb[ctx_t2["sl_idx"]], len(ctx_t2["mols"]),
            weight=0.50, scale=1.7380, renorm=1.0990, preserve_shortlist_mean=True,
        )
        for label, vec in (
            ("t2_ens", t2_cos_arr),
            ("ens3_v2A_clean", ens3_t2sl_arr),
            ("v2_A_clean", df_t2["cos_v2_a_clean"].to_numpy(np.float64)),
            ("glacier_hybrid", ctx_t2["glacier_hyb"]),
            ("flare_combined", t2_fl_comb),
            ("flare_maxsim", t2_fl_ms),
            ("flare_p2a", ctx_t2["flare"]["flare_p2a"]),
            ("flare_a2p", ctx_t2["flare"]["flare_a2p"]),
            ("flare_global", ctx_t2["flare"]["flare_global"]),
            ("t2_ens_vp_flare_w50", t2_blend_cos),
            ("ens3_v2A_clean_vp_flare_w50", ens3_t2sl_blend_cos),
        ):
            pure_raw[label] = _rank_shortlist_pure_spectral(
                ctx_t2["mol_arr"], ctx_t2["mols"], ctx_t2["in_sl"], vec, ctx_t2["is_ans"], pop_index,
            )

        # W1_spectral_only (t2_ens + GLACIER + frag + formula_llr, ZERO prior, ZERO analogue, ZERO library)
        def _eval_w1_spectral_only(cos_v: np.ndarray) -> tuple[pd.Series, pd.Series]:
            tot = (a_w * df_t2["formula_llr"].to_numpy(np.float64) + b_w * cos_v + ctx_t2["g_term"]) + df_t2["frag"].to_numpy(np.float64)
            return _rank_shortlist_pure_spectral(ctx_t2["mol_arr"], ctx_t2["mols"], ctx_t2["in_sl"], tot, ctx_t2["is_ans"], pop_index)

        w1_spec_t2 = _eval_w1_spectral_only(t2_cos_arr)
        w1_spec_ens3 = _eval_w1_spectral_only(ens3_t2sl_arr)
        w1_spec_t2_fl = _eval_w1_spectral_only(t2_blend_cos)
        w1_spec_ens3_fl = _eval_w1_spectral_only(ens3_t2sl_blend_cos)

        pure_summary = {
            "standalone_vs_t2_ens": {
                lbl: {
                    sn: _paired_summary(pure_raw["t2_ens"][1].reindex(sidx), rr_v.reindex(sidx), pure_raw["t2_ens"][0].reindex(sidx), p_v.reindex(sidx), rng)
                    for sn, sidx in slices.items()
                }
                for lbl, (p_v, rr_v) in pure_raw.items()
                if lbl != "t2_ens"
            },
            "w1_spectral_only": {
                "W1_spec_ens3_vs_W1_spec_t2": {
                    sn: _paired_summary(w1_spec_t2[1].reindex(sidx), w1_spec_ens3[1].reindex(sidx), w1_spec_t2[0].reindex(sidx), w1_spec_ens3[0].reindex(sidx), rng)
                    for sn, sidx in slices.items()
                },
                "W1_spec_t2_vp_flare_w50_vs_W1_spec_t2": {
                    sn: _paired_summary(w1_spec_t2[1].reindex(sidx), w1_spec_t2_fl[1].reindex(sidx), w1_spec_t2[0].reindex(sidx), w1_spec_t2_fl[0].reindex(sidx), rng)
                    for sn, sidx in slices.items()
                },
                "W1_spec_ens3_vp_flare_w50_vs_W1_spec_t2": {
                    sn: _paired_summary(w1_spec_t2[1].reindex(sidx), w1_spec_ens3_fl[1].reindex(sidx), w1_spec_t2[0].reindex(sidx), w1_spec_ens3_fl[0].reindex(sidx), rng)
                    for sn, sidx in slices.items()
                },
                "W1_spec_ens3_vp_flare_w50_vs_W1_spec_ens3": {
                    sn: _paired_summary(w1_spec_ens3[1].reindex(sidx), w1_spec_ens3_fl[1].reindex(sidx), w1_spec_ens3[0].reindex(sidx), w1_spec_ens3_fl[0].reindex(sidx), rng)
                    for sn, sidx in slices.items()
                },
            },
        }

        # 3. Full Wave 1 Stack locked variants (fixed 0.425 weights, 0% spectral shrinkage)
        variants_eval: dict[str, dict[str, tuple[pd.Series, pd.Series]]] = {
            "W1_t2_ae_ts": w1_rec,
            "Mega_ens3_v2A_clean_w1_ae_ts": mega_rec,
        }
        blend_stats_by_var: dict[str, dict] = {}
        for vname, vcfg in LOCKED_VARIANTS.items():
            ctx = ctx_t2 if vcfg["shortlist"] == "t2_cross" else ctx_own
            base_c = ctx["df"][vcfg["base"]].to_numpy(np.float64)
            fl_col = "flare_score" if vcfg["mode"] == "combined" else "flare_maxsim"
            fl_sl = ctx["flare"][fl_col][ctx["sl_idx"]]
            b_cos, b_st = blend_shortlist_cosines(
                base_c, ctx["mol_arr"], ctx["sl_idx"], fl_sl, len(ctx["mols"]),
                weight=vcfg["weight"], scale=vcfg["scale"], renorm=vcfg["renorm"],
                preserve_shortlist_mean=True,
            )
            blend_stats_by_var[vname] = b_st
            variants_eval[vname] = {
                "nolib": _eval_full_w1(ctx, b_cos, None),
                "twins": _eval_full_w1(ctx, b_cos, "twins_raw"),
                "noref": _eval_full_w1(ctx, b_cos, "noref_raw"),
                "twins_e180": _eval_full_w1(ctx, b_cos, "twins_e180"),
                "noref_e180": _eval_full_w1(ctx, b_cos, "noref_e180"),
            }

        # Compare every locked variant against W1_t2_ae_ts (0.461), S0_baseline_0425 (0.425), and Mega_ens3_v2A_clean_w1_ae_ts
        comparisons: dict[str, Any] = {}
        cond_baselines = {
            "nolib": [
                ("vs_W1_t2_ae_ts", "W1_t2_ae_ts_nolib"),
                ("vs_S0_0425", "S0_baseline_0425_nolib"),
                ("vs_Mega_ens3_v2A_clean", "Mega_ens3_v2A_clean_w1_ae_ts_nolib"),
            ],
            "twins": [
                ("vs_W1_t2_ae_ts", "W1_t2_ae_ts_twins_fmax_ent"),
                ("vs_S0_0425_legacy", "S0_baseline_0425_twins_legacy"),
                ("vs_Mega_ens3_v2A_clean", "Mega_ens3_v2A_clean_w1_ae_ts_twins_fmax_ent"),
            ],
            "noref": [
                ("vs_W1_t2_ae_ts", "W1_t2_ae_ts_noref_fmax_ent"),
                ("vs_S0_0425_legacy", "S0_baseline_0425_noref_legacy"),
                ("vs_Mega_ens3_v2A_clean", "Mega_ens3_v2A_clean_w1_ae_ts_noref_fmax_ent"),
            ],
            "twins_e180": [
                ("vs_W1_t2_ae_ts", "W1_t2_ae_ts_twins_fmax_ent"),
                ("vs_Mega_ens3_v2A_clean", "Mega_ens3_v2A_clean_w1_ae_ts_twins_fmax_ent"),
            ],
            "noref_e180": [
                ("vs_W1_t2_ae_ts", "W1_t2_ae_ts_noref_fmax_ent"),
                ("vs_Mega_ens3_v2A_clean", "Mega_ens3_v2A_clean_w1_ae_ts_noref_fmax_ent"),
            ],
        }
        for vname, veval in variants_eval.items():
            comparisons[vname] = {}
            for cond_k, (p_v, rr_v) in veval.items():
                comparisons[vname][cond_k] = {}
                for btag, bcol in cond_baselines[cond_k]:
                    p_b = base_df[f"place_{bcol}"]
                    rr_b = base_df[f"rr_{bcol}"]
                    comparisons[vname][cond_k][btag] = {
                        sn: _paired_summary(rr_b.reindex(sidx), rr_v.reindex(sidx), p_b.reindex(sidx), p_v.reindex(sidx), rng)
                        for sn, sidx in slices.items()
                    }

        report["datasets"][ds] = {
            "slice_counts": {k: int(len(v)) for k, v in slices.items()},
            "parity_checks": parity_checks,
            "store_coverage": {"t2_cross": info_t2, "v2_own": info_own},
            "flare_inference": fl_info,
            "blend_stats": blend_stats_by_var,
            "pure_spectral": pure_summary,
            "comparisons": comparisons,
        }

    # Board forecast using 0.57x factor on CASMI 2022 key172 (with honest caveats per AGENTS.md & forecast.md)
    c22 = report["datasets"]["casmi2022_transfer"]["comparisons"]
    forecasts = {}
    for vname in ("W1_t2_vp_flare_w50", "W1_t2_vp_flare_maxsim_w50", "W1_ens3_v2A_clean_vp_flare_w50", "W1_ens3_v2A_clean_vp_flare_maxsim_w50", "W1_ens3_v2A_clean_t2sl_vp_flare_w50"):
        d_nolib_w1 = c22[vname]["nolib"]["vs_W1_t2_ae_ts"]["key172"]["difference"]
        d_noref_w1 = c22[vname]["noref"]["vs_W1_t2_ae_ts"]["key172"]["difference"]
        d_nolib_s0 = c22[vname]["nolib"]["vs_S0_0425"]["key172"]["difference"]
        d_noref_s0 = c22[vname]["noref"]["vs_S0_0425_legacy"]["key172"]["difference"]
        forecasts[vname] = {
            "key172_diff_vs_W1_nolib": d_nolib_w1,
            "key172_diff_vs_W1_S5_noref": d_noref_w1,
            "forecast_057x_from_W1_0461_nolib": round(0.461 + 0.57 * d_nolib_w1, 4),
            "forecast_057x_from_W1_0461_S5_noref": round(0.461 + 0.57 * d_noref_w1, 4),
            "forecast_057x_from_S0_0425_nolib": round(0.425 + 0.57 * d_nolib_s0, 4),
            "forecast_057x_from_S0_0425_S5_noref": round(0.425 + 0.57 * d_noref_s0, 4),
        }
    report["board_forecast_057x"] = {
        "caveat": (
            "0.57x factor from pipeline/results/evaluation/board_moves/forecast.md is weakly tested, "
            "board differences under 0.03 are noise, and the row failed in sign on 18 Nov 2026 when spectral "
            "weights shrank. Here spectral-weight shrinkage is strictly 0% (variance-preserving renorm) and "
            "PubChem-201 + pure-spectral gains are checked alongside key172."
        ),
        "variants": forecasts,
    }
    report["total_seconds"] = round(time.monotonic() - t0, 1)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=1) + "\n")
    log(f"External check DONE in {report['total_seconds']}s -> {out_p}")

    # Crisp summary table
    print("\n================ FLARE LOCKED EXTERNAL CHECK SUMMARY ================")
    for ds in EXTERNAL_DATASETS:
        print(f"\n--- {ds} ---")
        comp = report["datasets"][ds]["comparisons"]
        ps = report["datasets"][ds]["pure_spectral"]
        slist = ("key172", "pubchem_201", "unseen_all", "all", "key172_pos_only", "key172_both", "key172_neg_only") if ds == "casmi2022_transfer" else ("unseen_all", "all", "unseen_pos_only", "unseen_both", "unseen_neg_only")
        print("  [PURE SPECTRAL standalone & W1_spectral_only]")
        for sn in [s for s in ("key172", "pubchem_201", "unseen_all", "all") if s in report["datasets"][ds]["slice_counts"]]:
            r_fl = ps["standalone_vs_t2_ens"]["flare_combined"][sn]
            r_bl = ps["standalone_vs_t2_ens"]["t2_ens_vp_flare_w50"][sn]
            r_ws = ps["w1_spectral_only"]["W1_spec_t2_vp_flare_w50_vs_W1_spec_t2"][sn]
            print(
                f"    {sn:15s} (n={r_fl['molecules']:3d}): "
                f"t2={r_fl['base']:.4f} | FLARE={r_fl['variant']:.4f} ({r_fl['difference']:+.4f}) | "
                f"t2+FLARE={r_bl['variant']:.4f} ({r_bl['difference']:+.4f} {r_bl['interval']}) | "
                f"W1_spec+FLARE={r_ws['variant']:.4f} ({r_ws['difference']:+.4f} {r_ws['interval']})"
            )
        for cond in ("nolib", "twins", "noref"):
            print(f"  [{cond}] vs W1_t2_ae_ts (0.461)")
            for vname in ("Mega_ens3_v2A_clean_w1_ae_ts", "W1_t2_vp_flare_w50", "W1_t2_vp_flare_maxsim_w50", "W1_ens3_v2A_clean_vp_flare_w50", "W1_ens3_v2A_clean_vp_flare_maxsim_w50", "W1_ens3_v2A_clean_t2sl_vp_flare_w50"):
                print(f"    {vname}:")
                for sn in slist:
                    if sn not in comp[vname][cond]["vs_W1_t2_ae_ts"]:
                        continue
                    r = comp[vname][cond]["vs_W1_t2_ae_ts"][sn]
                    print(
                        f"      {sn:16s} (n={r['molecules']:3d}): {r['base']:.4f} -> {r['variant']:.4f} "
                        f"({r['difference']:+.4f} {r['interval']}, #1: {r['first_place_base']}->{r['first_place_variant']})"
                    )
    print("\n--- Board Forecast (0.57x on CASMI22 key172) ---")
    for vn, fv in forecasts.items():
        print(f"  {vn}: {fv}")


if __name__ == "__main__":
    main()
