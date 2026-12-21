"""SINGLE LOCKED EXTERNAL EVALUATION: S4 (0-Parameter Forensic Bug-Fix Stack) vs S0 (Wave D 0.476)
on `CASMI 2022 transfer` (468 mols) and `CASMI 2017` (164 mols).

Cleared by Independent Pre-External Reviewer `b2e5f282` (`PASS (SHIP)`).
STRICT RULES:
  - Evaluates ONLY the dev-locked S4 stack (Fix 1 formula + Fix 2 l>=0 & W2-fixed frag_v2 + Fix 3 zscore_mean
    + Fix 4a npflag+npobt before shortlist at K=100 + Fix 5 e180 high_gate 0.90/4; neg_null_energy=35ev, ion_loss=legacy).
  - ZERO tuning, ZERO post-hoc threshold/flag adjustments, ZERO S5a/S5b meta-reranker evaluation.
  - Builds the exact Wave D (`t2_cross`) candidate/shortlist pack directly from `INPUTS/evaluation_runs/{ds}` and
    verifies `S0` reproduces `pipeline/results/combiner_v2/combiner_v2_external.json` (`<= 0.0002` on every slice/cond).
  - Separates cached-shortlist paired MRR@25 (`S4` vs `S0`) cleanly from LIVE additive Fix 1 formula recall and
    LIVE additive Fix 4a shortlist recall on full `candidates.parquet`.

Writes commit-ready record to `pipeline/results/forensic_0cu/s4_external.json`.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from clean.adducts import ADDUCTS, norm_adduct
from pipeline.evaluation import catalog
from pipeline.flare.scorer import score_shortlist_multi
from pipeline.formula import rules as frules, stage as fstage
from pipeline.formula_rank import score as fscore, spectra as fspectra, stage as fr_stage
from pipeline.formula_rank.stage import sha256 as file_sha256
from pipeline.formula_to_isomer import stage as f2i_stage
from pipeline.iceberg import scorer as ice_scorer
from pipeline.isomer_rank import (
    annotation_kind,
    combiner,
    cosine_cache,
    score,
    scorers,
    shortlist,
    spectral_combiner_v2 as scv2,
    stage,
    structure_prior,
)
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT
from pipeline.results.combiner_v2.scripts import fit_eval_combiner_v2 as CV2
from pipeline.results.flare.scripts import eval_flare_external as EFE

EXTERNAL_DATASETS: tuple[str, ...] = ("casmi2022_transfer", "casmi2017")
WORK_DIR = OUT / "forensic_0cu"
RESULTS_DIR = ROOT / "pipeline" / "results" / "forensic_0cu"
E180_KEYS_PATH = WORK_DIR / "e180_only_keys.npy"
DEV_LOCKED_PATH = ROOT / "pipeline" / "results" / "combiner_v2" / "dev_locked.json"
WAVE_D_EXT_REF = ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2_external.json"

INDEX_DIR = INPUTS / "formula_to_isomer" / "index"
EVAL_RUNS = INPUTS / "evaluation_runs"
OBTAINABLE_PATH = INPUTS / "isomer_rank" / "coconut_obtainable.parquet"
REFERENCE_DIR = INPUTS / "isomer_rank" / "reference"
STRUCTURES_DIR = INPUTS / "isomer_rank" / "analogue"

# Surviving verified cosine & metadata directories (read-only)
EXT_SLICE_META_DIR = Path("/home/dean/mass-spec-exp-ranker-v2-v2/build/ranker_v2_v2/wave1_stack")
COSINE_DIRS = {
    "sim67": INPUTS / "evaluation_cosines" / "sim67",
    "sim67_timstof": Path("/home/dean/mass-spec-exp-timstof-downstream/build/timstof_downstream/cosines/sim67_timstof_last"),
    "final30B": Path("/home/dean/mass-spec-read-water-final30b/build/water_final30b_reading/cosines/final30B"),
    "v2v2_A": Path("/home/dean/mass-spec-exp-ranker-v2-v2/build/ranker_v2_v2/cosines/v2v2_A_best_ema"),
    "v2v2_B": Path("/home/dean/mass-spec-exp-ranker-v2-v2/build/ranker_v2_v2/cosines/v2v2_B_best_ema"),
}

CUT = 25
BOOT = 10000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def paired_stats(
    a: np.ndarray, b: np.ndarray, pa_: np.ndarray, pb_: np.ndarray, rng: np.random.Generator
) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    x = b - a
    if len(x) == 0:
        return {"n": 0}
    if np.all(np.abs(x) <= 1e-15):
        ci = [0.0, 0.0]
    else:
        boot = rng.choice(x, (BOOT, len(x))).mean(axis=1)
        ci = [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)]
    return {
        "n": int(len(x)),
        "base": round(float(a.mean()), 4),
        "variant": round(float(b.mean()), 4),
        "diff": round(float(x.mean()), 4),
        "ci95": ci,
        "better": int((x > 1e-12).sum()),
        "worse": int((x < -1e-12).sum()),
        "top1_base": int((pa_ == 1).sum()),
        "top1_variant": int((pb_ == 1).sum()),
    }


def rank_with_cutoff(
    mol_arr: np.ndarray,
    mols: list[str],
    tot_scores: np.ndarray,
    fr: np.ndarray,
    is_ans: np.ndarray,
    pop_index: pd.Index,
    lib_v: np.ndarray | None = None,
    cutoff: float | np.ndarray = score.CUTOFF,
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


# ---------------------------------------------------------------------------------------------------
# Fix 1 formula_llr worker (exact window5_prior_ppm + timstof_ppm_offset=1.45)
# ---------------------------------------------------------------------------------------------------

def _fix3_worker(task):
    mid, specs, uniq_fk, cons_corr = task
    tg = fspectra.Targets(fspectra.spectra_of_specs(specs))
    n_f = len(uniq_fk)
    out = np.full(n_f, np.nan, dtype=np.float64)
    if tg.n_spectra == 0 or n_f == 0:
        return mid, out
    cnts = frules.unpack_keys(uniq_fk).astype(np.int64)
    masses = cnts.astype(np.float64) @ frules.MASSES
    ppm = ((masses - cons_corr) / cons_corr * 1e6) if (np.isfinite(cons_corr) and cons_corr > 0) else np.zeros(n_f)
    cfg = fr_stage.MODE_PRESETS["window5_prior_ppm"]
    sc = fscore.formula_scores(cnts, tg, window=cfg["chance_window"], prior=cfg["density_prior"])[:, 2]
    pen = fr_stage.ppm_penalty(ppm, cfg["ppm_penalty_free"], cfg["ppm_penalty_slope"], cfg["ppm_penalty_cap"])
    return mid, sc - pen


def compute_fix3_formula_llr_on_pack(
    mols: list[str], mol_arr: np.ndarray, fk_pack: np.ndarray, fllr_base: np.ndarray, spec_path: Path, processes: int = 12
) -> np.ndarray:
    specs = fr_stage.read_spectra(spec_path, mols)
    sp_df = pq.read_table(
        spec_path,
        columns=["molecule_id", "adduct", "precursor_mz", "instrument_type"],
        filters=[("molecule_id", "in", mols)],
    ).to_pandas()
    cons_corr = {}
    for mid, g in sp_df.groupby("molecule_id", sort=False):
        nms = []
        for a, p_mz, ins in zip(g["adduct"].tolist(), g["precursor_mz"].to_numpy(float), g["instrument_type"].tolist()):
            na = norm_adduct(a)
            if na in ADDUCTS and np.isfinite(p_mz) and p_mz > 0:
                is_ts = "timstof" in str(ins or "").lower()
                mz_c = p_mz / (1.0 + 1.45e-6) if is_ts else p_mz
                nms.append(fstage.neutral_mass(mz_c, na))
        if nms:
            cons_corr[mid] = float(np.median(nms))

    order = np.argsort(mol_arr, kind="stable")
    ms_sorted = mol_arr[order]
    starts = np.searchsorted(ms_sorted, np.arange(len(mols)))
    ends = np.r_[starts[1:], len(order)]

    tasks = []
    map_info = []
    for mi, mid in enumerate(mols):
        idxs = order[starts[mi] : ends[mi]]
        if len(idxs) == 0:
            continue
        ufk, inv = np.unique(fk_pack[idxs], return_inverse=True)
        tasks.append((mid, specs[mid], ufk, cons_corr.get(mid, np.nan)))
        map_info.append((mid, idxs, inv))

    res = {}
    with mp.get_context("spawn").Pool(processes) as pool:
        for mid, arr in pool.imap_unordered(_fix3_worker, tasks, chunksize=4):
            res[mid] = arr

    out = fllr_base.copy()
    for mid, idxs, inv in map_info:
        arr = res[mid][inv]
        fin = np.isfinite(arr)
        out[idxs[fin]] = arr[fin]
    return out


# ---------------------------------------------------------------------------------------------------
# Live additive Fix 1 Formula Enumeration + Ranking (CASMI 2022 & CASMI 2017)
# ---------------------------------------------------------------------------------------------------

def run_live_fix1_formula_external(
    ds: str, spec_path: Path, accepted: dict[str, set[str]], slices: dict[str, pd.Index], processes: int = 12
) -> dict[str, Any]:
    """Run live `formula -> formula_rank -> formula_to_isomer` for legacy vs Fix 3 (`ppm=15, timstof_ppm_offset=1.45,
    window5_prior_ppm, top_high_mw=250`) and measure Gate-3 recall & Top-1 formula accuracy per slice."""
    work = WORK_DIR / "casmi_live_fix1_formula" / ds
    work.mkdir(parents=True, exist_ok=True)
    f_keys_npy = INDEX_DIR / "formula_keys.npy"
    ans_df = catalog.answers(ds)
    ans_fk_by_mid: dict[str, set[int]] = {}
    if "formula_key" in ans_df.columns:
        for mid, fk in zip(ans_df["case_id"].tolist(), ans_df["formula_key"].to_numpy()):
            if pd.notna(fk):
                ans_fk_by_mid.setdefault(str(mid), set()).add(int(fk))
    elif "formula" in ans_df.columns:
        for mid, fstr in zip(ans_df["case_id"].tolist(), ans_df["formula"].tolist()):
            c = frules.parse_formula(str(fstr)) if pd.notna(fstr) else None
            if c is not None:
                ans_fk_by_mid.setdefault(str(mid), set()).add(int(frules.pack_keys(c[None, :])[0]))

    out_modes: dict[str, Any] = {}
    for tag, f_kw, fr_kw, f2i_kw in (
        ("legacy", {}, {}, {}),
        (
            "fix3",
            {"ppm": 15.0, "timstof_ppm_offset": 1.45},
            {"formula_rank_mode": "window5_prior_ppm"},
            {"top_high_mw": 250},
        ),
    ):
        d_f = work / f"{tag}_formula"
        d_fr = work / f"{tag}_formula_rank"
        d_f2i = work / f"{tag}_f2i"
        if not (d_f / "record.json").is_file():
            fstage.run(spec_path, d_f, processes=processes, log=lambda *a: None, **f_kw)
        if not (d_fr / "record.json").is_file():
            fr_stage.run(d_f, spec_path, d_fr, restrict_to=f_keys_npy, processes=processes, log=lambda *a: None, **fr_kw)
        if not (d_f2i / "record.json").is_file():
            f2i_stage.run(d_fr, d_f2i, index=INDEX_DIR, log=lambda *a: None, **f2i_kw)

        cand_df = pq.read_table(d_f2i / "candidates.parquet", columns=["molecule_id", "key", "formula_key", "formula_rank"]).to_pandas()
        in_cands = set()
        top1_f_hit = set()
        cand_counts = cand_df.groupby("molecule_id").size().to_dict()
        for mid, g in cand_df.groupby("molecule_id", sort=False):
            acc = accepted.get(mid, set())
            hit_rows = g[g["key"].isin(acc)]
            if len(hit_rows) > 0:
                in_cands.add(mid)
                if (hit_rows["formula_rank"] == 1).any():
                    top1_f_hit.add(mid)
            elif mid in ans_fk_by_mid:
                f1_keys = set(g.loc[g["formula_rank"] == 1, "formula_key"].astype(int).tolist())
                if f1_keys & ans_fk_by_mid[mid]:
                    top1_f_hit.add(mid)

        per_slice = {}
        for sn, sidx in slices.items():
            mids_s = list(sidx)
            n_s = len(mids_s)
            n_g3 = sum(1 for m in mids_s if m in in_cands)
            n_t1 = sum(1 for m in mids_s if m in top1_f_hit)
            cnts_s = [cand_counts.get(m, 0) for m in mids_s]
            per_slice[sn] = {
                "n": n_s,
                "gate3_in_cands": n_g3,
                "gate3_recall": round(n_g3 / max(n_s, 1), 4),
                "top1_formula_hits": n_t1,
                "top1_formula_acc": round(n_t1 / max(n_s, 1), 4),
                "mean_cands": round(float(np.mean(cnts_s)), 1),
            }
        out_modes[tag] = {"slices": per_slice, "in_cands": sorted(in_cands), "top1_f": sorted(top1_f_hit)}

    diffs = {}
    leg_g3, fix_g3 = set(out_modes["legacy"]["in_cands"]), set(out_modes["fix3"]["in_cands"])
    leg_t1, fix_t1 = set(out_modes["legacy"]["top1_f"]), set(out_modes["fix3"]["top1_f"])
    for sn, sidx in slices.items():
        ms = set(sidx)
        diffs[sn] = {
            "n": len(ms),
            "gate3_legacy": out_modes["legacy"]["slices"][sn]["gate3_recall"],
            "gate3_fix3": out_modes["fix3"]["slices"][sn]["gate3_recall"],
            "gate3_rescued": len((fix_g3 - leg_g3) & ms),
            "gate3_dropped": len((leg_g3 - fix_g3) & ms),
            "top1_formula_legacy": out_modes["legacy"]["slices"][sn]["top1_formula_acc"],
            "top1_formula_fix3": out_modes["fix3"]["slices"][sn]["top1_formula_acc"],
            "top1_formula_gained": len((fix_t1 - leg_t1) & ms),
            "top1_formula_lost": len((leg_t1 - fix_t1) & ms),
            "mean_cands_legacy": out_modes["legacy"]["slices"][sn]["mean_cands"],
            "mean_cands_fix3": out_modes["fix3"]["slices"][sn]["mean_cands"],
        }
    return diffs


# ---------------------------------------------------------------------------------------------------
# Exact Wave D (`t2_cross`) candidate/shortlist builder + Live Fix 4a shortlist recall on full candidates.parquet
# ---------------------------------------------------------------------------------------------------

def build_external_dataset_bundle(
    ds: str,
    ref: Reference,
    accepted: dict[str, set[str]],
    slices: dict[str, pd.Index],
    processes: int = 12,
) -> dict[str, Any]:
    """Read `candidates.parquet` ONCE from `INPUTS/evaluation_runs/{ds}/up_to_3_spectra/formula_to_isomer`:
      1. Builds exact `t2_cross` shortlist pack (matching `combiner_v2_external.json` Wave D S0 bit-for-bit),
         with both fragments v1 (S0) and W2-fixed fragments v2 (S4) plus exact analogues.
      2. Measures LIVE additive Fix 4a `K=100` shortlist recall (`npflag+npobt` before shortlist, `mean` and `zscore_mean`)
         on full deduplicated `candidates.parquet`.
    """
    tree = EVAL_RUNS / ds / "up_to_3_spectra"
    cand_dir = tree / "formula_to_isomer"
    spec_path = tree / "spectra" / "spectra.parquet"
    hide_noref = tree / "hide_noref.parquet"
    hide_twins = tree / "hide_twins.parquet"

    mols = sorted(pq.read_table(cand_dir / "molecules.parquet", columns=["molecule_id"]).column("molecule_id").to_pylist())
    n_mol = len(mols)

    t = pq.read_table(cand_dir / "candidates.parquet", columns=stage.CANDIDATE_COLUMNS)
    fm = pc.index_in(t.column("molecule_id"), value_set=pa.array(mols, pa.string())).to_numpy().astype(np.int64)
    fk = t.column("key").combine_chunks().cast(pa.string())
    fki = pc.dictionary_encode(fk).indices.to_numpy().astype(np.int64)
    _, first = np.unique(fm * (int(fki.max()) + 1 if len(fki) else 1) + fki, return_index=True)
    rows = np.sort(first)
    mol = fm[rows]
    col = {c: t.column(c).to_numpy(zero_copy_only=False)[rows] for c in stage.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
    keys = fk.take(pa.array(rows))
    keys_np = keys.to_numpy(zero_copy_only=False)
    del t, fm, fk, fki

    cfg = combiner.configure(CV2.DEFAULT_SET, mols, score.Q, log=lambda *a: None)
    ann = score.annotated(col)
    np_vals, _ = structure_prior.resolve_np_scores(
        cand_dir / "candidates.parquet", rows, keys=keys, np_scores=None, processes=processes,
        smiles_loader=lambda idx: stage.smiles_of(cand_dir / "candidates.parquet", idx),
    )
    share = structure_prior.share_spread(mol, ann, np_vals, float(cfg.weights["np_annotated"]), float(cfg.weights["np_pubchem_only"]))
    del np_vals
    fl = annotation_kind.flagged(col)
    flag_np = annotation_kind.spread(ann, fl, float(cfg.weights["npflag"]))
    ob = annotation_kind.obtainable(keys, OBTAINABLE_PATH)
    flag_obt = annotation_kind.spread(ann, ob, float(cfg.weights["npobt"]))
    prior = score.prior(
        ann, mol, col["pmid_count"], col["patent_count"], cfg.lam, score.Q, n_mol,
        n_taxa=col["n_taxa"], organism=0.0, spread=share * flag_np * flag_obt,
    )
    has_ref = ref.key_index(keys) >= 0

    # Load all 5 ranker cosine caches once (100% aligned to candidates.parquet!)
    table = cfg.ranker.get("adduct_weights_table")
    pooling = cfg.ranker["pooling"]
    c_s67_t2 = cosine_cache.Cache(COSINE_DIRS["sim67"] / ds).combine(table, pooling=pooling)[rows]
    c_s67t_t2 = cosine_cache.Cache(COSINE_DIRS["sim67_timstof"] / ds).combine(table, pooling=pooling)[rows]
    c_f30_t2 = cosine_cache.Cache(COSINE_DIRS["final30B"] / ds).combine(table, pooling=pooling)[rows]

    # Wave D ens4_AB_ema uses `formate_equal`, `weighted-mean`
    c_a_fe = cosine_cache.Cache(COSINE_DIRS["v2v2_A"] / ds).combine("formate_equal", pooling="weighted-mean")[rows]
    c_b_fe = cosine_cache.Cache(COSINE_DIRS["v2v2_B"] / ds).combine("formate_equal", pooling="weighted-mean")[rows]
    c_s67_fe = cosine_cache.Cache(COSINE_DIRS["sim67"] / ds).combine("formate_equal", pooling="weighted-mean")[rows]
    c_f30_fe = cosine_cache.Cache(COSINE_DIRS["final30B"] / ds).combine("formate_equal", pooling="weighted-mean")[rows]

    # 1. LIVE additive Fix 4a K=100 shortlist recall on full candidates.parquet (ens4_AB_ema)
    is_ans_all = np.array([keys_np[i] in accepted.get(mols[mol[i]], ()) for i in range(len(mol))], dtype=bool)
    e4_mean_all_raw = scorers.combine_checkpoint_cosines([c_a_fe, c_b_fe, c_s67_fe, c_f30_fe], mol, mode="mean")
    e4_zmean_all_raw = scorers.combine_checkpoint_cosines([c_a_fe, c_b_fe, c_s67_fe, c_f30_fe], mol, mode="zscore_mean")
    e4_mean_all, _, _ = scorers.fill_missing_cosines(e4_mean_all_raw, mol, n_mol)
    e4_zmean_all, _, _ = scorers.fill_missing_cosines(e4_zmean_all_raw, mol, n_mol)
    sw = cfg.shortlist_weights
    hits_by_cfg: dict[str, set[str]] = {}
    for cname, cos_v, sp_v in (
        ("K100_base", e4_mean_all, share),
        ("K100_npflag+npobt_mean", e4_mean_all, share * flag_np * flag_obt),
        ("K100_npflag+npobt_zmean", e4_zmean_all, share * flag_np * flag_obt),
    ):
        s1_c = score.terms(
            ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"],
            sw["a"], sw["lambda"], score.Q, n_mol, cosine=cos_v, b=sw["b"],
            n_taxa=col["n_taxa"], organism=0.0, spread=sp_v,
        )["score"]
        sl_c = shortlist.rows(mol, s1_c, col["formula_rank"], 100)
        in_sl_c = np.zeros(len(mol), dtype=bool)
        in_sl_c[sl_c] = True
        ans_in_sl = np.bincount(mol[in_sl_c & is_ans_all], minlength=n_mol) > 0
        hits_by_cfg[cname] = {mols[mi] for mi in np.flatnonzero(ans_in_sl).tolist()}

    base_set = hits_by_cfg["K100_base"]
    live_fix4a = {}
    for cname in ("K100_npflag+npobt_mean", "K100_npflag+npobt_zmean"):
        var_set = hits_by_cfg[cname]
        per_slice = {}
        for sn, sidx in slices.items():
            ms = set(sidx)
            n_s = len(ms)
            b_hit = len(base_set & ms)
            v_hit = len(var_set & ms)
            per_slice[sn] = {
                "n": n_s,
                "base_recall": round(b_hit / max(n_s, 1), 4),
                "variant_recall": round(v_hit / max(n_s, 1), 4),
                "diff": round((v_hit - b_hit) / max(n_s, 1), 4),
                "rescued": len((var_set - base_set) & ms),
                "dropped": len((base_set - var_set) & ms),
            }
        live_fix4a[cname] = per_slice

    # 2. Exact Wave D (`t2_cross`) shortlist + fragments v1/v2 + analogues
    raw_t2 = np.mean(np.stack([c_s67t_t2, c_s67_t2, c_f30_t2]), axis=0)
    cos_t2, without_cos, _ = scorers.fill_missing_cosines(raw_t2, mol, n_mol)
    if without_cos.any():
        cfg, cos_t2 = combiner.no_cosine_rule(cfg, without_cos, cos_t2, mol)
    s1_t2 = score.terms(
        ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"],
        sw["a"], sw["lambda"], score.Q, n_mol, cosine=cos_t2, b=sw["b"],
        n_taxa=col["n_taxa"], organism=0.0, spread=share,
    )["score"]
    short = shortlist.rows(mol, s1_t2, col["formula_rank"], cfg.shortlist, first=None)
    centre = shortlist.centring_weights(mol, short, s1_t2, cfg.centring)

    fspec, of_mol, _ = scorers.query_spectra(spec_path, mols)
    raw_frag_v1, raw_loss_v1, _ = scorers.fragments(
        cand_dir, rows, mol, short, centre, col["formula_key"], fspec, of_mol,
        cfg.shortlist, cfg.eps["frag"], processes, log=lambda *a: None, water=cfg.eps.get("frag_water", 0), rules_v2=False,
    )
    raw_frag_v2, raw_loss_v2, _ = scorers.fragments(
        cand_dir, rows, mol, short, centre, col["formula_key"], fspec, of_mol,
        cfg.shortlist, cfg.eps["frag"], processes, log=lambda *a: None, water=cfg.eps.get("frag_water", 0), rules_v2=True,
    )
    raw_ana, _ = scorers.analogues(
        cand_dir, rows, mol, short, centre, col["formula_key"], keys_np,
        mols, fspec, of_mol, REFERENCE_DIR, hide_noref, None,
        cfg.shortlist, cfg.eps["ana"], processes, log=lambda *a: None, form=cfg.eps.get("ana_form"),
    )

    f_w, l_w, an_w = float(cfg.weights["frag"]), float(cfg.weights["loss"]), float(cfg.weights["ana"])
    frag_s0_all = f_w * raw_frag_v1 + l_w * raw_loss_v1
    frag_s4_all = f_w * raw_frag_v2  # l_w clamped to 0.0 (Fix 2)
    ana_all = an_w * raw_ana

    # Compact exact superset: in_shortlist UNION has_ref UNION top-50 by pfs (exact for top-25!)
    in_short = np.zeros(len(rows), dtype=bool)
    in_short[short] = True
    pfs_e4 = prior + float(cfg.weights["formula"]) * col["formula_llr"] + float(cfg.weights["cosine"]) * np.nan_to_num(e4_mean_all, nan=0.0)
    perm0, _ = score.order(mol, pfs_e4, col["formula_rank"], None, score.CUTOFF)
    pm0 = mol[perm0]
    st0 = np.searchsorted(pm0, np.arange(n_mol))
    rk0 = np.arange(len(perm0)) - st0[pm0] + 1
    in_top50 = np.zeros(len(rows), dtype=bool)
    in_top50[perm0[rk0 <= 50]] = True
    keep = np.flatnonzero(in_short | has_ref | in_top50)

    smis_keep = stage.smiles_of(cand_dir / "candidates.parquet", rows[keep])
    c_a_k = c_a_fe[keep]
    c_b_k = c_b_fe[keep]
    c_s_k = c_s67_fe[keep]
    c_f_k = c_f30_fe[keep]
    mol_k = mol[keep]

    e4_mean_k = (np.nan_to_num(c_a_k, nan=0.0) + np.nan_to_num(c_b_k, nan=0.0) + np.nan_to_num(c_s_k, nan=0.0) + np.nan_to_num(c_f_k, nan=0.0)) / 4.0
    # Compute zscore_mean on full candidates.parquet rows (exact stage.py behavior!) and slice at `keep`
    e4_zmean_k = np.nan_to_num(e4_zmean_all_raw[keep], nan=0.0)

    log(
        f"  [{ds}] pack built: {len(keep):,} kept rows ({int(in_short[keep].sum()):,} shortlist) across {n_mol} mols | "
        f"4-ckpt stds (kept): A={np.nanstd(c_a_k):.4f}, B={np.nanstd(c_b_k):.4f}, s67={np.nanstd(c_s_k):.4f}, f30B={np.nanstd(c_f_k):.4f}"
    )

    return {
        "mols": mols,
        "spec_path": spec_path,
        "hide_noref": hide_noref,
        "hide_twins": hide_twins,
        "mol_arr": mol_k,
        "keys_pa": keys.take(pa.array(keep)),
        "smiles": smis_keep.astype(str),
        "formula_rank": col["formula_rank"][keep].astype(np.int64),
        "formula_key": col["formula_key"][keep].astype(np.uint64),
        "formula_llr": col["formula_llr"][keep].astype(np.float64),
        "prior": prior[keep].astype(np.float64),
        "in_shortlist": in_short[keep],
        "is_ans": is_ans_all[keep],
        "frag_s0": frag_s0_all[keep].astype(np.float64),
        "frag_s4": frag_s4_all[keep].astype(np.float64),
        "ana": ana_all[keep].astype(np.float64),
        "e4_mean": e4_mean_k.astype(np.float64),
        "e4_zmean": e4_zmean_k.astype(np.float64),
        "live_fix4a": live_fix4a,
        "cfg_weights": {k: float(v) for k, v in cfg.weights.items()},
    }


# ---------------------------------------------------------------------------------------------------
# Main locked external run
# ---------------------------------------------------------------------------------------------------

def main() -> None:
    t0 = time.monotonic()
    locked = CV2.verify_dev_locked_for_external(DEV_LOCKED_PATH)
    comb_cfg, comb_sha = scv2.load_config(Path(locked["combiner_v2_path"]), expected_sha256=locked["combiner_v2_sha256"])
    ref_ext = json.loads(WAVE_D_EXT_REF.read_text())

    ref = Reference()
    excl_keys = score.load_excluded_keys(E180_KEYS_PATH)
    rng = np.random.default_rng(0)
    processes = 12
    threads = 16

    report: dict[str, Any] = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "strict_locked_no_casmi_tuning": True,
        "independent_reviewer_pass": "b2e5f282 (PASS SHIP)",
        "locked_candidate": "S4 (0-parameter forensic bug-fix stack)",
        "s4_components": {
            "fix1_formula": "ppm=15.0, timstof_ppm_offset=1.45, formula_rank_mode=window5_prior_ppm, top_high_mw=250",
            "fix2_fragments_and_loss": "loss_weight_floor=0.0, fragment_rules_v2=True (W2-fixed sugar rules)",
            "fix3_ranker_combine": "zscore_mean (0% spectral shrinkage)",
            "fix4a_shortlist": "npflag_before_shortlist=True, npobt_before_shortlist=True at K=100 (measured separately live)",
            "fix4b_glacier_fast": "prepare_dedup + fast_inference=True + memoized to_device (exact FP32 parity < 1e-5)",
            "fix5_e180_library": "e180_library_policy=high_gate, cutoff=0.90, min_matched=4",
            "fix6_glacier_held": "glacier_neg_null_energy=35ev, glacier_ion_loss_mode=legacy",
            "fix7_meta_reranker": "REJECTED / NOT EVALUATED ON EXTERNAL CASMI",
        },
        "combiner_v2_sha256": comb_sha,
        "e180_keys_sha256": file_sha256(E180_KEYS_PATH),
        "datasets": {},
    }

    for ds in EXTERNAL_DATASETS:
        log(f"=== SINGLE LOCKED EXTERNAL CHECK (S4 vs S0 Wave D) on {ds} ===")
        base_df = pd.read_parquet(EXT_SLICE_META_DIR / f"locked_casmi_fe__{ds}.parquet")
        if "case_id" in base_df.columns:
            base_df = base_df.set_index("case_id")
        pop_index = base_df.index
        accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        slices = EFE._external_slices(ds, base_df)

        bundle = build_external_dataset_bundle(ds, ref, accepted, slices, processes=processes)
        mols = bundle["mols"]
        spec_path = bundle["spec_path"]
        mol_arr = bundle["mol_arr"]
        keys_pa = bundle["keys_pa"]
        smis = bundle["smiles"]
        fr = bundle["formula_rank"]
        fk_pack = bundle["formula_key"]
        fllr_v1 = bundle["formula_llr"]
        prior = bundle["prior"]
        in_sl = bundle["in_shortlist"]
        sl_idx = np.flatnonzero(in_sl)
        is_ans = bundle["is_ans"]
        frag_s0 = bundle["frag_s0"]
        frag_s4 = bundle["frag_s4"]
        ana_term = bundle["ana"]
        e4_mean = bundle["e4_mean"]
        e4_zmean = bundle["e4_zmean"]
        a_w = bundle["cfg_weights"]["formula"]
        b_w = bundle["cfg_weights"]["cosine"]
        c_w = bundle["cfg_weights"]["glacier"]

        # Exact GLACIER v2, FLARE v1/v2, ICEBERG matching Wave D bit-for-bit
        spec_r = stage.read_spectra(spec_path, mols, ranker_columns=True)
        sl_smis = smis[sl_idx].tolist()
        regimes = scv2.molecule_regimes_from_spectra(spec_r, len(mols))

        g_col_locked = str(locked["winner_spec"]["glacier_col"])
        assert g_col_locked == "glacier_v2_hybrid", f"expected glacier_v2_hybrid, got {g_col_locked}"
        g_active = CV2._compute_external_glacier_scores(
            g_col_locked, np.full(len(mol_arr), np.nan), spec_path, mols, mol_arr, in_sl,
            smis, {}, locked.get("glacier_pos_sha256"), locked.get("glacier_neg_sha256"), processes=processes,
        )

        comb_ch_set = set(comb_cfg["channels"])
        fl_mode = str(comb_cfg["flare_mode"])
        fl_col_key = "flare_maxsim" if fl_mode == "maxsim" else "flare_score"
        fl_ckpts = [Path(locked["flare_v1_checkpoint"]), Path(locked["flare_v2_checkpoint"])]
        fl_aws = [str(comb_cfg["flare_v1_adduct_weights"]), str(comb_cfg["flare_v2_adduct_weights"])]
        fl_res = score_shortlist_multi(
            fl_ckpts, mol_arr, sl_idx, sl_smis, spec_r, len(mols),
            adduct_weights_tables=fl_aws, pooling="weighted-mean", device="cpu", threads=threads, processes=processes, log=log,
        )
        fl1_sl = fl_res[0][fl_col_key]
        fl2_sl = fl_res[1][fl_col_key]

        ice_sl = None
        if locked.get("iceberg_checkpoint"):
            ice_sl, _ = ice_scorer.score_shortlist(
                Path(locked["iceberg_checkpoint"]), spec_path, mols, mol_arr, sl_idx, sl_smis,
                mode=str(locked.get("iceberg_mode") or "backfill"),
                glacier_scores=g_active,
                instrument=str(locked["iceberg_instrument"]),
                metric=str(locked["iceberg_metric"]),
                entropy_weight=float(locked["iceberg_entropy_weight"]),
                energy_match=bool(locked["iceberg_energy_match"]),
                null_energy=str(locked["iceberg_null_energy"]),
                max_nodes=int(locked["iceberg_max_nodes"]),
                device="cpu", threads=threads, log=log,
            )

        # Fix 1 formula_llr on cached pack
        fllr_f3 = compute_fix3_formula_llr_on_pack(mols, mol_arr, fk_pack, fllr_v1, spec_path, processes=processes)

        # Fix 5: e180 high_gate (0.90, min_matched=4) library matching on noref & twins
        key_index = ref.key_index(keys_pa)
        e180_mask = score.mask_excluded_keys(keys_pa, excl_keys)
        spec_lib = stage.read_spectra(spec_path, mols)
        per_cand_mm = np.where(e180_mask, 4, 2).astype(np.int64)
        cut_hg = np.where(e180_mask, 0.90, 0.70)

        libs_s4: dict[str, dict[str, Any]] = {}
        e180_promo_stats: dict[str, dict[str, int]] = {}
        for hk, hide_p in (("noref", bundle["hide_noref"]), ("twins", bundle["hide_twins"])):
            hidden, _ = stage.read_hide(hide_p, mols, ref)
            l_off, _, _, _ = stage.library_matches(
                ref, mol_arr, key_index, spec_lib, hidden, log=lambda *a: None,
                metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR, min_matched_peaks=2,
            )
            l_hg, _, _, _ = stage.library_matches(
                ref, mol_arr, key_index, spec_lib, hidden, log=lambda *a: None,
                metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR, min_matched_peaks=2,
                per_candidate_min_matched=per_cand_mm,
            )
            prom_off = np.isfinite(l_off) & (l_off >= 0.70)
            prom_hg = np.isfinite(l_hg) & (l_hg >= cut_hg)
            e180_promo_stats[hk] = {
                "off_e180_true": int((prom_off & e180_mask & is_ans).sum()),
                "off_e180_false": int((prom_off & e180_mask & (~is_ans)).sum()),
                "hg_e180_true": int((prom_hg & e180_mask & is_ans).sum()),
                "hg_e180_false": int((prom_hg & e180_mask & (~is_ans)).sum()),
                "real_promo": int((prom_off & (~e180_mask)).sum()),
            }
            libs_s4[hk] = {"off": l_off, "hg": l_hg, "cut_hg": cut_hg}

        # Score S0 (Wave D 0.476) vs S4 (locked 0-parameter stack) — plus step-by-step attribution S1..S4
        def _build_tot(fllr_v, rk_v, frag_v):
            frozen_pf = prior + a_w * fllr_v
            fla_v = frag_v + ana_term
            has_fla_ch = "frag_loss_ana" in comb_ch_set
            anchor = CV2.compute_mean_anchor_spectral(rk_v[sl_idx], g_active[sl_idx], fla_v[sl_idx] if has_fla_ch else None, b_w=b_w, c_w=c_w)
            ch_v = {"ranker": rk_v[sl_idx], "glacier": g_active[sl_idx], "flare_v1": fl1_sl, "flare_v2": fl2_sl}
            if has_fla_ch:
                ch_v["frag_loss_ana"] = fla_v[sl_idx]
            if ice_sl is not None:
                ch_v["iceberg"] = ice_sl
            new_sp, st_cv2 = scv2.apply_combiner(comb_cfg, mol_arr, sl_idx, len(mols), ch_v, anchor, regimes)
            tot = frozen_pf + b_w * rk_v
            tot[sl_idx] = frozen_pf[sl_idx] + (0.0 if has_fla_ch else fla_v[sl_idx]) + new_sp
            return tot, st_cv2

        tot_s0, st_s0 = _build_tot(fllr_v1, e4_mean, frag_s0)
        tot_s1, _ = _build_tot(fllr_f3, e4_mean, frag_s0)
        tot_s2, _ = _build_tot(fllr_f3, e4_mean, frag_s4)
        tot_s3, st_s4 = _build_tot(fllr_f3, e4_zmean, frag_s4)

        eval_s0 = {
            "nolib": rank_with_cutoff(mol_arr, mols, tot_s0, fr, is_ans, pop_index, lib_v=None),
            "noref": rank_with_cutoff(mol_arr, mols, tot_s0, fr, is_ans, pop_index, lib_v=libs_s4["noref"]["off"], cutoff=0.70),
            "twins": rank_with_cutoff(mol_arr, mols, tot_s0, fr, is_ans, pop_index, lib_v=libs_s4["twins"]["off"], cutoff=0.70),
        }
        # STRICT PARITY CHECK: S0 MUST reproduce combiner_v2_external.json bit-for-bit across all key slices!
        ref_ds = ref_ext["datasets"][ds]["comparisons"]
        for cond in ("nolib", "noref", "twins"):
            for check_sn in [k for k in ("all", "unseen_all", "key172", "pubchem_201") if k in slices]:
                got_v = round(float(eval_s0[cond][1].reindex(slices[check_sn]).mean()), 4)
                want_v = float(ref_ds[cond]["vs_W1_t2"][check_sn]["variant"])
                assert abs(got_v - want_v) <= 0.0002, (
                    f"S0 reproduction mismatch on {ds} {cond} {check_sn}: got={got_v}, want={want_v}"
                )
            log(f"  [{ds}] VERIFIED S0 ({cond}) exact parity vs combiner_v2_external.json across all key slices!")

        eval_s4 = {
            "nolib": rank_with_cutoff(mol_arr, mols, tot_s3, fr, is_ans, pop_index, lib_v=None),
            "noref": rank_with_cutoff(mol_arr, mols, tot_s3, fr, is_ans, pop_index, lib_v=libs_s4["noref"]["hg"], cutoff=libs_s4["noref"]["cut_hg"]),
            "twins": rank_with_cutoff(mol_arr, mols, tot_s3, fr, is_ans, pop_index, lib_v=libs_s4["twins"]["hg"], cutoff=libs_s4["twins"]["cut_hg"]),
        }

        eval_steps = {
            "S1_+fix1_formula": {
                "nolib": rank_with_cutoff(mol_arr, mols, tot_s1, fr, is_ans, pop_index, lib_v=None),
                "noref": rank_with_cutoff(mol_arr, mols, tot_s1, fr, is_ans, pop_index, lib_v=libs_s4["noref"]["off"], cutoff=0.70),
                "twins": rank_with_cutoff(mol_arr, mols, tot_s1, fr, is_ans, pop_index, lib_v=libs_s4["twins"]["off"], cutoff=0.70),
            },
            "S2_+fix2_l0_fragv2": {
                "nolib": rank_with_cutoff(mol_arr, mols, tot_s2, fr, is_ans, pop_index, lib_v=None),
                "noref": rank_with_cutoff(mol_arr, mols, tot_s2, fr, is_ans, pop_index, lib_v=libs_s4["noref"]["off"], cutoff=0.70),
                "twins": rank_with_cutoff(mol_arr, mols, tot_s2, fr, is_ans, pop_index, lib_v=libs_s4["twins"]["off"], cutoff=0.70),
            },
            "S3_+fix3_zscore_mean": {
                "nolib": rank_with_cutoff(mol_arr, mols, tot_s3, fr, is_ans, pop_index, lib_v=None),
                "noref": rank_with_cutoff(mol_arr, mols, tot_s3, fr, is_ans, pop_index, lib_v=libs_s4["noref"]["off"], cutoff=0.70),
                "twins": rank_with_cutoff(mol_arr, mols, tot_s3, fr, is_ans, pop_index, lib_v=libs_s4["twins"]["off"], cutoff=0.70),
            },
            "S4_+fix5_e180_highgate": eval_s4,
        }

        s4_vs_s0 = {}
        step_attr = {}
        for cond in ("nolib", "noref", "twins"):
            s4_vs_s0[cond] = {
                sn: paired_stats(
                    eval_s0[cond][1].reindex(sidx).to_numpy(float),
                    eval_s4[cond][1].reindex(sidx).to_numpy(float),
                    eval_s0[cond][0].reindex(sidx).to_numpy(float),
                    eval_s4[cond][0].reindex(sidx).to_numpy(float),
                    rng,
                )
                for sn, sidx in slices.items()
            }
            step_attr[cond] = {
                st_name: {
                    sn: paired_stats(
                        eval_s0[cond][1].reindex(sidx).to_numpy(float),
                        ev[cond][1].reindex(sidx).to_numpy(float),
                        eval_s0[cond][0].reindex(sidx).to_numpy(float),
                        ev[cond][0].reindex(sidx).to_numpy(float),
                        rng,
                    )
                    for sn, sidx in slices.items()
                    if sn in ("all", "unseen_all", "key172", "pubchem_201")
                }
                for st_name, ev in eval_steps.items()
            }

        for cond in ("nolib", "noref", "twins"):
            keys_show = [k for k in ("key172", "pubchem_201", "unseen_all", "all") if k in slices]
            msg = " | ".join(
                f"{k}={s4_vs_s0[cond][k]['base']:.4f}->{s4_vs_s0[cond][k]['variant']:.4f}({s4_vs_s0[cond][k]['diff']:+.4f} [{s4_vs_s0[cond][k]['ci95'][0]:+.4f},{s4_vs_s0[cond][k]['ci95'][1]:+.4f}])"
                for k in keys_show
            )
            log(f"  [EXTERNAL {ds} {cond:5s}] S4 vs S0: {msg}")
        log(f"  [EXTERNAL {ds} e180_promo]: {e180_promo_stats}")

        # LIVE additive Fix 1 formula recall & Fix 4a shortlist recall (strictly separated!)
        log(f"  [{ds}] Running LIVE additive Fix 1 formula enumeration + ranking...")
        live_fix1 = run_live_fix1_formula_external(ds, spec_path, accepted, slices, processes=processes)
        for sn in [k for k in ("key172", "pubchem_201", "unseen_all", "all") if k in live_fix1]:
            r = live_fix1[sn]
            log(f"    [LIVE Fix 1 {ds} {sn:11s}] Gate3 {r['gate3_legacy']:.4f}->{r['gate3_fix3']:.4f} (+{r['gate3_rescued']}/-{r['gate3_dropped']}) | Top1F {r['top1_formula_legacy']:.4f}->{r['top1_formula_fix3']:.4f} (+{r['top1_formula_gained']}/-{r['top1_formula_lost']})")

        live_fix4a = bundle["live_fix4a"]
        for cname, smap in live_fix4a.items():
            for sn in [k for k in ("key172", "pubchem_201", "unseen_all", "all") if k in smap]:
                r = smap[sn]
                log(f"    [LIVE Fix 4a {ds} {cname:23s} {sn:11s}] rec {r['base_recall']:.4f}->{r['variant_recall']:.4f} ({r['diff']:+.4f}, +{r['rescued']}/-{r['dropped']})")

        report["datasets"][ds] = {
            "slice_counts": {k: int(len(v)) for k, v in slices.items()},
            "s0_combiner_v2_stats": st_s0,
            "s4_combiner_v2_stats": st_s4,
            "e180_promotion_counts": e180_promo_stats,
            "cached_shortlist_s4_vs_s0": s4_vs_s0,
            "cached_shortlist_step_attribution_vs_s0": step_attr,
            "live_additive_fix1_formula": live_fix1,
            "live_additive_fix4a_shortlist_k100": live_fix4a,
        }

    report["total_seconds"] = round(time.monotonic() - t0, 1)
    out_p = RESULTS_DIR / "s4_external.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    log(f"LOCKED EXTERNAL EVALUATION COMPLETE in {report['total_seconds']} s -> {out_p}")


if __name__ == "__main__":
    main()
