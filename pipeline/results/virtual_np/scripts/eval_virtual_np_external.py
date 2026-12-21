"""Step 4: ONE Locked External Check of Virtual NPs (Class-3) on CASMI 2022 transfer & CASMI 2017.

STRICT EVALUATION DISCIPLINE (AGENTS.md):
  - Runs ONCE strictly with the dev-folds-0-4 locked Virtual NP configuration:
      * 57 curated biosynthetic SMIRKS reactions (`CURATED_REACTIONS`)
      * top_formulas=3, max_parents_per_delta=20, max_virtual_per_formula=120, max_virtual_per_mol=180
      * virtual_q=0.04, virtual_n_floor=150.0, virtual_np_weight=0.5654, virtual_route_weight=1.5
      * virtual_shortlist_cap=20, virtual_margin_gate=6.0, zero known eviction, 1e-12 centring weight,
        FLARE shift_mask=~is_virtual[short], hard zero library inheritance.
  - ZERO tuning, ZERO refitting, ZERO threshold changes on CASMI.
  - Evaluates on the exact Wave 3 W1_t2 + FLARE stack (0.473 public board champion) under:
      * nolib
      * S5 (fragment_max/entropy, noref & twins)
      * Fix 1 (continuous library w=15, fl=0.75, min_matched=3, ma=0, e180, noref & twins)
  - Measures BOTH:
      1. Normal Class-1/2 zero-harm check on CASMI 2022 transfer (key172, pubchem_201, unseen_all, all_468)
         and CASMI 2017 (all_164, unseen_49), with paired 95% bootstrap CIs and baseline parity assertions.
      2. Honest Simulated Class-3 Leave-One-Out (true answer masked out of index.arrow, parents, known pool,
         known shortlist centring, and library/analogue hide_noref) on CASMI 2022 key172 (172) and
         CASMI 2017 (all_164 & unseen_49), plus single-parent PAR1 stress MRR@25.

Writes:
  pipeline/results/virtual_np/virtual_np_external.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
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
from pipeline.flare import scorer as flare_scorer  # noqa: E402
from pipeline.formula_rank.stage import sha256  # noqa: E402
from pipeline.formula_to_isomer import virtual_np as vnp  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.glacier._chem import normalize_smiles  # noqa: E402
from pipeline.isomer_rank import (  # noqa: E402
    analogue as A,
    analogue_term,
    annotation_kind,
    combiner,
    contrastive,
    cosine_cache,
    fragment_term,
    score,
    scorers,
    shortlist,
    simulated,
    stage,
    structure_prior,
)
from pipeline.isomer_rank import weights as W  # noqa: E402
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.pos_energy.scripts.prepare_eval_packs import resolve_cosine_cache  # noqa: E402

EXTERNAL_DATASETS = ("casmi2022_transfer", "casmi2017")
DEFAULT_SET = "ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"

CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
EXTRA_GLACIER_STORE = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/glacier/cache/MH_35eV")
EXP0_BUILD = Path("/home/dean/mass-spec-exp-pos-energy/build/pos_energy")
W1_S3_STORES = Path("/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack/stores/s3_arm3/timsTOF")
W1_NEG_DELTA = Path("/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack/stores/s2_neg_delta/s2_neg_delta_sims.parquet")
EXP3_NEG_CASMI = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/downstream/casmi_s2neg_sims.parquet")
EXP3_NEG_DEV = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/downstream/dev_unseen_s2neg_sims.parquet")
RV2_GLACIER_CACHE = Path("/home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/glacier_cache/MH_35eV")
EXT_BASELINE_DIR = Path("/home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/wave1_stack")
E180_KEYS_PATH = Path("/home/dean/mass-spec-exp-wave2-listnet/build/wave2_listnet/e180_only_keys.npy")

RANKER_DIR = INPUTS / "isomer_rank" / "ranker"
CKPT_S3_ARM3 = INPUTS / "glacier" / "s3_arm3.pt"
CKPT_S2_NEG = INPUTS / "glacier" / "s2_neg.pt"
FLARE_CKPT = INPUTS / "flare" / "flare_v1_last.pt"
INDEX_DIR = INPUTS / "formula_to_isomer" / "index"

# Locked dev-folds-0-4 Virtual NP config (identical to production defaults)
LOCKED_VNP = {
    "n_reactions": len(vnp.CURATED_REACTIONS),
    "top_formulas": 3,
    "max_parents_per_delta": 20,
    "max_virtual_per_formula": 120,
    "max_virtual_per_mol": 180,
    "virtual_q": score.VIRTUAL_Q,
    "virtual_n_floor": score.VIRTUAL_N_FLOOR,
    "virtual_np_weight": score.VIRTUAL_NP_WEIGHT,
    "virtual_route_weight": score.VIRTUAL_ROUTE_WEIGHT,
    "virtual_shortlist_cap": score.VIRTUAL_SHORTLIST_CAP,
    "virtual_margin_gate": score.VIRTUAL_MARGIN_GATE,
}

# Locked Wave 3 FLARE + Fix 1 params
FLARE_W, FLARE_SCALE, FLARE_RENORM = 0.50, 1.7380, 1.1110
FIX1_W, FIX1_FL, FIX1_MA = 15.0, 0.75, 0.0

CUT = 25
BOOT = 10000

BUILD_VNP = OUT / "virtual_np"
OUT_JSON = ROOT / "pipeline" / "results" / "virtual_np" / "virtual_np_external.json"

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


def _gen_ext_chunk(args):
    """Generate virtual candidates for a chunk of molecules.
    When `loo_mask` is True for a molecule, its `true_keys` are removed from `known_keys_at` and passed to
    `mask_parent_keys` (100% honest Class-3 leave-one-out). Normal rows are the exact subset with `not is_answer`."""
    items, top_f, max_p, max_vf, max_vm = args
    assert _W_CACHE is not None
    rows = []
    for mid, fks, frs, llrs, true_keys, known_excl, do_loo in items:
        tks = frozenset(true_keys)
        excl = frozenset(known_excl) - tks if do_loo else frozenset(known_excl)
        saved = {}
        if do_loo and tks:
            for fk in fks:
                kk = _W_CACHE.known_keys_at(int(fk))
                if kk & tks:
                    saved[int(fk)] = kk
                    _W_CACHE._known_keys[int(fk)] = kk - tks
        cands = vnp.generate_for_molecule(
            fks, frs, llrs, _W_CACHE,
            top_formulas=top_f, max_parents_per_delta=max_p,
            max_virtual_per_formula=max_vf, max_virtual_per_mol=max_vm,
            exclude_keys=excl, mask_parent_keys=tks if do_loo else None,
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
                "best_reaction": c.best_reaction,
                "is_answer": c.key in tks,
            })
    return rows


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


def _paired_summary(rr_base: pd.Series, rr_var: pd.Series, p_base: pd.Series, p_var: pd.Series, rng: np.random.Generator) -> dict[str, Any]:
    a = rr_base.to_numpy(np.float64)
    b = rr_var.to_numpy(np.float64)
    x = b - a
    if len(x) == 0:
        return {"molecules": 0}
    if np.all(np.abs(x) <= 1e-15):
        ci = [0.0, 0.0]
    else:
        boot = rng.choice(x, (BOOT, len(x))).mean(1)
        ci = [round(float(np.quantile(boot, 0.025)), 5), round(float(np.quantile(boot, 0.975)), 5)]
    return {
        "molecules": int(len(x)),
        "base": round(float(a.mean()), 5),
        "variant": round(float(b.mean()), 5),
        "difference": round(float(x.mean()), 5),
        "interval": ci,
        "better": int((x > 1e-12).sum()),
        "worse": int((x < -1e-12).sum()),
        "first_place_base": int((p_base == 1).sum()),
        "first_place_variant": int((p_var == 1).sum()),
    }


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
    return slices


def _load_t2_pack_with_s1(ds: str, accepted: dict[str, set[str]], processes: int) -> tuple[pd.DataFrame, dict[str, float], dict[str, float]]:
    """Load exact `t2_cross` pack plus exact per-molecule `max_known_s1` (normal and LOO-answer-excluded)."""
    inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
    cand_dir = Path(inp["candidates"])
    dfp = pq.read_table(EXP0_BUILD / "packs" / "t2_cross" / f"{ds}.parquet").to_pandas()

    mols = sorted(dfp["molecule_id"].unique().tolist())
    orig_rows = dfp["orig_row"].to_numpy(np.int64)
    cfg = combiner.configure(DEFAULT_SET, mols, score.Q, log=lambda *a: None)
    sw = cfg.shortlist_weights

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
    # Shortlist score s1 (exact production: np_before_shortlist=True, npflag_before_shortlist=False)
    table = cfg.ranker.get("adduct_weights_table")
    pooling = cfg.ranker["pooling"]
    cos_all_parts = []
    for rn in ("sim67", "sim67_timstof", "final30B"):
        cp = resolve_cosine_cache(rn, ds)
        cos_all_parts.append(np.nan_to_num(cosine_cache.Cache(cp).combine(table, pooling=pooling)[rows].astype(np.float64), nan=0.0))
    t2_all = np.mean(np.stack(cos_all_parts), axis=0)
    s1_all = score.terms(
        ann, ms, col["formula_llr"], col["pmid_count"], col["patent_count"],
        sw["a"], sw["lambda"], score.Q, len(tcodes), cosine=t2_all, b=sw["b"],
        n_taxa=col["n_taxa"], organism=0.0, spread=share,
    )["score"]

    # Exact per-molecule max_known_s1 (Normal and LOO-answer-excluded)
    ks_list = ks.to_pylist()
    is_ans_all = np.array([k in accepted.get(mols[int(mi)], ()) for mi, k in zip(ms.tolist(), ks_list)], dtype=bool)
    max_s1_norm = np.full(len(mols), -np.inf, np.float64)
    np.maximum.at(max_s1_norm, ms, s1_all)
    max_s1_loo = np.full(len(mols), -np.inf, np.float64)
    np.maximum.at(max_s1_loo, ms[~is_ans_all], s1_all[~is_ans_all])

    idx_in = np.searchsorted(rows, orig_rows)
    assert (rows[idx_in] == orig_rows).all()
    dfp["formula_key"] = col["formula_key"][idx_in].astype(np.uint64)
    dfp["prior"] = pr_all[idx_in].astype(np.float64)
    dfp["formula_llr"] = col["formula_llr"][idx_in].astype(np.float64)
    dfp["t2_ens"] = t2_all[idx_in].astype(np.float64)
    dfp["s1_known"] = s1_all[idx_in].astype(np.float64)
    return dfp, {m: float(v) for m, v in zip(mols, max_s1_norm)}, {m: float(v) for m, v in zip(mols, max_s1_loo)}


def _compute_known_glacier_and_libs(
    ds: str,
    dfp: pd.DataFrame,
    ref: Reference,
    neg_master: dict,
    s3_sha: str,
    rel_sha: str,
    e180_keys: np.ndarray | None,
    processes: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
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
    for ev in sorted(need_pos_es):
        etag = f"e{int(round(ev))}"
        got = simulated.store_lookup([W1_S3_STORES / etag], pos_smis, glacier_sha256=s3_sha, adduct="[M+H]+", energy=ev, instrument="timsTOF")
        for s in (pos_smis - set(got)):
            got[s] = rel_sims.get(s, empty_sim)
        pos_sims[ev] = got

    gs_map = {s: normalize_smiles(s) for s in neg_smis}
    neg_by_key, _ = _build_neg_sims_by_key(want_neg, neg_master, gs_map)

    g_sel = simulated.routed_cosines(
        mol_arr[sel], sm_sel, spectra_routed, pos_sims, {},
        processes=processes, metric="hybrid", metric_scope="all", entropy_weight=0.5,
        neg_sims_by_key=neg_by_key,
    )
    glacier_hyb = np.full(len(dfp), np.nan, dtype=np.float64)
    glacier_hyb[sel] = g_sel

    spec_lib = stage.read_spectra(spectra_path, mols)
    key_index = ref.key_index(keys)
    is_e180 = score.mask_excluded_keys(keys, e180_keys) if e180_keys is not None else np.zeros(len(keys), dtype=bool)
    libs: dict[str, np.ndarray] = {}
    for cond in ("twins", "noref"):
        hidden, _ = stage.read_hide(_hide_path(ds, cond), mols, ref)
        for mm, tag in ((2, "k2"), (3, "k3")):
            lib_any, _, _, _ = stage.library_matches(
                ref, mol_arr, key_index, spec_lib, hidden, log=lambda *a: None,
                metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR, min_matched_peaks=mm,
            )
            libs[f"{cond}_{tag}_raw"] = lib_any
            lib_e = lib_any.copy()
            lib_e[is_e180] = np.nan
            libs[f"{cond}_{tag}_e180"] = lib_e
    return glacier_hyb, libs


def _rank_combined(
    mol_arr: np.ndarray,
    mols: list[str],
    tot_scores: np.ndarray,
    fr: np.ndarray,
    is_ans: np.ndarray,
    is_virt: np.ndarray,
    pop_index: pd.Index,
    lib_v: np.ndarray | None = None,
    cutoff: float = score.CUTOFF,
) -> tuple[pd.Series, pd.Series, dict[str, int]]:
    perm, _ = score.order(mol_arr, np.nan_to_num(tot_scores, nan=-1e9), fr, lib_v, cutoff)
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, np.arange(len(mols)))
    ends = np.r_[starts[1:], len(perm)]
    place = {}
    v_in_top25 = 0
    v_at_top1 = 0
    for mi, mid in enumerate(mols):
        a_i, b_i = int(starts[mi]), int(ends[mi])
        top_rows = perm[a_i : min(b_i, a_i + CUT)]
        pv = np.nan
        for k_i, r_i in enumerate(top_rows):
            if is_ans[r_i]:
                pv = float(k_i + 1)
                break
        place[mid] = pv
        if len(top_rows):
            if is_virt[top_rows].any():
                v_in_top25 += 1
            if is_virt[top_rows[0]]:
                v_at_top1 += 1
    ps = pd.Series(place).reindex(pop_index)
    rr = (1.0 / ps.where(ps <= CUT)).fillna(0.0)
    return ps, rr, {"mols_with_virt_in_top25": v_in_top25, "mols_with_virt_at_top1": v_at_top1}


def _select_vshort(
    vdf: pd.DataFrame,
    v_prior: np.ndarray,
    max_known_s1_map: dict[str, float],
    a_w: float,
    b_w: float,
    row_mask: np.ndarray,
) -> np.ndarray:
    """Exact production margin-gated virtual shortlist selector (matches isomer_rank/stage.py)."""
    out = np.zeros(len(vdf), dtype=bool)
    idx = np.flatnonzero(row_mask)
    if len(idx) == 0:
        return out
    mids = vdf["molecule_id"].to_numpy(object)[idx]
    uniq_m, m_code = np.unique(mids, return_inverse=True)
    m_code = m_code.ravel().astype(np.int64)
    s1_v = (
        v_prior[idx]
        + a_w * vdf["formula_llr"].to_numpy(np.float64)[idx]
        + b_w * np.nan_to_num(vdf["t2_ens"].to_numpy(np.float64)[idx], nan=0.0)
    )
    mx_k = np.array([max_known_s1_map.get(str(m), -np.inf) for m in uniq_m], np.float64)
    m_max = mx_k[m_code]
    gate = LOCKED_VNP["virtual_margin_gate"]
    pass_gate = (~np.isfinite(m_max)) | (s1_v >= m_max - gate)
    if pass_gate.any() and LOCKED_VNP["virtual_shortlist_cap"] > 0:
        gv = idx[pass_gate]
        fr_g = vdf["formula_rank"].to_numpy(np.int64)[gv]
        sv_loc = shortlist.rows(m_code[pass_gate], s1_v[pass_gate], fr_g, LOCKED_VNP["virtual_shortlist_cap"])
        out[gv[sv_loc]] = True
    return out


def _loo_metrics(ps: pd.Series, rr: pd.Series, gen_hits: set[str], sl_hits: set[str], idx_slice: pd.Index) -> dict[str, Any]:
    ps_s = ps.reindex(idx_slice)
    rr_s = rr.reindex(idx_slice)
    mids = set(idx_slice.tolist())
    n = len(idx_slice)
    return {
        "molecules": int(n),
        "gen_recall": round(len(gen_hits & mids) / max(n, 1), 4),
        "gen_hits": int(len(gen_hits & mids)),
        "shortlist_recall": round(len(sl_hits & mids) / max(n, 1), 4),
        "shortlist_hits": int(len(sl_hits & mids)),
        "mrr25": round(float(rr_s.mean()), 5),
        "top1": int((ps_s == 1).sum()),
        "top1_rate": round(float((ps_s == 1).mean()), 4),
        "top5": int((ps_s <= 5).sum()),
        "top5_rate": round(float((ps_s <= 5).mean()), 4),
        "top25": int((ps_s <= 25).sum()),
        "top25_rate": round(float((ps_s <= 25).mean()), 4),
    }


def main() -> None:
    t_all = time.time()
    n_procs = min(24, os.cpu_count() or 1)
    n_threads = 16
    log(f"=== ONE LOCKED EXTERNAL CHECK: Virtual NP (Class-3) on CASMI 2022 & CASMI 2017 ===")
    log(f"Locked config: {json.dumps(LOCKED_VNP)}")

    cfg = combiner.configure(DEFAULT_SET, ["dummy"], score.Q, log=lambda *a: None)
    a_w = float(cfg.weights["formula"])
    b_w = float(cfg.weights["cosine"])
    c_w = float(cfg.weights["glacier"])
    f_w = float(cfg.weights["frag"])
    l_w = float(cfg.weights["loss"])
    an_w = float(cfg.weights["ana"])
    sw = cfg.shortlist_weights
    a_sl, b_sl = float(sw["a"]), float(sw["b"])
    table_aw = cfg.ranker.get("adduct_weights_table")
    pooling = cfg.ranker["pooling"]

    ref = Reference()
    aidx = A.AnalogueIndex(ref, log=lambda *a: None)
    st_ana = A.Structures()
    neg_master = _load_casmi_neg_sims()
    s3_sha = sha256(CKPT_S3_ARM3)
    rel_sha = W.COMBINER["ranker-glacier"]["glacier_sha256"]
    e180_keys = score.load_excluded_keys(E180_KEYS_PATH) if E180_KEYS_PATH.is_file() else None
    rankers = [
        contrastive.Ranker(RANKER_DIR / fn, threads=n_threads, expected_sha256=sh, log=lambda *a: None)
        for fn, sh in zip(cfg.ranker["ranker_files"], cfg.ranker["ranker_sha256s"])
    ]
    rng = np.random.default_rng(0)

    report: dict[str, Any] = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "strict_locked_no_casmi_tuning": True,
        "locked_virtual_np_config": LOCKED_VNP,
        "stack": {
            "weight_set": DEFAULT_SET,
            "flare_checkpoint": str(FLARE_CKPT),
            "flare_params": {"weight": FLARE_W, "scale": FLARE_SCALE, "renorm": FLARE_RENORM, "mode": "combined"},
            "glacier_pos": str(CKPT_S3_ARM3),
            "glacier_neg": str(CKPT_S2_NEG),
            "fix1_params": {"lib_weight": FIX1_W, "lib_floor": FIX1_FL, "min_matched": 3, "multi_adduct_bonus": FIX1_MA, "e180": True},
        },
        "datasets": {},
    }

    for ds in EXTERNAL_DATASETS:
        t_ds = time.time()
        log(f"\n==================== {ds} ====================")
        base_df = pd.read_parquet(EXT_BASELINE_DIR / f"ext_casmi_clean_w1__{ds}.parquet")
        if "case_id" in base_df.columns:
            base_df = base_df.set_index("case_id")
        pop_index = base_df.index
        accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        slices = _external_slices(ds, base_df)
        loo_slice_name = "key172" if ds == "casmi2022_transfer" else "all"
        loo_mids = set(slices[loo_slice_name].tolist())

        inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
        cand_dir = Path(inp["candidates"])
        spec_path = Path(inp["spectra"])
        hide_noref = _hide_path(ds, "noref")

        # 1. Load known t2_cross pack + exact production s1 + W1 routed GLACIER + libraries
        df_k, max_s1_norm, max_s1_loo = _load_t2_pack_with_s1(ds, accepted, n_procs)
        g_k, libs_k = _compute_known_glacier_and_libs(ds, df_k, ref, neg_master, s3_sha, rel_sha, e180_keys, n_procs)

        mols_k = sorted(df_k["molecule_id"].unique().tolist())
        mp_k = {m: i for i, m in enumerate(mols_k)}
        mol_arr_k = df_k["molecule_id"].map(mp_k).to_numpy(np.int64)
        fr_k = df_k["formula_rank"].to_numpy(np.int64)
        in_sl_k = df_k["in_shortlist"].to_numpy(bool)
        sl_idx_k = np.flatnonzero(in_sl_k)
        is_ans_k = np.array([k in accepted.get(m, ()) for m, k in zip(df_k["molecule_id"].tolist(), df_k["key"].tolist())], dtype=bool)
        g_term_k = np.where(np.isfinite(g_k), c_w * g_k, 0.0)

        # Verify exact W1 baseline parity before FLARE!
        pfs_w1 = df_k["prior"].to_numpy(np.float64) + a_w * df_k["formula_llr"].to_numpy(np.float64) + b_w * df_k["t2_ens"].to_numpy(np.float64)
        tot_w1 = ((pfs_w1 + g_term_k) + df_k["frag"].to_numpy(np.float64)) + df_k["ana"].to_numpy(np.float64)
        parity = {}
        for cnd, lkey, rcol in (
            ("nolib", None, "rr_W1_t2_ae_ts_nolib"),
            ("twins", "twins_k2_raw", "rr_W1_t2_ae_ts_twins_fmax_ent"),
            ("noref", "noref_k2_raw", "rr_W1_t2_ae_ts_noref_fmax_ent"),
        ):
            _, rr_chk, _ = _rank_combined(mol_arr_k, mols_k, tot_w1, fr_k, is_ans_k, np.zeros(len(df_k), bool), pop_index,
                                          lib_v=None if lkey is None else libs_k[lkey])
            diff = float(np.max(np.abs(rr_chk.to_numpy() - base_df[rcol].to_numpy())))
            parity[f"W1_{cnd}_max_abs_rr_diff"] = diff
            assert diff < 1e-6, f"[{ds}] W1 baseline parity failed on {cnd}: {diff}"
        log(f"[{ds}] W1 baseline parity verified: {parity}")

        # 2. Generate locked Virtual NP candidates across ALL molecules (LOO-unmasked on loo_mids; normal = ~is_answer)
        t_gen = time.time()
        ftbl = pq.read_table(cand_dir / "formulas.parquet", columns=["molecule_id", "formula_key", "formula_rank", "formula_llr"]).to_pandas()
        known_keys_by_mol = df_k.groupby("molecule_id")["key"].agg(set).to_dict()
        gen_items = []
        for mid in mols_k:
            sub = ftbl[ftbl["molecule_id"] == mid].sort_values("formula_rank")
            if len(sub) == 0:
                continue
            lim = min(len(sub), LOCKED_VNP["top_formulas"])
            gen_items.append((
                mid,
                [int(x) for x in sub["formula_key"].iloc[:lim].tolist()],
                [int(x) for x in sub["formula_rank"].iloc[:lim].tolist()],
                [float(x) for x in sub["formula_llr"].iloc[:lim].tolist()],
                sorted(accepted.get(mid, set())),
                known_keys_by_mol.get(mid, set()),
                mid in loo_mids,
            ))
        n_chunks = min(len(gen_items), n_procs * 3)
        csize = max(1, (len(gen_items) + n_chunks - 1) // n_chunks)
        chunks = [gen_items[i : i + csize] for i in range(0, len(gen_items), csize)]
        v_rows = []
        with ProcessPoolExecutor(max_workers=min(n_procs, len(chunks)), mp_context=get_context("spawn"),
                                 initializer=_init_gen_worker, initargs=(str(INDEX_DIR),)) as ex:
            futs = [
                ex.submit(_gen_ext_chunk, (ch, LOCKED_VNP["top_formulas"], LOCKED_VNP["max_parents_per_delta"],
                                           LOCKED_VNP["max_virtual_per_formula"], LOCKED_VNP["max_virtual_per_mol"]))
                for ch in chunks
            ]
            for fut in as_completed(futs):
                v_rows.extend(fut.result())
        vdf = pd.DataFrame(v_rows).sort_values(["molecule_id", "formula_rank", "key"]).reset_index(drop=True)
        gen_s = time.time() - t_gen
        gen_hits_set = set(vdf.loc[vdf["is_answer"], "molecule_id"].unique().tolist())
        gen_hits_fr1 = set(vdf.loc[vdf["is_answer"] & (vdf["formula_rank"] == 1), "molecule_id"].unique().tolist())
        log(f"[{ds}] Generated {len(vdf):,} virtual candidates across {vdf['molecule_id'].nunique()}/{len(mols_k)} mols in {gen_s:.1f}s "
            f"(LOO gen hits on {loo_slice_name}: {len(gen_hits_set & loo_mids)}/{len(loo_mids)} = {100*len(gen_hits_set & loo_mids)/len(loo_mids):.1f}%, "
            f"FR1={len(gen_hits_fr1 & loo_mids)}/{len(loo_mids)})")

        # 3. Score ALL virtual candidates with RDKit NP_Score and 3-checkpoint t2_ens
        t1 = time.time()
        v_smis = vdf["smiles"].tolist()
        v_np = structure_prior.columns(v_smis, processes=n_procs, sa=False)[:, 0].astype(np.float64)
        vdf["np_score"] = v_np

        v_mols = sorted(vdf["molecule_id"].unique().tolist())
        v_pos = {m: i for i, m in enumerate(v_mols)}
        v_mol_arr = vdf["molecule_id"].map(v_pos).to_numpy(np.int64)
        spec_r = stage.read_spectra(spec_path, mols_k, ranker_columns=True)
        spec_r_v = stage.read_spectra(spec_path, v_mols, ranker_columns=True)
        uniq_vsmis, inv_vsmi = np.unique(vdf["smiles"].to_numpy(object), return_inverse=True)
        res_r = contrastive.cosines_of_several(
            rankers, v_mol_arr, inv_vsmi.astype(np.int64),
            lambda codes: uniq_vsmis[np.asarray(codes, np.int64)].tolist(),
            spec_r_v, len(v_mols), table_aw, processes=n_procs, log=lambda *a: None, pooling=pooling,
        )
        v_t2 = np.mean(np.stack([np.asarray(x["cosine"], np.float64) for x in res_r]), axis=0)
        vdf["t2_ens"] = v_t2
        log(f"[{ds}] Virtual NP_Score + t2_ens ({len(uniq_vsmis):,} unique SMILES) in {time.time()-t1:.1f}s")

        # 4. Exact locked Bayesian virtual prior + exact margin-gated shortlist for Normal, LOO, and LOO-PAR1!
        is_norm_v = (~vdf["is_answer"].to_numpy(bool))
        is_loo_v = vdf["molecule_id"].isin(loo_mids).to_numpy(bool)
        n_par_raw = vdf["n_parents"].to_numpy(np.int32)
        n_par_par1 = np.minimum(n_par_raw, 1).astype(np.int32)

        vp_norm = np.full(len(vdf), -np.inf, np.float64)
        if is_norm_v.any():
            vp_norm = score.virtual_prior(
                v_mol_arr, is_norm_v, v_np, n_par_raw, n_molecules=len(v_mols),
                q_virtual=LOCKED_VNP["virtual_q"], n_floor=LOCKED_VNP["virtual_n_floor"],
                w_np=LOCKED_VNP["virtual_np_weight"], w_route=LOCKED_VNP["virtual_route_weight"],
            )
        vp_loo = score.virtual_prior(
            v_mol_arr, is_loo_v, v_np, n_par_raw, n_molecules=len(v_mols),
            q_virtual=LOCKED_VNP["virtual_q"], n_floor=LOCKED_VNP["virtual_n_floor"],
            w_np=LOCKED_VNP["virtual_np_weight"], w_route=LOCKED_VNP["virtual_route_weight"],
        )
        vp_par1 = score.virtual_prior(
            v_mol_arr, is_loo_v, v_np, n_par_par1, n_molecules=len(v_mols),
            q_virtual=LOCKED_VNP["virtual_q"], n_floor=LOCKED_VNP["virtual_n_floor"],
            w_np=LOCKED_VNP["virtual_np_weight"], w_route=LOCKED_VNP["virtual_route_weight"],
        )

        vsl_norm = _select_vshort(vdf, vp_norm, max_s1_norm, a_sl, b_sl, is_norm_v)
        vsl_loo = _select_vshort(vdf, vp_loo, max_s1_loo, a_sl, b_sl, is_loo_v)
        vsl_par1 = _select_vshort(vdf, vp_par1, max_s1_loo, a_sl, b_sl, is_loo_v)
        vsl_union = vsl_norm | vsl_loo | vsl_par1
        vsl_idx = np.flatnonzero(vsl_union)
        sl_hits_loo = set(vdf.loc[vsl_loo & vdf["is_answer"], "molecule_id"].unique().tolist())
        sl_hits_par1 = set(vdf.loc[vsl_par1 & vdf["is_answer"], "molecule_id"].unique().tolist())
        log(f"[{ds}] Exact virtual shortlists: normal={int(vsl_norm.sum())} ({vsl_norm.sum()/len(mols_k):.2f}/mol), "
            f"loo={int(vsl_loo.sum())} (hits={len(sl_hits_loo & loo_mids)}/{len(loo_mids)}), "
            f"par1={int(vsl_par1.sum())} (hits={len(sl_hits_par1 & loo_mids)}/{len(loo_mids)}), union={len(vsl_idx)}")

        # 5. Live CPU FLARE on union of KNOWN shortlist + VIRTUAL shortlist union (one pass, deduplicated!)
        t1 = time.time()
        pairs: dict[tuple[int, str], int] = {}
        p_mols: list[int] = []
        p_smis: list[str] = []
        for mi, sm in zip(mol_arr_k[sl_idx_k].tolist(), df_k["smiles"].to_numpy(object)[sl_idx_k].tolist()):
            k = (mi, str(sm))
            if k not in pairs:
                pairs[k] = len(p_mols)
                p_mols.append(mi)
                p_smis.append(str(sm))
        v_mol_k = vdf["molecule_id"].map(mp_k).to_numpy(np.int64)
        for mi, sm in zip(v_mol_k[vsl_idx].tolist(), vdf["smiles"].to_numpy(object)[vsl_idx].tolist()):
            k = (mi, str(sm))
            if k not in pairs:
                pairs[k] = len(p_mols)
                p_mols.append(mi)
                p_smis.append(str(sm))
        fl_res = flare_scorer.score_shortlist(
            FLARE_CKPT, np.asarray(p_mols, np.int64), np.arange(len(p_mols), dtype=np.int64),
            p_smis, spec_r, len(mols_k),
            adduct_weights_table=table_aw, pooling=pooling,
            device="cpu", threads=n_threads, processes=n_procs, log=log,
        )
        fl_k = np.full(len(df_k), np.nan, np.float64)
        fl_k[sl_idx_k] = fl_res["flare_score"][[pairs[(mi, str(sm))] for mi, sm in zip(mol_arr_k[sl_idx_k].tolist(), df_k["smiles"].to_numpy(object)[sl_idx_k].tolist())]]
        fl_v = np.full(len(vdf), np.nan, np.float64)
        fl_v[vsl_idx] = fl_res["flare_score"][[pairs[(mi, str(sm))] for mi, sm in zip(v_mol_k[vsl_idx].tolist(), vdf["smiles"].to_numpy(object)[vsl_idx].tolist())]]
        v_unsim_flare = int((~fl_res["simulable"][[pairs[(mi, str(sm))] for mi, sm in zip(v_mol_k[vsl_idx].tolist(), vdf["smiles"].to_numpy(object)[vsl_idx].tolist())]]).sum()) if len(vsl_idx) else 0
        log(f"[{ds}] FLARE done in {time.time()-t1:.1f}s (virtual unsimulable={v_unsim_flare}/{len(vsl_idx)})")

        # 6. Routed GLACIER (s3_arm3 + s2_neg, hybrid/all) on virtual shortlist union
        t1 = time.time()
        g_v = np.full(len(vdf), np.nan, np.float64)
        if len(vsl_idx):
            tmp_dir = BUILD_VNP / f"tmp_ext_vcand_{ds}"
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
            g_v_raw, _ = scorers.glacier_routed(
                cfg.glacier, tmp_dir, spec_path, v_mols, v_mol_arr, np.arange(len(vdf), dtype=np.int64),
                vsl_idx, [], None, processes=n_procs, log=lambda m: log(f"  [{ds}] {m}"),
                cache=None,
                pos_checkpoint=CKPT_S3_ARM3, pos_simulations=[W1_S3_STORES.parent], pos_instrument="timsTOF",
                pos_cache=g_cache_root / "pos_s3_arm3",
                neg_checkpoint=CKPT_S2_NEG, neg_instrument="timsTOF",
                neg_cache=g_cache_root / "neg_s2_neg",
                neg_mode="adduct_energy", energy_match=True, null_energy="merge204060",
                merge_mode="bpi", metric="hybrid", metric_scope="all", entropy_weight=0.5,
            )
            g_v = g_v_raw
        log(f"[{ds}] Virtual routed GLACIER on {len(vsl_idx):,} rows in {time.time()-t1:.1f}s")

        # 7. Exact frag_water (water=2) + loss + ana (substructure=5, top3, hide_noref) on virtual shortlist union
        #    Computed twice cleanly: once centred on full known shortlist (Normal), once centred on (known - answer) (LOO)!
        t1 = time.time()
        fspec, of_mol, _ = scorers.query_spectra(spec_path, mols_k)
        f_off = fspec["off"]

        def spectra_of(m):
            return [(fspec["mz"][f_off[i]:f_off[i + 1]], fspec["it"][f_off[i]:f_off[i + 1]], fspec["precursor"][i], fspec["adduct"][i]) for i in of_mol.get(m, [])]

        def query_of(m):
            ii = of_mol.get(m, [])
            return A.query_spectra({
                "ms2_mzs": [fspec["mz"][f_off[i]:f_off[i + 1]] for i in ii],
                "ms2_normalized_intensities": [fspec["it"][f_off[i]:f_off[i + 1]] for i in ii],
                "precursor_mz": [fspec["precursor"][i] for i in ii],
                "adduct": [fspec["adduct"][i] for i in ii],
            })

        a_hidden, _ = A.read_hide(hide_noref, ref, molecules=set(mols_k))

        def _score_frag_ana_for(known_mask_sl: np.ndarray, virt_sel_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            k_sel = np.flatnonzero(in_sl_k & known_mask_sl)
            n_k = len(k_sel)
            n_v = len(virt_sel_idx)
            if n_v == 0:
                return np.zeros(len(vdf), np.float64), np.zeros(len(vdf), np.float64)
            c_mol = np.concatenate([mol_arr_k[k_sel], v_mol_k[virt_sel_idx]])
            c_fk = np.concatenate([df_k["formula_key"].to_numpy(np.uint64)[k_sel], vdf["formula_key"].to_numpy(np.uint64)[virt_sel_idx]])
            c_key = np.concatenate([df_k["key"].to_numpy(object)[k_sel], vdf["key"].to_numpy(object)[virt_sel_idx]])
            c_smi = np.concatenate([df_k["smiles"].to_numpy(object)[k_sel], vdf["smiles"].to_numpy(object)[virt_sel_idx]])
            c_isv = np.concatenate([np.zeros(n_k, bool), np.ones(n_v, bool)])
            c_short = np.arange(n_k + n_v, dtype=np.int64)
            c_centre = np.where(c_isv, 1e-12, 1.0)
            fg, ls, _ = fragment_term.terms(
                c_mol, c_short, c_centre, c_fk, lambda r: c_smi[r], spectra_of,
                n_scope=100, eps=cfg.eps["frag"], processes=n_procs, log=lambda *a: None, water=cfg.eps.get("frag_water", 2),
            )
            an, _ = analogue_term.terms(
                c_mol, c_short, c_centre, c_fk, c_key, lambda r: c_smi[r], query_of, mols_k, aidx, st_ana, a_hidden,
                n_scope=100, eps=cfg.eps["ana"], processes=n_procs, log=lambda *a: None, form=cfg.eps.get("ana_form"),
            )
            f_out = np.zeros(len(vdf), np.float64)
            a_out = np.zeros(len(vdf), np.float64)
            f_out[virt_sel_idx] = f_w * fg[n_k:] + l_w * ls[n_k:]
            a_out[virt_sel_idx] = an_w * an[n_k:]
            return f_out, a_out

        v_frag_norm, v_ana_norm = _score_frag_ana_for(np.ones(len(df_k), bool), np.flatnonzero(vsl_norm))
        v_frag_loo, v_ana_loo = _score_frag_ana_for(~is_ans_k, np.flatnonzero(vsl_loo | vsl_par1))
        log(f"[{ds}] Virtual frag_water + loss + ana (Normal & LOO) in {time.time()-t1:.1f}s")

        # 8. Evaluate Normal Class-1/2 Zero-Harm (Baseline W1_t2 + FLARE vs +Locked Virtual NP)
        cos_k_fl, _ = flare_scorer.blend_shortlist_cosines(
            df_k["t2_ens"].to_numpy(np.float64), mol_arr_k, sl_idx_k, fl_k[sl_idx_k], len(mols_k),
            weight=FLARE_W, scale=FLARE_SCALE, renorm=FLARE_RENORM, preserve_shortlist_mean=True,
        )
        base_tot_k = (
            (df_k["prior"].to_numpy(np.float64) + a_w * df_k["formula_llr"].to_numpy(np.float64) + b_w * cos_k_fl + g_term_k)
            + df_k["frag"].to_numpy(np.float64)
            + df_k["ana"].to_numpy(np.float64)
        )

        # Combine known + normal virtual candidates with exact FLARE shift_mask=~is_virt[short]
        nv_idx = np.flatnonzero(is_norm_v)
        n_k_all = len(df_k)
        c_mol = np.concatenate([mol_arr_k, v_mol_k[nv_idx]])
        c_fr = np.concatenate([fr_k, vdf["formula_rank"].to_numpy(np.int64)[nv_idx]])
        c_ans = np.concatenate([is_ans_k, np.zeros(len(nv_idx), bool)])
        c_isv = np.concatenate([np.zeros(n_k_all, bool), np.ones(len(nv_idx), bool)])
        c_t2 = np.concatenate([df_k["t2_ens"].to_numpy(np.float64), vdf["t2_ens"].to_numpy(np.float64)[nv_idx]])
        c_sl = np.concatenate([sl_idx_k, n_k_all + np.flatnonzero(vsl_norm[nv_idx])])
        c_fl_sl = np.concatenate([fl_k[sl_idx_k], fl_v[nv_idx[vsl_norm[nv_idx]]]])
        c_cos_fl, _ = flare_scorer.blend_shortlist_cosines(
            c_t2, c_mol, c_sl, c_fl_sl, len(mols_k),
            weight=FLARE_W, scale=FLARE_SCALE, renorm=FLARE_RENORM,
            preserve_shortlist_mean=True, shift_mask=(~c_isv[c_sl]),
        )
        # Hard invariance check: known FLARE-blended cosines are bit-for-bit identical!
        assert np.allclose(c_cos_fl[:n_k_all], cos_k_fl, atol=1e-12), "known FLARE blend perturbed!"

        v_g_term_norm = np.where(vsl_norm[nv_idx] & np.isfinite(g_v[nv_idx]), c_w * g_v[nv_idx], 0.0)
        v_tot_norm = (
            (vp_norm[nv_idx] + a_w * vdf["formula_llr"].to_numpy(np.float64)[nv_idx] + b_w * c_cos_fl[n_k_all:] + v_g_term_norm)
            + v_frag_norm[nv_idx]
            + v_ana_norm[nv_idx]
        )
        comb_tot_norm = np.concatenate([base_tot_k, v_tot_norm])

        normal_results: dict[str, Any] = {}
        regimes = [
            ("nolib", None, "nolib"),
            ("S5_noref", "noref_k2_raw", "s5"),
            ("S5_twins", "twins_k2_raw", "s5"),
            ("Fix1_noref", "noref_k3_e180", "fix1"),
            ("Fix1_twins", "twins_k3_e180", "fix1"),
        ]
        for rname, lkey, mode in regimes:
            if mode == "nolib":
                tb, tc, lb, lc = base_tot_k, comb_tot_norm, None, None
            elif mode == "s5":
                tb, tc = base_tot_k, comb_tot_norm
                lb = libs_k[lkey]
                lc = np.concatenate([lb, np.full(len(nv_idx), np.nan)])
            else:
                bon = score.continuous_library_bonus(libs_k[lkey], None, lib_weight=FIX1_W, lib_floor=FIX1_FL, multi_adduct_bonus=FIX1_MA)
                tb = base_tot_k + bon
                tc = comb_tot_norm + np.concatenate([bon, np.zeros(len(nv_idx))])
                lb, lc = None, None
            pb, rrb, _ = _rank_combined(mol_arr_k, mols_k, tb, fr_k, is_ans_k, np.zeros(n_k_all, bool), pop_index, lib_v=lb)
            pv, rrv, vstats = _rank_combined(c_mol, mols_k, tc, c_fr, c_ans, c_isv, pop_index, lib_v=lc)
            normal_results[rname] = {
                "virtual_rank_stats": vstats,
                "slices": {sn: _paired_summary(rrb.reindex(sidx), rrv.reindex(sidx), pb.reindex(sidx), pv.reindex(sidx), rng) for sn, sidx in slices.items()},
            }

        # 9. Honest Simulated Class-3 Leave-One-Out Check (true answer removed from known pool!)
        k_loo_mask = ~is_ans_k
        k_loo_idx = np.flatnonzero(k_loo_mask)
        k_loo_sl = np.flatnonzero(in_sl_k & k_loo_mask)
        k_loo_sl_pos = np.searchsorted(k_loo_idx, k_loo_sl)

        def _eval_loo_variant(vp_use: np.ndarray, vsl_use: np.ndarray, sl_hits_use: set[str]) -> dict[str, Any]:
            lv_idx = np.flatnonzero(is_loo_v)
            n_kl = len(k_loo_idx)
            lmol = np.concatenate([mol_arr_k[k_loo_idx], v_mol_k[lv_idx]])
            lfr = np.concatenate([fr_k[k_loo_idx], vdf["formula_rank"].to_numpy(np.int64)[lv_idx]])
            lans = np.concatenate([np.zeros(n_kl, bool), vdf["is_answer"].to_numpy(bool)[lv_idx]])
            lisv = np.concatenate([np.zeros(n_kl, bool), np.ones(len(lv_idx), bool)])
            lt2 = np.concatenate([df_k["t2_ens"].to_numpy(np.float64)[k_loo_idx], vdf["t2_ens"].to_numpy(np.float64)[lv_idx]])
            lsl = np.concatenate([k_loo_sl_pos, n_kl + np.flatnonzero(vsl_use[lv_idx])])
            lfl_sl = np.concatenate([fl_k[k_loo_sl], fl_v[lv_idx[vsl_use[lv_idx]]]])
            lcos_fl, _ = flare_scorer.blend_shortlist_cosines(
                lt2, lmol, lsl, lfl_sl, len(mols_k),
                weight=FLARE_W, scale=FLARE_SCALE, renorm=FLARE_RENORM,
                preserve_shortlist_mean=True, shift_mask=(~lisv[lsl]),
            )
            lk_tot = (
                (df_k["prior"].to_numpy(np.float64)[k_loo_idx] + a_w * df_k["formula_llr"].to_numpy(np.float64)[k_loo_idx]
                 + b_w * lcos_fl[:n_kl] + g_term_k[k_loo_idx])
                + df_k["frag"].to_numpy(np.float64)[k_loo_idx]
                + df_k["ana"].to_numpy(np.float64)[k_loo_idx]
            )
            lv_gt = np.where(vsl_use[lv_idx] & np.isfinite(g_v[lv_idx]), c_w * g_v[lv_idx], 0.0)
            lv_tot = (
                (vp_use[lv_idx] + a_w * vdf["formula_llr"].to_numpy(np.float64)[lv_idx] + b_w * lcos_fl[n_kl:] + lv_gt)
                + v_frag_loo[lv_idx]
                + v_ana_loo[lv_idx]
            )
            ltot = np.concatenate([lk_tot, lv_tot])
            out_r = {}
            loo_slices = {loo_slice_name: slices[loo_slice_name]}
            if ds == "casmi2017":
                loo_slices["unseen_all"] = slices["unseen_all"]
            for rname, lkey, mode in (("nolib", None, "nolib"), ("S5_noref", "noref_k2_raw", "s5"), ("Fix1_noref", "noref_k3_e180", "fix1")):
                if mode == "nolib":
                    tt, lv = ltot, None
                elif mode == "s5":
                    tt, lv = ltot, np.concatenate([libs_k[lkey][k_loo_idx], np.full(len(lv_idx), np.nan)])
                else:
                    bon = score.continuous_library_bonus(libs_k[lkey][k_loo_idx], None, lib_weight=FIX1_W, lib_floor=FIX1_FL, multi_adduct_bonus=FIX1_MA)
                    tt = ltot + np.concatenate([bon, np.zeros(len(lv_idx))])
                    lv = None
                ps_l, rr_l, _ = _rank_combined(lmol, mols_k, tt, lfr, lans, lisv, pop_index, lib_v=lv)
                out_r[rname] = {sn: _loo_metrics(ps_l, rr_l, gen_hits_set, sl_hits_use, sidx) for sn, sidx in loo_slices.items()}
            return out_r

        loo_locked = _eval_loo_variant(vp_loo, vsl_loo, sl_hits_loo)
        loo_par1 = _eval_loo_variant(vp_par1, vsl_par1, sl_hits_par1)

        # Expected mixed Class-1/2/3 MRR gain on key slice (CASMI 2022 key172, CASMI 2017 all)
        mixed_ev = {}
        for rname in ("S5_noref", "Fix1_noref", "nolib"):
            d_norm = normal_results[rname]["slices"][loo_slice_name]["difference"]
            c3_mrr = loo_locked[rname][loo_slice_name]["mrr25"]
            c3_par1 = loo_par1[rname][loo_slice_name]["mrr25"]
            mixed_ev[rname] = {
                f"c3_{int(p*100)}pct": {
                    "expected_delta_locked": round((1.0 - p) * d_norm + p * c3_mrr, 5),
                    "expected_delta_par1_stress": round((1.0 - p) * d_norm + p * c3_par1, 5),
                }
                for p in (0.05, 0.10, 0.20, 0.33)
            }

        ds_rec = {
            "parity_checks": parity,
            "generation": {
                "molecules": int(len(mols_k)),
                "virtual_rows_total": int(len(vdf)),
                "mean_virtual_per_mol": round(len(vdf) / max(len(mols_k), 1), 2),
                "mean_virtual_shortlist_normal": round(float(vsl_norm.sum()) / max(len(mols_k), 1), 2),
                "mean_virtual_shortlist_loo": round(float(vsl_loo.sum()) / max(len(loo_mids), 1), 2),
                "gen_seconds": round(gen_s, 2),
                "flare_virtual_unsimulable": int(v_unsim_flare),
                "loo_fr1_hits": int(len(gen_hits_fr1 & loo_mids)),
                "loo_top3_hits": int(len(gen_hits_set & loo_mids)),
            },
            "normal_class12_zero_harm": normal_results,
            "simulated_class3_loo_locked": loo_locked,
            "simulated_class3_loo_par1_stress": loo_par1,
            "expected_mixed_mrr_gain": mixed_ev,
            "elapsed_s": round(time.time() - t_ds, 1),
        }
        report["datasets"][ds] = ds_rec
        log(f"[{ds}] DONE in {ds_rec['elapsed_s']}s:")
        for rn in ("S5_noref", "Fix1_noref", "nolib"):
            ns = normal_results[rn]["slices"][loo_slice_name]
            ls = loo_locked[rn][loo_slice_name]
            ps1 = loo_par1[rn][loo_slice_name]
            log(f"  [{rn}] Normal {loo_slice_name}: {ns['base']:.4f} -> {ns['variant']:.4f} (Δ={ns['difference']:+.5f} {ns['interval']}); "
                f"LOO C3 MRR@25={ls['mrr25']:.4f} (Top1={ls['top1']}/{ls['molecules']}, Top5={ls['top5']}, Top25={ls['top25']}; PAR1={ps1['mrr25']:.4f})")
            if ds == "casmi2022_transfer":
                npub = normal_results[rn]["slices"]["pubchem_201"]
                nall = normal_results[rn]["slices"]["all"]
                log(f"    Normal pubchem_201: Δ={npub['difference']:+.5f} {npub['interval']}; all_468: Δ={nall['difference']:+.5f} {nall['interval']}")

    report["total_seconds"] = round(time.time() - t_all, 1)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    log(f"Wrote {OUT_JSON} in {report['total_seconds']}s")


if __name__ == "__main__":
    main()
