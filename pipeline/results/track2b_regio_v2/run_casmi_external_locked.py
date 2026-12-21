"""SINGLE LOCKED EXTERNAL EVALUATION: Track 2B Same-Formula Regioisomer Generator v2 vs `wave_d_s4`
on `CASMI 2022 transfer` (468 mols) and `CASMI 2017` (164 mols).

STRICT RULES:
  - Cleared by fresh read-only independent reviewer (`rev-t2b-premerge`, #60, `VERDICT: PASS`
    at commit `daebf45dffcc4b1b104a798c384a790d058952de`; `reviewer_pass_record.md`).
  - Runs the LOCKED v2 policy ONCE with ZERO tuning on CASMI:
      kmax=1, protect_top_m=2, gate_anchor="max_top5", gate_margin=1.0,
      insert_mode="spectral_insert", route_weight=0.5 (intra-generated ranking only),
      M_gen=15, K_seed=5.
  - Runs real `wave_d_s4` (`ir_stage.run`) for Condition A (`base_A`) and strictly answer-deleted
    Condition B (`base_B`) in BOTH `noref` and `twins` modes, reusing read-only caches from
    main checkout's `build/` and writing all temporary files strictly under this worktree's
    `build/track2b_regio_v2/external_casmi/`.
  - Verifies live `combiner_v2` anchor parity against `ir_stage.run`'s own `ranked.parquet`,
    runs Stage-1 `regio_gen` + `ens4_AB_ema` prefilter + LPT `resolve_exact_keys` + live Stage-2
    (`GLACIER v2`, `FLARE v1+v2`, `ICEBERG` backfill, known-anchored `frag_v2` & `substructure ana`),
    applies `regio_stage.merge_molecule_candidates`, writes standard `ranked_dirs`, and saves
    paired LAO `H / G / Net@25% / Net@35%` breakdown to `casmi_external_lao.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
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

from pipeline import config as CFG
from pipeline.evaluation import catalog
from pipeline.flare import scorer as fl_scorer
from pipeline.formula import stage as formula_stage
from pipeline.formula_rank import stage as formula_rank_stage
from pipeline.formula_to_isomer import INDEX_DIR, regio_gen as RG, stage as f2i_stage
from pipeline.formula_to_isomer.index import KEYS_FILE
from pipeline.formula_to_isomer.lookup import Index
from pipeline.iceberg import scorer as ice_scorer
from pipeline.isomer_rank import (
    RANKER_DIR,
    REFERENCE_DIR,
    analogue as A,
    analogue_term,
    combiner,
    contrastive,
    cosine_cache,
    fragment_term,
    fragments as F,
    fusion,
    regio_stage as RS,
    scorers,
    simulated,
    spectral_combiner_v2 as scv2,
    stage as ir_stage,
)
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT

EXTERNAL_DATASETS: tuple[str, ...] = ("casmi2022_transfer", "casmi2017")
EVAL_RUNS = INPUTS / "evaluation_runs"
WORK_DIR = OUT / "track2b_regio_v2" / "external_casmi"
PASS_RECORD = ROOT / "pipeline" / "results" / "track2b_regio_v2" / "reviewer_pass_record.md"
OUT_LAO_JSON = ROOT / "pipeline" / "results" / "track2b_regio_v2" / "casmi_external_lao.json"

GLACIER_POS_CKPT = INPUTS / "glacier" / "s3_arm3_v2.pt"
GLACIER_NEG_CKPT = INPUTS / "glacier" / "s3_neg_v2.pt"
FLARE_V1_CKPT = INPUTS / "flare" / "flare_v1_last.pt"
FLARE_V2_CKPT = INPUTS / "flare" / "flare_v2_ema.pt"
ICEBERG_CKPT = INPUTS / "iceberg" / "iceberg_timstof_inten_best.pt"
COMBINER_V2_JSON = ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"

LOCKED_POLICY: dict[str, Any] = {
    "kmax": 1,
    "protect_top_m": 2,
    "gate_anchor": "max_top5",
    "gate_margin": 1.0,
    "insert_mode": "spectral_insert",
    "route_weight": 0.5,
}
K_SEEDS = 5
M_GEN = 15
CAP_PER_MOL = 1000
PF_ROUTE_WEIGHT = 0.03
CUT = 25
BOOT_N = 10000
BOOT_SEED = 20261201

ANA_FORM = {"substructure": 5, "pool": "top3", "modes": "pooled"}
FRAG_EPS = 0.2
FRAG_WATER = 2
ANA_EPS = 0.05


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _adduct_tag(adduct: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in adduct).strip("_")


def paired_boot_ci(vals: np.ndarray, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> list[float]:
    v = np.asarray(vals, dtype=np.float64)
    if len(v) == 0 or np.all(np.abs(v) <= 1e-15):
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, 1000):
        k = min(1000, n_boot - s)
        means[s : s + k] = v[rng.integers(0, len(v), size=(k, len(v)))].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def build_external_slices(ds: str) -> tuple[pd.DataFrame, dict[str, set[str]], dict[str, list[str]]]:
    pop = catalog.population(ds).copy()
    pop = pop[pop["in_primary_denominator"].astype(bool)].copy()
    pop["case_id"] = pop["case_id"].astype(str)
    pop = pop.set_index("case_id")

    meta = pd.DataFrame(index=pop.index)
    meta["trained_on"] = (
        pop["in_cleaned_reference"].astype(bool)
        & (~pop["in_legacy_tier1"].astype(bool))
        & (~pop["in_legacy_tier2"].astype(bool))
    )
    meta["reachable"] = pop["structure_availability"].eq("independently_available")
    meta["no_reference_left"] = pop["n_target_references_surviving"].fillna(0).astype(int) == 0
    meta["pubchem_only"] = pop["pubchem_only"].astype(bool)
    meta["in_msg_train"] = pop["in_massspecgym_train"].astype(bool)
    meta["in_msg_any"] = pop["in_massspecgym_any_split"].astype(bool)
    meta["exact_mass"] = pop["exact_mass"].astype(float)
    meta["ge500"] = meta["exact_mass"] >= 500.0

    accepted: dict[str, set[str]] = (
        catalog.answers(ds)
        .assign(case_id=lambda d: d["case_id"].astype(str))
        .groupby("case_id")["metric_key"]
        .agg(lambda s: set(str(x) for x in s))
        .to_dict()
    )

    unseen = ~meta["trained_on"]
    no_msg_tr = ~meta["in_msg_train"]
    ge500 = meta["ge500"]
    slices: dict[str, list[str]] = {
        "all": meta.index.tolist(),
        "unseen_all": meta.index[unseen].tolist(),
        "unseen_NOT_in_MSG_train": meta.index[unseen & no_msg_tr].tolist(),
        "all_ge500": meta.index[ge500].tolist(),
        "all_lt500": meta.index[~ge500].tolist(),
    }
    if ds == "casmi2022_transfer":
        key172 = unseen & meta["reachable"] & meta["no_reference_left"] & (~meta["pubchem_only"])
        pub201 = unseen & meta["reachable"] & meta["no_reference_left"] & meta["pubchem_only"]
        slices["unseen_noref_annotated"] = meta.index[key172].tolist()
        slices["key172"] = meta.index[key172].tolist()
        slices["unseen_noref_pubchem_only"] = meta.index[pub201].tolist()
        slices["pubchem_201"] = meta.index[pub201].tolist()
        slices["key172_NOT_in_MSG_train"] = meta.index[key172 & no_msg_tr].tolist()
        slices["pubchem_201_NOT_in_MSG_train"] = meta.index[pub201 & no_msg_tr].tolist()
    return meta, accepted, slices


def prepare_candidates(
    ds: str,
    spec_path: Path,
    base_cfg: CFG.PipelineConfig,
    accepted: dict[str, set[str]],
    processes: int,
) -> tuple[Path, Path]:
    chain = WORK_DIR / ds / "chain"
    d_f = chain / "formula"
    d_fr = chain / "formula_rank"
    d_f2i = chain / "formula_to_isomer"
    d_f2i_b = chain / "formula_to_isomer_condB"

    if not (d_f / "record.json").is_file():
        formula_stage.run(spec_path, d_f, processes=processes, log=log, **base_cfg.to_formula_kwargs())
    if not (d_fr / "record.json").is_file():
        formula_rank_stage.run(
            d_f, spec_path, d_fr, restrict_to=INDEX_DIR / KEYS_FILE, processes=processes, log=log,
            **base_cfg.to_formula_rank_kwargs(),
        )
    if not (d_f2i / "record.json").is_file():
        f2i_stage.run(d_fr, d_f2i, index=INDEX_DIR, log=log, **base_cfg.to_isomer_kwargs())
    if not (d_f2i_b / "record.json").is_file():
        d_f2i_b.mkdir(parents=True, exist_ok=True)
        t = pq.read_table(d_f2i / "candidates.parquet")
        mids_col = t.column("molecule_id").to_pylist()
        keys_col = t.column("key").to_pylist()
        keep_mask = np.array([str(k) not in accepted.get(str(m), set()) for m, k in zip(mids_col, keys_col)], dtype=bool)
        t_b = t.filter(pa.array(keep_mask))
        # Strict leakage assertion
        assert sum(1 for m, k in zip(t_b.column("molecule_id").to_pylist(), t_b.column("key").to_pylist()) if str(k) in accepted.get(str(m), set())) == 0
        pq.write_table(t_b, d_f2i_b / "candidates.parquet", compression="zstd")
        shutil.copyfile(d_f2i / "molecules.parquet", d_f2i_b / "molecules.parquet")
        shutil.copyfile(d_f2i / "record.json", d_f2i_b / "record.json")
        log(f"  [{ds}] Cond B candidates: dropped {int((~keep_mask).sum()):,} answer rows, kept {t_b.num_rows:,}.")
    return d_f2i, d_f2i_b


def ensure_cosine_caches(
    ds: str,
    label: str,
    cand_dir: Path,
    spec_path: Path,
    base_cfg: CFG.PipelineConfig,
    *,
    threads: int,
    processes: int,
) -> list[Path]:
    w_block = combiner.resolve(base_cfg.weights)
    rfiles = list(w_block["ranker_files"])
    rshas = list(w_block["ranker_sha256s"])
    out_dirs: list[Path] = []
    cache_root = WORK_DIR / ds / f"cosines_{label}"
    for fname, want_sha in zip(rfiles, rshas):
        cdir = cache_root / Path(fname).stem
        if (cdir / "record.json").is_file():
            cosine_cache.Cache(cdir).check(cand_dir, spec_path, want_sha)
        else:
            ckpt = RANKER_DIR / fname
            log(f"  [{ds}] Building cosine cache ({label}) for {fname}...")
            rec = cosine_cache.build(
                None, candidates=cand_dir, spectra=spec_path, out=cdir, ranker=ckpt,
                threads=threads, processes=processes, log=log,
            )
            assert rec["ranker"]["sha256"] == want_sha
            assert rec["check"]["combine_of_the_pairs_equals_cosine_npy"]
        out_dirs.append(cdir)
    return out_dirs


def run_wave_d_s4_baseline(
    ds: str,
    cond: str,
    cand_dir: Path,
    spec_path: Path,
    hide_noref: Path,
    hide_twins: Path,
    base_cfg: CFG.PipelineConfig,
    cos_caches: list[Path],
    sim_cache_root: Path,
    *,
    threads: int,
    processes: int,
) -> tuple[Path, Path]:
    out_nr = WORK_DIR / "ranked_dirs" / f"base_{cond}" / "noref" / ds
    out_tw = WORK_DIR / "ranked_dirs" / f"base_{cond}" / "twins" / ds
    if (out_nr / "ranked.parquet").is_file() and (out_tw / "ranked.parquet").is_file():
        return out_nr, out_tw

    kw = base_cfg.to_stage_kwargs()
    kw["glacier_pos_simulations"] = [INPUTS / "glacier_v2" / "simulations_pos"]
    kw["glacier_neg_simulations"] = [INPUTS / "glacier_v2" / "simulations_neg"]
    kw["glacier_pos_cache"] = sim_cache_root / "glacier_pos"
    kw["glacier_neg_cache"] = sim_cache_root / "glacier_neg"
    kw["iceberg_simulations"] = [INPUTS / "iceberg_timstof" / "simulations"]
    kw["iceberg_cache"] = sim_cache_root / "iceberg"
    kw["cosines"] = cos_caches
    kw["keep"] = 100  # keep full shortlist for exact known-anchored scoring

    log(f"  [{ds}] Running real wave_d_s4 baseline (Cond {cond}, noref + twins)...")
    ir_stage.run(
        cand_dir,
        spec_path,
        out_nr,
        hide=hide_noref,
        analogue_hide=hide_noref,
        extra_hides={"twins": (hide_twins, out_tw)},
        threads=threads,
        processes=processes,
        log=log,
        **kw,
    )
    return out_nr, out_tw


def run_glacier_v2_pairs(
    spec_p: Path,
    mols: list[str],
    mol_arr: np.ndarray,
    smiles_list: list[str],
    cache_root: Path,
    *,
    n_workers: int = 16,
    n_threads: int = 2,
) -> np.ndarray:
    spectra, _ = simulated.query_spectra_routed(
        spec_p, mols,
        null_policy="merge204060", merge_mode="bpi", energy_match=True,
        neg_mode="adduct_energy", neg_instrument="timsTOF",
        pos_mode="mh", neg_null_policy="35ev", ion_loss_mode="legacy",
    )
    has = np.zeros(len(mols), dtype=bool)
    has[list(spectra)] = True
    sel = np.flatnonzero(has[mol_arr])
    sel_mol = mol_arr[sel]
    sel_sm = np.array([smiles_list[i] for i in sel.tolist()], dtype=object)

    pos_need_by_e: dict[float, set[str]] = {}
    neg_need_by_key: dict[tuple[str, float, str], set[str]] = {}
    for m_code, s_val in zip(sel_mol.tolist(), sel_sm.tolist()):
        for entry in spectra[m_code]:
            fam, plan = entry[4], entry[5]
            if fam == "N":
                for ev, _ in plan:
                    neg_need_by_key.setdefault((entry[6], float(ev), entry[7]), set()).add(s_val)
            else:
                for ev, _ in plan:
                    pos_need_by_e.setdefault(float(ev), set()).add(s_val)

    pos_ro = INPUTS / "glacier_v2" / "simulations_pos"
    neg_ro = INPUTS / "glacier_v2" / "simulations_neg"

    pos_sims_by_e: dict[float, dict] = {}
    if pos_need_by_e:
        pos_caches = {("[M+H]+", ev, "timsTOF"): cache_root / "glacier_pos" / "timsTOF" / f"e{int(round(ev))}" for ev in sorted(pos_need_by_e)}
        held_pos: dict[float, dict] = {}
        miss_pos: dict[tuple[str, float, str], list[str]] = {}
        for ev, ws in sorted(pos_need_by_e.items()):
            cdir = pos_caches[("[M+H]+", ev, "timsTOF")]
            rdirs = [d for d in (cdir, pos_ro / "timsTOF" / f"e{int(round(ev))}", pos_ro / f"e{int(round(ev))}") if d.is_dir()]
            held = simulated.store_lookup(rdirs, ws, adduct="[M+H]+", energy=ev, instrument="timsTOF", log=lambda *a: None) if rdirs else {}
            held_pos[ev] = held
            miss = sorted(ws - set(held))
            if miss:
                miss_pos[("[M+H]+", ev, "timsTOF")] = miss
        made_pos: dict[tuple[str, float, str], dict] = {}
        if miss_pos:
            made_pos, _ = simulated.simulate_missing_multi(
                miss_pos, GLACIER_POS_CKPT, None, processes=n_workers, threads=n_threads,
                caches={k: pos_caches[k] for k in miss_pos}, device="cpu", log=log,
            )
        for ev in sorted(pos_need_by_e):
            pos_sims_by_e[ev] = {**held_pos[ev], **made_pos.get(("[M+H]+", ev, "timsTOF"), {})}

    neg_sims_by_k: dict[tuple[str, float, str], dict] = {}
    if neg_need_by_key:
        neg_caches = {(ad, ev, inst): cache_root / "glacier_neg" / _adduct_tag(ad) / inst / f"e{int(round(ev))}" for (ad, ev, inst) in sorted(neg_need_by_key)}
        held_neg: dict[tuple[str, float, str], dict] = {}
        miss_neg: dict[tuple[str, float, str], list[str]] = {}
        for k, ws in sorted(neg_need_by_key.items()):
            ad, ev, inst = k
            cdir = neg_caches[k]
            rdirs = [d for d in (cdir, neg_ro / _adduct_tag(ad) / inst / f"e{int(round(ev))}") if d.is_dir()]
            held = simulated.store_lookup(rdirs, ws, adduct=ad, energy=ev, instrument=inst, log=lambda *a: None) if rdirs else {}
            held_neg[k] = held
            miss = sorted(ws - set(held))
            if miss:
                miss_neg[k] = miss
        made_neg: dict[tuple[str, float, str], dict] = {}
        if miss_neg:
            made_neg, _ = simulated.simulate_missing_multi(
                miss_neg, GLACIER_NEG_CKPT, None, processes=n_workers, threads=n_threads,
                caches={k: neg_caches[k] for k in miss_neg}, device="cpu", log=log,
            )
        for k in sorted(neg_need_by_key):
            neg_sims_by_k[k] = {**held_neg[k], **made_neg.get(k, {})}

    out = np.full(len(smiles_list), np.nan, dtype=np.float64)
    if len(sel) > 0:
        out[sel] = simulated.routed_cosines(
            sel_mol, sel_sm, spectra, pos_sims_by_e, {},
            processes=min(28, os.cpu_count() or 1),
            metric="hybrid", metric_scope="all", entropy_weight=0.5,
            neg_sims_by_key=neg_sims_by_k, pos_sims_by_key=None,
        )
    return out


def augment_dataset_locked(
    ds: str,
    spec_p: Path,
    hide_noref: Path,
    cand_dirs: dict[str, Path],
    base_dirs: dict[tuple[str, str], Path],
    cos_caches_by_cond: dict[str, list[Path]],
    accepted: dict[str, set[str]],
    sim_cache_root: Path,
    ref: Reference,
    ref_index: A.AnalogueIndex,
    ana_structs: A.Structures,
    *,
    processes: int,
) -> None:
    """Run locked Track 2B v2 augmentation over Condition A and Condition B (`noref` + `twins`) for one CASMI dataset."""
    w_ship = combiner.resolve(CFG.PipelineConfig.from_profile("wave_d_s4").weights)
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w, l_w, an_w = float(w_ship["f"]), max(0.0, float(w_ship["l"])), float(w_ship["an"])
    cv2_cfg, _ = scv2.load_config(COMBINER_V2_JSON)
    clean_cv2 = scv2.validate_config(cv2_cfg)

    # Load known state & zscore anchors per cond
    cond_ctx: dict[str, dict[str, Any]] = {}
    for cond in ("A", "B"):
        c_tbl = pq.read_table(cand_dirs[cond] / "candidates.parquet", columns=["molecule_id", "key", "formula_key", "formula_rank", "formula_llr"])
        m_tbl = pq.read_table(cand_dirs[cond] / "molecules.parquet").to_pandas()
        mols = sorted(m_tbl["molecule_id"].astype(str).tolist())
        mp = {m: i for i, m in enumerate(mols)}
        c_mids = c_tbl.column("molecule_id").to_pylist()
        c_keys = c_tbl.column("key").to_pylist()
        c_fks = c_tbl.column("formula_key").to_numpy()
        c_franks = c_tbl.column("formula_rank").to_numpy()
        c_fllr = c_tbl.column("formula_llr").to_numpy()
        c_mol_arr = np.array([mp[str(m)] for m in c_mids], dtype=np.int64)

        parts = [np.asarray(cosine_cache.Cache(cd).cosine, dtype=np.float64) for cd in cos_caches_by_cond[cond]]
        rk_anc = RS.compute_known_zscore_anchors(parts, c_mol_arr, len(mols))
        rk_z_all = scorers.combine_checkpoint_cosines(parts, c_mol_arr, mode="zscore_mean")
        rk_z_by_mid_key: dict[tuple[str, str], float] = {
            (str(m), str(k)): float(v) for m, k, v in zip(c_mids, c_keys, rk_z_all.tolist())
        }

        known_keys_by_mid: dict[str, set[str]] = {}
        fllr_by_mid_fk: dict[tuple[str, int], float] = {}
        frank_by_mid_fk: dict[tuple[str, int], int] = {}
        for mid_s, k_s, fk_v, fr_v, fl_v in zip(c_mids, c_keys, c_fks.tolist(), c_franks.tolist(), c_fllr.tolist()):
            mid_s = str(mid_s)
            known_keys_by_mid.setdefault(mid_s, set()).add(str(k_s))
            if (mid_s, int(fk_v)) not in fllr_by_mid_fk:
                fllr_by_mid_fk[(mid_s, int(fk_v))] = float(fl_v)
                frank_by_mid_fk[(mid_s, int(fk_v))] = int(fr_v)

        # Read ranked_dirs for noref & twins (keep=100)
        known_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for mode in ("noref", "twins"):
            rdf = pq.read_table(base_dirs[(cond, mode)] / "ranked.parquet").to_pandas()
            kmap: dict[str, list[dict[str, Any]]] = {m: [] for m in mols}
            for mid_s, grp in rdf.groupby("molecule_id", sort=False):
                grp_s = grp.sort_values("rank", kind="mergesort")
                rows_m = []
                for r in grp_s.itertuples(index=False):
                    rows_m.append({
                        "key": str(r.key),
                        "smiles": str(r.smiles),
                        "formula_key": int(r.formula_key),
                        "formula_rank": int(r.formula_rank),
                        "score": float(r.score),
                        "prior": float(r.prior),
                        "formula": float(r.formula),
                        "spectral": None if pd.isna(r.spectral) else float(r.spectral),
                        "fragment": None if pd.isna(r.fragment) else float(r.fragment),
                        "analogue": None if pd.isna(r.analogue) else float(r.analogue),
                        "library_cosine": float("nan") if pd.isna(r.library_cosine) else float(r.library_cosine),
                        "library_spectra": int(r.library_spectra),
                        "promoted": bool(r.promoted),
                        "source": str(r.source),
                        "simulated": float("nan") if pd.isna(r.simulated) else float(r.simulated),
                        "sp_plus_f": float(r.score) - float(r.prior),
                    })
                kmap[str(mid_s)] = rows_m
            known_rows[mode] = kmap

        cond_ctx[cond] = {
            "mols": mols,
            "mp": mp,
            "rk_anc": rk_anc,
            "rk_z_by_mid_key": rk_z_by_mid_key,
            "known_keys_by_mid": known_keys_by_mid,
            "fllr_by_mid_fk": fllr_by_mid_fk,
            "frank_by_mid_fk": frank_by_mid_fk,
            "known_rows": known_rows,
        }

    # Step 1: Collect unique Stage-1 jobs across (cond, mode, mid)
    seed_fks_needed: set[int] = set()
    unique_jobs: dict[tuple[str, str, tuple[tuple[str, int], ...]], tuple[list[RG.SeedCandidate], set[str]]] = {}
    cm_to_job: dict[tuple[str, str, str], tuple[str, str, tuple[tuple[str, int], ...]]] = {}
    for cond in ("A", "B"):
        ctx = cond_ctx[cond]
        for mode in ("noref", "twins"):
            for mid in ctx["mols"]:
                klist = ctx["known_rows"][mode].get(mid, [])
                if not klist:
                    continue
                sd_list = [
                    RG.SeedCandidate(smiles=klist[j]["smiles"], formula_key=int(klist[j]["formula_key"]), rank=j + 1, score=float(klist[j]["score"]), key=klist[j]["key"])
                    for j in range(min(K_SEEDS, len(klist)))
                ]
                sig = tuple((s.smiles, int(s.formula_key)) for s in sd_list)
                jkey = (cond, mid, sig)
                cm_to_job[(cond, mode, mid)] = jkey
                if jkey not in unique_jobs:
                    unique_jobs[jkey] = (sd_list, set(ctx["known_keys_by_mid"].get(mid, set())))
                    for s in sd_list:
                        seed_fks_needed.add(int(s.formula_key))

    idx_obj = Index(INDEX_DIR)
    idx_keys_by_fk: dict[int, frozenset[str]] = {}
    for fk in sorted(seed_fks_needed):
        a, b = idx_obj.span(fk)
        idx_keys_by_fk[fk] = frozenset(idx_obj.table.slice(a, b - a).column("key").to_pylist()) if b > a else frozenset()

    excl_by_jkey: dict[Any, frozenset[str]] = {}
    batch_items: list[tuple[str, list[RG.SeedCandidate], frozenset[str]]] = []
    jid_to_jkey: dict[str, Any] = {}
    for idx_j, jkey in enumerate(sorted(unique_jobs.keys())):
        cond, mid, _ = jkey
        sd_list, excl_base = unique_jobs[jkey]
        excl_s = set(excl_base)
        for s in sd_list:
            excl_s.update(idx_keys_by_fk.get(int(s.formula_key), frozenset()))
        if cond == "B":
            excl_s.difference_update(accepted.get(mid, set()))
        excl_f = frozenset(excl_s)
        excl_by_jkey[jkey] = excl_f
        jid = f"j{idx_j:05d}"
        jid_to_jkey[jid] = jkey
        batch_items.append((jid, sd_list, excl_f))

    t_g = time.time()
    raw_pools = {jid_to_jkey[jid]: cands for jid, cands in RG.generate_batch(batch_items, key_mode="plain_ik14", max_candidates=CAP_PER_MOL, processes=processes).items()}
    log(f"  [{ds}] Stage-1 generation: {sum(len(v) for v in raw_pools.values()):,} cands across {len(raw_pools):,} jobs in {time.time() - t_g:.1f}s")

    # Step 2: ens4 pre-filter + LPT exact key verification
    w_block = combiner.resolve(CFG.PipelineConfig.from_profile("wave_d_s4").weights)
    rfiles = list(w_block["ranker_files"])
    pairs_ds = sorted({(jkey[1], c.smiles) for jkey, cands in raw_pools.items() for c in cands})
    mols_all = cond_ctx["A"]["mols"]
    mp_all = {m: i for i, m in enumerate(mols_all)}
    uniq_smis = sorted({s for _, s in pairs_ds})
    sm_to_ki = {s: i for i, s in enumerate(uniq_smis)}
    g_mol = np.array([mp_all[m] for m, _ in pairs_ds], dtype=np.int64)
    g_ki = np.array([sm_to_ki[s] for _, s in pairs_ds], dtype=np.int64)
    r_spec = ir_stage.read_spectra(spec_p, mols_all, ranker_columns=True)
    rankers = [contrastive.Ranker(RANKER_DIR / fn, threads=processes, log=lambda *a: None) for fn in rfiles]
    res_list = contrastive.cosines_of_several(
        rankers, g_mol, g_ki, lambda codes: [uniq_smis[int(c)] for c in codes],
        r_spec, len(mols_all), None, processes=processes, log=lambda *a: None, pooling=scorers.POOLING_BEFORE,
    )
    del rankers
    p0, p1, p2, p3 = [np.asarray(x["cosine"], dtype=np.float64) for x in res_list]
    s1_parts_map = {(m, s): (float(p0[i]), float(p1[i]), float(p2[i]), float(p3[i])) for i, (m, s) in enumerate(pairs_ds)}

    buf_limit = M_GEN + RS.VERIFY_BUFFER_EXTRA
    buf_by_jkey: dict[Any, list[tuple[RG.RegioCandidate, float]]] = {}
    all_verify_pairs: list[tuple[str, int]] = []
    for jkey, cands in raw_pools.items():
        if not cands:
            continue
        cond, mid, _ = jkey
        ctx = cond_ctx[cond]
        mi = ctx["mp"][mid]
        n_c = len(cands)
        parts_arr = [np.empty(n_c, dtype=np.float64) for _ in range(4)]
        for ci, c in enumerate(cands):
            v0, v1, v2, v3 = s1_parts_map[(mid, c.smiles)]
            parts_arr[0][ci], parts_arr[1][ci], parts_arr[2][ci], parts_arr[3][ci] = v0, v1, v2, v3
        rk_z = RS.apply_anchored_zscore(parts_arr, np.full(n_c, mi, dtype=np.int64), ctx["rk_anc"])
        scored = [
            (float(rk_z[ci]) + PF_ROUTE_WEIGHT * math.log1p(int(c.n_routes)), int(c.n_routes), -int(c.min_seed_rank), c.smiles, c, float(rk_z[ci]))
            for ci, c in enumerate(cands)
        ]
        scored.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
        top_buf = [(x[4], x[5]) for x in scored[:buf_limit]]
        buf_by_jkey[jkey] = top_buf
        for c, _ in top_buf:
            all_verify_pairs.append((c.smiles, int(c.formula_key)))

    key_map = RG.resolve_exact_keys(all_verify_pairs, workers=processes)
    ret_by_jkey: dict[Any, list[dict[str, Any]]] = {}
    for jkey, buf in buf_by_jkey.items():
        excl_f = excl_by_jkey[jkey]
        seen_ck: set[str] = set()
        seen_sm: set[str] = set()
        out_j: list[dict[str, Any]] = []
        for c, rk_v in buf:
            ck = key_map.get((c.smiles, int(c.formula_key)))
            if ck is None or ck in excl_f or ck in seen_ck or c.smiles in seen_sm:
                continue
            seen_ck.add(ck)
            seen_sm.add(c.smiles)
            out_j.append({
                "s1_rank": len(out_j) + 1,
                "smiles": c.smiles,
                "key": ck,
                "formula_key": int(c.formula_key),
                "n_routes": int(c.n_routes),
                "rk_z": float(rk_v),
            })
            if len(out_j) >= M_GEN:
                break
        ret_by_jkey[jkey] = out_j

    # Step 3: Live Stage-2 scoring on ALL unique (mid, smiles) across retained novel candidates AND known shortlist rows!
    # (Including known shortlist rows lets us build exact combiner_v2 anchors from cached GLACIER/FLARE/ICEBERG in seconds!)
    all_pairs_set: set[tuple[str, str]] = set()
    for jkey, lst in ret_by_jkey.items():
        mid = jkey[1]
        for rec in lst:
            all_pairs_set.add((mid, rec["smiles"]))
    for cond in ("A", "B"):
        for mid, krows in cond_ctx[cond]["known_rows"]["noref"].items():
            for r in krows:
                all_pairs_set.add((mid, r["smiles"]))

    all_pairs = sorted(all_pairs_set)
    neural_cache_p = WORK_DIR / ds / "stage2_neural_cache.parquet"
    if neural_cache_p.is_file():
        nc_df = pd.read_parquet(neural_cache_p)
        neural_map = {
            (str(r.molecule_id), str(r.smiles)): (float(r.g2), float(r.f1), float(r.f2), float(r.ic))
            for r in nc_df.itertuples(index=False)
        }
        missing_pairs = [p for p in all_pairs if p not in neural_map]
    else:
        neural_map = {}
        missing_pairs = list(all_pairs)

    if missing_pairs:
        p_mol = np.array([mp_all[m] for m, _ in missing_pairs], dtype=np.int64)
        p_smis = [s for _, s in missing_pairs]
        log(f"  [{ds}] Stage-2 live neural scoring on {len(missing_pairs):,} unique (mol,smiles) pairs (known shortlist + novel)...")

        g2_vals = run_glacier_v2_pairs(spec_p, mols_all, p_mol, p_smis, sim_cache_root, n_workers=16, n_threads=2)
        fl_multi = fl_scorer.score_shortlist_multi(
            [FLARE_V1_CKPT, FLARE_V2_CKPT], p_mol, np.arange(len(missing_pairs), dtype=np.int64), p_smis,
            r_spec, len(mols_all), adduct_weights_tables=["legacy", "formate_equal"], pooling="weighted-mean",
            device="cpu", threads=16, processes=processes, log=log,
        )
        f1_vals = fl_multi[0]["flare_score"]
        f2_vals = fl_multi[1]["flare_score"]
        ic_vals, _ = ice_scorer.score_shortlist(
            ICEBERG_CKPT, spec_p, mols_all, p_mol, np.arange(len(missing_pairs), dtype=np.int64), p_smis,
            mode="backfill", glacier_scores=g2_vals, instrument="timsTOF", metric="hybrid",
            entropy_weight=0.5, energy_match=True, null_energy="merge204060", max_nodes=100,
            simulations=[INPUTS / "iceberg_timstof" / "simulations"], cache=sim_cache_root / "iceberg",
            device="cpu", processes=processes, log=log,
        )
        for i, (m, s) in enumerate(missing_pairs):
            neural_map[(m, s)] = (float(g2_vals[i]), float(f1_vals[i]), float(f2_vals[i]), float(ic_vals[i]))
        neural_cache_p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [(m, s, v[0], v[1], v[2], v[3]) for (m, s), v in neural_map.items()],
            columns=["molecule_id", "smiles", "g2", "f1", "f2", "ic"],
        ).to_parquet(neural_cache_p, index=False)

    # Precompute analogue index lookup once for all mols
    f_off = r_spec["off"]
    of_mol: dict[int, list[int]] = {}
    for i, m in enumerate(r_spec["mol"]):
        of_mol.setdefault(int(m), []).append(i)
    a_hidden, _ = A.read_hide(hide_noref, ref, molecules=set(mols_all))

    def _q_of(mi: int):
        idx = of_mol.get(mi, [])
        return A.query_spectra({
            "ms2_mzs": [r_spec["mz"][f_off[i] : f_off[i + 1]] for i in idx],
            "ms2_normalized_intensities": [r_spec["it"][f_off[i] : f_off[i + 1]] for i in idx],
            "precursor_mz": [r_spec["precursor"][i] for i in idx],
            "adduct": [r_spec["adduct"][i] for i in idx],
        })

    found_ana = ref_index.find({mols_all[i]: _q_of(i) for i in range(len(mols_all))}, a_hidden, processes=processes, by_polarity=False)

    all_smis_distinct = sorted({s for _, s in all_pairs})
    structs_of = dict(zip(all_smis_distinct, F.structures(all_smis_distinct, processes=processes, rules_v2=True)))
    fp_of = {s: A.fingerprint(s) for s in all_smis_distinct}
    form = analogue_term.check_form(ANA_FORM)
    assert form is not None
    regimes = scv2.molecule_regimes_from_spectra(r_spec, len(mols_all))

    # Step 4: Build known-anchored combiner_v2 + frag_v2 + ana per cond, score novel candidates, merge, and write ranked_dirs!
    ch_names = list(clean_cv2["channels"])
    scales = clean_cv2["channel_scales"]
    corr = np.asarray(clean_cv2["channel_corr"], dtype=np.float64)
    has_fla_ch = "frag_loss_ana" in ch_names

    for cond in ("A", "B"):
        ctx = cond_ctx[cond]
        # Build combiner_v2 anchors strictly from Cond's known shortlist rows (noref ranked rows == full shortlist)
        k_short_by_mid = ctx["known_rows"]["noref"]
        # Collect unique novel (mid, smiles, key, fk) for this cond
        nov_by_mid: dict[str, list[dict[str, Any]]] = {}
        seen_nov_ms: dict[str, set[str]] = {}
        for jkey, lst in ret_by_jkey.items():
            if jkey[0] != cond:
                continue
            mid = jkey[1]
            s_set = seen_nov_ms.setdefault(mid, set())
            for rec in lst:
                if rec["smiles"] not in s_set:
                    s_set.add(rec["smiles"])
                    nov_by_mid.setdefault(mid, []).append(rec)

        sp_plus_f_map: dict[tuple[str, str], float] = {}
        frag_map: dict[tuple[str, str], float] = {}
        ana_map: dict[tuple[str, str], float] = {}
        max_known_sp_diff = 0.0

        for mi, mid in enumerate(mols_all):
            krows = k_short_by_mid.get(mid, [])
            grows = nov_by_mid.get(mid, [])
            if not krows or not grows:
                continue

            # Known-anchored frag_v2
            raw_sp = [(r_spec["mz"][f_off[i] : f_off[i + 1]], r_spec["it"][f_off[i] : f_off[i + 1]], r_spec["precursor"][i], r_spec["adduct"][i]) for i in of_mol.get(mi, [])]
            sp_prep = fragment_term.prepared(raw_sp, rules_v2=True)
            k_smis = [r["smiles"] for r in krows]
            k_keys = np.array([r["key"] for r in krows], dtype=object)
            k_fks = np.array([r["formula_key"] for r in krows], dtype=np.uint64)
            g_smis = [r["smiles"] for r in grows]
            g_keys = np.array([r["key"] for r in grows], dtype=object)
            g_fks = np.array([r["formula_key"] for r in grows], dtype=np.uint64)
            n_k, n_g = len(k_smis), len(g_smis)

            g_frag = np.zeros(n_g, dtype=np.float64)
            if sp_prep:
                k_st = [structs_of[s] for s in k_smis]
                g_st = [structs_of[s] for s in g_smis]
                k_val = np.array([s is not None for s in k_st], dtype=bool)
                g_val = [s is not None for s in g_st]
                if k_val.any():
                    k_grps = {int(fk_u): np.flatnonzero((k_fks == fk_u) & k_val) for fk_u in np.unique(k_fks) if ((k_fks == fk_u) & k_val).any()}
                    tables: dict = {}
                    for sp_i, _ in sp_prep:
                        E = F.explain(k_st + g_st, sp_i, tables, FRAG_WATER)
                        E_k, E_g = E[:n_k], E[n_k:]
                        logE_g = np.log(FRAG_EPS + E_g)
                        leb_map = {fk_u: np.log(FRAG_EPS + E_k[v].mean(axis=0)) for fk_u, v in k_grps.items()}
                        for gi in range(n_g):
                            if g_val[gi] and int(g_fks[gi]) in leb_map:
                                g_frag[gi] += float((logE_g[gi] - leb_map[int(g_fks[gi])]) @ sp_i.w)
                    g_frag /= len(sp_prep)

            # Known-anchored substructure ana
            g_ana = np.zeros(n_g, dtype=np.float64)
            an = found_ana.get(mid, A.Analogues.empty())
            if len(an) > 0:
                afp = ana_structs.of(an.key)[0]
                k_sub = min(form["substructure"], len(an))
                an_smiles = ana_structs.smiles_of(an.key[:k_sub]) if k_sub else []
                comb_smis = k_smis + g_smis
                comb_keys = np.concatenate([k_keys, g_keys])
                comb_fps = [fp_of[s] for s in comb_smis]
                comb_val = np.array([f is not None for f in comb_fps], dtype=bool)
                if comb_val[:n_k].any():
                    cf = np.stack([f if f is not None else np.zeros(A.N_FP_BYTES, np.uint8) for f in comb_fps])
                    cand_mols = [analogue_term._mol(x) if v else None for x, v in zip(comb_smis, comb_val)] if k_sub else [None] * len(comb_smis)
                    sub = analogue_term.substructure_relation(cand_mols, [analogue_term._mol(x) for x in list(an_smiles)[:k_sub]], an.shift[:k_sub]) if k_sub else np.zeros((len(comb_smis), 0), dtype=bool)
                    K_all = analogue_term.form_K(form, cf, comb_keys, [(an, afp)], list(an.key[:k_sub]), sub)
                    K_all[~comb_val] = 0.0
                    K_k, K_g = K_all[:n_k], K_all[n_k:]
                    lkb_map = {int(fk_u): float(np.log(ANA_EPS + K_k[np.flatnonzero((k_fks == fk_u) & comb_val[:n_k])].mean())) for fk_u in np.unique(k_fks) if ((k_fks == fk_u) & comb_val[:n_k]).any()}
                    for gi in range(n_g):
                        if comb_val[n_k + gi] and int(g_fks[gi]) in lkb_map:
                            g_ana[gi] = float(np.log(ANA_EPS + K_g[gi]) - lkb_map[int(g_fks[gi])])

            # Build single-molecule combiner_v2 anchor strictly from shortlisted known rows (exact rk_z + exact shift!)
            short_krows = [r for r in krows if math.isfinite(r["simulated"]) or (r["fragment"] or 0.0) != 0.0 or (r["analogue"] or 0.0) != 0.0]
            if not short_krows:
                short_krows = krows
            k_rk = np.array([ctx["rk_z_by_mid_key"].get((mid, r["key"]), np.nan) for r in short_krows], dtype=np.float64)
            k_gl = np.array([neural_map[(mid, r["smiles"])][0] for r in short_krows], dtype=np.float64)
            k_f1 = np.array([neural_map[(mid, r["smiles"])][1] for r in short_krows], dtype=np.float64)
            k_f2 = np.array([neural_map[(mid, r["smiles"])][2] for r in short_krows], dtype=np.float64)
            k_ic = np.array([neural_map[(mid, r["smiles"])][3] for r in short_krows], dtype=np.float64)
            k_fla = np.array([(r["fragment"] or 0.0) + (r["analogue"] or 0.0) for r in short_krows], dtype=np.float64)
            k_gl_bf = scv2.prepare_glacier_with_backfill(k_gl, k_ic, backfill=clean_cv2["iceberg_backfill_into_glacier"], backfill_scale=clean_cv2["iceberg_backfill_scale"])

            ch_k = {"ranker": k_rk, "glacier": k_gl_bf, "flare_v1": k_f1, "flare_v2": k_f2, "iceberg": k_ic, "frag_loss_ana": k_fla}
            rw = clean_cv2["regime_weights"][regimes[mi]]
            w_full = np.array([float(rw[c]) for c in ch_names], dtype=np.float64)
            mol_has = np.array([bool(np.isfinite(ch_k[c]).any()) for c in ch_names], dtype=bool)
            min_v = np.array([float(np.nanmin(ch_k[c])) if mol_has[ci] else 0.0 for ci, c in enumerate(ch_names)], dtype=np.float64)
            w_act = np.where(mol_has & (w_full > 0.0), w_full, 0.0)
            renorm = float(clean_cv2["regime_renorm"][regimes[mi]])
            if w_act.sum() > 0.0 and ((w_full > 0.0) & (~mol_has)).any():
                vf = float(w_full @ corr @ w_full)
                va = float(w_act @ corr @ w_act)
                if vf > 1e-12 and va > 1e-12:
                    renorm *= min(max(math.sqrt(vf / va), 0.5), 3.0)
            eff_w = w_act * renorm
            z_k = np.column_stack([np.where(mol_has[ci], np.where(np.isfinite(ch_k[c]), ch_k[c], min_v[ci]) / float(scales[c]), 0.0) for ci, c in enumerate(ch_names)])
            raw_k = z_k @ eff_w
            k_sp_true = np.array([r["sp_plus_f"] for r in short_krows], dtype=np.float64)
            k_form_arr = np.array([r["formula"] for r in short_krows], dtype=np.float64)
            shift = float(np.median(k_sp_true - (k_form_arr + raw_k + (0.0 if has_fla_ch else k_fla))))
            k_sp_recon = k_form_arr + raw_k + shift + (0.0 if has_fla_ch else k_fla)
            max_known_sp_diff = max(max_known_sp_diff, float(np.median(np.abs(k_sp_recon - k_sp_true))))

            # Score novel candidates with frozen anchor
            g_rk = np.array([r["rk_z"] for r in grows], dtype=np.float64)
            g_gl = np.array([neural_map[(mid, r["smiles"])][0] for r in grows], dtype=np.float64)
            g_f1 = np.array([neural_map[(mid, r["smiles"])][1] for r in grows], dtype=np.float64)
            g_f2 = np.array([neural_map[(mid, r["smiles"])][2] for r in grows], dtype=np.float64)
            g_ic = np.array([neural_map[(mid, r["smiles"])][3] for r in grows], dtype=np.float64)
            g_fla = f_w * g_frag + an_w * g_ana
            g_gl_bf = scv2.prepare_glacier_with_backfill(g_gl, g_ic, backfill=clean_cv2["iceberg_backfill_into_glacier"], backfill_scale=clean_cv2["iceberg_backfill_scale"])
            ch_g = {"ranker": g_rk, "glacier": g_gl_bf, "flare_v1": g_f1, "flare_v2": g_f2, "iceberg": g_ic, "frag_loss_ana": g_fla}
            z_g = np.column_stack([np.where(mol_has[ci], np.where(np.isfinite(ch_g[c]), ch_g[c], min_v[ci]) / float(scales[c]), 0.0) for ci, c in enumerate(ch_names)])
            sp_g = (z_g @ eff_w) + shift + (0.0 if has_fla_ch else g_fla)
            for gi, r in enumerate(grows):
                f_term = a_w * ctx["fllr_by_mid_fk"].get((mid, int(r["formula_key"])), 0.0)
                sp_plus_f_map[(mid, r["smiles"])] = float(f_term + sp_g[gi])
                frag_map[(mid, r["smiles"])] = float(f_w * g_frag[gi])
                ana_map[(mid, r["smiles"])] = float(an_w * g_ana[gi])

        log(f"  [{ds}] Cond {cond} known combiner_v2 anchor parity max_mol_median_diff = {max_known_sp_diff:.2e}")
        assert max_known_sp_diff < 0.5, f"combiner_v2 anchor parity mismatch on {ds} Cond {cond}: {max_known_sp_diff}"

        # Merge and write var_A / var_B ranked_dirs for both noref and twins!
        for mode in ("noref", "twins"):
            out_dir = WORK_DIR / "ranked_dirs" / f"var_{cond}" / mode / ds
            out_dir.mkdir(parents=True, exist_ok=True)
            out_mids, out_ranks, out_keys, out_smis = [], [], [], []
            out_fks, out_franks, out_scores, out_priors = [], [], [], []
            out_formula, out_spectral, out_fragment, out_analogue = [], [], [], []
            out_lib_cos, out_lib_spec, out_prom, out_source, out_sim = [], [], [], [], []
            mt_rows = []
            for mid in mols_all:
                krows = ctx["known_rows"][mode].get(mid, [])
                jkey = cm_to_job.get((cond, mode, mid))
                n_raw = ret_by_jkey.get(jkey, []) if jkey is not None else []
                nrows = [
                    {
                        "key": r["key"],
                        "smiles": r["smiles"],
                        "formula_key": int(r["formula_key"]),
                        "formula_rank": int(ctx["frank_by_mid_fk"].get((mid, int(r["formula_key"])), 1)),
                        "formula": float(a_w * ctx["fllr_by_mid_fk"].get((mid, int(r["formula_key"])), 0.0)),
                        "spectral": float(b_w * r["rk_z"]),
                        "fragment": frag_map.get((mid, r["smiles"]), 0.0),
                        "analogue": ana_map.get((mid, r["smiles"]), 0.0),
                        "library_cosine": float("nan"),
                        "library_spectra": 0,
                        "promoted": False,
                        "source": RS.REGIO_SOURCE,
                        "simulated": float(c_w * neural_map[(mid, r["smiles"])][0]) if math.isfinite(neural_map[(mid, r["smiles"])][0]) else float("nan"),
                        "sp_plus_f": sp_plus_f_map.get((mid, r["smiles"]), float("nan")),
                        "n_routes": int(r["n_routes"]),
                        "s1_rank": int(r["s1_rank"]),
                    }
                    for r in n_raw
                ]
                merged = RS.merge_molecule_candidates(krows, nrows, keep=CUT, **LOCKED_POLICY)
                n_w = len(merged)
                mt_rows.append({
                    "molecule_id": mid,
                    "isomer_status": "ok" if n_w > 0 else "empty",
                    "status": "ranked" if n_w > 0 else "fallback",
                    "n_spectra": 1,
                    "n_candidates": n_w,
                    "n_with_reference": sum(1 for r in merged if math.isfinite(r["library_cosine"])),
                    "n_promoted": sum(1 for r in merged if r["promoted"]),
                    "n_guesses": min(n_w, CUT) if n_w > 0 else 1,
                })
                for rk_i, row in enumerate(merged, start=1):
                    out_mids.append(mid)
                    out_ranks.append(rk_i)
                    out_keys.append(row["key"])
                    out_smis.append(row["smiles"])
                    out_fks.append(int(row["formula_key"]))
                    out_franks.append(int(row["formula_rank"]))
                    out_scores.append(float(row["score"]))
                    out_priors.append(float(row["prior"]))
                    out_formula.append(float(row["formula"]))
                    out_spectral.append(row["spectral"])
                    out_fragment.append(row["fragment"])
                    out_analogue.append(row["analogue"])
                    out_lib_cos.append(float(row["library_cosine"]))
                    out_lib_spec.append(int(row["library_spectra"]))
                    out_prom.append(bool(row["promoted"]))
                    out_source.append(str(row["source"]))
                    out_sim.append(float(row["simulated"]))

            ranked = pa.table(
                {
                    "molecule_id": pa.array(out_mids, pa.string()),
                    "rank": pa.array(np.array(out_ranks, dtype=np.int32)),
                    "key": pa.array(out_keys, pa.string()),
                    "smiles": pa.array(out_smis, pa.string()),
                    "formula_key": pa.array(np.array(out_fks, dtype=np.uint64), pa.uint64()),
                    "formula_rank": pa.array(np.array(out_franks, dtype=np.int32)),
                    "score": pa.array(np.array(out_scores, dtype=np.float64)),
                    "prior": pa.array(np.array(out_priors, dtype=np.float64)),
                    "formula": pa.array(np.array(out_formula, dtype=np.float64)),
                    "spectral": pa.array(out_spectral, pa.float64(), from_pandas=True),
                    "fragment": pa.array(out_fragment, pa.float64(), from_pandas=True),
                    "analogue": pa.array(out_analogue, pa.float64(), from_pandas=True),
                    "library_cosine": pa.array(np.array(out_lib_cos, dtype=np.float64), pa.float64(), from_pandas=True),
                    "library_spectra": pa.array(np.array(out_lib_spec, dtype=np.int32)),
                    "promoted": pa.array(out_prom, pa.bool_()),
                    "source": pa.array(out_source, pa.string()),
                    "simulated": pa.array(np.array(out_sim, dtype=np.float64), pa.float64(), from_pandas=True),
                },
                schema=fusion.RANKED_SCHEMA,
            )
            pq.write_table(ranked, out_dir / "ranked.parquet", compression="zstd")
            pq.write_table(pa.Table.from_pylist(mt_rows, schema=fusion.MOLECULE_SCHEMA), out_dir / "molecules.parquet", compression="zstd")


def score_dir_mrr(ranked_dir: Path, all_mids: list[str], accepted: dict[str, set[str]]) -> tuple[dict[str, float], dict[str, float], dict[str, int]]:
    df = pq.read_table(ranked_dir / "ranked.parquet", columns=["molecule_id", "rank", "key", "source"]).to_pandas()
    df = df[df["rank"] <= CUT]
    rr_map = {m: 0.0 for m in all_mids}
    pl_map = {m: float("nan") for m in all_mids}
    ng_map = {m: 0 for m in all_mids}
    for mid, g in df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        acc = accepted.get(mid_s, set())
        g_s = g.sort_values("rank", kind="mergesort")
        ng_map[mid_s] = int((g_s["source"].astype(str) != fusion.SOURCE).sum())
        for rk, k in zip(g_s["rank"].to_numpy(int), g_s["key"].astype(str)):
            if k in acc:
                rr_map[mid_s] = 1.0 / float(rk)
                pl_map[mid_s] = float(rk)
                break
    return rr_map, pl_map, ng_map


def summarize_lao_slice(
    mids: list[str],
    rr_bA: dict[str, float],
    pl_bA: dict[str, float],
    rr_vA: dict[str, float],
    pl_vA: dict[str, float],
    rr_vB: dict[str, float],
    pl_vB: dict[str, float],
    ng_vA: dict[str, int],
) -> dict[str, Any]:
    n = len(mids)
    if n == 0:
        return {"n": 0}
    bA = np.array([rr_bA[m] for m in mids], dtype=np.float64)
    vA = np.array([rr_vA[m] for m in mids], dtype=np.float64)
    vB = np.array([rr_vB[m] for m in mids], dtype=np.float64)
    pbA = np.array([pl_bA[m] for m in mids], dtype=np.float64)
    pvA = np.array([pl_vA[m] for m in mids], dtype=np.float64)
    pvB = np.array([pl_vB[m] for m in mids], dtype=np.float64)
    ng = np.array([ng_vA[m] for m in mids], dtype=np.float64)

    h_vec = vA - bA  # <= 0 is harm (matches judge.py lao convention!)
    g_vec = vB
    out: dict[str, Any] = {
        "n": n,
        "base_A_mrr25": round(float(bA.mean()), 4),
        "var_A_mrr25": round(float(vA.mean()), 4),
        "H_mrr25": round(float(h_vec.mean()), 4),
        "H_mrr25_ci95": paired_boot_ci(h_vec),
        "H_top1": round(float((pvA == 1).mean() - (pbA == 1).mean()), 4),
        "n_harmed_A": int((h_vec < -1e-12).sum()),
        "G_mrr25": round(float(g_vec.mean()), 4),
        "G_mrr25_ci95": paired_boot_ci(g_vec),
        "G_hit25": round(float((np.isfinite(pvB) & (pvB <= CUT)).mean()), 4),
        "mean_gen_in_top25": round(float(ng.mean()), 3),
    }
    for lbl, p_val in (("net_p15", 0.15), ("net_p25", 0.25), ("net_p35", 0.35)):
        nv = (1.0 - p_val) * h_vec + p_val * g_vec
        out[lbl] = round(float(nv.mean()), 4)
        out[f"{lbl}_ci95"] = paired_boot_ci(nv)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Single locked CASMI 2022 + 2017 external evaluation for Track 2B v2.")
    ap.add_argument("--workers", type=int, default=28)
    args = ap.parse_args()

    if not PASS_RECORD.is_file() or "PASS" not in PASS_RECORD.read_text(encoding="utf-8"):
        raise PermissionError(f"STRICT CASMI LOCK: missing reviewer PASS record at {PASS_RECORD}")

    t0 = time.time()
    base_cfg = CFG.PipelineConfig.from_profile("wave_d_s4")
    sim_cache_root = WORK_DIR / "sim_cache"
    for d in (sim_cache_root / "glacier_pos", sim_cache_root / "glacier_neg", sim_cache_root / "iceberg"):
        d.mkdir(parents=True, exist_ok=True)

    ref = Reference(REFERENCE_DIR)
    ref_index = A.AnalogueIndex(ref, log=log)
    ana_structs = A.Structures()

    lao_summary: dict[str, Any] = {
        "locked_policy": LOCKED_POLICY,
        "k_seeds": K_SEEDS,
        "m_gen": M_GEN,
        "reviewer_pass_record": str(PASS_RECORD.relative_to(ROOT)),
        "datasets": {},
    }

    for ds in EXTERNAL_DATASETS:
        log(f"\n==================== LOCKED EXTERNAL CHECK: {ds} ====================")
        spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        hide_nr = EVAL_RUNS / ds / "up_to_3_spectra" / "hide_noref.parquet"
        hide_tw = EVAL_RUNS / ds / "up_to_3_spectra" / "hide_twins.parquet"
        _, accepted, slices = build_external_slices(ds)

        d_A, d_B = prepare_candidates(ds, spec_p, base_cfg, accepted, args.workers)
        cos_A = ensure_cosine_caches(ds, "condA", d_A, spec_p, base_cfg, threads=args.workers, processes=args.workers)
        cos_B = ensure_cosine_caches(ds, "condB", d_B, spec_p, base_cfg, threads=args.workers, processes=args.workers)

        bA_nr, bA_tw = run_wave_d_s4_baseline(ds, "A", d_A, spec_p, hide_nr, hide_tw, base_cfg, cos_A, sim_cache_root, threads=args.workers, processes=args.workers)
        bB_nr, bB_tw = run_wave_d_s4_baseline(ds, "B", d_B, spec_p, hide_nr, hide_tw, base_cfg, cos_B, sim_cache_root, threads=args.workers, processes=args.workers)

        augment_dataset_locked(
            ds, spec_p, hide_nr,
            cand_dirs={"A": d_A, "B": d_B},
            base_dirs={("A", "noref"): bA_nr, ("A", "twins"): bA_tw, ("B", "noref"): bB_nr, ("B", "twins"): bB_tw},
            cos_caches_by_cond={"A": cos_A, "B": cos_B},
            accepted=accepted,
            sim_cache_root=sim_cache_root,
            ref=ref, ref_index=ref_index, ana_structs=ana_structs,
            processes=args.workers,
        )

        # Compute paired LAO summary
        ds_out: dict[str, Any] = {}
        all_mids = slices["all"]
        for mode in ("noref", "twins"):
            rr_bA, pl_bA, _ = score_dir_mrr(WORK_DIR / "ranked_dirs" / "base_A" / mode / ds, all_mids, accepted)
            rr_vA, pl_vA, ng_vA = score_dir_mrr(WORK_DIR / "ranked_dirs" / "var_A" / mode / ds, all_mids, accepted)
            rr_vB, pl_vB, _ = score_dir_mrr(WORK_DIR / "ranked_dirs" / "var_B" / mode / ds, all_mids, accepted)
            mode_out = {}
            log(f"\n--- {ds} ({mode}) ---")
            for sname, smids in slices.items():
                srec = summarize_lao_slice(smids, rr_bA, pl_bA, rr_vA, pl_vA, rr_vB, pl_vB, ng_vA)
                mode_out[sname] = srec
                log(
                    f"  {sname:<28s} (n={srec['n']:3d}): BaseA={srec['base_A_mrr25']:.4f} | "
                    f"H={srec['H_mrr25']:+.4f} (nH={srec['n_harmed_A']:2d}, H_t1={srec['H_top1']:+.4f}, gen={srec['mean_gen_in_top25']:.3f}) | "
                    f"G={srec['G_mrr25']:.4f} (T25={100*srec['G_hit25']:4.1f}%) | "
                    f"Net25={srec['net_p25']:+.4f} {srec['net_p25_ci95']} | Net35={srec['net_p35']:+.4f}"
                )
            ds_out[mode] = mode_out
        lao_summary["datasets"][ds] = ds_out

    lao_summary["elapsed_s"] = round(time.time() - t0, 2)
    OUT_LAO_JSON.write_text(json.dumps(lao_summary, indent=2) + "\n")
    log(f"\nLOCKED EXTERNAL CHECK COMPLETE in {lao_summary['elapsed_s']}s -> {OUT_LAO_JSON}")


if __name__ == "__main__":
    main()
