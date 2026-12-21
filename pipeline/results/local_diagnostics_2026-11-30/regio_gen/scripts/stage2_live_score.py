"""Part 3B — Live Stage-2 Full `wave_d_s4` Neural & Evidence Scoring on Retained Novel Regioisomers.

Scores EVERY unique retained `(dataset, molecule_id, smiles)` across Condition (A) & Condition (B)
in BOTH `noref` and `twins` modes (~17,281 pairs, ~16,740 unique SMILES) LIVE using:
  1. Routed timsTOF `GLACIER v2` (`s3_arm3_v2.pt` pos `mh` energy-matched `merge204060` +
     `s3_neg_v2.pt` neg `adduct_energy` `35ev`, `hybrid` `0.5`).
  2. Dual `FLARE` MaxSim (`flare_v1_last.pt` `legacy` + `flare_v2_ema.pt` `formate_equal`, `combined`).
  3. `ICEBERG 2.1 timsTOF` backfill (`iceberg_timstof_inten_best.pt`, `hybrid` `0.5`, `merge204060`)
     on `[M+Na]+`/`[M+K]+`-only molecules where GLACIER is NaN.
  4. Known-anchored `frag_v2` (`rules_v2=True, water=2, eps=0.2`, anchored to known shortlist `Ebar`).
  5. Known-anchored `substructure ana` (`substructure=5, pool=top3, modes=pooled, eps=0.05`, anchored
     to known shortlist `Kbar`).

Verifies live parity against cached `wave_d_s4` dev tables on known answers for EVERY scorer!
STRICT CASMI LOCK: dev folds 0-4 (`enveda_natural_products`, `public_natural_products`) ONLY.
Writes ONLY to `/home/dean/mass-spec-exp-regio-gen/build/regio_gen/`.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

WORKTREE_ROOT = Path("/home/dean/mass-spec-exp-regio-gen")
sys.path.insert(0, str(WORKTREE_ROOT))

import numpy as np
import pandas as pd

from pipeline.flare import scorer as fl_scorer
from pipeline.iceberg import scorer as ice_scorer
from pipeline.isomer_rank import (
    analogue as A,
    analogue_term,
    fragment_term,
    fragments as F,
    simulated,
    stage,
)
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS

from build.regio_gen.bench_stage1_reach import (
    EVAL_RUNS,
    OUT_DIR,
    assert_no_casmi,
    load_np_packs,
)

GLACIER_POS_CKPT = INPUTS / "glacier" / "s3_arm3_v2.pt"
GLACIER_NEG_CKPT = INPUTS / "glacier" / "s3_neg_v2.pt"
FLARE_V1_CKPT = INPUTS / "flare" / "flare_v1_last.pt"
FLARE_V2_CKPT = INPUTS / "flare" / "flare_v2_ema.pt"
ICEBERG_CKPT = INPUTS / "iceberg" / "iceberg_timstof_inten_best.pt"
REFERENCE_DIR = INPUTS / "isomer_rank" / "reference"

ANA_FORM = {"substructure": 5, "pool": "top3", "modes": "pooled"}
FRAG_EPS = 0.2
FRAG_WATER = 2
ANA_EPS = 0.05


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _adduct_tag(adduct: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in adduct).strip("_")


# ----------------------------------------------------------------------------------- GLACIER v2 live scoring


def run_glacier_v2_dataset(
    ds: str,
    mols: list[str],
    mol_arr: np.ndarray,
    smiles_list: list[str],
    cache_root: Path,
    *,
    n_workers: int = 16,
    n_threads: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    t0 = time.time()
    spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
    spectra, spec_counts = simulated.query_spectra_routed(
        spec_p,
        mols,
        null_policy="merge204060",
        merge_mode="bpi",
        energy_match=True,
        neg_mode="adduct_energy",
        neg_instrument="timsTOF",
        pos_mode="mh",
        neg_null_policy="35ev",
        ion_loss_mode="legacy",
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
                neg_ad, neg_inst = entry[6], entry[7]
                for ev, _ in plan:
                    neg_need_by_key.setdefault((neg_ad, float(ev), neg_inst), set()).add(s_val)
            else:
                for ev, _ in plan:
                    pos_need_by_e.setdefault(float(ev), set()).add(s_val)

    # Positive simulations (s3_arm3_v2.pt, timsTOF, [M+H]+)
    pos_sims_by_energy: dict[float, dict] = {}
    if pos_need_by_e:
        pos_jobs = {("[M+H]+", ev, "timsTOF"): sorted(ws) for ev, ws in sorted(pos_need_by_e.items())}
        pos_caches = {
            ("[M+H]+", ev, "timsTOF"): cache_root / "pos" / f"e{int(round(ev))}"
            for ev in sorted(pos_need_by_e)
        }
        # Check worktree cache first
        held_pos: dict[float, dict] = {}
        miss_pos_jobs: dict[tuple[str, float, str], list[str]] = {}
        for ev, ws in sorted(pos_need_by_e.items()):
            cdir = pos_caches[("[M+H]+", ev, "timsTOF")]
            held = simulated.store_lookup([cdir], ws, adduct="[M+H]+", energy=ev, instrument="timsTOF", log=lambda *a: None) if cdir.is_dir() else {}
            held_pos[ev] = held
            miss = sorted(ws - set(held))
            if miss:
                miss_pos_jobs[("[M+H]+", ev, "timsTOF")] = miss
        made_pos: dict[tuple[str, float, str], dict] = {}
        if miss_pos_jobs:
            made_pos, _ = simulated.simulate_missing_multi(
                miss_pos_jobs,
                GLACIER_POS_CKPT,
                None,
                processes=n_workers,
                threads=n_threads,
                caches={k: pos_caches[k] for k in miss_pos_jobs},
                device="cpu",
                log=log,
            )
        for ev in sorted(pos_need_by_e):
            st = ("[M+H]+", ev, "timsTOF")
            pos_sims_by_energy[ev] = {**held_pos[ev], **made_pos.get(st, {})}

    # Negative simulations (s3_neg_v2.pt, timsTOF, native adducts)
    neg_sims_by_key: dict[tuple[str, float, str], dict] = {}
    if neg_need_by_key:
        neg_caches = {
            (ad, ev, inst): cache_root / "neg" / _adduct_tag(ad) / f"e{int(round(ev))}"
            for (ad, ev, inst) in sorted(neg_need_by_key)
        }
        held_neg: dict[tuple[str, float, str], dict] = {}
        miss_neg_jobs: dict[tuple[str, float, str], list[str]] = {}
        for k, ws in sorted(neg_need_by_key.items()):
            cdir = neg_caches[k]
            held = simulated.store_lookup([cdir], ws, adduct=k[0], energy=k[1], instrument=k[2], log=lambda *a: None) if cdir.is_dir() else {}
            held_neg[k] = held
            miss = sorted(ws - set(held))
            if miss:
                miss_neg_jobs[k] = miss
        made_neg: dict[tuple[str, float, str], dict] = {}
        if miss_neg_jobs:
            made_neg, _ = simulated.simulate_missing_multi(
                miss_neg_jobs,
                GLACIER_NEG_CKPT,
                None,
                processes=n_workers,
                threads=n_threads,
                caches={k: neg_caches[k] for k in miss_neg_jobs},
                device="cpu",
                log=log,
            )
        for k in sorted(neg_need_by_key):
            neg_sims_by_key[k] = {**held_neg[k], **made_neg.get(k, {})}

    out = np.full(len(smiles_list), np.nan, dtype=np.float64)
    if len(sel) > 0:
        cos = simulated.routed_cosines(
            sel_mol,
            sel_sm,
            spectra,
            pos_sims_by_energy,
            {},
            processes=min(28, os.cpu_count() or 1),
            metric="hybrid",
            metric_scope="all",
            entropy_weight=0.5,
            neg_sims_by_key=neg_sims_by_key,
            pos_sims_by_key=None,
        )
        out[sel] = cos
    dt = round(time.time() - t0, 2)
    log(f"  GLACIER v2 ({ds}): scored {int(np.isfinite(out).sum()):,}/{len(out):,} rows in {dt}s")
    return out, {"seconds": dt, "n_scored": int(np.isfinite(out).sum()), "n_pos_settings": len(pos_need_by_e), "n_neg_settings": len(neg_need_by_key)}


# ----------------------------------------------------------------------------------- Known-anchored frag_v2 & ana


def score_anchored_frag_v2(
    ds: str,
    pk: dict[str, Any],
    sel_mols: list[str],
    gen_rows_by_mol: dict[str, list[tuple[str, int]]],  # mid -> [(smiles, fk), ...]
    *,
    cond: str,
    processes: int = 28,
) -> tuple[dict[tuple[str, str], float], float]:
    """Compute known-anchored `frag_v2` (rules_v2=True, water=2, eps=0.2, equal centring).

    For each molecule `m` and formula `fk`, `Ebar(p)` is computed STRICTLY over the known shortlist
    rows of `(m, fk)` (under `cond` A or B) so generated candidates NEVER shift known candidates' `frag_v2`.
    Returns `(frag_map[(mid, smiles)] -> float, max_parity_diff_on_known_answers)`.
    """
    t0 = time.time()
    spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
    fspec = stage.read_spectra(spec_p, sel_mols, ranker_columns=True)
    f_off = fspec["off"]
    of_mol: dict[int, list[int]] = {}
    for i, m in enumerate(fspec["mol"]):
        of_mol.setdefault(int(m), []).append(i)

    mid_to_pk_mi = {m: i for i, m in enumerate(pk["mols"])}
    keep_mask = np.ones(len(pk["mol_arr"]), dtype=bool) if cond == "A" else (~pk["is_ans"])
    in_sh = pk["in_shortlist"] & keep_mask

    # Collect all distinct SMILES needed (known shortlist of sel_mols + novel generated SMILES)
    known_rows_by_mid: dict[str, np.ndarray] = {}
    all_smis: set[str] = set()
    sel_pk_mis = {mid_to_pk_mi[m]: m for m in sel_mols}
    for r in np.flatnonzero(in_sh):
        mi = int(pk["mol_arr"][r])
        if mi in sel_pk_mis:
            mid = sel_pk_mis[mi]
            known_rows_by_mid.setdefault(mid, []).append(r)
            all_smis.add(str(pk["smiles"][r]))
    for mid, lst in gen_rows_by_mol.items():
        for smi, _ in lst:
            all_smis.add(smi)

    distinct = sorted(all_smis)
    structs_of = dict(zip(distinct, F.structures(distinct, processes=processes, rules_v2=True)))

    out_map: dict[tuple[str, str], float] = {}
    max_par_diff = 0.0
    for idx_m, mid in enumerate(sel_mols):
        raw_sp = [
            (fspec["mz"][f_off[i] : f_off[i + 1]], fspec["it"][f_off[i] : f_off[i + 1]], fspec["precursor"][i], fspec["adduct"][i])
            for i in of_mol.get(idx_m, [])
        ]
        sp_prep = fragment_term.prepared(raw_sp, rules_v2=True)
        k_rows = np.array(known_rows_by_mid.get(mid, []), dtype=np.int64)
        g_list = gen_rows_by_mol.get(mid, [])
        if not sp_prep or len(k_rows) == 0:
            for smi, _ in g_list:
                out_map[(mid, smi)] = 0.0
            continue

        k_smis = [str(pk["smiles"][r]) for r in k_rows.tolist()]
        k_fks = pk["fk"][k_rows]
        k_structs = [structs_of[s] for s in k_smis]
        k_valid = np.array([s is not None for s in k_structs], dtype=bool)
        if not k_valid.any():
            for smi, _ in g_list:
                out_map[(mid, smi)] = 0.0
            continue

        g_smis = [s for s, _ in g_list]
        g_fks = np.array([fk for _, fk in g_list], dtype=np.uint64)
        g_structs = [structs_of[s] for s in g_smis]
        g_valid = np.array([s is not None for s in g_structs], dtype=bool)

        # Combine structs for single F.explain call per spectrum, but anchor Ebar STRICTLY to known rows!
        n_k = len(k_structs)
        comb_structs = k_structs + g_structs
        k_frag = np.zeros(n_k, dtype=np.float64)
        g_frag = np.zeros(len(g_structs), dtype=np.float64)

        k_groups: dict[int, np.ndarray] = {}
        for fk_u in np.unique(k_fks):
            v = np.flatnonzero((k_fks == fk_u) & k_valid)
            if len(v):
                k_groups[int(fk_u)] = v

        tables: dict = {}
        for sp, _ in sp_prep:
            E = F.explain(comb_structs, sp, tables, FRAG_WATER)
            E_k = E[:n_k]
            E_g = E[n_k:]
            logE_k = np.log(FRAG_EPS + E_k)
            logE_g = np.log(FRAG_EPS + E_g)
            # Precompute known equal-weighted mean Ebar per formula
            log_ebar_by_fk: dict[int, np.ndarray] = {}
            for fk_u, v in k_groups.items():
                ebar = E_k[v].mean(axis=0)
                leb = np.log(FRAG_EPS + ebar)
                log_ebar_by_fk[fk_u] = leb
                k_frag[v] += (logE_k[v] - leb) @ sp.w
            for gi in range(len(g_structs)):
                if not g_valid[gi]:
                    continue
                leb = log_ebar_by_fk.get(int(g_fks[gi]))
                if leb is not None:
                    g_frag[gi] += (logE_g[gi] - leb) @ sp.w

        k_frag /= len(sp_prep)
        g_frag /= len(sp_prep)
        if cond == "A":
            # Parity check against cached pk["frag_v2"] on known shortlist rows!
            diff = float(np.max(np.abs(k_frag - pk["frag_v2"][k_rows])))
            max_par_diff = max(max_par_diff, diff)
        for gi, smi in enumerate(g_smis):
            out_map[(mid, smi)] = float(g_frag[gi])

    log(f"  frag_v2 ({ds}, Cond {cond}): {len(out_map):,} novel rows in {time.time() - t0:.1f}s (known parity max_diff={max_par_diff:.2e})")
    return out_map, max_par_diff


def score_anchored_ana(
    ds: str,
    pk: dict[str, Any],
    sel_mols: list[str],
    gen_rows_by_mol: dict[str, list[tuple[str, str, int]]],  # mid -> [(smiles, ckey, fk), ...]
    *,
    cond: str,
    ref: Reference,
    ref_index: A.AnalogueIndex,
    ana_structs: A.Structures,
    processes: int = 28,
) -> tuple[dict[tuple[str, str], float], float]:
    """Compute known-anchored `substructure ana` (substructure=5, pool=top3, modes=pooled, eps=0.05)."""
    t0 = time.time()
    spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
    hide_p = EVAL_RUNS / ds / "up_to_3_spectra" / "hide_noref.parquet"
    fspec = stage.read_spectra(spec_p, sel_mols, ranker_columns=True)
    f_off = fspec["off"]
    of_mol: dict[int, list[int]] = {}
    for i, m in enumerate(fspec["mol"]):
        of_mol.setdefault(int(m), []).append(i)

    a_hidden, _ = A.read_hide(hide_p, ref, molecules=set(sel_mols))

    def _q_of(idx_m: int):
        idx = of_mol.get(idx_m, [])
        return A.query_spectra({
            "ms2_mzs": [fspec["mz"][f_off[i] : f_off[i + 1]] for i in idx],
            "ms2_normalized_intensities": [fspec["it"][f_off[i] : f_off[i + 1]] for i in idx],
            "precursor_mz": [fspec["precursor"][i] for i in idx],
            "adduct": [fspec["adduct"][i] for i in idx],
        })

    found = ref_index.find({sel_mols[i]: _q_of(i) for i in range(len(sel_mols))}, a_hidden, processes=processes, by_polarity=False)

    mid_to_pk_mi = {m: i for i, m in enumerate(pk["mols"])}
    keep_mask = np.ones(len(pk["mol_arr"]), dtype=bool) if cond == "A" else (~pk["is_ans"])
    in_sh = pk["in_shortlist"] & keep_mask

    known_rows_by_mid: dict[str, list[int]] = {}
    all_smis: set[str] = set()
    sel_pk_mis = {mid_to_pk_mi[m]: m for m in sel_mols}
    for r in np.flatnonzero(in_sh):
        mi = int(pk["mol_arr"][r])
        if mi in sel_pk_mis:
            mid = sel_pk_mis[mi]
            known_rows_by_mid.setdefault(mid, []).append(r)
            all_smis.add(str(pk["smiles"][r]))
    for lst in gen_rows_by_mol.values():
        for smi, _, _ in lst:
            all_smis.add(smi)

    fp_of = {s: A.fingerprint(s) for s in all_smis}

    out_map: dict[tuple[str, str], float] = {}
    max_par_diff = 0.0
    form = analogue_term.check_form(ANA_FORM)
    assert form is not None

    for mid in sel_mols:
        an = found.get(mid, A.Analogues.empty())
        k_rows = np.array(known_rows_by_mid.get(mid, []), dtype=np.int64)
        g_list = gen_rows_by_mol.get(mid, [])
        if len(an) == 0 or len(k_rows) == 0:
            for smi, _, _ in g_list:
                out_map[(mid, smi)] = 0.0
            continue

        afp = ana_structs.of(an.key)[0]
        an_smiles = ana_structs.smiles_of(an.key[: form["substructure"]])
        k_smis = [str(pk["smiles"][r]) for r in k_rows.tolist()]
        k_keys = np.array([str(pk["keys"][r]) for r in k_rows.tolist()], dtype=object)
        k_fks = pk["fk"][k_rows]
        g_smis = [s for s, _, _ in g_list]
        g_keys = np.array([ck for _, ck, _ in g_list], dtype=object)
        g_fks = np.array([fk for _, _, fk in g_list], dtype=np.uint64)

        n_k = len(k_smis)
        comb_smis = k_smis + g_smis
        comb_keys = np.concatenate([k_keys, g_keys]) if len(g_keys) else k_keys
        comb_fps = [fp_of[s] for s in comb_smis]
        comb_valid = np.array([f is not None for f in comb_fps], dtype=bool)
        if not comb_valid[:n_k].any():
            for smi in g_smis:
                out_map[(mid, smi)] = 0.0
            continue

        cf = np.stack([f if f is not None else np.zeros(A.N_FP_BYTES, np.uint8) for f in comb_fps])
        k_sub = min(form["substructure"], len(an))
        cand_mols = [analogue_term._mol(x) if v else None for x, v in zip(comb_smis, comb_valid)] if k_sub else [None] * len(comb_smis)
        sub = (
            analogue_term.substructure_relation(cand_mols, [analogue_term._mol(x) for x in list(an_smiles)[:k_sub]], an.shift[:k_sub])
            if k_sub
            else np.zeros((len(comb_smis), 0), dtype=bool)
        )
        K_all = analogue_term.form_K(form, cf, comb_keys, [(an, afp)], list(an.key[:k_sub]), sub)
        K_all[~comb_valid] = 0.0
        K_k = K_all[:n_k]
        K_g = K_all[n_k:]

        # Anchor Kbar STRICTLY to known shortlist rows per formula!
        k_ana = np.zeros(n_k, dtype=np.float64)
        log_kbar_by_fk: dict[int, float] = {}
        for fk_u in np.unique(k_fks):
            v = np.flatnonzero((k_fks == fk_u) & comb_valid[:n_k])
            if len(v):
                lkb = float(np.log(ANA_EPS + K_k[v].mean()))
                log_kbar_by_fk[int(fk_u)] = lkb
                k_ana[v] = np.log(ANA_EPS + K_k[v]) - lkb

        if cond == "A":
            diff = float(np.max(np.abs(k_ana - pk["ana"][k_rows])))
            max_par_diff = max(max_par_diff, diff)

        for gi, smi in enumerate(g_smis):
            if not comb_valid[n_k + gi]:
                out_map[(mid, smi)] = 0.0
                continue
            lkb = log_kbar_by_fk.get(int(g_fks[gi]))
            out_map[(mid, smi)] = float(np.log(ANA_EPS + K_g[gi]) - lkb) if lkb is not None else 0.0

    log(f"  substructure ana ({ds}, Cond {cond}): {len(out_map):,} novel rows in {time.time() - t0:.1f}s (known parity max_diff={max_par_diff:.2e})")
    return out_map, max_par_diff


# ----------------------------------------------------------------------------------- Main


def main() -> None:
    t_start = time.time()
    meta, packs, _, _ = load_np_packs()
    assert_no_casmi(list(packs.keys()))

    cohort_df = pd.read_parquet(OUT_DIR / "stage2_cohort_meta.parquet")
    ret_df = pd.read_parquet(OUT_DIR / "stage2_retained_pool.parquet")
    log(f"Loaded retained pool: {len(ret_df):,} rows across {cohort_df['molecule_id'].nunique()} molecules.")

    # Unique (dataset, molecule_id, smiles) to score with GLACIER v2, FLARE v1, FLARE v2, ICEBERG
    uniq_df = ret_df[["dataset", "molecule_id", "smiles"]].drop_duplicates().sort_values(["dataset", "molecule_id", "smiles"]).reset_index(drop=True)
    log(f"Unique (dataset, molecule_id, smiles) pairs for live neural scoring: {len(uniq_df):,} ({uniq_df['smiles'].nunique():,} unique SMILES)")

    # Add known-answer parity probe rows (25 per dataset, including pos_na_k molecules for ICEBERG check!)
    probe_rows = []
    for ds in ("enveda_natural_products", "public_natural_products"):
        pk = packs[ds]
        c_mids = set(cohort_df.loc[cohort_df["dataset"] == ds, "molecule_id"].tolist())
        added_reg, added_nak = 0, 0
        for r in np.flatnonzero(pk["is_ans"]):
            mi = int(pk["mol_arr"][r])
            mid = pk["mols"][mi]
            if mid not in c_mids or not pk["in_shortlist"][r]:
                continue
            reg = pk["regimes"][mi]
            if reg == "pos_na_k" and added_nak < 10:
                probe_rows.append((ds, mid, str(pk["smiles"][r]), float(pk["g2_hyb"][r]), float(pk["f1"][r]), float(pk["f2"][r]), float(pk["ic"][r])))
                added_nak += 1
            elif added_reg < 20:
                probe_rows.append((ds, mid, str(pk["smiles"][r]), float(pk["g2_hyb"][r]), float(pk["f1"][r]), float(pk["f2"][r]), float(pk["ic"][r])))
                added_reg += 1

    probe_df = pd.DataFrame(probe_rows, columns=["dataset", "molecule_id", "smiles", "c_g2", "c_f1", "c_f2", "c_ic"])
    log(f"Added {len(probe_df)} known-answer live parity probe rows across Enveda + Public NP.")

    all_score_df = pd.concat(
        [uniq_df, probe_df[["dataset", "molecule_id", "smiles"]]],
        ignore_index=True,
    ).drop_duplicates().sort_values(["dataset", "molecule_id", "smiles"]).reset_index(drop=True)

    n_procs = min(28, os.cpu_count() or 1)
    cache_root = OUT_DIR / "live_sim_cache"
    timing: dict[str, Any] = {}
    neural_parts: list[pd.DataFrame] = []

    for ds in ("enveda_natural_products", "public_natural_products"):
        sub = all_score_df[all_score_df["dataset"] == ds].copy().reset_index(drop=True)
        mols = sorted(sub["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].map(mp).to_numpy(np.int64)
        smis = sub["smiles"].tolist()
        spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        spec = stage.read_spectra(spec_p, mols, ranker_columns=True)

        log(f"\n=== Live Neural Scoring for {ds}: {len(sub):,} pairs across {len(mols)} molecules ===")
        # 1. GLACIER v2
        g2_vals, g2_info = run_glacier_v2_dataset(ds, mols, mol_arr, smis, cache_root / "glacier_v2", n_workers=16, n_threads=2)

        # 2. FLARE v1 (legacy)
        t_f1 = time.time()
        f1_res = fl_scorer.score_shortlist(
            FLARE_V1_CKPT,
            mol_arr,
            np.arange(len(sub), dtype=np.int64),
            smis,
            spec,
            len(mols),
            adduct_weights_table="legacy",
            pooling="weighted-mean",
            device="cpu",
            threads=16,
            processes=n_procs,
            log=log,
        )
        f1_vals = f1_res["flare_score"]
        dt_f1 = round(time.time() - t_f1, 2)

        # 3. FLARE v2 (formate_equal)
        t_f2 = time.time()
        f2_res = fl_scorer.score_shortlist(
            FLARE_V2_CKPT,
            mol_arr,
            np.arange(len(sub), dtype=np.int64),
            smis,
            spec,
            len(mols),
            adduct_weights_table="formate_equal",
            pooling="weighted-mean",
            device="cpu",
            threads=16,
            processes=n_procs,
            log=log,
        )
        f2_vals = f2_res["flare_score"]
        dt_f2 = round(time.time() - t_f2, 2)

        # 4. ICEBERG 2.1 timsTOF backfill (only where GLACIER v2 is NaN!)
        t_ic = time.time()
        ic_vals, ic_info = ice_scorer.score_shortlist(
            ICEBERG_CKPT,
            spec_p,
            mols,
            mol_arr,
            np.arange(len(sub), dtype=np.int64),
            smis,
            mode="backfill",
            glacier_scores=g2_vals,
            instrument="timsTOF",
            metric="hybrid",
            entropy_weight=0.5,
            energy_match=True,
            null_energy="merge204060",
            max_nodes=100,
            cache=cache_root / "iceberg",
            device="cpu",
            processes=n_procs,
            log=log,
        )
        dt_ic = round(time.time() - t_ic, 2)

        sub["g2_hybrid"] = g2_vals
        sub["flare_v1"] = f1_vals
        sub["flare_v2"] = f2_vals
        sub["iceberg_hybrid"] = ic_vals
        neural_parts.append(sub)
        timing[ds] = {"glacier_v2": g2_info, "flare_v1_s": dt_f1, "flare_v2_s": dt_f2, "iceberg_s": dt_ic, "iceberg_rows": ic_info.get("rows_scored", 0)}

    neural_df = pd.concat(neural_parts, ignore_index=True)

    # Verify live neural parity on known-answer probe rows!
    merged_p = probe_df.merge(neural_df, on=["dataset", "molecule_id", "smiles"], how="left")
    parity_neural: dict[str, Any] = {}
    for col_live, col_cache, name in (
        ("g2_hybrid", "c_g2", "glacier_v2"),
        ("flare_v1", "c_f1", "flare_v1"),
        ("flare_v2", "c_f2", "flare_v2"),
        ("iceberg_hybrid", "c_ic", "iceberg_backfill"),
    ):
        ok = np.isfinite(merged_p[col_live]) & np.isfinite(merged_p[col_cache])
        n_ok = int(ok.sum())
        max_d = float(np.max(np.abs(merged_p.loc[ok, col_live] - merged_p.loc[ok, col_cache]))) if n_ok > 0 else 0.0
        parity_neural[name] = {"n_compared": n_ok, "max_abs_diff": round(max_d, 6)}
        log(f"  Live parity [{name:16s}]: n={n_ok:2d}, max_abs_diff={max_d:.6f}")
        if name != "iceberg_backfill":
            assert max_d < 5e-3, f"Live parity mismatch for {name}: {max_d}"

    # 5. Compute known-anchored frag_v2 & substructure ana separately for Condition A and Condition B!
    log("\n=== Computing Known-Anchored frag_v2 & substructure ana (Cond A and Cond B) ===")
    ref = Reference(REFERENCE_DIR)
    ref_index = A.AnalogueIndex(ref, log=log)
    ana_structs = A.Structures()

    frag_maps: dict[str, dict[tuple[str, str], float]] = {"A": {}, "B": {}}
    ana_maps: dict[str, dict[tuple[str, str], float]] = {"A": {}, "B": {}}
    parity_ev: dict[str, float] = {}

    for cond in ("A", "B"):
        sub_c = ret_df[ret_df["cond"] == cond]
        for ds in ("enveda_natural_products", "public_natural_products"):
            sel_mols = sorted(cohort_df.loc[cohort_df["dataset"] == ds, "molecule_id"].tolist())
            sub_cd = sub_c[sub_c["dataset"] == ds].drop_duplicates(["molecule_id", "smiles"])
            gen_frag_by_mol: dict[str, list[tuple[str, int]]] = {}
            gen_ana_by_mol: dict[str, list[tuple[str, str, int]]] = {}
            for mid, smi, ck, fk in zip(
                sub_cd["molecule_id"].tolist(),
                sub_cd["smiles"].tolist(),
                sub_cd["competition_key"].tolist(),
                sub_cd["formula_key"].tolist(),
            ):
                gen_frag_by_mol.setdefault(mid, []).append((smi, int(fk)))
                gen_ana_by_mol.setdefault(mid, []).append((smi, str(ck), int(fk)))

            fm, f_diff = score_anchored_frag_v2(ds, packs[ds], sel_mols, gen_frag_by_mol, cond=cond, processes=n_procs)
            frag_maps[cond].update(fm)
            am, a_diff = score_anchored_ana(
                ds, packs[ds], sel_mols, gen_ana_by_mol, cond=cond, ref=ref, ref_index=ref_index, ana_structs=ana_structs, processes=n_procs
            )
            ana_maps[cond].update(am)
            if cond == "A":
                parity_ev[f"frag_v2_{ds}"] = round(f_diff, 7)
                parity_ev[f"ana_{ds}"] = round(a_diff, 7)
                assert f_diff < 1e-4, f"frag_v2 parity mismatch on {ds}: {f_diff}"
                assert a_diff < 1e-4, f"ana parity mismatch on {ds}: {a_diff}"

    # Merge ALL live scores cleanly onto ret_df and save!
    scored_ret = ret_df.merge(neural_df, on=["dataset", "molecule_id", "smiles"], how="left")
    scored_ret["frag_v2"] = [
        frag_maps[c].get((m, s), 0.0)
        for c, m, s in zip(scored_ret["cond"].tolist(), scored_ret["molecule_id"].tolist(), scored_ret["smiles"].tolist())
    ]
    scored_ret["ana"] = [
        ana_maps[c].get((m, s), 0.0)
        for c, m, s in zip(scored_ret["cond"].tolist(), scored_ret["molecule_id"].tolist(), scored_ret["smiles"].tolist())
    ]

    scored_ret.to_parquet(OUT_DIR / "stage2_live_scores.parquet", index=False)
    out_meta = {
        "strict_casmi_lock": True,
        "n_scored_rows_retained": int(len(scored_ret)),
        "n_unique_pairs_scored": int(len(uniq_df)),
        "parity_neural": parity_neural,
        "parity_evidence_condA": parity_ev,
        "timing": timing,
        "elapsed_total_s": round(time.time() - t_start, 2),
    }
    (OUT_DIR / "stage2_live_timing.json").write_text(json.dumps(out_meta, indent=2) + "\n")
    log(f"\nALL LIVE STAGE-2 SCORING COMPLETE in {out_meta['elapsed_total_s']}s! Saved to {OUT_DIR / 'stage2_live_scores.parquet'}.")


if __name__ == "__main__":
    main()
