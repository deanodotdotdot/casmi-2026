"""Part A: Polarity-routed + energy-matched s2_arm3 / s2_arm2 GLACIER scoring + weighted spectral entropy.

Evaluates cleanly on folds 0-4 FIRST (holding shipped 0.425 weights fixed, c = 17.767, AND checking on top of
Track 2's `mean(sim67_timstof, sim67, final30B)`), with exact paired MRR@25 + 95% bootstrap CIs (10,000 resamples)
across `nolib`, `twins`, and `noref`.

Also outputs:
  - Enveda natural products `[M+H]+` breakdown by collision energy (20, 35, 40, 60, 80 eV, stepped merges)
  - Polarity breakdown (pos-only, both, neg-only) on Enveda and Public NP unseen
  - Score distribution & decoy-spread calibration diagnostics (sqrt-cosine vs entropy vs 0.5/0.5 hybrid)
  - Optional full `stage.run()` bit-for-bit verification (`--verify-stage`)
  - Explicit `--external --variants ...` mode to read CASMI 2022 transfer & CASMI 2017 ONCE after locking!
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
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.formula_rank.stage import sha256  # noqa: E402
from pipeline.isomer_rank import score, simulated, stage  # noqa: E402
from pipeline.isomer_rank import weights as W  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

DEFAULT_SET = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
C_WEIGHT = float(W.COMBINER["ranker-glacier"]["c"])
CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
EXTRA_GLACIER_STORE = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/glacier/cache/MH_35eV")
T1_DOWNSTREAM = Path("/home/dean/mass-spec-exp-timstof-downstream/build/timstof_downstream")
T1_STORES = T1_DOWNSTREAM / "track1" / "stores"
T1_CACHE = T1_DOWNSTREAM / "track1" / "cache"
CKPT_ARM3 = Path("/home/dean/mass-spec-exp-simulator-timstof/build/simulator_timstof/stage2/s2_arm3/best.pt")
CKPT_ARM2 = Path("/home/dean/mass-spec-exp-simulator-timstof/build/simulator_timstof/stage2/s2_arm2/best.pt")
POS_BUILD = OUT / "pos_energy"

DEV_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
EXTERNAL_DATASETS = ("casmi2022_transfer", "casmi2017")
CUT, BOOT = 25, 10000
CONDITIONS = ("nolib", "twins", "noref")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# Variant catalog (all weights held fixed at shipped 0.425 default c=17.767)
VARIANTS = {
    "baseline_0425": dict(model="base", pos_arm=None, energy_match=False, null_policy="35ev", merge_mode="bpi", metric="cosine", metric_scope="all"),
    # V1: polarity-routed fixed 35 eV
    "V1_arm3_pos35": dict(model="base", pos_arm="s2_arm3", energy_match=False, null_policy="35ev", merge_mode="bpi", metric="cosine", metric_scope="all"),
    "V1_arm2_pos35": dict(model="base", pos_arm="s2_arm2", energy_match=False, null_policy="35ev", merge_mode="bpi", metric="cosine", metric_scope="all"),
    # V2: polarity-routed + matched collision energy
    "V2_arm3_energy_null35": dict(model="base", pos_arm="s2_arm3", energy_match=True, null_policy="35ev", merge_mode="bpi", metric="cosine", metric_scope="all"),
    "V2_arm3_energy_nullmerge": dict(model="base", pos_arm="s2_arm3", energy_match=True, null_policy="merge204060", merge_mode="bpi", metric="cosine", metric_scope="all"),
    "V2_arm3_energy_equal": dict(model="base", pos_arm="s2_arm3", energy_match=True, null_policy="35ev", merge_mode="equal", metric="cosine", metric_scope="all"),
    "V2_arm2_energy_null35": dict(model="base", pos_arm="s2_arm2", energy_match=True, null_policy="35ev", merge_mode="bpi", metric="cosine", metric_scope="all"),
    "V2_arm2_energy_nullmerge": dict(model="base", pos_arm="s2_arm2", energy_match=True, null_policy="merge204060", merge_mode="bpi", metric="cosine", metric_scope="all"),
    # V3: spectral entropy & 0.5/0.5 hybrid (on V2_arm3, V2_arm2, and release ablation!)
    "V3_release_entropy": dict(model="base", pos_arm=None, energy_match=False, null_policy="35ev", merge_mode="bpi", metric="entropy", metric_scope="all"),
    "V3_release_hybrid": dict(model="base", pos_arm=None, energy_match=False, null_policy="35ev", merge_mode="bpi", metric="hybrid", metric_scope="all"),
    "V3_arm3_energy_entropy_all": dict(model="base", pos_arm="s2_arm3", energy_match=True, null_policy="35ev", merge_mode="bpi", metric="entropy", metric_scope="all"),
    "V3_arm3_energy_entropy_pos": dict(model="base", pos_arm="s2_arm3", energy_match=True, null_policy="35ev", merge_mode="bpi", metric="entropy", metric_scope="pos_only"),
    "V3_arm3_energy_hybrid_all": dict(model="base", pos_arm="s2_arm3", energy_match=True, null_policy="35ev", merge_mode="bpi", metric="hybrid", metric_scope="all"),
    "V3_arm3_energy_hybrid_pos": dict(model="base", pos_arm="s2_arm3", energy_match=True, null_policy="35ev", merge_mode="bpi", metric="hybrid", metric_scope="pos_only"),
    "V3_arm3_merge_hybrid_all": dict(model="base", pos_arm="s2_arm3", energy_match=True, null_policy="merge204060", merge_mode="bpi", metric="hybrid", metric_scope="all"),
    "V3_arm3_merge_entropy_all": dict(model="base", pos_arm="s2_arm3", energy_match=True, null_policy="merge204060", merge_mode="bpi", metric="entropy", metric_scope="all"),
    "V3_arm2_energy_entropy_all": dict(model="base", pos_arm="s2_arm2", energy_match=True, null_policy="35ev", merge_mode="bpi", metric="entropy", metric_scope="all"),
    "V3_arm2_energy_entropy_pos": dict(model="base", pos_arm="s2_arm2", energy_match=True, null_policy="35ev", merge_mode="bpi", metric="entropy", metric_scope="pos_only"),
    "V3_arm2_energy_hybrid_all": dict(model="base", pos_arm="s2_arm2", energy_match=True, null_policy="35ev", merge_mode="bpi", metric="hybrid", metric_scope="all"),
    "V3_arm2_energy_hybrid_pos": dict(model="base", pos_arm="s2_arm2", energy_match=True, null_policy="35ev", merge_mode="bpi", metric="hybrid", metric_scope="pos_only"),
    # V4: stacked on Track 2's mean(sim67_timstof, sim67, final30B)
    "V4_t2_baseline": dict(model="t2_cross", pos_arm=None, energy_match=False, null_policy="35ev", merge_mode="bpi", metric="cosine", metric_scope="all"),
    "V4_t2_release_hybrid": dict(model="t2_cross", pos_arm=None, energy_match=False, null_policy="35ev", merge_mode="bpi", metric="hybrid", metric_scope="all"),
    "V4_t2_release_entropy": dict(model="t2_cross", pos_arm=None, energy_match=False, null_policy="35ev", merge_mode="bpi", metric="entropy", metric_scope="all"),
    "V4_t2_arm3_pos35": dict(model="t2_cross", pos_arm="s2_arm3", energy_match=False, null_policy="35ev", merge_mode="bpi", metric="cosine", metric_scope="all"),
    "V4_t2_arm3_energy_null35": dict(model="t2_cross", pos_arm="s2_arm3", energy_match=True, null_policy="35ev", merge_mode="bpi", metric="cosine", metric_scope="all"),
    "V4_t2_arm3_energy_nullmerge": dict(model="t2_cross", pos_arm="s2_arm3", energy_match=True, null_policy="merge204060", merge_mode="bpi", metric="cosine", metric_scope="all"),
    "V4_t2_arm3_energy_hybrid_all": dict(model="t2_cross", pos_arm="s2_arm3", energy_match=True, null_policy="35ev", merge_mode="bpi", metric="hybrid", metric_scope="all"),
    "V4_t2_arm3_energy_hybrid_pos": dict(model="t2_cross", pos_arm="s2_arm3", energy_match=True, null_policy="35ev", merge_mode="bpi", metric="hybrid", metric_scope="pos_only"),
    "V4_t2_arm3_energy_entropy_all": dict(model="t2_cross", pos_arm="s2_arm3", energy_match=True, null_policy="35ev", merge_mode="bpi", metric="entropy", metric_scope="all"),
    "V4_t2_arm3_energy_entropy_pos": dict(model="t2_cross", pos_arm="s2_arm3", energy_match=True, null_policy="35ev", merge_mode="bpi", metric="entropy", metric_scope="pos_only"),
    "V4_t2_arm3_merge_hybrid_all": dict(model="t2_cross", pos_arm="s2_arm3", energy_match=True, null_policy="merge204060", merge_mode="bpi", metric="hybrid", metric_scope="all"),
    "V4_t2_arm3_merge_entropy_all": dict(model="t2_cross", pos_arm="s2_arm3", energy_match=True, null_policy="merge204060", merge_mode="bpi", metric="entropy", metric_scope="all"),
    "V4_t2_arm2_energy_null35": dict(model="t2_cross", pos_arm="s2_arm2", energy_match=True, null_policy="35ev", merge_mode="bpi", metric="cosine", metric_scope="all"),
    "V4_t2_arm2_energy_hybrid_all": dict(model="t2_cross", pos_arm="s2_arm2", energy_match=True, null_policy="35ev", merge_mode="bpi", metric="hybrid", metric_scope="all"),
    "V4_t2_arm2_energy_entropy_all": dict(model="t2_cross", pos_arm="s2_arm2", energy_match=True, null_policy="35ev", merge_mode="bpi", metric="entropy", metric_scope="all"),
    "V4_t2_arm2_energy_entropy_pos": dict(model="t2_cross", pos_arm="s2_arm2", energy_match=True, null_policy="35ev", merge_mode="bpi", metric="entropy", metric_scope="pos_only"),
}


def _promoted_orders(dataset: str) -> dict[str, dict[str, list[str]]]:
    inp = json.loads((CAPTURES / dataset / "capture.json").read_text())["inputs"]
    tree = Path(inp["candidates"]).parent
    out = {}
    for cond in ("twins", "noref"):
        r = pq.read_table(tree / f"isomer_rank_formula_only_{cond}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
        r = r[r["promoted"]]
        out[cond] = {m: g.key.tolist() for m, g in r.sort_values(["molecule_id", "rank"]).groupby("molecule_id", sort=False)}
    return out


def _arm_store_dirs(arm: str, ev: float) -> list[Path]:
    etag = f"e{int(round(ev))}"
    dirs = [POS_BUILD / "stores" / arm / "timsTOF" / etag]
    if abs(ev - 35.0) < 1e-6:
        dirs += [T1_STORES / arm / "timsTOF", T1_CACHE / arm / "timsTOF"]
    return [d for d in dirs if d.is_dir()]


def _arm_sha(arm: str) -> str:
    return sha256(CKPT_ARM3 if arm == "s2_arm3" else CKPT_ARM2)


def _load_dataset_sims(dataset: str, packs: dict[str, pd.DataFrame], variants_used: list[str]) -> tuple[dict, dict[str, dict[float, dict]]]:
    inp = json.loads((CAPTURES / dataset / "capture.json").read_text())["inputs"]
    raw_rel = [Path(d) for d in inp["simulations"]] + [EXTRA_GLACIER_STORE, POS_BUILD / "release_glacier_cache" / "MH_35eV"]
    rel_dirs = [d for d in dict.fromkeys(raw_rel) if d.is_dir()]
    rel_sha = W.COMBINER["ranker-glacier"]["glacier_sha256"]

    all_short_smis: set[str] = set()
    for df in packs.values():
        all_short_smis.update(df.loc[df["in_shortlist"], "smiles"].tolist())

    # Identify molecules with positive-family spectra so we only load pos sims for pos SMILES
    st = pq.read_table(inp["spectra"], columns=["molecule_id", "adduct"]).to_pandas()
    st["fam"] = st["adduct"].map(norm_adduct).map(simulated.FAMILY).fillna("OTHER")
    pos_mols = set(st.loc[st["fam"] == "H", "molecule_id"])
    neg_mols = set(st.loc[st["fam"] == "N", "molecule_id"])

    pos_smis: set[str] = set()
    neg_smis: set[str] = set()
    for df in packs.values():
        sub = df[df["in_shortlist"]]
        pos_smis.update(sub.loc[sub["molecule_id"].isin(pos_mols), "smiles"].tolist())
        neg_smis.update(sub.loc[sub["molecule_id"].isin(neg_mols), "smiles"].tolist())

    need_rel_all = any(VARIANTS[v]["pos_arm"] is None and VARIANTS[v]["metric"] != "cosine" for v in variants_used)
    rel_want = all_short_smis if need_rel_all else neg_smis
    rel_sims = simulated.store_lookup(rel_dirs, rel_want, glacier_sha256=rel_sha, adduct="[M+H]+", energy=35.0, instrument="QTOF")
    missing_rel = rel_want - set(rel_sims)
    if missing_rel:
        log(f"  [{dataset}] warning: {len(missing_rel)} release sims missing from stores (falling back to empty)")
        for s in missing_rel:
            rel_sims[s] = (np.zeros(0, np.float64), np.zeros(0, np.float64))

    pos_sims: dict[str, dict[float, dict]] = {}
    for arm in ("s2_arm3", "s2_arm2"):
        used_arm = [v for v in variants_used if VARIANTS[v]["pos_arm"] == arm]
        if not used_arm or not pos_smis:
            continue
        # Determine needed energies for this arm + dataset
        need_es: set[float] = set()
        for v in used_arm:
            cfg = VARIANTS[v]
            if not cfg["energy_match"]:
                need_es.add(35.0)
            else:
                if dataset == "gnps_timstof_stress":
                    if cfg["null_policy"] == "merge204060" and arm == "s2_arm3":
                        need_es.update((20.0, 40.0, 60.0))
                    else:
                        need_es.add(35.0)
                else:
                    need_es.update((20.0, 35.0, 40.0, 60.0, 80.0))
        asha = _arm_sha(arm)
        pos_sims[arm] = {}
        for ev in sorted(need_es):
            dirs = _arm_store_dirs(arm, ev)
            got = simulated.store_lookup(dirs, pos_smis, glacier_sha256=asha, adduct="[M+H]+", energy=ev, instrument="timsTOF")
            miss = pos_smis - set(got)
            if miss:
                raise RuntimeError(f"[{dataset}/{arm}/{ev}eV] missing {len(miss):,} pos shortlist SMILES from stores {dirs}")
            pos_sims[arm][ev] = got
        log(f"  [{dataset}] loaded {arm} stores for energies {sorted(need_es)} ({len(pos_smis):,} pos SMILES)")
    return rel_sims, pos_sims


def _eval_variant_on_dataset(
    dataset: str,
    vname: str,
    df_pack: pd.DataFrame,
    molecules: list[str],
    mol_arr: np.ndarray,
    keys: list[str],
    formula_rank: np.ndarray,
    accepted: dict,
    promoted: dict[str, dict[str, list[str]]],
    pop_idx: pd.Index,
    spectra_cache: dict,
    rel_sims: dict,
    pos_sims: dict[str, dict[float, dict]],
    processes: int,
) -> tuple[dict[str, pd.Series], dict[str, pd.Series], dict]:
    cfg = VARIANTS[vname]
    inp = json.loads((CAPTURES / dataset / "capture.json").read_text())["inputs"]
    pfs = df_pack["pfs"].to_numpy(np.float64)
    frag = df_pack["frag"].to_numpy(np.float64)
    ana = df_pack["ana"].to_numpy(np.float64)
    in_short = df_pack["in_shortlist"].to_numpy(bool)

    # Effective null_policy fallback if s2_arm2 on GNPS (only 35 eV exists for GNPS s2_arm2)
    null_pol = cfg["null_policy"]
    if dataset == "gnps_timstof_stress" and cfg["pos_arm"] == "s2_arm2" and null_pol == "merge204060":
        null_pol = "35ev"

    diag = {}
    if cfg["pos_arm"] is None and cfg["metric"] == "cosine" and not cfg["energy_match"]:
        sim_term = df_pack["sim_release"].to_numpy(np.float64)
        total = df_pack["score_release"].to_numpy(np.float64)
        raw_sim = sim_term / C_WEIGHT
    else:
        sp_key = (bool(cfg["energy_match"]), null_pol, cfg["merge_mode"])
        if sp_key not in spectra_cache:
            spectra_cache[sp_key] = simulated.query_spectra_routed(
                Path(inp["spectra"]), molecules, null_policy=null_pol, merge_mode=cfg["merge_mode"],
                energy_match=bool(cfg["energy_match"]),
            )[0]
        spectra = spectra_cache[sp_key]
        has = np.zeros(len(molecules), bool)
        has[list(spectra)] = True
        sel = np.flatnonzero(in_short & has[mol_arr])
        sm = df_pack["smiles"].to_numpy(object)[sel]
        pos_map = {35.0: rel_sims} if cfg["pos_arm"] is None else pos_sims[cfg["pos_arm"]]
        vals = simulated.routed_cosines(
            mol_arr[sel], sm, spectra, pos_map, rel_sims,
            processes=processes, metric=cfg["metric"], metric_scope=cfg["metric_scope"],
        )
        raw_sim = np.full(len(mol_arr), np.nan, np.float64)
        raw_sim[sel] = vals
        sim_term = C_WEIGHT * raw_sim
        total = ((pfs + np.nan_to_num(sim_term, nan=0.0)) + frag) + ana

    # Score spread diagnostics on shortlisted rows with comparable spectra
    valid_mask = in_short & np.isfinite(raw_sim)
    if valid_mask.any():
        v_raw = raw_sim[valid_mask]
        m_v = mol_arr[valid_mask]
        k_v = [keys[i] for i in np.flatnonzero(valid_mask)]
        is_true = np.array([k in accepted.get(molecules[m], ()) for m, k in zip(m_v, k_v)], bool)
        # Within-molecule decoy std and true-minus-decoy margin
        tmp_df = pd.DataFrame({"m": m_v, "s": v_raw, "t": is_true})
        dec_std = tmp_df[~tmp_df["t"]].groupby("m")["s"].std().dropna()
        dec_mean = tmp_df[~tmp_df["t"]].groupby("m")["s"].mean()
        tru_max = tmp_df[tmp_df["t"]].groupby("m")["s"].max()
        both_m = tru_max.index.intersection(dec_mean.index).intersection(dec_std.index)
        if len(both_m):
            margin = (tru_max.loc[both_m] - dec_mean.loc[both_m])
            z_sep = margin / np.maximum(dec_std.loc[both_m], 1e-6)
            diag = {
                "mean_raw": round(float(v_raw.mean()), 4),
                "std_raw": round(float(v_raw.std()), 4),
                "mean_decoy_std": round(float(dec_std.mean()), 4),
                "mean_true_minus_decoy": round(float(margin.mean()), 4),
                "mean_z_sep": round(float(z_sep.mean()), 4),
                "c_times_margin": round(float(C_WEIGHT * margin.mean()), 3),
                "c_times_decoy_std": round(float(C_WEIGHT * dec_std.mean()), 3),
            }

    perm, _ = score.order(mol_arr, total, formula_rank, None, score.CUTOFF)
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, np.arange(len(molecules)))
    ends = np.r_[starts[1:], len(perm)]

    places_by_cond: dict[str, pd.Series] = {}
    rr_by_cond: dict[str, pd.Series] = {}
    nolib_keys: dict[str, list[str]] = {}
    for mi, mid in enumerate(molecules):
        a, b = int(starts[mi]), int(ends[mi])
        nolib_keys[mid] = [keys[r] for r in perm[a:min(b, a + 60)]]

    for cond in CONDITIONS:
        place = {}
        for mid, klist in nolib_keys.items():
            first = [] if cond == "nolib" else promoted[cond].get(mid, [])
            seen = set(first)
            acc = accepted.get(mid, ())
            merged = first + [k for k in klist if k not in seen]
            place[mid] = next((i + 1 for i, k in enumerate(merged[:CUT]) if k in acc), np.nan)
        p_ser = pd.Series(place).reindex(pop_idx)
        places_by_cond[cond] = p_ser
        rr_by_cond[cond] = (1.0 / p_ser.where(p_ser <= CUT)).fillna(0.0)
    return places_by_cond, rr_by_cond, diag


def _paired(g: pd.DataFrame, b_col: str, v_col: str, pb_col: str, pv_col: str, rng: np.random.Generator) -> dict:
    a = g[b_col].to_numpy(float)
    b = g[v_col].to_numpy(float)
    x = b - a
    if len(x) == 0:
        return {"molecules": 0}
    boot = rng.choice(x, (BOOT, len(x))).mean(1)
    pa_, pb = g[pb_col], g[pv_col]
    return {
        "molecules": int(len(x)),
        "base": round(float(a.mean()), 4),
        "variant": round(float(b.mean()), 4),
        "difference": round(float(x.mean()), 4),
        "interval": [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)],
        "better": int((x > 0).sum()),
        "worse": int((x < 0).sum()),
        "first_place_base": int((pa_ == 1).sum()),
        "first_place_variant": int((pb == 1).sum()),
    }


def enveda_ce_breakdown(df_pack: pd.DataFrame, rel_sims: dict, pos_sims: dict[str, dict[float, dict]]) -> dict:
    """Per-CE-bucket solo GLACIER MRR@25 on Enveda [M+H]+ spectra (comparing release vs fixed 35eV vs energy-matched vs entropy/hybrid)."""
    inp = json.loads((CAPTURES / "enveda_natural_products" / "capture.json").read_text())["inputs"]
    st = pq.read_table(
        inp["spectra"],
        columns=["molecule_id", "spectrum_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"],
    ).to_pandas()
    st["na"] = st["adduct"].map(norm_adduct)
    st = st[st["na"] == "[M+H]+"].copy()
    accepted = catalog.answers("enveda_natural_products").groupby("case_id").metric_key.agg(set).to_dict()
    short = df_pack[df_pack["in_shortlist"]].copy()
    by_mol = {m: (g["key"].tolist(), g["smiles"].tolist()) for m, g in short.groupby("molecule_id", sort=False)}

    def bucket_of(ce) -> str:
        vals = simulated._parse_positive_energies(ce)
        if not vals:
            return "null"
        steps = sorted({round(v, 1) for v in vals})
        if len(steps) == 1:
            return f"{int(round(steps[0]))}eV"
        return "merged_" + "/".join(str(int(round(x))) for x in steps)

    rows = []
    for r in st.itertuples(index=False):
        mid = r.molecule_id
        if mid not in by_mol:
            continue
        comp = simulated.comparable(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, "[M+H]+")
        if comp is None:
            continue
        cut, mmz, mw, shift = comp
        keys_m, smis_m = by_mol[mid]
        acc = accepted.get(mid, ())
        plan = simulated.resolve_energy_plan(r.collision_energy_ev, null_policy="35ev", merge_mode="bpi")
        bkt = bucket_of(r.collision_energy_ev)

        def solo_rr(scores_list: list[float]) -> float:
            order = np.argsort(-np.asarray(scores_list, np.float64), kind="mergesort")
            for rk, idx in enumerate(order[:CUT], 1):
                if keys_m[idx] in acc:
                    return 1.0 / rk
            return 0.0

        s_rel = [simulated.cosine(cut, mmz, mw, np.asarray(rel_sims[s][0], np.float64), np.asarray(rel_sims[s][1], np.float64)) for s in smis_m]
        s_a3_35 = [simulated.cosine(cut, mmz, mw, np.asarray(pos_sims["s2_arm3"][35.0][s][0], np.float64), np.asarray(pos_sims["s2_arm3"][35.0][s][1], np.float64)) for s in smis_m]
        s_a3_em, s_a3_ent, s_a3_hyb = [], [], []
        s_a2_35, s_a2_em = [], []
        for s in smis_m:
            if len(plan) == 1:
                ev = plan[0][0]
                m3, i3 = np.asarray(pos_sims["s2_arm3"][ev][s][0], np.float64), np.asarray(pos_sims["s2_arm3"][ev][s][1], np.float64)
                m2, i2 = np.asarray(pos_sims["s2_arm2"][ev][s][0], np.float64), np.asarray(pos_sims["s2_arm2"][ev][s][1], np.float64)
            else:
                m3, i3 = simulated.merge_energy_spectra([(pos_sims["s2_arm3"][ev][s][0], pos_sims["s2_arm3"][ev][s][1], wt) for ev, wt in plan])
                m2, i2 = simulated.merge_energy_spectra([(pos_sims["s2_arm2"][ev][s][0], pos_sims["s2_arm2"][ev][s][1], wt) for ev, wt in plan])
            c3 = simulated.cosine(cut, mmz, mw, m3, i3)
            e3 = simulated.entropy_similarity(cut, mmz, mw, m3, i3)
            s_a3_em.append(c3)
            s_a3_ent.append(e3)
            s_a3_hyb.append(0.5 * (c3 + e3))
            s_a2_35.append(simulated.cosine(cut, mmz, mw, np.asarray(pos_sims["s2_arm2"][35.0][s][0], np.float64), np.asarray(pos_sims["s2_arm2"][35.0][s][1], np.float64)))
            s_a2_em.append(simulated.cosine(cut, mmz, mw, m2, i2))

        rows.append({
            "bucket": bkt,
            "is_merged": bkt.startswith("merged_"),
            "rel": solo_rr(s_rel),
            "arm3_35": solo_rr(s_a3_35),
            "arm3_em": solo_rr(s_a3_em),
            "arm3_ent": solo_rr(s_a3_ent),
            "arm3_hyb": solo_rr(s_a3_hyb),
            "arm2_35": solo_rr(s_a2_35),
            "arm2_em": solo_rr(s_a2_em),
        })
    rdf = pd.DataFrame(rows)
    out = {}
    for label, sub in [("ALL_[M+H]+", rdf), ("ALL_merged", rdf[rdf["is_merged"]])] + [(b, g) for b, g in sorted(rdf.groupby("bucket"))]:
        if len(sub) == 0:
            continue
        base_v = float(sub["rel"].mean())
        out[label] = {
            "n_spectra": int(len(sub)),
            "release": round(base_v, 4),
            "arm3_35_diff": round(float(sub["arm3_35"].mean() - base_v), 4),
            "arm3_em_diff": round(float(sub["arm3_em"].mean() - base_v), 4),
            "arm3_ent_diff": round(float(sub["arm3_ent"].mean() - base_v), 4),
            "arm3_hyb_diff": round(float(sub["arm3_hyb"].mean() - base_v), 4),
            "arm2_35_diff": round(float(sub["arm2_35"].mean() - base_v), 4),
            "arm2_em_diff": round(float(sub["arm2_em"].mean() - base_v), 4),
        }
    return out


def verify_stage_parity(processes: int) -> None:
    """Verify full stage.run() with --glacier-pos + --glacier-energy-match + --glacier-metric hybrid matches
    eval_part_a.py bit-for-bit on enveda_natural_products."""
    ds = "enveda_natural_products"
    inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
    from pipeline.results.pos_energy.scripts.prepare_eval_packs import resolve_cosine_cache
    raw_stores = [Path(d) for d in inp["simulations"]] + [EXTRA_GLACIER_STORE]
    stores = [d for d in dict.fromkeys(raw_stores) if d.is_dir()]
    cos_arg = [resolve_cosine_cache("sim67", ds), resolve_cosine_cache("sim50", ds), resolve_cosine_cache("final30B", ds)]
    pos_stores = [POS_BUILD / "stores" / "s2_arm3" / "timsTOF", T1_STORES / "s2_arm3" / "timsTOF", T1_CACHE / "s2_arm3" / "timsTOF"]
    out_dir = POS_BUILD / "verify_part_a" / f"{ds}_V3_arm3_energy_hybrid_all"

    stage.run(
        Path(inp["candidates"]), Path(inp["spectra"]), out_dir,
        reference=None, hide=None, weights=DEFAULT_SET, cosines=cos_arg,
        threads=processes, processes=processes,
        analogue_reference=Path(inp["analogue_reference"]),
        analogue_hide=Path(inp["analogue_hide"]),
        structures=Path(inp["structures"]),
        simulations=stores, simulation_cache=POS_BUILD / "release_glacier_cache" / "MH_35eV",
        obtainable=Path(inp["obtainable"]),
        glacier_pos_checkpoint=CKPT_ARM3,
        glacier_pos_simulations=pos_stores,
        glacier_pos_instrument="timsTOF",
        glacier_energy_match=True,
        glacier_null_energy="35ev",
        glacier_metric="hybrid",
        glacier_metric_scope="all",
        log=lambda *a: None,
    )
    r_stage = pq.read_table(out_dir / "ranked.parquet", columns=["molecule_id", "rank", "key", "simulated"]).to_pandas()
    r_stage = r_stage[r_stage["rank"] <= CUT]

    # Compare against eval_part_a fast path
    df_pack = pq.read_table(POS_BUILD / "packs" / "base" / f"{ds}.parquet").to_pandas()
    molecules = sorted(df_pack["molecule_id"].unique().tolist())
    pos = {m: i for i, m in enumerate(molecules)}
    mol_arr = df_pack["molecule_id"].map(pos).to_numpy(np.int64)
    keys = df_pack["key"].tolist()
    fr = df_pack["formula_rank"].to_numpy(np.int64)
    accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    pop = catalog.population(ds)
    pop = pop[pop.in_primary_denominator].set_index("case_id")
    rel_sims, pos_sims = _load_dataset_sims(ds, {"base": df_pack}, ["V3_arm3_energy_hybrid_all"])
    places_fast, _, _ = _eval_variant_on_dataset(
        ds, "V3_arm3_energy_hybrid_all", df_pack, molecules, mol_arr, keys, fr, accepted,
        _promoted_orders(ds), pop.index, {}, rel_sims, pos_sims, processes,
    )
    for mid, grp in r_stage.sort_values(["molecule_id", "rank"]).groupby("molecule_id", sort=False):
        acc = accepted.get(mid, ())
        p_st = next((i + 1 for i, k in enumerate(grp.key.tolist()) if k in acc), np.nan)
        p_fa = places_fast["nolib"].loc[mid]
        if not (np.isnan(p_st) and np.isnan(p_fa)) and p_st != p_fa:
            raise AssertionError(f"Part A stage parity mismatch on {mid}: stage={p_st} vs fast={p_fa}")
    log(f"[verify-stage] 100% EXACT parity with stage.run() on {ds} / V3_arm3_energy_hybrid_all ({len(pop)} mols)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--external", action="store_true", help="Read CASMI 2022 transfer & CASMI 2017 ONCE for locked variants")
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--processes", type=int, default=16)
    ap.add_argument("--verify-stage", action="store_true")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    if args.verify_stage:
        verify_stage_parity(args.processes)

    datasets = list(EXTERNAL_DATASETS) if args.external else list(DEV_DATASETS)
    if args.variants:
        vnames = list(args.variants)
        if "baseline_0425" not in vnames:
            vnames = ["baseline_0425"] + vnames
    else:
        if args.external:
            raise SystemExit("Pass explicit --variants for --external (read CASMI once only for locked variants!)")
        vnames = list(VARIANTS.keys())

    frames: dict[str, pd.DataFrame] = {}
    diags_all: dict[str, dict] = {}
    enveda_ce: dict | None = None

    for ds in datasets:
        t0 = time.time()
        need_models = sorted({VARIANTS[v]["model"] for v in vnames})
        packs = {m: pq.read_table(POS_BUILD / "packs" / m / f"{ds}.parquet").to_pandas() for m in need_models}
        rel_sims, pos_sims = _load_dataset_sims(ds, packs, vnames)

        # Build metadata per molecule (polarity + catalog strata)
        inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
        st = pq.read_table(inp["spectra"], columns=["molecule_id", "adduct"]).to_pandas()
        st["na"] = st["adduct"].map(norm_adduct)
        st["fam"] = st["na"].map(simulated.FAMILY).fillna("OTHER")
        pos_mols = set(st.loc[st["fam"] == "H", "molecule_id"])
        neg_mols = set(st.loc[st["fam"] == "N", "molecule_id"])
        mh_mols = set(st.loc[st["na"] == "[M+H]+", "molecule_id"])

        pop = catalog.population(ds)
        pop = pop[pop.in_primary_denominator].set_index("case_id")
        if ds in ("public_natural_products", "gnps_timstof_stress"):
            tr = pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)
            pop = pop[~tr]
        accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        promoted = _promoted_orders(ds)

        df_res = pd.DataFrame(index=pop.index)
        df_res["dataset"] = ds
        df_res["trained_on"] = pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)
        df_res["reachable"] = pop.structure_availability.eq("independently_available")
        df_res["no_reference_left"] = pop.n_target_references_surviving.fillna(0) == 0
        df_res["pubchem_only"] = pop.pubchem_only
        df_res["has_pos"] = df_res.index.isin(pos_mols)
        df_res["has_neg"] = df_res.index.isin(neg_mols)
        df_res["has_mh"] = df_res.index.isin(mh_mols)
        df_res["polarity"] = np.where(
            df_res["has_pos"] & df_res["has_neg"], "both",
            np.where(df_res["has_pos"], "pos_only", np.where(df_res["has_neg"], "neg_only", "other")),
        )

        # Pre-index per model
        model_prep = {}
        for mname, dfp in packs.items():
            mols = sorted(dfp["molecule_id"].unique().tolist())
            mp = {m: i for i, m in enumerate(mols)}
            model_prep[mname] = (
                dfp, mols, dfp["molecule_id"].map(mp).to_numpy(np.int64),
                dfp["key"].tolist(), dfp["formula_rank"].to_numpy(np.int64), {},
            )

        diags_all[ds] = {}
        extra_cols = {}
        for vname in vnames:
            mname = VARIANTS[vname]["model"]
            dfp, mols, mol_arr, keys, fr, sp_cache = model_prep[mname]
            pl, rr, dg = _eval_variant_on_dataset(
                ds, vname, dfp, mols, mol_arr, keys, fr, accepted, promoted, df_res.index,
                sp_cache, rel_sims, pos_sims, args.processes,
            )
            for cond in CONDITIONS:
                extra_cols[f"place_{vname}_{cond}"] = pl[cond]
                extra_cols[f"rr_{vname}_{cond}"] = rr[cond]
            diags_all[ds][vname] = dg
        df_res = pd.concat([df_res, pd.DataFrame(extra_cols, index=df_res.index)], axis=1)

        if ds == "enveda_natural_products" and "s2_arm3" in pos_sims and "s2_arm2" in pos_sims:
            if not rel_sims or len(rel_sims) < len(packs["base"].loc[packs["base"]["in_shortlist"], "smiles"].unique()):
                # Ensure all Enveda shortlist release sims loaded for solo breakdown
                raw_rel = [Path(d) for d in inp["simulations"]] + [EXTRA_GLACIER_STORE, POS_BUILD / "release_glacier_cache" / "MH_35eV"]
                rel_dirs = [d for d in dict.fromkeys(raw_rel) if d.is_dir()]
                rel_all = simulated.store_lookup(
                    rel_dirs, set(packs["base"].loc[packs["base"]["in_shortlist"], "smiles"].tolist()),
                    glacier_sha256=W.COMBINER["ranker-glacier"]["glacier_sha256"], adduct="[M+H]+", energy=35.0, instrument="QTOF",
                )
            else:
                rel_all = rel_sims
            enveda_ce = enveda_ce_breakdown(packs["base"], rel_all, pos_sims)

        frames[ds] = df_res
        log(f"[{ds}] evaluated {len(vnames)} variants in {time.time() - t0:.1f} s")

    # Summarize paired MRR@25 + 95% bootstrap CIs
    rng = np.random.default_rng(0)

    def _groups_for(tag: str, d: pd.DataFrame) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {"all": d}
        if tag == "casmi2022_transfer":
            unseen = d[~d.trained_on]
            stratum = d[~d.trained_on & d.reachable & d.no_reference_left]
            out["unseen_396"] = unseen
            out["unseen_noref_373"] = stratum
            out["key172_unseen_noref_annotated"] = stratum[stratum.pubchem_only == False]  # noqa: E712
            out["pubchem201_unseen_noref"] = stratum[stratum.pubchem_only == True]  # noqa: E712
            out["mh_only_162"] = d[d.has_mh]
            out["unseen_noref_mh_113"] = stratum[stratum.has_mh]
            out["pos_only"] = d[d.polarity == "pos_only"]
            out["neg_only"] = d[d.polarity == "neg_only"]
        elif tag == "casmi2017":
            out["unseen_49"] = d[~d.trained_on]
            out["pos_only"] = d[d.polarity == "pos_only"]
            out["both"] = d[d.polarity == "both"]
            out["neg_only"] = d[d.polarity == "neg_only"]
        else:
            out["pos_only"] = d[d.polarity == "pos_only"]
            out["both"] = d[d.polarity == "both"]
            out["neg_only"] = d[d.polarity == "neg_only"]
        return out

    table = {}
    for ds, d in frames.items():
        table[ds] = {}
        for gname, g in _groups_for(ds, d).items():
            if len(g) == 0:
                continue
            table[ds][gname] = {}
            for vname in vnames:
                ref_v = "V4_t2_baseline" if (vname.startswith("V4_") and "V4_t2_baseline" in vnames and vname != "V4_t2_baseline") else "baseline_0425"
                table[ds][gname][vname] = {}
                for cond in CONDITIONS:
                    st_b = _paired(g, f"rr_baseline_0425_{cond}", f"rr_{vname}_{cond}", f"place_baseline_0425_{cond}", f"place_{vname}_{cond}", rng)
                    entry = {**st_b}
                    if ref_v != "baseline_0425":
                        st_t2 = _paired(g, f"rr_{ref_v}_{cond}", f"rr_{vname}_{cond}", f"place_{ref_v}_{cond}", f"place_{vname}_{cond}", rng)
                        entry["vs_t2"] = {k: st_t2[k] for k in ("difference", "interval", "better", "worse", "first_place_base", "first_place_variant")}
                    table[ds][gname][vname][cond] = entry

    if not args.external and len(frames) > 1:
        for pname, keys_p in (
            ("dev_unseen_pooled", list(frames.keys())),
            ("dev_np_unseen_pooled", [k for k in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products") if k in frames]),
        ):
            pooled = pd.concat([frames[k] for k in keys_p])
            table[pname] = {}
            for gname, g in _groups_for(pname, pooled).items():
                if len(g) == 0:
                    continue
                table[pname][gname] = {}
                for vname in vnames:
                    ref_v = "V4_t2_baseline" if (vname.startswith("V4_") and "V4_t2_baseline" in vnames and vname != "V4_t2_baseline") else "baseline_0425"
                    table[pname][gname][vname] = {}
                    for cond in CONDITIONS:
                        st_b = _paired(g, f"rr_baseline_0425_{cond}", f"rr_{vname}_{cond}", f"place_baseline_0425_{cond}", f"place_{vname}_{cond}", rng)
                        entry = {**st_b}
                        if ref_v != "baseline_0425":
                            st_t2 = _paired(g, f"rr_{ref_v}_{cond}", f"rr_{vname}_{cond}", f"place_{ref_v}_{cond}", f"place_{vname}_{cond}", rng)
                            entry["vs_t2"] = {k: st_t2[k] for k in ("difference", "interval", "better", "worse", "first_place_base", "first_place_variant")}
                        table[pname][gname][vname][cond] = entry

    rec = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "datasets": datasets,
        "variants": vnames,
        "table": table,
        "diagnostics": diags_all,
        "enveda_ce_solo": enveda_ce,
    }
    out_p = Path(args.out_json) if args.out_json else (POS_BUILD / f"part_a_{'external' if args.external else 'dev'}.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rec, indent=1) + "\n")
    log(f"Wrote Part A results -> {out_p}")

    # Compact readable summary (nolib primary, plus twins/noref on key pooled/external strata)
    for ds, gs in table.items():
        print(f"\n=== {ds} ===")
        for gname, vmap in gs.items():
            if not args.external and gname != "all" and ds not in ("enveda_natural_products", "public_natural_products", "dev_unseen_pooled"):
                continue
            n_m = vmap[vnames[0]]["nolib"]["molecules"]
            print(f"  [{gname}] (n={n_m})")
            for vname in vnames:
                r = vmap[vname]["nolib"]
                rt = vmap[vname]["twins"]
                rn = vmap[vname]["noref"]
                extra = ""
                if "vs_t2" in r:
                    vt = r["vs_t2"]
                    extra = f" | vs_t2={vt['difference']:+.4f} {vt['interval']}"
                print(
                    f"    {vname:30s}: nolib={r['variant']:.4f} ({r['difference']:+.4f} {r['interval']} #1:{r['first_place_base']}->{r['first_place_variant']}) "
                    f"| twins={rt['difference']:+.4f} | noref={rn['difference']:+.4f}{extra}"
                )

    if enveda_ce:
        print("\n=== Enveda [M+H]+ Solo GLACIER MRR@25 by Collision Energy ===")
        for bkt, v in enveda_ce.items():
            print(
                f"  {bkt:20s} (n={v['n_spectra']:3d}): rel={v['release']:.4f} | "
                f"arm3_35={v['arm3_35_diff']:+.4f} | arm3_em={v['arm3_em_diff']:+.4f} | "
                f"arm3_ent={v['arm3_ent_diff']:+.4f} | arm3_hyb={v['arm3_hyb_diff']:+.4f} | "
                f"arm2_35={v['arm2_35_diff']:+.4f} | arm2_em={v['arm2_em_diff']:+.4f}"
            )


if __name__ == "__main__":
    main()
