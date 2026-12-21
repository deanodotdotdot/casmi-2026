"""Paired evaluation & Wave 1 stacking harness for Experiment 2 (`Ranker-v2`).

Strictly enforces zero-leakage and external-check discipline:
  - Evaluates development datasets (folds 0-4) FIRST:
      `enveda_natural_products`, `timsbench_plant_standards`, `public_natural_products`, `gnps_timstof_stress`.
  - Refuses to read `casmi2022_transfer` or `casmi2017` unless `--external` is explicitly passed after locking!
  - Holds shipped 21 November 2026 `0.425` weights fixed throughout (zero refitting).
  - Supports ALL THREE evaluation tiers with ZERO extra GPU needed:
      1. Ranker-alone (`score-alone`): solo, 3-way, and 4-way ensembles with full polarity (`pos_only`, `dual`,
         `neg_only`) AND adduct (`neg-spec-only`, `non-[M+H]+`, `[M+CH2O2-H]-` formate-only) breakdowns.
      2. Full `0.425` baseline pipeline (`run-variant`, `compare-runs`): exact `stage.run()`, legacy GLACIER +
         legacy library, paired against `baseline_0425`, `t2_ens`, and `e2b_iso`.
      3. Stacked on the Wave 1 Champion (`eval-wave1-stack`): reuses precomputed read-only `s3_arm3` positive
         multi-energy stores (`build/wave1_stack/stores/s3_arm3`) and `s2_neg` native negative stores
         (`build/glacier_neg/downstream` + `build/wave1_stack/stores/s2_neg_delta`) + `fragment_max/entropy`
         library (`S5`), paired against BOTH `S0_baseline_0425` AND Wave 1 Champion `S4_t2_s3_mrghyb_neg_ae_ts_hyba`!
  - Disk-conscious: `prune-cache` drops heavy cosine caches (e.g. `gnps_timstof_stress`, ~1.4 GB) right after
    scoring so worktree `build/` stays strictly under `2.5 GB`.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import subprocess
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

from clean.adducts import ADDUCTS, norm_adduct  # noqa: E402
from clean.instruments import instrument_class  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.formula_rank.stage import sha256  # noqa: E402
from pipeline.glacier._chem import normalize_smiles  # noqa: E402
from pipeline.isomer_rank import (  # noqa: E402
    annotation_kind,
    combiner,
    contrastive,
    cosine_cache,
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
from pipeline.paths import OUT  # noqa: E402

DEFAULT_SET = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
C_WEIGHT = float(W.COMBINER["ranker-glacier"]["c"])

DEV_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
EXTERNAL_DATASETS = ("casmi2022_transfer", "casmi2017")
ALL_DATASETS = DEV_DATASETS + EXTERNAL_DATASETS
UNSEEN_ONLY_DATASETS = ("public_natural_products", "gnps_timstof_stress")
NAMES = {
    "enveda_natural_products": "Enveda natural products",
    "timsbench_plant_standards": "TIMS Bench plant standards",
    "public_natural_products": "Public natural products",
    "gnps_timstof_stress": "GNPS timsTOF stress",
    "casmi2022_transfer": "CASMI 2022 transfer",
    "casmi2017": "CASMI 2017",
}
CUT, BOOT = 25, 10000
CONDITIONS = ("nolib", "twins", "noref")
LIB_CONDS = ("nolib", "twins_legacy", "noref_legacy", "twins_fmax_ent", "noref_fmax_ent")
ALLOWED_INST = ("Orbitrap", "QTOF", "timsTOF")

# Read-only external build references
ANSWERS_BUILD = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build")
CAPTURES = ANSWERS_BUILD / "answers_at_places_2_to_25" / "capture"
EXTRA_GLACIER_STORE = ANSWERS_BUILD / "glacier" / "cache" / "MH_35eV"
WATER_BUILD = Path("/home/dean/mass-spec-read-water-final30b/build/water_final30b_reading")
TRACK2_BUILD = Path("/home/dean/mass-spec-exp-timstof-downstream/build/timstof_downstream")
EXP0_BUILD = Path("/home/dean/mass-spec-exp-pos-energy/build/pos_energy")
R2B_BUILD = Path("/home/dean/mass-spec-exp-ranker-2b/build/ranker_2b")
W1_BUILD = Path("/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack")
EXP3_NEG_DEV = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/downstream/dev_unseen_s2neg_sims.parquet")
EXP3_NEG_CASMI = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/downstream/casmi_s2neg_sims.parquet")
CKPT_S3_ARM3 = Path("/home/dean/mass-spec-exp-glacier-stage3/build/glacier_stage3/s3_arm3/best.pt")

# Worktree-local output dirs (NEVER touch main build!)
RV2_BUILD = OUT / "ranker_v2"
COSINES_ROOT = RV2_BUILD / "cosines"
RUNS_ROOT = RV2_BUILD / "runs"
ALONE_ROOT = RV2_BUILD / "alone"
STACK_ROOT = RV2_BUILD / "wave1_stack"

NEG_ADDUCTS = {a for a, (z, _, _) in ADDUCTS.items() if z < 0}
POS_ADDUCTS = {a for a, (z, _, _) in ADDUCTS.items() if z > 0}
FORMATE_ADDUCTS = {"[M+CH2O2-H]-", "[M+CHO2]-", "[M+HCOO]-", "[M+FA-H]-"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _resolve_datasets(requested: list[str], include_external: bool) -> list[str]:
    if not requested:
        return list(ALL_DATASETS if include_external else DEV_DATASETS)
    for ds in requested:
        if ds in EXTERNAL_DATASETS and not include_external:
            raise SystemExit(
                f"refusing to read external dataset {ds!r} without explicit --external flag "
                "(evaluate folds 0-4 first, lock winner, then read CASMI once)"
            )
    return list(requested)


def dataset_inputs(dataset: str) -> dict:
    return json.loads((CAPTURES / dataset / "capture.json").read_text())["inputs"]


def hide_path(dataset: str, cond: str) -> Path:
    inp = dataset_inputs(dataset)
    tree = Path(inp["candidates"]).parent
    rec = json.loads((tree / f"isomer_rank_formula_only_{cond}" / "record.json").read_text())
    return Path(rec["input"]["hide"]["path"])


def resolve_cosine_cache(ranker_name: str, dataset: str) -> Path:
    if ranker_name in ("sim67", "sim50", "final30"):
        inp = dataset_inputs(dataset)
        if ranker_name == "sim67":
            return Path(inp["cosines"][0])
        if ranker_name == "sim50":
            return Path(inp["cosines"][1])
        return Path(inp["cosines"][2])
    if ranker_name == "final30B":
        for p in (WATER_BUILD / "cosines" / "final30B" / dataset, TRACK2_BUILD / "cosines" / "final30B" / dataset):
            if (p / "record.json").exists():
                return p
    if ranker_name in ("sim67_timstof", "sim67_timstof_last"):
        return TRACK2_BUILD / "cosines" / "sim67_timstof_last" / dataset
    if ranker_name in ("sim50_timstof", "sim50_timstof_last"):
        return TRACK2_BUILD / "cosines" / "sim50_timstof_last" / dataset
    if ranker_name in ("e2b_iso", "e2b_iso_last"):
        cand = R2B_BUILD / "cosines" / "e2b_iso_last" / dataset
        if (cand / "record.json").exists():
            return cand
    return COSINES_ROOT / ranker_name / dataset


def resolve_run_dir(variant: str, dataset: str) -> Path:
    if variant == "baseline_0425":
        cand = WATER_BUILD / "runs" / dataset
        if (cand / "record.json").exists():
            return cand
        return TRACK2_BUILD / "runs" / "baseline_0425" / dataset
    if variant in ("t2_ens", "sim67_timstof_ens", "t2_ens_cross_s67t_s67"):
        return TRACK2_BUILD / "runs" / "t2_ens_cross_s67t_s67" / dataset
    if variant in ("e2b_iso", "ens_e2b_iso_last"):
        return R2B_BUILD / "runs" / "ens_e2b_iso_last" / dataset
    if variant in ("e2b_iso_s67t", "ens_e2b_iso_last_s67t"):
        return R2B_BUILD / "runs" / "ens_e2b_iso_last_s67t" / dataset
    if variant in ("e2b_iso_4way", "ens4_e2b_iso_last"):
        return R2B_BUILD / "runs" / "ens4_e2b_iso_last" / dataset
    return RUNS_ROOT / variant / dataset


def query_instrument(ds: str, raw_inst) -> str:
    if ds in ("enveda_natural_products", "timsbench_plant_standards"):
        return "timsTOF"
    if ds == "casmi2022_transfer":
        return "Orbitrap"
    if ds == "casmi2017":
        return "QTOF"
    ic = instrument_class(str(raw_inst)) if (raw_inst is not None and pd.notna(raw_inst)) else ""
    return ic if ic in ALLOWED_INST else "QTOF"


# ---------------------------------------------------------------------------------------------------------------
# 1. Cache ranker cosines
# ---------------------------------------------------------------------------------------------------------------


def cmd_cache_ranker(args: argparse.Namespace) -> None:
    datasets = _resolve_datasets(args.datasets, args.external)
    for ds in datasets:
        out = COSINES_ROOT / args.name / ds
        if (out / "record.json").exists() and not args.overwrite:
            log(f"[{ds}] cosine cache already exists: {out}")
            continue
        inp = dataset_inputs(ds)
        t0 = time.time()
        log(f"[{ds}] building cosine cache for {args.name} ({args.ranker}) -> {out}")
        subprocess.run(
            [
                sys.executable, "-I", str(ROOT / "pipeline" / "isomer_rank" / "cosine_cache.py"),
                "--candidates", inp["candidates"],
                "--spectra", inp["spectra"],
                "--out", str(out),
                "--ranker", str(Path(args.ranker).resolve()),
                "--threads", str(args.threads),
                "--processes", str(args.processes),
            ],
            check=True,
        )
        log(f"[{ds}] cache {args.name} done in {time.time() - t0:.1f} s")


# ---------------------------------------------------------------------------------------------------------------
# 2. Ranker-alone evaluation with polarity & adduct slices (incl. formate!)
# ---------------------------------------------------------------------------------------------------------------


def _molecule_metadata(dataset: str, spectra_df: pd.DataFrame) -> pd.DataFrame:
    pop = catalog.population(dataset)
    pop = pop[pop.in_primary_denominator].set_index("case_id")

    df = pd.DataFrame(index=pop.index)
    df["dataset"] = dataset
    df["trained_on"] = (
        pop.in_cleaned_reference.astype(bool)
        & ~pop.in_legacy_tier1.astype(bool)
        & ~pop.in_legacy_tier2.astype(bool)
    )
    df["reachable"] = pop.structure_availability.eq("independently_available")
    df["no_reference_left"] = pop.n_target_references_surviving.fillna(0) == 0
    df["pubchem_only"] = pop.pubchem_only.astype(bool)
    df["fold"] = pop.fold

    sp = spectra_df[["molecule_id", "adduct"]].copy()
    sp["na"] = sp["adduct"].map(norm_adduct)
    sp["is_pos"] = sp["na"].isin(POS_ADDUCTS)
    sp["is_neg"] = sp["na"].isin(NEG_ADDUCTS)
    sp["is_mh"] = sp["na"] == "[M+H]+"
    sp["is_formate"] = sp["na"].isin(FORMATE_ADDUCTS)
    g = sp.groupby("molecule_id").agg(
        has_pos=("is_pos", "any"),
        has_neg=("is_neg", "any"),
        all_mh=("is_mh", "all"),
        has_non_mh=("is_mh", lambda s: bool((~s).any())),
        has_formate=("is_formate", "any"),
    ).reindex(df.index)
    hp = g["has_pos"].fillna(False).to_numpy(bool)
    hn = g["has_neg"].fillna(False).to_numpy(bool)
    df["polarity"] = np.where(hp & hn, "dual", np.where(hp, "pos_only", np.where(hn, "neg_only", "other")))
    df["all_mh"] = g["all_mh"].fillna(False).to_numpy(bool)
    df["has_neg_spec"] = hn
    df["has_non_mh_spec"] = g["has_non_mh"].fillna(False).to_numpy(bool)
    df["has_formate_spec"] = g["has_formate"].fillna(False).to_numpy(bool)
    return df


def _rank_rr_from_cosines(
    cos: np.ndarray,
    cand_mol_ids: np.ndarray,
    cand_keys: np.ndarray,
    accepted: dict[str, set[str]],
    pop_index: pd.Index,
) -> tuple[pd.Series, pd.Series]:
    place: dict[str, float] = {}
    n = len(cos)
    if n == 0:
        s = pd.Series(np.nan, index=pop_index)
        return s, pd.Series(0.0, index=pop_index)
    same_mol = cand_mol_ids[1:] == cand_mol_ids[:-1]
    starts = np.r_[0, np.flatnonzero(~same_mol) + 1]
    ends = np.r_[starts[1:], n]
    for a, b in zip(starts, ends):
        m = str(cand_mol_ids[a])
        acc = accepted.get(m)
        if not acc:
            continue
        ks = cand_keys[a:b]
        cs = cos[a:b]
        if len(ks) > 1:
            seen: set[str] = set()
            keep_idx = []
            for j, k in enumerate(ks):
                if k not in seen:
                    seen.add(k)
                    keep_idx.append(j)
            if len(keep_idx) != len(ks):
                idx = np.array(keep_idx, dtype=np.int64)
                ks = ks[idx]
                cs = cs[idx]
        sc = np.where(np.isfinite(cs), cs, -np.inf)
        order = np.argsort(-sc, kind="stable")
        rk = next((i + 1 for i, j in enumerate(order) if ks[j] in acc), np.nan)
        place[m] = rk
    p = pd.Series(place).reindex(pop_index)
    rr = (1.0 / p.where(p <= CUT)).fillna(0.0)
    return p, rr


def _filtered_adduct_cosine(cache: cosine_cache.Cache, pred) -> np.ndarray:
    """Combine only spectra where `pred(norm_adduct(a))` is True."""
    from pipeline.isomer_rank.contrastive import ADDUCT_WEIGHTS, DEFAULT_ADDUCT_WEIGHT, used_spectra, weighted_mean

    adducts = [norm_adduct(a) for a in cache.spectra.adduct.tolist()]
    keep = np.array([bool(pred(a)) for a in adducts], bool)
    w_all = np.array([float(ADDUCT_WEIGHTS.get(a, DEFAULT_ADDUCT_WEIGHT)) if k else 0.0 for a, k in zip(adducts, keep)], np.float32)
    has_peaks = cache.spectra.n_peaks.to_numpy() > 0
    mol = cache.row_molecules()
    out = np.full(cache.n_rows, np.nan)
    row_start = np.searchsorted(mol, np.arange(cache.n_molecules + 1))
    pair_start = 0
    for m in range(cache.n_molecules):
        r0, r1 = row_start[m], row_start[m + 1]
        ns = int(cache.spectra_per_molecule[m])
        n = (r1 - r0) * ns
        if r1 > r0 and ns:
            s = slice(cache.spectrum_start[m], cache.spectrum_start[m + 1])
            u = used_spectra(has_peaks[s], cache.finite[s] & keep[s]) & keep[s]
            if u.any():
                p = np.asarray(cache.pair_cosine[pair_start:pair_start + n]).reshape(r1 - r0, ns)
                out[r0:r1] = weighted_mean(p[:, u].T, w_all[s][u], False)
        pair_start += n
    return out


def cmd_score_alone(args: argparse.Namespace) -> None:
    datasets = _resolve_datasets(args.datasets, args.external)
    specs: list[tuple[str, list[str]]] = []
    for item in args.spec:
        label, _, members = item.partition("=")
        specs.append((label, [m.strip() for m in members.split(",") if m.strip()] if members else [label]))

    ALONE_ROOT.mkdir(parents=True, exist_ok=True)
    for ds in datasets:
        t0 = time.time()
        inp = dataset_inputs(ds)
        cand_tbl = pq.read_table(Path(inp["candidates"]) / "candidates.parquet", columns=["molecule_id", "key"])
        cand_mol_ids = np.asarray(cand_tbl.column("molecule_id").to_pylist(), dtype=object)
        cand_keys = np.asarray(cand_tbl.column("key").to_pylist(), dtype=object)
        del cand_tbl

        accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        needed_names = sorted({r for _, ms in specs for r in ms})
        caches: dict[str, cosine_cache.Cache] = {}
        cos_all, cos_neg, cos_nonmh, cos_fmt = {}, {}, {}, {}
        for rn in needed_names:
            cp = resolve_cosine_cache(rn, ds)
            sidecar = COSINES_ROOT / f"{rn}__{ds}__unseen_cos.npz"
            if (cp / "record.json").exists():
                c = cosine_cache.Cache(cp)
                caches[rn] = c
                cos_all[rn] = np.asarray(c.cosine, dtype=np.float64)
                if args.adduct_slices:
                    cos_neg[rn] = _filtered_adduct_cosine(c, lambda a: a in NEG_ADDUCTS)
                    cos_nonmh[rn] = _filtered_adduct_cosine(c, lambda a: a != "[M+H]+")
                    cos_fmt[rn] = _filtered_adduct_cosine(c, lambda a: a in FORMATE_ADDUCTS)
            elif sidecar.exists() and not args.adduct_slices:
                sc = np.load(sidecar)
                arr = np.full(len(cand_mol_ids), np.nan, dtype=np.float64)
                arr[sc["rows"]] = sc["cos"].astype(np.float64)
                cos_all[rn] = arr
            else:
                raise FileNotFoundError(f"missing cosine cache for {rn} on {ds}: {cp}")

        first_cache = next(iter(caches.values()))
        df = _molecule_metadata(ds, first_cache.spectra)
        for label, members in specs:
            arr = np.mean([cos_all[m] for m in members], axis=0) if len(members) > 1 else cos_all[members[0]]
            p, rr = _rank_rr_from_cosines(arr, cand_mol_ids, cand_keys, accepted, df.index)
            df[f"place__{label}"] = p
            df[f"rr__{label}"] = rr
            if args.adduct_slices:
                for tag_s, cmap in (("neg", cos_neg), ("nonmh", cos_nonmh), ("formate", cos_fmt)):
                    arr_s = np.mean([cmap[m] for m in members], axis=0) if len(members) > 1 else cmap[members[0]]
                    _, rr_s = _rank_rr_from_cosines(arr_s, cand_mol_ids, cand_keys, accepted, df.index)
                    df[f"rr_{tag_s}__{label}"] = rr_s

        out_p = ALONE_ROOT / f"{args.tag}__{ds}.parquet"
        df.to_parquet(out_p)
        log(f"[{ds}] wrote ranker-alone table {out_p} ({len(df):,} mols, {len(specs)} specs, {time.time() - t0:.1f} s)")


# ---------------------------------------------------------------------------------------------------------------
# 3. Full 0.425 baseline pipeline (`stage.run()`, fixed weights) + paired comparison
# ---------------------------------------------------------------------------------------------------------------


def cmd_run_variant(args: argparse.Namespace) -> None:
    datasets = _resolve_datasets(args.datasets, args.external)
    weights_name = args.weights or DEFAULT_SET
    for ds in datasets:
        out = RUNS_ROOT / args.name / ds
        if (out / "record.json").exists() and not args.overwrite:
            log(f"[{ds}] variant {args.name} already exists: {out}")
            continue
        inp = dataset_inputs(ds)
        cos_paths = [resolve_cosine_cache(r, ds) for r in args.rankers]
        for cp in cos_paths:
            if not (cp / "record.json").exists():
                raise FileNotFoundError(f"missing cosine cache {cp} for dataset {ds}")
        cos_arg = cos_paths[0] if len(cos_paths) == 1 else cos_paths
        raw_stores = [Path(d) for d in inp["simulations"]] + [EXTRA_GLACIER_STORE]
        stores = [d for d in dict.fromkeys(raw_stores) if d.is_dir()]
        sim_cache = RV2_BUILD / "glacier_cache" / "MH_35eV"

        t0 = time.time()
        log(f"[{ds}] stage.run variant={args.name} rankers={args.rankers} weights={weights_name}")
        stage.run(
            Path(inp["candidates"]),
            Path(inp["spectra"]),
            out,
            reference=None,
            hide=None,
            weights=weights_name,
            cosines=cos_arg,
            threads=args.processes,
            processes=args.processes,
            analogue_reference=Path(inp["analogue_reference"]),
            analogue_hide=Path(inp["analogue_hide"]),
            structures=Path(inp["structures"]) if inp.get("structures") else None,
            simulations=stores,
            glacier=None,
            simulation_cache=sim_cache,
            obtainable=Path(inp["obtainable"]),
            allow_custom_ranker=True,
            log=lambda s: log(f"  [{ds}] {s}"),
        )
        log(f"[{ds}] variant {args.name} done in {time.time() - t0:.1f} s")


def _order(directory: Path, promoted_only: bool = False) -> dict:
    r = pq.read_table(directory / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    if promoted_only:
        r = r[r.promoted]
    return {m: g.key.tolist() for m, g in r.sort_values(["molecule_id", "rank"]).groupby("molecule_id", sort=False)}


def paired_stats(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, pa_: pd.Series | None = None, pb: pd.Series | None = None) -> dict:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    x = b - a
    if len(x) == 0:
        return {"molecules": 0}
    boot = rng.choice(x, (BOOT, len(x))).mean(1)
    out = {
        "molecules": int(len(x)),
        "base": round(float(a.mean()), 4),
        "variant": round(float(b.mean()), 4),
        "difference": round(float(x.mean()), 4),
        "interval": [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)],
        "better": int((x > 0).sum()),
        "worse": int((x < 0).sum()),
    }
    if pa_ is not None and pb is not None:
        out["first_place_base"] = int((pa_ == 1).sum())
        out["first_place_variant"] = int((pb == 1).sum())
    return out


def _per_molecule_runs(dataset: str, base_name: str, var_name: str) -> pd.DataFrame:
    inp = dataset_inputs(dataset)
    tree = Path(inp["candidates"]).parent
    base_dir = resolve_run_dir(base_name, dataset)
    var_dir = resolve_run_dir(var_name, dataset)
    for label, d in ((base_name, base_dir), (var_name, var_dir)):
        if not (d / "record.json").exists():
            raise FileNotFoundError(f"missing run output for {label} on {dataset}: {d}")

    promoted = {cond: _order(tree / f"isomer_rank_formula_only_{cond}", promoted_only=True) for cond in ("twins", "noref")}
    accepted = catalog.answers(dataset).groupby("case_id").metric_key.agg(set).to_dict()
    sp = pd.read_parquet(resolve_cosine_cache("sim67", dataset) / "spectra.parquet")
    df = _molecule_metadata(dataset, sp)

    for tag, directory in (("base", base_dir), ("var", var_dir)):
        nolib = _order(directory)
        for cond in CONDITIONS:
            place = {}
            for m, keys in nolib.items():
                first = [] if cond == "nolib" else promoted[cond].get(m, [])
                seen = set(first)
                acc = accepted.get(m, ())
                place[m] = next((i + 1 for i, k in enumerate(first + [k for k in keys if k not in seen]) if k in acc), np.nan)
            p = pd.Series(place).reindex(df.index)
            df[f"place_{tag}_{cond}"] = p
            df[f"rr_{tag}_{cond}"] = (1.0 / p.where(p <= CUT)).fillna(0.0)
    return df


def _groups(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    unseen = d[~d.trained_on]
    stratum = unseen[unseen.reachable & unseen.no_reference_left]
    return {
        "every molecule": d,
        "the ranker never saw": unseen,
        "never seen, no reference spectrum left": stratum,
        "never seen, no reference spectrum left, annotated answer": stratum[~stratum.pubchem_only],
        "never seen, no reference spectrum left, PubChem-only answer": stratum[stratum.pubchem_only],
        "unseen: pos-only": unseen[unseen.polarity == "pos_only"],
        "unseen: dual": unseen[unseen.polarity == "dual"],
        "unseen: neg-only": unseen[unseen.polarity == "neg_only"],
    }


def cmd_compare_runs(args: argparse.Namespace) -> None:
    datasets = _resolve_datasets(args.datasets, args.external)
    rng = np.random.default_rng(0)
    frames = {ds: _per_molecule_runs(ds, args.baseline, args.variant) for ds in datasets}
    table = {
        ds: {
            g: {
                cond: paired_stats(h[f"rr_base_{cond}"].to_numpy(float), h[f"rr_var_{cond}"].to_numpy(float), rng, h[f"place_base_{cond}"], h[f"place_var_{cond}"])
                for cond in CONDITIONS
            }
            for g, h in _groups(d).items()
        }
        for ds, d in frames.items()
    }
    dev = [frames[ds] for ds in datasets if ds not in EXTERNAL_DATASETS]
    if len(dev) > 1:
        for label, subset in (
            ("development datasets pooled", dev),
            ("natural products pooled", [frames[ds] for ds in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products") if ds in frames]),
        ):
            if len(subset) > 1:
                pooled = pd.concat(subset)
                table[label] = {
                    g: {
                        cond: paired_stats(h[f"rr_base_{cond}"].to_numpy(float), h[f"rr_var_{cond}"].to_numpy(float), rng, h[f"place_base_{cond}"], h[f"place_var_{cond}"])
                        for cond in CONDITIONS
                    }
                    for g, h in _groups(pooled).items()
                }
    rec = {"baseline": args.baseline, "variant": args.variant, "datasets": datasets, "table": table}
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=1) + "\n")
    for cond, title in (("nolib", "Library off"), ("twins", "Twins hidden"), ("noref", "All references hidden")):
        print(f"\n## {title}: {args.variant} vs {args.baseline}")
        for ds, gs in table.items():
            for g, v in gs.items():
                r = v[cond]
                if not r["molecules"]:
                    continue
                if g in ("every molecule", "the ranker never saw", "never seen, no reference spectrum left, annotated answer",
                         "never seen, no reference spectrum left, PubChem-only answer", "unseen: pos-only", "unseen: dual", "unseen: neg-only"):
                    print(f"  {NAMES.get(ds, ds):26s} | {g:56s} (n={r['molecules']:4d}): {r['base']:.4f} -> {r['variant']:.4f} ({r['difference']:+.4f} {r['interval']} #1:{r['first_place_base']}->{r['first_place_variant']})")


# ---------------------------------------------------------------------------------------------------------------
# 4. Stacked on the Wave 1 Champion (exact s3_arm3 pos + s2_neg native neg + fragment_max/entropy library)
# ---------------------------------------------------------------------------------------------------------------


def _load_all_neg_sims() -> dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]]:
    delta_p = W1_BUILD / "stores" / "s2_neg_delta" / "s2_neg_delta_sims.parquet"
    paths = [EXP3_NEG_DEV, EXP3_NEG_CASMI]
    if delta_p.exists():
        paths.append(delta_p)
    out: dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]] = {}
    for p in paths:
        t = pq.read_table(p)
        gs = t["glacier_smiles"].to_pylist()
        ad = t["adduct"].to_pylist()
        en = t["energy"].to_numpy(zero_copy_only=False)
        ins = t["instrument"].to_pylist()
        mz_c = t["mz"].combine_chunks()
        it_c = t["intensity"].combine_chunks()
        om, vm = mz_c.offsets.to_numpy(), mz_c.values.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        oi, vi = it_c.offsets.to_numpy(), it_c.values.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        for i in range(len(gs)):
            key = (str(gs[i]), str(ad[i]), float(en[i]), str(ins[i]))
            if key not in out:
                out[key] = (vm[om[i] : om[i + 1]], vi[oi[i] : oi[i + 1]])
    log(f"Loaded unified s2_neg store: {len(out):,} entries from {len(paths)} parquets")
    return out


def _s3_arm3_dirs(ev: float) -> list[Path]:
    d = W1_BUILD / "stores" / "s3_arm3" / "timsTOF" / f"e{int(round(ev))}"
    return [d] if d.is_dir() else []


def _query_spectra_native_neg(
    dataset: str,
    spectra_path: Path,
    molecules: list[str],
    energy_match: bool,
    null_policy: str,
    neg_mode: str,
    neg_inst: str,
) -> dict:
    schema_names = pq.read_schema(spectra_path).names
    cols = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    has_ce = "collision_energy_ev" in schema_names
    has_it = "instrument_type" in schema_names
    if has_ce:
        cols.append("collision_energy_ev")
    if has_it:
        cols.append("instrument_type")
    t = pq.read_table(spectra_path, columns=cols, filters=[("molecule_id", "in", list(molecules))] if molecules else None)
    pos = {m: i for i, m in enumerate(molecules)}
    ce_col = t.column("collision_energy_ev").to_pylist() if has_ce else [None] * t.num_rows
    it_col = t.column("instrument_type").to_pylist() if has_it else [None] * t.num_rows
    out: dict = {}
    for m, a, p, mz, it, ce, raw_it in zip(
        *(t.column(c).to_pylist() for c in ("molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities")),
        ce_col, it_col,
    ):
        if m not in pos:
            continue
        a = norm_adduct(a)
        if a not in simulated.FAMILY:
            continue
        c = simulated.comparable(mz, it, p, a)
        if c is None:
            continue
        fam = simulated.FAMILY[a]
        if fam == "H":
            plan = simulated.resolve_energy_plan(ce, null_policy=null_policy, merge_mode="bpi") if energy_match else ((35.0, 1.0),)
            entry = (c[0], c[1], c[2], c[3], fam, plan, None, None)
        else:
            if neg_mode == "mh35":
                neg_plan, neg_ad = ((35.0, 1.0),), "[M-H]-"
            else:
                neg_plan, neg_ad = simulated.resolve_energy_plan(ce, null_policy="35ev", merge_mode="bpi"), a
            ic = query_instrument(dataset, raw_it) if neg_inst == "auto" else neg_inst
            entry = (c[0], c[1], c[2], 0.0, fam, neg_plan, neg_ad, ic)
        out.setdefault(pos[m], []).append(entry)
    return out


_W1_ROUTED_STATE: tuple = ()


def _cand_sim_native(spectra: list, smiles: str, pos_sims_by_energy: dict, neg_sims_by_key: dict, metric: str, metric_scope: str) -> float:
    vals = []
    merged_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    for cut, mmz, mw, shift, fam, plan, neg_ad, neg_inst in spectra:
        if fam == "N":
            if len(plan) == 1:
                ev = plan[0][0]
                smz, sit = neg_sims_by_key[(neg_ad, ev, neg_inst)][smiles]
                smz, sit = np.asarray(smz, np.float64), np.asarray(sit, np.float64)
            else:
                mkey = ("N", neg_ad, neg_inst, plan)
                if mkey not in merged_cache:
                    parts = [(neg_sims_by_key[(neg_ad, ev, neg_inst)][smiles][0], neg_sims_by_key[(neg_ad, ev, neg_inst)][smiles][1], wt) for ev, wt in plan]
                    merged_cache[mkey] = simulated.merge_energy_spectra(parts)
                smz, sit = merged_cache[mkey]
            m_use = metric if metric_scope == "all" else "cosine"
            vals.append(simulated.spectrum_similarity(cut, mmz, mw, smz, sit, metric=m_use, entropy_weight=0.5))
        else:
            if len(plan) == 1:
                ev = plan[0][0]
                smz, sit = pos_sims_by_energy[ev][smiles]
                smz, sit = np.asarray(smz, np.float64), np.asarray(sit, np.float64)
            else:
                mkey = ("H", plan)
                if mkey not in merged_cache:
                    parts = [(pos_sims_by_energy[ev][smiles][0], pos_sims_by_energy[ev][smiles][1], wt) for ev, wt in plan]
                    merged_cache[mkey] = simulated.merge_energy_spectra(parts)
                smz, sit = merged_cache[mkey]
            vals.append(simulated.spectrum_similarity(cut, mmz, mw, smz, sit, metric=metric, entropy_weight=0.5))
    return float(np.mean(vals)) if vals else 0.0


def _w1_worker(task: list) -> list:
    spectra, pos_map, neg_by_key, metric, metric_scope = _W1_ROUTED_STATE
    return [(r, _cand_sim_native(spectra[m], s, pos_map, neg_by_key, metric, metric_scope)) for r, m, s in task]


def _routed_cosines_native(mol: np.ndarray, smiles: np.ndarray, spectra: dict, pos_map: dict, neg_by_key: dict, processes: int, metric: str = "hybrid", metric_scope: str = "all") -> np.ndarray:
    global _W1_ROUTED_STATE
    _W1_ROUTED_STATE = (spectra, pos_map, neg_by_key, metric, metric_scope)
    items = list(zip(range(len(mol)), np.asarray(mol).tolist(), list(smiles)))
    out = np.full(len(items), np.nan)
    try:
        if processes > 1 and len(items) > 1000:
            chunk = max(500, (len(items) + processes * 4 - 1) // (processes * 4))
            tasks = [items[a : a + chunk] for a in range(0, len(items), chunk)]
            with mp.get_context("fork").Pool(processes) as pool:
                for batch in pool.imap_unordered(_w1_worker, tasks):
                    for r, v in batch:
                        out[r] = v
        else:
            for r, m, s in items:
                out[r] = _cand_sim_native(spectra[m], s, pos_map, neg_by_key, metric, metric_scope)
    finally:
        _W1_ROUTED_STATE = ()
    return out


def _target_molecule_ids(dataset: str, all_molecules: list[str]) -> list[str]:
    if dataset not in UNSEEN_ONLY_DATASETS:
        return list(all_molecules)
    pop = catalog.population(dataset)
    pop = pop[pop.in_primary_denominator].set_index("case_id")
    trained_on = pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)
    unseen = set(pop.index[~trained_on])
    return [m for m in all_molecules if m in unseen]


def _places_rr_fast(perm: np.ndarray, mol: np.ndarray, keys: list[str], molecules: list[str], accepted: dict, pop_idx: pd.Index) -> tuple[pd.Series, pd.Series]:
    pm = mol[perm]
    starts = np.searchsorted(pm, np.arange(len(molecules)))
    ends = np.r_[starts[1:], len(perm)]
    place = {}
    for mi, mid in enumerate(molecules):
        acc = accepted.get(mid, ())
        a, b = int(starts[mi]), int(ends[mi])
        p = np.nan
        for k_idx, r in enumerate(perm[a : min(b, a + CUT)]):
            if keys[r] in acc:
                p = float(k_idx + 1)
                break
        place[mid] = p
    p_ser = pd.Series(place).reindex(pop_idx)
    rr_ser = (1.0 / p_ser.where(p_ser <= CUT)).fillna(0.0)
    return p_ser, rr_ser


def _resolve_ranker_adduct_table(cfg) -> dict[str, float] | None:
    """Resolve adduct weights table from combiner config, falling back to `adduct_weights` preset name (matching scorers.py)."""
    table = cfg.ranker.get("adduct_weights_table")
    if table is None and cfg.ranker.get("adduct_weights") is not None:
        table = contrastive.resolve_adduct_weights(cfg.ranker["adduct_weights"])
    return table


def _build_pack_for_ensemble(
    dataset: str,
    rankers: list[str],
    ref: Reference,
    processes: int,
) -> pd.DataFrame:
    """Build exact Wave-1-compatible evaluation pack for any custom ranker ensemble (fixed 0.425 weights)."""
    inp = dataset_inputs(dataset)
    cand_dir = Path(inp["candidates"])
    spectra_path = Path(inp["spectra"])
    mols_df = pq.read_table(cand_dir / "molecules.parquet", columns=["molecule_id", "status"]).to_pandas()
    all_molecules = sorted(mols_df.molecule_id)
    target_mols = _target_molecule_ids(dataset, all_molecules)
    target_set = set(target_mols)

    t = pq.read_table(cand_dir / "candidates.parquet", columns=stage.CANDIDATE_COLUMNS)
    full_mol = pc.index_in(t.column("molecule_id"), value_set=pa.array(all_molecules, pa.string())).to_numpy().astype(np.int64)
    full_keys = t.column("key").combine_chunks().cast(pa.string())
    full_ki = pc.dictionary_encode(full_keys).indices.to_numpy().astype(np.int64)
    _, first = np.unique(full_mol * (int(full_ki.max()) + 1 if len(full_ki) else 1) + full_ki, return_index=True)
    full_rows = np.sort(first)

    target_codes = {i for i, m in enumerate(all_molecules) if m in target_set}
    keep_mask = np.isin(full_mol[full_rows], list(target_codes))
    rows = full_rows[keep_mask]
    old_mol = full_mol[rows]
    code_map = {old_i: new_i for new_i, old_i in enumerate(sorted(target_codes))}
    mol = np.array([code_map[int(x)] for x in old_mol], dtype=np.int64)
    molecules = [all_molecules[old_i] for old_i in sorted(target_codes)]
    n_mol = len(molecules)

    col = {c: t.column(c).to_numpy(zero_copy_only=False)[rows] for c in stage.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
    keys = full_keys.take(pa.array(rows))
    del t, full_mol, full_keys, full_ki, full_rows, keep_mask, old_mol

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

    table = _resolve_ranker_adduct_table(cfg)
    pooling = cfg.ranker["pooling"]
    cos_parts = []
    for rn in rankers:
        cp = resolve_cosine_cache(rn, dataset)
        sidecar = COSINES_ROOT / f"{rn}__{dataset}__unseen_cos.npz"
        if (cp / "record.json").exists():
            cos_parts.append(cosine_cache.Cache(cp).combine(table, pooling=pooling)[rows])
        elif sidecar.exists():
            sc = np.load(sidecar)
            if not np.array_equal(sc["rows"], rows):
                raise ValueError(f"sidecar row mismatch for {rn} on {dataset}")
            cos_parts.append(sc["cos"].astype(np.float64))
        else:
            raise FileNotFoundError(f"missing cosine cache for {rn} on {dataset}: {cp}")
    raw_cos = np.mean(np.stack(cos_parts), axis=0) if len(cos_parts) > 1 else cos_parts[0]
    cos, without_cosine, _ = scorers.fill_missing_cosines(raw_cos, mol, n_mol)
    if without_cosine.any():
        cfg, cos = combiner.no_cosine_rule(cfg, without_cosine, cos, mol)

    sc_dict = {"formula": scorers.formula_fit(col), "cosine": cos}
    sw = cfg.shortlist_weights
    s1 = score.terms(ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"],
                     sw["a"], sw["lambda"], score.Q, n_mol, cosine=cos, b=sw["b"],
                     n_taxa=col["n_taxa"], organism=0.0, spread=share)["score"]
    short = shortlist.rows(mol, s1, col["formula_rank"], cfg.shortlist, first=None)
    centre = shortlist.centring_weights(mol, short, s1, cfg.centring)
    del s1

    fspec, of_mol, _ = scorers.query_spectra(spectra_path, molecules)
    glacier_cache = RV2_BUILD / "glacier_cache" / "MH_35eV"
    glacier_cache.mkdir(parents=True, exist_ok=True)
    raw_stores = [Path(d) for d in inp["simulations"]] + [EXTRA_GLACIER_STORE, EXP0_BUILD / "release_glacier_cache" / "MH_35eV", glacier_cache]
    release_stores = [d for d in dict.fromkeys(raw_stores) if d.is_dir()]
    sc_dict["glacier"], _ = scorers.glacier_cosine(
        cfg.glacier, cand_dir, spectra_path, molecules, mol, rows, short,
        release_stores, None, processes, log=lambda *a: None, cache=glacier_cache,
    )
    sc_dict["frag"], sc_dict["loss"], _ = scorers.fragments(
        cand_dir, rows, mol, short, centre, col["formula_key"], fspec, of_mol,
        cfg.shortlist, cfg.eps["frag"], processes, log=lambda *a: None, water=cfg.eps.get("frag_water", 0),
    )
    sc_dict["ana"], _ = scorers.analogues(
        cand_dir, rows, mol, short, centre, col["formula_key"], keys.to_numpy(zero_copy_only=False),
        molecules, fspec, of_mol, Path(inp["analogue_reference"]), Path(inp["analogue_hide"]),
        Path(inp["structures"]), cfg.shortlist, cfg.eps["ana"], processes,
        log=lambda *a: None, form=cfg.eps.get("ana_form"),
    )

    s_cols, total = combiner.combine(cfg, prior, sc_dict, mol, without_cosine)
    pfs = prior + s_cols["formula"] + np.nan_to_num(s_cols["spectral"], nan=0.0)
    frag_term = s_cols["fragment"]
    ana_term = s_cols["analogue"]
    sim_rel = s_cols["simulated"]
    perm, _ = combiner.order(cfg, mol, total, col["formula_rank"], None, score.CUTOFF, short=short, first=None)
    pm = mol[perm]
    starts = np.searchsorted(pm, np.arange(n_mol))
    rank = np.arange(len(perm)) - starts[pm] + 1

    in_short = np.zeros(len(rows), dtype=bool)
    in_short[short] = True
    in_top50 = np.zeros(len(rows), dtype=bool)
    in_top50[perm[rank <= 50]] = True
    keep = np.flatnonzero(in_short | has_ref | in_top50)

    kept_orig = rows[keep]
    smis = stage.smiles_of(cand_dir / "candidates.parquet", kept_orig)
    names_arr = np.array(molecules, object)
    return pd.DataFrame({
        "molecule_id": names_arr[mol[keep]].tolist(),
        "key": keys.take(pa.array(keep)).to_pylist(),
        "smiles": smis.tolist(),
        "formula_rank": col["formula_rank"][keep].astype(np.int32),
        "orig_row": kept_orig.astype(np.int64),
        "in_shortlist": in_short[keep],
        "has_ref": has_ref[keep],
        "pfs": pfs[keep].astype(np.float64),
        "frag": frag_term[keep].astype(np.float64),
        "ana": ana_term[keep].astype(np.float64),
        "sim_release": sim_rel[keep].astype(np.float64),
        "score_release": total[keep].astype(np.float64),
    })


def cmd_eval_wave1_stack(args: argparse.Namespace) -> None:
    """Evaluate Ranker-v2 ensemble(s) stacked on the Wave 1 Champion (s3_arm3 pos + s2_neg neg + fmax_ent lib)
    at fixed 0.425 weights, paired against BOTH `S0_baseline_0425` AND Wave 1 Champion `S4_t2_s3_mrghyb_neg_ae_ts_hyba`!"""
    datasets = _resolve_datasets(args.datasets, args.external)
    ref = Reference()
    neg_master = _load_all_neg_sims()
    s3_sha = sha256(CKPT_S3_ARM3)
    rel_sha = W.COMBINER["ranker-glacier"]["glacier_sha256"]

    # Parse custom ensembles: e.g. --ensemble v2A_ens=v2_A_last,sim67,final30B
    custom_ensembles: list[tuple[str, list[str]]] = []
    for item in args.ensemble or []:
        label, _, members = item.partition("=")
        if not members:
            raise ValueError(f"--ensemble requires label=r1,r2,... got {item!r}")
        custom_ensembles.append((label.strip(), [m.strip() for m in members.split(",") if m.strip()]))

    # Always include S0_baseline_0425 and Wave 1 Champion S4_t2_s3_mrghyb_neg_ae_ts_hyba (+ optional mh35/auto)
    w1_modes = [
        ("w1_ae_ts", dict(neg_mode="adduct_energy", neg_inst="timsTOF", null_policy="merge204060", metric="hybrid", metric_scope="all")),
    ]
    if args.include_mh35:
        w1_modes.append(("w1_mh35_ts", dict(neg_mode="mh35", neg_inst="timsTOF", null_policy="merge204060", metric="hybrid", metric_scope="all")))
        w1_modes.append(("w1_mh35_auto", dict(neg_mode="mh35", neg_inst="auto", null_policy="merge204060", metric="hybrid", metric_scope="all")))

    STACK_ROOT.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pd.DataFrame] = {}
    hit_stats: dict[str, dict] = {}
    variant_names: list[str] = ["S0_baseline_0425", "W1_t2_ae_ts"]
    if args.include_mh35:
        variant_names += ["W1_t2_mh35_ts", "W1_t2_mh35_auto"]
    for elabel, _ in custom_ensembles:
        variant_names.append(f"Base0425_{elabel}")
        for mtag, _ in w1_modes:
            variant_names.append(f"Mega_{elabel}_{mtag}")

    for ds in datasets:
        t0 = time.time()
        inp = dataset_inputs(ds)
        packs: dict[str, pd.DataFrame] = {
            "base": pq.read_table(EXP0_BUILD / "packs" / "base" / f"{ds}.parquet").to_pandas(),
            "t2_cross": pq.read_table(EXP0_BUILD / "packs" / "t2_cross" / f"{ds}.parquet").to_pandas(),
        }
        for elabel, members in custom_ensembles:
            log(f"[{ds}] building exact pack for custom ensemble {elabel}={members}...")
            packs[elabel] = _build_pack_for_ensemble(ds, members, ref, args.processes)

        st = pq.read_table(inp["spectra"], columns=["molecule_id", "adduct"]).to_pandas()
        st["na"] = st["adduct"].map(norm_adduct)
        st["fam"] = st["na"].map(simulated.FAMILY).fillna("OTHER")
        pos_mols = set(st.loc[st["fam"] == "H", "molecule_id"])
        neg_mols = set(st.loc[st["fam"] == "N", "molecule_id"])
        pos_smis: set[str] = set()
        neg_smis: set[str] = set()
        for dfp in packs.values():
            sub = dfp[dfp["in_shortlist"]]
            pos_smis.update(sub.loc[sub["molecule_id"].isin(pos_mols), "smiles"].tolist())
            neg_smis.update(sub.loc[sub["molecule_id"].isin(neg_mols), "smiles"].tolist())

        # Release GLACIER fallback for any rare newly-shortlisted SMILES absent from s3_arm3
        raw_rel = [Path(d) for d in inp["simulations"]] + [EXTRA_GLACIER_STORE, EXP0_BUILD / "release_glacier_cache" / "MH_35eV", RV2_BUILD / "glacier_cache" / "MH_35eV"]
        rel_dirs = [d for d in dict.fromkeys(raw_rel) if d.is_dir()]
        rel_sims_all = simulated.store_lookup(rel_dirs, pos_smis | neg_smis, glacier_sha256=rel_sha, adduct="[M+H]+", energy=35.0, instrument="QTOF")
        empty_sim = (np.zeros(0, np.float64), np.zeros(0, np.float64))

        # Load s3_arm3 positive multi-energy stores (35 eV only on GNPS, matching Wave 1)
        need_es = (35.0,) if ds == "gnps_timstof_stress" else (20.0, 35.0, 40.0, 60.0, 80.0)
        pos_sims: dict[float, dict] = {}
        ds_hits: dict[str, dict] = {"pos_s3_arm3": {}, "neg_s2_neg": {}}
        for ev in need_es:
            got = simulated.store_lookup(_s3_arm3_dirs(ev), pos_smis, glacier_sha256=s3_sha, adduct="[M+H]+", energy=ev, instrument="timsTOF")
            miss = pos_smis - set(got)
            ds_hits["pos_s3_arm3"][str(int(ev))] = {"hits": len(got), "misses_fallback_release": len(miss), "hit_rate": round(len(got) / max(len(pos_smis), 1), 4)}
            for s in miss:
                got[s] = rel_sims_all.get(s, empty_sim)
            pos_sims[ev] = got
        log(f"  [{ds}] s3_arm3 pos store hit rates: {ds_hits['pos_s3_arm3']}")

        gs_map = {s: normalize_smiles(s) for s in neg_smis}

        # Population & answers
        pop = catalog.population(ds)
        pop = pop[pop.in_primary_denominator].set_index("case_id")
        if ds in UNSEEN_ONLY_DATASETS:
            tr = pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)
            pop = pop[~tr]
        accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()

        df_res = pd.DataFrame(index=pop.index)
        df_res["dataset"] = ds
        df_res["trained_on"] = pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)
        df_res["reachable"] = pop.structure_availability.eq("independently_available")
        df_res["no_reference_left"] = pop.n_target_references_surviving.fillna(0) == 0
        df_res["pubchem_only"] = pop.pubchem_only.astype(bool)
        df_res["has_pos"] = df_res.index.isin(pos_mols)
        df_res["has_neg"] = df_res.index.isin(neg_mols)
        df_res["polarity"] = np.where(
            df_res["has_pos"] & df_res["has_neg"], "both",
            np.where(df_res["has_pos"], "pos_only", np.where(df_res["has_neg"], "neg_only", "other")),
        )

        # Precompute library vectors per pack
        pack_prep = {}
        for pname, dfp in packs.items():
            mols = sorted(dfp["molecule_id"].unique().tolist())
            mp_m = {m: i for i, m in enumerate(mols)}
            mol_arr = dfp["molecule_id"].map(mp_m).to_numpy(np.int64)
            keys = dfp["key"].tolist()
            fr = dfp["formula_rank"].to_numpy(np.int64)
            key_index = ref.key_index(keys)
            spec = stage.read_spectra(Path(inp["spectra"]), mols)
            libs = {}
            for cond in ("twins", "noref"):
                hidden, _ = stage.read_hide(hide_path(ds, cond), mols, ref)
                lib_l, _, _ = stage.library_cosines(ref, mol_arr, key_index, spec, hidden, log=lambda *a: None)
                lib_f, _, _, _ = stage.library_matches(
                    ref, mol_arr, key_index, spec, hidden, log=lambda *a: None,
                    metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR, min_matched_peaks=2,
                )
                libs[f"{cond}_legacy"] = lib_l
                libs[f"{cond}_fmax_ent"] = lib_f
            pack_prep[pname] = (dfp, mols, mol_arr, keys, fr, libs)

        extra_cols = {}

        def _score_variant(vname: str, pname: str, w1_cfg: dict | None) -> None:
            dfp, mols, mol_arr, keys, fr, libs = pack_prep[pname]
            if w1_cfg is None:
                total = dfp["score_release"].to_numpy(np.float64)
            else:
                null_pol = "35ev" if ds == "gnps_timstof_stress" else w1_cfg["null_policy"]
                spectra = _query_spectra_native_neg(
                    ds, Path(inp["spectra"]), mols, True, null_pol, w1_cfg["neg_mode"], w1_cfg["neg_inst"]
                )
                in_short = dfp["in_shortlist"].to_numpy(bool)
                has = np.zeros(len(mols), bool)
                has[list(spectra)] = True
                sel = np.flatnonzero(in_short & has[mol_arr])
                sm = dfp["smiles"].to_numpy(object)[sel]
                want_neg: dict[tuple[str, float, str], set[str]] = {}
                for m_code, s_val in zip(mol_arr[sel].tolist(), sm.tolist()):
                    for entry in spectra[m_code]:
                        if entry[4] == "N":
                            for ev, _ in entry[5]:
                                want_neg.setdefault((entry[6], float(ev), entry[7]), set()).add(s_val)
                neg_by_key: dict[tuple[str, float, str], dict] = {}
                nhit = nmiss = nunsim = 0
                for (ad, ev, inst), smis in want_neg.items():
                    d_k = {}
                    for s in smis:
                        gs = gs_map.get(s)
                        if gs is None:
                            d_k[s] = empty_sim
                            nunsim += 1
                            continue
                        v = neg_master.get((gs, ad, ev, inst))
                        if v is not None:
                            d_k[s] = v
                            nhit += 1
                        else:
                            v2 = neg_master.get((gs, "[M-H]-", 35.0, inst)) or neg_master.get((gs, "[M-H]-", 35.0, "timsTOF"))
                            d_k[s] = v2 if v2 is not None else empty_sim
                            nmiss += 1
                    neg_by_key[(ad, ev, inst)] = d_k
                ds_hits["neg_s2_neg"][vname] = {"hits": nhit, "misses": nmiss, "unsimulable": nunsim, "hit_rate": round(nhit / max(nhit + nmiss, 1), 4)}
                vals = _routed_cosines_native(mol_arr[sel], sm, spectra, pos_sims, neg_by_key, args.processes, metric=w1_cfg["metric"], metric_scope=w1_cfg["metric_scope"])
                raw = np.full(len(mol_arr), np.nan, np.float64)
                raw[sel] = vals
                total = ((dfp["pfs"].to_numpy(np.float64) + np.nan_to_num(C_WEIGHT * raw, nan=0.0)) + dfp["frag"].to_numpy(np.float64)) + dfp["ana"].to_numpy(np.float64)

            for cond in LIB_CONDS:
                lib_v = None if cond == "nolib" else libs[cond]
                perm, _ = score.order(mol_arr, total, fr, lib_v, score.CUTOFF)
                p_ser, rr_ser = _places_rr_fast(perm, mol_arr, keys, mols, accepted, df_res.index)
                extra_cols[f"place_{vname}_{cond}"] = p_ser
                extra_cols[f"rr_{vname}_{cond}"] = rr_ser

        _score_variant("S0_baseline_0425", "base", None)
        _score_variant("W1_t2_ae_ts", "t2_cross", w1_modes[0][1])
        if args.include_mh35:
            _score_variant("W1_t2_mh35_ts", "t2_cross", w1_modes[1][1])
            _score_variant("W1_t2_mh35_auto", "t2_cross", w1_modes[2][1])
        for elabel, _ in custom_ensembles:
            _score_variant(f"Base0425_{elabel}", elabel, None)
            for mtag, mcfg in w1_modes:
                _score_variant(f"Mega_{elabel}_{mtag}", elabel, mcfg)

        df_res = pd.concat([df_res, pd.DataFrame(extra_cols, index=df_res.index)], axis=1)
        frames[ds] = df_res
        hit_stats[ds] = ds_hits
        df_res.to_parquet(STACK_ROOT / f"{args.tag}__{ds}.parquet")
        log(f"[{ds}] Wave 1 stack eval done in {time.time() - t0:.1f} s")

    # Summarize paired vs BOTH S0_baseline_0425 AND Wave 1 Champion W1_t2_ae_ts!
    rng = np.random.default_rng(0)

    def _groups_for(tag: str, d: pd.DataFrame) -> dict[str, pd.DataFrame]:
        out = {"all": d}
        if tag == "casmi2022_transfer":
            unseen = d[~d.trained_on]
            stratum = unseen[unseen.reachable & unseen.no_reference_left]
            out["unseen_396"] = unseen
            out["key172_unseen_noref_annotated"] = stratum[~stratum.pubchem_only]
            out["pubchem201_unseen_noref"] = stratum[stratum.pubchem_only]
            out["key172_pos_only"] = out["key172_unseen_noref_annotated"][out["key172_unseen_noref_annotated"].polarity == "pos_only"]
            out["key172_neg_only"] = out["key172_unseen_noref_annotated"][out["key172_unseen_noref_annotated"].polarity == "neg_only"]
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

    def summarize(tag: str, d: pd.DataFrame) -> dict:
        out_t = {}
        for gname, g in _groups_for(tag, d).items():
            if len(g) == 0:
                continue
            out_t[gname] = {}
            for vname in variant_names:
                out_t[gname][vname] = {}
                for cond in LIB_CONDS:
                    s0_cond = "twins_legacy" if cond == "twins_fmax_ent" else ("noref_legacy" if cond == "noref_fmax_ent" else cond)
                    vs_s0 = paired_stats(g[f"rr_S0_baseline_0425_{s0_cond}"].to_numpy(float), g[f"rr_{vname}_{cond}"].to_numpy(float), rng,
                                         g[f"place_S0_baseline_0425_{s0_cond}"], g[f"place_{vname}_{cond}"])
                    vs_w1 = paired_stats(g[f"rr_W1_t2_ae_ts_{cond}"].to_numpy(float), g[f"rr_{vname}_{cond}"].to_numpy(float), rng,
                                         g[f"place_W1_t2_ae_ts_{cond}"], g[f"place_{vname}_{cond}"])
                    out_t[gname][vname][cond] = {"vs_0425": vs_s0, "vs_W1_champion": vs_w1}
        return out_t

    table = {ds: summarize(ds, d) for ds, d in frames.items()}
    if not args.external and len(frames) > 1:
        table["dev_unseen_pooled"] = summarize("dev_unseen_pooled", pd.concat(list(frames.values())))
        np_keys = [k for k in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products") if k in frames]
        if len(np_keys) > 1:
            table["dev_np_unseen_pooled"] = summarize("dev_np_unseen_pooled", pd.concat([frames[k] for k in np_keys]))

    rec = {
        "tag": args.tag,
        "adduct_weights": getattr(args, "adduct_weights", "legacy"),
        "datasets": datasets,
        "variants": variant_names,
        "hit_stats": hit_stats,
        "table": table,
    }
    out_json = Path(args.out_json) if args.out_json else (STACK_ROOT / f"{args.tag}_summary.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rec, indent=1) + "\n")
    log(f"Wrote Wave 1 stack summary -> {out_json}")

    for ds, gs in table.items():
        print(f"\n=== {ds} ===")
        for gname, vmap in gs.items():
            n_m = vmap[variant_names[0]]["nolib"]["vs_0425"]["molecules"]
            print(f"  [{gname}] (n={n_m})")
            for vname in variant_names:
                rn = vmap[vname]["nolib"]["vs_0425"]
                rw = vmap[vname]["nolib"]["vs_W1_champion"]
                rtf = vmap[vname]["twins_fmax_ent"]["vs_0425"]
                rtfw = vmap[vname]["twins_fmax_ent"]["vs_W1_champion"]
                rnf = vmap[vname]["noref_fmax_ent"]["vs_0425"]
                print(
                    f"    {vname:30s}: nolib={rn['variant']:.4f} (vs0425 {rn['difference']:+.4f} {rn['interval']} | vsW1 {rw['difference']:+.4f} {rw['interval']}) "
                    f"| S5_tw: vs0425 {rtf['difference']:+.4f} / vsW1 {rtfw['difference']:+.4f} | S5_nr: vs0425 {rnf['difference']:+.4f}"
                )


def cmd_prune_cache(args: argparse.Namespace) -> None:
    for ds in args.datasets:
        d = COSINES_ROOT / args.name / ds
        if d.exists():
            shutil.rmtree(d)
            log(f"Pruned cosine cache {d}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("cache-ranker")
    pc.add_argument("--name", required=True)
    pc.add_argument("--ranker", required=True)
    pc.add_argument("--datasets", nargs="*", default=[])
    pc.add_argument("--external", action="store_true")
    pc.add_argument("--threads", type=int, default=16)
    pc.add_argument("--processes", type=int, default=16)
    pc.add_argument("--overwrite", action="store_true")

    ps = sub.add_parser("score-alone")
    ps.add_argument("--tag", required=True)
    ps.add_argument("--spec", action="append", required=True)
    ps.add_argument("--datasets", nargs="*", default=[])
    ps.add_argument("--external", action="store_true")
    ps.add_argument("--adduct-slices", action="store_true")

    pr = sub.add_parser("run-variant")
    pr.add_argument("--name", required=True)
    pr.add_argument("--rankers", nargs="+", required=True)
    pr.add_argument("--weights", default=None)
    pr.add_argument("--datasets", nargs="*", default=[])
    pr.add_argument("--external", action="store_true")
    pr.add_argument("--processes", type=int, default=16)
    pr.add_argument("--overwrite", action="store_true")

    pm = sub.add_parser("compare-runs")
    pm.add_argument("--baseline", default="baseline_0425")
    pm.add_argument("--variant", required=True)
    pm.add_argument("--datasets", nargs="*", default=[])
    pm.add_argument("--external", action="store_true")
    pm.add_argument("--out-json", default=None)

    pw = sub.add_parser("eval-wave1-stack")
    pw.add_argument("--tag", required=True)
    pw.add_argument("--ensemble", action="append", default=[], help="label=r1,r2,... (repeatable)")
    pw.add_argument("--datasets", nargs="*", default=[])
    pw.add_argument("--external", action="store_true")
    pw.add_argument("--include-mh35", action="store_true")
    pw.add_argument("--processes", type=int, default=16)
    pw.add_argument("--out-json", default=None)

    pp = sub.add_parser("prune-cache")
    pp.add_argument("--name", required=True)
    pp.add_argument("--datasets", nargs="+", required=True)

    args = ap.parse_args()
    if args.cmd == "cache-ranker":
        cmd_cache_ranker(args)
    elif args.cmd == "score-alone":
        cmd_score_alone(args)
    elif args.cmd == "run-variant":
        cmd_run_variant(args)
    elif args.cmd == "compare-runs":
        cmd_compare_runs(args)
    elif args.cmd == "eval-wave1-stack":
        cmd_eval_wave1_stack(args)
    elif args.cmd == "prune-cache":
        cmd_prune_cache(args)


if __name__ == "__main__":
    main()
