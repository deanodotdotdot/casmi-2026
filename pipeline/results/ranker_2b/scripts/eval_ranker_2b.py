"""Paired evaluation harness for Experiment 2b (`exp-ranker-2b`).

Strictly enforces the zero-leakage and external-check discipline:
  - Evaluates development datasets (folds 0-4) FIRST:
      `enveda_natural_products`, `timsbench_plant_standards`, `public_natural_products`, `gnps_timstof_stress`.
  - Refuses to read `casmi2022_transfer` or `casmi2017` unless `--external` is explicitly passed after locking.
  - Holds the shipped 21 November 2026 default weights fixed (`0.425` default, NO refitting) and reuses existing
    read-only cosine caches for `sim67`, `sim50`, `final30B`, and `sim67_timstof` plus existing baseline runs.
  - Disk-conscious: supports `--prune-cache` on heavy datasets (e.g. `gnps_timstof_stress`, 1.4 GB) right after
    computing all ranker-alone metrics, polarity/adduct slices, and full-pipeline `stage.run()` outputs so worktree
    `build/` stays strictly under 3 GB at all times.

Subcommands:
  cache-ranker   Build cosine cache(s) for a checkpoint on requested datasets.
  score-alone    Compute per-molecule ranker-alone MRR@25 (solo + ensembles + polarity/adduct slices) directly from
                 cosine caches and save compact per-molecule parquet + paired comparison JSON/MD.
  run-variant    Run full 0.425 pipeline (`stage.run()`, weights fixed) for a named ranker ensemble.
  compare-runs   Compare two full-pipeline variants molecule-by-molecule (nolib, twins, noref) with 95% bootstrap CIs
                 across standard strata, PubChem-only stratum, and polarity strata.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import ADDUCTS  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.isomer_rank import cosine_cache  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

DEFAULT_SET = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
DEV_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
EXTERNAL_DATASETS = ("casmi2022_transfer", "casmi2017")
ALL_DATASETS = DEV_DATASETS + EXTERNAL_DATASETS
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

ANSWERS_BUILD = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build")
CAPTURES = ANSWERS_BUILD / "answers_at_places_2_to_25" / "capture"
EXTRA_GLACIER_STORE = ANSWERS_BUILD / "glacier" / "cache" / "MH_35eV"
WATER_BUILD = Path("/home/dean/mass-spec-read-water-final30b/build/water_final30b_reading")
TRACK2_BUILD = Path("/home/dean/mass-spec-exp-timstof-downstream/build/timstof_downstream")

R2B_BUILD = OUT / "ranker_2b"
COSINES_ROOT = R2B_BUILD / "cosines"
RUNS_ROOT = R2B_BUILD / "runs"
ALONE_ROOT = R2B_BUILD / "alone"

NEG_ADDUCTS = {a for a, (z, _, _) in ADDUCTS.items() if z < 0}
POS_ADDUCTS = {a for a, (z, _, _) in ADDUCTS.items() if z > 0}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _resolve_datasets(requested: list[str], include_external: bool) -> list[str]:
    if not requested:
        return list(ALL_DATASETS if include_external else DEV_DATASETS)
    for ds in requested:
        if ds in EXTERNAL_DATASETS and not include_external:
            raise SystemExit(
                f"refusing to read external dataset {ds!r} without explicit --external flag "
                "(evaluate folds 0-4 first, lock decision, then read CASMI once)"
            )
    return list(requested)


def dataset_inputs(dataset: str) -> dict:
    return json.loads((CAPTURES / dataset / "capture.json").read_text())["inputs"]


def resolve_cosine_cache(ranker_name: str, dataset: str) -> Path:
    inp = dataset_inputs(dataset)
    if ranker_name == "sim67":
        return Path(inp["cosines"][0])
    if ranker_name == "sim50":
        return Path(inp["cosines"][1])
    if ranker_name == "final30":
        return Path(inp["cosines"][2])
    if ranker_name == "final30B":
        cand = WATER_BUILD / "cosines" / "final30B" / dataset
        if (cand / "record.json").exists():
            return cand
        return TRACK2_BUILD / "cosines" / "final30B" / dataset
    if ranker_name in ("sim67_timstof", "sim67_timstof_last"):
        return TRACK2_BUILD / "cosines" / "sim67_timstof_last" / dataset
    if ranker_name in ("sim50_timstof", "sim50_timstof_last"):
        return TRACK2_BUILD / "cosines" / "sim50_timstof_last" / dataset
    return COSINES_ROOT / ranker_name / dataset


def resolve_run_dir(variant: str, dataset: str) -> Path:
    if variant == "baseline_0425":
        cand = WATER_BUILD / "runs" / dataset
        if (cand / "record.json").exists():
            return cand
        return TRACK2_BUILD / "runs" / "baseline_0425" / dataset
    if variant in ("sim67_timstof_ens", "t2_ens_cross_s67t_s67"):
        return TRACK2_BUILD / "runs" / "t2_ens_cross_s67t_s67" / dataset
    return RUNS_ROOT / variant / dataset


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


def _molecule_metadata(dataset: str, spectra_df: pd.DataFrame) -> pd.DataFrame:
    """Per-molecule population attributes + polarity & adduct strata."""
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

    # Polarity & adduct groups from the actual query spectra read by the ranker
    sp = spectra_df[["molecule_id", "adduct"]].copy()
    sp["is_pos"] = sp["adduct"].isin(POS_ADDUCTS)
    sp["is_neg"] = sp["adduct"].isin(NEG_ADDUCTS)
    sp["is_mh"] = sp["adduct"] == "[M+H]+"
    g = sp.groupby("molecule_id").agg(
        has_pos=("is_pos", "any"),
        has_neg=("is_neg", "any"),
        all_mh=("is_mh", "all"),
        has_non_mh=("is_mh", lambda s: bool((~s).any())),
    )
    g = g.reindex(df.index)
    hp = g["has_pos"].fillna(False).to_numpy(bool)
    hn = g["has_neg"].fillna(False).to_numpy(bool)
    pol = np.where(hp & hn, "dual", np.where(hp, "pos_only", np.where(hn, "neg_only", "other")))
    df["polarity"] = pol
    df["all_mh"] = g["all_mh"].fillna(False).to_numpy(bool)
    df["has_neg_spec"] = hn
    df["has_non_mh_spec"] = g["has_non_mh"].fillna(False).to_numpy(bool)
    return df


def _rank_rr_from_cosines(
    cos: np.ndarray,
    cand_mol_ids: np.ndarray,
    cand_keys: np.ndarray,
    accepted: dict[str, set[str]],
    pop_index: pd.Index,
) -> tuple[pd.Series, pd.Series]:
    """Rank each molecule's unique candidate keys by descending cosine (first occurrence kept, matching stage.py)."""
    # Keep first occurrence per (molecule_id, key) and compute rank of first accepted answer
    place: dict[str, float] = {}
    n = len(cos)
    if n == 0:
        s = pd.Series(np.nan, index=pop_index)
        return s, pd.Series(0.0, index=pop_index)

    # Candidates are in molecule_id order; find contiguous spans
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
        # Deduplicate keeping first key (matches stage.py candidate dedup)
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
        # Descending cosine, NaNs last
        sc = np.where(np.isfinite(cs), cs, -np.inf)
        order = np.argsort(-sc, kind="stable")
        rk = next((i + 1 for i, j in enumerate(order) if ks[j] in acc), np.nan)
        place[m] = rk

    p = pd.Series(place).reindex(pop_index)
    rr = (1.0 / p.where(p <= CUT)).fillna(0.0)
    return p, rr


def _neg_only_cosine(cache: cosine_cache.Cache) -> np.ndarray:
    """Combine ONLY negative-mode spectra per molecule (NaN for molecules with no negative-mode spectra)."""
    neg_table = {a: (1.0 if a in NEG_ADDUCTS else 0.0) for a in ADDUCTS}
    # Use custom weights that zero out positive adducts; handle zero denominator safely
    from pipeline.isomer_rank.contrastive import ADDUCT_WEIGHTS, DEFAULT_ADDUCT_WEIGHT, used_spectra, weighted_mean

    adducts = cache.spectra.adduct.tolist()
    is_neg = np.array([a in NEG_ADDUCTS for a in adducts], bool)
    w_all = np.array([float(ADDUCT_WEIGHTS.get(a, DEFAULT_ADDUCT_WEIGHT)) if a in NEG_ADDUCTS else 0.0 for a in adducts], np.float32)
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
            u = used_spectra(has_peaks[s], cache.finite[s] & is_neg[s]) & is_neg[s]
            if u.any():
                p = np.asarray(cache.pair_cosine[pair_start:pair_start + n]).reshape(r1 - r0, ns)
                out[r0:r1] = weighted_mean(p[:, u].T, w_all[s][u], False)
        pair_start += n
    return out


def _non_mh_cosine(cache: cosine_cache.Cache) -> np.ndarray:
    """Combine ONLY non-[M+H]+ spectra per molecule (NaN for molecules with only [M+H]+ spectra)."""
    from pipeline.isomer_rank.contrastive import ADDUCT_WEIGHTS, DEFAULT_ADDUCT_WEIGHT, used_spectra, weighted_mean

    adducts = cache.spectra.adduct.tolist()
    is_non_mh = np.array([a != "[M+H]+" for a in adducts], bool)
    w_all = np.array([float(ADDUCT_WEIGHTS.get(a, DEFAULT_ADDUCT_WEIGHT)) if a != "[M+H]+" else 0.0 for a in adducts], np.float32)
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
            u = used_spectra(has_peaks[s], cache.finite[s] & is_non_mh[s]) & is_non_mh[s]
            if u.any():
                p = np.asarray(cache.pair_cosine[pair_start:pair_start + n]).reshape(r1 - r0, ns)
                out[r0:r1] = weighted_mean(p[:, u].T, w_all[s][u], False)
        pair_start += n
    return out


def cmd_score_alone(args: argparse.Namespace) -> None:
    """Compute compact per-molecule ranker-alone RR tables for solo & ensemble rankers on a dataset."""
    datasets = _resolve_datasets(args.datasets, args.external)
    # Parse specs like "label=r1,r2,r3"
    specs: list[tuple[str, list[str]]] = []
    for item in args.spec:
        label, _, members = item.partition("=")
        if not members:
            specs.append((label, [label]))
        else:
            specs.append((label, [m.strip() for m in members.split(",") if m.strip()]))

    ALONE_ROOT.mkdir(parents=True, exist_ok=True)
    for ds in datasets:
        t0 = time.time()
        inp = dataset_inputs(ds)
        cand_tbl = pq.read_table(Path(inp["candidates"]) / "candidates.parquet", columns=["molecule_id", "key"])
        cand_mol_ids = np.asarray(cand_tbl.column("molecule_id").to_pylist(), dtype=object)
        cand_keys = np.asarray(cand_tbl.column("key").to_pylist(), dtype=object)
        del cand_tbl

        accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()

        # Load unique required ranker caches once
        needed_names = sorted({r for _, ms in specs for r in ms})
        caches: dict[str, cosine_cache.Cache] = {}
        cos_all: dict[str, np.ndarray] = {}
        cos_neg: dict[str, np.ndarray] = {}
        cos_nonmh: dict[str, np.ndarray] = {}
        for rn in needed_names:
            cp = resolve_cosine_cache(rn, ds)
            if not (cp / "record.json").exists():
                raise FileNotFoundError(f"missing cosine cache for {rn} on {ds}: {cp}")
            c = cosine_cache.Cache(cp)
            caches[rn] = c
            cos_all[rn] = np.asarray(c.cosine, dtype=np.float64)
            if args.adduct_slices:
                cos_neg[rn] = _neg_only_cosine(c)
                cos_nonmh[rn] = _non_mh_cosine(c)

        first_cache = caches[needed_names[0]]
        df = _molecule_metadata(ds, first_cache.spectra)

        for label, members in specs:
            arr = np.mean([cos_all[m] for m in members], axis=0) if len(members) > 1 else cos_all[members[0]]
            p, rr = _rank_rr_from_cosines(arr, cand_mol_ids, cand_keys, accepted, df.index)
            df[f"place__{label}"] = p
            df[f"rr__{label}"] = rr
            if args.adduct_slices:
                arr_n = np.mean([cos_neg[m] for m in members], axis=0) if len(members) > 1 else cos_neg[members[0]]
                _, rr_n = _rank_rr_from_cosines(arr_n, cand_mol_ids, cand_keys, accepted, df.index)
                df[f"rr_neg__{label}"] = rr_n
                arr_nm = np.mean([cos_nonmh[m] for m in members], axis=0) if len(members) > 1 else cos_nonmh[members[0]]
                _, rr_nm = _rank_rr_from_cosines(arr_nm, cand_mol_ids, cand_keys, accepted, df.index)
                df[f"rr_nonmh__{label}"] = rr_nm

        out_p = ALONE_ROOT / f"{args.tag}__{ds}.parquet"
        df.to_parquet(out_p)
        log(f"[{ds}] wrote ranker-alone per-molecule table {out_p} ({len(df):,} mols, {len(specs)} specs, {time.time()-t0:.1f}s)")


def cmd_run_variant(args: argparse.Namespace) -> None:
    from pipeline.isomer_rank import stage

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
        sim_cache = R2B_BUILD / "glacier_cache" / "MH_35eV"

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


def _groups(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    unseen = d[~d.trained_on]
    stratum = unseen[unseen.reachable & unseen.no_reference_left]
    out = {
        "every molecule": d,
        "the ranker never saw": unseen,
        "the ranker was trained on": d[d.trained_on],
        "never seen, no reference spectrum left": stratum,
        "never seen, no reference spectrum left, annotated answer": stratum[~stratum.pubchem_only],
        "never seen, no reference spectrum left, PubChem-only answer": stratum[stratum.pubchem_only],
        "unseen: pos-only": unseen[unseen.polarity == "pos_only"],
        "unseen: dual": unseen[unseen.polarity == "dual"],
        "unseen: neg-only": unseen[unseen.polarity == "neg_only"],
    }
    return out


def cmd_compare_runs(args: argparse.Namespace) -> None:
    datasets = _resolve_datasets(args.datasets, args.external)
    rng = np.random.default_rng(0)
    frames = {ds: _per_molecule_runs(ds, args.baseline, args.variant) for ds in datasets}
    table = {
        ds: {
            g: {
                cond: paired_stats(
                    h[f"rr_base_{cond}"].to_numpy(float),
                    h[f"rr_var_{cond}"].to_numpy(float),
                    rng,
                    h[f"place_base_{cond}"],
                    h[f"place_var_{cond}"],
                )
                for cond in CONDITIONS
            }
            for g, h in _groups(d).items()
        }
        for ds, d in frames.items()
    }
    dev = [frames[ds] for ds in datasets if ds not in EXTERNAL_DATASETS]
    if len(dev) > 1:
        pooled = pd.concat(dev)
        table["development datasets pooled"] = {
            g: {
                cond: paired_stats(
                    h[f"rr_base_{cond}"].to_numpy(float),
                    h[f"rr_var_{cond}"].to_numpy(float),
                    rng,
                    h[f"place_base_{cond}"],
                    h[f"place_var_{cond}"],
                )
                for cond in CONDITIONS
            }
            for g, h in _groups(pooled).items()
        }
        np_dev = [frames[ds] for ds in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products") if ds in frames]
        if len(np_dev) > 1:
            pooled_np = pd.concat(np_dev)
            table["natural products pooled"] = {
                g: {
                    cond: paired_stats(
                        h[f"rr_base_{cond}"].to_numpy(float),
                        h[f"rr_var_{cond}"].to_numpy(float),
                        rng,
                        h[f"place_base_{cond}"],
                        h[f"place_var_{cond}"],
                    )
                    for cond in CONDITIONS
                }
                for g, h in _groups(pooled_np).items()
            }

    rec = {
        "baseline": args.baseline,
        "variant": args.variant,
        "datasets": datasets,
        "metric": f"MRR@{CUT} of the first accepted answer (3-spectrum view)",
        "interval": f"2.5% and 97.5% quantiles of mean paired difference ({BOOT:,} bootstrap resamples)",
        "table": table,
    }
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=1) + "\n")

    lines = [
        f"# Paired comparison: `{args.variant}` vs `{args.baseline}`",
        "",
        f"MRR@{CUT} of the first accepted answer (3-spectrum view), 95% paired bootstrap intervals ({BOOT:,} resamples).",
        "",
    ]
    for cond, title in (("nolib", "Library off"), ("twins", "Twins hidden"), ("noref", "All references hidden")):
        lines += [
            f"## {title}",
            "",
            "| dataset | n | group | base | var | diff | 95% CI | + | - | #1 base | #1 var |",
            "|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|",
        ]
        for ds, gs in table.items():
            for g, v in gs.items():
                r = v[cond]
                if not r["molecules"]:
                    continue
                lines.append(
                    f"| {NAMES.get(ds, ds)} | {r['molecules']:,} | {g} | {r['base']:.4f} | {r['variant']:.4f} | "
                    f"{r['difference']:+.4f} | [{r['interval'][0]:+.4f}, {r['interval'][1]:+.4f}] | "
                    f"{r['better']} | {r['worse']} | {r['first_place_base']} | {r['first_place_variant']} |"
                )
        lines.append("")
    md = "\n".join(lines)
    if args.out_md:
        p = Path(args.out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md)
    print(md)


def cmd_prune_cache(args: argparse.Namespace) -> None:
    for ds in args.datasets:
        d = COSINES_ROOT / args.name / ds
        if d.exists():
            shutil.rmtree(d)
            log(f"Pruned cosine cache {d}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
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
    ps.add_argument("--spec", action="append", required=True, help="label=r1,r2,... (repeatable)")
    ps.add_argument("--datasets", nargs="*", default=[])
    ps.add_argument("--external", action="store_true")
    ps.add_argument("--adduct-slices", action="store_true", help="also score neg-only and non-[M+H]+ spectrum slices")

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
    pm.add_argument("--out-md", default=None)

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
    elif args.cmd == "prune-cache":
        cmd_prune_cache(args)


if __name__ == "__main__":
    main()
