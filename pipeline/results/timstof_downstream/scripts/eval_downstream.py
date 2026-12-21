"""Unified paired evaluation script for Track 1 (timsTOF GLACIER in ranking stage), Track 2 (new contrastive rankers
trained on s2_arm3 timsTOF simulations), and Track 1 + Track 2 combined.

Holds the shipped 21 November 2026 default weights fixed
(`ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable`, public board 0.425;
c = 17.767) and compares every variant molecule-by-molecule against that exact baseline, following the methodology of
`water_final30b_reading.py`:
  - Primary metric: paired MRR@25 of the first accepted answer (3-spectrum view) with 10,000-resample 95% bootstrap CIs
  - Conditions: `nolib` (library off), `twins` (query's own library twins hidden), `noref` (all references hidden)
  - Development datasets (folds 0-4) are evaluated FIRST:
      enveda_natural_products, timsbench_plant_standards, public_natural_products, gnps_timstof_stress
  - External check datasets (`casmi2022_transfer`, `casmi2017`) are read ONCE only when `--external` is explicitly
    requested for a locked variant.

Subcommands:
  cache-ranker   Compute cosine caches for a ranker checkpoint on the requested datasets.
  run-variant    Run `stage.run()` for a named variant (custom GLACIER, custom ranker(s), or both) with weights fixed.
  compare        Compute paired MRR@25 tables + 95% CIs comparing variant vs baseline across all strata.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.isomer_rank import weights as W  # noqa: E402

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
DOWNSTREAM_BUILD = ROOT / "build" / "timstof_downstream"
COSINES_ROOT = DOWNSTREAM_BUILD / "cosines"
RUNS_ROOT = DOWNSTREAM_BUILD / "runs"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def dataset_inputs(dataset: str) -> dict:
    rec = json.loads((CAPTURES / dataset / "capture.json").read_text())
    return rec["inputs"]


def resolve_cosine_cache(ranker_name: str, dataset: str) -> Path:
    """Resolve an existing or newly built cosine cache for (ranker_name, dataset)."""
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
        return COSINES_ROOT / "final30B" / dataset
    return COSINES_ROOT / ranker_name / dataset


def resolve_run_dir(variant: str, dataset: str) -> Path:
    if variant == "baseline_0425":
        w_dir = WATER_BUILD / "runs" / dataset
        if (w_dir / "record.json").exists():
            return w_dir
    return RUNS_ROOT / variant / dataset


def cmd_cache_ranker(args: argparse.Namespace) -> None:
    datasets = _resolve_datasets(args.datasets, args.external)
    for ds in datasets:
        out = COSINES_ROOT / args.name / ds
        if (out / "record.json").exists():
            log(f"[{ds}] cache already exists: {out}")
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
        log(f"[{ds}] cache {args.name} complete in {time.time() - t0:.1f} s")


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

        # Ranker cosines
        if args.rankers:
            cos_paths = [resolve_cosine_cache(r, ds) for r in args.rankers]
            for cp in cos_paths:
                if not (cp / "record.json").exists():
                    raise FileNotFoundError(f"missing cosine cache {cp} for dataset {ds}")
            cos_arg = cos_paths[0] if len(cos_paths) == 1 else cos_paths
            allow_custom_ranker = args.rankers != ["sim67", "sim50", "final30B"] or weights_name != DEFAULT_SET
        else:
            cos_arg = [
                resolve_cosine_cache("sim67", ds),
                resolve_cosine_cache("sim50", ds),
                resolve_cosine_cache("final30B", ds),
            ]
            for cp in cos_arg:
                if not (cp / "record.json").exists():
                    raise FileNotFoundError(f"missing baseline cosine cache {cp} for dataset {ds}")
            allow_custom_ranker = False

        # GLACIER setup (supports per-dataset instrument routing via `auto` = timsTOF on timsTOF sets, Orbitrap on NP/CASMI)
        glacier_ckpt = Path(args.glacier).resolve() if args.glacier else None
        allow_custom_glacier = bool(glacier_ckpt is not None)
        glacier_inst = args.glacier_instrument
        if glacier_inst == "auto":
            glacier_inst = "Orbitrap" if ds in ("public_natural_products", "casmi2022_transfer", "casmi2017") else "timsTOF"

        if args.simulations:
            stores = [Path(s).resolve() for s in args.simulations]
            if glacier_inst and all((s / glacier_inst).is_dir() for s in stores):
                stores = [s / glacier_inst for s in stores]
        elif allow_custom_glacier:
            raise ValueError("--simulations is required when evaluating a custom --glacier checkpoint")
        else:
            raw_stores = [Path(d) for d in inp["simulations"]] + [EXTRA_GLACIER_STORE]
            stores = [d for d in dict.fromkeys(raw_stores) if d.is_dir()]

        t0 = time.time()
        log(
            f"[{ds}] running variant {args.name} (weights={weights_name}, rankers={args.rankers or 'default3'}, "
            f"glacier={glacier_ckpt.parent.name if glacier_ckpt else 'release'}, inst={glacier_inst or 'QTOF'})"
        )
        sim_cache = (
            DOWNSTREAM_BUILD / "track1" / "cache" / glacier_ckpt.parent.name / (glacier_inst or "QTOF")
            if allow_custom_glacier
            else DOWNSTREAM_BUILD / "track2" / "glacier_cache" / "MH_35eV"
        )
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
            glacier=glacier_ckpt,
            simulation_cache=sim_cache,
            obtainable=Path(inp["obtainable"]),
            glacier_instrument=glacier_inst,
            allow_custom_glacier=allow_custom_glacier,
            allow_custom_ranker=allow_custom_ranker,
            log=lambda s: log(f"  [{ds}] {s}"),
        )
        log(f"[{ds}] variant {args.name} done in {time.time() - t0:.1f} s")


def _order(directory: Path, promoted_only: bool = False) -> dict:
    r = pq.read_table(directory / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    if promoted_only:
        r = r[r.promoted]
    return {m: g.key.tolist() for m, g in r.sort_values(["molecule_id", "rank"]).groupby("molecule_id", sort=False)}


def _per_molecule(dataset: str, base_name: str, var_name: str) -> pd.DataFrame:
    inp = dataset_inputs(dataset)
    tree = Path(inp["candidates"]).parent
    base_dir = resolve_run_dir(base_name, dataset)
    var_dir = resolve_run_dir(var_name, dataset)
    for label, d in ((base_name, base_dir), (var_name, var_dir)):
        if not (d / "record.json").exists():
            raise FileNotFoundError(f"missing run output for {label} on {dataset}: {d}")
        rec = json.loads((d / "record.json").read_text())
        if rec["input"]["reference"] is not None:
            raise ValueError(f"{d} was not run with library off")
        if Path(rec["input"]["candidates"]).resolve() != Path(inp["candidates"]).resolve():
            raise ValueError(f"{d} read different candidates than {inp['candidates']}")

    promoted = {}
    for cond in ("twins", "noref"):
        d = tree / f"isomer_rank_formula_only_{cond}"
        promoted[cond] = _order(d, promoted_only=True)

    pop = catalog.population(dataset)
    pop = pop[pop.in_primary_denominator].set_index("case_id")
    accepted = catalog.answers(dataset).groupby("case_id").metric_key.agg(set).to_dict()

    df = pd.DataFrame(index=pop.index)
    df["dataset"] = dataset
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

    df["trained_on"] = pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)
    df["reachable"] = pop.structure_availability.eq("independently_available")
    df["no_reference_left"] = pop.n_target_references_surviving.fillna(0) == 0
    df["pubchem_only"] = pop.pubchem_only
    df["fold"] = pop.fold
    return df


def _paired(g: pd.DataFrame, cond: str, rng: np.random.Generator) -> dict:
    a = g[f"rr_base_{cond}"].to_numpy(float)
    b = g[f"rr_var_{cond}"].to_numpy(float)
    x = b - a
    if len(x) == 0:
        return {"molecules": 0}
    boot = rng.choice(x, (BOOT, len(x))).mean(1)
    pa_, pb = g[f"place_base_{cond}"], g[f"place_var_{cond}"]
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


def _groups(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {
        "every molecule": d,
        "the ranker never saw": d[~d.trained_on],
        "the ranker was trained on": d[d.trained_on],
    }
    stratum = d[~d.trained_on & d.reachable & d.no_reference_left]
    out["never seen, no reference spectrum left"] = stratum
    out["never seen, no reference spectrum left, annotated answer"] = stratum[stratum.pubchem_only == False]  # noqa: E712
    return out


def cmd_compare(args: argparse.Namespace) -> None:
    datasets = _resolve_datasets(args.datasets, args.external)
    rng = np.random.default_rng(0)
    frames = {ds: _per_molecule(ds, args.baseline, args.variant) for ds in datasets}
    table = {
        ds: {g: {cond: _paired(h, cond, rng) for cond in CONDITIONS} for g, h in _groups(d).items()}
        for ds, d in frames.items()
    }
    dev = [frames[ds] for ds in datasets if ds not in EXTERNAL_DATASETS]
    if len(dev) > 1:
        pooled = pd.concat(dev)
        table["development datasets pooled"] = {
            g: {cond: _paired(h, cond, rng) for cond in CONDITIONS}
            for g, h in list(_groups(pooled).items())[:3]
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
    for cond, title in (
        ("nolib", "The library off"),
        ("twins", "The query's own library twins hidden"),
        ("noref", "Every reference spectrum of the molecule hidden"),
    ):
        lines += [
            f"## {title}",
            "",
            "| dataset | molecules | group | baseline | variant | diff | 95% CI | better | worse | #1 base | #1 var |",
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


def _resolve_datasets(requested: list[str], include_external: bool) -> list[str]:
    if not requested:
        return list(ALL_DATASETS if include_external else DEV_DATASETS)
    for ds in requested:
        if ds in EXTERNAL_DATASETS and not include_external:
            raise SystemExit(
                f"refusing to read external dataset {ds!r} without explicit --external flag "
                "(read folds 0-4 first, then read CASMI once for locked variants)"
            )
    return list(requested)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("cache-ranker")
    pc.add_argument("--name", required=True)
    pc.add_argument("--ranker", required=True)
    pc.add_argument("--datasets", nargs="*", default=[])
    pc.add_argument("--external", action="store_true")
    pc.add_argument("--threads", type=int, default=12)
    pc.add_argument("--processes", type=int, default=12)

    pr = sub.add_parser("run-variant")
    pr.add_argument("--name", required=True)
    pr.add_argument("--weights", default=None)
    pr.add_argument("--rankers", nargs="*", default=None)
    pr.add_argument("--glacier", default=None)
    pr.add_argument("--glacier-instrument", default=None)
    pr.add_argument("--simulations", nargs="*", default=None)
    pr.add_argument("--datasets", nargs="*", default=[])
    pr.add_argument("--external", action="store_true")
    pr.add_argument("--processes", type=int, default=12)
    pr.add_argument("--overwrite", action="store_true")

    pm = sub.add_parser("compare")
    pm.add_argument("--baseline", default="baseline_0425")
    pm.add_argument("--variant", required=True)
    pm.add_argument("--datasets", nargs="*", default=[])
    pm.add_argument("--external", action="store_true")
    pm.add_argument("--out-json", default=None)
    pm.add_argument("--out-md", default=None)

    args = ap.parse_args()
    if args.cmd == "cache-ranker":
        cmd_cache_ranker(args)
    elif args.cmd == "run-variant":
        cmd_run_variant(args)
    elif args.cmd == "compare":
        cmd_compare(args)


if __name__ == "__main__":
    main()
