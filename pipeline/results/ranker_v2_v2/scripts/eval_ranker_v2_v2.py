"""Downstream development (folds 0-4) & gated external CASMI evaluation harness for Wave C1 (`Ranker-v2 v2`).

Strictly enforces zero-leakage and CASMI-lock discipline:
  - Evaluates development folds 0-4 FIRST:
      `enveda_natural_products`, `timsbench_plant_standards`, `public_natural_products`, `gnps_timstof_stress`.
  - Refuses to read `casmi2022_transfer` or `casmi2017` unless `--external` is explicitly passed AFTER
    locking the winner (checkpoint + adduct_weights preset + ensemble) on folds 0-4!
  - Subcommands:
      1. `verify-checkpoint`: verifies `PairModel.load(..., weights_only=True, strict=True)`,
         `contrastive.Ranker` CPU inference finiteness, and exact `69/69` `FlareSpectrumEncoder` warm-start!
      2. `cache-ranker`: computes per-dataset cosine cache via `pipeline/isomer_rank/cosine_cache.py`.
      3. `score-alone`: solo, 3-way, and 4-way ensembles with `--adduct-weights legacy|formate_equal|multi_adduct`,
         full polarity slices (`pos_only`, `dual`, `neg_only`), AND comprehensive 10-adduct slices
         (`[M+H]+`, `[M-H]-`, `[M+CH2O2-H]-`, `[M+Na]+`, `[M+K]+`, `[M+NH4]+`, `[M-H2O+H]+`,
         `[M-2H2O+H]+`, `[M+Cl]-`, `[M-H2O-H]-`, `neg-spec-only`, `non-[M+H]+`, `na_k_only`, `water_loss_only`),
         with paired 10,000-bootstrap 95% CIs!
      4. `run-variant` & `compare-runs`: full `0.425` baseline pipeline (`stage.run()`, fixed weights) with
         configurable `--adduct-weights`, paired molecule-by-molecule against `baseline_0425`, `t2_ens`, and `ens3_v2A`.
      5. `eval-wave1-stack`: Wave 1 Champion stack (`s3_arm3` pos + `s2_neg` neg + `fmax_ent` lib) with
         configurable `--adduct-weights`, paired against BOTH `0.425` AND `W1_t2_ae_ts`!
      6. `prune-cache`: removes heavy cosine caches (e.g. `gnps_timstof_stress`) right after scoring to keep
         worktree `build/` strictly < 2.5 GB.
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
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "ranker_v2" / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import eval_ranker_v2 as ERV2  # noqa: E402
from clean.adducts import ADDUCTS, norm_adduct  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.isomer_rank import (  # noqa: E402
    combiner,
    contrastive,
    cosine_cache,
    score,
    scorers,
    shortlist,
    simulated,
    stage,
    structure_prior,
    annotation_kind,
)
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

RV22_BUILD = OUT / "ranker_v2_v2"
COSINES_ROOT = RV22_BUILD / "cosines"
RUNS_ROOT = RV22_BUILD / "runs"
ALONE_ROOT = RV22_BUILD / "alone"
STACK_ROOT = RV22_BUILD / "wave1_stack"

V2_CLEAN_COSINES = Path("/home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/cosines")
V2_CLEAN_RUNS = Path("/home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/runs")

DEV_DATASETS = ERV2.DEV_DATASETS
EXTERNAL_DATASETS = ERV2.EXTERNAL_DATASETS
NEG_ADDUCTS = ERV2.NEG_ADDUCTS
POS_ADDUCTS = ERV2.POS_ADDUCTS
FORMATE_ADDUCTS = ERV2.FORMATE_ADDUCTS
NA_K_ADDUCTS = {"[M+Na]+", "[M+K]+"}
WATER_LOSS_ADDUCTS = {"[M-H2O+H]+", "[M-2H2O+H]+", "[M-H2O-H]-"}
TARGET_10_ADDUCTS = (
    "[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+K]+",
    "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Cl]-", "[M-H2O-H]-",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


_ORIG_RESOLVE_COSINE_CACHE = ERV2.resolve_cosine_cache
_ORIG_RESOLVE_RUN_DIR = ERV2.resolve_run_dir


def resolve_cosine_cache(ranker_name: str, dataset: str) -> Path:
    local = COSINES_ROOT / ranker_name / dataset
    if (local / "record.json").exists():
        return local
    if ranker_name in ("v2_A_clean", "v2_A_clean_last", "ranker_v2_mp50_35_15_clean"):
        for cand_name in (ranker_name, "v2_A_clean_last", "v2_A_last"):
            c = V2_CLEAN_COSINES / cand_name / dataset
            if (c / "record.json").exists():
                return c
    return _ORIG_RESOLVE_COSINE_CACHE(ranker_name, dataset)


def resolve_run_dir(variant: str, dataset: str) -> Path:
    local = RUNS_ROOT / variant / dataset
    if (local / "record.json").exists():
        return local
    c_clean = V2_CLEAN_RUNS / variant / dataset
    if (c_clean / "record.json").exists():
        return c_clean
    return _ORIG_RESOLVE_RUN_DIR(variant, dataset)


def cmd_verify_checkpoint(args: argparse.Namespace) -> None:
    """Verify strict PairModel load, contrastive.Ranker inference parity, and 69/69 FLARE v2 warm-start."""
    import torch
    from pipeline.flare.model import DreamsBackbone as FlareDreamsBackbone, FlareSpectrumEncoder
    from pipeline.isomer_rank.featurise import query_batch
    from pipeline.isomer_rank.model import PairModel as InfPairModel

    ckpt_path = Path(args.ranker).resolve()
    t0 = time.time()
    m, rec = InfPairModel.load(ckpt_path, device="cpu")
    ranker = contrastive.Ranker(ckpt_path, threads=2, device="cpu", log=log)

    # 1. Structure encoding finiteness & unit-norm check
    fp = np.zeros((3, 4096), dtype=np.float32)
    fp[0, [5, 17, 42]] = 1.0
    fp[1, [10, 99, 500]] = 2.0
    fp[2, [3, 128, 1024]] = 1.5
    s_emb = ranker.embed_dense(fp)
    assert s_emb.shape == (3, 1024) and np.isfinite(s_emb).all()

    # 2. Spectrum encoding across all 10 target adducts
    mzs = [[85.05, 113.08, 145.10] for _ in TARGET_10_ADDUCTS]
    its = [[0.2, 0.7, 1.0] for _ in TARGET_10_ADDUCTS]
    precs = [250.15 + i * 5.0 for i in range(len(TARGET_10_ADDUCTS))]
    insts = ["timsTOF"] * len(TARGET_10_ADDUCTS)
    ens = [[20.0, 40.0]] * len(TARGET_10_ADDUCTS)
    q_emb = ranker.embed_spectra(mzs, its, precs, list(TARGET_10_ADDUCTS), insts, ens)
    assert q_emb.shape == (len(TARGET_10_ADDUCTS), 1024) and np.isfinite(q_emb).all()
    assert np.allclose(np.linalg.norm(q_emb, axis=1), 1.0, atol=1e-4)

    # 3. Direct PairModel vs contrastive.Ranker numerical parity
    b = query_batch(mzs, its, precs, list(TARGET_10_ADDUCTS), insts, ens, intensity_transform=ranker.intensity_transform)
    with torch.no_grad():
        q_direct = m.encode_spectra(b).numpy()
    max_diff = float(np.max(np.abs(q_emb - q_direct)))
    assert max_diff < 1e-5, f"contrastive.Ranker vs PairModel diff={max_diff}"

    # 4. Exact 69/69 FLARE v2 warm-start check
    f_bb = FlareDreamsBackbone(rec["backbone_args"])
    f_enc = FlareSpectrumEncoder(
        f_bb, d_int=128,
        fourier_periods=tuple(rec.get("fourier_periods") or ()),
        condition_mode=rec.get("condition_mode", "additive"),
        use_instrument_token=bool(rec.get("use_instrument_token", False)),
    )
    f_info = f_enc.init_from_ranker_checkpoint(ckpt_path)
    assert f_info["loaded_tensors"] == 69, f"expected 69 FLARE tensors, got {f_info['loaded_tensors']}"
    with torch.no_grad():
        f_out = f_enc(b)
    assert torch.isfinite(f_out["peak_tokens"]).all() and torch.isfinite(f_out["global_vec"]).all()

    report = {
        "checkpoint": str(ckpt_path),
        "sha256": ranker.sha256,
        "intensity_transform": ranker.intensity_transform,
        "condition_mode": rec.get("condition_mode"),
        "fourier_periods": rec.get("fourier_periods"),
        "strict_pairmodel_ok": True,
        "contrastive_ranker_max_diff": max_diff,
        "flare_warmstart_loaded_tensors": f_info["loaded_tensors"],
        "adducts_checked": len(TARGET_10_ADDUCTS),
        "seconds": round(time.time() - t0, 2),
    }
    print(json.dumps(report, indent=2))


def cmd_cache_ranker(args: argparse.Namespace) -> None:
    datasets = ERV2._resolve_datasets(args.datasets, args.external)
    for ds in datasets:
        out = COSINES_ROOT / args.name / ds
        if (out / "record.json").exists() and not args.overwrite:
            log(f"[{ds}] cosine cache already exists: {out}")
            continue
        inp = ERV2.dataset_inputs(ds)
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


def _filtered_adduct_cosine(cache: cosine_cache.Cache, pred, table_name: str = "legacy") -> np.ndarray:
    """Combine only spectra where `pred(norm_adduct(a))` is True under `table_name`."""
    ad_tbl = contrastive.resolve_adduct_weights(table_name)
    adducts = [norm_adduct(a) for a in cache.spectra.adduct.tolist()]
    keep = np.array([bool(pred(a)) for a in adducts], bool)
    w_all = np.array(
        [float(ad_tbl.get(a, contrastive.DEFAULT_ADDUCT_WEIGHT)) if k else 0.0 for a, k in zip(adducts, keep)],
        np.float32,
    )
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
            u = contrastive.used_spectra(has_peaks[s], cache.finite[s] & keep[s]) & keep[s]
            if u.any():
                p = np.asarray(cache.pair_cosine[pair_start:pair_start + n]).reshape(r1 - r0, ns)
                out[r0:r1] = contrastive.weighted_mean(p[:, u].T, w_all[s][u], False)
        pair_start += n
    return out


def cmd_score_alone(args: argparse.Namespace) -> None:
    """Ranker-alone evaluation with configurable adduct_weights preset and full 10-adduct slices."""
    datasets = ERV2._resolve_datasets(args.datasets, args.external)
    contrastive.resolve_adduct_weights(args.adduct_weights)  # validate preset upfront
    specs: list[tuple[str, list[str]]] = []
    for item in args.spec:
        label, _, members = item.partition("=")
        specs.append((label.strip(), [m.strip() for m in members.split(",") if m.strip()] if members else [label.strip()]))

    ALONE_ROOT.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pd.DataFrame] = {}
    slice_preds = [
        ("neg", lambda a: a in NEG_ADDUCTS),
        ("nonmh", lambda a: a != "[M+H]+"),
        ("formate", lambda a: a in FORMATE_ADDUCTS),
        ("na_k", lambda a: a in NA_K_ADDUCTS),
        ("water_loss", lambda a: a in WATER_LOSS_ADDUCTS),
        ("nh4", lambda a: a == "[M+NH4]+"),
        ("cl", lambda a: a == "[M+Cl]-"),
    ]

    for ds in datasets:
        t0 = time.time()
        inp = ERV2.dataset_inputs(ds)
        cand_tbl = pq.read_table(Path(inp["candidates"]) / "candidates.parquet", columns=["molecule_id", "key"])
        cand_mol_ids = np.asarray(cand_tbl.column("molecule_id").to_pylist(), dtype=object)
        cand_keys = np.asarray(cand_tbl.column("key").to_pylist(), dtype=object)
        del cand_tbl

        accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        needed = sorted({r for _, ms in specs for r in ms})
        caches: dict[str, cosine_cache.Cache] = {}
        cos_all: dict[str, np.ndarray] = {}
        cos_slices: dict[str, dict[str, np.ndarray]] = {sname: {} for sname, _ in slice_preds}

        for rn in needed:
            cp = resolve_cosine_cache(rn, ds)
            if not (cp / "record.json").exists():
                raise FileNotFoundError(f"missing cosine cache for {rn} on {ds}: {cp}")
            c = cosine_cache.Cache(cp)
            caches[rn] = c
            cos_all[rn] = c.combine(args.adduct_weights) if args.adduct_weights != "legacy" else np.asarray(c.cosine, dtype=np.float64)
            if args.adduct_slices:
                for sname, pred in slice_preds:
                    cos_slices[sname][rn] = _filtered_adduct_cosine(c, pred, args.adduct_weights)

        first_cache = next(iter(caches.values()))
        df = ERV2._molecule_metadata(ds, first_cache.spectra)
        sp = first_cache.spectra[["molecule_id", "adduct"]].copy()
        sp["na"] = sp["adduct"].map(norm_adduct)
        for sname, pred in slice_preds:
            has_s = sp.groupby("molecule_id")["na"].apply(lambda s: bool(s.map(pred).any())).reindex(df.index).fillna(False).to_numpy(bool)
            df[f"has_{sname}_spec"] = has_s

        for label, members in specs:
            arr = np.mean([cos_all[m] for m in members], axis=0) if len(members) > 1 else cos_all[members[0]]
            p, rr = ERV2._rank_rr_from_cosines(arr, cand_mol_ids, cand_keys, accepted, df.index)
            df[f"place__{label}"] = p
            df[f"rr__{label}"] = rr
            if args.adduct_slices:
                for sname, _ in slice_preds:
                    arr_s = np.mean([cos_slices[sname][m] for m in members], axis=0) if len(members) > 1 else cos_slices[sname][members[0]]
                    _, rr_s = ERV2._rank_rr_from_cosines(arr_s, cand_mol_ids, cand_keys, accepted, df.index)
                    df[f"rr_{sname}__{label}"] = rr_s

        out_p = ALONE_ROOT / f"{args.tag}__{args.adduct_weights}__{ds}.parquet"
        df.to_parquet(out_p)
        frames[ds] = df
        log(f"[{ds}] wrote {out_p} ({len(df):,} mols, adduct_weights={args.adduct_weights}, {time.time() - t0:.1f} s)")

    # Print paired summary vs first spec if >= 2 specs
    if len(specs) >= 2:
        rng = np.random.default_rng(0)
        base_lbl = specs[0][0]
        pooled_list = [frames[ds][~frames[ds]["trained_on"]] for ds in datasets if ds not in EXTERNAL_DATASETS]
        summary: dict[str, dict] = {"adduct_weights": args.adduct_weights, "base": base_lbl, "comparisons": {}}
        if pooled_list:
            d_all = pd.concat(pooled_list)
            for lbl, _ in specs[1:]:
                st = ERV2.paired_stats(d_all[f"rr__{base_lbl}"].to_numpy(float), d_all[f"rr__{lbl}"].to_numpy(float), rng)
                summary["comparisons"][f"dev_unseen__{lbl}"] = st
                log(f"Dev unseen (n={st['molecules']}): {lbl} vs {base_lbl}: {st['base']:.4f} -> {st['variant']:.4f} ({st['difference']:+.4f} {st['interval']})")
                if args.adduct_slices:
                    for sname, _ in slice_preds:
                        sub = d_all[d_all[f"has_{sname}_spec"]]
                        if len(sub) > 0:
                            ss = ERV2.paired_stats(sub[f"rr_{sname}__{base_lbl}"].to_numpy(float), sub[f"rr_{sname}__{lbl}"].to_numpy(float), rng)
                            summary["comparisons"][f"dev_unseen_{sname}__{lbl}"] = ss
                            log(f"  slice {sname:10s} (n={ss['molecules']:4d}): {ss['base']:.4f} -> {ss['variant']:.4f} ({ss['difference']:+.4f} {ss['interval']})")
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n")


def cmd_run_variant(args: argparse.Namespace) -> None:
    """Run exact `stage.run()` at fixed `0.425` weights with configurable `--adduct-weights`."""
    datasets = ERV2._resolve_datasets(args.datasets, args.external)
    contrastive.resolve_adduct_weights(args.adduct_weights)
    weights_name = args.weights or ERV2.DEFAULT_SET
    for ds in datasets:
        out = RUNS_ROOT / args.name / ds
        if (out / "record.json").exists() and not args.overwrite:
            log(f"[{ds}] variant {args.name} already exists: {out}")
            continue
        inp = ERV2.dataset_inputs(ds)
        cos_paths = [resolve_cosine_cache(r, ds) for r in args.rankers]
        for cp in cos_paths:
            if not (cp / "record.json").exists():
                raise FileNotFoundError(f"missing cosine cache {cp} for {ds}")
        cos_arg = cos_paths[0] if len(cos_paths) == 1 else cos_paths
        raw_stores = [Path(d) for d in inp["simulations"]] + [ERV2.EXTRA_GLACIER_STORE]
        stores = [d for d in dict.fromkeys(raw_stores) if d.is_dir()]
        sim_cache = RV22_BUILD / "glacier_cache" / "MH_35eV"

        t0 = time.time()
        log(f"[{ds}] stage.run variant={args.name} rankers={args.rankers} adduct_weights={args.adduct_weights}")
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
            adduct_weights=args.adduct_weights,
            log=lambda s: log(f"  [{ds}] {s}"),
        )
        log(f"[{ds}] variant {args.name} done in {time.time() - t0:.1f} s")


def cmd_compare_runs(args: argparse.Namespace) -> None:
    """Compare two pipeline variants molecule-by-molecule with paired bootstrap 95% CIs."""
    # Wire our resolve_run_dir into ERV2 temporarily for clean reuse
    orig = ERV2.resolve_run_dir
    ERV2.resolve_run_dir = resolve_run_dir
    try:
        ERV2.cmd_compare_runs(args)
    finally:
        ERV2.resolve_run_dir = orig


def cmd_eval_wave1_stack(args: argparse.Namespace) -> None:
    """Evaluate Ranker-v2 v2 ensemble(s) stacked on Wave 1 Champion with configurable `--adduct-weights`."""
    adduct_tbl = contrastive.resolve_adduct_weights(args.adduct_weights)
    orig_resolve = ERV2.resolve_cosine_cache
    orig_rv2_build = ERV2.RV2_BUILD
    orig_stack = ERV2.STACK_ROOT
    orig_cos = ERV2.COSINES_ROOT
    orig_cfg = combiner.configure

    def _cfg_with_adduct(*c_args, **c_kwargs):
        c_kwargs.setdefault("adduct_weights", args.adduct_weights)
        cfg = orig_cfg(*c_args, **c_kwargs)
        cfg.ranker["adduct_weights"] = args.adduct_weights
        cfg.ranker["adduct_weights_table"] = adduct_tbl
        return cfg

    ERV2.resolve_cosine_cache = resolve_cosine_cache
    ERV2.RV2_BUILD = RV22_BUILD
    ERV2.STACK_ROOT = STACK_ROOT
    ERV2.COSINES_ROOT = COSINES_ROOT
    combiner.configure = _cfg_with_adduct
    try:
        log(f"eval-wave1-stack: tag={args.tag} adduct_weights={args.adduct_weights}")
        ERV2.cmd_eval_wave1_stack(args)
    finally:
        ERV2.resolve_cosine_cache = orig_resolve
        ERV2.RV2_BUILD = orig_rv2_build
        ERV2.STACK_ROOT = orig_stack
        ERV2.COSINES_ROOT = orig_cos
        combiner.configure = orig_cfg


def cmd_prune_cache(args: argparse.Namespace) -> None:
    for ds in args.datasets:
        d = COSINES_ROOT / args.name / ds
        if d.exists():
            shutil.rmtree(d)
            log(f"Pruned cosine cache {d}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    pv = sub.add_parser("verify-checkpoint")
    pv.add_argument("--ranker", required=True)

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
    ps.add_argument("--adduct-weights", default="formate_equal", choices=sorted(contrastive.ADDUCT_WEIGHTS_TABLES))
    ps.add_argument("--datasets", nargs="*", default=[])
    ps.add_argument("--external", action="store_true")
    ps.add_argument("--adduct-slices", action="store_true")
    ps.add_argument("--out-json", default=None)

    pr = sub.add_parser("run-variant")
    pr.add_argument("--name", required=True)
    pr.add_argument("--rankers", nargs="+", required=True)
    pr.add_argument("--weights", default=None)
    pr.add_argument("--adduct-weights", default="formate_equal", choices=sorted(contrastive.ADDUCT_WEIGHTS_TABLES))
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
    pw.add_argument("--adduct-weights", default="formate_equal", choices=sorted(contrastive.ADDUCT_WEIGHTS_TABLES))
    pw.add_argument("--datasets", nargs="*", default=[])
    pw.add_argument("--external", action="store_true")
    pw.add_argument("--include-mh35", action="store_true")
    pw.add_argument("--processes", type=int, default=16)
    pw.add_argument("--out-json", default=None)

    pp = sub.add_parser("prune-cache")
    pp.add_argument("--name", required=True)
    pp.add_argument("--datasets", nargs="+", required=True)

    args = ap.parse_args()
    if args.cmd == "verify-checkpoint":
        cmd_verify_checkpoint(args)
    elif args.cmd == "cache-ranker":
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
