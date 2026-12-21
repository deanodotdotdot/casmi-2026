"""Pure negative-mode downstream evaluation on folds 0-4 (Enveda natural products & Public natural products)
and — ONLY when `--external` is passed after folds 0-4 clearly win — one locked read on CASMI 2022 transfer & CASMI 2017.

Holds the shipped 21 November 2026 default weights FIXED (`c = 17.767`, `0.425` public board set) and keeps
100% of positive-family query spectra on release `glacier_msg.ckpt` (`MH_35eV`, `QTOF`, `35 eV`), swapping
ONLY negative-family query spectra (`[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`, `[M-H2O-H]-`) onto `s2_neg` (shift = 0)!

Subcommands:
  prepare-manifest  Extract deduplicated `(glacier_smiles, adduct, energy, instrument)` jobs for shortlisted
                    candidates of molecules with negative-family spectra.
  run               Run exact `stage.run()` with release `glacier_msg.ckpt` on positive-family queries and
                    `s2_neg` on negative-family queries (supports `mh_35eV` and `adduct_energy` modes +
                    `timsTOF`/`auto` instrument routing).
  compare           Compute paired MRR@25 (nolib / twins / noref) vs `baseline_0425` with 10,000-resample 95%
                    bootstrap CIs, stratified by query polarity (Positive-only [must be exact 0.0000!],
                    Both positive & negative, Negative-only, All unseen, and CASMI annotated board-proxy).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "timstof_downstream" / "scripts"))

import eval_downstream as ED  # noqa: E402
import neg_common as C  # noqa: E402
from clean.adducts import norm_adduct  # noqa: E402
from clean.instruments import instrument_class  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.glacier._chem import normalize_smiles  # noqa: E402
from pipeline.isomer_rank import scorers, simulated, stage  # noqa: E402

DEV_NEG_DATASETS = ("enveda_natural_products", "public_natural_products")
EXT_NEG_DATASETS = ("casmi2022_transfer", "casmi2017")
POS_ADDUCTS = frozenset({"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+"})


def _resolve_datasets(req: list[str], external: bool) -> list[str]:
    if not req:
        return list(EXT_NEG_DATASETS if external else DEV_NEG_DATASETS)
    for ds in req:
        if ds in EXT_NEG_DATASETS and not external:
            raise SystemExit(f"refusing to read external dataset {ds!r} without explicit --external flag")
    return list(req)


def _query_instrument(ds: str, raw_inst) -> str:
    if ds == "enveda_natural_products":
        return "timsTOF"
    if ds == "casmi2022_transfer":
        return "Orbitrap"
    if ds == "casmi2017":
        return "QTOF"
    ic = instrument_class(str(raw_inst) if pd.notna(raw_inst) else "")
    return ic if ic in C.ALLOWED_INSTRUMENTS else "QTOF"


def _gpu_safe_smiles_map(smiles_list: list[str]) -> dict[str, tuple[str | None, int]]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out = {}
    for s in smiles_list:
        gs = normalize_smiles(s)
        if gs is None:
            out[s] = (None, 0)
            continue
        m = Chem.MolFromSmiles(gs)
        if m is None or m.GetNumAtoms() == 0 or m.GetNumAtoms() > 100:
            out[s] = (None, 0)
            continue
        if any((a.GetTotalDegree() - a.GetTotalNumHs()) >= 8 for a in m.GetAtoms()):
            out[s] = (None, 0)
            continue
        out[s] = (gs, int(m.GetNumAtoms()))
    return out


def cmd_prepare_manifest(args: argparse.Namespace) -> None:
    datasets = _resolve_datasets(args.datasets, args.external)
    jobs: set[tuple[str, str, float, str, int]] = set()
    summary = {}
    every = pd.read_parquet(C.ALL_MOLECULES, columns=["source_dataset", "molecule_id", "trained_on"]) if args.unseen_only else None

    for ds in datasets:
        inp = ED.dataset_inputs(ds)
        sp = pd.read_parquet(inp["spectra"])
        sp["norm_adduct"] = sp["adduct"].map(norm_adduct)
        nsp = sp[sp["norm_adduct"].isin(C.NEG_ADDUCT_SET)].copy()
        if every is not None:
            unseen_ids = set(every[(every["source_dataset"] == ds) & (~every["trained_on"].astype(bool))]["molecule_id"])
            nsp = nsp[nsp["molecule_id"].isin(unseen_ids)].copy()

        # Use union of capture shortlist and baseline_0425 ranked shortlist (ensures 100% hit rate with final30B shortlist!)
        cap = pq.read_table(ED.CAPTURES / ds / "candidates.parquet", columns=["molecule_id", "smiles", "shortlisted"]).to_pandas()
        neg_mols = set(nsp["molecule_id"])
        sl = cap[cap["shortlisted"] & cap["molecule_id"].isin(neg_mols)]
        smis_by_mol = sl.groupby("molecule_id")["smiles"].agg(set).to_dict()
        base_dir = ED.resolve_run_dir("baseline_0425", ds)
        if (base_dir / "ranked.parquet").exists():
            br = pq.read_table(base_dir / "ranked.parquet", columns=["molecule_id", "key"]).to_pandas()
            br = br[br["molecule_id"].isin(neg_mols)]
            if len(br):
                cand_df = pq.read_table(
                    Path(inp["candidates"]) / "candidates.parquet",
                    columns=["molecule_id", "key", "smiles"],
                    filters=[("molecule_id", "in", sorted(neg_mols))],
                ).to_pandas()
                merged_br = br.merge(cand_df, on=["molecule_id", "key"], how="inner")
                for mid, g in merged_br.groupby("molecule_id")["smiles"]:
                    smis_by_mol.setdefault(str(mid), set()).update(g.tolist())
        uniq_smis = sorted({s for ss in smis_by_mol.values() for s in ss})
        gmap = _gpu_safe_smiles_map(uniq_smis)

        n_before = len(jobs)
        for _, r in nsp.iterrows():
            mid = str(r["molecule_id"])
            smis = smis_by_mol.get(mid)
            if not smis:
                continue
            ad = str(r["norm_adduct"])
            ic = _query_instrument(ds, r["instrument_type"] if "instrument_type" in nsp.columns else None)
            evs = C.parse_valid_energies(r["collision_energy_ev"]) if "collision_energy_ev" in nsp.columns else []
            use_evs = sorted(set([35.0, *evs])) if evs else [35.0]
            use_insts = sorted({ic, "timsTOF"})
            for s in smis:
                gs, ha = gmap[s]
                if gs is None:
                    continue
                # Universal [M-H]- at 35 eV (both matched inst and timsTOF)
                for ins in use_insts:
                    jobs.add((gs, "[M-H]-", 35.0, ins, ha))
                # Adduct + energy matched (at matched inst)
                for e in use_evs:
                    jobs.add((gs, ad, float(e), ic, ha))
                    if ad != "[M-H]-":
                        jobs.add((gs, "[M-H]-", float(e), ic, ha))
        summary[ds] = {
            "neg_molecules": len(neg_mols),
            "shortlisted_unique_smiles": len(uniq_smis),
            "new_jobs_added": len(jobs) - n_before,
        }
        C.log(f"[{ds}] {summary[ds]}")

    rows = sorted(jobs, key=lambda x: (x[4], x[0], x[3], x[1], x[2]))
    df = pd.DataFrame(rows, columns=["glacier_smiles", "adduct", "energy", "instrument", "heavy_atoms"])
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_p, compression="zstd")
    C.write_json({"datasets": datasets, "total_jobs": len(df), "by_dataset": summary}, out_p.with_suffix(".record.json"))
    C.log(f"Wrote downstream negative manifest: {len(df):,} unique jobs -> {out_p}")


def _load_neg_sim_store(path: Path) -> dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]]:
    t = pq.read_table(path)
    gs = t["glacier_smiles"].to_pylist()
    ad = t["adduct"].to_pylist()
    en = t["energy"].to_numpy(zero_copy_only=False)
    ins = t["instrument"].to_pylist()
    mz_col = t["mz"].combine_chunks()
    it_col = t["intensity"].combine_chunks()
    om = mz_col.offsets.to_numpy()
    vm = mz_col.values.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    oi = it_col.offsets.to_numpy()
    vi = it_col.values.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    out = {}
    for i in range(len(gs)):
        out[(gs[i], ad[i], float(en[i]), ins[i])] = (vm[om[i] : om[i + 1]], vi[oi[i] : oi[i + 1]])
    return out


@contextlib.contextmanager
def _patch_glacier_cosine_for_negative(
    dataset: str,
    neg_store: dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]] | None,
    neg_mode: str,
    neg_inst_mode: str,
):
    """Temporarily replace scorers.glacier_cosine so positive-family queries stay 100% on release glacier_msg.ckpt
    while negative-family queries use `neg_store` (zero shift!). When `neg_store` is None, behaves identically to baseline."""
    orig_fn = scorers.glacier_cosine

    def _hybrid_glacier_cosine(cfg, candidates, spectra_path, molecules, mol, rows, short, simulations, glacier, processes, log, cache=None):
        if neg_store is None:
            return orig_fn(cfg, candidates, spectra_path, molecules, mol, rows, short, simulations, glacier, processes, log, cache=cache)

        from pipeline.isomer_rank.stage import column_of, smiles_of

        t0 = time.time()
        # 1. Read query spectra keeping full metadata (adduct, instrument, energies) AND exact simulated.comparable peaks!
        sp_df = pq.read_table(
            spectra_path,
            columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "instrument_type", "collision_energy_ev"],
            filters=[("molecule_id", "in", list(molecules))] if molecules else None,
        ).to_pandas()
        pos_map = {m: i for i, m in enumerate(molecules)}
        # Per molecule code: list of (is_neg, cut, mz, w, shift, adduct, inst, energies)
        q_by_mol: dict[int, list[tuple]] = {}
        counts = {"rows": len(sp_df), "compared": 0, "compared_pos": 0, "compared_neg": 0}
        for _, r in sp_df.iterrows():
            m = r["molecule_id"]
            if m not in pos_map:
                continue
            ad = norm_adduct(r["adduct"])
            if ad not in simulated.FAMILY:
                continue
            comp = simulated.comparable(r["ms2_mzs"], r["ms2_normalized_intensities"], r["precursor_mz"], ad)
            if comp is None:
                continue
            cut, pmz, pw, shift = comp
            is_neg = simulated.FAMILY[ad] == "N"
            ic = _query_instrument(dataset, r["instrument_type"])
            evs = C.parse_valid_energies(r["collision_energy_ev"])
            q_by_mol.setdefault(pos_map[m], []).append((is_neg, cut, pmz, pw, shift, ad, ic, evs))
            counts["compared"] += 1
            if is_neg:
                counts["compared_neg"] += 1
            else:
                counts["compared_pos"] += 1

        has = np.zeros(len(molecules), bool)
        has[list(q_by_mol)] = True
        sel = short[has[mol[short]]]
        sm = smiles_of(candidates / "candidates.parquet", rows[sel])
        need = sorted(set(sm))

        # 2. Load positive-family simulations from release MH_35eV stores (EXACTLY baseline!)
        adduct, energy, instrument = cfg["adduct"], float(cfg["energy_ev"]), cfg["instrument"]
        stores = [Path(d) for d in (simulations or ())]
        read = ([Path(cache)] if cache is not None else []) + [d for d in stores if cache is None or d.resolve() != Path(cache).resolve()]
        held_pos = simulated.store_lookup(read, set(need), glacier_sha256=cfg["glacier_sha256"], log=log, adduct=adduct, energy=energy, instrument=instrument)
        missing_pos = [x for x in need if x not in held_pos]
        if missing_pos:
            if glacier is None:
                from pipeline.glacier import CHECKPOINT as glacier
            workers = max(1, int(processes) // simulated.THREADS)
            write_cache = simulated.usable_cache(cache, log)
            keys = None
            if write_cache is not None:
                miss = set(missing_pos)
                kk = column_of(candidates / "candidates.parquet", rows[sel], "key")
                keys = {x: k for x, k in zip(sm, kk) if x in miss}
            made_pos, _ = simulated.simulate_missing(
                missing_pos, glacier, cfg["glacier_sha256"], processes=workers, threads=simulated.THREADS,
                log=log, cache=write_cache, keys=keys, of=len(need), adduct=adduct, energy=energy, instrument=instrument,
            )
            sims_pos = {**held_pos, **made_pos}
        else:
            sims_pos = held_pos

        # 3. Map candidate SMILES -> canonical glacier_smiles for negative store lookup
        gs_map = {s: normalize_smiles(s) for s in need}
        empty = (np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64))

        def _get_neg_sim(gs: str | None, ad: str, ic: str, evs: list[float]) -> tuple[np.ndarray, np.ndarray] | None:
            if gs is None:
                return None
            use_inst = "timsTOF" if neg_inst_mode == "timsTOF" else ic
            if neg_mode == "mh_35eV":
                return neg_store.get((gs, "[M-H]-", 35.0, use_inst))
            elif neg_mode == "adduct_35eV":
                v = neg_store.get((gs, ad, 35.0, use_inst))
                return v if v is not None else neg_store.get((gs, "[M-H]-", 35.0, use_inst))
            elif neg_mode == "adduct_energy":
                use_evs = evs if evs else [35.0]
                if len(use_evs) == 1:
                    v = neg_store.get((gs, ad, float(use_evs[0]), use_inst))
                    return v if v is not None else neg_store.get((gs, "[M-H]-", 35.0, use_inst))
                parts = []
                for e in use_evs:
                    v = neg_store.get((gs, ad, float(e), use_inst))
                    if v is not None and len(v[0]):
                        parts.append(v)
                return C.summed_spectra(parts) if parts else neg_store.get((gs, "[M-H]-", 35.0, use_inst))
            raise ValueError(f"unknown neg_mode {neg_mode!r}")

        # 4. Score every shortlisted candidate row (fall back to baseline shift for molecules intentionally omitted by --unseen-only)
        cos = np.empty(len(sel), dtype=np.float64)
        neg_hits = 0
        neg_tot = 0
        for idx_i, (m_code, s_raw) in enumerate(zip(mol[sel].tolist(), sm)):
            pmz_s, pit_s = sims_pos.get(s_raw, empty)
            gs = gs_map[s_raw]
            vals = []
            for is_neg, cut, mmz, mw, shift, ad, ic, evs in q_by_mol[m_code]:
                if not is_neg:
                    vals.append(simulated.cosine(cut, mmz, mw, pmz_s + shift, pit_s))
                else:
                    neg_tot += 1
                    nsim = _get_neg_sim(gs, ad, ic, evs)
                    if nsim is not None:
                        neg_hits += 1
                        vals.append(simulated.cosine(cut, mmz, mw, nsim[0], nsim[1]))
                    else:
                        vals.append(simulated.cosine(cut, mmz, mw, pmz_s + shift, pit_s))
            cos[idx_i] = float(np.mean(vals))

        out = np.full(len(mol), np.nan)
        out[sel] = cos
        info = {
            "adduct": f"{adduct} (pos) + s2_neg {neg_mode}/{neg_inst_mode} (neg)",
            "energy_ev": energy,
            "instrument": instrument,
            "glacier_sha256": cfg["glacier_sha256"],
            "stores": [str(d) for d in stores],
            "cache": None if cache is None else str(cache),
            "glacier": None if not missing_pos else str(glacier),
            "spectra": counts,
            "neg_store_hit_rate": round(neg_hits / max(1, neg_tot), 5),
            "molecules_with_the_term": int(len(np.unique(mol[sel]))),
            "candidates_with_the_term": int(len(sel)),
            "seconds": round(time.time() - t0, 2),
        }
        log(f"  HYBRID GLACIER ({neg_mode}/{neg_inst_mode}): {len(sel):,} cands, pos_spec={counts['compared_pos']}, neg_spec={counts['compared_neg']}, neg_hit={info['neg_store_hit_rate']:.4f} ({info['seconds']}s)")
        return out, info

    scorers.glacier_cosine = _hybrid_glacier_cosine
    try:
        yield
    finally:
        scorers.glacier_cosine = orig_fn


def cmd_run(args: argparse.Namespace) -> None:
    datasets = _resolve_datasets(args.datasets, args.external)
    neg_store = _load_neg_sim_store(Path(args.neg_sims)) if args.neg_sims else None

    for ds in datasets:
        out = C.DOWNSTREAM_DIR / "runs" / args.name / ds
        if (out / "record.json").exists() and not args.overwrite:
            C.log(f"[{ds}] variant {args.name} already exists: {out}")
            continue
        inp = ED.dataset_inputs(ds)
        cos_arg = [ED.resolve_cosine_cache(r, ds) for r in ("sim67", "sim50", "final30B")]
        raw_stores = [Path(d) for d in inp["simulations"]] + [ED.EXTRA_GLACIER_STORE]
        stores = [d for d in dict.fromkeys(raw_stores) if d.is_dir()]
        sim_cache = C.DOWNSTREAM_DIR / "pos_glacier_cache" / "MH_35eV"

        C.log(f"[{ds}] running downstream variant {args.name} (neg_mode={args.neg_mode}, neg_inst={args.neg_inst})...")
        with _patch_glacier_cosine_for_negative(ds, neg_store, args.neg_mode, args.neg_inst):
            stage.run(
                Path(inp["candidates"]),
                Path(inp["spectra"]),
                out,
                reference=None,
                hide=None,
                weights=ED.DEFAULT_SET,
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
                log=lambda s: C.log(f"  [{ds}] {s}"),
            )


def _polarity_map(ds: str) -> dict[str, str]:
    inp = ED.dataset_inputs(ds)
    sp = pd.read_parquet(inp["spectra"], columns=["molecule_id", "adduct"])
    sp["na"] = sp["adduct"].map(norm_adduct)
    out = {}
    for mid, g in sp.groupby("molecule_id"):
        ads = set(g["na"].dropna())
        has_pos = bool(ads & POS_ADDUCTS)
        has_neg = bool(ads & C.NEG_ADDUCT_SET)
        if has_pos and has_neg:
            out[str(mid)] = "both_mode"
        elif has_neg:
            out[str(mid)] = "negative_only"
        elif has_pos:
            out[str(mid)] = "positive_only"
        else:
            out[str(mid)] = "other"
    return out


def cmd_compare(args: argparse.Namespace) -> None:
    datasets = _resolve_datasets(args.datasets, args.external)
    rng = np.random.default_rng(0)
    results = {}
    lines = [
        f"# Downstream Paired MRR@25: `{args.variant}` vs `baseline_0425` (Fixed `0.425` Weights, Positive Queries Held on Release `glacier_msg.ckpt`)",
        "",
    ]

    for ds in datasets:
        base_dir = ED.resolve_run_dir("baseline_0425", ds)
        var_dir = C.DOWNSTREAM_DIR / "runs" / args.variant / ds
        # Reuse ED._per_molecule logic by temporarily pointing ED.RUNS_ROOT
        old_rr = ED.RUNS_ROOT
        ED.RUNS_ROOT = C.DOWNSTREAM_DIR / "runs"
        try:
            df = ED._per_molecule(ds, "baseline_0425", args.variant)
        finally:
            ED.RUNS_ROOT = old_rr

        pmap = _polarity_map(ds)
        df["polarity"] = [pmap.get(str(m), "other") for m in df.index]

        rec_p = var_dir / "record.json"
        hit_rate = None
        if rec_p.is_file():
            try:
                hit_rate = float(json.loads(rec_p.read_text()).get("neg_store_hit_rate"))
            except Exception:
                hit_rate = None
        every_label = (
            f"every molecule (partial unseen-only neg store: {hit_rate:.1%} hit)"
            if (hit_rate is not None and hit_rate < 0.90)
            else "every molecule"
        )

        # Build groups: standard + polarity strata on unseen molecules!
        unseen = df[~df.trained_on]
        groups = {
            every_label: df,
            "the ranker never saw": unseen,
            "unseen: positive-only (sanity = 0.0000)": unseen[unseen.polarity == "positive_only"],
            "unseen: both positive & negative": unseen[unseen.polarity == "both_mode"],
            "unseen: negative-only": unseen[unseen.polarity == "negative_only"],
            "unseen: any negative (both + neg-only)": unseen[unseen.polarity.isin(("both_mode", "negative_only"))],
        }
        stratum = unseen[unseen.reachable & unseen.no_reference_left]
        groups["never seen, no reference spectrum left"] = stratum
        groups["never seen, no reference spectrum left, annotated answer"] = stratum[stratum.pubchem_only == False]  # noqa: E712
        groups["never seen, no ref, annotated, any negative"] = stratum[(stratum.pubchem_only == False) & stratum.polarity.isin(("both_mode", "negative_only"))]  # noqa: E712

        results[ds] = {}
        for gname, gdf in groups.items():
            if len(gdf) == 0:
                continue
            results[ds][gname] = {cond: ED._paired(gdf, cond, rng) for cond in ED.CONDITIONS}

        # Sanity assert: positive-only unseen must be EXACTLY 0.0000 difference!
        pos_only = results[ds].get("unseen: positive-only (sanity = 0.0000)")
        if pos_only and abs(pos_only["nolib"]["difference"]) > 1e-9:
            raise AssertionError(f"SANITY FAILURE on {ds}: positive-only changed by {pos_only['nolib']['difference']}!")

    for cond, title in (("nolib", "Library off (`nolib`)"), ("twins", "Twins hidden (`twins`)"), ("noref", "All references hidden (`noref`)")):
        lines += [
            f"## {title}",
            "",
            "| Dataset | Group | n | Baseline | Variant | Diff | 95% CI | Better | Worse | #1 Base | #1 Var |",
            "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|",
        ]
        for ds in datasets:
            for gname, cdict in results[ds].items():
                r = cdict[cond]
                if r.get("molecules", 0) == 0:
                    continue
                lines.append(
                    f"| {ED.NAMES.get(ds, ds)} | {gname} | {r['molecules']:,} | {r['base']:.4f} | {r['variant']:.4f} | "
                    f"{r['difference']:+.4f} | [{r['interval'][0]:+.4f}, {r['interval'][1]:+.4f}] | "
                    f"{r['better']} | {r['worse']} | {r['first_place_base']} | {r['first_place_variant']} |"
                )
        lines.append("")

    md = "\n".join(lines)
    if args.out_json:
        C.write_json({"variant": args.variant, "datasets": datasets, "results": results}, Path(args.out_json))
    if args.out_md:
        p = Path(args.out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md)
    print(md)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("prepare-manifest")
    pm.add_argument("--datasets", nargs="*", default=[])
    pm.add_argument("--external", action="store_true")
    pm.add_argument("--unseen-only", action="store_true")
    pm.add_argument("--out", required=True)

    pr = sub.add_parser("run")
    pr.add_argument("--name", required=True)
    pr.add_argument("--neg-sims", default=None)
    pr.add_argument("--neg-mode", choices=("mh_35eV", "adduct_35eV", "adduct_energy"), default="mh_35eV")
    pr.add_argument("--neg-inst", choices=("auto", "timsTOF"), default="auto")
    pr.add_argument("--datasets", nargs="*", default=[])
    pr.add_argument("--external", action="store_true")
    pr.add_argument("--processes", type=int, default=12)
    pr.add_argument("--overwrite", action="store_true")

    pc = sub.add_parser("compare")
    pc.add_argument("--variant", required=True)
    pc.add_argument("--datasets", nargs="*", default=[])
    pc.add_argument("--external", action="store_true")
    pc.add_argument("--out-json", default=None)
    pc.add_argument("--out-md", default=None)

    args = ap.parse_args()
    {"prepare-manifest": cmd_prepare_manifest, "run": cmd_run, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
