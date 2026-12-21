"""Downstream dev (folds 0-4) and locked 1-shot external CASMI evaluation harness for GLACIER v2.

Evaluates Positive v2 (`s3_arm3_v2`, both `pos_mode=mh` and `pos_mode=adduct_energy`) + Negative v2
(`s2_neg_v2` / `s3_neg_v2`, `adduct_energy`) under fixed shipped weights (`c = 17.767`) with molecule-by-molecule
paired MRR@25 (10,000-draw 95% bootstrap CIs), stratified by:
  - Dataset & condition (`nolib`, plus `twins` and `noref` when reference promotion captures are present)
  - Query polarity (`pos_only`, `neg_only`, `both`, `all_unseen`)
  - Chemical class (`Steroids/Terpenoids`, `Lipids`, `Flavonoids`, `Glycosides`, `CHO_only`)
  - Molecular weight (`MW < 300`, `300 <= MW < 500`, `MW >= 500 Da`)
  - CASMI 2022 transfer board-proxy slice ("never seen, no reference spectrum left, annotated answer") when `--external`.

Note: `simulate` imports ONLY stdlib + numpy/pandas/pyarrow/torch + `v2_common` + `pipeline.glacier` so it runs
cleanly inside the standalone Colab code tarball (`colab_v2.build_v2_code_tarball()`).

Subcommands:
  prepare-manifest  Extract deduplicated shortlisted `(smiles, glacier_smiles, adduct, energy, instrument, heavy_atoms)` jobs.
  simulate          Strict FP32 non-TF32 GPU/CPU simulation + optional 200-mol GPU-vs-CPU parity verification.
  export-store      Convert simulated parquet into `simulated.py` store shards (`part-*.parquet`) keyed by raw candidate SMILES.
  run               Run exact `pipeline/isomer_rank/stage.py` with routed GLACIER v2 checkpoints/stores.
  compare           Paired MRR@25 comparison with 10,000-draw 95% CIs across all strata & conditions.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2_common as V2  # noqa: E402
from pipeline.glacier import merge_rows, strongest  # noqa: E402
from pipeline.glacier.timstof import (  # noqa: E402
    features_of,
    load_checkpoint,
    prepare,
    simulable_smiles,
    to_device,
)

DEFAULT_WEIGHT_SET = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
BOOT_DRAWS = 10000
CUT = 25
CONDITIONS = ("nolib", "twins", "noref")


def _import_eval_downstream():
    scripts_dir = str(ROOT / "pipeline" / "results" / "timstof_downstream" / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import eval_downstream as ED

    return ED


def _matched_cosine_unit(
    a_mz: np.ndarray,
    a_w: np.ndarray,
    b_mz: np.ndarray,
    b_w: np.ndarray,
    tol_da: float = 0.01,
    tol_ppm: float = 15.0,
) -> float:
    """Exact greedy 1-to-1 matched-peak cosine between two unit-norm peak lists (standalone, zero extra imports)."""
    if len(a_mz) == 0 or len(b_mz) == 0:
        return 0.0
    tol = np.maximum(tol_da, tol_ppm * 1e-6 * a_mz)
    lo = np.searchsorted(b_mz, a_mz - tol, side="left")
    hi = np.searchsorted(b_mz, a_mz + tol, side="right")
    cnt = hi - lo
    if int(cnt.sum()) == 0:
        return 0.0
    ii = np.repeat(np.arange(len(a_mz)), cnt)
    jj = np.concatenate([np.arange(x, y) for x, y in zip(lo, hi) if y > x])
    prod = a_w[ii] * b_w[jj]
    order = np.lexsort((jj, ii, -prod))
    used_i = np.zeros(len(a_mz), dtype=bool)
    used_j = np.zeros(len(b_mz), dtype=bool)
    s = 0.0
    for k in order:
        ik, jk = int(ii[k]), int(jj[k])
        if not used_i[ik] and not used_j[jk]:
            used_i[ik] = True
            used_j[jk] = True
            s += float(prod[k])
    return float(s)


def _resolve_datasets(req: list[str] | None, external: bool) -> list[str]:
    if not req:
        return list(V2.EXTERNAL_DATASETS if external else V2.DEV_DATASETS)
    for ds in req:
        if ds in V2.EXTERNAL_DATASETS and not external:
            raise SystemExit(f"refusing to read external dataset {ds!r} without explicit --external flag")
    return list(req)


def _query_instrument(ds: str, raw_inst) -> str:
    from clean.instruments import instrument_class

    if ds in ("enveda_natural_products", "timsbench_plant_standards", "gnps_timstof_stress"):
        return "timsTOF"
    if ds == "casmi2022_transfer":
        return "Orbitrap"
    if ds == "casmi2017":
        return "QTOF"
    ic = instrument_class(str(raw_inst) if pd.notna(raw_inst) else "")
    return ic if ic in V2.ALLOWED_INSTRUMENTS else "QTOF"


def build_manifest_from_tables(
    sources: list[tuple[str, Path, Path]],
    polarity: str,
    unseen_by_dataset: dict[str, set[str]] | None = None,
    null_energy: str = "merge204060",
    merge_mode: str = "bpi",
    include_mh35: bool = True,
    extra_smis_by_dataset: dict[str, dict[str, set[str]]] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Extract deduplicated `(smiles, glacier_smiles, adduct, energy, instrument, heavy_atoms)` simulation jobs.

    Uses `simulated.resolve_energy_plan` on `simulated.ENERGY_GRID` (`20, 35, 40, 60, 80 eV`) and preserves BOTH
    raw candidate `smiles` (for 100% cache hit in `simulated.store_lookup`) and canonical `glacier_smiles`.
    """
    from clean.adducts import norm_adduct
    from pipeline.isomer_rank import simulated
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    adduct_filter = V2.POS_ADDUCT_SET if polarity == "positive" else V2.NEG_ADDUCT_SET
    base_ad = "[M+H]+" if polarity == "positive" else "[M-H]-"
    null_policies = ("35ev", "merge204060") if null_energy == "both" else (null_energy,)

    jobs: set[tuple[str, str, str, float, str, int]] = set()
    summary: dict[str, dict] = {}

    for ds, spectra_path, candidates_path in sources:
        sp = pd.read_parquet(spectra_path)
        sp["norm_adduct"] = sp["adduct"].map(norm_adduct)
        sub_sp = sp[sp["norm_adduct"].isin(adduct_filter)].copy()
        if unseen_by_dataset is not None and ds in unseen_by_dataset:
            sub_sp = sub_sp[sub_sp["molecule_id"].astype(str).isin(unseen_by_dataset[ds])].copy()

        mids = set(sub_sp["molecule_id"].astype(str))
        cap_cols = ["molecule_id", "smiles"]
        cap_schema = pq.read_schema(candidates_path).names
        has_shortlisted = "shortlisted" in cap_schema
        if has_shortlisted:
            cap_cols.append("shortlisted")
        cap = pq.read_table(candidates_path, columns=cap_cols).to_pandas()
        mask = cap["molecule_id"].astype(str).isin(mids)
        if has_shortlisted:
            mask = mask & cap["shortlisted"].astype(bool)
        sl = cap[mask]
        smis_by_mol = sl.groupby(sl["molecule_id"].astype(str))["smiles"].agg(set).to_dict()
        if extra_smis_by_dataset and ds in extra_smis_by_dataset:
            for mid, ss in extra_smis_by_dataset[ds].items():
                if mid in mids:
                    smis_by_mol.setdefault(mid, set()).update(ss)
        uniq_smis = sorted({str(s) for ss in smis_by_mol.values() for s in ss if pd.notna(s) and str(s)})

        gmap: dict[str, tuple[str | None, int]] = {}
        for s in uniq_smis:
            gs = simulable_smiles(s)
            if gs is None:
                gmap[s] = (None, 0)
            else:
                m = Chem.MolFromSmiles(gs)
                gmap[s] = (gs, int(m.GetNumAtoms())) if m is not None else (None, 0)

        n_before = len(jobs)
        for _, r in sub_sp.iterrows():
            mid = str(r["molecule_id"])
            smis = smis_by_mol.get(mid)
            if not smis:
                continue
            ad = str(r["norm_adduct"])
            ic = _query_instrument(ds, r["instrument_type"] if "instrument_type" in sub_sp.columns else None)
            ce_val = r["collision_energy_ev"] if "collision_energy_ev" in sub_sp.columns else None
            use_evs: set[float] = set()
            for npol in null_policies:
                for grid_e, _w in simulated.resolve_energy_plan(
                    ce_val, grid=simulated.ENERGY_GRID, null_policy=npol, merge_mode=merge_mode
                ):
                    use_evs.add(float(grid_e))
            for raw_s in smis:
                gs, ha = gmap.get(str(raw_s), (None, 0))
                if gs is None:
                    continue
                if include_mh35:
                    jobs.add((str(raw_s), gs, base_ad, 35.0, ic, ha))
                for e in use_evs:
                    jobs.add((str(raw_s), gs, ad, float(e), ic, ha))
        summary[ds] = {"molecules": len(mids), "unique_raw_smiles": len(uniq_smis), "new_jobs": len(jobs) - n_before}
        V2.log(f"[{ds}] {summary[ds]}")

    rows = sorted(jobs, key=lambda x: (x[5], x[1], x[0], x[4], x[2], x[3]))
    out_df = pd.DataFrame(rows, columns=["smiles", "glacier_smiles", "adduct", "energy", "instrument", "heavy_atoms"])
    return out_df, summary


def cmd_prepare_manifest(args: argparse.Namespace) -> None:
    extra_smis_by_ds: dict[str, dict[str, set[str]]] | None = None
    if args.spectra and args.candidates:
        ds_name = (args.datasets[0] if args.datasets else "custom")
        sources = [(ds_name, Path(args.spectra), Path(args.candidates))]
        unseen_by_ds = None
        datasets = [ds_name]
    else:
        ED = _import_eval_downstream()
        datasets = _resolve_datasets(args.datasets, args.external)
        sources = [
            (ds, Path(ED.dataset_inputs(ds)["spectra"]), Path(ED.CAPTURES / ds / "candidates.parquet"))
            for ds in datasets
        ]
        unseen_by_ds = None
        if args.unseen_only:
            every = pd.read_parquet(V2.ALL_MOLECULES, columns=["source_dataset", "molecule_id", "trained_on"])
            unseen_by_ds = {
                ds: set(every[(every["source_dataset"] == ds) & (~every["trained_on"].astype(bool))]["molecule_id"].astype(str))
                for ds in datasets
            }
        # Union baseline_0425 (final30B) ranked shortlist SMILES so routed stage.run hits 100% cache!
        extra_smis_by_ds = {}
        for ds in datasets:
            bdir = ED.resolve_run_dir("baseline_0425", ds)
            if not (bdir / "ranked.parquet").exists():
                continue
            inp = ED.dataset_inputs(ds)
            br = pq.read_table(bdir / "ranked.parquet", columns=["molecule_id", "key"]).to_pandas()
            br["molecule_id"] = br["molecule_id"].astype(str)
            if unseen_by_ds is not None:
                br = br[br["molecule_id"].isin(unseen_by_ds[ds])]
            if len(br):
                want_mids = sorted(br["molecule_id"].unique().tolist())
                cand_df = pq.read_table(
                    Path(inp["candidates"]) / "candidates.parquet",
                    columns=["molecule_id", "key", "smiles"],
                    filters=[("molecule_id", "in", want_mids)],
                ).to_pandas()
                cand_df["molecule_id"] = cand_df["molecule_id"].astype(str)
                merged_br = br.merge(cand_df, on=["molecule_id", "key"], how="inner")
                extra_smis_by_ds[ds] = merged_br.groupby("molecule_id")["smiles"].agg(set).to_dict()

    out_df, summary = build_manifest_from_tables(
        sources,
        polarity=args.polarity,
        unseen_by_dataset=unseen_by_ds,
        null_energy=args.null_energy,
        merge_mode=args.merge_mode,
        include_mh35=not args.no_mh35,
        extra_smis_by_dataset=extra_smis_by_ds,
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), out_p, compression="zstd")
    n_unique_sim = int(len(out_df.drop_duplicates(subset=["glacier_smiles", "adduct", "energy", "instrument"]))) if len(out_df) else 0
    V2.write_json(
        {
            "polarity": args.polarity,
            "datasets": datasets,
            "null_energy": args.null_energy,
            "merge_mode": args.merge_mode,
            "total_rows": int(len(out_df)),
            "unique_glacier_jobs": n_unique_sim,
            "by_dataset": summary,
        },
        out_p.with_suffix(".record.json"),
    )
    V2.log(f"Wrote {args.polarity} manifest: {len(out_df):,} raw rows ({n_unique_sim:,} unique GLACIER jobs) -> {out_p}")


class _ManifestDataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, base_batch: int, inten_instruments: tuple[str, ...]):
        self.smiles = df["glacier_smiles"].astype(str).to_numpy()
        self.adducts = df["adduct"].astype(str).to_numpy()
        self.energies = df["energy"].to_numpy(dtype=np.float64)
        self.instruments = df["instrument"].astype(str).to_numpy()
        self.heavy = df["heavy_atoms"].to_numpy(dtype=np.int32)
        self.inten_instruments = tuple(inten_instruments)
        self.batches: list[np.ndarray] = []
        n = len(df)
        i = 0
        while i < n:
            ha = int(self.heavy[i])
            bs = base_batch if ha <= 60 else max(4, base_batch // 2) if ha <= 75 else max(2, base_batch // 4)
            j = min(n, i + bs)
            self.batches.append(np.arange(i, j, dtype=np.int64))
            i = j
        self._cache: collections.OrderedDict[str, dict] | None = None

    def _feat(self, s: str) -> dict:
        if self._cache is None:
            if torch.utils.data.get_worker_info() is not None:
                torch.set_num_threads(1)
            self._cache = collections.OrderedDict()
        if s in self._cache:
            self._cache.move_to_end(s)
            return self._cache[s]
        f = features_of(s, compact_edge_input=True)
        self._cache[s] = f
        if len(self._cache) > 256:
            self._cache.popitem(last=False)
        return f

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, idx: int):
        rows = self.batches[idx]
        feats = [self._feat(str(self.smiles[r])) for r in rows]
        ad = [str(self.adducts[r]) for r in rows]
        en = [float(self.energies[r]) for r in rows]
        inst = [str(self.instruments[r]) for r in rows]
        batch = prepare(feats, en, ad, inst, self.inten_instruments)
        return {"rows": rows, "batch": batch}


@torch.no_grad()
def cmd_simulate(args: argparse.Namespace) -> None:
    """Strict FP32 non-TF32 batched simulator + optional GPU-vs-CPU parity verification.

    Deduplicates neural-net inference on `(glacier_smiles, adduct, energy, instrument)` and maps simulated spectra
    back onto every raw candidate `smiles` row in the manifest so `export-store` populates 100% of raw SMILES keys.
    """
    t0 = time.time()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(args.manifest)
    if "smiles" not in manifest.columns:
        manifest = manifest.copy()
        manifest["smiles"] = manifest["glacier_smiles"]

    raw_valid = manifest[manifest["glacier_smiles"].notna()].drop_duplicates(
        subset=["smiles", "adduct", "energy", "instrument"]
    ).reset_index(drop=True)
    uniq = raw_valid.drop_duplicates(
        subset=["glacier_smiles", "adduct", "energy", "instrument"]
    ).sort_values(["heavy_atoms", "glacier_smiles", "adduct", "instrument", "energy"], kind="mergesort").reset_index(drop=True)

    with V2.tf32_disabled(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
        net = load_checkpoint(args.ckpt, threads=args.threads if args.device == "cpu" else None, device=args.device)
        ds = _ManifestDataset(uniq, args.batch, net.inten_instruments)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=None, shuffle=False, num_workers=args.workers,
            prefetch_factor=2 if args.workers else None, pin_memory=(args.device.startswith("cuda") and torch.cuda.is_available()),
        )
        n = len(uniq)
        mz_out: list[np.ndarray | None] = [None] * n
        it_out: list[np.ndarray | None] = [None] * n
        upper, nbins = float(net.upper_limit), int(net.num_bins)
        per = net.shifts * net.output_size

        done = 0
        for item in loader:
            rows = item["rows"]
            batch = to_device(item["batch"], args.device)
            prop = net.proposals(batch)
            m_t, i_t, _, counts_t = net.spectrum_rows(batch, prop=prop)
            m_np = m_t.detach().cpu().numpy().astype(np.float64)
            i_np = i_t.detach().cpu().numpy().astype(np.float64)
            c_np = counts_t.detach().cpu().numpy()
            for j, r in enumerate(rows):
                k = int(c_np[j]) * per
                mz, it = merge_rows(m_np[j, :k], i_np[j, :k], upper, nbins)
                mz, it = strongest(mz, it)
                mz_out[int(r)] = mz.astype(np.float32)
                it_out[int(r)] = it.astype(np.float32)
            done += len(rows)
            if done % 10000 < len(rows) or done == n:
                V2.log(f"  simulated {done:,}/{n:,} unique jobs ({time.time() - t0:.1f}s)")

        parity_report = None
        if args.parity_n > 0 and args.device.startswith("cuda") and torch.cuda.is_available() and n > 0:
            rng = np.random.default_rng(0)
            p_idx = np.sort(rng.choice(n, size=min(int(args.parity_n), n), replace=False))
            cpu_net = load_checkpoint(args.ckpt, threads=min(8, max(1, args.threads)), device="cpu")
            max_cos_diff = 0.0
            for r in p_idx:
                r = int(r)
                f = features_of(str(uniq["glacier_smiles"].iat[r]), compact_edge_input=True)
                b_cpu = prepare(
                    [f], [float(uniq["energy"].iat[r])], [str(uniq["adduct"].iat[r])],
                    [str(uniq["instrument"].iat[r])], cpu_net.inten_instruments,
                )
                prop_c = cpu_net.proposals(b_cpu)
                mc, ic, _, cc = cpu_net.spectrum_rows(b_cpu, prop=prop_c)
                k = int(cc[0].item()) * per
                cmz, cit = merge_rows(mc[0, :k].numpy().astype(np.float64), ic[0, :k].numpy().astype(np.float64), upper, nbins)
                cmz, cit = strongest(cmz, cit)
                gmz = mz_out[r].astype(np.float64)
                git = it_out[r].astype(np.float64)
                if len(cmz) == 0 and len(gmz) == 0:
                    continue
                cw = np.sqrt(np.clip(cit, 0.0, None))
                cw = cw / max(float(np.linalg.norm(cw)), 1e-12)
                gw = np.sqrt(np.clip(git, 0.0, None))
                gw = gw / max(float(np.linalg.norm(gw)), 1e-12)
                self_cos = _matched_cosine_unit(cmz, cw, gmz, gw)
                max_cos_diff = max(max_cos_diff, abs(1.0 - self_cos))
            parity_report = {"n_checked": int(len(p_idx)), "max_cosine_diff_gpu_vs_cpu": round(max_cos_diff, 7)}
            V2.log(f"GPU-CPU non-TF32 parity check: {parity_report}")

    # Map unique GLACIER simulations back to every raw candidate SMILES row
    key_to_idx = {
        (str(gs), str(ad), float(en), str(ins)): idx
        for idx, (gs, ad, en, ins) in enumerate(
            zip(uniq["glacier_smiles"], uniq["adduct"], uniq["energy"], uniq["instrument"])
        )
    }
    empty_f32 = np.zeros(0, dtype=np.float32)
    row_mz = []
    row_it = []
    for gs, ad, en, ins in zip(raw_valid["glacier_smiles"], raw_valid["adduct"], raw_valid["energy"], raw_valid["instrument"]):
        idx = key_to_idx[(str(gs), str(ad), float(en), str(ins))]
        row_mz.append(mz_out[idx] if mz_out[idx] is not None else empty_f32)
        row_it.append(it_out[idx] if it_out[idx] is not None else empty_f32)

    tbl = pa.table({
        "smiles": pa.array(raw_valid["smiles"].astype(str).tolist(), pa.string()),
        "glacier_smiles": pa.array(raw_valid["glacier_smiles"].astype(str).tolist(), pa.string()),
        "adduct": pa.array(raw_valid["adduct"].astype(str).tolist(), pa.string()),
        "energy": pa.array(raw_valid["energy"].to_numpy(dtype=np.float64), pa.float64()),
        "instrument": pa.array(raw_valid["instrument"].astype(str).tolist(), pa.string()),
        "mz": pa.array(row_mz, pa.list_(pa.float32())),
        "intensity": pa.array(row_it, pa.list_(pa.float32())),
    })
    tmp = out_p.with_suffix(".parquet.tmp")
    pq.write_table(tbl, tmp, compression="zstd")
    tmp.rename(out_p)
    rec = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": str(args.ckpt),
        "checkpoint_sha256": V2.sha256_file(args.ckpt),
        "rows": int(len(tbl)),
        "unique_glacier_jobs": int(n),
        "parity": parity_report,
        "seconds": round(time.time() - t0, 2),
    }
    V2.write_json(rec, out_p.with_suffix(".record.json"))
    V2.log(f"Wrote {len(tbl):,} simulations ({n:,} unique) -> {out_p} ({out_p.stat().st_size / 1e6:.1f} MB) in {rec['seconds']}s")


def cmd_export_store(args: argparse.Namespace) -> None:
    """Convert a GPU-simulated parquet into `simulated.py` store shards (`part-*.parquet`) keyed by raw candidate SMILES."""
    from pipeline.isomer_rank import simulated

    sim_df = pd.read_parquet(args.sims)
    if "smiles" not in sim_df.columns:
        sim_df = sim_df.copy()
        sim_df["smiles"] = sim_df["glacier_smiles"]
    sha = V2.sha256_file(args.ckpt)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    written_groups = 0
    written_rows = 0
    for (ad, en, ins), g in sim_df.groupby(["adduct", "energy", "instrument"]):
        # Exact 6-tuple contract expected by simulated.append_to_store:
        # (smiles, glacier_smiles, mz, intensity, peaks_merged, error)
        rows = [
            (
                str(raw_s),
                str(gs),
                np.asarray(m, dtype=np.float64),
                np.asarray(i, dtype=np.float64),
                int(len(m)),
                "",
            )
            for raw_s, gs, m, i in zip(g["smiles"], g["glacier_smiles"], g["mz"], g["intensity"])
        ]
        part = simulated.append_to_store(
            out_root,
            rows,
            glacier_sha256=sha,
            adduct=str(ad),
            energy=float(en),
            instrument=str(ins),
        )
        if part is not None:
            written_groups += 1
            written_rows += len(rows)
    V2.log(f"Exported {written_rows:,} simulations across {written_groups} (adduct, energy, inst) shards -> {out_root}")


def cmd_run(args: argparse.Namespace) -> None:
    """Run exact `pipeline/isomer_rank/stage.py` with routed GLACIER v2 checkpoints/stores on dev or external datasets."""
    from pipeline.isomer_rank import stage

    ED = _import_eval_downstream()
    datasets = _resolve_datasets(args.datasets, args.external)
    for ds in datasets:
        out = Path(args.out_root) / args.name / ds if args.out_root else (V2.DOWNSTREAM_DIR / "runs" / args.name / ds)
        if (out / "record.json").exists() and not args.overwrite:
            V2.log(f"[{ds}] variant {args.name} already exists: {out}")
            continue
        inp = ED.dataset_inputs(ds)
        cos_arg = [ED.resolve_cosine_cache(r, ds) for r in ("sim67", "sim50", "final30B")]
        pos_ckpt = Path(args.pos_ckpt).resolve() if args.pos_ckpt else None
        neg_ckpt = Path(args.neg_ckpt).resolve() if args.neg_ckpt else None
        pos_stores = [Path(s).resolve() for s in args.simulations] if args.simulations else None
        neg_stores = [Path(s).resolve() for s in args.neg_simulations] if args.neg_simulations else None

        use_pos_routed = (pos_ckpt is not None) or bool(pos_stores) or (args.glacier_pos_mode != "mh")
        use_neg_routed = (neg_ckpt is not None) or bool(neg_stores)

        pos_inst = _query_instrument(ds, None) if args.glacier_pos_instrument == "auto" else args.glacier_pos_instrument
        if not use_pos_routed:
            pos_inst = "timsTOF"
        pos_cache = (
            Path(args.pos_cache).resolve()
            if args.pos_cache
            else (V2.DOWNSTREAM_DIR / "cache" / args.name / ds / "pos" if use_pos_routed else None)
        )
        if pos_cache is not None:
            pos_cache.mkdir(parents=True, exist_ok=True)

        neg_mode = args.glacier_neg_mode if use_neg_routed else "mh35"
        neg_inst = args.glacier_neg_instrument if use_neg_routed else "timsTOF"
        neg_cache = (
            Path(args.neg_cache).resolve()
            if args.neg_cache
            else (V2.DOWNSTREAM_DIR / "cache" / args.name / ds / "neg" if use_neg_routed else None)
        )
        if neg_cache is not None:
            neg_cache.mkdir(parents=True, exist_ok=True)

        V2.log(
            f"[{ds}] running {args.name}: pos_mode={args.glacier_pos_mode}, pos_inst={pos_inst}, "
            f"neg_mode={neg_mode}, neg_inst={neg_inst}, energy_match={args.glacier_energy_match}, "
            f"metric={args.glacier_metric}, pos_ckpt={pos_ckpt}, neg_ckpt={neg_ckpt}"
        )
        stage.run(
            Path(inp["candidates"]),
            Path(inp["spectra"]),
            out,
            reference=None,
            hide=None,
            weights=args.weights,
            cosines=cos_arg,
            threads=args.processes,
            processes=args.processes,
            analogue_reference=Path(inp["analogue_reference"]),
            analogue_hide=Path(inp["analogue_hide"]),
            structures=Path(inp["structures"]) if inp.get("structures") else None,
            simulations=None,
            glacier=None,
            simulation_cache=False,
            obtainable=Path(inp["obtainable"]),
            glacier_pos_checkpoint=pos_ckpt,
            glacier_pos_simulations=pos_stores,
            glacier_pos_instrument=pos_inst,
            glacier_pos_cache=pos_cache,
            glacier_pos_mode=args.glacier_pos_mode,
            glacier_neg_checkpoint=neg_ckpt,
            glacier_neg_simulations=neg_stores,
            glacier_neg_instrument=neg_inst,
            glacier_neg_cache=neg_cache,
            glacier_neg_mode=neg_mode,
            glacier_energy_match=bool(args.glacier_energy_match),
            glacier_null_energy=args.glacier_null_energy,
            glacier_merge_mode=args.glacier_merge_mode,
            glacier_metric=args.glacier_metric,
            glacier_metric_scope=args.glacier_metric_scope,
            glacier_entropy_weight=float(args.glacier_entropy_weight),
            allow_custom_glacier=False,
            allow_custom_ranker=False,
            log=lambda s: V2.log(f"  [{ds}] {s}"),
        )


def _boot_paired(a: np.ndarray, b: np.ndarray, draws: int = BOOT_DRAWS, seed: int = 0) -> dict:
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    if n == 0:
        return {"n": 0, "base": None, "cand": None, "diff": None, "ci95": [None, None], "up": 0, "down": 0}
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": int(n),
        "base": round(float(a.mean()), 5),
        "cand": round(float(b.mean()), 5),
        "diff": round(float(d.mean()), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "up": int((d > 0).sum()),
        "down": int((d < 0).sum()),
    }


def _ranked_keys(run_dir: Path, promoted_only: bool = False) -> dict[str, list[str]]:
    cols = ["molecule_id", "rank", "key"]
    schema = pq.read_schema(run_dir / "ranked.parquet").names
    if promoted_only and "promoted" in schema:
        cols.append("promoted")
    r = pq.read_table(run_dir / "ranked.parquet", columns=cols).to_pandas()
    if promoted_only and "promoted" in r.columns:
        r = r[r["promoted"].astype(bool)]
    return {str(mid): g["key"].astype(str).tolist() for mid, g in r.sort_values(["molecule_id", "rank"]).groupby("molecule_id", sort=False)}


def _rr_for_order(order_map: dict[str, list[str]], ans_keys: dict[str, set[str]], promoted_first: dict[str, list[str]] | None = None) -> dict[str, float]:
    out: dict[str, float] = {}
    for mid, keys in order_map.items():
        first = promoted_first.get(mid, []) if promoted_first is not None else []
        seen = set(first)
        merged_keys = first + [k for k in keys if k not in seen]
        ak = ans_keys.get(mid, set())
        val = 0.0
        for rk, k in enumerate(merged_keys[:CUT], start=1):
            if k in ak:
                val = 1.0 / rk
                break
        out[mid] = val
    return out


def compare_dataset_runs(
    ds: str,
    base_dir: Path,
    cand_dir: Path,
    answers_df: pd.DataFrame,
    population_df: pd.DataFrame,
    spectra_df: pd.DataFrame,
    unseen_only: bool = True,
    promoted_by_cond: dict[str, dict[str, list[str]]] | None = None,
    boot_draws: int = BOOT_DRAWS,
) -> dict:
    """Compute molecule-by-molecule paired MRR@25 stratified by condition, polarity, chemical class, MW, and board proxy."""
    from clean.adducts import norm_adduct

    sp = spectra_df[["molecule_id", "adduct"]].copy()
    sp["norm_adduct"] = sp["adduct"].map(norm_adduct)
    has_pos = set(sp.loc[sp["norm_adduct"].isin(V2.POS_ADDUCT_SET), "molecule_id"].astype(str))
    has_neg = set(sp.loc[sp["norm_adduct"].isin(V2.NEG_ADDUCT_SET), "molecule_id"].astype(str))

    pop = population_df.copy()
    if "in_primary_denominator" in pop.columns:
        pop = pop[pop["in_primary_denominator"].astype(bool)]
    pop["case_id"] = pop["case_id"].astype(str)
    pop = pop.set_index("case_id")

    if {"in_cleaned_reference", "in_legacy_tier1", "in_legacy_tier2"} <= set(pop.columns):
        trained_map = (
            pop["in_cleaned_reference"].astype(bool)
            & ~pop["in_legacy_tier1"].astype(bool)
            & ~pop["in_legacy_tier2"].astype(bool)
        ).to_dict()
    elif "trained_on" in pop.columns:
        trained_map = pop["trained_on"].astype(bool).to_dict()
    else:
        trained_map = {cid: False for cid in pop.index}

    if "structure_availability" in pop.columns:
        reachable_map = pop["structure_availability"].eq("independently_available").to_dict()
    elif "reachable" in pop.columns:
        reachable_map = pop["reachable"].astype(bool).to_dict()
    else:
        reachable_map = {cid: True for cid in pop.index}

    if "n_target_references_surviving" in pop.columns:
        noref_map = (pop["n_target_references_surviving"].fillna(0) == 0).to_dict()
    else:
        noref_map = {cid: True for cid in pop.index}

    if "pubchem_only" in pop.columns:
        pubchem_only_map = pop["pubchem_only"].fillna(False).astype(bool).to_dict()
    else:
        pubchem_only_map = {cid: False for cid in pop.index}

    ans_keys: dict[str, set[str]] = {}
    ans_smi: dict[str, str] = {}
    smi_col = "answer_smiles" if "answer_smiles" in answers_df.columns else ("smiles" if "smiles" in answers_df.columns else None)
    for row in answers_df.itertuples(index=False):
        cid = str(row.case_id)
        if pd.notna(row.metric_key):
            ans_keys.setdefault(cid, set()).add(str(row.metric_key))
        if cid not in ans_smi and smi_col is not None:
            sv = getattr(row, smi_col, None)
            if isinstance(sv, str) and sv:
                ans_smi[cid] = sv

    base_order = _ranked_keys(base_dir)
    cand_order = _ranked_keys(cand_dir)
    avail_conds = ["nolib"] + [c for c in ("twins", "noref") if promoted_by_cond and c in promoted_by_cond]

    # Denominator: primary population molecules present in both runs (or all common ranked molecules if pop is a subset)
    common_all = sorted((set(base_order) & set(cand_order)) & set(pop.index) if len(pop) else (set(base_order) & set(cand_order)))
    common_ids = [m for m in common_all if not trained_map.get(m, False)] if unseen_only else common_all

    # Classify structures once
    meta_rows = []
    for mid in common_ids:
        cls = V2.classify_structure(ans_smi.get(mid, ""))
        ip, ineg = mid in has_pos, mid in has_neg
        pol = "both" if (ip and ineg) else ("pos_only" if ip else ("neg_only" if ineg else "other"))
        meta_rows.append({
            "molecule_id": mid,
            "polarity": pol,
            "trained_on": bool(trained_map.get(mid, False)),
            "reachable": bool(reachable_map.get(mid, False)),
            "no_reference_left": bool(noref_map.get(mid, False)),
            "pubchem_only": bool(pubchem_only_map.get(mid, False)),
            "steroid_terpene": cls["is_steroid_terpene"],
            "lipid": cls["is_lipid"],
            "flavonoid": cls["is_flavonoid"],
            "glycoside": cls["is_glycoside"],
            "cho_only": cls["cho_only"],
            "high_mw": cls["is_high_mw"],
            "exact_mw": cls["exact_mw"],
        })
    meta_df = pd.DataFrame(meta_rows)

    def _summarize_condition(cond: str) -> dict:
        prom = None if cond == "nolib" else promoted_by_cond[cond]
        m_base = _rr_for_order(base_order, ans_keys, prom)
        m_cand = _rr_for_order(cand_order, ans_keys, prom)
        dfm = meta_df.copy()
        dfm["base"] = [m_base[m] for m in dfm["molecule_id"]] if len(dfm) else np.zeros(0, dtype=np.float64)
        dfm["cand"] = [m_cand[m] for m in dfm["molecule_id"]] if len(dfm) else np.zeros(0, dtype=np.float64)
        out = {
            "all": _boot_paired(dfm["base"].to_numpy(), dfm["cand"].to_numpy(), draws=boot_draws),
            "by_polarity": {
                pol: _boot_paired(g["base"].to_numpy(), g["cand"].to_numpy(), draws=boot_draws)
                for pol, g in dfm.groupby("polarity")
            } if len(dfm) else {},
            "by_class": {
                k: _boot_paired(dfm.loc[dfm[k], "base"].to_numpy(), dfm.loc[dfm[k], "cand"].to_numpy(), draws=boot_draws)
                for k in ("steroid_terpene", "lipid", "flavonoid", "glycoside", "cho_only", "high_mw")
            },
            "by_mw": {
                "lt_300": _boot_paired(dfm.loc[dfm["exact_mw"] < 300.0, "base"].to_numpy(), dfm.loc[dfm["exact_mw"] < 300.0, "cand"].to_numpy(), draws=boot_draws),
                "300_to_500": _boot_paired(dfm.loc[(dfm["exact_mw"] >= 300.0) & (dfm["exact_mw"] < 500.0), "base"].to_numpy(), dfm.loc[(dfm["exact_mw"] >= 300.0) & (dfm["exact_mw"] < 500.0), "cand"].to_numpy(), draws=boot_draws),
                "ge_500": _boot_paired(dfm.loc[dfm["exact_mw"] >= 500.0, "base"].to_numpy(), dfm.loc[dfm["exact_mw"] >= 500.0, "cand"].to_numpy(), draws=boot_draws),
            },
        }
        # Exact standard board-proxy row: "never seen, no reference spectrum left, annotated answer"
        if len(dfm):
            bp_mask = (~dfm["trained_on"]) & dfm["reachable"] & dfm["no_reference_left"] & (~dfm["pubchem_only"])
            sub_bp = dfm[bp_mask]
            out["never_seen_no_ref_annotated"] = _boot_paired(sub_bp["base"].to_numpy(), sub_bp["cand"].to_numpy(), draws=boot_draws)
            if ds == "casmi2022_transfer":
                out["casmi2022_unseen_annotated"] = out["never_seen_no_ref_annotated"]
        return out

    by_cond = {cond: _summarize_condition(cond) for cond in avail_conds}
    # Keep top-level `nolib` shortcuts alongside `by_condition` for ergonomic reading
    return {
        "available_conditions": avail_conds,
        "by_condition": by_cond,
        **by_cond["nolib"],
    }


def cmd_compare(args: argparse.Namespace) -> None:
    """Paired MRR@25 comparison with 10,000-draw 95% CIs stratified by condition, polarity, chemical class, and MW."""
    from pipeline.evaluation import catalog

    ED = _import_eval_downstream()
    datasets = _resolve_datasets(args.datasets, args.external)
    runs_root = Path(args.runs_root) if args.runs_root else (V2.DOWNSTREAM_DIR / "runs")
    report: dict[str, object] = {
        "baseline": args.baseline,
        "candidate": args.candidate,
        "unseen_only": bool(args.unseen_only),
        "datasets": {},
    }

    for ds in datasets:
        base_dir = ED.resolve_run_dir(args.baseline, ds) if args.baseline == "baseline_0425" else (runs_root / args.baseline / ds)
        cand_dir = runs_root / args.candidate / ds
        if not (base_dir / "ranked.parquet").exists() or not (cand_dir / "ranked.parquet").exists():
            V2.log(f"[{ds}] skipping compare (missing ranked.parquet in {base_dir} or {cand_dir})")
            continue

        ans = catalog.answers(ds)
        pop = catalog.population(ds)
        inp = ED.dataset_inputs(ds)
        sp = pd.read_parquet(inp["spectra"], columns=["molecule_id", "adduct"])

        tree = Path(inp["candidates"]).parent
        promoted_by_cond: dict[str, dict[str, list[str]]] = {}
        for cond in ("twins", "noref"):
            pdir = tree / f"isomer_rank_formula_only_{cond}"
            if (pdir / "ranked.parquet").exists():
                promoted_by_cond[cond] = _ranked_keys(pdir, promoted_only=True)

        ds_rep = compare_dataset_runs(
            ds,
            base_dir,
            cand_dir,
            ans,
            pop,
            sp,
            unseen_only=args.unseen_only,
            promoted_by_cond=promoted_by_cond or None,
        )
        report["datasets"][ds] = ds_rep
        V2.log(
            f"[{ds}] nolib ALL: {ds_rep['all']} | steroid/terp: {ds_rep['by_class']['steroid_terpene']} | "
            f"high_mw: {ds_rep['by_class']['high_mw']} | conds={ds_rep['available_conditions']}"
        )

    if args.out:
        V2.write_json(report, Path(args.out))
        V2.log(f"Wrote paired comparison report -> {args.out}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_man = sub.add_parser("prepare-manifest")
    p_man.add_argument("--polarity", choices=("positive", "negative"), required=True)
    p_man.add_argument("--datasets", nargs="*", default=None)
    p_man.add_argument("--external", action="store_true", default=False)
    p_man.add_argument("--unseen-only", action="store_true", default=True)
    p_man.add_argument("--all-mols", dest="unseen_only", action="store_false")
    p_man.add_argument("--null-energy", choices=("35ev", "merge204060", "both"), default="both")
    p_man.add_argument("--merge-mode", choices=("bpi", "equal"), default="bpi")
    p_man.add_argument("--no-mh35", action="store_true", default=False)
    p_man.add_argument("--spectra", default=None, help="optional standalone spectra parquet (bypasses ED.CAPTURES)")
    p_man.add_argument("--candidates", default=None, help="optional standalone candidates parquet (bypasses ED.CAPTURES)")
    p_man.add_argument("--out", required=True)

    p_sim = sub.add_parser("simulate")
    p_sim.add_argument("--ckpt", required=True)
    p_sim.add_argument("--manifest", required=True)
    p_sim.add_argument("--out", required=True)
    p_sim.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_sim.add_argument("--batch", type=int, default=96)
    p_sim.add_argument("--workers", type=int, default=4)
    p_sim.add_argument("--threads", type=int, default=4)
    p_sim.add_argument("--parity-n", type=int, default=200)

    p_exp = sub.add_parser("export-store")
    p_exp.add_argument("--sims", required=True)
    p_exp.add_argument("--ckpt", required=True)
    p_exp.add_argument("--out", required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--name", required=True)
    p_run.add_argument("--datasets", nargs="*", default=None)
    p_run.add_argument("--external", action="store_true", default=False)
    p_run.add_argument("--weights", default=DEFAULT_WEIGHT_SET)
    p_run.add_argument("--pos-ckpt", default=None)
    p_run.add_argument("--neg-ckpt", default=None)
    p_run.add_argument("--simulations", nargs="*", default=None)
    p_run.add_argument("--neg-simulations", nargs="*", default=None)
    p_run.add_argument("--pos-cache", default=None)
    p_run.add_argument("--neg-cache", default=None)
    p_run.add_argument("--glacier-pos-instrument", "--glacier-instrument", dest="glacier_pos_instrument", default="auto")
    p_run.add_argument("--glacier-pos-mode", choices=("mh", "adduct_energy"), default="mh")
    p_run.add_argument("--glacier-neg-mode", choices=("mh35", "adduct_energy"), default="adduct_energy")
    p_run.add_argument("--glacier-neg-instrument", choices=("timsTOF", "Orbitrap", "QTOF", "auto"), default="auto")
    p_run.add_argument("--glacier-energy-match", action="store_true", default=False)
    p_run.add_argument("--glacier-null-energy", choices=("35ev", "merge204060"), default="35ev")
    p_run.add_argument("--glacier-merge-mode", choices=("bpi", "equal"), default="bpi")
    p_run.add_argument("--glacier-metric", choices=("cosine", "entropy", "hybrid"), default="cosine")
    p_run.add_argument("--glacier-metric-scope", choices=("all", "pos_only"), default="all")
    p_run.add_argument("--glacier-entropy-weight", type=float, default=0.5)
    p_run.add_argument("--out-root", default=None)
    p_run.add_argument("--processes", type=int, default=16)
    p_run.add_argument("--overwrite", action="store_true", default=False)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--baseline", default="baseline_0425")
    p_cmp.add_argument("--candidate", required=True)
    p_cmp.add_argument("--datasets", nargs="*", default=None)
    p_cmp.add_argument("--external", action="store_true", default=False)
    p_cmp.add_argument("--unseen-only", action="store_true", default=True)
    p_cmp.add_argument("--all-mols", dest="unseen_only", action="store_false")
    p_cmp.add_argument("--runs-root", default=None)
    p_cmp.add_argument("--out", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "prepare-manifest":
        cmd_prepare_manifest(args)
    elif args.cmd == "simulate":
        cmd_simulate(args)
    elif args.cmd == "export-store":
        cmd_export_store(args)
    elif args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "compare":
        cmd_compare(args)


if __name__ == "__main__":
    main()
