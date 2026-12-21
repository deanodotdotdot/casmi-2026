"""Extract exact, compact per-dataset evaluation packs (100% bit-exact for top-25 under all Part A
GLACIER variants and all Part B library_mode variants) and build the multi-energy Colab simulation
manifests for s2_arm3 and s2_arm2.

For each dataset:
  - Target molecules:
      enveda_natural_products:   all 171 (all unseen)
      timsbench_plant_standards: all 17 (all unseen)
      public_natural_products:   867 unseen (folds 0-4)
      gnps_timstof_stress:       2,347 unseen (folds 0-4)
      casmi2022_transfer:        all 468 (external check - answers NOT read here!)
      casmi2017:                 all 164 (external check - answers NOT read here!)
  - Models:
      base:     shipped 0.425 default (mean(sim67, sim50, final30B), water rule, release GLACIER)
      t2_cross: Track 2 winner (mean(sim67_timstof, sim67, final30B), same weights/rules)
  - Kept rows per target molecule:
      ALL shortlisted rows (100) UNION ALL rows with a Reference key UNION top-50 rows by score_release.
      Mathematically 100% exact for ranks 1..25 under any GLACIER change (Part A) or library_mode (Part B).
  - Verifies exact top-25 key-order equality against the existing full stage.run() outputs on disk
    (`water_final30b_reading/runs/` and `timstof_downstream/runs/`).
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
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.formula_rank.stage import sha256  # noqa: E402
from pipeline.isomer_rank import (  # noqa: E402
    annotation_kind,
    combiner,
    score,
    scorers,
    shortlist,
    simulated,
    stage,
    structure_prior,
)
from pipeline.isomer_rank.cosine_cache import Cache  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

DEFAULT_SET = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
EXTRA_GLACIER_STORE = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/glacier/cache/MH_35eV")
WATER_BUILD = Path("/home/dean/mass-spec-read-water-final30b/build/water_final30b_reading")
T1_DOWNSTREAM = Path("/home/dean/mass-spec-exp-timstof-downstream/build/timstof_downstream")
T1_STORES = T1_DOWNSTREAM / "track1" / "stores"
T1_CACHE = T1_DOWNSTREAM / "track1" / "cache"
CKPT_ARM3 = Path("/home/dean/mass-spec-exp-simulator-timstof/build/simulator_timstof/stage2/s2_arm3/best.pt")
CKPT_ARM2 = Path("/home/dean/mass-spec-exp-simulator-timstof/build/simulator_timstof/stage2/s2_arm2/best.pt")

ALL_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
    "casmi2022_transfer",
    "casmi2017",
)
UNSEEN_ONLY_DATASETS = ("public_natural_products", "gnps_timstof_stress")
CORE_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "casmi2022_transfer",
    "casmi2017",
)

POS_ENERGY_BUILD = OUT / "pos_energy"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def dataset_inputs(dataset: str) -> dict:
    return json.loads((CAPTURES / dataset / "capture.json").read_text())["inputs"]


def resolve_cosine_cache(ranker_name: str, dataset: str) -> Path:
    if ranker_name in ("sim67", "sim50"):
        inp = dataset_inputs(dataset)
        return Path(inp["cosines"][0 if ranker_name == "sim67" else 1])
    if ranker_name == "final30B":
        for p in (WATER_BUILD / "cosines" / "final30B" / dataset, T1_DOWNSTREAM / "cosines" / "final30B" / dataset):
            if (p / "record.json").exists():
                return p
        raise FileNotFoundError(f"missing final30B cosine cache for {dataset}")
    if ranker_name == "sim67_timstof":
        p = T1_DOWNSTREAM / "cosines" / "sim67_timstof_last" / dataset
        if (p / "record.json").exists():
            return p
        raise FileNotFoundError(f"missing sim67_timstof cosine cache for {dataset}")
    raise ValueError(f"unknown ranker {ranker_name}")


def resolve_ref_run(model: str, dataset: str) -> Path | None:
    if model == "base":
        for p in (WATER_BUILD / "runs" / dataset, T1_DOWNSTREAM / "runs" / "baseline_0425" / dataset):
            if (p / "ranked.parquet").exists():
                return p
    elif model == "t2_cross":
        p = T1_DOWNSTREAM / "runs" / "t2_ens_cross_s67t_s67" / dataset
        if (p / "ranked.parquet").exists():
            return p
    return None


def target_molecule_ids(dataset: str, all_molecules: list[str]) -> list[str]:
    if dataset not in UNSEEN_ONLY_DATASETS:
        return list(all_molecules)
    pop = catalog.population(dataset)
    pop = pop[pop.in_primary_denominator].set_index("case_id")
    trained_on = pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)
    unseen = set(pop.index[~trained_on])
    return [m for m in all_molecules if m in unseen]


def _compute_dataset_packs(dataset: str, packs_root: Path, ref: Reference, processes: int, overwrite: bool = False) -> dict:
    base_out = packs_root / "base" / f"{dataset}.parquet"
    t2_out = packs_root / "t2_cross" / f"{dataset}.parquet"
    if base_out.exists() and t2_out.exists() and not overwrite:
        log(f"[{dataset}] packs already exist, reusing")
        return {"dataset": dataset, "reused": True}

    t0 = time.time()
    inp = dataset_inputs(dataset)
    cand_dir = Path(inp["candidates"])
    spectra_path = Path(inp["spectra"])
    mols_df = pq.read_table(cand_dir / "molecules.parquet", columns=["molecule_id", "status"]).to_pandas()
    all_molecules = sorted(mols_df.molecule_id)
    target_mols = target_molecule_ids(dataset, all_molecules)
    target_set = set(target_mols)
    log(f"[{dataset}] extracting packs for {len(target_mols):,} / {len(all_molecules):,} molecules")

    # 1. Read candidates.parquet ONCE, apply exact stage.py deduplication, then subset to target molecules
    t = pq.read_table(cand_dir / "candidates.parquet", columns=stage.CANDIDATE_COLUMNS)
    full_mol = pc.index_in(t.column("molecule_id"), value_set=pa.array(all_molecules, pa.string())).to_numpy().astype(np.int64)
    full_keys = t.column("key").combine_chunks().cast(pa.string())
    full_ki = pc.dictionary_encode(full_keys).indices.to_numpy().astype(np.int64)
    _, first = np.unique(full_mol * (int(full_ki.max()) + 1 if len(full_ki) else 1) + full_ki, return_index=True)
    full_rows = np.sort(first)

    # Subset to target molecules while keeping original row indices into candidates.parquet
    target_codes = {i for i, m in enumerate(all_molecules) if m in target_set}
    keep_mask = np.isin(full_mol[full_rows], list(target_codes))
    rows = full_rows[keep_mask]
    old_mol = full_mol[rows]
    # Remap molecule codes densely to 0 .. len(target_mols) - 1
    code_map = {old_i: new_i for new_i, old_i in enumerate(sorted(target_codes))}
    mol = np.array([code_map[int(x)] for x in old_mol], dtype=np.int64)
    molecules = [all_molecules[old_i] for old_i in sorted(target_codes)]
    n_mol = len(molecules)

    col = {c: t.column(c).to_numpy(zero_copy_only=False)[rows] for c in stage.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
    keys = full_keys.take(pa.array(rows))
    del t, full_mol, full_keys, full_ki, full_rows, keep_mask, old_mol
    log(f"[{dataset}] subset candidates: {len(rows):,} rows for {n_mol:,} target molecules ({time.time() - t0:.1f} s)")

    # 2. Precompute NP_Score ONCE across all target candidate rows (reused by both base and t2_cross!)
    t_np = time.time()
    cfg_proto = combiner.configure(DEFAULT_SET, molecules, score.Q, log=lambda *a: None)
    ann = score.annotated(col)
    np_vals, _ = structure_prior.resolve_np_scores(
        cand_dir / "candidates.parquet", rows, keys=keys, np_scores=None, processes=processes,
        smiles_loader=lambda idx: stage.smiles_of(cand_dir / "candidates.parquet", idx),
    )
    wa, wp = float(cfg_proto.weights["np_annotated"]), float(cfg_proto.weights["np_pubchem_only"])
    share = structure_prior.share_spread(mol, ann, np_vals, wa, wp)
    del np_vals
    log(f"[{dataset}] NP_Score share computed once in {time.time() - t_np:.1f} s")

    # Annotation flags + obtainable (reused by both models!)
    fl = annotation_kind.flagged(col)
    flag = annotation_kind.spread(ann, fl, cfg_proto.weights["npflag"])
    ob = annotation_kind.obtainable(keys, Path(inp["obtainable"]))
    flag = flag * annotation_kind.spread(ann, ob, cfg_proto.weights["npobt"])
    prior = score.prior(ann, mol, col["pmid_count"], col["patent_count"], cfg_proto.lam, score.Q, n_mol,
                        n_taxa=col["n_taxa"], organism=0.0, spread=share * flag)

    # Reference key index (exact match for Part B!)
    has_ref = ref.key_index(keys) >= 0

    # Pre-read query spectra for fragments / analogues / release GLACIER once
    fspec, of_mol, _ = scorers.query_spectra(spectra_path, molecules)
    raw_stores = [Path(d) for d in inp["simulations"]] + [EXTRA_GLACIER_STORE]
    release_stores = [d for d in dict.fromkeys(raw_stores) if d.is_dir()]
    release_cache = POS_ENERGY_BUILD / "release_glacier_cache" / "MH_35eV"

    # Pre-load individual cosine caches once
    table = cfg_proto.ranker.get("adduct_weights_table")
    pooling = cfg_proto.ranker["pooling"]
    cos_by_name = {}
    for rname in ("sim67", "sim50", "final30B", "sim67_timstof"):
        cpath = resolve_cosine_cache(rname, dataset)
        cobj = Cache(cpath)
        cos_by_name[rname] = cobj.combine(table, pooling=pooling)[rows]

    model_specs = (
        ("base", ("sim67", "sim50", "final30B")),
        ("t2_cross", ("sim67_timstof", "sim67", "final30B")),
    )
    info_out = {"dataset": dataset, "molecules": n_mol, "candidates": int(len(rows)), "models": {}}

    for mname, rnames in model_specs:
        tm0 = time.time()
        out_path = packs_root / mname / f"{dataset}.parquet"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cfg = combiner.configure(DEFAULT_SET, molecules, score.Q, log=lambda *a: None)

        raw_cos = np.mean(np.stack([cos_by_name[r] for r in rnames]), axis=0)
        cos, without_cosine, _ = scorers.fill_missing_cosines(raw_cos, mol, n_mol)
        if without_cosine.any():
            cfg, cos = combiner.no_cosine_rule(cfg, without_cosine, cos, mol)
        sc_dict = {"formula": scorers.formula_fit(col), "cosine": cos}

        # Exact shortlist
        sw = cfg.shortlist_weights
        s1 = score.terms(ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"],
                         sw["a"], sw["lambda"], score.Q, n_mol, cosine=cos, b=sw["b"],
                         n_taxa=col["n_taxa"], organism=0.0, spread=share)["score"]
        short = shortlist.rows(mol, s1, col["formula_rank"], cfg.shortlist, first=None)
        centre = shortlist.centring_weights(mol, short, s1, cfg.centring)
        del s1

        # Exact GLACIER (release), fragments (with water=2), analogues (substructure)
        sc_dict["glacier"], _ = scorers.glacier_cosine(
            cfg.glacier, cand_dir, spectra_path, molecules, mol, rows, short,
            release_stores, None, processes, log=lambda *a: None, cache=release_cache,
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

        # Exact combiner terms in stage.py's exact IEEE-754 addition order!
        s_cols, total = combiner.combine(cfg, prior, sc_dict, mol, without_cosine)
        pfs = prior + s_cols["formula"] + np.nan_to_num(s_cols["spectral"], nan=0.0)
        sim_rel = s_cols["simulated"]
        frag_term = s_cols["fragment"]
        ana_term = s_cols["analogue"]
        # Verify exact equality of reconstructed total vs combiner.combine's total
        rebuilt = ((pfs + np.nan_to_num(sim_rel, nan=0.0)) + frag_term) + ana_term
        max_diff = float(np.max(np.abs(rebuilt - total))) if len(total) else 0.0
        assert max_diff <= 1e-12, f"{dataset}/{mname}: score rebuild drift {max_diff}"

        # Exact order (library off) for verification against existing full stage.run() ranked.parquet
        perm, _ = combiner.order(cfg, mol, total, col["formula_rank"], None, score.CUTOFF, short=short, first=None)
        pm = mol[perm]
        starts = np.searchsorted(pm, np.arange(n_mol))
        rank = np.arange(len(perm)) - starts[pm] + 1

        # Verify bit-for-bit top-25 key equality against existing full stage.run() output on disk!
        ref_run = resolve_ref_run(mname, dataset)
        if ref_run is not None:
            ref_df = pq.read_table(ref_run / "ranked.parquet", columns=["molecule_id", "rank", "key", "score"]).to_pandas()
            ref_df = ref_df[(ref_df["rank"] <= 25) & ref_df["molecule_id"].isin(target_set)]
            ref_top25 = {m: g.key.tolist() for m, g in ref_df.sort_values(["molecule_id", "rank"]).groupby("molecule_id", sort=False)}
            top25_idx = perm[rank <= 25]
            names_arr = np.array(molecules, object)
            got_mids = names_arr[mol[top25_idx]]
            got_keys = keys.take(pa.array(top25_idx)).to_pylist()
            got_top25: dict[str, list[str]] = {}
            for mm, kk in zip(got_mids, got_keys):
                got_top25.setdefault(mm, []).append(kk)
            mismatches = [m for m in ref_top25 if ref_top25[m] != got_top25.get(m, [])]
            if mismatches:
                raise RuntimeError(f"[{dataset}/{mname}] top-25 mismatch vs {ref_run} on {len(mismatches)} mols (e.g. {mismatches[:3]})")
            log(f"  [{dataset}/{mname}] VERIFIED 100% exact top-25 parity vs {ref_run} ({len(ref_top25):,} mols)")

        # Minimal exact superset: in_shortlist UNION has_ref UNION top-50 by score_release
        in_short = np.zeros(len(rows), dtype=bool)
        in_short[short] = True
        in_top50 = np.zeros(len(rows), dtype=bool)
        in_top50[perm[rank <= 50]] = True
        keep = np.flatnonzero(in_short | has_ref | in_top50)

        kept_orig = rows[keep]
        smis = stage.smiles_of(cand_dir / "candidates.parquet", kept_orig)
        names_arr = np.array(molecules, object)
        tbl = pa.table(
            {
                "molecule_id": pa.array(names_arr[mol[keep]].tolist(), pa.string()),
                "key": keys.take(pa.array(keep)),
                "smiles": pa.array(smis.tolist(), pa.string()),
                "formula_rank": pa.array(col["formula_rank"][keep].astype(np.int32)),
                "orig_row": pa.array(kept_orig.astype(np.int64)),
                "in_shortlist": pa.array(in_short[keep], pa.bool_()),
                "has_ref": pa.array(has_ref[keep], pa.bool_()),
                "pfs": pa.array(pfs[keep].astype(np.float64)),
                "frag": pa.array(frag_term[keep].astype(np.float64)),
                "ana": pa.array(ana_term[keep].astype(np.float64)),
                "sim_release": pa.array(sim_rel[keep].astype(np.float64), from_pandas=True),
                "score_release": pa.array(total[keep].astype(np.float64)),
            }
        )
        pq.write_table(tbl, out_path, compression="zstd")
        el = round(time.time() - tm0, 1)
        log(f"  [{dataset}/{mname}] wrote {len(keep):,} pack rows ({out_path.stat().st_size / 1e6:.1f} MB) in {el} s")
        info_out["models"][mname] = {
            "rows": int(len(keep)),
            "shortlist_rows": int(in_short[keep].sum()),
            "ref_rows": int(has_ref[keep].sum()),
            "bytes": int(out_path.stat().st_size),
            "seconds": el,
        }
    return info_out


def _load_existing_smiles(dirs: list[Path], ckpt_sha: str, energy: float = 35.0, instrument: str = "timsTOF") -> set[str]:
    found: set[str] = set()
    for d in dirs:
        if not d.is_dir():
            continue
        if not simulated._matches(simulated.store_setting(d), ckpt_sha, adduct="[M+H]+", energy=energy, instrument=instrument):
            continue
        for p in sorted(d.glob("part-*.parquet")):
            try:
                pf = pq.ParquetFile(p)
                if not simulated._matches(simulated.shard_setting(pf.schema_arrow), ckpt_sha, adduct="[M+H]+", energy=energy, instrument=instrument):
                    continue
                found.update(pf.read(columns=["smiles"]).column("smiles").to_pylist())
            except Exception:
                continue
    return found


def build_manifests(packs_root: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    core_pos_smiles: set[str] = set()
    gnps_pos_smiles: set[str] = set()
    smi_to_key: dict[str, str] = {}
    per_ds = {}

    for ds in ALL_DATASETS:
        inp = dataset_inputs(ds)
        st = pq.read_table(inp["spectra"], columns=["molecule_id", "adduct"]).to_pandas()
        st["na"] = st["adduct"].map(norm_adduct)
        pos_mols = set(st.loc[st["na"].map(simulated.FAMILY) == "H", "molecule_id"])

        ds_smis: set[str] = set()
        for mname in ("base", "t2_cross"):
            t = pq.read_table(packs_root / mname / f"{ds}.parquet", columns=["molecule_id", "key", "smiles", "in_shortlist"]).to_pandas()
            t = t[t["in_shortlist"] & t["molecule_id"].isin(pos_mols)]
            for s, k in zip(t["smiles"].tolist(), t["key"].tolist()):
                ds_smis.add(s)
                if s not in smi_to_key:
                    smi_to_key[s] = str(k)
        if ds in CORE_DATASETS:
            core_pos_smiles |= ds_smis
        else:
            gnps_pos_smiles |= ds_smis
        per_ds[ds] = {"pos_molecules": len(pos_mols), "unique_pos_shortlist_smiles": len(ds_smis)}
        log(f"[manifest/{ds}] {len(pos_mols):,} pos mols -> {len(ds_smis):,} unique shortlist SMILES (base U t2_cross)")

    gnps_extra_smiles = gnps_pos_smiles - core_pos_smiles
    all_pos_smiles = core_pos_smiles | gnps_pos_smiles
    log(f"[manifest] core={len(core_pos_smiles):,}, gnps_extra={len(gnps_extra_smiles):,}, union={len(all_pos_smiles):,}")

    arm3_sha = sha256(CKPT_ARM3)
    arm2_sha = sha256(CKPT_ARM2)
    have35_arm3 = _load_existing_smiles([T1_STORES / "s2_arm3" / "timsTOF", T1_CACHE / "s2_arm3" / "timsTOF"], arm3_sha)
    have35_arm2 = _load_existing_smiles([T1_STORES / "s2_arm2" / "timsTOF", T1_CACHE / "s2_arm2" / "timsTOF"], arm2_sha)

    miss35_arm3 = sorted(all_pos_smiles - have35_arm3)
    miss35_arm2 = sorted(all_pos_smiles - have35_arm2)
    log(f"[manifest] existing 35eV coverage: arm3 missing={len(miss35_arm3):,}, arm2 missing={len(miss35_arm2):,}")

    def write_manifest(path: Path, jobs: list[tuple[str, str, float, str]]) -> dict:
        tbl = pa.table(
            {
                "smiles": pa.array([j[0] for j in jobs], pa.string()),
                "molecule_key": pa.array([j[1] for j in jobs], pa.string()),
                "energy": pa.array([j[2] for j in jobs], pa.float32()),
                "instrument": pa.array([j[3] for j in jobs], pa.string()),
            }
        )
        pq.write_table(tbl, path, compression="zstd")
        by_e: dict[str, int] = {}
        for _, _, e, _ in jobs:
            k = str(int(e))
            by_e[k] = by_e.get(k, 0) + 1
        return {"path": str(path), "total_jobs": len(jobs), "by_energy_ev": by_e, "bytes": path.stat().st_size}

    # s2_arm3: core x {20, 40, 60, 80} + gnps_extra x {20, 40, 60} + miss35_arm3 x {35}
    arm3_jobs: list[tuple[str, str, float, str]] = []
    for s in sorted(core_pos_smiles):
        k = smi_to_key[s]
        for ev in (20.0, 40.0, 60.0, 80.0):
            arm3_jobs.append((s, k, ev, "timsTOF"))
    for s in sorted(gnps_extra_smiles):
        k = smi_to_key[s]
        for ev in (20.0, 40.0, 60.0):
            arm3_jobs.append((s, k, ev, "timsTOF"))
    for s in miss35_arm3:
        arm3_jobs.append((s, smi_to_key[s], 35.0, "timsTOF"))

    # s2_arm2: core x {20, 40, 60, 80} + miss35_arm2 x {35}
    arm2_jobs: list[tuple[str, str, float, str]] = []
    for s in sorted(core_pos_smiles):
        k = smi_to_key[s]
        for ev in (20.0, 40.0, 60.0, 80.0):
            arm2_jobs.append((s, k, ev, "timsTOF"))
    for s in miss35_arm2:
        arm2_jobs.append((s, smi_to_key[s], 35.0, "timsTOF"))

    rec = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "core_pos_smiles": len(core_pos_smiles),
        "gnps_extra_pos_smiles": len(gnps_extra_smiles),
        "union_pos_smiles": len(all_pos_smiles),
        "per_dataset": per_ds,
        "s2_arm3": {**write_manifest(out_dir / "s2_arm3_manifest.parquet", arm3_jobs), "ckpt_sha256": arm3_sha},
        "s2_arm2": {**write_manifest(out_dir / "s2_arm2_manifest.parquet", arm2_jobs), "ckpt_sha256": arm2_sha},
    }
    (out_dir / "manifests_record.json").write_text(json.dumps(rec, indent=2) + "\n")
    log(f"[manifest] wrote s2_arm3 ({rec['s2_arm3']['total_jobs']:,} jobs) and s2_arm2 ({rec['s2_arm2']['total_jobs']:,} jobs)")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="*", default=list(ALL_DATASETS))
    ap.add_argument("--processes", type=int, default=20)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--manifests-only", action="store_true")
    args = ap.parse_args()

    packs_root = POS_ENERGY_BUILD / "packs"
    manifests_dir = POS_ENERGY_BUILD / "manifests"
    if not args.manifests_only:
        ref = Reference()
        results = []
        for ds in args.datasets:
            results.append(_compute_dataset_packs(ds, packs_root, ref, processes=args.processes, overwrite=args.overwrite))
        (packs_root / "packs_record.json").write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "datasets": results}, indent=2) + "\n")
    if set(args.datasets) == set(ALL_DATASETS) or args.manifests_only:
        build_manifests(packs_root, manifests_dir)


if __name__ == "__main__":
    main()
