"""Fast, exact, stratified paired downstream evaluator for Wave A GLACIER v2 (Zero Weight Refitting).

Compares GLACIER v2 positive and negative checkpoints head-to-head against BOTH:
  - Shipped `0.425` release GLACIER baseline (`B0_release_0425`)
  - Shipped Wave 1 timsTOF GLACIER (`s3_arm3.pt` + `s2_neg.pt`) on BOTH `base` (`0.425` ranker)
    and `t2_cross` (`0.461`/`0.473` Track 2 ranker `mean(sim67_timstof, sim67, final30B)`).

Evaluates across all 5 library regimes (`nolib`, `twins_legacy`, `noref_legacy`, `twins_fmax_ent`,
`noref_fmax_ent`) with 10,000-draw 95% paired bootstrap CIs, stratified by dataset, polarity,
RDKit chemical class (`steroid_terpene`, `lipid`, `flavonoid`, `glycoside`, `cho_only`, `high_mw`),
and molecular weight (`<300`, `300-500`, `>=500 Da`).

Strict evaluation discipline:
  - Default mode evaluates ONLY dev folds 0-4 unseen (`3,402` mols; `1,055` NP unseen).
  - External check (`casmi2022_transfer`, `casmi2017`) requires explicit `--external --variants ...`
    and must only be run ONCE after locking checkpoints and routing modes on dev folds 0-4.
  - `verify-stage` runs real `pipeline/isomer_rank/stage.run(...)` on `enveda_natural_products`
    (and `timsbench_plant_standards`) and asserts 100% exact top-25 rank parity.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import v2_common as V2  # noqa: E402
from clean.adducts import norm_adduct  # noqa: E402
from clean.instruments import instrument_class  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.formula_rank.stage import sha256  # noqa: E402
from pipeline.glacier._chem import normalize_smiles  # noqa: E402
from pipeline.glacier.timstof import simulable_smiles  # noqa: E402
from pipeline.isomer_rank import score, simulated, stage  # noqa: E402
from pipeline.isomer_rank import weights as W  # noqa: E402
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402

BASE_SET = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
T2_SET = "ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
C_WEIGHT = float(W.COMBINER["ranker-glacier"]["c"])

CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
EXTRA_GLACIER_STORE = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/glacier/cache/MH_35eV")
EXP0_BUILD = Path("/home/dean/mass-spec-exp-pos-energy/build/pos_energy")
W1_BUILD = Path("/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack")
EXP3_NEG_DEV = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/downstream/dev_unseen_s2neg_sims.parquet")
EXP3_NEG_CASMI = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/downstream/casmi_s2neg_sims.parquet")
W1_NEG_DELTA = W1_BUILD / "stores" / "s2_neg_delta" / "s2_neg_delta_sims.parquet"

CKPT_S3_V1 = V2.SHIPPED_POS_CKPT
CKPT_S2_NEG_V1 = V2.SHIPPED_NEG_CKPT

DEV_DATASETS = V2.DEV_DATASETS
EXTERNAL_DATASETS = V2.EXTERNAL_DATASETS
LIB_CONDS = ("nolib", "twins_legacy", "noref_legacy", "twins_fmax_ent", "noref_fmax_ent")
ALLOWED_INST = V2.ALLOWED_INSTRUMENTS
CUT = 25
BOOT = 10000


def log(msg: str) -> None:
    V2.log(msg)


def query_instrument(ds: str, raw_inst) -> str:
    if ds in ("enveda_natural_products", "timsbench_plant_standards"):
        return "timsTOF"
    if ds == "casmi2022_transfer":
        return "Orbitrap"
    if ds == "casmi2017":
        return "QTOF"
    ic = instrument_class(str(raw_inst)) if (raw_inst is not None and pd.notna(raw_inst)) else ""
    return ic if ic in ALLOWED_INST else "QTOF"


def hide_path(dataset: str, cond: str) -> Path:
    inp = json.loads((CAPTURES / dataset / "capture.json").read_text())["inputs"]
    tree = Path(inp["candidates"]).parent
    rec = json.loads((tree / f"isomer_rank_formula_only_{cond}" / "record.json").read_text())
    return Path(rec["input"]["hide"]["path"])


VARIANTS: dict[str, dict] = {
    # --- Base 0.425 ranker (sim67 + sim50 + final30B) ---
    "B0_release_0425": dict(
        model="base", pos_ver="release", pos_mode="mh", neg_ver="release", neg_mode=None, neg_inst="timsTOF",
        energy_match=False, null_policy="35ev", metric="cosine", metric_scope="all",
    ),
    "B1_v1_mrghyb_ae_ts": dict(
        model="base", pos_ver="v1", pos_mode="mh", neg_ver="v1", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "B1_v1_35cos_ae_ts": dict(
        model="base", pos_ver="v1", pos_mode="mh", neg_ver="v1", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="35ev", metric="cosine", metric_scope="all",
    ),
    "B2_posv2_negv1_mh_mrghyb": dict(
        model="base", pos_ver="v2", pos_mode="mh", neg_ver="v1", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "B2_posv2_negv1_ae_mrghyb": dict(
        model="base", pos_ver="v2", pos_mode="adduct_energy", neg_ver="v1", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "B2_posv1_negv2_mh_mrghyb": dict(
        model="base", pos_ver="v1", pos_mode="mh", neg_ver="v2", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "B3_v2_mh_mrghyb_ae_ts": dict(
        model="base", pos_ver="v2", pos_mode="mh", neg_ver="v2", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "B3_v2_ae_mrghyb_ae_ts": dict(
        model="base", pos_ver="v2", pos_mode="adduct_energy", neg_ver="v2", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "B3_v2_mh_35cos_ae_ts": dict(
        model="base", pos_ver="v2", pos_mode="mh", neg_ver="v2", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="35ev", metric="cosine", metric_scope="all",
    ),
    "B3_v2_ae_35cos_ae_ts": dict(
        model="base", pos_ver="v2", pos_mode="adduct_energy", neg_ver="v2", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="35ev", metric="cosine", metric_scope="all",
    ),
    "B3_v2_mh_mrghyb_mh35_ts": dict(
        model="base", pos_ver="v2", pos_mode="mh", neg_ver="v2", neg_mode="mh35", neg_inst="timsTOF",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "B3_v2_mh_mrghyb_ae_auto": dict(
        model="base", pos_ver="v2", pos_mode="mh", neg_ver="v2", neg_mode="adduct_energy", neg_inst="auto",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "B3_v2_ae_mrghyb_ae_auto": dict(
        model="base", pos_ver="v2", pos_mode="adduct_energy", neg_ver="v2", neg_mode="adduct_energy", neg_inst="auto",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "B3_v2_mh_35ent_ae_ts": dict(
        model="base", pos_ver="v2", pos_mode="mh", neg_ver="v2", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="35ev", metric="entropy", metric_scope="all",
    ),
    "B3_v2_ae_35ent_ae_ts": dict(
        model="base", pos_ver="v2", pos_mode="adduct_energy", neg_ver="v2", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="35ev", metric="entropy", metric_scope="all",
    ),
    # --- Track 2 Wave 1/Wave 3 ranker (sim67_timstof + sim67 + final30B) ---
    "T0_v1_mrghyb_ae_ts": dict(
        model="t2_cross", pos_ver="v1", pos_mode="mh", neg_ver="v1", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "T0_v1_mrghyb_ae_auto": dict(
        model="t2_cross", pos_ver="v1", pos_mode="mh", neg_ver="v1", neg_mode="adduct_energy", neg_inst="auto",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "T1_posv2_negv1_mh_mrghyb": dict(
        model="t2_cross", pos_ver="v2", pos_mode="mh", neg_ver="v1", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "T1_posv2_negv1_ae_mrghyb": dict(
        model="t2_cross", pos_ver="v2", pos_mode="adduct_energy", neg_ver="v1", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "T1_posv1_negv2_mh_mrghyb": dict(
        model="t2_cross", pos_ver="v1", pos_mode="mh", neg_ver="v2", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "T1_posv1_negv2_mh35_ts": dict(
        model="t2_cross", pos_ver="v1", pos_mode="mh", neg_ver="v2", neg_mode="mh35", neg_inst="timsTOF",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "T1_posv1_negv2_ae_auto": dict(
        model="t2_cross", pos_ver="v1", pos_mode="mh", neg_ver="v2", neg_mode="adduct_energy", neg_inst="auto",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "T1_posv1_negv2_35cos_ts": dict(
        model="t2_cross", pos_ver="v1", pos_mode="mh", neg_ver="v2", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="35ev", metric="cosine", metric_scope="all",
    ),
    "T2_v2_mh_mrghyb_ae_ts": dict(
        model="t2_cross", pos_ver="v2", pos_mode="mh", neg_ver="v2", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "T2_v2_ae_mrghyb_ae_ts": dict(
        model="t2_cross", pos_ver="v2", pos_mode="adduct_energy", neg_ver="v2", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "T2_v2_mh_mrghyb_mh35_ts": dict(
        model="t2_cross", pos_ver="v2", pos_mode="mh", neg_ver="v2", neg_mode="mh35", neg_inst="timsTOF",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "T2_v2_mh_mrghyb_ae_auto": dict(
        model="t2_cross", pos_ver="v2", pos_mode="mh", neg_ver="v2", neg_mode="adduct_energy", neg_inst="auto",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "T2_v2_ae_mrghyb_ae_auto": dict(
        model="t2_cross", pos_ver="v2", pos_mode="adduct_energy", neg_ver="v2", neg_mode="adduct_energy", neg_inst="auto",
        energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all",
    ),
    "T2_v2_mh_35hyb_ae_ts": dict(
        model="t2_cross", pos_ver="v2", pos_mode="mh", neg_ver="v2", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="35ev", metric="hybrid", metric_scope="all",
    ),
    "T2_v2_ae_35hyb_ae_ts": dict(
        model="t2_cross", pos_ver="v2", pos_mode="adduct_energy", neg_ver="v2", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="35ev", metric="hybrid", metric_scope="all",
    ),
    "T2_v2_mh_35ent_ae_ts": dict(
        model="t2_cross", pos_ver="v2", pos_mode="mh", neg_ver="v2", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="35ev", metric="entropy", metric_scope="all",
    ),
    "T2_v2_ae_35ent_ae_ts": dict(
        model="t2_cross", pos_ver="v2", pos_mode="adduct_energy", neg_ver="v2", neg_mode="adduct_energy", neg_inst="timsTOF",
        energy_match=True, null_policy="35ev", metric="entropy", metric_scope="all",
    ),
}


# ---------------------------------------------------------------------------------------------------- manifest builder

def cmd_prepare_manifests(args: argparse.Namespace) -> None:
    """Build exact `base U t2_cross` shortlist manifests (deduplicated against `--existing-store`)."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    datasets = list(EXTERNAL_DATASETS) if args.external else list(DEV_DATASETS)
    pol = args.polarity

    have_keys: set[tuple[str, str, float, str]] = set()
    for sdir in args.existing_store or ():
        for p in sorted(Path(sdir).rglob("part-*.parquet")):
            t = pq.read_table(p, columns=["smiles", "adduct", "energy", "instrument"])
            for s, a, e, ins in zip(
                t["smiles"].to_pylist(),
                t["adduct"].to_pylist(),
                t["energy"].to_pylist(),
                t["instrument"].to_pylist(),
            ):
                have_keys.add((str(s), str(a), float(e), str(ins)))
    if have_keys:
        log(f"Loaded {len(have_keys):,} existing store keys to exclude from delta manifest")

    jobs: set[tuple[str, str, float, str]] = set()
    by_ds_counts: dict[str, int] = {}

    for ds in datasets:
        pop = catalog.population(ds)
        pop = pop[pop.in_primary_denominator].set_index("case_id")
        if (not args.external) and ds in ("public_natural_products", "gnps_timstof_stress"):
            tr = pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)
            pop = pop[~tr]
        keep_mids = set(pop.index)
        inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
        sp_cols = ["molecule_id", "adduct", "collision_energy_ev"]
        sc = pq.read_schema(inp["spectra"]).names
        if "instrument_type" in sc:
            sp_cols.append("instrument_type")
        sp = pq.read_table(inp["spectra"], columns=sp_cols, filters=[("molecule_id", "in", sorted(keep_mids))]).to_pandas()
        sp["na"] = sp["adduct"].map(norm_adduct)
        sp["fam"] = sp["na"].map(simulated.FAMILY).fillna("OTHER")

        mol_smis: dict[str, set[str]] = {}
        for model in ("base", "t2_cross"):
            df = pq.read_table(EXP0_BUILD / "packs" / model / f"{ds}.parquet", columns=["molecule_id", "smiles", "in_shortlist"]).to_pandas()
            sub = df[df["in_shortlist"] & df["molecule_id"].isin(keep_mids)]
            for mid, grp in sub.groupby("molecule_id"):
                mol_smis.setdefault(str(mid), set()).update(grp["smiles"].astype(str).tolist())

        before = len(jobs)
        for row in sp.itertuples(index=False):
            smis = mol_smis.get(str(row.molecule_id))
            if not smis:
                continue
            fam, ad = row.fam, row.na
            ce = getattr(row, "collision_energy_ev", None)
            if pol == "positive" and fam == "H":
                es_35 = {e for e, _ in simulated.resolve_energy_plan(ce, null_policy="35ev", merge_mode="bpi")}
                es_mrg = {e for e, _ in simulated.resolve_energy_plan(ce, null_policy="merge204060", merge_mode="bpi")}
                es = (es_35 | {35.0}) if (ds == "gnps_timstof_stress" and args.gnps_35ev_only) else (es_35 | es_mrg | {35.0})
                adducts = {"[M+H]+", ad} if args.include_pos_adducts else {"[M+H]+"}
                for a_use in adducts:
                    for e in es:
                        for s in smis:
                            k = (s, a_use, float(e), "timsTOF")
                            if k not in have_keys:
                                jobs.add(k)
            elif pol == "negative" and fam == "N":
                es_n = {e for e, _ in simulated.resolve_energy_plan(ce, null_policy="35ev", merge_mode="bpi")} | {35.0}
                inst_auto = query_instrument(ds, getattr(row, "instrument_type", None))
                insts = {"timsTOF", inst_auto} if args.include_auto_inst else {"timsTOF"}
                for inst in insts:
                    for s in smis:
                        k0 = (s, "[M-H]-", 35.0, inst)
                        if k0 not in have_keys:
                            jobs.add(k0)
                        for e in es_n:
                            k = (s, ad, float(e), inst)
                            if k not in have_keys:
                                jobs.add(k)
        by_ds_counts[ds] = len(jobs) - before

    # Pre-validate simulable_smiles & heavy_atoms once per unique raw SMILES
    uniq_smis = sorted({s for s, _, _, _ in jobs})
    ad_probe = "[M+H]+" if pol == "positive" else "[M-H]-"
    smi_info: dict[str, tuple[str | None, int]] = {}
    n_unsim = 0
    for s in uniq_smis:
        gs = simulable_smiles(s, adduct=ad_probe)
        if gs is None:
            smi_info[s] = (None, 0)
            n_unsim += 1
        else:
            m = Chem.MolFromSmiles(gs)
            ha = int(m.GetNumAtoms()) if m is not None else 0
            smi_info[s] = (gs if ha > 0 else None, ha)
            if ha == 0:
                n_unsim += 1

    rows_s, rows_gs, rows_ad, rows_en, rows_ins, rows_ha = [], [], [], [], [], []
    n_skipped_unsim = 0
    for s, ad, en, ins in sorted(jobs):
        gs, ha = smi_info[s]
        if gs is None:
            n_skipped_unsim += 1
            continue
        rows_s.append(s)
        rows_gs.append(gs)
        rows_ad.append(ad)
        rows_en.append(en)
        rows_ins.append(ins)
        rows_ha.append(ha)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({
        "smiles": rows_s,
        "glacier_smiles": rows_gs,
        "adduct": rows_ad,
        "energy": np.asarray(rows_en, dtype=np.float64),
        "instrument": rows_ins,
        "heavy_atoms": np.asarray(rows_ha, dtype=np.int32),
    })
    df = df.sort_values(["heavy_atoms", "glacier_smiles", "adduct", "instrument", "energy"], kind="mergesort").reset_index(drop=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_p, compression="zstd")
    n_uniq_jobs = int(len(df.drop_duplicates(subset=["glacier_smiles", "adduct", "energy", "instrument"]))) if len(df) else 0
    V2.write_json(
        {
            "polarity": pol,
            "external": bool(args.external),
            "datasets": datasets,
            "gnps_35ev_only": bool(args.gnps_35ev_only),
            "raw_rows": int(len(df)),
            "unique_glacier_jobs": n_uniq_jobs,
            "unsimulable_unique_smiles": n_unsim,
            "unsimulable_jobs_skipped": n_skipped_unsim,
            "added_by_dataset": by_ds_counts,
        },
        out_p.with_suffix(".record.json"),
    )
    log(
        f"Wrote {pol} union manifest: {len(df):,} raw rows ({n_uniq_jobs:,} unique GLACIER jobs, "
        f"{n_unsim:,} unsimulable SMILES skipped) -> {out_p}"
    )


# ---------------------------------------------------------------------------------------------------- simulation loaders

def _load_v1_neg_master() -> dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]]:
    paths = [p for p in (EXP3_NEG_DEV, EXP3_NEG_CASMI, W1_NEG_DELTA) if p.exists()]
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
    log(f"Loaded shipped s2_neg (v1) store: {len(out):,} entries from {len(paths)} parquet files")
    return out


def _build_neg_v1_by_key(
    want_smiles_by_key: dict[tuple[str, float, str], set[str]],
    neg_master: dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]],
    gs_map: dict[str, str | None],
) -> tuple[dict[tuple[str, float, str], dict], dict[str, int]]:
    empty = (np.zeros(0, np.float64), np.zeros(0, np.float64))
    out: dict[tuple[str, float, str], dict] = {}
    hits, misses, unsim = 0, 0, 0
    for (ad, ev, inst), smis in sorted(want_smiles_by_key.items()):
        d: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for s in smis:
            gs = gs_map[s]
            if gs is None:
                d[s] = empty
                unsim += 1
                continue
            v = neg_master.get((gs, ad, ev, inst))
            if v is not None:
                d[s] = v
                hits += 1
            else:
                v2 = neg_master.get((gs, "[M-H]-", 35.0, inst)) or neg_master.get((gs, "[M-H]-", 35.0, "timsTOF"))
                d[s] = v2 if v2 is not None else empty
                misses += 1
        out[(ad, ev, inst)] = d
    return out, {"hits": hits, "misses": misses, "unsimulable": unsim}


def _lookup_v2_neg_by_key(
    store_dirs: list[Path],
    ckpt_sha: str,
    want_smiles_by_key: dict[tuple[str, float, str], set[str]],
) -> tuple[dict[tuple[str, float, str], dict], dict[str, int]]:
    empty = (np.zeros(0, np.float64), np.zeros(0, np.float64))
    out: dict[tuple[str, float, str], dict] = {}
    hits, misses = 0, 0
    for (ad, ev, inst), smis in sorted(want_smiles_by_key.items()):
        got = simulated.store_lookup(store_dirs, smis, glacier_sha256=ckpt_sha, adduct=ad, energy=ev, instrument=inst)
        hits += len(got)
        miss = smis - set(got)
        misses += len(miss)
        for s in miss:
            got[s] = empty
        out[(ad, ev, inst)] = got
    return out, {"hits": hits, "misses": misses}


def _lookup_v2_pos_by_key(
    store_dirs: list[Path],
    ckpt_sha: str,
    want_smiles_by_key: dict[tuple[str, float], set[str]],
) -> tuple[dict[tuple[str, float], dict], dict[str, int]]:
    empty = (np.zeros(0, np.float64), np.zeros(0, np.float64))
    out: dict[tuple[str, float], dict] = {}
    hits, misses = 0, 0
    for (ad, ev), smis in sorted(want_smiles_by_key.items()):
        got = simulated.store_lookup(store_dirs, smis, glacier_sha256=ckpt_sha, adduct=ad, energy=ev, instrument="timsTOF")
        hits += len(got)
        miss = smis - set(got)
        misses += len(miss)
        for s in miss:
            got[s] = empty
        out[(ad, ev)] = got
    return out, {"hits": hits, "misses": misses}


def _query_spectra_v2(
    dataset: str,
    spectra_path: Path,
    molecules: list[str],
    energy_match: bool,
    null_policy: str,
    pos_mode: str,
    neg_mode: str | None,
    neg_inst: str,
) -> dict:
    """Exact parity with `simulated.query_spectra_routed` + dataset-level instrument fallback when `neg_inst == 'auto'`."""
    if neg_mode is None and pos_mode == "mh":
        return simulated.query_spectra_routed(
            spectra_path, molecules, null_policy=null_policy, merge_mode="bpi",
            energy_match=energy_match, neg_mode=None, pos_mode="mh",
        )[0]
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
            pos_ad = a if pos_mode == "adduct_energy" else None
            entry = (c[0], c[1], c[2], c[3], fam, plan, pos_ad, None)
        else:
            if neg_mode is None:
                entry = (c[0], c[1], c[2], c[3], fam, ((35.0, 1.0),), None, None)
            else:
                if neg_mode == "mh35":
                    neg_plan, neg_ad = ((35.0, 1.0),), "[M-H]-"
                else:
                    neg_plan, neg_ad = simulated.resolve_energy_plan(ce, null_policy="35ev", merge_mode="bpi"), a
                ic = query_instrument(dataset, raw_it) if neg_inst == "auto" else neg_inst
                entry = (c[0], c[1], c[2], 0.0, fam, neg_plan, neg_ad, ic)
        out.setdefault(pos[m], []).append(entry)
    return out


# ---------------------------------------------------------------------------------------------------- scoring & stats

def _places_rr(perm: np.ndarray, mol: np.ndarray, keys: list[str], molecules: list[str], accepted: dict, pop_idx: pd.Index) -> tuple[pd.Series, pd.Series]:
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


def _groups_for(tag: str, d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {"all": d}
    if tag == "casmi2022_transfer":
        unseen = d[~d.trained_on]
        stratum = d[~d.trained_on & d.reachable & d.no_reference_left]
        out["unseen_396"] = unseen
        out["unseen_noref_373"] = stratum
        out["key172_unseen_noref_annotated"] = stratum[stratum.pubchem_only == False]  # noqa: E712
        out["pubchem201_unseen_noref"] = stratum[stratum.pubchem_only == True]  # noqa: E712
        k172 = out["key172_unseen_noref_annotated"]
        out["key172_pos_only"] = k172[k172.polarity == "pos_only"]
        out["key172_neg_only"] = k172[k172.polarity == "neg_only"]
        out["key172_steroid_terpene"] = k172[k172.steroid_terpene]
        out["key172_lipid"] = k172[k172.lipid]
        out["key172_high_mw"] = k172[k172.high_mw]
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

    # Chemical classes & MW strata on every dataset / pool
    for ck in ("steroid_terpene", "lipid", "flavonoid", "glycoside", "cho_only", "high_mw"):
        out[f"class_{ck}"] = d[d[ck]]
    out["mw_lt_300"] = d[d["exact_mw"] < 300.0]
    out["mw_300_to_500"] = d[(d["exact_mw"] >= 300.0) & (d["exact_mw"] < 500.0)]
    out["mw_ge_500"] = d[d["exact_mw"] >= 500.0]
    return out


# ---------------------------------------------------------------------------------------------------- verify-stage parity

def cmd_verify_stage(args: argparse.Namespace) -> None:
    """Verify real `stage.run(...)` with v2 pos + neg checkpoints/stores matches fast evaluator 100% bit-for-bit."""
    from pipeline.results.pos_energy.scripts.prepare_eval_packs import resolve_cosine_cache

    ref = Reference()
    pos_ckpt = Path(args.pos_v2_ckpt).resolve()
    neg_ckpt = Path(args.neg_v2_ckpt).resolve()
    pos_stores = [Path(p).resolve() for p in args.pos_v2_store]
    neg_stores = [Path(p).resolve() for p in args.neg_v2_store]
    pos_sha = sha256(pos_ckpt)
    neg_sha = sha256(neg_ckpt)

    verify_root = V2.DOWNSTREAM_DIR / "_verify_stage"
    shutil.rmtree(verify_root, ignore_errors=True)
    verify_root.mkdir(parents=True, exist_ok=True)

    try:
        for ds in ("enveda_natural_products", "timsbench_plant_standards"):
            inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
            df_pack = pq.read_table(EXP0_BUILD / "packs" / "t2_cross" / f"{ds}.parquet").to_pandas()
            cos_arg = [resolve_cosine_cache(r, ds) for r in ("sim67_timstof", "sim67", "final30B")]
            h_tw = hide_path(ds, "twins")

            molecules = sorted(df_pack["molecule_id"].unique().tolist())
            pos_m = {m: i for i, m in enumerate(molecules)}
            mol_arr = df_pack["molecule_id"].map(pos_m).to_numpy(np.int64)
            keys = df_pack["key"].tolist()
            fr = df_pack["formula_rank"].to_numpy(np.int64)
            in_short = df_pack["in_shortlist"].to_numpy(bool)
            accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
            pop = catalog.population(ds)
            pop = pop[pop.in_primary_denominator].set_index("case_id")

            spec = stage.read_spectra(Path(inp["spectra"]), molecules)
            hidden, _ = stage.read_hide(h_tw, molecules, ref)
            lib_fmax, _, _, _ = stage.library_matches(
                ref, mol_arr, ref.key_index(keys), spec, hidden, log=lambda *a: None,
                metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR, min_matched_peaks=2,
            )

            for pos_mode in ("mh", "adduct_energy"):
                out_dir = verify_root / f"{ds}_{pos_mode}"
                stage.run(
                    Path(inp["candidates"]), Path(inp["spectra"]), out_dir,
                    reference=ref, hide=h_tw, weights=T2_SET, cosines=cos_arg,
                    allow_custom_ranker=True, threads=args.processes, processes=args.processes,
                    analogue_reference=Path(inp["analogue_reference"]),
                    analogue_hide=Path(inp["analogue_hide"]),
                    structures=Path(inp["structures"]),
                    simulations=[], simulation_cache=False,
                    obtainable=Path(inp["obtainable"]),
                    glacier_pos_checkpoint=pos_ckpt,
                    glacier_pos_simulations=pos_stores,
                    glacier_pos_instrument="timsTOF",
                    glacier_pos_mode=pos_mode,
                    glacier_neg_checkpoint=neg_ckpt,
                    glacier_neg_simulations=neg_stores,
                    glacier_neg_instrument="timsTOF",
                    glacier_neg_mode="adduct_energy",
                    glacier_energy_match=True,
                    glacier_null_energy="merge204060",
                    glacier_metric="hybrid",
                    glacier_metric_scope="all",
                    library_mode="fragment_max",
                    library_metric="entropy",
                    log=lambda *a: None,
                )
                r_stage = pq.read_table(out_dir / "ranked.parquet", columns=["molecule_id", "rank", "key"]).to_pandas()
                r_stage = r_stage[r_stage["rank"] <= CUT]

                spectra = _query_spectra_v2(ds, Path(inp["spectra"]), molecules, True, "merge204060", pos_mode, "adduct_energy", "timsTOF")
                has = np.zeros(len(molecules), bool)
                has[list(spectra)] = True
                sel = np.flatnonzero(in_short & has[mol_arr])
                sm = df_pack["smiles"].to_numpy(object)[sel]

                want_pos_k: dict[tuple[str, float], set[str]] = {}
                want_neg_k: dict[tuple[str, float, str], set[str]] = {}
                for m_code, s_val in zip(mol_arr[sel].tolist(), sm.tolist()):
                    for entry in spectra[m_code]:
                        if entry[4] == "H":
                            pad = entry[6] if (pos_mode == "adduct_energy" and entry[6] is not None) else "[M+H]+"
                            for ev, _ in entry[5]:
                                want_pos_k.setdefault((pad, float(ev)), set()).add(s_val)
                        else:
                            for ev, _ in entry[5]:
                                want_neg_k.setdefault((entry[6], float(ev), entry[7]), set()).add(s_val)

                pos_by_k, pstats = _lookup_v2_pos_by_key(pos_stores, pos_sha, want_pos_k)
                neg_by_k, nstats = _lookup_v2_neg_by_key(neg_stores, neg_sha, want_neg_k)
                pos_by_e = {ev: d for (ad, ev), d in pos_by_k.items() if ad == "[M+H]+"}
                vals = simulated.routed_cosines(
                    mol_arr[sel], sm, spectra, pos_by_e, {},
                    processes=args.processes, metric="hybrid", metric_scope="all",
                    neg_sims_by_key=neg_by_k,
                    pos_sims_by_key=pos_by_k if pos_mode == "adduct_energy" else None,
                )
                raw = np.full(len(mol_arr), np.nan, np.float64)
                raw[sel] = vals
                total = ((df_pack["pfs"].to_numpy(np.float64) + np.nan_to_num(C_WEIGHT * raw, nan=0.0)) + df_pack["frag"].to_numpy(np.float64)) + df_pack["ana"].to_numpy(np.float64)
                perm, _ = score.order(mol_arr, total, fr, lib_fmax, score.CUTOFF)
                p_fast, _ = _places_rr(perm, mol_arr, keys, molecules, accepted, pop.index)

                mismatches = []
                for mid, grp in r_stage.sort_values(["molecule_id", "rank"]).groupby("molecule_id", sort=False):
                    acc = accepted.get(mid, ())
                    p_st = next((i + 1 for i, k in enumerate(grp.key.tolist()) if k in acc), np.nan)
                    p_fa = p_fast.loc[mid]
                    if not (np.isnan(p_st) and np.isnan(p_fa)) and p_st != p_fa:
                        mismatches.append((mid, p_st, p_fa))
                if mismatches:
                    raise AssertionError(f"Parity mismatch on {ds} ({pos_mode}): {len(mismatches)} mismatches, first={mismatches[:3]}")
                log(
                    f"[verify-stage] 100% EXACT top-25 rank parity on {ds} ({len(pop)} mols, pos_mode={pos_mode}, "
                    f"pos_store={pstats}, neg_store={nstats})!"
                )
    finally:
        shutil.rmtree(verify_root, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------- main eval

def cmd_eval(args: argparse.Namespace) -> None:
    if args.external and not args.variants:
        raise SystemExit("Refusing --external without explicit locked --variants list!")

    datasets = list(EXTERNAL_DATASETS) if args.external else list(DEV_DATASETS)
    if args.variants:
        vnames = list(args.variants)
        # Ensure anchor baselines are included for paired deltas
        for req in ("B0_release_0425", "B1_v1_mrghyb_ae_ts", "T0_v1_mrghyb_ae_ts"):
            has_model = any(VARIANTS[v]["model"] == VARIANTS[req]["model"] for v in vnames)
            if has_model and req not in vnames:
                vnames = [req] + vnames
    else:
        vnames = list(VARIANTS.keys())

    pos_v2_ckpt = Path(args.pos_v2_ckpt).resolve()
    neg_v2_ckpt = Path(args.neg_v2_ckpt).resolve()
    pos_v2_sha = sha256(pos_v2_ckpt)
    neg_v2_sha = sha256(neg_v2_ckpt)
    pos_v2_dirs = [Path(p).resolve() for p in args.pos_v2_store]
    neg_v2_dirs = [Path(p).resolve() for p in args.neg_v2_store]
    pos_v1_sha = sha256(CKPT_S3_V1)

    ref = Reference()
    need_v1_neg = any(VARIANTS[v]["neg_ver"] == "v1" for v in vnames)
    v1_neg_master = _load_v1_neg_master() if need_v1_neg else {}

    frames: dict[str, pd.DataFrame] = {}
    hit_stats: dict[str, dict] = {}

    for ds in datasets:
        t0 = time.time()
        need_models = sorted({VARIANTS[v]["model"] for v in vnames})
        packs = {m: pq.read_table(EXP0_BUILD / "packs" / m / f"{ds}.parquet").to_pandas() for m in need_models}
        inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]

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

        # Release GLACIER sims (for negative fallback if any variant uses release)
        raw_rel = [Path(d) for d in inp["simulations"]] + [EXTRA_GLACIER_STORE, EXP0_BUILD / "release_glacier_cache" / "MH_35eV"]
        rel_dirs = [d for d in dict.fromkeys(raw_rel) if d.is_dir()]
        rel_sha = W.COMBINER["ranker-glacier"]["glacier_sha256"]
        rel_sims = simulated.store_lookup(rel_dirs, neg_smis, glacier_sha256=rel_sha, adduct="[M+H]+", energy=35.0, instrument="QTOF")
        for s in neg_smis - set(rel_sims):
            rel_sims[s] = (np.zeros(0, np.float64), np.zeros(0, np.float64))

        # Shipped v1 positive s3_arm3 stores
        v1_pos_sims: dict[float, dict] = {}
        if any(VARIANTS[v]["pos_ver"] == "v1" for v in vnames) and pos_smis:
            need_es = {35.0} if ds == "gnps_timstof_stress" else {20.0, 35.0, 40.0, 60.0, 80.0}
            for ev in sorted(need_es):
                etag = f"e{int(round(ev))}"
                dirs = [W1_BUILD / "stores" / "s3_arm3" / "timsTOF" / etag]
                got = simulated.store_lookup(dirs, pos_smis, glacier_sha256=pos_v1_sha, adduct="[M+H]+", energy=ev, instrument="timsTOF")
                miss = pos_smis - set(got)
                if miss:
                    raise RuntimeError(f"[{ds}/s3_arm3_v1/{ev}eV] missing {len(miss):,} pos SMILES from {dirs}")
                v1_pos_sims[ev] = got

        gs_map = {s: normalize_smiles(s) for s in neg_smis} if need_v1_neg else {}

        # Population, answers, RDKit class/MW tags
        pop = catalog.population(ds)
        pop = pop[pop.in_primary_denominator].set_index("case_id")
        if (not args.external) and ds in ("public_natural_products", "gnps_timstof_stress"):
            tr = pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)
            pop = pop[~tr]
        ans_df = catalog.answers(ds)
        accepted = ans_df.groupby("case_id").metric_key.agg(set).to_dict()
        ans_smi: dict[str, str] = {}
        smi_col = "answer_smiles" if "answer_smiles" in ans_df.columns else "smiles"
        for row in ans_df.itertuples(index=False):
            cid = str(row.case_id)
            if cid not in ans_smi:
                sv = getattr(row, smi_col, None)
                if isinstance(sv, str) and sv:
                    ans_smi[cid] = sv

        df_res = pd.DataFrame(index=pop.index)
        df_res["dataset"] = ds
        df_res["trained_on"] = pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)
        df_res["reachable"] = pop.structure_availability.eq("independently_available")
        df_res["no_reference_left"] = pop.n_target_references_surviving.fillna(0) == 0
        df_res["pubchem_only"] = pop.pubchem_only
        df_res["has_pos"] = df_res.index.isin(pos_mols)
        df_res["has_neg"] = df_res.index.isin(neg_mols)
        df_res["polarity"] = np.where(
            df_res["has_pos"] & df_res["has_neg"], "both",
            np.where(df_res["has_pos"], "pos_only", np.where(df_res["has_neg"], "neg_only", "other")),
        )
        cls_rows = [V2.classify_structure(ans_smi.get(str(mid), "")) for mid in df_res.index]
        df_res["steroid_terpene"] = [c["is_steroid_terpene"] for c in cls_rows]
        df_res["lipid"] = [c["is_lipid"] for c in cls_rows]
        df_res["flavonoid"] = [c["is_flavonoid"] for c in cls_rows]
        df_res["glycoside"] = [c["is_glycoside"] for c in cls_rows]
        df_res["cho_only"] = [c["cho_only"] for c in cls_rows]
        df_res["high_mw"] = [c["is_high_mw"] for c in cls_rows]
        df_res["exact_mw"] = [c["exact_mw"] for c in cls_rows]

        # Precompute library match vectors per model x (twins, noref) x (legacy, fmax_ent)
        model_prep = {}
        for mname, dfp in packs.items():
            mols = sorted(dfp["molecule_id"].unique().tolist())
            mp = {m: i for i, m in enumerate(mols)}
            mol_arr = dfp["molecule_id"].map(mp).to_numpy(np.int64)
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
            model_prep[mname] = (dfp, mols, mol_arr, keys, fr, libs, {}, {}, {})

        extra_cols = {}
        ds_hits: dict[str, dict] = {}
        for vname in vnames:
            cfg = VARIANTS[vname]
            mname = cfg["model"]
            dfp, mols, mol_arr, keys, fr, libs, sp_cache, pos_cache, neg_cache = model_prep[mname]
            in_short = dfp["in_shortlist"].to_numpy(bool)

            # Apples-to-apples GNPS null CE rule (matches Wave 1 s3_arm3 store)
            null_pol = "35ev" if (ds == "gnps_timstof_stress" and cfg["null_policy"] == "merge204060") else cfg["null_policy"]

            if cfg["pos_ver"] == "release" and cfg["neg_ver"] == "release":
                total = dfp["score_release"].to_numpy(np.float64)
            else:
                sp_key = (bool(cfg["energy_match"]), null_pol, cfg["pos_mode"], cfg["neg_mode"], cfg["neg_inst"])
                if sp_key not in sp_cache:
                    sp_cache[sp_key] = _query_spectra_v2(
                        ds, Path(inp["spectra"]), mols,
                        bool(cfg["energy_match"]), null_pol, cfg["pos_mode"], cfg["neg_mode"], cfg["neg_inst"],
                    )
                spectra = sp_cache[sp_key]
                has = np.zeros(len(mols), bool)
                has[list(spectra)] = True
                sel = np.flatnonzero(in_short & has[mol_arr])
                sm = dfp["smiles"].to_numpy(object)[sel]

                # Positive simulations
                pos_by_e: dict[float, dict] = {}
                pos_by_k: dict[tuple[str, float], dict] | None = None
                if cfg["pos_ver"] == "v1":
                    pos_by_e = v1_pos_sims
                else:
                    pk_id = (cfg["pos_ver"], cfg["pos_mode"], null_pol, bool(cfg["energy_match"]))
                    if pk_id not in pos_cache:
                        want_pos_k: dict[tuple[str, float], set[str]] = {}
                        for m_code, s_val in zip(mol_arr[sel].tolist(), sm.tolist()):
                            for entry in spectra[m_code]:
                                if entry[4] == "H":
                                    pad = entry[6] if (cfg["pos_mode"] == "adduct_energy" and entry[6] is not None) else "[M+H]+"
                                    for ev, _ in entry[5]:
                                        want_pos_k.setdefault((pad, float(ev)), set()).add(s_val)
                        pbk, pstat = _lookup_v2_pos_by_key(pos_v2_dirs, pos_v2_sha, want_pos_k)
                        pos_cache[pk_id] = pbk
                        ds_hits[f"pos_{cfg['pos_mode']}_{null_pol}"] = pstat
                    pbk = pos_cache[pk_id]
                    pos_by_e = {ev: d for (ad, ev), d in pbk.items() if ad == "[M+H]+"}
                    pos_by_k = pbk if cfg["pos_mode"] == "adduct_energy" else None

                # Negative simulations
                neg_by_k = None
                if cfg["neg_mode"] is not None:
                    nk_id = (cfg["neg_ver"], cfg["neg_mode"], cfg["neg_inst"])
                    if nk_id not in neg_cache:
                        want_neg_k: dict[tuple[str, float, str], set[str]] = {}
                        for m_code, s_val in zip(mol_arr[sel].tolist(), sm.tolist()):
                            for entry in spectra[m_code]:
                                if entry[4] == "N":
                                    for ev, _ in entry[5]:
                                        want_neg_k.setdefault((entry[6], float(ev), entry[7]), set()).add(s_val)
                        if cfg["neg_ver"] == "v1":
                            nbk, nstat = _build_neg_v1_by_key(want_neg_k, v1_neg_master, gs_map)
                        else:
                            nbk, nstat = _lookup_v2_neg_by_key(neg_v2_dirs, neg_v2_sha, want_neg_k)
                        neg_cache[nk_id] = nbk
                        ds_hits[f"neg_{cfg['neg_ver']}_{cfg['neg_mode']}_{cfg['neg_inst']}"] = nstat
                    neg_by_k = neg_cache[nk_id]

                vals = simulated.routed_cosines(
                    mol_arr[sel], sm, spectra, pos_by_e, rel_sims,
                    processes=args.processes, metric=cfg["metric"], metric_scope=cfg["metric_scope"],
                    neg_sims_by_key=neg_by_k, pos_sims_by_key=pos_by_k,
                )
                raw = np.full(len(mol_arr), np.nan, np.float64)
                raw[sel] = vals
                total = ((dfp["pfs"].to_numpy(np.float64) + np.nan_to_num(C_WEIGHT * raw, nan=0.0)) + dfp["frag"].to_numpy(np.float64)) + dfp["ana"].to_numpy(np.float64)

            for cond in LIB_CONDS:
                lib_v = None if cond == "nolib" else libs[cond]
                perm, _ = score.order(mol_arr, total, fr, lib_v, score.CUTOFF)
                p_ser, rr_ser = _places_rr(perm, mol_arr, keys, mols, accepted, df_res.index)
                extra_cols[f"place_{vname}_{cond}"] = p_ser
                extra_cols[f"rr_{vname}_{cond}"] = rr_ser

        df_res = pd.concat([df_res, pd.DataFrame(extra_cols, index=df_res.index)], axis=1)
        frames[ds] = df_res
        hit_stats[ds] = ds_hits
        log(f"[{ds}] evaluated {len(vnames)} variants x 5 library conditions in {time.time() - t0:.1f}s (hits={ds_hits})")

    rng = np.random.default_rng(0)

    def summarize_block(tag: str, d: pd.DataFrame, ref_variant: str, same_cond: bool) -> dict:
        out_t = {}
        for gname, g in _groups_for(tag, d).items():
            if len(g) == 0:
                continue
            out_t[gname] = {}
            for vname in vnames:
                out_t[gname][vname] = {}
                for cond in LIB_CONDS:
                    if same_cond:
                        base_cond = cond
                    else:
                        base_cond = "twins_legacy" if cond == "twins_fmax_ent" else ("noref_legacy" if cond == "noref_fmax_ent" else cond)
                    out_t[gname][vname][cond] = _paired(
                        g, f"rr_{ref_variant}_{base_cond}", f"rr_{vname}_{cond}",
                        f"place_{ref_variant}_{base_cond}", f"place_{vname}_{cond}", rng,
                    )
        return out_t

    tables: dict[str, dict] = {}
    for ref_label, ref_v, same_c in (
        ("vs_release_0425", "B0_release_0425", False),
        ("vs_v1_base", "B1_v1_mrghyb_ae_ts", True),
        ("vs_v1_t2", "T0_v1_mrghyb_ae_ts", True),
    ):
        if ref_v not in vnames:
            continue
        tblock = {ds: summarize_block(ds, d, ref_v, same_c) for ds, d in frames.items()}
        if (not args.external) and len(frames) > 1:
            tblock["dev_unseen_pooled"] = summarize_block("dev_unseen_pooled", pd.concat(list(frames.values())), ref_v, same_c)
            np_keys = [k for k in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products") if k in frames]
            if len(np_keys) > 1:
                tblock["dev_np_unseen_pooled"] = summarize_block("dev_np_unseen_pooled", pd.concat([frames[k] for k in np_keys]), ref_v, same_c)
        tables[ref_label] = tblock

    rec = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "external": bool(args.external),
        "pos_v2_ckpt": str(pos_v2_ckpt),
        "pos_v2_sha256": pos_v2_sha,
        "neg_v2_ckpt": str(neg_v2_ckpt),
        "neg_v2_sha256": neg_v2_sha,
        "datasets": datasets,
        "variants": vnames,
        "hit_stats": hit_stats,
        "tables": tables,
    }
    out_p = Path(args.out_json)
    V2.write_json(rec, out_p)
    log(f"Wrote paired GLACIER v2 evaluation -> {out_p}")

    # Concise stdout highlights (head-to-head vs shipped Wave 1 v1 on t2_cross, or vs_v1_base)
    primary_ref = "vs_v1_t2" if "vs_v1_t2" in tables else ("vs_v1_base" if "vs_v1_base" in tables else "vs_release_0425")
    print(f"\n================ SUMMARY ({primary_ref}) ================")
    for ds, gs in tables[primary_ref].items():
        show_groups = (
            ["all", "unseen_396", "unseen_noref_373", "key172_unseen_noref_annotated", "pubchem201_unseen_noref",
             "key172_pos_only", "key172_neg_only", "pos_only", "neg_only", "unseen_49",
             "class_steroid_terpene", "class_lipid", "class_high_mw"]
            if args.external
            else (
                ["all", "pos_only", "both", "neg_only", "class_steroid_terpene", "class_lipid",
                 "class_flavonoid", "class_glycoside", "class_cho_only", "mw_lt_300", "mw_300_to_500", "mw_ge_500"]
                if ds in ("dev_unseen_pooled", "dev_np_unseen_pooled", "enveda_natural_products")
                else ["all", "pos_only", "neg_only", "class_steroid_terpene", "class_high_mw"]
            )
        )
        print(f"\n=== {ds} ===")
        for gname in show_groups:
            if gname not in gs:
                continue
            vmap = gs[gname]
            n_m = vmap[vnames[0]]["nolib"]["molecules"]
            print(f"  [{gname}] (n={n_m})")
            for vname in vnames:
                rn = vmap[vname]["nolib"]
                rtf = vmap[vname]["twins_fmax_ent"]
                rnf = vmap[vname]["noref_fmax_ent"]
                print(
                    f"    {vname:28s}: nolib={rn['variant']:.4f} ({rn['difference']:+.4f} {rn['interval']} #1:{rn['first_place_base']}->{rn['first_place_variant']}) "
                    f"| tw_fmax={rtf['difference']:+.4f} | nr_fmax={rnf['difference']:+.4f}"
                )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_man = sub.add_parser("prepare-manifests")
    p_man.add_argument("--polarity", choices=("positive", "negative"), required=True)
    p_man.add_argument("--external", action="store_true", default=False)
    p_man.add_argument("--existing-store", nargs="*", default=None)
    p_man.add_argument("--gnps-35ev-only", action="store_true", default=True)
    p_man.add_argument("--no-gnps-35ev-only", dest="gnps_35ev_only", action="store_false")
    p_man.add_argument("--include-pos-adducts", action="store_true", default=True)
    p_man.add_argument("--include-auto-inst", action="store_true", default=True)
    p_man.add_argument("--out", required=True)

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--pos-v2-ckpt", required=True)
    p_ev.add_argument("--pos-v2-store", nargs="+", required=True)
    p_ev.add_argument("--neg-v2-ckpt", required=True)
    p_ev.add_argument("--neg-v2-store", nargs="+", required=True)
    p_ev.add_argument("--external", action="store_true", default=False)
    p_ev.add_argument("--variants", nargs="+", default=None)
    p_ev.add_argument("--processes", type=int, default=16)
    p_ev.add_argument("--out-json", required=True)

    p_ver = sub.add_parser("verify-stage")
    p_ver.add_argument("--pos-v2-ckpt", required=True)
    p_ver.add_argument("--pos-v2-store", nargs="+", required=True)
    p_ver.add_argument("--neg-v2-ckpt", required=True)
    p_ver.add_argument("--neg-v2-store", nargs="+", required=True)
    p_ver.add_argument("--processes", type=int, default=16)

    args = ap.parse_args(argv)
    if args.cmd == "prepare-manifests":
        cmd_prepare_manifests(args)
    elif args.cmd == "eval":
        cmd_eval(args)
    elif args.cmd == "verify-stage":
        cmd_verify_stage(args)


if __name__ == "__main__":
    main()
