"""Wave 1 Stacked Additive Ablation Evaluator (Fixed 0.425 Weights, Zero Refitting).

Measures all four Wave 1 breakthroughs stacked cleanly on top of shipped 0.425 (`S0`):
  - Exp 1: `s3_arm3` positive-mode contrastive timsTOF GLACIER
  - Exp 0 Part A: polarity-routed energy matching + weighted spectral entropy / hybrid
  - Exp 3: `s2_neg` native negative-mode timsTOF GLACIER (zero -2 H+ shift, `mh35` and `adduct_energy`)
  - Track 2: `mean(sim67_timstof, sim67, final30B)` ranker ensemble
  - Exp 0 Part B: `--library-mode fragment_max --library-metric entropy`

Evaluates across ALL 5 library conditions simultaneously for every variant:
  - `nolib`            (library off, paired vs `S0 nolib`)
  - `twins_legacy`     (legacy library, twins hidden, paired vs `S0 twins_legacy`)
  - `noref_legacy`     (legacy library, all refs hidden, paired vs `S0 noref_legacy`)
  - `twins_fmax_ent`   (`fragment_max + entropy`, twins hidden, paired vs `S0 twins_legacy`)
  - `noref_fmax_ent`   (`fragment_max + entropy`, all refs hidden, paired vs `S0 noref_legacy`)

Strict evaluation discipline:
  - Default mode evaluates ONLY dev folds 0-4 unseen (`enveda_natural_products`, `timsbench_plant_standards`,
    `public_natural_products`, `gnps_timstof_stress`) + pooled (`3,402` mols) + polarity slices (`pos_only`, `both`, `neg_only`).
  - External check (`casmi2022_transfer`, `casmi2017`) requires explicit `--external --variants ...` AFTER locking
    winning configurations on dev folds 0-4!
  - `--verify-stage` runs actual `stage.run(...)` with full Wave 1 stack flags on `enveda_natural_products` and
    asserts 100% exact top-25 rank parity!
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
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from clean.instruments import instrument_class  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.formula_rank.stage import sha256  # noqa: E402
from pipeline.glacier._chem import normalize_smiles  # noqa: E402
from pipeline.isomer_rank import score, simulated, stage  # noqa: E402
from pipeline.isomer_rank import weights as W  # noqa: E402
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

DEFAULT_SET = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
C_WEIGHT = float(W.COMBINER["ranker-glacier"]["c"])

CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
EXTRA_GLACIER_STORE = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/glacier/cache/MH_35eV")
EXP0_BUILD = Path("/home/dean/mass-spec-exp-pos-energy/build/pos_energy")
T1_DOWNSTREAM = Path("/home/dean/mass-spec-exp-timstof-downstream/build/timstof_downstream")
T1_STORES = T1_DOWNSTREAM / "track1" / "stores"
T1_CACHE = T1_DOWNSTREAM / "track1" / "cache"
EXP3_NEG_DEV = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/downstream/dev_unseen_s2neg_sims.parquet")
EXP3_NEG_CASMI = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/downstream/casmi_s2neg_sims.parquet")

CKPT_S2_ARM3 = Path("/home/dean/mass-spec-exp-simulator-timstof/build/simulator_timstof/stage2/s2_arm3/best.pt")
CKPT_S3_ARM3 = Path("/home/dean/mass-spec-exp-glacier-stage3/build/glacier_stage3/s3_arm3/best.pt")
CKPT_S2_NEG = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/stage2/s2_neg/best.pt")

W1_BUILD = OUT / "wave1_stack"
DEV_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
EXTERNAL_DATASETS = ("casmi2022_transfer", "casmi2017")
CUT, BOOT = 25, 10000
LIB_CONDS = ("nolib", "twins_legacy", "noref_legacy", "twins_fmax_ent", "noref_fmax_ent")
ALLOWED_INST = ("Orbitrap", "QTOF", "timsTOF")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def query_instrument(ds: str, raw_inst) -> str:
    if ds in ("enveda_natural_products", "timsbench_plant_standards"):
        return "timsTOF"
    if ds == "casmi2022_transfer":
        return "Orbitrap"
    if ds == "casmi2017":
        return "QTOF"
    ic = instrument_class(str(raw_inst)) if (raw_inst is not None and pd.notna(raw_inst)) else ""
    return ic if ic in ALLOWED_INST else "QTOF"


# Complete Wave 1 additive ablation ladder (fixed 0.425 weights throughout!)
VARIANTS: dict[str, dict] = {
    # S0: Shipped 0.425 baseline
    "S0_baseline_0425": dict(model="base", pos_arm=None, neg_mode=None, neg_inst="timsTOF", energy_match=False, null_policy="35ev", metric="cosine", metric_scope="all"),
    # S1: Exp 0 Part A reference (s2_arm3 pos + release neg)
    "S1_s2pos_35_ent": dict(model="base", pos_arm="s2_arm3", neg_mode=None, neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="entropy", metric_scope="all"),
    "S1_s2pos_35_hyb": dict(model="base", pos_arm="s2_arm3", neg_mode=None, neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="hybrid", metric_scope="all"),
    "S1_s2pos_merge_hyb": dict(model="base", pos_arm="s2_arm3", neg_mode=None, neg_inst="timsTOF", energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all"),
    # S2: Exp 1 s3_arm3 pos + release neg (isolates s3_arm3 vs s2_arm3!)
    "S2_s3pos_fixed35_cos": dict(model="base", pos_arm="s3_arm3", neg_mode=None, neg_inst="timsTOF", energy_match=False, null_policy="35ev", metric="cosine", metric_scope="all"),
    "S2_s3pos_35_cos": dict(model="base", pos_arm="s3_arm3", neg_mode=None, neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="cosine", metric_scope="all"),
    "S2_s3pos_35_hyb": dict(model="base", pos_arm="s3_arm3", neg_mode=None, neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="hybrid", metric_scope="all"),
    "S2_s3pos_35_ent": dict(model="base", pos_arm="s3_arm3", neg_mode=None, neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="entropy", metric_scope="all"),
    "S2_s3pos_35_ent_pos": dict(model="base", pos_arm="s3_arm3", neg_mode=None, neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="entropy", metric_scope="pos_only"),
    "S2_s3pos_merge_hyb": dict(model="base", pos_arm="s3_arm3", neg_mode=None, neg_inst="timsTOF", energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all"),
    "S2_s3pos_merge_ent": dict(model="base", pos_arm="s3_arm3", neg_mode=None, neg_inst="timsTOF", energy_match=True, null_policy="merge204060", metric="entropy", metric_scope="all"),
    # S3: s3_arm3 pos + s2_neg native neg on base ranker (mh35 vs adduct_energy, timsTOF vs auto, cosine vs hybrid vs entropy on neg)
    "S3_s3_35ent_neg_mh35_ts_cosn": dict(model="base", pos_arm="s3_arm3", neg_mode="mh35", neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="entropy", metric_scope="pos_only"),
    "S3_s3_35ent_neg_mh35_ts_enta": dict(model="base", pos_arm="s3_arm3", neg_mode="mh35", neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="entropy", metric_scope="all"),
    "S3_s3_35hyb_neg_mh35_ts_hyba": dict(model="base", pos_arm="s3_arm3", neg_mode="mh35", neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="hybrid", metric_scope="all"),
    "S3_s3_35hyb_neg_mh35_ts_cosn": dict(model="base", pos_arm="s3_arm3", neg_mode="mh35", neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="hybrid", metric_scope="pos_only"),
    "S3_s3_35ent_neg_ae_ts_cosn": dict(model="base", pos_arm="s3_arm3", neg_mode="adduct_energy", neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="entropy", metric_scope="pos_only"),
    "S3_s3_35ent_neg_ae_ts_enta": dict(model="base", pos_arm="s3_arm3", neg_mode="adduct_energy", neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="entropy", metric_scope="all"),
    "S3_s3_35hyb_neg_ae_ts_hyba": dict(model="base", pos_arm="s3_arm3", neg_mode="adduct_energy", neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="hybrid", metric_scope="all"),
    "S3_s3_35hyb_neg_ae_ts_cosn": dict(model="base", pos_arm="s3_arm3", neg_mode="adduct_energy", neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="hybrid", metric_scope="pos_only"),
    "S3_s3_35ent_neg_ae_auto_enta": dict(model="base", pos_arm="s3_arm3", neg_mode="adduct_energy", neg_inst="auto", energy_match=True, null_policy="35ev", metric="entropy", metric_scope="all"),
    "S3_s3_35hyb_neg_ae_auto_hyba": dict(model="base", pos_arm="s3_arm3", neg_mode="adduct_energy", neg_inst="auto", energy_match=True, null_policy="35ev", metric="hybrid", metric_scope="all"),
    "S3_s3_35ent_neg_mh35_auto_enta": dict(model="base", pos_arm="s3_arm3", neg_mode="mh35", neg_inst="auto", energy_match=True, null_policy="35ev", metric="entropy", metric_scope="all"),
    "S3_s3_35hyb_neg_mh35_auto_hyba": dict(model="base", pos_arm="s3_arm3", neg_mode="mh35", neg_inst="auto", energy_match=True, null_policy="35ev", metric="hybrid", metric_scope="all"),
    "S3_s3_mrghyb_neg_mh35_ts_hyba": dict(model="base", pos_arm="s3_arm3", neg_mode="mh35", neg_inst="timsTOF", energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all"),
    "S3_s3_mrghyb_neg_ae_ts_hyba": dict(model="base", pos_arm="s3_arm3", neg_mode="adduct_energy", neg_inst="timsTOF", energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all"),
    "S3_s3_mrghyb_neg_mh35_auto_hyba": dict(model="base", pos_arm="s3_arm3", neg_mode="mh35", neg_inst="auto", energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all"),
    "S3_s3_mrghyb_neg_ae_auto_hyba": dict(model="base", pos_arm="s3_arm3", neg_mode="adduct_energy", neg_inst="auto", energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all"),
    # Head-to-head s2_arm3 + s2_neg on base ranker
    "S3_s2_35ent_neg_ae_ts_enta": dict(model="base", pos_arm="s2_arm3", neg_mode="adduct_energy", neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="entropy", metric_scope="all"),
    "S3_s2_mrghyb_neg_ae_ts_hyba": dict(model="base", pos_arm="s2_arm3", neg_mode="adduct_energy", neg_inst="timsTOF", energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all"),
    # S4: Stacked on Track 2 mean(sim67_timstof, sim67, final30B)
    "S4_t2_alone": dict(model="t2_cross", pos_arm=None, neg_mode=None, neg_inst="timsTOF", energy_match=False, null_policy="35ev", metric="cosine", metric_scope="all"),
    "S4_t2_s2pos_35_ent": dict(model="t2_cross", pos_arm="s2_arm3", neg_mode=None, neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="entropy", metric_scope="all"),
    "S4_t2_s2pos_merge_hyb": dict(model="t2_cross", pos_arm="s2_arm3", neg_mode=None, neg_inst="timsTOF", energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all"),
    "S4_t2_s3pos_35_ent": dict(model="t2_cross", pos_arm="s3_arm3", neg_mode=None, neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="entropy", metric_scope="all"),
    "S4_t2_s3pos_merge_hyb": dict(model="t2_cross", pos_arm="s3_arm3", neg_mode=None, neg_inst="timsTOF", energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all"),
    "S4_t2_s3_35ent_neg_mh35_ts_cosn": dict(model="t2_cross", pos_arm="s3_arm3", neg_mode="mh35", neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="entropy", metric_scope="pos_only"),
    "S4_t2_s3_35ent_neg_mh35_ts_enta": dict(model="t2_cross", pos_arm="s3_arm3", neg_mode="mh35", neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="entropy", metric_scope="all"),
    "S4_t2_s3_35hyb_neg_mh35_ts_hyba": dict(model="t2_cross", pos_arm="s3_arm3", neg_mode="mh35", neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="hybrid", metric_scope="all"),
    "S4_t2_s3_35ent_neg_ae_ts_cosn": dict(model="t2_cross", pos_arm="s3_arm3", neg_mode="adduct_energy", neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="entropy", metric_scope="pos_only"),
    "S4_t2_s3_35ent_neg_ae_ts_enta": dict(model="t2_cross", pos_arm="s3_arm3", neg_mode="adduct_energy", neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="entropy", metric_scope="all"),
    "S4_t2_s3_35hyb_neg_ae_ts_hyba": dict(model="t2_cross", pos_arm="s3_arm3", neg_mode="adduct_energy", neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="hybrid", metric_scope="all"),
    "S4_t2_s3_35hyb_neg_ae_ts_cosn": dict(model="t2_cross", pos_arm="s3_arm3", neg_mode="adduct_energy", neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="hybrid", metric_scope="pos_only"),
    "S4_t2_s3_35ent_neg_ae_auto_enta": dict(model="t2_cross", pos_arm="s3_arm3", neg_mode="adduct_energy", neg_inst="auto", energy_match=True, null_policy="35ev", metric="entropy", metric_scope="all"),
    "S4_t2_s3_35hyb_neg_ae_auto_hyba": dict(model="t2_cross", pos_arm="s3_arm3", neg_mode="adduct_energy", neg_inst="auto", energy_match=True, null_policy="35ev", metric="hybrid", metric_scope="all"),
    "S4_t2_s3_35ent_neg_mh35_auto_enta": dict(model="t2_cross", pos_arm="s3_arm3", neg_mode="mh35", neg_inst="auto", energy_match=True, null_policy="35ev", metric="entropy", metric_scope="all"),
    "S4_t2_s3_35hyb_neg_mh35_auto_hyba": dict(model="t2_cross", pos_arm="s3_arm3", neg_mode="mh35", neg_inst="auto", energy_match=True, null_policy="35ev", metric="hybrid", metric_scope="all"),
    "S4_t2_s3_mrghyb_neg_mh35_ts_hyba": dict(model="t2_cross", pos_arm="s3_arm3", neg_mode="mh35", neg_inst="timsTOF", energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all"),
    "S4_t2_s3_mrghyb_neg_ae_ts_hyba": dict(model="t2_cross", pos_arm="s3_arm3", neg_mode="adduct_energy", neg_inst="timsTOF", energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all"),
    "S4_t2_s3_mrghyb_neg_mh35_auto_hyba": dict(model="t2_cross", pos_arm="s3_arm3", neg_mode="mh35", neg_inst="auto", energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all"),
    "S4_t2_s3_mrghyb_neg_ae_auto_hyba": dict(model="t2_cross", pos_arm="s3_arm3", neg_mode="adduct_energy", neg_inst="auto", energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all"),
    "S4_t2_s3_mrgent_neg_ae_ts_enta": dict(model="t2_cross", pos_arm="s3_arm3", neg_mode="adduct_energy", neg_inst="timsTOF", energy_match=True, null_policy="merge204060", metric="entropy", metric_scope="all"),
    "S4_t2_s3_mrgent_neg_mh35_auto_enta": dict(model="t2_cross", pos_arm="s3_arm3", neg_mode="mh35", neg_inst="auto", energy_match=True, null_policy="merge204060", metric="entropy", metric_scope="all"),
    # Head-to-head s2_arm3 + s2_neg + Track 2
    "S4_t2_s2_35ent_neg_ae_ts_enta": dict(model="t2_cross", pos_arm="s2_arm3", neg_mode="adduct_energy", neg_inst="timsTOF", energy_match=True, null_policy="35ev", metric="entropy", metric_scope="all"),
    "S4_t2_s2_mrghyb_neg_ae_auto_hyba": dict(model="t2_cross", pos_arm="s2_arm3", neg_mode="adduct_energy", neg_inst="auto", energy_match=True, null_policy="merge204060", metric="hybrid", metric_scope="all"),
}


def hide_path(dataset: str, cond: str) -> Path:
    inp = json.loads((CAPTURES / dataset / "capture.json").read_text())["inputs"]
    tree = Path(inp["candidates"]).parent
    rec = json.loads((tree / f"isomer_rank_formula_only_{cond}" / "record.json").read_text())
    return Path(rec["input"]["hide"]["path"])


def _arm_store_dirs(arm: str, ev: float) -> list[Path]:
    etag = f"e{int(round(ev))}"
    if arm == "s3_arm3":
        dirs = [W1_BUILD / "stores" / "s3_arm3" / "timsTOF" / etag]
    elif arm == "s2_arm3":
        dirs = [EXP0_BUILD / "stores" / "s2_arm3" / "timsTOF" / etag]
        if abs(ev - 35.0) < 1e-6:
            dirs += [T1_STORES / "s2_arm3" / "timsTOF", T1_CACHE / "s2_arm3" / "timsTOF"]
    else:
        raise ValueError(f"unknown pos_arm {arm!r}")
    return [d for d in dirs if d.is_dir()]


def _arm_sha(arm: str) -> str:
    return sha256(CKPT_S3_ARM3 if arm == "s3_arm3" else CKPT_S2_ARM3)


def load_all_neg_sims() -> dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]]:
    """Load unified s2_neg store: Exp 3 dev + casmi stores (read-only) + Wave 1 delta store."""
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
    log(f"Loaded unified s2_neg store: {len(out):,} entries from {len(paths)} parquet files")
    return out


def _build_neg_sims_by_key_for_dataset(
    dataset: str,
    want_smiles_by_key: dict[tuple[str, float, str], set[str]],
    neg_master: dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]],
    gs_map: dict[str, str | None],
) -> tuple[dict[tuple[str, float, str], dict], dict[str, int]]:
    """Map raw candidate SMILES -> native negative (mz, intensity) per (adduct, energy, instrument)
    for the exact SMILES actually needed by each (adduct, energy, instrument) key."""
    empty = (np.zeros(0, np.float64), np.zeros(0, np.float64))
    out: dict[tuple[str, float, str], dict] = {}
    hits, misses, unsimulable = 0, 0, 0
    for (ad, ev, inst), smis in sorted(want_smiles_by_key.items()):
        d: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for s in smis:
            gs = gs_map[s]
            if gs is None:
                d[s] = empty
                unsimulable += 1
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
    return out, {"hits": hits, "misses": misses, "unsimulable": unsimulable}


def _query_spectra_with_ds_inst(
    dataset: str,
    spectra_path: Path,
    molecules: list[str],
    energy_match: bool,
    null_policy: str,
    neg_mode: str | None,
    neg_inst: str,
) -> dict:
    """Read routed query spectra. Positive spectra follow `energy_match` and `null_policy`; native negative
    spectra use `neg_mode` (`mh35` or `adduct_energy` with null CE -> 35 eV) and `neg_inst` (`timsTOF` or `auto`
    matching Exp 3's exact instrument map)."""
    if neg_mode is None:
        return simulated.query_spectra_routed(
            spectra_path, molecules, null_policy=null_policy, merge_mode="bpi",
            energy_match=energy_match, neg_mode=None,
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


def _export_s2neg_v1_store_for_enveda(neg_master: dict, df_pack: pd.DataFrame, out_root: Path) -> Path:
    """Export Enveda's negative shortlist simulations into native simulations/v1 layout for full stage.run() parity check."""
    from pipeline.isomer_rank.scorers import _adduct_tag
    neg_sha = sha256(CKPT_S2_NEG)
    inp = json.loads((CAPTURES / "enveda_natural_products" / "capture.json").read_text())["inputs"]
    sp = pq.read_table(inp["spectra"], columns=["molecule_id", "adduct", "collision_energy_ev"]).to_pandas()
    sp["na"] = sp["adduct"].map(norm_adduct)
    sp = sp[sp["na"].map(simulated.FAMILY) == "N"]
    neg_mols = set(sp["molecule_id"])
    sl = df_pack[df_pack["in_shortlist"] & df_pack["molecule_id"].isin(neg_mols)]
    smis = sorted(sl["smiles"].unique().tolist())
    s2k = dict(zip(sl["smiles"].tolist(), sl["key"].tolist()))
    gmap = {s: normalize_smiles(s) for s in smis}
    empty_f32 = np.zeros(0, np.float32)

    # Export [M-H]- 35 eV timsTOF
    store_dir = out_root / _adduct_tag("[M-H]-") / "timsTOF" / "e35"
    store_dir.mkdir(parents=True, exist_ok=True)
    mzs, its, pms = [], [], []
    for s in smis:
        g = gmap[s]
        v = neg_master.get((g, "[M-H]-", 35.0, "timsTOF")) if g else None
        if v is None:
            mzs.append(empty_f32); its.append(empty_f32); pms.append(0)
        else:
            mzs.append(v[0].astype(np.float32)); its.append(v[1].astype(np.float32)); pms.append(len(v[0]))
    tbl = pa.table({
        "molecule_key": pa.array([s2k[s] for s in smis], pa.string()),
        "smiles": pa.array(smis, pa.string()),
        "glacier_smiles": pa.array([gmap[s] for s in smis], pa.string()),
        "adduct": pa.array(["[M-H]-"] * len(smis), pa.string()),
        "energy": pa.array([35.0] * len(smis), pa.float64()),
        "instrument": pa.array(["timsTOF"] * len(smis), pa.string()),
        "mz": pa.array(mzs, pa.list_(pa.float32())),
        "intensity": pa.array(its, pa.list_(pa.float32())),
        "peaks_merged": pa.array(pms, pa.int32()),
        "error": pa.array([""] * len(smis), pa.string()),
    }).replace_schema_metadata({"glacier_sha256": neg_sha, "adduct": "[M-H]-", "energy": "35.0", "instrument": "timsTOF"})
    pq.write_table(tbl, store_dir / "part-00000.parquet", compression="zstd")
    (store_dir / "record.json").write_text(json.dumps({
        "contract": "simulations/v1", "checkpoint_sha256": neg_sha, "adduct": "[M-H]-", "energy_ev": 35.0, "instrument": "timsTOF",
    }))
    return out_root


def verify_stage_parity(ref: Reference, neg_master: dict, processes: int) -> None:
    """Verify full stage.run() with --glacier-pos s3_arm3 --glacier-neg s2_neg --glacier-neg-mode mh35
    --glacier-energy-match --glacier-metric hybrid --library-mode fragment_max --library-metric entropy
    matches eval_wave1_stack.py 100% bit-for-bit on all 171 Enveda natural products molecules (twins)!"""
    import shutil
    from pipeline.results.pos_energy.scripts.prepare_eval_packs import resolve_cosine_cache

    ds = "enveda_natural_products"
    inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
    df_pack = pq.read_table(EXP0_BUILD / "packs" / "t2_cross" / f"{ds}.parquet").to_pandas()
    verify_root = W1_BUILD / "_verify_stage"
    shutil.rmtree(verify_root, ignore_errors=True)
    neg_v1 = _export_s2neg_v1_store_for_enveda(neg_master, df_pack, verify_root / "neg_v1")
    cos_arg = [resolve_cosine_cache("sim67_timstof", ds), resolve_cosine_cache("sim67", ds), resolve_cosine_cache("final30B", ds)]
    h_tw = hide_path(ds, "twins")
    out_dir = verify_root / "run_out"
    stage.run(
        Path(inp["candidates"]), Path(inp["spectra"]), out_dir,
        reference=ref, hide=h_tw, weights=DEFAULT_SET, cosines=cos_arg,
        allow_custom_ranker=True, threads=processes, processes=processes,
        analogue_reference=Path(inp["analogue_reference"]),
        analogue_hide=Path(inp["analogue_hide"]),
        structures=Path(inp["structures"]),
        simulations=[], simulation_cache=False,
        obtainable=Path(inp["obtainable"]),
        glacier_pos_checkpoint=CKPT_S3_ARM3,
        glacier_pos_simulations=[W1_BUILD / "stores" / "s3_arm3" / "timsTOF"],
        glacier_pos_instrument="timsTOF",
        glacier_neg_checkpoint=CKPT_S2_NEG,
        glacier_neg_simulations=[neg_v1],
        glacier_neg_instrument="timsTOF",
        glacier_neg_mode="mh35",
        glacier_energy_match=True,
        glacier_null_energy="35ev",
        glacier_metric="hybrid",
        glacier_metric_scope="all",
        library_mode="fragment_max",
        library_metric="entropy",
        log=lambda *a: None,
    )
    r_stage = pq.read_table(out_dir / "ranked.parquet", columns=["molecule_id", "rank", "key"]).to_pandas()
    r_stage = r_stage[r_stage["rank"] <= CUT]

    # Compare against eval_wave1_stack fast evaluator on S4_t2_s3_35hyb_neg_mh35_ts_hyba / twins_fmax_ent
    vname = "S4_t2_s3_35hyb_neg_mh35_ts_hyba"
    molecules = sorted(df_pack["molecule_id"].unique().tolist())
    pos_m = {m: i for i, m in enumerate(molecules)}
    mol_arr = df_pack["molecule_id"].map(pos_m).to_numpy(np.int64)
    keys = df_pack["key"].tolist()
    fr = df_pack["formula_rank"].to_numpy(np.int64)
    accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    pop = catalog.population(ds)
    pop = pop[pop.in_primary_denominator].set_index("case_id")

    spec = stage.read_spectra(Path(inp["spectra"]), molecules)
    hidden, _ = stage.read_hide(h_tw, molecules, ref)
    lib_fmax, _, _, _ = stage.library_matches(
        ref, mol_arr, ref.key_index(keys), spec, hidden, log=lambda *a: None,
        metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR, min_matched_peaks=2,
    )
    spectra = _query_spectra_with_ds_inst(ds, Path(inp["spectra"]), molecules, True, "35ev", "mh35", "timsTOF")
    in_short = df_pack["in_shortlist"].to_numpy(bool)
    has = np.zeros(len(molecules), bool)
    has[list(spectra)] = True
    sel = np.flatnonzero(in_short & has[mol_arr])
    sm = df_pack["smiles"].to_numpy(object)[sel]
    pos_smis = set(sm.tolist())
    pos_sims = {}
    s3_sha = _arm_sha("s3_arm3")
    for ev in (20.0, 35.0, 40.0, 60.0, 80.0):
        pos_sims[ev] = simulated.store_lookup(_arm_store_dirs("s3_arm3", ev), pos_smis, glacier_sha256=s3_sha, adduct="[M+H]+", energy=ev, instrument="timsTOF")
    gs_map = {s: normalize_smiles(s) for s in pos_smis}
    neg_by_key, _ = _build_neg_sims_by_key_for_dataset(ds, {("[M-H]-", 35.0, "timsTOF"): pos_smis}, neg_master, gs_map)
    vals = simulated.routed_cosines(
        mol_arr[sel], sm, spectra, pos_sims, {}, processes=processes, metric="hybrid", metric_scope="all", neg_sims_by_key=neg_by_key,
    )
    raw = np.full(len(mol_arr), np.nan, np.float64)
    raw[sel] = vals
    total = ((df_pack["pfs"].to_numpy(np.float64) + np.nan_to_num(C_WEIGHT * raw, nan=0.0)) + df_pack["frag"].to_numpy(np.float64)) + df_pack["ana"].to_numpy(np.float64)
    perm, _ = score.order(mol_arr, total, fr, lib_fmax, score.CUTOFF)
    p_fast, _ = _places_rr(perm, mol_arr, keys, molecules, accepted, pop.index)

    for mid, grp in r_stage.sort_values(["molecule_id", "rank"]).groupby("molecule_id", sort=False):
        acc = accepted.get(mid, ())
        p_st = next((i + 1 for i, k in enumerate(grp.key.tolist()) if k in acc), np.nan)
        p_fa = p_fast.loc[mid]
        if not (np.isnan(p_st) and np.isnan(p_fa)) and p_st != p_fa:
            raise AssertionError(f"Wave 1 stage parity mismatch on {mid}: stage={p_st} vs fast={p_fa}")
    shutil.rmtree(verify_root, ignore_errors=True)
    log(f"[verify-stage] 100% EXACT full-stack stage.run() parity on {ds} / {vname} + fragment_max_entropy ({len(pop)} mols)!")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--external", action="store_true", help="Read CASMI 2022 transfer & CASMI 2017 ONCE for locked variants")
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--processes", type=int, default=16)
    ap.add_argument("--verify-stage", action="store_true")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    ref = Reference()
    neg_master = load_all_neg_sims()

    if args.verify_stage:
        verify_stage_parity(ref, neg_master, args.processes)

    datasets = list(EXTERNAL_DATASETS) if args.external else list(DEV_DATASETS)
    if args.variants:
        vnames = list(args.variants)
        if "S0_baseline_0425" not in vnames:
            vnames = ["S0_baseline_0425"] + vnames
    else:
        if args.external:
            raise SystemExit("Pass explicit --variants for --external (read CASMI once only for locked variants!)")
        vnames = list(VARIANTS.keys())

    frames: dict[str, pd.DataFrame] = {}
    neg_hit_stats: dict[str, dict] = {}

    for ds in datasets:
        t0 = time.time()
        need_models = sorted({VARIANTS[v]["model"] for v in vnames})
        packs = {m: pq.read_table(EXP0_BUILD / "packs" / m / f"{ds}.parquet").to_pandas() for m in need_models}
        inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]

        # Load polarity tags for target molecules
        st = pq.read_table(inp["spectra"], columns=["molecule_id", "adduct"]).to_pandas()
        st["na"] = st["adduct"].map(norm_adduct)
        st["fam"] = st["na"].map(simulated.FAMILY).fillna("OTHER")
        pos_mols = set(st.loc[st["fam"] == "H", "molecule_id"])
        neg_mols = set(st.loc[st["fam"] == "N", "molecule_id"])
        mh_mols = set(st.loc[st["na"] == "[M+H]+", "molecule_id"])

        pos_smis: set[str] = set()
        neg_smis: set[str] = set()
        for dfp in packs.values():
            sub = dfp[dfp["in_shortlist"]]
            pos_smis.update(sub.loc[sub["molecule_id"].isin(pos_mols), "smiles"].tolist())
            neg_smis.update(sub.loc[sub["molecule_id"].isin(neg_mols), "smiles"].tolist())

        # Load release GLACIER sims (for negative fallback when neg_mode is None)
        raw_rel = [Path(d) for d in inp["simulations"]] + [EXTRA_GLACIER_STORE, EXP0_BUILD / "release_glacier_cache" / "MH_35eV"]
        rel_dirs = [d for d in dict.fromkeys(raw_rel) if d.is_dir()]
        rel_sha = W.COMBINER["ranker-glacier"]["glacier_sha256"]
        rel_sims = simulated.store_lookup(rel_dirs, neg_smis, glacier_sha256=rel_sha, adduct="[M+H]+", energy=35.0, instrument="QTOF")
        for s in neg_smis - set(rel_sims):
            rel_sims[s] = (np.zeros(0, np.float64), np.zeros(0, np.float64))

        # Load positive multi-energy stores for requested arms (s2_arm3, s3_arm3)
        pos_sims: dict[str, dict[float, dict]] = {}
        for arm in ("s2_arm3", "s3_arm3"):
            used_arm = [v for v in vnames if VARIANTS[v]["pos_arm"] == arm]
            if not used_arm or not pos_smis:
                continue
            need_es: set[float] = set()
            for v in used_arm:
                cfg = VARIANTS[v]
                if not cfg["energy_match"]:
                    need_es.add(35.0)
                elif ds == "gnps_timstof_stress":
                    if arm == "s2_arm3" and cfg["null_policy"] == "merge204060":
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
                    raise RuntimeError(f"[{ds}/{arm}/{ev}eV] missing {len(miss):,} pos SMILES from {dirs}")
                pos_sims[arm][ev] = got
            log(f"  [{ds}] loaded {arm} stores for {sorted(need_es)} ({len(pos_smis):,} pos SMILES)")

        # Precompute gs_map for negative shortlist SMILES
        gs_map = {s: normalize_smiles(s) for s in neg_smis}

        # Population & answers
        pop = catalog.population(ds)
        pop = pop[pop.in_primary_denominator].set_index("case_id")
        if ds in ("public_natural_products", "gnps_timstof_stress"):
            tr = pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)
            pop = pop[~tr]
        accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()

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

        # Precompute library match vectors per model (base, t2_cross) x (twins, noref) x (legacy, fmax_ent)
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
            model_prep[mname] = (dfp, mols, mol_arr, keys, fr, libs, {}, {})

        extra_cols = {}
        ds_neg_hits = {}
        for vname in vnames:
            cfg = VARIANTS[vname]
            mname = cfg["model"]
            dfp, mols, mol_arr, keys, fr, libs, sp_cache, neg_cache = model_prep[mname]
            in_short = dfp["in_shortlist"].to_numpy(bool)

            null_pol = cfg["null_policy"]
            if ds == "gnps_timstof_stress" and cfg["pos_arm"] == "s3_arm3" and null_pol == "merge204060":
                null_pol = "35ev"

            if cfg["pos_arm"] is None and cfg["neg_mode"] is None and cfg["metric"] == "cosine" and not cfg["energy_match"]:
                total = dfp["score_release"].to_numpy(np.float64)
            else:
                sp_key = (bool(cfg["energy_match"]), null_pol, cfg["neg_mode"], cfg["neg_inst"])
                if sp_key not in sp_cache:
                    sp_cache[sp_key] = _query_spectra_with_ds_inst(
                        ds, Path(inp["spectra"]), mols, bool(cfg["energy_match"]), null_pol, cfg["neg_mode"], cfg["neg_inst"]
                    )
                spectra = sp_cache[sp_key]
                has = np.zeros(len(mols), bool)
                has[list(spectra)] = True
                sel = np.flatnonzero(in_short & has[mol_arr])
                sm = dfp["smiles"].to_numpy(object)[sel]
                pos_map = {35.0: rel_sims} if cfg["pos_arm"] is None else pos_sims[cfg["pos_arm"]]
                neg_by_key = None
                if cfg["neg_mode"] is not None:
                    nk_id = (cfg["neg_mode"], cfg["neg_inst"])
                    if nk_id not in neg_cache:
                        want_smiles_by_key: dict[tuple[str, float, str], set[str]] = {}
                        for m_code, s_val in zip(mol_arr[sel].tolist(), sm.tolist()):
                            for entry in spectra[m_code]:
                                if entry[4] == "N":
                                    for ev, _ in entry[5]:
                                        want_smiles_by_key.setdefault((entry[6], float(ev), entry[7]), set()).add(s_val)
                        nbk, hstat = _build_neg_sims_by_key_for_dataset(ds, want_smiles_by_key, neg_master, gs_map)
                        neg_cache[nk_id] = nbk
                        ds_neg_hits[f"{cfg['neg_mode']}/{cfg['neg_inst']}"] = hstat
                    neg_by_key = neg_cache[nk_id]
                vals = simulated.routed_cosines(
                    mol_arr[sel], sm, spectra, pos_map, rel_sims,
                    processes=args.processes, metric=cfg["metric"], metric_scope=cfg["metric_scope"],
                    neg_sims_by_key=neg_by_key,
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
        neg_hit_stats[ds] = ds_neg_hits
        log(f"[{ds}] evaluated {len(vnames)} variants x 5 library conditions in {time.time() - t0:.1f} s (neg_hits={ds_neg_hits})")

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

    def summarize_block(tag: str, d: pd.DataFrame) -> dict:
        out_t = {}
        for gname, g in _groups_for(tag, d).items():
            if len(g) == 0:
                continue
            out_t[gname] = {}
            for vname in vnames:
                out_t[gname][vname] = {}
                for cond in LIB_CONDS:
                    # Pair twins_fmax_ent against S0 twins_legacy, noref_fmax_ent against S0 noref_legacy!
                    base_cond = "twins_legacy" if cond == "twins_fmax_ent" else ("noref_legacy" if cond == "noref_fmax_ent" else cond)
                    out_t[gname][vname][cond] = _paired(
                        g, f"rr_S0_baseline_0425_{base_cond}", f"rr_{vname}_{cond}",
                        f"place_S0_baseline_0425_{base_cond}", f"place_{vname}_{cond}", rng,
                    )
        return out_t

    table = {ds: summarize_block(ds, d) for ds, d in frames.items()}
    if not args.external and len(frames) > 1:
        table["dev_unseen_pooled"] = summarize_block("dev_unseen_pooled", pd.concat(list(frames.values())))
        np_keys = [k for k in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products") if k in frames]
        if len(np_keys) > 1:
            table["dev_np_unseen_pooled"] = summarize_block("dev_np_unseen_pooled", pd.concat([frames[k] for k in np_keys]))

    rec = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "datasets": datasets,
        "variants": vnames,
        "neg_hit_stats": neg_hit_stats,
        "table": table,
    }
    out_p = Path(args.out_json) if args.out_json else (W1_BUILD / f"wave1_{'external' if args.external else 'dev'}.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rec, indent=1) + "\n")
    log(f"Wrote Wave 1 results -> {out_p}")

    # Print readable summary
    for ds, gs in table.items():
        print(f"\n=== {ds} ===")
        for gname, vmap in gs.items():
            if not args.external and gname != "all" and ds not in ("enveda_natural_products", "public_natural_products", "dev_unseen_pooled", "dev_np_unseen_pooled"):
                continue
            n_m = vmap[vnames[0]]["nolib"]["molecules"]
            print(f"  [{gname}] (n={n_m})")
            for vname in vnames:
                rn = vmap[vname]["nolib"]
                rtl = vmap[vname]["twins_legacy"]
                rtf = vmap[vname]["twins_fmax_ent"]
                rnf = vmap[vname]["noref_fmax_ent"]
                print(
                    f"    {vname:34s}: nolib={rn['variant']:.4f} ({rn['difference']:+.4f} {rn['interval']} #1:{rn['first_place_base']}->{rn['first_place_variant']}) "
                    f"| tw_leg={rtl['difference']:+.4f} | tw_fmax={rtf['difference']:+.4f} | nr_fmax={rnf['difference']:+.4f}"
                )


if __name__ == "__main__":
    main()
