"""Phase 0 of SCARF-timsTOF-HiCE-MS3 (Deep Research Idea #16): what could a PERFECT simulator give through the stack?
CPU only, 0 compute units. Reads no CASMI file. Builds, trains, installs and downloads nothing.

EVERY READING OF PART (b) IS AN ORACLE: it uses the answer's label on purpose. No number here is the result of a model.

The idea: port the MIT-licensed SCARF simulator (ms-pred), train it NIST-free on timsTOF spectra, the MultiMS2 20/40/60
eV ladders and the MSnLib MS3 trees, and score the top-100 candidates with it. Before anything is built, this script
measures the ceiling of the simulated-spectrum channel of the shipped stack `wave_d_s4_t1a` (routed timsTOF GLACIER v2,
hybrid similarity 0.5 cosine + 0.5 weighted entropy, ICEBERG as the backfill, combiner_v2 with locked weights), on the
development folds 0 to 4 of the frozen dev04 cube (fold `external_check` left out).

  (a) The channel today, on np_cho, np_0_4, enveda_0_4, timsbench: the share of molecules with a GLACIER v2 score, with
      the ICEBERG backfill, with neither; the channel's OWN reciprocal rank of the answer (the molecule's shortlist
      ordered by the channel alone: GLACIER v2 where finite, else 1.2003 x ICEBERG as combiner_v2 backfills it, missing
      rows filled with the molecule's minimum as combiner_v2 fills them, ties by the cube's row order; MRR@25, an answer
      outside the shortlist or a molecule without the channel reads 0), overall and split by the query's collision
      energy (the mean over the molecule's query spectra of each spectrum's mean positive energy: up to 25 eV, 25 to
      45, above 45, unknown) and by the answer's neutral mass (up to 350 Da, 350 to 500, above 500). The stack's own
      reading (frozen baseline wave_d_s4_t1a, noref and nolib) beside it. Rule written before the run: a bucket
      "collapses" when its channel MRR is at least 0.05 under the pooled other known buckets of the slice with the 95%
      interval of the difference (unpaired bootstrap, 10,000 draws) under zero.

  (b) The oracle. A perfect simulator returns, for a candidate, the spectrum a real measurement of it would give. For
      the answer we know such a spectrum when the answer has another real spectrum than the query acquisition and its
      copies: the evaluation's `twins` references (`hide_noref` rows of the molecule, the answer's own reference
      spectra, minus its `hide_twins` rows, the copies of the query acquisition). For each comparable query spectrum of
      the channel the oracle takes a twins reference of the SAME adduct (so the same polarity), preferring the query's
      instrument class, then the nearest collision energy (the reference's mean positive energy against the query's;
      for a query of unknown energy, against the energy the shipped channel assumes: the weighted mean of its energy
      plan), then the lowest reference row. The similarity is the shipped channel's own function: for GLACIER v2
      `setrank.rich_spectrum_metrics` (the function the cube's `g2_hybrid` was built with: 0.5 cosine + 0.5 weighted
      spectral entropy, the query's cut, the 100 strongest reference peaks below it, one-to-one matching within
      max(0.01 Da, 15 ppm)), for the ICEBERG backfill `simulated.spectrum_similarity` hybrid 0.5 (the function of
      iceberg.scorer). Only the ANSWER's value changes; every other candidate keeps its value.
        - A GLACIER molecule whose comparable spectra are only partly covered keeps, for an uncovered spectrum, GLACIER
          v2's own similarity, recomputed from a fresh CPU simulation with the shipped checkpoints (the dev stores the
          cube was built from are no longer on this box). An ICEBERG-backfill molecule is covered only when every one of
          its ICEBERG-comparable spectra is covered (no ICEBERG store is on this box).
        - A molecule is covered when its answer is in the shortlist, has a finite channel value, and at least one of its
          comparable spectra has a same-adduct twins reference.
      Variants (all oracles):
        oracle_answer_rule_i     the rule above (the reading the stop rule reads)
        oracle_answer_maxsim     per spectrum the twins reference most similar to the query (an upper reading)
        oracle_answer_and_wrong  oracle_answer_rule_i, and every wrong shortlisted candidate that has a real reference
                                 spectrum of its own of the same adduct (not one of the molecule's hide_noref or
                                 hide_twins rows) also gets its real-spectrum similarity by the same rule; an uncovered
                                 spectrum of such a candidate keeps the candidate's cube value (an approximation: no
                                 store holds its per-spectrum simulation)
        oracle_answer_same_class_refs  oracle_answer_rule_i, but a query spectrum counts as covered only when the chosen
                                 reference has the query's instrument class (information only; added after the
                                 25-molecule smoke run, before the full run)
        control_identity         the cube's own values written back through the same path: must read exactly zero
      Every covered-molecule reading is also split by whether GLACIER v2's training could have held the answer (its
      training tables excluded only the development answers with trained_on false): information only, added after the
      smoke run, before the full run.
      Read through the judge's cube kernel (judge.score_arrangement_on_cube, preset wave_d_s4_t1a, the channel columns
      replaced) against the frozen baseline wave_d_s4_t1a, modes noref and nolib, paired differences with 95% intervals
      (judge.paired_boot), on np_cho, np_0_4, np_chno, enveda_0_4, timsbench, dev_pubchem_only: over the covered
      molecules alone, over the whole slice (uncovered molecules unchanged), and the whole slice scaled to full coverage
      (whole / covered share). The whole-slice reading is also run through `judge.py cube` (CLI, --no-log) on a writable
      copy of the cube in this worktree's build/ with the variant registered as a channel; the two must agree.
      A second reading with the spectral weights refit out of fold (the coordinator's addition of 2 December 2026,
      after the user's ruling; the method of track3_multispec_setformer's `oof_vm`: 5 folds, w >= 0 on a grid, 0.0%
      shrinkage, chosen on the natural-product training folds by nolib MRR@25): the share of combiner_v2's weight on
      the simulated channel is chosen per fold on a grid (the other three channels keep their relative weights), and
      the renorm is set so that the spectral term's variance stays the shipped one (combiner_v2's own correlation
      formula; no prior, formula or library weight is touched). It is read twice, with the oracle channel and with the
      shipped channel, and the oracle's refit gain is the paired difference of the two refits.

  (c) The inputs the idea needs, as they are on this box: real timsTOF spectra after the bans (by adduct, energy,
      library), MultiMS2 in build/clean/combined.parquet, MSnLib MS2 rows, the MSnLib MS3 trees and the SCARF code (looked
      for, not fetched).

STOP RULE (decides the experiment; replaced on the user's ruling of 2 December 2026, relayed by the coordinator BEFORE
this script was committed and before any run of it): the idea is stopped only if the oracle_answer_rule_i reading over
the covered molecules in noref reads about zero or below on np_cho (its 95% interval includes zero or lies under it)
AND shows no gain on enveda_0_4 (its 95% interval over the covered molecules in noref includes zero or lies under it).
Otherwise PHASE 0 PASSED, whatever the size of the gain against the +0.020 gate, and the numbers inform the design.
The rule of the original brief (stop if the noref np_cho reading scaled to full coverage is under +0.020, or if the
covered enveda_0_4 noref reading is not above zero) is evaluated too and recorded as information only.

Usage (from the worktree root; at most 4 processes, single-thread BLAS, nice 10):
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/track3_scarf_sim/phase0_ceiling.py --processes 4
  ... --smoke 25   debug: 25 molecules per dataset, no CLI judge, no (c), no refit; output under build/ only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.isomer_rank import setrank as SR  # noqa: E402
from pipeline.isomer_rank import simulated  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS, OUT  # noqa: E402

EXP = "track3_scarf_sim"
RESULTS = ROOT / "pipeline" / "results" / EXP
WORK = OUT / EXP / "phase0"
SEED = 20261202
CUT = 25
PRESET = "wave_d_s4_t1a"
GNPS = "gnps_timstof_stress"
MODES = ("noref", "nolib")
SLICES_A = ("np_cho", "np_0_4", "enveda_0_4", "timsbench")
SLICES_B = ("np_cho", "np_0_4", "np_chno", "enveda_0_4", "timsbench", "dev_pubchem_only")
CHANNELS = ("ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill", "lib_t1a")
TRAINED_ON_TABLE = INPUTS / "answers_at_places_2_to_25" / "dataset" / "all_molecules.parquet"  # read: ids and trained_on only
POS_CKPT = INPUTS / "glacier" / "s3_arm3_v2.pt"
NEG_CKPT = INPUTS / "glacier" / "s3_neg_v2.pt"
MAXSIM_CAP = 300  # references compared per query spectrum for the max-similarity variant (in rule order)
CE_EDGES = (25.0, 45.0)
MASS_EDGES = (350.0, 500.0)
COLLAPSE_GAP = 0.05
ORIG_GATE = 0.020
REFIT_GRID = (0.0, 0.1, 0.2, 0.3, None, 0.45, 0.55, 0.65, 0.75, 0.85, 1.0)  # None: the shipped share
ORACLE_LABEL = ("ORACLE: these readings use the answer's label on purpose (the answer's own real reference spectra stand "
                "in for a perfect simulation of it). They bound what a better simulated-spectrum channel could give "
                "through the stack. They are not the result of any model and must never be reported as one.")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def r4(x: Any) -> Any:
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def mean_pos_energy(ev: Any) -> float:
    vals = simulated._parse_positive_energies(None if ev is None else list(ev))
    return float(np.mean(vals)) if vals else float("nan")


def ce_bucket(ce: float) -> str:
    if not np.isfinite(ce):
        return "unknown"
    return "le25" if ce <= CE_EDGES[0] else ("25_45" if ce <= CE_EDGES[1] else "gt45")


def mass_bucket(m: float) -> str:
    if not np.isfinite(m):
        return "unknown"
    return "le350" if m <= MASS_EDGES[0] else ("350_500" if m <= MASS_EDGES[1] else "gt500")


def hyb(cut: float, mz: np.ndarray, w: np.ndarray, smz: np.ndarray, sit: np.ndarray) -> float:
    """The shipped channel's per-spectrum similarity (the cube's builder function): 0.5 cosine + 0.5 weighted entropy."""
    c, e, _, _ = SR.rich_spectrum_metrics(cut, mz, w, np.asarray(smz, np.float64), np.asarray(sit, np.float64))
    return 0.5 * c + 0.5 * e


def hyb_iceberg(cut: float, mz: np.ndarray, w: np.ndarray, smz: np.ndarray, sit: np.ndarray) -> float:
    """The ICEBERG backfill's per-spectrum similarity (iceberg.scorer: simulated.spectrum_similarity, hybrid 0.5)."""
    return float(simulated.spectrum_similarity(cut, mz, w, np.asarray(smz, np.float64), np.asarray(sit, np.float64), metric="hybrid", entropy_weight=0.5))


def sim_fn(kind: str):
    return hyb if kind == "glacier" else hyb_iceberg


def boot_ci(x: np.ndarray, n_boot: int = 10000, seed: int = SEED) -> list[float]:
    x = np.asarray(x, np.float64)
    if len(x) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for s in range(0, n_boot, 1000):
        k = min(1000, n_boot - s)
        means[s:s + k] = x[rng.integers(0, len(x), size=(k, len(x)))].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def group_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = SEED) -> dict[str, Any]:
    """Unpaired: mean(b) - mean(a), each group resampled on its own."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    out: dict[str, Any] = {"n_rest": int(len(a)), "n_bucket": int(len(b))}
    if len(a) == 0 or len(b) == 0:
        return out
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for s in range(0, n_boot, 1000):
        k = min(1000, n_boot - s)
        d[s:s + k] = b[rng.integers(0, len(b), size=(k, len(b)))].mean(1) - a[rng.integers(0, len(a), size=(k, len(a)))].mean(1)
    ci = [round(float(np.quantile(d, 0.025)), 4), round(float(np.quantile(d, 0.975)), 4)]
    out.update({"mrr_rest": r4(a.mean()), "mrr_bucket": r4(b.mean()), "diff_bucket_minus_rest": r4(b.mean() - a.mean()), "ci95": ci,
                "collapse": bool((b.mean() - a.mean()) <= -COLLAPSE_GAP and ci[1] < 0.0)})
    return out


# ------------------------------------------------------------------------------------------------------ the inputs


def read_glacier_queries(ds: str, mols: list[str]) -> tuple[dict[str, list], dict[str, list], dict[str, Any]]:
    """The query spectra exactly as the cube's GLACIER v2 channel compared them (forensic_0cu build_dev_features.py:
    `query_spectra_routed`, null 35 eV and no energy matching on GNPS timsTOF stress, merge204060 and energy matching
    elsewhere, native negative adduct_energy routing on timsTOF), with each comparable spectrum's adduct, instrument
    class and energies read from the same rows in the same order (checked against the routed output)."""
    from clean.adducts import norm_adduct
    from clean.instruments import instrument_class
    sp = DC._spectra_parquet_for(ds)
    gn = ds == GNPS
    routed, counts = simulated.query_spectra_routed(sp, mols, null_policy="35ev" if gn else "merge204060", merge_mode="bpi",
                                                    energy_match=not gn, neg_mode="adduct_energy", neg_instrument="timsTOF", pos_mode="mh")
    t = pq.read_table(sp, columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev",
                                   "instrument_type", "spectrum_id"], filters=[("molecule_id", "in", list(mols))])
    cols = {c: t.column(c).to_pylist() for c in t.column_names}
    pos = {m: i for i, m in enumerate(mols)}
    meta: dict[int, list] = {}
    for m, a, p, mz, it, ce, inst, sid in zip(*(cols[c] for c in ("molecule_id", "adduct", "precursor_mz", "ms2_mzs",
                                                                     "ms2_normalized_intensities", "collision_energy_ev", "instrument_type", "spectrum_id"))):
        if m not in pos:
            continue
        a = norm_adduct(a)
        if a not in simulated.FAMILY:
            continue
        c = simulated.comparable(mz, it, p, a)
        if c is None:
            continue
        meta.setdefault(pos[m], []).append({"adduct": a, "inst": instrument_class(inst), "ce": mean_pos_energy(ce), "spectrum_id": sid,
                                            "_cut": c[0], "_mz": c[1]})
    n_bad = 0
    entries: dict[str, list] = {}
    metas: dict[str, list] = {}
    for code, ents in routed.items():
        mm = meta.get(code, [])
        if len(mm) != len(ents) or any(e[0] != x["_cut"] or not np.array_equal(e[1], x["_mz"]) for e, x in zip(ents, mm)):
            n_bad += 1
            continue
        for x, e in zip(mm, ents):
            x.pop("_cut")
            x.pop("_mz")
            plan = e[5]
            x["plan_ce"] = float(sum(ev * w for ev, w in plan))
        entries[mols[code]] = ents
        metas[mols[code]] = mm
    if n_bad:
        raise RuntimeError(f"{ds}: {n_bad} molecules whose re-read query spectra differ from query_spectra_routed's")
    return entries, metas, {k: v for k, v in counts.items()}


def read_iceberg_queries(ds: str, mols: list[str]) -> tuple[dict[str, list], dict[str, list]]:
    """The query spectra as the cube's ICEBERG backfill compared them (dev04_cube._compute_iceberg_backfill: timsTOF,
    energy matching, merge204060), with each spectrum's adduct, instrument class and energies."""
    from clean.adducts import norm_adduct
    from clean.instruments import instrument_class
    from pipeline.iceberg import scorer as IS
    sp = DC._spectra_parquet_for(ds)
    q, _ = IS.query_spectra_iceberg(sp, mols, energy_match=True, null_energy="merge204060", merge_mode="bpi", instrument="timsTOF")
    t = pq.read_table(sp, columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev",
                                   "instrument_type"], filters=[("molecule_id", "in", list(mols))])
    cols = {c: t.column(c).to_pylist() for c in t.column_names}
    pos = {m: i for i, m in enumerate(mols)}
    meta: dict[int, list] = {}
    for m, a, p, mz, it, ce, inst in zip(*(cols[c] for c in ("molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
                                                                "collision_energy_ev", "instrument_type"))):
        if m not in pos:
            continue
        a = norm_adduct(a)
        if a not in IS.ICEBERG_ADDUCTS:
            continue
        pk = IS.peaks_of_iceberg(mz, it, p, a)
        if pk is None:
            continue
        meta.setdefault(pos[m], []).append({"adduct": a, "inst": instrument_class(inst), "ce": mean_pos_energy(ce), "_cut": pk[0]})
    entries: dict[str, list] = {}
    metas: dict[str, list] = {}
    for code, ents in q.items():
        mm = meta.get(code, [])
        if len(mm) != len(ents) or any(e[0] != x["_cut"] for e, x in zip(ents, mm)):
            raise RuntimeError(f"{ds}: re-read ICEBERG query spectra differ for molecule code {code}")
        for x, e in zip(mm, ents):
            x.pop("_cut")
            x["plan_ce"] = float(sum(ev * w for ev, w in e[5]))
        # ICEBERG entries carry (cut, mz, w, adduct, inst, plan): put them in GLACIER's order for the similarity
        entries[mols[code]] = [(e[0], e[1], e[2]) for e in ents]
        metas[mols[code]] = mm
    return entries, metas


def molecule_ce(ds: str, mols: list[str]) -> dict[str, float]:
    t = pq.read_table(DC._spectra_parquet_for(ds), columns=["molecule_id", "collision_energy_ev"], filters=[("molecule_id", "in", list(mols))])
    df = pd.DataFrame({"m": t.column("molecule_id").to_pylist(), "ce": [mean_pos_energy(v) for v in t.column("collision_energy_ev").to_pylist()]})
    return df.groupby("m").ce.mean().to_dict()


class RefMeta:
    """Per reference spectrum: instrument class, mean positive collision energy and library, from the cleaned table
    joined by observation key (the reference was built from the same file: its record names the same SHA-256)."""

    def __init__(self, ref, table: pa.Table):
        n = ref.n
        e = table["collision_energy_ev"].combine_chunks()
        flat = pc.list_flatten(e).to_numpy(zero_copy_only=False).astype(np.float64)
        par = pc.list_parent_indices(e).to_numpy(zero_copy_only=False).astype(np.int64)
        ok = np.isfinite(flat) & (flat > 0)
        s = np.bincount(par[ok], weights=flat[ok], minlength=len(e))
        c = np.bincount(par[ok], minlength=len(e))
        ce = np.where(c > 0, s / np.maximum(c, 1), np.nan)
        rows = ref.spectra_of_observation_keys(table["observation_key"].to_pylist())
        self.unmapped = int((rows < 0).sum())
        good = rows >= 0
        cls = table["instrument_class"].to_pandas().fillna("unknown").astype(str).to_numpy()
        lib = table["ingest_lib"].to_pandas().fillna("").astype(str).to_numpy()
        self.cls_names = sorted(set(cls))
        self.lib_names = sorted(set(lib))
        cmap = {x: i for i, x in enumerate(self.cls_names)}
        lmap = {x: i for i, x in enumerate(self.lib_names)}
        self.cls = np.full(n, -1, np.int16)
        self.ce = np.full(n, np.nan)
        self.lib = np.full(n, -1, np.int32)
        self.cls[rows[good]] = np.array([cmap[x] for x in cls[good]], np.int16)
        self.ce[rows[good]] = ce[good]
        self.lib[rows[good]] = np.array([lmap[x] for x in lib[good]], np.int32)
        self.cls_code = cmap


def order_refs(cand: np.ndarray, rm: RefMeta, q_cls: str, q_ce: float) -> np.ndarray:
    """Rule (i): same instrument class first, then the nearest collision energy (unknown last), then the lowest row."""
    qc = rm.cls_code.get(q_cls, -2)
    mism = (rm.cls[cand] != qc).astype(np.int64)
    ce = rm.ce[cand]
    dist = np.where(np.isfinite(ce), np.abs(ce - q_ce), np.inf) if np.isfinite(q_ce) else np.where(np.isfinite(ce), 1e6, np.inf)
    return cand[np.lexsort((cand, dist, mism))]


def ref_peaks(ref, r: int) -> tuple[np.ndarray, np.ndarray]:
    a, b = int(ref.spectrum_peak_starts[r]), int(ref.spectrum_peak_starts[r + 1])
    return np.asarray(ref.peak_mz[a:b], np.float64), np.asarray(ref.peak_intensity[a:b], np.float64)


def read_hides(ds: str, ref) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    d = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
    out = []
    for name in ("hide_noref.parquet", "hide_twins.parquet"):
        h = pq.read_table(d / name, columns=["molecule_id", "observation_key"]).to_pandas()
        h["row"] = ref.spectra_of_observation_keys(h.observation_key.tolist())
        h = h[h.row >= 0]
        out.append({m: np.unique(g.row.to_numpy(np.int64)) for m, g in h.groupby("molecule_id")})
    return out[0], out[1]


# ----------------------------------------------------------------------------------------------- fresh simulations


def fresh_simulations(jobs_pos: dict[float, set], jobs_neg: dict[tuple[str, float], set], processes: int) -> tuple[dict, dict, dict]:
    """GLACIER v2 simulations of the needed (structure, setting) on CPU with the shipped checkpoints, nothing written."""
    from pipeline.glacier.timstof import SUPPORTED_ADDUCTS
    info: dict[str, Any] = {"pos_sha256": sha256_file(POS_CKPT), "neg_sha256": sha256_file(NEG_CKPT), "skipped_settings": []}
    pos_jobs = {("[M+H]+", float(ev), "timsTOF"): sorted(s) for ev, s in jobs_pos.items() if s}
    neg_jobs: dict[tuple[str, float, str], list[str]] = {}
    for (ad, ev), s in jobs_neg.items():
        if ad not in SUPPORTED_ADDUCTS:
            info["skipped_settings"].append([ad, ev, len(s)])
            continue
        neg_jobs[(ad, float(ev), "timsTOF")] = sorted(s)
    t0 = time.time()
    pos_out, pos_counts = simulated.simulate_missing_multi(pos_jobs, POS_CKPT, info["pos_sha256"], processes=processes, threads=1, device="cpu", log=log)
    neg_out, neg_counts = simulated.simulate_missing_multi(neg_jobs, NEG_CKPT, info["neg_sha256"], processes=processes, threads=1, device="cpu", log=log)
    info.update({"seconds": round(time.time() - t0, 1), "pos": {k: pos_counts[k] for k in ("total_jobs", "unique_smiles", "empty", "raised", "seconds_per_job")},
                 "neg": {k: neg_counts[k] for k in ("total_jobs", "unique_smiles", "empty", "raised", "seconds_per_job")}})
    pos_by_e = {k[1]: v for k, v in pos_out.items()}
    return pos_by_e, neg_out, info


def per_spectrum_sim(entry: tuple, smiles: str, pos_by_e: dict, neg_by_key: dict) -> float:
    try:
        return float(SR.candidate_routed_rich_metrics([entry], smiles, pos_by_e, {}, neg_by_key, 0.5)[10])
    except KeyError:
        return float("nan")


def store_dir(ad: str, ev: float, pos: bool) -> Path:
    from pipeline.isomer_rank.scorers import _adduct_tag
    if pos:
        return INPUTS / "glacier_v2" / "simulations_pos" / "timsTOF" / f"e{int(round(ev))}"
    return INPUTS / "glacier_v2" / "simulations_neg" / _adduct_tag(ad) / "timsTOF" / f"e{int(round(ev))}"


# ------------------------------------------------------------------------------------------------------- part (a)


def channel_places(base: pd.DataFrame, g2: np.ndarray, ic: np.ndarray, bf_scale: float, mol_rows: dict[str, np.ndarray],
                   ans_row: dict[str, int]) -> dict[str, tuple[str, float]]:
    """Per molecule: (channel kind, the answer's place when the shortlist is ordered by the channel alone)."""
    short = base["in_shortlist"].to_numpy(bool)
    out: dict[str, tuple[str, float]] = {}
    for m, rows in mol_rows.items():
        rs = rows[short[rows]]
        g, i = g2[rs], ic[rs]
        kind = "glacier" if np.isfinite(g).any() else ("iceberg" if np.isfinite(i).any() else "none")
        a = ans_row.get(m, -1)
        if kind == "none" or a < 0 or not short[a]:
            out[m] = (kind, float("nan"))
            continue
        v = np.where(np.isfinite(g), g, bf_scale * i)
        fin = np.isfinite(v)
        v = np.where(fin, v, v[fin].min())
        order = rs[np.argsort(-v, kind="mergesort")]
        out[m] = (kind, float(np.flatnonzero(order == a)[0] + 1))
    return out


def rr_of(place: np.ndarray) -> np.ndarray:
    place = np.asarray(place, np.float64)
    return np.where(np.isfinite(place) & (place >= 1) & (place <= CUT), 1.0 / np.where(np.isfinite(place), place, 1.0), 0.0)


def part_a(mt: pd.DataFrame, masks: dict[str, np.ndarray], base_pm: pd.DataFrame) -> dict[str, Any]:
    rr_ch = rr_of(mt.channel_place.to_numpy())
    rr_nr = np.nan_to_num(base_pm.rr_noref.to_numpy(np.float64), nan=0.0)
    rr_nl = np.nan_to_num(base_pm.rr_nolib.to_numpy(np.float64), nan=0.0)
    out: dict[str, Any] = {"definition": (
        "channel_own_mrr25: each molecule's shortlist ordered by the simulated channel alone (GLACIER v2 g2_hybrid where finite, "
        "else iceberg_backfill_scale x ICEBERG, missing rows at the molecule's minimum, ties by the cube's row order), MRR@25; "
        "0 when the answer is outside the shortlist or the molecule has no channel. stack_mrr25_*: the frozen baseline wave_d_s4_t1a. "
        "Collision energy: mean over the molecule's query spectra of each spectrum's mean positive energy (le25, 25_45, gt45, "
        "unknown). Mass: the answer's neutral mass (le350, 350_500, gt500). collapse_test: unpaired bootstrap of the top bucket "
        f"minus the other known buckets; collapse = at least {COLLAPSE_GAP} lower with the 95% interval under zero.")}
    for s in SLICES_A:
        mk = masks[s]
        kind = mt.channel_kind.to_numpy()[mk]
        res: dict[str, Any] = {
            "n": int(mk.sum()),
            "share_glacier_v2": r4((kind == "glacier").mean()), "share_iceberg_backfill": r4((kind == "iceberg").mean()),
            "share_neither": r4((kind == "none").mean()),
            "share_answer_among_candidates": r4(mt.answer_row.to_numpy()[mk].__ge__(0).mean()),
            "share_answer_in_shortlist": r4(mt.answer_in_shortlist.to_numpy()[mk].mean()),
            "channel_own_mrr25": r4(rr_ch[mk].mean()), "channel_own_mrr25_ci95": boot_ci(rr_ch[mk]),
            "channel_own_top1": r4((mt.channel_place.to_numpy()[mk] == 1).mean()),
            "stack_mrr25_noref": r4(rr_nr[mk].mean()), "stack_mrr25_nolib": r4(rr_nl[mk].mean()),
        }
        for split, col, order in (("by_collision_energy", "ce_bucket", ("le25", "25_45", "gt45", "unknown")),
                                  ("by_mass", "mass_bucket", ("le350", "350_500", "gt500", "unknown"))):
            b = mt[col].to_numpy()
            tab: dict[str, Any] = {}
            for k in order:
                kk = mk & (b == k)
                tab[k] = {"n": int(kk.sum()), "channel_own_mrr25": r4(rr_ch[kk].mean()) if kk.any() else None,
                          "stack_mrr25_noref": r4(rr_nr[kk].mean()) if kk.any() else None,
                          "stack_mrr25_nolib": r4(rr_nl[kk].mean()) if kk.any() else None,
                          "share_glacier_v2": r4((mt.channel_kind.to_numpy()[kk] == "glacier").mean()) if kk.any() else None}
            top = order[2]
            rest = mk & np.isin(b, [k for k in order[:3] if k != top])
            hit = mk & (b == top)
            tab[f"collapse_test_{top}"] = {"channel": group_diff(rr_ch[rest], rr_ch[hit]), "stack_noref": group_diff(rr_nr[rest], rr_nr[hit])}
            res[split] = tab
        out[s] = res
    return out


# ------------------------------------------------------------------------------------------------------- part (b)


def readings(base_pm: pd.DataFrame, var_pm: pd.DataFrame, masks: dict[str, np.ndarray], covered: np.ndarray,
             slices=SLICES_B, modes=MODES, sub: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mode in modes:
        ra = np.nan_to_num(base_pm[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        rb = np.nan_to_num(var_pm[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        pa_ = base_pm[f"place_{mode}"].to_numpy(np.float64)
        pb_ = var_pm[f"place_{mode}"].to_numpy(np.float64)
        res: dict[str, Any] = {}
        for s in slices:
            mk = masks[s]
            cv = mk & covered
            share = float(cv.sum()) / max(int(mk.sum()), 1)
            whole_mean = float((rb[mk] - ra[mk]).mean()) if mk.any() else float("nan")
            res[s] = {
                "covered_share": round(share, 4), "n_covered": int(cv.sum()),
                "covered_only": J.paired_boot(ra[cv], rb[cv], pa_[cv], pb_[cv]),
                "whole_slice": J.paired_boot(ra[mk], rb[mk], pa_[mk], pb_[mk]),
                "whole_scaled_to_full_coverage": r4(whole_mean / share) if share > 0 else None,
                "uncovered_changed": int(((~covered) & mk & (np.abs(rb - ra) > 1e-12)).sum()),
            }
            for nm, sm in (sub or {}).items():
                cs = cv & sm
                res[s][f"covered_only_{nm}"] = J.paired_boot(ra[cs], rb[cs], pa_[cs], pb_[cs])
        out[mode] = res
    return out


def score(molecules, base, channels, spec) -> pd.DataFrame:
    pm = J.score_arrangement_on_cube(molecules, base, channels, spec, tier="dev04", modes=MODES, cube_dir=DEV04_CUBE)
    return pm.set_index("molecule_id").reindex(molecules.molecule_id.astype(str)).reset_index()


def variant_channels(channels: dict, g2v: np.ndarray, icv: np.ndarray, base: pd.DataFrame) -> dict:
    ch = dict(channels)
    df = base[list(DC.KEY_COLS)].copy()
    df["g2_hybrid"] = g2v
    df["iceberg_hybrid"] = icv
    ch["scarf_oracle"] = df
    return ch


def refit_configs(cfg_path: Path) -> list[tuple[str, float, Path, dict]]:
    """combiner_v2 with the simulated channel's weight share set on a grid; the other channels keep their relative
    weights; the renorm keeps the spectral term's variance (combiner_v2's own correlation formula)."""
    cfg = json.loads(cfg_path.read_text())
    chans = list(cfg["channels"])
    w0 = np.array([cfg["global_weights"][c] for c in chans])
    C = np.asarray(cfg["channel_corr"], np.float64)
    gi = chans.index("glacier")
    g0 = float(w0[gi])
    v0 = float(w0 @ C @ w0)
    out = []
    for g in REFIT_GRID:
        share = g0 if g is None else float(g)
        w = w0.copy()
        others = [i for i in range(len(chans)) if i != gi]
        w[others] = w0[others] * (1.0 - share) / (1.0 - g0)
        w[gi] = share
        assert (w >= 0).all()
        mult = float(np.sqrt(v0 / float(w @ C @ w)))
        new = json.loads(json.dumps(cfg))
        wd = {c: float(w[i]) for i, c in enumerate(chans)}
        new["global_weights"] = wd
        new["global_renorm"] = float(cfg["global_renorm"]) * mult
        for r in new.get("regime_weights", {}):
            new["regime_weights"][r] = dict(wd)
        for r in new.get("regime_renorm", {}):
            new["regime_renorm"][r] = float(cfg["regime_renorm"][r]) * mult
        scv2.validate_config(new)
        p = WORK / "refit_configs" / f"combiner_glacier_share_{share:.4f}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(new, indent=1))
        out.append(("shipped" if g is None else f"{share:.2f}", share, p, wd))
    return out


def spectral_std(molecules, base, channels, spec) -> float:
    """The mean within-molecule std of the spectral term on the dev04 shortlist (the judge's kernel, up to the combiner)."""
    w_ship = J.combiner.resolve(spec.get("weight_set", J.ENS4_WEIGHT_SET))
    b_w, c_w = float(w_ship["b"]), float(w_ship["c"])
    f_w, an_w = float(w_ship["f"]), float(w_ship["an"])
    lf = spec.get("loss_weight_floor", 0.0)
    l_w = max(float(lf), float(w_ship["l"])) if lf is not None else float(w_ship["l"])
    cfg, _ = scv2.load_config(J._resolve_combiner_path(spec["combiner_json"], cube_dir=DEV04_CUBE))
    rk_full = [J._resolve_col(channels, base, r) for r in (spec.get("ranker_cols") or [["ranker_ens4", "cos_ens4_zscore_mean"]])]
    cols = {k: J._resolve_col(channels, base, spec[k]) for k in ("glacier_col", "flare_v1_col", "flare_v2_col", "iceberg_col")}
    meta = molecules.set_index(molecules.molecule_id.astype(str))
    stds, wts = [], []
    for ds in DC.DEV_DATASETS:
        idx = np.flatnonzero(base.dataset.astype(str).to_numpy() == ds)
        sub = base.iloc[idx]
        mols = sorted(sub.molecule_id.astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub.molecule_id.astype(str).map(mp).to_numpy(np.int64)
        short = np.flatnonzero(sub.in_shortlist.to_numpy(bool))
        valid = np.array([str(meta.at[m, "fold"]) != "external_check" for m in mols])
        rk = J._combine_ranker_parts([p[idx] for p in rk_full], mol_arr, len(mols), str(spec.get("ranker_combine", "zscore_mean")), valid_mol_mask=valid)
        fla = (f_w * np.nan_to_num(sub.raw_frag_v2.to_numpy(np.float64)) + l_w * np.nan_to_num(sub.raw_loss_v2.to_numpy(np.float64))
               + an_w * np.nan_to_num(sub.raw_ana.to_numpy(np.float64)))
        gl = cols["glacier_col"][idx]
        has_fla = "frag_loss_ana" in cfg["channels"]
        anchor = b_w * np.nan_to_num(rk[short]) + np.where(np.isfinite(gl[short]), c_w * gl[short], 0.0) + (fla[short] if has_fla else 0.0)
        cd = {"ranker": rk[short], "glacier": gl[short], "flare_v1": cols["flare_v1_col"][idx][short], "flare_v2": cols["flare_v2_col"][idx][short],
              "iceberg": cols["iceberg_col"][idx][short]}
        if has_fla:
            cd["frag_loss_ana"] = fla[short]
        regimes = [str(meta.at[m, "regime"]) for m in mols]
        new_sp, _ = scv2.apply_combiner(cfg, mol_arr, short, len(mols), cd, anchor, regimes)
        stds.append(scv2.mean_within_mol_std(new_sp, mol_arr[short], len(mols), valid_mol_mask=valid))
        wts.append(int(valid.sum()))
    return float(np.average(stds, weights=wts))


def oof_refit(molecules, base, channels, spec_shipped_cols: dict, spec_oracle_cols: dict, oracle_channels: dict, masks, covered,
              np_mask: np.ndarray, fold: np.ndarray, base_pm: pd.DataFrame) -> dict[str, Any]:
    """5-fold out-of-fold refit of the simulated channel's weight share (w >= 0, variance locked), chosen on the
    natural-product training folds by nolib MRR@25; read with the shipped channel and with the oracle channel."""
    cfgs = refit_configs(J._resolve_combiner_path(spec_shipped_cols["combiner_json"], cube_dir=DEV04_CUBE))
    std_ref = spectral_std(molecules, base, channels, spec_shipped_cols)
    per: dict[str, dict[str, pd.DataFrame]] = {"shipped_channel": {}, "oracle_channel": {}}
    grid_info = []
    for label, share, path, wd in cfgs:
        row: dict[str, Any] = {"label": label, "glacier_share": round(share, 4), "weights": {k: round(v, 4) for k, v in wd.items()}}
        for src, sp, ch in (("shipped_channel", spec_shipped_cols, channels), ("oracle_channel", spec_oracle_cols, oracle_channels)):
            s2 = dict(sp, combiner_json=str(path))
            per[src][label] = score(molecules, base, ch, s2)
            if src == "shipped_channel":
                st = spectral_std(molecules, base, ch, s2)
                row["spectral_std"] = round(st, 6)
                row["shrinkage_pct_vs_shipped"] = round(100.0 * (1.0 - st / std_ref), 3)
        grid_info.append(row)
        log(f"  refit grid {label}: done")
    shipped_label = "shipped"
    labels = [c[0] for c in cfgs]
    shares = {c[0]: c[1] for c in cfgs}
    g0 = shares[shipped_label]
    shipped_back = per["shipped_channel"][shipped_label]
    out: dict[str, Any] = {"grid": grid_info, "spectral_std_shipped": round(std_ref, 6), "choices": {},
                           "control_shipped_point_equals_frozen_baseline": bool(all(
                               np.array_equal(np.nan_to_num(shipped_back[f"rr_{mo}"].to_numpy(np.float64), nan=-1),
                                              np.nan_to_num(base_pm[f"rr_{mo}"].to_numpy(np.float64), nan=-1)) for mo in MODES))}
    oof: dict[str, pd.DataFrame] = {}
    for src in per:
        oo = per[src][shipped_label].copy()
        choice = {}
        for f in ("0", "1", "2", "3", "4"):
            tr = np_mask & (fold != f) & np.isin(fold, ["0", "1", "2", "3", "4"])
            te = fold == f
            best, best_v = None, -1.0
            for lab in sorted(labels, key=lambda x: (abs(shares[x] - g0), shares[x])):  # ties: nearest the shipped share
                v = float(np.nan_to_num(per[src][lab].rr_nolib.to_numpy(np.float64)[tr], nan=0.0).mean())
                if v > best_v + 1e-12:
                    best, best_v = lab, v
            choice[f] = {"glacier_share": round(shares[best], 4), "train_np_nolib_mrr": round(best_v, 4)}
            for c in ("place_noref", "rr_noref", "place_nolib", "rr_nolib"):
                oo.loc[te, c] = per[src][best].loc[te, c].to_numpy()
        out["choices"][src] = choice
        oof[src] = oo
    out["oracle_refit_vs_frozen_baseline"] = readings(base_pm, oof["oracle_channel"], masks, covered)
    out["shipped_refit_vs_frozen_baseline"] = readings(base_pm, oof["shipped_channel"], masks, covered)
    out["oracle_refit_vs_shipped_refit"] = readings(oof["shipped_channel"], oof["oracle_channel"], masks, covered)
    return out


def run_cli(variants: dict[str, tuple[np.ndarray, np.ndarray]], base: pd.DataFrame, inproc: dict[str, Any]) -> dict[str, Any]:
    """The whole-slice reading through `judge.py cube` on a writable copy of the cube (in this worktree's build/)."""
    cube_copy = OUT / EXP / "dev04_cube_copy"
    if cube_copy.exists():
        shutil.rmtree(cube_copy)
    for p in DEV04_CUBE.rglob("*"):
        rel = p.relative_to(DEV04_CUBE)
        if p.is_dir():
            (cube_copy / rel).mkdir(parents=True, exist_ok=True)
        else:
            (cube_copy / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, cube_copy / rel)
    out: dict[str, Any] = {"cube_copy": str(cube_copy)}
    for name, (g2v, icv) in variants.items():
        df = base[list(DC.KEY_COLS)].copy()
        df["g2_hybrid"] = g2v
        df["iceberg_hybrid"] = icv
        tmp = WORK / f"chan_{name}.parquet"
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp)
        DC.register_channel(cube_copy, name, tmp, source=f"{EXP} phase0 {name} (oracle)")
        jp = RESULTS / f"judge_{name}.json"
        cmd = [sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "cube", "--cube", str(cube_copy), "--tier", "dev04",
               "--baseline", PRESET, "--preset", PRESET, "--modes", ",".join(MODES),
               "--override", f"glacier_col={json.dumps([name, 'g2_hybrid'])}", "--override", f"iceberg_col={json.dumps([name, 'iceberg_hybrid'])}",
               "--override", f"name={name}", "--no-log", "--out-json", str(jp)]
        log("  judge CLI: " + " ".join(cmd[3:]))
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if r.returncode != 0:
            raise RuntimeError(f"judge failed for {name}: {r.stderr[-3000:]}")
        res = json.loads(jp.read_text())
        agree = True
        for mode in MODES:
            for s in SLICES_B:
                a = res["report"][mode][s]
                b = inproc[name][mode][s]["whole_slice"]
                if any(a.get(k) != b.get(k) for k in ("n", "diff", "ci95", "better", "worse", "top1_base", "top1_var")):
                    agree = False
        out[name] = {"record": str(jp.relative_to(ROOT)), "verdict_if_it_were_a_change": res["verdict"], "agrees_with_in_process": agree,
                     "noref": {s: {k: res["report"]["noref"][s][k] for k in ("n", "diff", "ci95", "better", "worse")} for s in SLICES_B},
                     "nolib": {s: {k: res["report"]["nolib"][s][k] for k in ("n", "diff", "ci95", "better", "worse")} for s in SLICES_B}}
    return out


# ------------------------------------------------------------------------------------------------------- part (c)


def part_c(table: pa.Table) -> dict[str, Any]:
    from pipeline.evaluation import catalog
    from pipeline.flare.data import build_banned_key_set, verify_banned_keys_cover_holdouts
    frozen = ROOT / "legacy-pipeline" / "benchmark" / "frozen"
    if not frozen.is_dir():
        frozen = INPUTS.parent / "legacy-pipeline" / "benchmark" / "frozen"
    dev_keys: set[str] = set()
    for ds in DC.DEV_DATASETS:  # every answer of the four development datasets, every fold, both keys
        DC.assert_no_casmi([ds])
        ans = catalog.answers(ds)
        for c in ("metric_key", "plain_ik14"):
            dev_keys |= {str(k).strip() for k in ans[c].dropna() if str(k).strip() and str(k).strip().lower() not in ("none", "nan")}
    banned, counts = build_banned_key_set(frozen, dev_unseen_answer_keys=dev_keys, require_identity_registry=True)
    cover = verify_banned_keys_cover_holdouts(banned, frozen_dir=frozen)
    b14 = {k[:14] for k in banned if len(k) >= 14}
    t = table.select(["inchikey", "inchikey14", "molecular_formula", "adduct", "instrument_class", "ingest_lib", "precursor_mz"]).to_pandas()
    e = table["collision_energy_ev"].combine_chunks()
    flat = pc.list_flatten(e).to_numpy(zero_copy_only=False).astype(np.float64)
    par = pc.list_parent_indices(e).to_numpy(zero_copy_only=False).astype(np.int64)
    ok = np.isfinite(flat) & (flat > 0)
    n_e = np.bincount(par[ok], minlength=len(e))
    s_e = np.bincount(par[ok], weights=flat[ok], minlength=len(e))
    t["ce"] = np.where(n_e > 0, s_e / np.maximum(n_e, 1), np.nan)
    t["n_energies"] = n_e
    ik = t.inchikey.fillna("").astype(str)
    ik14 = t.inchikey14.fillna("").astype(str)
    bad = ik.isin(banned) | ik.str[:14].isin(b14) | ik14.isin(b14)
    t["banned"] = bad.to_numpy()
    t["block"] = t.inchikey14.fillna(ik.str[:14]).astype(str)
    t["cho"] = [DC.element_class_of(f) == "CHO" for f in t.molecular_formula]

    def energy_tab(d: pd.DataFrame) -> dict[str, int]:
        b = np.where(d.n_energies.to_numpy() >= 2, "stepped_merge", [ce_bucket(x) for x in d.ce.to_numpy()])
        return {k: int(v) for k, v in pd.Series(b).value_counts().items()}

    def summary(d: pd.DataFrame) -> dict[str, Any]:
        return {"spectra": int(len(d)), "molecules_inchikey14": int(d.block.nunique()),
                "by_adduct_top12": {str(k): int(v) for k, v in d.adduct.value_counts().head(12).items()},
                "by_energy": energy_tab(d),
                "precursor_mz_gt_500": int((d.precursor_mz.to_numpy(np.float64) > 500.0).sum()),
                "cho_spectra": int(d.cho.sum()), "cho_molecules": int(d.loc[d.cho, "block"].nunique())}

    kept = t[~t.banned]
    tims = kept[kept.instrument_class.astype(str) == "timsTOF"]
    mm = t[t.ingest_lib.astype(str) == "multims2"]
    out: dict[str, Any] = {
        "bans": {**counts, "dev_answer_keys_all_folds_both_keys": len(dev_keys), "banned_blocks14": len(b14), "holdout_cover": cover},
        "combined_rows": int(len(t)), "combined_rows_banned": int(t.banned.sum()),
        "real_timstof_after_bans": {**summary(tims), "by_library": {str(k): int(v) for k, v in tims.ingest_lib.value_counts().head(10).items()}},
        "multims2": {"rows_before_bans": int(len(mm)), "instrument_class": {str(k): int(v) for k, v in mm.instrument_class.value_counts().items()},
                     "after_bans": summary(mm[~mm.banned])},
        "msnlib_ms2_pluskal_after_bans": summary(kept[kept.ingest_lib.astype(str) == "pluskal_ms2"]),
    }
    # the MSnLib MS3 trees and the SCARF code: looked for, never fetched
    hits = []
    for root in (INPUTS, INPUTS.parent / "data"):
        if root.is_dir():
            for p in root.rglob("*"):
                n = p.name.lower()
                if ("msn" in n and n.endswith((".mgf", ".parquet", ".zip"))) or "msnlib" in n:
                    hits.append(str(p))
                if len(hits) > 50:
                    break
    import importlib.util
    out["msnlib_ms3_trees_on_box"] = {"msn_mgf_files": [h for h in hits if h.lower().endswith("_msn.mgf")],
                                      "other_names_matching_msn_or_msnlib": [h for h in hits if not h.lower().endswith("_msn.mgf")]}
    out["scarf_code_on_box"] = {"ms_pred_importable": importlib.util.find_spec("ms_pred") is not None,
                                "repo_python_files_naming_scarf": sorted(str(p.relative_to(ROOT)) for p in (ROOT / "pipeline").rglob("*.py")
                                                                         if "scarf" in p.read_text(errors="ignore").lower() and EXP not in str(p))}
    return out


# ------------------------------------------------------------------------------------------------------------ main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=4, help="CPU processes for the fresh GLACIER simulations (at most 4)")
    ap.add_argument("--smoke", type=int, default=0, help="debug: N molecules per dataset; no CLI judge, no (c), no refit; output under build/")
    ap.add_argument("--skip-refit", action="store_true")
    a = ap.parse_args(argv)
    if a.processes > 4:
        raise SystemExit("the brief allows at most 4 processes")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t_start = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    manifest, molecules, base, channels = DC.load_cube(DEV04_CUBE, channels=list(CHANNELS))
    DC.assert_no_casmi(manifest["datasets"])
    molecules = molecules.reset_index(drop=True)
    mids = molecules.molecule_id.astype(str).to_numpy()
    if len(set(mids)) != len(mids):
        raise RuntimeError("molecule ids are not unique across datasets")
    base_pm = J._load_frozen_baseline(DEV04_CUBE, manifest, PRESET).set_index("molecule_id").reindex(mids).reset_index()
    masks = J.build_slice_masks(molecules, tier="dev04")
    dev = molecules.fold.astype(str).to_numpy() != "external_check"
    fold = molecules.fold.astype(str).to_numpy()
    cfg_ship, _ = scv2.load_config(J.DEFAULT_COMBINER_V2)
    bf_scale = float(cfg_ship["iceberg_backfill_scale"])
    g2 = channels["glacier_v2"]["g2_hybrid"].to_numpy(np.float64)
    ic = channels["iceberg_backfill"]["iceberg_hybrid"].to_numpy(np.float64)
    short = base.in_shortlist.to_numpy(bool)
    is_ans = base.is_answer.to_numpy(bool)
    b_mid = base.molecule_id.astype(str).to_numpy()
    b_smiles = base.smiles.astype(str).to_numpy()
    mol_rows = {m: np.asarray(r, np.int64) for m, r in pd.Series(np.arange(len(base))).groupby(b_mid)}
    ans_row = {str(m): int(r) for m, r in zip(b_mid[is_ans], np.flatnonzero(is_ans))}
    record: dict[str, Any] = {
        "experiment": EXP, "phase": 0, "label": ORACLE_LABEL, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cube": str(DEV04_CUBE), "cube_manifest_sha256": sha256_file(DEV04_CUBE / "manifest.json"), "baseline": PRESET,
        "casmi_files_read": 0, "compute_units": 0, "gpu": False, "smoke": a.smoke,
        "stop_rule_history": ("The brief's rule (stop if the noref np_cho oracle scaled to full coverage is under +0.020, or if the covered "
                              "enveda_0_4 noref reading is not above zero) was replaced on the user's ruling of 2 December 2026, relayed by "
                              "the coordinator while the script was being written: BEFORE it was committed and before any run of it. The "
                              "new rule decides; the old one is evaluated as information."),
        "smoke_run_before_commit": ("A debug run on 25 molecules per dataset (--smoke 25, output in build/ only) ran before the commit. It "
                                    "read oracle_answer_rule_i below zero on the covered np_cho molecules and showed that most chosen "
                                    "references come from another instrument class. The stop rule and the oracle's definition were not "
                                    "changed after it. Two readings were added after it, as information only: "
                                    "oracle_answer_same_class_refs and the split of covered molecules by trained_on."),
    }

    # ---------------------------------------------------------------------------------------- inputs per dataset
    from pipeline.isomer_rank.reference import Reference
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    log(f"reference: {ref.n:,} spectra; reading the cleaned table's metadata")
    table = pq.read_table(INPUTS / "clean" / "combined.parquet", columns=["observation_key", "instrument_class", "collision_energy_ev", "ingest_lib",
                                                                          "inchikey", "inchikey14", "molecular_formula", "adduct", "precursor_mz"])
    rm = RefMeta(ref, table)
    record["reference"] = {"path": str(ref.path), "spectra": int(ref.n), "source_sha256": ref.record["source"]["sha256"],
                           "combined_sha256_matches": ref.record["source"]["sha256"] == sha256_file(INPUTS / "clean" / "combined.parquet"),
                           "table_rows_not_in_reference": rm.unmapped}
    ref_add = np.asarray(ref.spectrum_adduct)
    key_idx = ref.key_index(base.key.astype(str).tolist())
    gq: dict[str, list] = {}
    gmeta: dict[str, list] = {}
    iq: dict[str, list] = {}
    imeta: dict[str, list] = {}
    mol_ce: dict[str, float] = {}
    noref: dict[str, np.ndarray] = {}
    twins: dict[str, np.ndarray] = {}
    q_counts: dict[str, Any] = {}
    for ds in DC.DEV_DATASETS:
        DC.assert_no_casmi([ds])
        mols = sorted(set(b_mid[base.dataset.astype(str).to_numpy() == ds]))
        if a.smoke:
            devm = set(mids[dev & (molecules.dataset.astype(str).to_numpy() == ds)])
            mols = [m for m in mols if m in devm][: a.smoke]
        e, mm, cnt = read_glacier_queries(ds, mols)
        gq.update(e)
        gmeta.update(mm)
        q_counts[ds] = cnt
        e2, mm2 = read_iceberg_queries(ds, mols)
        iq.update(e2)
        imeta.update(mm2)
        mol_ce.update(molecule_ce(ds, mols))
        n1, t1 = read_hides(ds, ref)
        noref.update(n1)
        twins.update(t1)
        log(f"  {ds}: {len(mols)} molecules, {len(e)} with GLACIER-comparable spectra, {len(e2)} with ICEBERG-comparable spectra")
    record["query_spectra_counts"] = q_counts

    # ------------------------------------------------------------------------------------------- per-molecule table
    mt = pd.DataFrame({"molecule_id": mids, "dataset": molecules.dataset.astype(str).to_numpy(), "fold": fold, "dev04": dev})
    mt["answer_row"] = [ans_row.get(m, -1) for m in mids]
    mt["answer_in_shortlist"] = [(r >= 0 and bool(short[r])) for r in mt.answer_row]
    mt["ce"] = [mol_ce.get(m, np.nan) for m in mids]
    mt["ce_bucket"] = [ce_bucket(x) for x in mt.ce]
    mt["neutral_mass"] = molecules.neutral_mass.to_numpy(np.float64)
    mt["mass_bucket"] = [mass_bucket(x) for x in mt.neutral_mass]
    cp = channel_places(base, g2, ic, bf_scale, mol_rows, ans_row)
    mt["channel_kind"] = [cp.get(m, ("none", np.nan))[0] for m in mids]
    mt["channel_place"] = [cp.get(m, ("none", np.nan))[1] for m in mids]
    if not a.smoke:
        record["a_channel_today"] = part_a(mt, masks, base_pm)
        log("(a) done")

    # ---------------------------------------------------------------- (b) the answer's real references, per spectrum
    log("(b) the answers' twins references and their similarity with the query spectra")
    rng = np.random.default_rng(SEED)
    rows_info: list[dict[str, Any]] = []
    fn_parity: list[float] = []
    o_i: dict[str, list[float]] = {}
    o_max: dict[str, list[float]] = {}
    o_sc: dict[str, list[float]] = {}  # rule (i), counted only where the chosen reference has the query's instrument class
    for i, m in enumerate(mids):
        r = int(mt.answer_row[i])
        if not dev[i] or r < 0 or not short[r]:
            continue
        kind = "glacier" if np.isfinite(g2[r]) else ("iceberg" if np.isfinite(ic[r]) else None)
        if kind is None:
            continue
        ents, metas = (gq.get(m), gmeta.get(m)) if kind == "glacier" else (iq.get(m), imeta.get(m))
        if not ents:
            continue
        vis = np.setdiff1d(noref.get(m, np.zeros(0, np.int64)), twins.get(m, np.zeros(0, np.int64)))
        fn = sim_fn(kind)
        oi, om, osc = [], [], []
        for e, md in zip(ents, metas):
            code = ref.adduct_code.get(md["adduct"], -1)
            cand = vis[ref_add[vis] == code] if (code >= 0 and len(vis)) else np.zeros(0, np.int64)
            if len(cand) == 0:
                oi.append(np.nan)
                om.append(np.nan)
                osc.append(np.nan)
                continue
            q_ce = md["ce"] if np.isfinite(md["ce"]) else md["plan_ce"]
            ordered = order_refs(cand, rm, md["inst"], q_ce)
            smz, sit = ref_peaks(ref, int(ordered[0]))
            v = fn(e[0], e[1], e[2], smz, sit)
            oi.append(v)
            best = v
            for rr in ordered[1:MAXSIM_CAP]:
                best = max(best, fn(e[0], e[1], e[2], *ref_peaks(ref, int(rr))))
            om.append(best)
            r0 = int(ordered[0])
            same = bool(rm.cls[r0] == rm.cls_code.get(md["inst"], -2))
            osc.append(v if same else np.nan)
            rows_info.append({"molecule_id": m, "dataset": mt.dataset[i], "kind": kind, "n_candidates": int(len(cand)),
                              "same_class": same, "query_class": md["inst"],
                              "ref_class": rm.cls_names[rm.cls[r0]] if rm.cls[r0] >= 0 else "unmapped",
                              "ref_library": rm.lib_names[rm.lib[r0]] if rm.lib[r0] >= 0 else "unmapped",
                              "ref_key_is_answer_key": bool(int(ref.spectrum_key[r0]) == int(key_idx[r])),
                              "query_ce_known": bool(np.isfinite(md["ce"])), "ce_distance": float(abs(rm.ce[r0] - q_ce)) if np.isfinite(rm.ce[r0]) else np.nan,
                              "oracle_rule_i": v, "oracle_maxsim": best})
            if len(fn_parity) < 600 and rng.random() < 0.2:
                fn_parity.append(abs(hyb_iceberg(e[0], e[1], e[2], smz, sit) - hyb(e[0], e[1], e[2], smz, sit)))
        o_i[m], o_max[m], o_sc[m] = oi, om, osc
    ri = pd.DataFrame(rows_info)
    log(f"  {len(o_i):,} answers examined, {len(ri):,} covered query spectra")

    # ------------------------------------------------- fresh simulations of the answers (control and partial coverage)
    jobs_pos: dict[float, set] = {}
    jobs_neg: dict[tuple[str, float], set] = {}
    for m in o_i:
        r = ans_row[m]
        if not np.isfinite(g2[r]):
            continue
        for e in gq[m]:
            for ev, _w in e[5]:
                if e[4] == "H":
                    jobs_pos.setdefault(float(ev), set()).add(b_smiles[r])
                else:
                    jobs_neg.setdefault((e[6], float(ev)), set()).add(b_smiles[r])
    log(f"fresh GLACIER v2 CPU simulations of the answers: {sum(len(s) for s in jobs_pos.values()):,} positive, "
        f"{sum(len(s) for s in jobs_neg.values()):,} negative jobs")
    pos_by_e, neg_by_key, sim_info = fresh_simulations(jobs_pos, jobs_neg, a.processes)
    record["fresh_simulations"] = sim_info

    # ----------------------------------------------------------------------------------- the variants' channel values
    pos_m = {m: k for k, m in enumerate(mids)}
    sj_by_m: dict[str, np.ndarray] = {}
    fresh_g2 = np.full(len(mids), np.nan)
    for m in o_i:
        r = ans_row[m]
        if np.isfinite(g2[r]):
            sj = np.array([per_spectrum_sim(e, b_smiles[r], pos_by_e, neg_by_key) for e in gq[m]])
            sj_by_m[m] = sj
            fresh_g2[pos_m[m]] = float(sj.mean()) if np.isfinite(sj).all() else np.nan

    def build(per_spec: dict[str, list[float]]):
        """The answer's channel value from per-spectrum oracle values; an uncovered spectrum of a GLACIER molecule keeps
        GLACIER v2's own (fresh CPU) similarity, an ICEBERG molecule must be covered on every spectrum."""
        gv, iv = g2.copy(), ic.copy()
        cov = np.zeros(len(mids), bool)
        kinds = np.array([""] * len(mids), dtype=object)
        n_s = np.zeros(len(mids), np.int64)
        n_c = np.zeros(len(mids), np.int64)
        exc = {"iceberg_partial": 0, "glacier_partial_missing_simulation": 0}
        for m, vals in per_spec.items():
            i, r = pos_m[m], ans_row[m]
            o = np.asarray(vals, np.float64)
            n_s[i], n_c[i] = len(o), int(np.isfinite(o).sum())
            if n_c[i] == 0:
                continue
            unc = ~np.isfinite(o)
            if np.isfinite(g2[r]):
                sj = sj_by_m[m]
                if unc.any() and not np.isfinite(sj[unc]).all():
                    exc["glacier_partial_missing_simulation"] += 1
                    continue
                gv[r] = float(np.where(unc, sj, o).mean())
                kinds[i] = "glacier_full" if not unc.any() else "glacier_partial"
            else:
                if unc.any():
                    exc["iceberg_partial"] += 1
                    continue
                iv[r] = float(o.mean())
                kinds[i] = "iceberg_full"
            cov[i] = True
        return gv, iv, cov, kinds, n_s, n_c, exc

    g2_i, ic_i, covered, cov_kind, n_spec, n_cov_spec, excluded = build(o_i)
    g2_m, ic_m, cov_m, _, _, _, _ = build(o_max)
    if not np.array_equal(cov_m, covered):
        raise RuntimeError("the max-similarity variant covers other molecules than rule (i)")
    g2_s, ic_s, cov_sc, kind_sc, _, n_cov_sc, exc_sc = build(o_sc)
    mt["n_channel_spectra"] = n_spec
    mt["n_covered_spectra"] = n_cov_spec
    mt["covered"] = covered
    mt["covered_kind"] = cov_kind
    mt["answer_g2_cube"] = [g2[r] if r >= 0 else np.nan for r in mt.answer_row]
    mt["answer_ic_cube"] = [ic[r] if r >= 0 else np.nan for r in mt.answer_row]
    mt["answer_g2_fresh_cpu"] = fresh_g2
    mt["answer_oracle_rule_i"] = [g2_i[r] if (r >= 0 and np.isfinite(g2[r])) else (ic_i[r] if r >= 0 else np.nan) for r in mt.answer_row]
    mt["answer_oracle_maxsim"] = [g2_m[r] if (r >= 0 and np.isfinite(g2[r])) else (ic_m[r] if r >= 0 else np.nan) for r in mt.answer_row]
    mt["covered_same_class_refs"] = cov_sc
    mt["answer_oracle_same_class_refs"] = [g2_s[r] if (r >= 0 and np.isfinite(g2[r])) else (ic_s[r] if r >= 0 else np.nan) for r in mt.answer_row]

    # ---------------------------------------------------------------- wrong candidates' own references (variant 3)
    log("(b) wrong candidates with their own real references (variant oracle_answer_and_wrong)")
    g2_w, ic_w = g2_i.copy(), ic_i.copy()
    n_wrong_changed = 0
    n_pairs = 0
    t0 = time.time()
    for m in o_i.keys() | set(gq) | set(iq):
        i = pos_m.get(m)
        if i is None or not dev[i]:
            continue
        kind_m = mt.channel_kind[i]
        if kind_m == "none":
            continue
        rows = mol_rows[m]
        rows = rows[short[rows] & ~is_ans[rows] & (key_idx[rows] >= 0)]
        if len(rows) == 0:
            continue
        glacier_mol = kind_m == "glacier"
        fn_w = sim_fn(kind_m)
        ents, metas = (gq.get(m), gmeta.get(m)) if glacier_mol else (iq.get(m), imeta.get(m))
        if not ents:
            continue
        excl = np.union1d(noref.get(m, np.zeros(0, np.int64)), twins.get(m, np.zeros(0, np.int64)))
        vals = np.full((len(rows), len(ents)), np.nan)
        for j, (e, md) in enumerate(zip(ents, metas)):
            code = ref.adduct_code.get(md["adduct"], -1)
            if code < 0:
                continue
            st, sp_ = ref.groups(key_idx[rows], np.full(len(rows), code))
            q_ce = md["ce"] if np.isfinite(md["ce"]) else md["plan_ce"]
            for k in np.flatnonzero(sp_ > st):
                cand = np.arange(st[k], sp_[k], dtype=np.int64)
                if len(excl):
                    cand = cand[~np.isin(cand, excl)]
                if len(cand) == 0:
                    continue
                r0 = int(order_refs(cand, rm, md["inst"], q_ce)[0])
                vals[k, j] = fn_w(e[0], e[1], e[2], *ref_peaks(ref, r0))
                n_pairs += 1
        for k, row in enumerate(rows):
            v = vals[k]
            if not np.isfinite(v).any():
                continue
            if glacier_mol:
                if not np.isfinite(g2[row]):
                    continue
                g2_w[row] = float(np.where(np.isfinite(v), v, g2[row]).mean())
            else:
                if not np.isfinite(v).all() or not np.isfinite(ic[row]):
                    continue
                ic_w[row] = float(v.mean())
            n_wrong_changed += 1
    log(f"  {n_pairs:,} (wrong candidate, spectrum) pairs, {n_wrong_changed:,} wrong candidates changed ({time.time() - t0:.0f} s)")

    # ------------------------------------------------------------------------------------------------- controls
    log("controls")
    ctrl: dict[str, Any] = {}
    fin = np.isfinite(fresh_g2) & np.isfinite(mt.answer_g2_cube.to_numpy())
    d = np.abs(fresh_g2[fin] - mt.answer_g2_cube.to_numpy()[fin])
    ctrl["recompute_answers_fresh_cpu_vs_cube"] = {
        "what": ("every covered-or-not dev04 answer with a GLACIER v2 value: the channel recomputed from fresh CPU simulations with the "
                 "shipped checkpoints, the re-read query spectra and the cube's similarity function, against the cube's stored g2_hybrid "
                 "(built from GPU simulations in dev stores that are no longer on this box)"),
        "n": int(fin.sum()), "max_abs_diff": r4(d.max()) if len(d) else None, "median_abs_diff": float(f"{np.median(d):.2e}") if len(d) else None,
        "p99_abs_diff": r4(np.quantile(d, 0.99)) if len(d) else None, "share_within_1e-3": r4((d <= 1e-3).mean()) if len(d) else None,
        "share_within_1e-2": r4((d <= 1e-2).mean()) if len(d) else None}
    # exact path check on the installed shared stores (whatever dev candidates they happen to hold)
    need_pos: dict[float, set] = {}
    need_neg: dict[tuple[str, float], set] = {}
    cand_rows = []
    for m, ents in gq.items():
        i = pos_m.get(m)
        if i is None or not dev[i]:
            continue
        rows = mol_rows[m]
        rows = rows[short[rows] & np.isfinite(g2[rows])]
        cand_rows.extend((m, int(r)) for r in rows)
        for r in rows:
            for e in ents:
                for ev, _w in e[5]:
                    (need_pos.setdefault(float(ev), set()) if e[4] == "H" else need_neg.setdefault((e[6], float(ev)), set())).add(b_smiles[r])
    st_pos = {ev: simulated.store_lookup([store_dir("[M+H]+", ev, True)], s, glacier_sha256=sim_info["pos_sha256"], adduct="[M+H]+", energy=ev,
                                         instrument="timsTOF") if store_dir("[M+H]+", ev, True).is_dir() else {} for ev, s in need_pos.items()}
    st_neg = {(ad, ev, "timsTOF"): simulated.store_lookup([store_dir(ad, ev, False)], s, glacier_sha256=sim_info["neg_sha256"], adduct=ad, energy=ev,
                                                          instrument="timsTOF") if store_dir(ad, ev, False).is_dir() else {} for (ad, ev), s in need_neg.items()}
    diffs = []
    for m, r in cand_rows:
        try:
            v = float(SR.candidate_routed_rich_metrics(gq[m], b_smiles[r], st_pos, {}, st_neg, 0.5)[10])
        except KeyError:
            continue
        diffs.append(abs(v - g2[r]))
        if len(diffs) >= 20000:
            break
    diffs = np.asarray(diffs)
    ctrl["recompute_from_installed_shared_stores_vs_cube"] = {
        "what": ("shortlisted dev04 candidates whose every needed simulation the installed shared GLACIER v2 stores "
                 "(build/glacier_v2/simulations_pos, simulations_neg; same checkpoint SHA-256) happen to hold: recomputed channel against "
                 "the cube's stored value"),
        "n": int(len(diffs)), "max_abs_diff": float(f"{diffs.max():.3e}") if len(diffs) else None,
        "share_exact_1e-9": r4((diffs <= 1e-9).mean()) if len(diffs) else None, "share_within_1e-3": r4((diffs <= 1e-3).mean()) if len(diffs) else None}
    ctrl["similarity_function_parity"] = {
        "what": ("the GLACIER channel's similarity (setrank.rich_spectrum_metrics hybrid, the cube's builder) against the ICEBERG "
                 "backfill's (simulated.spectrum_similarity hybrid) on sampled oracle pairs; the oracle uses each channel's own"),
        "n": len(fn_parity), "max_abs_diff": float(f"{max(fn_parity):.3e}") if fn_parity else None}
    record["controls"] = ctrl

    # ---------------------------------------------------------------------------------------------- the readings
    spec = J.preset_arrangement(PRESET, cube_dir=DEV04_CUBE)
    spec_o = dict(spec, glacier_col=["scarf_oracle", "g2_hybrid"], iceberg_col=["scarf_oracle", "iceberg_hybrid"])
    variants = {"control_identity": (g2, ic), "oracle_answer_rule_i": (g2_i, ic_i), "oracle_answer_maxsim": (g2_m, ic_m),
                "oracle_answer_and_wrong": (g2_w, ic_w), "oracle_answer_same_class_refs": (g2_s, ic_s)}
    cov_of = {name: (cov_sc if name == "oracle_answer_same_class_refs" else covered) for name in variants}
    # information only, added after the 25-molecule smoke run and before the full run: the answers GLACIER v2's training
    # could have held (the simulator's tables excluded only the development answers with trained_on false)
    tr = pq.read_table(TRAINED_ON_TABLE, columns=["source_dataset", "molecule_id", "trained_on"],
                       filters=[("source_dataset", "in", list(DC.DEV_DATASETS))]).to_pandas()
    tr_map = {(d, str(m)): bool(t) for d, m, t in zip(tr.source_dataset, tr.molecule_id, tr.trained_on)}
    trained_on = np.array([tr_map.get((d, m), True) for d, m in zip(mt.dataset, mids)])
    mt["trained_on"] = trained_on
    sub = {"answer_not_trained_on": ~trained_on, "answer_trained_on": trained_on}
    inproc: dict[str, Any] = {}
    pms: dict[str, pd.DataFrame] = {}
    for name, (gv, iv) in variants.items():
        pms[name] = score(molecules, base, variant_channels(channels, gv, iv, base), spec_o)
        inproc[name] = readings(base_pm, pms[name], masks, cov_of[name], sub=sub)
        log(f"  {name}: np_cho noref covered {inproc[name]['noref']['np_cho']['covered_only'].get('diff')} "
            f"whole {inproc[name]['noref']['np_cho']['whole_slice'].get('diff')}")
    idr = inproc["control_identity"]
    ctrl["identity_readback_in_process"] = {
        "all_zero": bool(all(idr[mo][s]["whole_slice"]["diff"] == 0 and idr[mo][s]["whole_slice"]["better"] == 0 and idr[mo][s]["whole_slice"]["worse"] == 0
                             for mo in MODES for s in SLICES_B)),
        "every_molecule_identical": bool(all(np.array_equal(np.nan_to_num(pms["control_identity"][f"rr_{mo}"].to_numpy(np.float64), nan=-1),
                                                            np.nan_to_num(base_pm[f"rr_{mo}"].to_numpy(np.float64), nan=-1)) for mo in MODES))}
    # coverage
    cov_tab: dict[str, Any] = {}
    for s in SLICES_B:
        mk = masks[s]
        ck = cov_kind[mk]
        cov_tab[s] = {"n": int(mk.sum()), "answer_among_candidates": int((mt.answer_row.to_numpy()[mk] >= 0).sum()),
                      "answer_in_shortlist": int(mt.answer_in_shortlist.to_numpy()[mk].sum()),
                      "any_spectrum_with_same_adduct_twins_reference": int((n_cov_spec[mk] > 0).sum()),
                      "all_spectra_with_reference": int(((n_cov_spec[mk] > 0) & (n_cov_spec[mk] == n_spec[mk])).sum()),
                      "covered": int(covered[mk].sum()), "covered_share": r4(covered[mk].mean()),
                      "covered_glacier_full": int((ck == "glacier_full").sum()), "covered_glacier_partial": int((ck == "glacier_partial").sum()),
                      "covered_iceberg_full": int((ck == "iceberg_full").sum())}
    ref_tab: dict[str, Any] = {}
    if len(ri):
        for ds, g in ri.groupby("dataset"):
            ref_tab[ds] = {"covered_query_spectra": int(len(g)), "share_same_instrument_class": r4(g.same_class.mean()),
                           "ref_class": {str(k): int(v) for k, v in g.ref_class.value_counts().items()},
                           "ref_library_top": {str(k): int(v) for k, v in g.ref_library.value_counts().head(6).items()},
                           "median_ce_distance_ev": r4(np.nanmedian(g.ce_distance)) if np.isfinite(g.ce_distance).any() else None,
                           "share_query_ce_known": r4(g.query_ce_known.mean()), "median_candidate_refs": float(g.n_candidates.median()),
                           "mean_oracle_rule_i": r4(g.oracle_rule_i.mean()), "mean_oracle_maxsim": r4(g.oracle_maxsim.mean())}
    cvm = covered & dev
    cube_val = np.where(mt.answer_g2_cube.notna().to_numpy(), mt.answer_g2_cube.to_numpy(np.float64), mt.answer_ic_cube.to_numpy(np.float64))
    orc_i = mt.answer_oracle_rule_i.to_numpy(np.float64)
    record["b_oracle"] = {
        "label": ORACLE_LABEL,
        "flatters_the_idea": ("Only the answer gets a real spectrum; the wrong candidates keep their imperfect GLACIER v2 simulations, while a "
                              "truly better simulator would also make some wrong isomers look more like the query (oracle_answer_and_wrong "
                              "gives the wrong candidates that have a real reference of their own its similarity too). oracle_answer_maxsim "
                              "chooses, per query spectrum, the reference most similar to the query: it uses the query to choose."),
        "may_understate": ("A real reference of the answer is not a perfect timsTOF simulation: it often comes from another instrument class "
                           "or lab (reference_choice). oracle_answer_same_class_refs counts only references of the query's instrument "
                           "class. On answers GLACIER v2 could have trained on (trained_on true), its own value may already be close to "
                           "a memorized spectrum; the covered_only_answer_not_trained_on readings leave them out."),
        "coverage": cov_tab, "excluded_partial": excluded, "excluded_partial_same_class": exc_sc,
        "covered_same_class_refs": {s_: int((cov_sc & masks[s_]).sum()) for s_ in SLICES_B}, "reference_choice": ref_tab,
        "answer_value_shift": {"what": "the answer's channel value over the covered molecules: the cube's, and the oracle's",
                               "n_covered": int(cvm.sum()), "mean_cube_value": r4(np.nanmean(cube_val[cvm])) if cvm.any() else None,
                               "mean_oracle_rule_i": r4(np.nanmean(orc_i[cvm])) if cvm.any() else None,
                               "mean_oracle_maxsim": r4(np.nanmean(mt.answer_oracle_maxsim.to_numpy(np.float64)[cvm])) if cvm.any() else None,
                               "share_oracle_below_cube": r4((orc_i[cvm] < cube_val[cvm]).mean()) if cvm.any() else None,
                               "by_dataset": {ds: {"n": int((cvm & (mt.dataset.to_numpy() == ds)).sum()),
                                                   "mean_cube_value": r4(np.nanmean(cube_val[cvm & (mt.dataset.to_numpy() == ds)])),
                                                   "mean_oracle_rule_i": r4(np.nanmean(orc_i[cvm & (mt.dataset.to_numpy() == ds)])),
                                                   "mean_oracle_maxsim": r4(np.nanmean(mt.answer_oracle_maxsim.to_numpy(np.float64)[cvm & (mt.dataset.to_numpy() == ds)])),
                                                   "share_oracle_rule_i_below_cube": r4((orc_i[cvm & (mt.dataset.to_numpy() == ds)]
                                                                                         < cube_val[cvm & (mt.dataset.to_numpy() == ds)]).mean())}
                                              for ds in DC.DEV_DATASETS if (cvm & (mt.dataset.to_numpy() == ds)).any()}},
        "wrong_candidates": {"pairs_scored": n_pairs, "candidates_changed": n_wrong_changed},
        "readings_in_process": inproc,
    }
    for mode in MODES:
        for name in variants:
            mt[f"place_{mode}_{name}"] = pms[name][f"place_{mode}"].to_numpy()
        mt[f"place_{mode}_baseline"] = base_pm[f"place_{mode}"].to_numpy()

    if not a.smoke:
        log("the whole-slice readings through judge.py cube (CLI, --no-log)")
        record["b_oracle"]["judge_cli"] = run_cli(variants, base, inproc)
        ctrl["identity_readback_cli_all_zero"] = bool(all(record["b_oracle"]["judge_cli"]["control_identity"][mo][s]["diff"] == 0
                                                          and record["b_oracle"]["judge_cli"]["control_identity"][mo][s]["better"] == 0
                                                          and record["b_oracle"]["judge_cli"]["control_identity"][mo][s]["worse"] == 0
                                                          for mo in MODES for s in SLICES_B))
        if not a.skip_refit:
            log("(b) second reading: the simulated channel's weight refit out of fold (w >= 0, variance locked)")
            np_mask = dev & np.isin(molecules.dataset.astype(str).to_numpy(), DC.NP_DATASETS)
            record["b_oracle"]["oof_refit"] = oof_refit(molecules, base, channels, spec, spec_o,
                                                        variant_channels(channels, g2_i, ic_i, base), masks, covered, np_mask, fold, base_pm)
        log("(c) the inputs on this box")
        record["c_inputs"] = part_c(table)

    # ------------------------------------------------------------------------------------------------ stop rule
    nr = inproc["oracle_answer_rule_i"]["noref"]
    cho, env = nr["np_cho"]["covered_only"], nr["enveda_0_4"]["covered_only"]
    a_flat = bool(cho.get("n", 0) == 0 or cho["ci95"][0] <= 0.0)
    b_flat = bool(env.get("n", 0) == 0 or env["ci95"][0] <= 0.0)
    stop = bool(a_flat and b_flat)
    scaled = nr["np_cho"]["whole_scaled_to_full_coverage"]
    old_stop = bool((scaled is None or scaled < ORIG_GATE) or (env.get("diff", 0.0) <= 0.0))
    record["stop_rule"] = {
        "rule": ("STOP only if oracle_answer_rule_i over the covered molecules in noref has its np_cho 95% interval including zero or under it "
                 "AND its enveda_0_4 95% interval including zero or under it; otherwise PHASE 0 PASSED"),
        "np_cho_covered_noref": {"diff": cho.get("diff"), "ci95": cho.get("ci95"), "n": cho.get("n"), "about_zero_or_below": a_flat},
        "enveda_0_4_covered_noref": {"diff": env.get("diff"), "ci95": env.get("ci95"), "n": env.get("n"), "no_gain": b_flat},
        "stop": stop, "outcome": "STOPPED AT PHASE 0" if stop else "PHASE 0 PASSED",
        "original_brief_rule_for_information": {"rule": "stop if noref np_cho whole-slice scaled to full coverage < +0.020 OR covered enveda_0_4 noref diff <= 0",
                                                "np_cho_scaled": scaled, "enveda_covered_diff": env.get("diff"), "would_stop": old_stop},
    }
    record["seconds"] = round(time.time() - t_start, 1)
    out_dir = WORK if a.smoke else RESULTS
    outp = out_dir / ("smoke_phase0_ceiling.json" if a.smoke else "phase0_ceiling.json")
    outp.write_text(json.dumps(record, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    mt.to_parquet(out_dir / ("smoke_oracle_per_molecule.parquet" if a.smoke else "phase0_oracle_per_molecule.parquet"), index=False)
    log(f"wrote {outp}; stop rule: {record['stop_rule']['outcome']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
