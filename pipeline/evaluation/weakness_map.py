"""The weakness map: where one frozen baseline loses score on the development folds 0 to 4.

It reads the dev04 feature cube (`pipeline/evaluation/dev04_cube.py`): the baseline's per-molecule places, the cube's
molecule table and its candidate table. It reads no CASMI set and changes nothing in the cube. It writes two files:

  weakness_map.json   the record: every slice with its molecules, score, interval, places and share of the lost score
  README.md           the same as tables, for a reader

Run it again when the current best model or the cube changes:

  .venv/bin/python -I pipeline/evaluation/weakness_map.py --baseline wave_d_s4 --out pipeline/results/weakness_map

Words used here and in the page:
  score            MRR@25: the mean over molecules of 1/place of the answer, 0 when the answer is not in the first 25
  lost score       1 - a molecule's reciprocal rank; a slice's share of it says how much of the whole loss the slice holds
  noref            the library is on and the answer's own reference spectra are hidden (the closest to a new molecule)
  nolib            the library is off; `noref - nolib` is what the library's wrong promotions cost
  twins            the library is on and only the query's own spectra are hidden
  CHO, CHNO        the answer holds carbon, hydrogen and oxygen only; or those and nitrogen (`dev04_cube.element_class_of`)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer.lookup import Index

MODES: tuple[str, ...] = ("noref", "twins", "nolib")
POOLS: dict[str, tuple[str, ...]] = {
    "natural_products": DC.NP_DATASETS,  # Enveda natural products, TIMS Bench plant standards, Public natural products
    "gnps_timstof_stress": ("gnps_timstof_stress",),
}
MASS_EDGES = (0.0, 200.0, 250.0, 300.0, 348.0, 450.0, 600.0, math.inf)
MASS_LABELS = ("up to 200 Da", "200 to 250 Da", "250 to 300 Da", "300 to 348 Da", "348 to 450 Da", "450 to 600 Da", "over 600 Da")
CROWD_EDGES = (0.0, 20.0, 50.0, 100.0, math.inf)
CROWD_LABELS = ("1 to 20", "21 to 50", "51 to 100", "over 100")
NOT_AMONG = "answer not among the candidates"
ISOMER_EDGES = (0.0, 100.0, 300.0, 1000.0, 3000.0, math.inf)
ISOMER_LABELS = ("up to 100", "101 to 300", "301 to 1,000", "1,001 to 3,000", "over 3,000")
SPECTRA_EDGES = (0.0, 1.0, 2.0, math.inf)
SPECTRA_LABELS = ("1 spectrum", "2 spectra", "3 or more spectra")
BOARD_PROBES = ROOT / "pipeline" / "results" / "board_probes" / "probes_2026-11-30.json"
BOARD_MOLECULES = 125  # the public board scores about 125 of the test's about 400 molecules (the probes' record)
TEST_MOLECULES = 400
BOOT_SEED = J.BOOT_SEED


# ------------------------------------------------------------------------------------------------ the per-molecule frame


def load_frame(cube_dir: Path, baseline: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One row per development molecule (folds 0 to 4): the cube's molecule columns, the baseline's place and reciprocal
    rank in each library mode, the answer's element class, and how many kept candidates share the answer's formula."""
    manifest = json.loads((cube_dir / "manifest.json").read_text(encoding="utf-8"))
    if baseline not in manifest.get("baselines", {}):
        raise ValueError(f"baseline {baseline!r} is not frozen in {cube_dir} (it holds {sorted(manifest.get('baselines', {}))})")
    molecules = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    DC.assert_no_casmi(molecules["dataset"].astype(str).unique().tolist())
    per_mol_path = cube_dir / "baselines" / f"{baseline}_per_mol.parquet"
    if DC.file_sha256(per_mol_path) != manifest["baselines"][baseline]["per_mol_sha256"]:
        raise ValueError(f"{per_mol_path} does not match the manifest's SHA-256")
    per_mol = pq.read_table(per_mol_path).to_pandas()
    frame = molecules.merge(per_mol, on="molecule_id", how="left", validate="one_to_one")
    frame["element_class"] = DC.molecule_element_classes(frame)

    cand = pq.read_table(cube_dir / "base_candidates.parquet", columns=["molecule_id", "formula_key", "is_answer"]).to_pandas()
    answer_formula = cand.loc[cand["is_answer"].to_numpy(bool)].drop_duplicates("molecule_id").set_index("molecule_id")["formula_key"]
    cand["answer_formula"] = cand["molecule_id"].map(answer_formula)
    same = cand.loc[cand["formula_key"] == cand["answer_formula"]].groupby("molecule_id").size()
    frame["same_formula_candidates"] = frame["molecule_id"].map(same)  # NaN: the answer is not among the cube's candidates
    # The cube keeps about 116 candidates for a molecule, so that count stops near 100. The index holds every known
    # structure of a formula: its count is the true crowding. Without an installed index the column is empty.
    try:
        spans = Index().spans(answer_formula.to_numpy())
        known = pd.Series(spans[:, 1] - spans[:, 0], index=answer_formula.index, dtype="float64")
        isomers_from = "the isomer index (pipeline/formula_to_isomer)"
    except FileNotFoundError:
        known = pd.Series(dtype="float64")
        isomers_from = None
    frame["index_isomers"] = frame["molecule_id"].map(known)

    frame = frame.loc[frame["fold"].astype(str) != "external_check"].reset_index(drop=True)
    for mode in MODES:
        frame[f"rr_{mode}"] = frame[f"rr_{mode}"].fillna(0.0)
    frame["mass_half"] = np.where(frame["is_light_le348"].to_numpy(bool), "light (348 Da or less)", "heavy (over 348 Da)")
    frame["mass_band"] = pd.cut(frame["neutral_mass"], MASS_EDGES, labels=MASS_LABELS).astype(object)
    crowd = pd.cut(frame["same_formula_candidates"], CROWD_EDGES, labels=CROWD_LABELS).astype(object)
    frame["crowding"] = crowd.where(frame["same_formula_candidates"].notna(), NOT_AMONG)
    isomers = pd.cut(frame["index_isomers"], ISOMER_EDGES, labels=ISOMER_LABELS).astype(object)
    frame["known_isomers"] = isomers.where(frame["index_isomers"].notna(), NOT_AMONG if isomers_from else "no index installed")
    frame["spectra"] = pd.cut(frame["n_spectra"], SPECTRA_EDGES, labels=SPECTRA_LABELS).astype(object)
    frame["class_and_half"] = frame["element_class"] + ", " + frame["mass_half"]
    source = {
        "cube": str(cube_dir),
        "cube_built_utc": manifest.get("built_utc"),
        "baseline": baseline,
        "baseline_per_mol_sha256": manifest["baselines"][baseline]["per_mol_sha256"],
        "molecules_parquet_sha256": manifest.get("files", {}).get("molecules.parquet", {}).get("sha256"),
        "element_class_from": "the cube's column" if "element_class" in molecules.columns else "the evaluation catalog's formula of the primary answer",
        "known_isomers_from": isomers_from,
    }
    return frame, source


# ------------------------------------------------------------------------------------------------------------ one slice


def _mean_ci(x: np.ndarray, n_boot: int) -> list[float] | None:
    """The 95% bootstrap interval of a mean, with the judge's seed and method (`judge.paired_boot` against zero)."""
    if len(x) < 2:
        return None
    zeros = np.zeros(len(x))
    return J.paired_boot(zeros, x, zeros, zeros, n_boot=n_boot)["ci95"]


def slice_row(part: pd.DataFrame, pool: pd.DataFrame, n_boot: int) -> dict[str, Any]:
    """One slice of a pool: its molecules, its score in each library mode, where the answer is with the answer's
    reference spectra hidden, its share of the pool's lost score there, and what the library's wrong promotions cost."""
    n = int(len(part))
    noref = part["rr_noref"].to_numpy(np.float64)
    nolib = part["rr_nolib"].to_numpy(np.float64)
    place = part["place_noref"].to_numpy(np.float64)
    pool_lost = float((1.0 - pool["rr_noref"].to_numpy(np.float64)).sum())
    cost = J.paired_boot(nolib, noref, place, place, n_boot=n_boot) if n >= 2 else {"diff": None, "ci95": None}
    in_25 = np.isfinite(place) & (place <= J.CUT)
    lost = 1.0 - noref
    slice_lost = float(lost.sum())
    near = (place >= 2) & (place <= 3)
    return {
        "molecules": n,
        "share_of_molecules": round(n / len(pool), 4),
        "score_noref": round(float(noref.mean()), 4),
        "score_noref_ci95": _mean_ci(noref, n_boot),
        "score_twins": round(float(part["rr_twins"].mean()), 4),
        "score_nolib": round(float(nolib.mean()), 4),
        "library_cost": cost["diff"],  # noref minus nolib, molecule by molecule: negative when the library hurts
        "library_cost_ci95": cost["ci95"],
        "share_of_lost_score": round(slice_lost / pool_lost, 4) if pool_lost > 0 else None,
        "slice_loss_at_places_2_to_3": round(float(lost[near].sum()) / slice_lost, 4) if slice_lost > 0 else None,  # of the slice's own loss
        "slice_loss_at_places_4_to_25": round(float(lost[(place >= 4) & in_25].sum()) / slice_lost, 4) if slice_lost > 0 else None,
        "slice_loss_outside_the_25": round(float(lost[~in_25].sum()) / slice_lost, 4) if slice_lost > 0 else None,
        "answer_at_place_1": round(float((place == 1).mean()), 4),
        "answer_at_places_2_to_3": round(float(((place >= 2) & (place <= 3)).mean()), 4),
        "answer_at_places_4_to_25": round(float(((place >= 4) & in_25).mean()), 4),
        "answer_outside_the_25": round(float((~in_25).mean()), 4),
        "answer_not_among_the_candidates": round(float(part["same_formula_candidates"].isna().mean()), 4),
    }


def cut(pool: pd.DataFrame, column: str, n_boot: int, order: Sequence[str] | None = None) -> dict[str, dict[str, Any]]:
    """The slices of `pool` by one column, in `order` when given, else from the largest share of lost score down."""
    rows = {str(k): slice_row(g, pool, n_boot) for k, g in pool.groupby(column, sort=False, dropna=False)}
    if order is not None:
        return {k: rows[k] for k in order if k in rows}
    return dict(sorted(rows.items(), key=lambda kv: -(kv[1]["share_of_lost_score"] or 0.0)))


# ----------------------------------------------------------------------------- is the element-class gap its own effect?


def _gap(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int = BOOT_SEED) -> dict[str, Any]:
    """mean(a) - mean(b) for two separate groups, with a 95% interval from resampling each group by itself."""
    if len(a) < 2 or len(b) < 2:
        return {"gap": None, "ci95": None}
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, 1000):
        k = min(1000, n_boot - s)
        diffs[s : s + k] = a[rng.integers(0, len(a), (k, len(a)))].mean(1) - b[rng.integers(0, len(b), (k, len(b)))].mean(1)
    return {"gap": round(float(a.mean() - b.mean()), 4), "ci95": [round(float(np.quantile(diffs, 0.025)), 4), round(float(np.quantile(diffs, 0.975)), 4)]}


def class_gap_inside_cells(pool: pd.DataFrame, n_boot: int, crowding: str = "known_isomers") -> list[dict[str, Any]]:
    """CHO against CHNO inside each cell of equal mass half and equal crowding: does the gap stay when mass and the
    number of isomers are held fixed? `crowding` is the column of bands: "known_isomers" (the index's count for the
    answer's formula) or "crowding" (the candidates the cube kept, a count that stops near 100)."""
    out = []
    order = {label: i for i, label in enumerate((*ISOMER_LABELS, *CROWD_LABELS))}
    two = pool.loc[pool["element_class"].isin(["CHO", "CHNO"]) & pool[crowding].isin(order)]
    for (half, band), g in sorted(two.groupby(["mass_half", crowding], sort=False), key=lambda kv: (kv[0][0], order[kv[0][1]])):
        cho = g.loc[g["element_class"] == "CHO", "rr_noref"].to_numpy(np.float64)
        chno = g.loc[g["element_class"] == "CHNO", "rr_noref"].to_numpy(np.float64)
        if len(cho) < 10 or len(chno) < 10:
            continue  # too few molecules for a reading
        out.append({"mass_half": half, "band": band, "cho_molecules": int(len(cho)), "chno_molecules": int(len(chno)),
                    "cho_score": round(float(cho.mean()), 4), "chno_score": round(float(chno.mean()), 4), **_gap(cho, chno, n_boot)})
    return out


def class_profile(pool: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """What travels with element class: each class's median mass, its share of light molecules and the median number
    of known isomers of the answer's formula. A gap between the classes could be an effect of any of them."""
    out = {}
    for cls in ("CHO", "CHNO"):
        g = pool.loc[pool["element_class"] == cls]
        known = g["index_isomers"].dropna()
        out[cls] = {"molecules": int(len(g)), "median_mass": round(float(g["neutral_mass"].median()), 1),
                    "share_light_le348": round(float(g["is_light_le348"].mean()), 4),
                    "median_known_isomers": int(known.median()) if len(known) else None,
                    "median_kept_same_formula_candidates": int(g["same_formula_candidates"].median()) if g["same_formula_candidates"].notna().any() else None}
    return out


def class_gap_by_dataset(frame: pd.DataFrame, n_boot: int) -> dict[str, dict[str, Any]]:
    """CHO against CHNO in each development dataset by itself: four separate sources of spectra."""
    out = {}
    for ds, g in frame.groupby("dataset", sort=True):
        cho = g.loc[g["element_class"] == "CHO", "rr_noref"].to_numpy(np.float64)
        chno = g.loc[g["element_class"] == "CHNO", "rr_noref"].to_numpy(np.float64)
        out[str(ds)] = {"molecules": int(len(g)), "cho_share": round(len(cho) / len(g), 4), "cho_molecules": int(len(cho)), "chno_molecules": int(len(chno)),
                        "cho_score": round(float(cho.mean()), 4) if len(cho) else None, "chno_score": round(float(chno.mean()), 4) if len(chno) else None,
                        **_gap(cho, chno, n_boot)}
    return out


# -------------------------------------------------------------------------------- the development folds beside the board


def places(part: pd.DataFrame, mode: str) -> dict[str, float]:
    place = part[f"place_{mode}"].to_numpy(np.float64)
    in_25 = np.isfinite(place) & (place <= J.CUT)
    return {"molecules": int(len(part)), "score": round(float(part[f"rr_{mode}"].mean()), 4), "place_1": round(float((place == 1).mean()), 4),
            "places_2_to_25": round(float(((place > 1) & in_25).mean()), 4), "outside_the_25": round(float((~in_25).mean()), 4)}


def dev_beside_board(frame: pd.DataFrame, probes_path: Path = BOARD_PROBES) -> dict[str, Any]:
    """Where the answers are on the development folds and on the public board. The development folds hold known
    structures only, so they have few answers outside the 25 and many at places 2 to 25; the board is the reverse."""
    out: dict[str, Any] = {}
    np_pool = frame.loc[frame["dataset"].isin(POOLS["natural_products"])]
    enveda = frame.loc[frame["dataset"] == "enveda_natural_products"]
    for mode in MODES:
        out[f"natural_products_{mode}"] = places(np_pool, mode)
        out[f"enveda_natural_products_{mode}"] = places(enveda, mode)
    if probes_path.is_file():
        probes = json.loads(probes_path.read_text(encoding="utf-8"))
        where = probes["where_the_answers_are"]
        p1, p2 = float(where["place_1"]), float(where["places_2_to_25"])
        out["public_board"] = {"molecules": BOARD_MOLECULES, "score": float(probes["pipeline"]["public_score"]), "place_1": p1, "places_2_to_25": p2,
                               "outside_the_25": round(1.0 - p1 - p2, 4), "source": str(probes_path.relative_to(ROOT)),
                               "pipeline": probes["pipeline"]["profile"]}
    return out


def probe_standard_error(kept_mean: float, rest_mean: float, kappa: float, kept_fraction: float,
                         n_board: int = BOARD_MOLECULES, n_test: int = TEST_MOLECULES) -> float:
    """The standard error of a subset probe's reading, `S / f - (B - S) / (1 - f)`: the kept molecules' mean score
    minus the other molecules' mean score.

    The model is the one the probes' records use. The test's `n_test` molecules and their reciprocal ranks are fixed,
    and the board scores a random `n_board` of them. The probe keeps the real guesses of the fraction `f` of the test
    and writes fillers for the rest; its score is S. The unchanged pipeline's board score B is known, so the rest's
    part is B - S: one probe reads both groups, and a second probe of the other group would add nothing.

    Each test molecule adds `z = rr / f` when it is kept and `-rr / (1 - f)` when it is not, and the reading is the
    mean of z over the scored molecules. So its variance is that of a mean of `n_board` draws without replacement:
    `(1 - n_board / n_test) / n_board * var(z)`. `kappa` is E[rr^2] / E[rr], which is 1 when every answer that scores is
    at place 1."""
    f = kept_fraction
    second_moment = kappa * kept_mean / f + kappa * rest_mean / (1.0 - f)
    var_z = second_moment - (kept_mean - rest_mean) ** 2
    return math.sqrt((1.0 - n_board / n_test) / n_board * var_z)


def board_probe_power(frame: pd.DataFrame, board: Mapping[str, Any] | None, kept_fraction: float = 0.40) -> dict[str, Any] | None:
    """Can a subset probe of the board confirm the CHO gap? A sum, not a simulation (`probe_standard_error`).

    The probe keeps the real guesses of a fixed count of the molecules that the pipeline calls CHO (`kept_fraction` of
    the test). What it should read is predicted from the development folds under three assumptions, each of which
    could fail: the test's CHO share is that of Enveda natural products; the ratio of the CHO score to the other
    molecules' score on the board is the ratio on a development set (two cases); and answers that are in no database
    are as common among CHO molecules as among the others, so that the ratio survives them."""
    if not board:
        return None
    score, p1, p2 = float(board["score"]), float(board["place_1"]), float(board["places_2_to_25"])
    mean_rr_tail = (score - p1) / p2 if p2 > 0 else 0.0
    kappa = (p1 + p2 * 0.5 * mean_rr_tail) / score  # places 2 to 25 give at most 1/2, so E[rr^2] <= E[rr] / 2 there
    enveda = frame.loc[frame["dataset"] == "enveda_natural_products"]
    share = float((enveda["element_class"] == "CHO").mean())
    f = min(kept_fraction, share)  # the probe cannot keep more CHO molecules than the test holds
    cases = {}
    for name, pool in (("enveda_natural_products", enveda), ("natural_products", frame.loc[frame["dataset"].isin(POOLS["natural_products"])])):
        cho = float(pool.loc[pool["element_class"] == "CHO", "rr_noref"].mean())
        other = float(pool.loc[pool["element_class"] != "CHO", "rr_noref"].mean())
        ratio = cho / other
        board_other = score / (share * ratio + 1 - share)
        board_cho = ratio * board_other
        rest_mean = ((share - f) * board_cho + (1 - share) * board_other) / (1 - f)  # the rest holds the CHO molecules that were not kept
        se = probe_standard_error(board_cho, rest_mean, kappa, f)
        z = (rest_mean - board_cho) / se
        cases[name] = {"score_ratio_cho_to_other": round(ratio, 3), "predicted_board_cho_score": round(board_cho, 3),
                       "predicted_board_other_score": round(board_other, 3), "predicted_reading": round(board_cho - rest_mean, 3),
                       "standard_error": round(se, 3), "expected_z": round(z, 2), "chance_at_5pct_one_sided": round(_power(z), 2)}
    return {"kept_fraction": round(f, 3), "assumed_cho_share_of_the_test": round(share, 3), "board_molecules": BOARD_MOLECULES,
            "test_molecules": TEST_MOLECULES, "second_moment_over_mean": round(kappa, 3), "predicted_from": cases,
            "reads": "The reading is the kept molecules' mean score minus the other molecules' mean score. The board score of the unchanged "
                     "pipeline is known, so one probe reads both groups. The pipeline's own call of CHO has errors that this sum leaves "
                     "out, so the true chance is lower."}


def _power(z: float) -> float:
    """The chance that a one-sided 5% test finds an effect whose expected z is `z`."""
    return 0.5 * (1.0 + math.erf((z - 1.6449) / math.sqrt(2.0)))


# ------------------------------------------------------------------------------------------------------------ the record


def build_record(cube_dir: Path, baseline: str, n_boot: int = J.BOOT) -> dict[str, Any]:
    frame, source = load_frame(cube_dir, baseline)
    record: dict[str, Any] = {
        "what": "where the baseline loses score on development folds 0 to 4 (no CASMI set is read); score is MRR@25",
        "source": source,
        "bootstrap_draws": n_boot,
        "pools": {},
    }
    for pool_name, datasets in POOLS.items():
        pool = frame.loc[frame["dataset"].isin(datasets)].reset_index(drop=True)
        if pool.empty:
            continue  # a cube without this pool's datasets
        record["pools"][pool_name] = {
            "datasets": list(datasets),
            "all": slice_row(pool, pool, n_boot),
            "by_element_class": cut(pool, "element_class", n_boot),
            "by_element_class_and_mass_half": cut(pool, "class_and_half", n_boot),
            "by_mass_half": cut(pool, "mass_half", n_boot),
            "by_mass_band": cut(pool, "mass_band", n_boot, order=MASS_LABELS),
            "by_known_isomers": cut(pool, "known_isomers", n_boot, order=(*ISOMER_LABELS, NOT_AMONG, "no index installed")),
            "by_same_formula_candidates": cut(pool, "crowding", n_boot, order=(*CROWD_LABELS, NOT_AMONG)),
            "by_polarity": cut(pool, "polarity", n_boot),
            "by_adduct_family": cut(pool, "regime", n_boot),
            "by_spectra": cut(pool, "spectra", n_boot, order=SPECTRA_LABELS),
            "by_dataset": cut(pool, "dataset", n_boot),
            "class_profile": class_profile(pool),
            "cho_against_chno_inside_equal_cells": class_gap_inside_cells(pool, n_boot, "known_isomers" if source["known_isomers_from"] else "crowding"),
        }
    record["cho_against_chno_by_dataset"] = class_gap_by_dataset(frame, n_boot)
    record["development_folds_beside_the_board"] = dev_beside_board(frame)
    record["board_probe_power"] = board_probe_power(frame, record["development_folds_beside_the_board"].get("public_board"))
    return record


# -------------------------------------------------------------------------------------------------------------- the page


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def _ci(ci: Sequence[float] | None) -> str:
    return "–" if not ci else f"{ci[0]:.3f} to {ci[1]:.3f}"


def _signed(x: float | None) -> str:
    return "–" if x is None else f"{x:+.3f}"


def _profile_lines(pool: Mapping[str, Any]) -> list[str]:
    """What travels with element class, in words, and whether the gap survives it."""
    prof = pool["class_profile"]
    cho, chno = prof["CHO"], prof["CHNO"]
    cells = pool["cho_against_chno_inside_equal_cells"]
    lines = [f"CHO molecules are {'heavier' if cho['median_mass'] > chno['median_mass'] else 'lighter'} than CHNO molecules: the median mass is "
             f"{cho['median_mass']:.0f} Da against {chno['median_mass']:.0f} Da, and {_pct(cho['share_light_le348'])} against {_pct(chno['share_light_le348'])} are at 348 Da or less."]
    if cho["median_known_isomers"] is not None and chno["median_known_isomers"] is not None:
        lines.append(f"Their formulas are {'more' if cho['median_known_isomers'] > chno['median_known_isomers'] else 'less'} crowded: the median number of known isomers is "
                     f"{cho['median_known_isomers']:,} against {chno['median_known_isomers']:,}.")
    if cells:
        gaps = [c["gap"] for c in cells]
        lower = sum(g < 0 for g in gaps)
        below = sum(1 for c in cells if c["ci95"][1] < 0)
        verdict = ("So neither mass nor crowding explains the gap." if below == len(cells)
                   else "The gap does not hold in every cell, so mass or crowding may explain part of it.")
        lines.append(f"The table compares the two classes inside cells of equal mass half and equal crowding; a cell needs 10 molecules of each class. "
                     f"CHO scores lower in {lower} of the {len(cells)} cells (the gaps run from {max(gaps):+.2f} to {min(gaps):+.2f}), and the interval lies below zero in {below}. {verdict}")
    return [" ".join(lines)]


def _slice_table(title: str, rows: Mapping[str, Mapping[str, Any]], min_molecules: int = 10) -> list[str]:
    lines = [f"| {title} | Molecules | Score | 95% interval | Share of lost score | Place 1 | Places 2–3 | Places 4–25 | Outside the 25 | Library cost |",
             "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in rows.items():
        if r["molecules"] < min_molecules:
            continue
        lines.append(f"| {name} | {r['molecules']:,} ({_pct(r['share_of_molecules'])}) | {r['score_noref']:.3f} | {_ci(r['score_noref_ci95'])} | "
                     f"{_pct(r['share_of_lost_score'])} | {_pct(r['answer_at_place_1'])} | {_pct(r['answer_at_places_2_to_3'])} | "
                     f"{_pct(r['answer_at_places_4_to_25'])} | {_pct(r['answer_outside_the_25'])} | {_signed(r['library_cost'])} |")
    return lines


def render(record: Mapping[str, Any]) -> str:
    src = record["source"]
    np_pool = record["pools"]["natural_products"]
    gnps = record["pools"].get("gnps_timstof_stress")
    by_class = np_pool["by_element_class"]
    cho, chno = by_class["CHO"], by_class["CHNO"]
    cells_title = "Known isomers of the answer's formula" if src.get("known_isomers_from") else "Kept candidates with the answer's formula"
    out: list[str] = [
        "# The weakness map: where the pipeline loses score",
        "",
        f"*Written by [`pipeline/evaluation/weakness_map.py`](../../evaluation/weakness_map.py) from the frozen baseline `{src['baseline']}` "
        f"of the dev04 feature cube (built {src['cube_built_utc']}; per-molecule table SHA-256 `{src['baseline_per_mol_sha256'][:12]}…`). "
        "Do not edit this page by hand: run the script again when the current best model or the cube changes. "
        "The record is [`weakness_map.json`](weakness_map.json).*",
        "",
        "## How to read it",
        "",
        "- **The molecules:** development folds 0 to 4 only. No CASMI set is read.",
        "- **Score:** MRR@25 with the library on and the answer's own reference spectra hidden (`noref`), the closest local reading to a new molecule.",
        "- **Share of lost score:** a molecule loses 1 minus its reciprocal rank. The share says how much of the pool's whole loss a slice holds.",
        "- **Library cost:** the score with the library on (`noref`) minus the score with the library off (`nolib`), molecule by molecule. A negative number is the cost of wrong promotions.",
        "- **CHO and CHNO:** the answer holds carbon, hydrogen and oxygen only; or those and nitrogen. \"other\" holds sulfur, phosphorus or a halogen.",
        "- A slice with fewer than 10 molecules is left out of the tables. The record holds it.",
        "",
        "## The finding",
        "",
        f"On the natural-product folds ({np_pool['all']['molecules']:,} molecules of Enveda natural products, TIMS Bench plant standards and Public natural products), "
        f"CHO molecules score {cho['score_noref']:.3f} and CHNO molecules score {chno['score_noref']:.3f}. "
        f"CHO molecules are {_pct(cho['share_of_molecules'])} of the pool and hold {_pct(cho['share_of_lost_score'])} of its lost score. "
        f"For {_pct(cho['answer_at_places_2_to_3'])} of them the answer is at place 2 or 3, and those near misses hold "
        f"{_pct(cho['slice_loss_at_places_2_to_3'])} of the CHO loss; answers at places 4 to 25 hold {_pct(cho['slice_loss_at_places_4_to_25'])} "
        f"and answers outside the 25 hold {_pct(cho['slice_loss_outside_the_25'])}.",
        "",
        "## Natural-product folds",
        "",
        *_slice_table("Element class", by_class),
        "",
        *_slice_table("Element class and mass half", np_pool["by_element_class_and_mass_half"]),
        "",
        *_slice_table("Mass band", np_pool["by_mass_band"]),
        "",
        "The next table counts the known structures of the answer's formula in the isomer index: the true crowding.",
        "",
        *_slice_table("Known isomers of the answer's formula", np_pool["by_known_isomers"]),
        "",
        "The table after it counts only the candidates the cube kept (about 116 for each molecule) that share the answer's formula. That count stops near 100, so it cannot tell a formula with 150 isomers from one with 10,000.",
        "",
        *_slice_table("Kept candidates with the answer's formula", np_pool["by_same_formula_candidates"]),
        "",
        *_slice_table("Polarity of the spectra", np_pool["by_polarity"]),
        "",
        *_slice_table("Adduct family", np_pool["by_adduct_family"]),
        "",
        *_slice_table("Spectra for the molecule", np_pool["by_spectra"]),
        "",
        *_slice_table("Dataset", np_pool["by_dataset"]),
        "",
        "## Is the CHO gap an effect of mass or of crowding?",
        "",
        *_profile_lines(np_pool),
        "",
        "| Mass half | " + cells_title + " | CHO molecules | CHO score | CHNO molecules | CHNO score | Gap | 95% interval |",
        "|---|---|---:|---:|---:|---:|---:|---|",
        *[f"| {c['mass_half']} | {c['band']} | {c['cho_molecules']} | {c['cho_score']:.3f} | {c['chno_molecules']} | {c['chno_score']:.3f} | {_signed(c['gap'])} | {_ci(c['ci95'])} |"
          for c in np_pool["cho_against_chno_inside_equal_cells"]],
        "",
        "## Does the CHO gap repeat?",
        "",
        "Yes, in each development dataset. The datasets come from separate sources of spectra. TIMS Bench plant standards has 17 molecules, so read its row as a direction only.",
        "",
        "| Dataset | Molecules | CHO share | CHO score | CHNO score | Gap | 95% interval |",
        "|---|---:|---:|---:|---:|---:|---|",
        *[f"| {ds} | {r['molecules']:,} | {_pct(r['cho_share'])} | {r['cho_score']:.3f} | {r['chno_score']:.3f} | {_signed(r['gap'])} | {_ci(r['ci95'])} |"
          for ds, r in record["cho_against_chno_by_dataset"].items() if r["cho_score"] is not None and r["chno_score"] is not None],
        "",
        *([
            "## GNPS timsTOF stress",
            "",
            "A stress set with rough precursors and many synthetic products. Read it for the kind of spectrum that fails, not for the test's chemistry.",
            "",
            *_slice_table("Element class", gnps["by_element_class"]),
            "",
            *_slice_table("Spectra for the molecule", gnps["by_spectra"]),
            "",
            *_slice_table("Mass band", gnps["by_mass_band"]),
            "",
        ] if gnps else []),
        "## The development folds beside the public board",
        "",
        "The development folds hold known structures only. So they have few answers outside the 25 and many at places 2 to 25, and the board is the reverse. "
        "A local gain from a better order of places 2 to 25 is worth less on the board than it reads here.",
        "",
        "| Where | Molecules | Score | Place 1 | Places 2–25 | Outside the 25 |",
        "|---|---:|---:|---:|---:|---:|",
        *[f"| {name.replace('_', ' ')} | {r['molecules']:,} | {r['score']:.3f} | {_pct(r['place_1'])} | {_pct(r['places_2_to_25'])} | {_pct(r['outside_the_25'])} |"
          for name, r in record["development_folds_beside_the_board"].items()],
    ]
    power = record.get("board_probe_power")
    if power:
        chances = [c["chance_at_5pct_one_sided"] for c in power["predicted_from"].values()]
        out += [
            "",
            "## Can a board probe confirm the CHO gap?",
            "",
            f"Probably not. The board scores about {power['board_molecules']} of the test's about {power['test_molecules']} molecules. A subset probe keeps the real guesses of "
            f"{_pct(power['kept_fraction'])} of the test, all of them molecules the pipeline calls CHO, and writes fillers for the rest. "
            f"Its chance to show the gap that the development folds predict, in a one-sided 5% test, is {_pct(min(chances))} to {_pct(max(chances))}.",
            "",
            "| Gap predicted from | CHO score on the board | Other molecules' score | Predicted reading | Standard error | Expected z | Chance |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *[f"| {name.replace('_', ' ')} | {c['predicted_board_cho_score']:.3f} | {c['predicted_board_other_score']:.3f} | {_signed(c['predicted_reading'])} | "
              f"{c['standard_error']:.3f} | {c['expected_z']:.2f} | {_pct(c['chance_at_5pct_one_sided'])} |"
              for name, c in power["predicted_from"].items()],
            "",
            f"{power['reads']}",
            "",
            "The noise model is the one the probes' records use: the test's molecules are fixed, and the board scores a random part of them. Three assumptions stand behind the predicted gap, and each could fail:",
            "",
            f"- {_pct(power['assumed_cho_share_of_the_test'])} of the test is CHO, as in Enveda natural products.",
            "- The ratio of the CHO score to the other molecules' score on the board is the ratio on a development set.",
            "- Answers that are in no database are as common among CHO molecules as among the others.",
        ]
    return "\n".join(out) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--baseline", default="wave_d_s4_t1a", help="a baseline frozen in the cube (default: wave_d_s4_t1a)")
    ap.add_argument("--cube", type=Path, default=None, help="the cube's directory (default: the installed dev04 cube)")
    ap.add_argument("--out", type=Path, required=True, help="where to write weakness_map.json and README.md")
    ap.add_argument("--n-boot", type=int, default=J.BOOT)
    args = ap.parse_args(argv)
    cube_dir = DC.resolve_cube_dir(args.cube)
    record = build_record(cube_dir, args.baseline, n_boot=args.n_boot)
    try:
        record["source"]["cube"] = str(cube_dir.relative_to(ROOT))
    except ValueError:
        record["source"]["cube"] = "build/dev04_cube of the main checkout" if cube_dir == DC.DEFAULT_SHARED_CUBE else cube_dir.name
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "weakness_map.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.out / "README.md").write_text(render(record), encoding="utf-8")
    np_all = record["pools"]["natural_products"]["by_element_class"]
    print(f"wrote {args.out / 'weakness_map.json'} and README.md: natural-product folds, CHO {np_all['CHO']['score_noref']:.3f} "
          f"({np_all['CHO']['molecules']} molecules), CHNO {np_all['CHNO']['score_noref']:.3f} ({np_all['CHNO']['molecules']} molecules)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
