"""How many constitutional isomers the top-20 formulas have: the size of the space a generator would have to cover.

No exact count exists for a formula of the size the test holds (the published counts stop at 18 heavy atoms), so this
is an extrapolation and is reported as one. The published exact counts below (Surge, MAYGEN, OMG/MOLGEN; each a formula
enumerated in full under the lowest valences, Kekule structures counted separately) are fitted by least squares as

    log10(isomers) = a + b x heavy atoms + c x RDBE

and the fit is applied to every formula of the dev molecules' shortlists (shortlist.py) and to the answers' formulas.
The published points span 10 to 18 heavy atoms; the median shortlisted formula has about 30. Counts grow faster than
exponentially in the atom count (the one published fit for chemical space as a whole is 0.584 N log N, Polishchuk et
al. 2013), so a line fitted at 10-18 atoms and read at 30 is a lower bound in spirit, not an estimate to quote to a
digit.

Beside it, the budget a "generate, then look up" stage has in the competition's notebook: 9 hours on 4 vCPUs for
about 400 molecules of 20 formulas each, at the measured cost of making a structure's database key (5,500 InChIKeys a
second per core on this box, legacy-pipeline/research_notes/Candidate molecule pool generation/enumeration_combinatorial.md).

  .venv/bin/python -I pipeline/results/formula_to_isomer/scripts/isomer_counts.py

Writes pipeline/results/formula_to_isomer/isomer_counts.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.formula.rules import ELEMENTS, pack_keys, parse_formula, rdbe, unpack_keys  # noqa: E402

RESULTS = ROOT / "pipeline" / "results" / "formula_to_isomer"
BUILD = ROOT / "build" / "isomers"
BANDS = [157, 300, 500, 700, 900, 1200]
BAND_LABELS = [f"{a}-{b}" for a, b in zip(BANDS[:-1], BANDS[1:])]

SURGE = "Surge, Table 1 (McKay, Yirik, Steinbeck 2022, doi 10.1186/s13321-022-00604-9)"
MAYGEN = "MAYGEN, Table 4 and README (Yirik, Sorokina, Steinbeck 2021, doi 10.1186/s13321-021-00529-9)"
OMG = "OMG, Tables 2-3, MOLGEN's counts (Peironcely et al. 2012, doi 10.1186/1758-2946-4-21)"
PUBLISHED = [  # (formula, isomers, source)
    ("C10H10N2O", 13_290_477_420, SURGE), ("C9H13NO3S", 20_902_484_656, SURGE), ("C9H9NO4", 21_964_168_804, SURGE),
    ("C10H11NO2S", 93_330_898_027, SURGE), ("C10H16O5", 1_092_378_303, SURGE), ("C9H17NO5", 1_652_346_465, SURGE),
    ("C6H11NO7S", 2_375_932_807, SURGE), ("C7H14N2O6", 4_193_416_397, SURGE), ("C8H13NO6", 5_639_328_954, SURGE),
    ("C8H16N2O5", 5_955_022_220, SURGE), ("C9H18N2O4", 5_979_199_394, SURGE), ("C13H18O2", 6_316_260_274, SURGE),
    ("C8H14N2O5", 27_692_853_176, SURGE), ("C11H12O4", 31_627_481_929, SURGE), ("C7H10N2O6", 40_946_033_849, SURGE),
    ("C8H11NO5S", 89_694_168_554, SURGE), ("C11H15NO3", 95_541_477_841, SURGE), ("C9H9NO5", 113_165_341_837, SURGE),
    ("C8H10N2O5", 187_389_585_693, SURGE), ("C10H10ClNO3", 232_824_605_597, SURGE), ("C12H13NO2", 427_207_647_324, SURGE),
    ("C10H10N2O3", 1_511_861_775_412, SURGE), ("C12H22N2O2", 59_576_199_503, SURGE), ("C9H16N2O5", 176_162_377_006, SURGE),
    ("C10H13NO5", 552_024_644_350, SURGE), ("C8H14N2O5S", 699_785_343_381, SURGE), ("C10H11NO5", 1_182_104_108_010, SURGE),
    ("C9H12N2O5", 1_795_817_811_706, SURGE), ("C5H13N4O5PS", 2_029_911_211_739, SURGE), ("C13H26N2O3", 303_023_674_167, SURGE),
    ("C7H9NO2", 3_237_132, MAYGEN), ("C5H6N2O3", 4_513_867, MAYGEN), ("C8H7NO", 5_005_355, MAYGEN), ("C7H6N2O", 10_504_307, MAYGEN),
    ("C7H10O4", 1_428_242, MAYGEN), ("C8H10O3", 3_869_189, MAYGEN), ("C9H12O2", 3_276_662, MAYGEN), ("C9H11NO", 25_895_621, MAYGEN),
    ("C9H7NO", 49_865_161, MAYGEN), ("C10H14O2", 16_422_284, MAYGEN), ("C10H12O2", 42_261_751, MAYGEN), ("C11H10O", 79_818_477, MAYGEN),
    ("C12H20O", 6_100_808, MAYGEN), ("C12H18O", 28_140_012, MAYGEN), ("C10H16O", 452_458, MAYGEN),
    ("C5H10O5", 18_092, OMG), ("C5H9NO4", 440_821, OMG), ("C6H12O6", 267_258, OMG), ("C9H10O3", 48_496_265, OMG),
    ("C9H11NO2", 277_810_163, OMG), ("C5H4N4O3", 464_899_034, OMG), ("C6H12O7", 767_569, OMG), ("C6H10O7", 3_183_337, OMG),
    ("C7H14O7", 4_106_823, OMG), ("C6H10O8", 8_568_129, OMG),
]
# the notebook: 9 hours, 4 vCPUs, about 400 molecules, 20 formulas each; a database key costs one InChIKey
NOTEBOOK = {"hours": 9, "cores": 4, "molecules": 400, "formulas": 20, "inchikeys_per_core_second": 5500}
H = ELEMENTS.index("H")


def features(counts: np.ndarray) -> np.ndarray:
    heavy = counts.sum(axis=1) - counts[:, H]
    return np.stack([np.ones(len(counts)), heavy, rdbe(counts)], axis=1)


def fit() -> dict:
    counts = np.array([parse_formula(f) for f, _, _ in PUBLISHED], np.int64)
    y = np.log10(np.array([n for _, n, _ in PUBLISHED], np.float64))
    x = features(counts)
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    res = y - x @ coef
    return {"coef": coef, "points": len(y), "heavy_range": [int(x[:, 1].min()), int(x[:, 1].max())], "r2": float(1 - res.var() / y.var()),
            "residual_sd_log10": float(res.std(ddof=3)), "sources": sorted({s for _, _, s in PUBLISHED})}


def q(x, p, digits=1):
    x = pd.Series(x).dropna().to_numpy(np.float64)
    return round(float(np.quantile(x, p)), digits) if len(x) else None


def reading(d: pd.DataFrame) -> dict:
    """d: one row per molecule (answer's heavy atoms and log10 isomers; its shortlist's median, smallest and summed log10)."""
    full = d[d.complete]
    return {"molecules": int(len(d)),
            "answer": {"heavy_atoms": {"median": q(d.answer_heavy, .5, 0), "p10": q(d.answer_heavy, .1, 0), "p90": q(d.answer_heavy, .9, 0)},
                       "log10_isomers": {"median": q(d.answer_log10, .5), "p10": q(d.answer_log10, .1), "p90": q(d.answer_log10, .9)},
                       "share_within_published_sizes": round(float((d.answer_heavy <= 18).mean()), 4)},
            "shortlist": {"molecules_with_a_complete_list": int(len(full)),
                          "heavy_atoms_median_formula": q(full.list_heavy_median, .5, 0),
                          "log10_isomers_median_formula": {"median": q(full.list_log10_median, .5), "p10": q(full.list_log10_median, .1), "p90": q(full.list_log10_median, .9)},
                          "log10_isomers_smallest_formula": {"median": q(full.list_log10_min, .5), "p10": q(full.list_log10_min, .1)},
                          "log10_isomers_all_20": {"median": q(full.list_log10_sum, .5), "p10": q(full.list_log10_sum, .1), "p90": q(full.list_log10_sum, .9)},
                          "share_of_molecules_whose_20_fit_the_notebook": round(float((full.list_log10_sum <= full.budget_log10).mean()), 4) if len(full) else None}}


def main() -> None:
    f = fit()
    coef = f["coef"]
    per_molecule_budget = NOTEBOOK["hours"] * 3600 * NOTEBOOK["cores"] * NOTEBOOK["inchikeys_per_core_second"] / NOTEBOOK["molecules"]
    record = {"fit": {"log10_isomers": f"{coef[0]:.3f} + {coef[1]:.3f} x heavy atoms + {coef[2]:.3f} x RDBE", "intercept": round(float(coef[0]), 4),
                      "per_heavy_atom": round(float(coef[1]), 4), "per_rdbe": round(float(coef[2]), 4), "points": f["points"], "heavy_atom_range": f["heavy_range"],
                      "r2": round(f["r2"], 3), "residual_sd_log10": round(f["residual_sd_log10"], 2), "sources": f["sources"]},
              "notebook": {**NOTEBOOK, "structures_keyed_in_all": NOTEBOOK["hours"] * 3600 * NOTEBOOK["cores"] * NOTEBOOK["inchikeys_per_core_second"],
                           "structures_keyed_per_molecule": per_molecule_budget, "log10_per_molecule": round(float(np.log10(per_molecule_budget)), 2),
                           "structures_keyed_per_formula": per_molecule_budget / NOTEBOOK["formulas"]},
              "sets": {}}
    for tier in (1, 2):
        short = pd.read_parquet(BUILD / f"shortlist_t{tier}.parquet")
        known = pd.read_csv(RESULTS / f"known_isomers_t{tier}.csv", usecols=["molecule_id", "slice", "would_be", "band", "same_formula_all"])
        ans = pd.read_parquet(ROOT / "build" / "benchmark" / f"tier{tier}_answers.parquet", columns=["molecule_id", "molecular_formula"]).set_index("molecule_id")
        top = short[short.in_top20]
        c = unpack_keys(top.formula_key.to_numpy(np.uint64))
        x = features(c)
        top = top.assign(heavy=x[:, 1], log10=x @ coef)
        g = top.groupby("molecule_id")
        lists = pd.DataFrame({"list_heavy_median": g.heavy.median(), "list_log10_median": g.log10.median(), "list_log10_min": g.log10.min(),
                              "list_log10_sum": g.log10.apply(lambda v: float(np.log10(np.sum(10.0 ** v.to_numpy())))),
                              "complete": g.method.first() != "estimated"})
        rows = []
        for m in known.molecule_id:
            cnt = parse_formula(ans.molecular_formula[m])
            if cnt is None:
                rows.append({"molecule_id": m})
                continue
            xa = features(np.asarray(cnt, np.int64)[None, :])
            rows.append({"molecule_id": m, "answer_heavy": float(xa[0, 1]), "answer_log10": float((xa @ coef)[0])})
        d = known.merge(pd.DataFrame(rows), on="molecule_id").merge(lists, left_on="molecule_id", right_index=True, how="left")
        d["complete"] = d.complete.fillna(False).astype(bool)
        d["budget_log10"] = np.log10(per_molecule_budget)
        d["known_share_log10"] = np.log10(d.same_formula_all.clip(lower=1)) - d.answer_log10
        sets = {f"tier{tier}_all": d}
        if tier == 1:
            sets = {"tier1_test_like": d[d.slice.isin(["np", "tb"])], **sets}
        for name, s in sets.items():
            rec = reading(s)
            rec["known_isomers_over_all_isomers_log10_median"] = q(s.known_share_log10, .5)
            rec["by_band"] = {b: reading(s[s.band == b]) for b in BAND_LABELS if (s.band == b).any()}
            record["sets"][name] = rec
    (RESULTS / "isomer_counts.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: record[k] for k in ("fit", "notebook")}, indent=1))
    for name, rec in record["sets"].items():
        print(name, json.dumps({k: v for k, v in rec.items() if k != "by_band"}))
        for b, r in rec["by_band"].items():
            print("   ", b, r["molecules"], "answer heavy", r["answer"]["heavy_atoms"]["median"], "answer log10", r["answer"]["log10_isomers"]["median"],
                  "list median log10", r["shortlist"]["log10_isomers_median_formula"]["median"], "smallest", r["shortlist"]["log10_isomers_smallest_formula"]["median"])


if __name__ == "__main__":
    main()
