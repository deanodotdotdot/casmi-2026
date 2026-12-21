"""The stages built so far by ion mode and adduct: for the dev molecules, is the answer's formula first, and is it among
the 20 handed on, when the molecule has only positive spectra, only negative ones, or both, and when it has neither an
[M+H]+ nor an [M-H]- spectrum? And how many dev molecules carry each of the test's ten adducts at all? Measured for the
design note pipeline/docs/isomer-reranking.md ("Negative mode and the other adducts").

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/by_ion_mode.py

Reads the isomer stage's committed per-molecule reading (pipeline/results/formula_to_isomer/recall_top20_t{1,2}.csv) and
the `adducts` and `ion_modes` columns of build/benchmark/tier{1,2}_answers.parquet; tier 1 without the held-out slice,
filtered as the file is read. The GNPS uploads in no database are left out of tier 1's "in a database" set as on the
recall page. Writes pipeline/results/isomer_rank/by_ion_mode.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula_to_isomer import RESULTS as ISOMERS, ROOT  # noqa: E402
from pipeline.formula_to_isomer.recall import held_out  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1]
TEST_ADDUCTS = ("[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-")
PLAIN = ("[M+H]+", "[M-H]-")


def molecules(tier: int) -> pd.DataFrame:
    final = held_out()
    flt = [("molecule_id", "not in", final)] if tier == 1 else None
    a = pq.read_table(ROOT / "build" / "benchmark" / f"tier{tier}_answers.parquet", columns=["molecule_id", "adducts", "ion_modes"], filters=flt).to_pandas()
    r = pd.read_csv(ISOMERS / f"recall_top20_t{tier}.csv", usecols=["molecule_id", "set", "formula_in_top", "answer_formula_rank"])
    if tier == 1 and set(final) & set(r.molecule_id):
        raise RuntimeError("the reading holds held-out molecules")
    d = r.merge(a, on="molecule_id", how="left", validate="one_to_one")
    d["adduct_set"] = d.adducts.map(lambda s: frozenset(x.strip() for x in s.split(",") if x.strip()))
    d["mode"] = d.ion_modes.map(lambda s: "both" if ("positive" in s and "negative" in s) else ("negative only" if "negative" in s else "positive only"))
    d["plain"] = d.adduct_set.map(lambda s: "has [M+H]+ or [M-H]-" if s & set(PLAIN) else "neither")
    d["first"] = d.answer_formula_rank == 1
    return d


def read(g: pd.DataFrame, by: str) -> dict:
    return {k: {"molecules": int(len(h)), "formula_first": round(float(h["first"].mean()), 4), "formula_in_the_20": round(float(h.formula_in_top.mean()), 4)}
            for k, h in g.groupby(by)}


def main() -> None:
    out = {"reads": "pipeline/results/formula_to_isomer/recall_top20_t{1,2}.csv; build/benchmark/tier{1,2}_answers.parquet (adducts, ion_modes)", "held_out_excluded": True, "sets": {}}
    for tier in (1, 2):
        d = molecules(tier)
        sets = {"tier2_all": d} if tier == 2 else {"tier1_test_like": d[d.set == "tier1_test_like"], "tier1_gnps_in_a_database": d[d.set == "tier1_gnps_in_a_database"]}
        for name, g in sets.items():
            out["sets"][name] = {"molecules": int(len(g)), "by_ion_mode": read(g, "mode"), "by_plain_adduct": read(g, "plain"),
                                 "molecules_with_adduct": {a: int(g.adduct_set.map(lambda s, a=a: a in s).sum()) for a in TEST_ADDUCTS}}
    (RESULTS / "by_ion_mode.json").write_text(json.dumps(out, indent=1) + "\n")
    for name, v in out["sets"].items():
        print(f"{name} ({v['molecules']:,}): {v['by_ion_mode']}\n   {v['by_plain_adduct']}\n   {v['molecules_with_adduct']}")


if __name__ == "__main__":
    main()
