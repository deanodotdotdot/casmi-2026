"""What each tier of the pool buys: the share of test-like molecules it holds, and how crowded a 5 ppm mass window is.

Test-like sets (metric keys): the benchmark's tier-1 slices (np = enveda-np-examples, tb = TIMS-Bench, gnps = train's
timsTOF uploads), and enveda-180 (synthetic screening compounds, the organisers' "different region of chemical space")
as the contrast. Crowding: for every tier-1 molecule's exact mass, the number
of pool rows within PPM of it, in tier A alone and in the whole pool.

Run: .venv/bin/python -I pool/coverage.py   -> results/pool/coverage.json and results/pool/README.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pool import BUILD, RESULTS, ROOT  # noqa: E402
from pool.build import FLAGS  # noqa: E402

PPM = 5.0
POOL = BUILD / "pool.parquet"
TIER1 = ROOT / "build" / "benchmark" / "tier1_answers.parquet"
CLEAN = ROOT / "build" / "clean"


def test_like_sets() -> dict[str, set[str]]:
    a = pd.read_parquet(TIER1, columns=["molecule_key", "slice"])
    sets = {f"tier1 {s}": set(a.molecule_key[a.slice == s]) for s in ("np", "tb", "gnps")}
    t = pq.read_table(CLEAN / "train.parquet", columns=["molecule_key", "ingest_lib"])
    keys, libs = t.column("molecule_key").to_pylist(), t.column("ingest_lib").to_pylist()
    sets["enveda-180 (synthetic contrast)"] = {k for k, l in zip(keys, libs) if l == "enveda-180" and k}
    return sets


def main() -> None:
    pool = pq.read_table(POOL, columns=["molecule_key", "exact_mass", "tier", "cid"] + FLAGS)
    key = np.array(pool.column("molecule_key").to_pylist(), dtype=object)
    tier = pool.column("tier").to_numpy(zero_copy_only=False)
    flags = {f: pool.column(f).to_numpy(zero_copy_only=False) for f in FLAGS}
    in_pubchem = pool.column("cid").to_numpy() >= 0
    linked = np.zeros(len(key), bool)  # tier A through PubChem's links alone, without COCONUT or library membership
    for f in FLAGS:
        if f not in ("in_coconut", "in_library"):
            linked |= flags[f]
    index = {k: i for i, k in enumerate(key)}
    report = {"sets": {}, "crowding": {}}
    for name, keys in test_like_sets().items():
        rows = np.array([index[k] for k in keys if k in index])
        row = {"n": len(keys), "in_pool": len(rows), "tier_A": int((tier[rows] == "A").sum()) if len(rows) else 0,
               "in_pubchem": int(in_pubchem[rows].sum()) if len(rows) else 0, "linked_via_pubchem": int(linked[rows].sum()) if len(rows) else 0,
               "in_neither_pubchem_nor_coconut": int((~in_pubchem[rows] & ~flags["in_coconut"][rows]).sum()) if len(rows) else 0}
        for f in FLAGS:
            row[f] = int(flags[f][rows].sum()) if len(rows) else 0
        report["sets"][name] = row
    mass = pool.column("exact_mass").to_numpy()
    a_mass = mass[tier == "A"]
    t1 = pd.read_parquet(TIER1, columns=["exact_mass"]).exact_mass.to_numpy()
    for label, m in [("tier A", a_mass), ("tier A + B", mass)]:
        lo = np.searchsorted(m, t1 * (1 - PPM * 1e-6)); hi = np.searchsorted(m, t1 * (1 + PPM * 1e-6))
        n = hi - lo
        harmonic = np.cumsum(1.0 / np.arange(1, 26))  # H_1 .. H_25
        n_pos = np.maximum(n, 1)
        random_mrr = harmonic[np.minimum(n_pos, 25) - 1] / n_pos  # expected MRR@25 of a random order when the answer is in the window
        report["crowding"][label] = {"rows": int(len(m)), "window_ppm": PPM, "median": float(np.median(n)), "p25": float(np.percentile(n, 25)),
                                     "p75": float(np.percentile(n, 75)), "p90": float(np.percentile(n, 90)), "max": int(n.max()),
                                     "share_at_most_25": float((n <= 25).mean()), "random_order_mrr25": float(random_mrr.mean()),
                                     "random_order_hit25": float(np.minimum(25.0 / n_pos, 1.0).mean())}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "coverage.json").write_text(json.dumps(report, indent=1) + "\n")
    lines = ["# The candidate pool", "", "Built by `pool/pubchem.py`, `pool/build.py`; this page by `pool/coverage.py`. Counts: `build_counts.json`, `pubchem_counts.json`.", "",
             "## Coverage of test-like molecules", "",
             "Every benchmark molecule is a library molecule and library membership is a tier-A flag, so `tier A` is 100 % by construction;",
             "`linked via PubChem` is the share tier A would reach through PubChem's biology links alone (any flag other than COCONUT and library).", "",
             "| set | molecules | in pool | in PubChem | linked via PubChem | in neither PubChem nor COCONUT | " + " | ".join(FLAGS) + " |", "|---|---|---|---|---|---|" + "---|" * len(FLAGS)]
    for name, r in report["sets"].items():
        lines.append(f"| {name} | {r['n']:,} | {r['in_pool']:,} | {r['in_pubchem']:,} | {r['linked_via_pubchem']:,} | {r['in_neither_pubchem_nor_coconut']:,} | " + " | ".join(f"{r[f]:,}" for f in FLAGS) + " |")
    lines += ["", f"## Crowding of a {PPM:g} ppm mass window at the tier-1 molecules' masses", "",
              "`random order` is the expected MRR@25 and hit@25 of proposing the window in random order when the answer is in it (what `formula_random` does).", "",
              "| pool | rows | median | p75 | p90 | max | share with at most 25 | random order MRR@25 | random order hit@25 |", "|---|---|---|---|---|---|---|---|---|"]
    for label, c in report["crowding"].items():
        lines.append(f"| {label} | {c['rows']:,} | {c['median']:g} | {c['p75']:g} | {c['p90']:g} | {c['max']:,} | {c['share_at_most_25']:.3f} | {c['random_order_mrr25']:.3f} | {c['random_order_hit25']:.3f} |")
    lines += anchor_lines()
    lines += reading(report)
    (RESULTS / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def anchor_lines() -> list[str]:
    """The benchmark anchors run with the tier-A pool (`benchmark/baselines.py --pool build/pool/pool.parquet --pool-tiers A
    --label-suffix @poolA`), next to the same anchors on the benchmark's own COCONUT + library pool."""
    bench = ROOT / "results" / "benchmark"
    rows = []
    for tier in (1, 2):
        for method in ("formula_random", "cosine_padded", "router"):
            cells = []
            for cond in ("class1", "class2"):
                for suffix in ("", "@poolA"):
                    f = bench / f"{method}{suffix}_t{tier}_{cond}.scores.json"
                    cells.append(f"{json.loads(f.read_text())['mrr']:.3f}" if f.exists() else "")
            if any(cells):
                rows.append(f"| tier {tier} | {method} | " + " | ".join(cells) + " |")
    if not rows:
        return []
    return ["", "## Benchmark anchors with the tier-A pool (MRR@25)", "",
            "`base` is the benchmark's COCONUT + library pool (721,133 molecules), `tier A` this pool's tier A; `results/benchmark/*@poolA*`.", "",
            "| benchmark | method | class 1, base | class 1, tier A | class 2, base | class 2, tier A |", "|---|---|---|---|---|---|"] + rows


def reading(report: dict) -> list[str]:
    s, c = report["sets"], report["crowding"]
    np_, gnps, env = s["tier1 np"], s["tier1 gnps"], s["enveda-180 (synthetic contrast)"]
    return ["", "## What it says", "",
            f"- **Natural products are reached by the links.** Of the {np_['n']} Enveda natural-product examples, {np_['linked_via_pubchem']} are in tier A through "
            f"PubChem's biology links alone and {np_['in_coconut']} are in COCONUT; tier A would hold them without the library.",
            f"- **The gnps slice is largely outside every database.** Of its {gnps['n']:,} molecules, {gnps['in_pubchem']:,} are in PubChem at all, "
            f"{gnps['linked_via_pubchem']:,} are biology-linked, and {gnps['in_neither_pubchem_nor_coconut']:,} are in neither PubChem nor COCONUT: "
            f"natural-product derivatives (bile-acid amides and esters, glycoside esters) that are class 3 by the organisers' definition. "
            f"That slice is the benchmark's proxy for class 3.",
            f"- **Synthetic screening compounds are tier B.** Of {env['n']:,} enveda-180 molecules, {env['in_pubchem']:,} are in PubChem and {env['linked_via_pubchem']} "
            f"are biology-linked: a pool that stops at tier A cannot propose a synthetic molecule, which the test's scope includes.",
            f"- **Crowding.** A {PPM:g} ppm window holds a median of {c['tier A']['median']:g} tier-A candidates ({c['tier A + B']['median']:g} with tier B), "
            f"so a random order scores an expected {c['tier A']['random_order_mrr25']:.3f} on tier A and {c['tier A + B']['random_order_mrr25']:.3f} on the whole pool "
            f"when the answer is in the window. Tier B is only usable behind a ranker, and tier A already needs one.",
            "- **The submission default is tier A** (`predict.POOL_TIERS`): the same fill as before with a wider net, at a cost on class 2 that the anchor table shows."]


if __name__ == "__main__":
    main()
