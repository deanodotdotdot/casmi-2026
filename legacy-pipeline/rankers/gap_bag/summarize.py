"""gap-bag: the seed noise and the five-seed bag, from the five quick screens (seeds 1 to 4 and the bag, each read
against the shared base arm, seed 0).

For every dev group, refs-0 subset and the two board deltas it records
- the four "seed s minus seed 0" differences, their mean and largest absolute value, and the standard deviation of
  the five single fits' readings;
- the bag's difference to the base with its interval (from the bag's screen) and whether it lies outside the range
  of the four reseeds;
- the bag minus the mean of the five single fits (the same molecules, paired; bootstrap over molecules, 2,000
  resamples, seed 0): what averaging gives over a typical single fit, free of seed 0's own luck;
- the manager's random-column control at the same rounds beside it.

  python -I rankers/gap_bag/summarize.py --screens build/quickscreen --out results/gap/bag
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SEEDS = (1, 2, 3, 4)
BOARD, TEST_LIKE = "expected_board_p2B_0.2", "test_like_board"


def r4(x) -> float:
    return round(float(x), 4)


def boot(d: np.ndarray, n_boot: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return [r4(np.percentile(means, 2.5)), r4(np.percentile(means, 97.5))]


def screen_rows(doc: dict) -> dict:
    """{row: (delta, ci95)} of one screen: the groups, the refs-0 subsets and the two board deltas."""
    rows = {k: (v["delta"], v["ci95"]) for k, v in doc["groups"].items()}
    rows.update({k: (v["delta"], v["ci95"]) for k, v in doc["test_like"].items() if k != "board"})
    b = doc["expected_board"]["mean"]["0.2"]
    rows[BOARD] = (b["delta"], b["ci95"])
    rows[TEST_LIKE] = (doc["test_like"]["board"]["delta"], doc["test_like"]["board"]["ci95"])
    return rows


def main() -> None:
    from rankers import quickscreen as Q
    from rankers import realistic as R
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--screens", required=True, help="the directory holding seed1 .. seed4 and bag5")
    ap.add_argument("--out", required=True, help="the results directory (summary.json, summary.md)")
    a = ap.parse_args()
    q, out = Path(a.screens).resolve(), Path(a.out)
    dirs = {**{f"seed{s}": q / f"seed{s}" for s in SEEDS}, "bag": q / "bag5"}
    screens = {k: json.loads((d / "screen.json").read_text()) for k, d in dirs.items()}
    per = {k: {g: pd.DataFrame(v) for g, v in json.loads((d / "evaluation/result.json").read_text())["per_molecule"].items()}
           for k, d in dirs.items()}
    refs = pd.read_parquet(Q.INPUT / "build/benchmark/tier1_answers.parquet", columns=["molecule_id", "refs"])
    refs = dict(zip(refs.molecule_id.astype(str), refs.refs.astype(str)))
    rows, paired = {}, {}  # paired: row -> per-molecule (bag - mean of the five single fits)
    for g in Q.GROUPS:
        mol = per["bag"][g]["molecule_id"].astype(str).to_numpy()
        base = per["bag"][g]["baseline_rr"].to_numpy(np.float64)
        for s in SEEDS:  # the same molecules in the same order, the same base arm
            f = per[f"seed{s}"][g]
            if not (f["molecule_id"].astype(str).to_numpy() == mol).all() or not np.array_equal(f["baseline_rr"].to_numpy(np.float64), base):
                raise SystemExit(f"{g}: seed {s}'s read is not over the bag's molecules and base")
        single = np.stack([base] + [per[f"seed{s}"][g]["candidate_rr"].to_numpy(np.float64) for s in SEEDS])
        bag = per["bag"][g]["candidate_rr"].to_numpy(np.float64)
        masks = {g: np.ones(len(mol), bool)}
        if g != "class1_refs":
            masks[g + "_refs0"] = np.array([refs.get(m) == "0" for m in mol])
        for name, m in masks.items():
            d = (bag - single.mean(axis=0))[m]
            paired[name] = (mol[m], d)
            rows[name] = {"n": int(m.sum()), "single_fit_mrr": [r4(x) for x in single[:, m].mean(axis=1)],
                          "single_fit_sd": r4(single[:, m].mean(axis=1).std(ddof=1)), "bag_mrr": r4(bag[m].mean()),
                          "bag_minus_mean_single": {"delta": r4(d.mean()), "ci95": boot(d, Q.BOOT, Q.SEED),
                                                    "better": int((d > 0).sum()), "worse": int((d < 0).sum())}}
    # the board deltas of "bag minus the mean single fit", composed as the screen composes them
    parts = {R.CLASS1: paired["class1_refs"], R.CLASS2A: paired["class2_A"], R.REGROUPED: paired["regrouped_kept"],
             R.REGROUPED_RESAMPLED: paired["regrouped_resampled"]}
    b = R.board_reading(parts, regrouped="mean")["0.2"]
    rows[BOARD] = {"bag_minus_mean_single": {"delta": r4(b["delta"]), "ci95": b["ci95"]}}
    c1, c2a = paired["class1_refs"][1], paired["class2_A_refs0"][1]
    reg0 = (paired["regrouped_kept_refs0"][1] + paired["regrouped_resampled_refs0"][1]) / 2.0
    rows[TEST_LIKE] = {"bag_minus_mean_single": {
        "delta": r4(Q.P1 * c1.mean() + Q.P2A * c2a.mean() + Q.P2B * reg0.mean()),
        "ci95": Q.boot_mean([(c1, Q.P1), (c2a, Q.P2A), (reg0, Q.P2B)])}}
    seed_rows = {s: screen_rows(screens[f"seed{s}"]) for s in SEEDS}
    bag_rows = screen_rows(screens["bag"])
    null = {}
    for name in ("null_random_r720", "null_random"):
        p = Q.INPUT / "build/quickscreen" / name / "screen.json"
        if p.exists():
            null[name] = {k: {"delta": v[0], "ci95": v[1]} for k, v in screen_rows(json.loads(p.read_text())).items()}
    for name, row in rows.items():
        d = [seed_rows[s][name][0] for s in SEEDS]
        row["seed_minus_base"] = {f"seed{s}": {"delta": seed_rows[s][name][0], "ci95": seed_rows[s][name][1]} for s in SEEDS}
        row["seed_minus_base_mean"] = r4(np.mean(d))
        row["seed_minus_base_max_abs"] = r4(np.max(np.abs(d)))
        row["seed_minus_base_range"] = [r4(min(d)), r4(max(d))]
        bd, bci = bag_rows[name]
        row["bag_minus_base"] = {"delta": bd, "ci95": bci, "outside_reseed_range": bool(bd > max(d) or bd < min(d)),
                                 "above_every_reseed": bool(bd > max(d)), "exceeds_largest_abs_reseed": bool(abs(bd) > np.max(np.abs(d)))}
        for k, v in null.items():
            row[k] = v.get(name)
    groups = [n for n in rows if not n.endswith("_refs0") and n not in (BOARD, TEST_LIKE)]
    subsets = [n for n in rows if n.endswith("_refs0")]
    floor = {"groups_max_abs": max(rows[n]["seed_minus_base_max_abs"] for n in groups),
             "refs0_subsets_max_abs": max(rows[n]["seed_minus_base_max_abs"] for n in subsets),
             "expected_board_max_abs": rows[BOARD]["seed_minus_base_max_abs"], "test_like_board_max_abs": rows[TEST_LIKE]["seed_minus_base_max_abs"],
             "groups_single_fit_sd_max": max(rows[n]["single_fit_sd"] for n in groups),
             "refs0_subsets_single_fit_sd_max": max(rows[n]["single_fit_sd"] for n in subsets)}
    fits = {k: json.loads((d / "fit.json").read_text()) for k, d in dirs.items()}
    doc = {"what": "gap-bag: seed noise and the five-seed bag (rankers/gap_bag/summarize.py)",
           "base": screens["bag"]["base"], "screens": {k: str(d) for k, d in dirs.items()},
           "fits": {k: {"seed": f.get("seed"), "seeds": f.get("seeds"), "rounds": f["rounds"], "threads": f["threads"], "seconds": f["seconds"]} for k, f in fits.items()},
           "definitions": {"seed_minus_base": "each row's delta of the screen 'seed s minus seed 0' (screen.json)",
                           "single_fit_mrr": "the five single fits' readings, seeds 0 to 4", "single_fit_sd": "their sample standard deviation",
                           "bag_minus_base": "the bag's screen against seed 0, its paired interval; outside_reseed_range: beyond the four reseeds' [min, max]",
                           "bag_minus_mean_single": f"per molecule, the bag's reciprocal rank minus the mean of the five single fits'; bootstrap over molecules, {Q.BOOT} resamples, seed {Q.SEED}",
                           BOARD: "the screen's expected board delta, regrouped term the mean of the two tables, p2B 0.2",
                           TEST_LIKE: screens["bag"]["test_like"]["board"]["definition"],
                           "null_random_r720": "the manager's random-column control at the base's 720 rounds; null_random: the same column at its own 363 rounds"},
           "noise_floor": floor, "rows": rows}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(doc, indent=1) + "\n")

    def pm(v: float) -> str:
        return f"{v:+.4f}"

    def ci(v: dict | None) -> str:
        return "n/a" if not v else f"{pm(v['delta'])} [{pm(v['ci95'][0])}, {pm(v['ci95'][1])}]"

    lines = ["Seed noise: seed s minus seed 0 (the shared base arm), 720 rounds, 8 threads.", "",
             "| row | n | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | mean | largest abs | SD of the 5 fits |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, row in rows.items():
        d = [row["seed_minus_base"][f"seed{s}"]["delta"] for s in SEEDS]
        lines.append(f"| {name} | {row.get('n', '')} | {row['single_fit_mrr'][0]:.4f} | " if "n" in row else f"| {name} | | | ")
        lines[-1] += " | ".join(pm(x) for x in d) + f" | {pm(row['seed_minus_base_mean'])} | {row['seed_minus_base_max_abs']:.4f} | " + \
            (f"{row['single_fit_sd']:.4f} |" if "single_fit_sd" in row else " |")
    lines += ["", "The five-seed bag (seeds 0 to 4) against the same base, the reseeds' range, the bag against the mean single fit, and the random-column control at 720 rounds.", "",
              "| row | bag - seed 0 [95 %] | reseeds' [min, max] | outside the range | bag - mean single fit [95 %] | random column - seed 0 [95 %] |", "|---|---|---|---|---|---|"]
    for name, row in rows.items():
        b = row["bag_minus_base"]
        lo, hi = row["seed_minus_base_range"]
        lines.append(f"| {name} | {ci(b)} | [{pm(lo)}, {pm(hi)}] | {'yes' if b['outside_reseed_range'] else 'no'} | {ci(row['bag_minus_mean_single'])} | {ci(row.get('null_random_r720'))} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps(floor))


if __name__ == "__main__":
    main()
