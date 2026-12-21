"""The tier prior across ranker checkpoints: does a ranker retrained with tier-B hard negatives (final30B, final30B75)
do better than final30 when tier B enters behind a flat factor, the way the submitted merge admits it?

  .venv/bin/python -I benchmark/tierb_prior_checkpoints.py [--tags final30B final30B75] [--tables]

For final30 (the untagged tables) and each tagged checkpoint (benchmark/merge_features_ab.py --tag), on the whole
5 ppm windows of both tiers, the ranker alone (`mean`): T4's variant (c), the tier-B candidates' scores multiplied by g
before the sort (merge_tierb.two_stage_positions, g in merge_tierb.PRIOR_G; g = 1 is plain AB), and plain tier A
(re-tiered), per group (tier 1: the would-be-A, would-be-B and would-be-3 molecules and all; tier 2: all). For each
checkpoint and g, the paired difference against final30 at the same g (merge_experiments.paired: 1,000 resamples,
seed 0), and the class-2 share curve of merge_tierb.share_score, (1 - s) MRR(would-be A) + s MRR(would-be B) on tier 1,
at the merge's g = 0.6 and at each checkpoint's best g per share. The ranker alone, not the merge: the re-ranker's
features depend on the ranker's scores, so a checkpoint's merge would need its feature tables rebuilt and its trees
refit. Writes results/merge/tierb/prior_checkpoints.json; `--tables` prints the tables from it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402

from benchmark.merge_experiments import paired, rr_from_rank  # noqa: E402
from benchmark.merge_tierb import (PRIOR_G, RESULTS, SHARES, Windows, first_rank, group_reading, groups_of, load_ab, ranks_within, r0_rank,  # noqa: E402
                                   share_score, two_stage_positions)

OUT = RESULTS / "prior_checkpoints.json"
MERGE_G = 0.6  # the submitted merge's flat tier-B factor
GROUPS = {1: ("would_be_A", "would_be_B", "would_be_3", "all"), 2: ("all",)}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def prior_ranks(w: Windows) -> dict:
    """{'A': first-answer ranks on the re-tiered tier-A windows, g: first-answer ranks with the tier prior g}."""
    win, tb, score, mol, n = w.in_ppm[5.0], w.tier_b(), w.score["mean"], w.mol, w.n_mol
    r_ab = ranks_within(mol, score, w.urow, win)
    r_a = ranks_within(mol, score, w.urow, win & ~tb)
    r_b = ranks_within(mol, score, w.urow, win & tb)
    n_a = np.bincount(mol[win & ~tb], minlength=n)
    out = {"A": r0_rank(w, "A", "mean")}
    for g in PRIOR_G:
        out[g] = first_rank(w, two_stage_positions(mol, tb, r_ab, r_a, r_b, n_a, "c", g, score=score, tie=w.urow, win=win), n)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tags", nargs="+", default=["final30B", "final30B75"])
    ap.add_argument("--tables", action="store_true", help="print the tables from the written record")
    args = ap.parse_args()
    if args.tables:
        print(tables(json.loads(OUT.read_text())))
        return
    t_start = time.time()
    names = ["final30"] + list(args.tags)
    doc = {"what": "the ranker alone (mean) on the whole 5 ppm windows with the tier-B scores multiplied by g, per checkpoint, paired against final30 at the "
                   "same g; the class-2 share curve on tier 1", "merge_g": MERGE_G, "g": list(PRIOR_G), "shares": list(SHARES), "checkpoints": names,
           "readings": {}, "minus_final30": {}, "share_curve": {}}
    ranks, groups, ids = {}, {}, {}
    for tier in (1, 2):
        t2 = load_ab(tier)["class2"]  # final30's table: the groups and the molecule codes, the same for every checkpoint (checked by merge_tierb.py --tag)
        groups[tier] = {k: v for k, v in groups_of(t2, tier).items() if k in GROUPS[tier]}
        ids[tier] = t2.molecule_ids
        for name in names:
            w = Windows(tier, None if name == "final30" else name, n_mol=len(ids[tier]))
            ranks[(tier, name)] = prior_ranks(w)
            log(f"tier {tier} {name}: A and {len(PRIOR_G)} priors ranked")
    for name in names:
        rd, md = {}, {}
        for tier in (1, 2):
            for key, rk in ranks[(tier, name)].items():
                label = "A" if key == "A" else f"g={key:g}"
                rd[f"t{tier} {label}"] = group_reading(rk, groups[tier])
                if name != "final30":
                    ref = rr_from_rank(ranks[(tier, "final30")][key])
                    x = rr_from_rank(rk)
                    md[f"t{tier} {label}"] = {g: paired(x[m], ref[m], ids[tier][m]) for g, m in groups[tier].items()}
        doc["readings"][name] = rd
        if md:
            doc["minus_final30"][name] = md
        # the share curve on tier 1: at the merge's g, and the best of {A, every g} per share
        mrr = {k: (rd[f"t1 {'A' if k == 'A' else f'g={k:g}'}"]["would_be_A"]["mrr"], rd[f"t1 {'A' if k == 'A' else f'g={k:g}'}"]["would_be_B"]["mrr"])
               for k in ["A"] + list(PRIOR_G)}
        best = []
        for s in SHARES:
            k = max(mrr, key=lambda k: share_score(*mrr[k], s))
            best.append({"share": s, "best": "A" if k == "A" else k, "score": round(share_score(*mrr[k], s), 4)})
        doc["share_curve"][name] = {"at_merge_g": [{"share": s, "score": round(share_score(*mrr[MERGE_G], s), 4)} for s in SHARES], "best_per_share": best}
    # paired share-curve differences at the merge's g: (1 - s) d(would-be A) + s d(would-be B), per molecule over both groups
    doc["share_curve_minus_final30_at_merge_g"] = {}
    m_a, m_b = groups[1]["would_be_A"], groups[1]["would_be_B"]
    for name in names[1:]:
        x, ref = rr_from_rank(ranks[(1, name)][MERGE_G]), rr_from_rank(ranks[(1, "final30")][MERGE_G])
        recs = []
        for s in SHARES:
            # one weight per molecule so that the mean over the would-be-A and would-be-B molecules is the share score's difference
            wgt = np.zeros(len(x))
            wgt[m_a] = (1 - s) / m_a.sum()
            wgt[m_b] = s / m_b.sum()
            keep = m_a | m_b
            d = paired(x[keep] * wgt[keep] * keep.sum(), ref[keep] * wgt[keep] * keep.sum(), ids[1][keep])
            recs.append({"share": s, **d})
        doc["share_curve_minus_final30_at_merge_g"][name] = recs
    doc["seconds"] = round(time.time() - t_start, 1)
    OUT.write_text(json.dumps(doc, indent=1, default=float) + "\n")
    log(f"written to {OUT} ({doc['seconds']} s)")
    print(tables(doc))


def f3(v) -> str:
    return "-" if v is None else f"{v:.3f}"


def fd(d: dict) -> str:
    return f"{d['difference']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"


def tables(doc: dict) -> str:
    names, g0 = doc["checkpoints"], doc["merge_g"]
    L = [f"### The tier prior across checkpoints (the ranker alone, mean, 5 ppm; `results/merge/tierb/prior_checkpoints.json`)\n",
         "MRR@25 per checkpoint; tier-A windows (re-tiered) and the tier-B scores multiplied by g (g = 1: plain AB).\n"]
    head = "| reading | " + " | ".join(names) + " | " + " | ".join(f"{n} − final30" for n in names[1:]) + " |"
    L += [head, "|" + "---|" * (1 + 2 * len(names) - 1)]
    for tier in (1, 2):
        for key in ["A"] + [f"g={g:g}" for g in doc["g"]]:
            for grp in GROUPS[tier]:
                r = f"t{tier} {key}"
                cells = [f3(doc["readings"][n][r][grp]["mrr"]) for n in names]
                diffs = [fd(doc["minus_final30"][n][r][grp]) if grp in doc["minus_final30"][n][r] else "-" for n in names[1:]]
                L.append(f"| t{tier} {grp}, {key}{' (the merge)' if key == f'g={g0:g}' else ''} | " + " | ".join(cells) + " | " + " | ".join(diffs) + " |")
    L += ["", f"The class-2 share curve on tier 1, (1 − s) MRR(would-be A) + s MRR(would-be B): at the merge's g = {g0:g}, and the best of "
          "{A, every g} per share:\n", "| share s | " + " | ".join(f"{n} at g {g0:g}" for n in names) + " | " + " | ".join(f"{n} − final30 at g {g0:g}" for n in names[1:])
          + " | " + " | ".join(f"{n} best (choice)" for n in names) + " |", "|" + "---|" * (1 + 3 * len(names) - 1)]
    for i, s in enumerate(doc["shares"]):
        at = [f3(doc["share_curve"][n]["at_merge_g"][i]["score"]) for n in names]
        dd = [fd(doc["share_curve_minus_final30_at_merge_g"][n][i]) for n in names[1:]]
        bb = [f"{doc['share_curve'][n]['best_per_share'][i]['score']:.3f} ({doc['share_curve'][n]['best_per_share'][i]['best']})" for n in names]
        L.append(f"| {s:g} | " + " | ".join(at) + " | " + " | ".join(dd) + " | " + " | ".join(bb) + " |")
    return "\n".join(L)


if __name__ == "__main__":
    main()
