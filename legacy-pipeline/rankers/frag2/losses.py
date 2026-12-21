"""The diagnostic neutral losses of predict/scorers/frag2.py read against the answers (results/rankers/frag2/README.md,
"Diagnostic losses"): per loss, among the molecules whose spectra show it and those whose spectra do not, the share
of answers that carry a group able to lose it against the share of their same-formula rivals (the public notebook's
"H2O .85 vs .64" table), and the log-likelihood ratios a naive-Bayes loss score would use. Fitted on tier 2
(`--fit` writes predict/scorers/frag2_losses.json, which the scorer reads), read on tier 1.

  .venv/bin/python -I rankers/frag2/losses.py --tier 2 --fit
  .venv/bin/python -I rankers/frag2/losses.py --tier 1 --would-be A B
  .venv/bin/python -I rankers/frag2/losses.py --tier 2 --fit --molecules build/rankers/hygiene/train_fold0.txt \
      --out build/rankers/hygiene/frag2_losses_fold0.json       # a fold's table (rankers/folds.py)

`--molecules` fits on the listed molecules only and needs `--out` (the shipped table is only ever fitted on all of
tier 2); the per-fold tables let the tier-2 out-of-fold readings score each molecule with a table fitted without it
(results/benchmark/hygiene/README.md, F5). With `--out` the diagnostic record goes beside the table, not to
results/rankers/frag2/.
"""
from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402

from rankers.common import ROOT, RESULTS, answers, candidate_table, dump, git_commit, key_smiles, log, raw_rows, read_ids  # noqa: E402

PRIOR = 1.0  # add-one smoothing of each 2x2 cell (answers / rivals with / without the group)


def count_losses(df, rows: dict, smiles: dict, structs: dict, threshold: float = 0.0):
    """counts[loss, observed, is_answer, can_lose] over the class-2 rows `df` (condition, molecule_id, candidate_key,
    composition, is_answer) and the number of molecules counted, with the molecules counted: per molecule with an answer
    and at least one same-formula rival, the answer and its rivals (each molecule's rivals weigh as much as its answer)."""
    import predict.scorers.frag2 as F
    names = list(F.LOSSES)
    counts = np.zeros((len(names), 2, 2, 2))
    used = []
    for mid, g in df.groupby("molecule_id", sort=False):
        if not g["is_answer"].any():
            continue
        comp = g.loc[g["is_answer"], "composition"].iloc[0]
        g = g[g["composition"] == comp]
        if len(g) < 2:
            continue
        sps = F.spectra_of(rows.get(mid))
        if not sps:
            continue
        used.append(mid)
        obs = (np.max([F.loss_strengths(sp) for sp in sps], axis=0) > threshold).astype(int)
        G = np.array([structs[smiles[k]].groups if structs[smiles[k]] is not None else np.zeros(len(F.GROUPS)) for k in g["candidate_key"]], np.float64)
        can = ((G[:, None, :] * F.LOSS_GROUPS[None, :, :]).sum(axis=2) > 0).astype(int)  # (members, losses)
        isa = g["is_answer"].to_numpy(int)
        for li in range(len(names)):
            for ans in (0, 1):
                sel = isa == ans
                w = 1.0 if ans else 1.0 / max(1, sel.sum())  # each molecule's rivals weigh as much as its answer
                counts[li, obs[li], ans, 1] += w * can[sel, li].sum()
                counts[li, obs[li], ans, 0] += w * (1 - can[sel, li]).sum()
    return counts, len(used), used


def ratios(counts) -> tuple[dict, dict]:
    """(the per-loss table of shares, the log-likelihood ratios) of count_losses' counts, add-PRIOR smoothed."""
    import predict.scorers.frag2 as F
    table, llr = {}, {}
    for li, nm in enumerate(F.LOSSES):
        table[nm] = {}
        llr[nm] = {}
        for o, label in ((1, "observed"), (0, "not_observed")):
            c = counts[li, o]
            pa = (c[1, 1] + PRIOR) / (c[1].sum() + 2 * PRIOR)  # answers that can lose it
            pr = (c[0, 1] + PRIOR) / (c[0].sum() + 2 * PRIOR)  # rivals that can lose it
            table[nm][label] = {"molecules": round(float(c[1].sum()), 1), "answer_can": round(float(pa), 3), "rival_can": round(float(pr), 3)}
            llr[nm][label] = {"can": round(float(np.log(pa / pr)), 4), "cannot": round(float(np.log((1 - pa) / (1 - pr))), 4)}
    return table, llr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, choices=(1, 2), required=True)
    ap.add_argument("--would-be", nargs="+", default=None)
    ap.add_argument("--threshold", type=float, default=0.0, help="a loss counts as observed above this relative strength")
    ap.add_argument("--fit", action="store_true", help="write predict/scorers/frag2_losses.json (or --out) from this tier")
    ap.add_argument("--molecules", default=None, help="a molecule-id file: fit on these molecules only (needs --out)")
    ap.add_argument("--out", default=None, help="with --fit: write the table here instead of predict/scorers/frag2_losses.json")
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    a = ap.parse_args()
    if a.molecules and not (a.fit and a.out):
        raise SystemExit("--molecules needs --fit and --out: the shipped table is fitted on the whole tier")
    import predict.scorers.frag2 as F
    df = candidate_table(a.tier, columns=["condition", "molecule_id", "candidate_key", "position", "composition", "is_answer"])
    df = df[df["condition"] == "class2"]
    if a.would_be:
        wb = answers(a.tier)["would_be"]
        df = df[df["molecule_id"].map(wb).isin(set(a.would_be))]
    keep = read_ids(a.molecules)
    if keep is not None:
        unknown = keep - set(df["molecule_id"])
        if unknown:
            raise SystemExit(f"{len(unknown)} molecules of {a.molecules} have no class-2 rows on tier {a.tier}, e.g. {sorted(unknown)[:3]}")
        df = df[df["molecule_id"].isin(keep)]
    smiles = key_smiles()
    rows = raw_rows(a.tier)
    sc = F.Frag2Scorer()
    sc.ensure([smiles[k] for k in df["candidate_key"].unique()], a.processes, log)
    counts, n_mol, used = count_losses(df, rows, smiles, sc.structs, a.threshold)
    table, llr = ratios(counts)
    names = list(F.LOSSES)
    doc = {"tier": a.tier, "would_be": a.would_be, "threshold": a.threshold, "molecules": n_mol, "git_commit": git_commit(), "table": table, "llr": llr}
    if a.molecules:
        doc["molecules_file"] = a.molecules
        doc["molecules_listed"] = len(keep)
        doc["molecules_used"] = sorted(used)  # the molecules whose answer and rivals were counted
    for nm in names:
        t = table[nm]
        log(f"{nm:12s} observed in {t['observed']['molecules']:6.0f}: answer {t['observed']['answer_can']:.3f} rival {t['observed']['rival_can']:.3f} | "
            f"not observed {t['not_observed']['molecules']:6.0f}: answer {t['not_observed']['answer_can']:.3f} rival {t['not_observed']['rival_can']:.3f}")
    suffix = f"_t{a.tier}" + ("_" + "".join(a.would_be) if a.would_be else "")
    if a.out:
        out = Path(a.out)
        dump(doc, out.with_name(out.stem + "_record.json"))
    else:
        dump(doc, RESULTS / "frag2" / f"losses{suffix}.json")
    if a.fit:
        path = Path(a.out) if a.out else ROOT / "predict" / "scorers" / "frag2_losses.json"
        fitted_on = f"tier {a.tier} class2 (rankers/frag2/losses.py)" + (f", the {n_mol} molecules of {a.molecules} with a same-formula rival" if a.molecules else "")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"fitted_on": fitted_on, "git_commit": git_commit(), "threshold": a.threshold, "llr": llr}, indent=1) + "\n")
        log(f"wrote {path}")


if __name__ == "__main__":
    main()
