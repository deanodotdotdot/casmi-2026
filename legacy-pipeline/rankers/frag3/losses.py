"""frag3's loss tables (results/rankers/frag3/README.md, (a) and (b)): the log-likelihood ratios of "the candidate can
lose L" given whether L is observed, answer against same-formula rival, for frag2's 15 diagnostic losses ("llr") and
frag3's pairwise losses ("pair_llr"), with the rival rates fitted among the answer's first RIVALS_TOP same-formula rivals
in S4's order (predict.scorers.frag3.RIVALS_TOP; `--rivals all` fits over the whole formula group, frag2's way). Fitted
on tier 2 class 2 (`--fit` writes predict/scorers/frag3_losses.json, which the scorer reads), the per-fold tables on each
fold's training molecules (rankers/folds.py's folds; results/benchmark/hygiene/README.md, F5).

  .venv/bin/python -I rankers/frag3/losses.py --tier 2 --fit
  .venv/bin/python -I rankers/frag3/losses.py --tier 2 --fit --molecules build/rankers/hygiene/train_fold0.txt \
      --out build/rankers/frag3/frag3_losses_fold0.json
  .venv/bin/python -I rankers/frag3/losses.py --tier 2 --fit --all-folds    # the shipped table and the five fold tables at once

The counting is frag2's (rankers/frag2/losses.py count_losses): per molecule with an answer, at least one same-formula
rival among S4's first 100 and a usable spectrum, the answers count one each and the counted rivals share one; add-one
smoothing of each cell. `--rivals all` with frag2's losses reproduces predict/scorers/frag2_losses.json (checked by
rankers/frag3/explore.py, `frag2_table_reproduced`).
"""
from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402

from rankers.common import ROOT, BUILD, candidate_table, dump, git_commit, key_smiles, log, raw_rows, read_ids  # noqa: E402

PRIOR = 1.0  # add-one smoothing, as frag2's
FRAG3_BUILD = BUILD / "frag3"


def prepare(df, rows: dict, smiles: dict, structs: dict) -> dict:
    """Per molecule of the class-2 rows `df` (molecule_id, candidate_key, position, composition, is_answer) with an answer,
    a same-formula rival and a usable frag2 spectrum: its answer's formula group in S4's order (is_answer, frag2's
    can-lose matrix, frag3's pairwise can-lose matrix) and its observations (frag2's losses, the pairwise losses)."""
    import predict.scorers.frag2 as F2
    import predict.scorers.frag3 as F3
    out = {}
    for mid, g in df.sort_values(["molecule_id", "position"], kind="stable").groupby("molecule_id", sort=False):
        if not g["is_answer"].any():
            continue
        comp = g.loc[g["is_answer"], "composition"].iloc[0]
        g = g[g["composition"] == comp]
        if len(g) < 2:
            continue
        sps = F2.spectra_of(rows.get(mid))
        if not sps:
            continue
        st = [structs[smiles[k]] for k in g["candidate_key"]]
        can1, can2 = F3.can_matrices(st)
        lo, pa = F3.observations(sps)
        out[mid] = {"is_answer": g["is_answer"].to_numpy(bool), "can": (can1, can2), "obs": (lo > 0, pa > 0)}
    return out


def counts(prep: dict, which: int, rivals_top: int | None, molecules=None) -> tuple[np.ndarray, list]:
    """counts[loss, observed, is_answer, can] for frag2's losses (which 0) or the pairwise ones (which 1) over the
    molecules of `prep` (restricted to `molecules`), the rivals the first `rivals_top` (None: all) in S4's order."""
    first = next(iter(prep.values()))
    L = first["can"][which].shape[1]
    c = np.zeros((L, 2, 2, 2))
    used = []
    for mid, p in prep.items():
        if molecules is not None and mid not in molecules:
            continue
        isa, can, obs = p["is_answer"], p["can"][which].astype(int), p["obs"][which].astype(int)
        riv = np.flatnonzero(~isa)
        if rivals_top is not None:
            riv = riv[:rivals_top]
        used.append(mid)
        li = np.arange(L)
        for a in np.flatnonzero(isa):
            np.add.at(c, (li, obs, 1, can[a]), 1.0)
        w = 1.0 / max(1, len(riv))
        for r in riv:
            np.add.at(c, (li, obs, 0, can[r]), w)
    return c, used


def ratios(c: np.ndarray, names) -> tuple[dict, dict]:
    """(the per-loss shares, the log-likelihood ratios), add-PRIOR smoothed: frag2's formula (rankers/frag2/losses.py)."""
    table, llr = {}, {}
    for li, nm in enumerate(names):
        table[nm], llr[nm] = {}, {}
        for o, label in ((1, "observed"), (0, "not_observed")):
            x = c[li, o]
            pa = (x[1, 1] + PRIOR) / (x[1].sum() + 2 * PRIOR)
            pr = (x[0, 1] + PRIOR) / (x[0].sum() + 2 * PRIOR)
            table[nm][label] = {"molecules": round(float(x[1].sum()), 1), "answer_can": round(float(pa), 3), "rival_can": round(float(pr), 3)}
            llr[nm][label] = {"can": round(float(np.log(pa / pr)), 4), "cannot": round(float(np.log((1 - pa) / (1 - pr))), 4)}
    return table, llr


def fit(prep: dict, rivals_top: int | None, molecules=None) -> dict:
    """The frag3 loss-table document (both tables) fitted on `prep` (restricted to `molecules`)."""
    import predict.scorers.frag2 as F2
    import predict.scorers.frag3 as F3
    c1, used = counts(prep, 0, rivals_top, molecules)
    c2, _ = counts(prep, 1, rivals_top, molecules)
    t1, l1 = ratios(c1, list(F2.LOSSES))
    t2, l2 = ratios(c2, list(F3.PAIR_LOSSES))
    return {"rivals_top": rivals_top, "molecules": len(used), "molecules_used": sorted(used), "table": t1, "pair_table": t2, "llr": l1, "pair_llr": l2}


def table_arrays(doc: dict) -> tuple[np.ndarray, np.ndarray]:
    """frag3.loss_tables' arrays of a fitted document (no file)."""
    import predict.scorers.frag2 as F2
    import predict.scorers.frag3 as F3

    def arr(d, names):
        return np.array([[[d[nm][o]["cannot"], d[nm][o]["can"]] for o in ("not_observed", "observed")] for nm in names], np.float64)
    return arr(doc["llr"], F2.LOSSES), arr(doc["pair_llr"], F3.PAIR_LOSSES)


def load_prep(tier: int, processes: int, molecules=None) -> dict:
    import predict.scorers.frag3 as F3
    df = candidate_table(tier, columns=["condition", "molecule_id", "candidate_key", "position", "composition", "is_answer"])
    df = df[df["condition"] == "class2"]
    if molecules is not None:
        unknown = molecules - set(df["molecule_id"])
        if unknown:
            raise SystemExit(f"{len(unknown)} listed molecules have no class-2 rows on tier {tier}, e.g. {sorted(unknown)[:3]}")
        df = df[df["molecule_id"].isin(molecules)]
    smiles = key_smiles()
    sc = F3.Frag3Scorer()
    sc.ensure([smiles[k] for k in df["candidate_key"].unique()], processes, log)
    return prepare(df, raw_rows(tier), smiles, sc.structs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, choices=(1, 2), default=2)
    ap.add_argument("--fit", action="store_true", help="write predict/scorers/frag3_losses.json (or --out)")
    ap.add_argument("--rivals", default=None, help="'all' for the whole formula group, or N (default: frag3.RIVALS_TOP; None is the whole group)")
    ap.add_argument("--molecules", default=None, help="fit on these molecules only (needs --out)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--all-folds", action="store_true", help="with --fit: also the per-fold tables build/rankers/frag3/frag3_losses_fold{k}.json "
                                                             "on build/rankers/hygiene/train_fold{k}.txt, from the same structures")
    a = ap.parse_args()
    if a.molecules and not (a.fit and a.out):
        raise SystemExit("--molecules needs --fit and --out: the shipped table is fitted on the whole tier")
    if a.all_folds and (a.molecules or a.out or not a.fit or a.tier != 2):
        raise SystemExit("--all-folds: with --fit on tier 2, without --molecules and --out")
    import predict.scorers.frag3 as F3
    rivals_top = None if a.rivals == "all" else (int(a.rivals) if a.rivals else F3.RIVALS_TOP)
    keep = read_ids(a.molecules)
    prep = load_prep(a.tier, a.processes, keep)
    if a.all_folds:
        from rankers import folds as FO
        for k in sorted(FO.folds()):
            train_file = FO.HYGIENE / f"train_fold{k}.txt"
            train = read_ids(train_file)
            if train & set(FO.folds()[k]):
                raise SystemExit(f"{train_file} holds test molecules of fold {k}")
            write_table(fit(prep, rivals_top, train), a.tier, rivals_top, str(train_file.relative_to(ROOT)), FO.loss_table(k, "frag3"))
    doc = fit(prep, rivals_top)
    for nm, t in {**doc["table"], **doc["pair_table"]}.items():
        log(f"{nm:16s} observed {t['observed']['molecules']:6.0f}: answer {t['observed']['answer_can']:.3f} rival {t['observed']['rival_can']:.3f} | "
            f"not observed {t['not_observed']['molecules']:6.0f}: answer {t['not_observed']['answer_can']:.3f} rival {t['not_observed']['rival_can']:.3f}")
    out = Path(a.out) if a.out else ROOT / "predict" / "scorers" / "frag3_losses.json"
    if a.fit:
        write_table(doc, a.tier, rivals_top, a.molecules, out)
    else:
        dump(doc, FRAG3_BUILD / "frag3_losses_record.json")


def write_table(doc: dict, tier: int, rivals_top, molecules_file, out: Path) -> None:
    """The table the scorer reads (`out`) and its record beside it (the shipped table's record under build/rankers/frag3/)."""
    doc = {**doc, "tier": tier, "git_commit": git_commit(), "molecules_file": molecules_file}
    shipped = out.parent.name == "scorers"
    dump(doc, FRAG3_BUILD / "frag3_losses_record.json" if shipped else out.with_name(out.stem + "_record.json"))
    fitted_on = (f"tier {tier} class2, rivals: the first {rivals_top} same-formula rivals in S4's order" if rivals_top else f"tier {tier} class2, every same-formula rival") \
        + " (rankers/frag3/losses.py)" + (f", the {doc['molecules']} molecules of {molecules_file} with a same-formula rival" if molecules_file else "")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"fitted_on": fitted_on, "git_commit": git_commit(), "rivals_top": rivals_top, "llr": doc["llr"], "pair_llr": doc["pair_llr"]}, indent=1) + "\n")
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
