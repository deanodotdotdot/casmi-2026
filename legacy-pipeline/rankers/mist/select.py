"""The choices behind the mist scorer, read on leakage-clean class-2 molecules before any score table is written
(results/rankers/mist/README.md, "The checkpoint" and "The adducts").

  .venv/bin/python -I rankers/mist/select.py checkpoints     # the four released checkpoints, the default adduct reading
  .venv/bin/python -I rankers/mist/select.py checkpoints --clean msg_aug canopus --label strict   # also clean of the 4M list
  .venv/bin/python -I rankers/mist/select.py adducts --checkpoint mist_msg_aug --clean msg_aug   # each non-native adduct
  .venv/bin/python -I rankers/mist/select.py dilution --checkpoint mist_msg_aug --clean msg_aug  # with or without it

The molecules: class 2 of tier 2 (all) and of tier 1 (the would-be A+B molecules), restricted to the molecules that
neither the MSG nor the CANOPUS folds' train and val spectra contain (build/rankers/mist/leakage/clean_{msg,canopus}.txt,
rankers/mist/leakage.py), so that every checkpoint is read on molecules it never saw in its real training data;
`--clean` names other lists of build/rankers/mist/leakage to intersect instead (msg_aug: also outside MassSpecGym's 4M
list, which the synthetic MSG spectra come from; rankers/mist/synthetic_exposure.py). Each
column orders S4's first 100 by itself (ties by S4's position) and is read as rankers/report.py reads a column: MRR@25,
hit@1, and the MRR among the answer's same-composition rivals.

`checkpoints` scores the four checkpoints with the scorer's default adduct reading (predict/scorers/mist ADDUCTS).
`adducts` keeps, per non-native positive adduct, only that adduct's spectra of each molecule (the molecules that have
one) and compares three readings: the default (assigned and tokenised through [M+H]+ or [M+Na]+), native (assigned as the
adduct and given the adduct's own, untrained, ion token) and exclusion (no usable spectrum: NaN, which orders as S4).
`dilution` reads, per non-native adduct, the molecules that have its spectra and another usable adduct's, with all their
usable spectra and without that adduct's (no fallback rule in either reading).
Outputs: results/rankers/mist/select_<what>.json and .md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import answers, candidate_table, key_smiles, log, raw_rows, read_ids  # noqa: E402
from rankers.report import order_rank, per_molecule, within_formula  # noqa: E402

LEAK = ROOT / "build" / "rankers" / "mist" / "leakage"
OUT = ROOT / "results" / "rankers" / "mist"
CHECKPOINTS = ("mist_msg_noaug", "mist_msg_aug", "mist_canopus_noaug", "mist_canopus_aug")
COLS = ("mist_cos", "mist_ll", "mist_tani")
NATIVE = {"[M+NH4]+": "[M+H3N+H]+", "[M-H2O+H]+": "[M-H2O+H]+", "[M-2H2O+H]+": "[M-H4O2+H]+", "[M+K]+": "[M+K]+"}


def molecule_sets(lists=("msg", "canopus")) -> dict:
    clean = set.intersection(*[read_ids(LEAK / f"clean_{n}.txt") for n in lists])
    sets = {}
    for tier in (2, 1):
        t = candidate_table(tier, False, ["condition", "molecule_id", "candidate_key", "position", "is_answer", "composition"])
        t = t[t["condition"] == "class2"]
        ids = set(t["molecule_id"]) & clean
        if tier == 1:
            a = answers(1)
            ids = {m for m in ids if a.loc[m, "would_be"] in ("A", "B")}
        sets[f"t{tier} class2 clean" + (" would-be A+B" if tier == 1 else "")] = (tier, t[t["molecule_id"].isin(ids)].copy())
    return sets


def read_columns(df: pd.DataFrame, cols) -> dict:
    df = df.sort_values(["molecule_id", "position"], kind="stable").reset_index(drop=True)
    df["mol"] = pd.factorize(df["molecule_id"])[0]
    ids = sorted(df["molecule_id"].unique())
    ranks = {"s4": df["position"].to_numpy().astype(np.int64)} | {c: order_rank(df, c) for c in cols}
    pm = per_molecule(df, ranks, ids)
    doc = {"n": len(ids)}
    for c in ["s4", *cols]:
        wf = within_formula(df, c) if c != "s4" else None
        doc[c] = {"mrr": round(float(pm[c + "_rr"].mean()), 4), "hit@1": round(float((pm[c + "_rank"] == 1).mean()), 4),
                  "within_formula_mrr": round(float(wf.mean()), 4) if wf is not None and len(wf) else None,
                  "coverage": round(float(df[c].notna().mean()), 4) if c != "s4" else 1.0}
    return doc


def score(scorer, tier: int, df: pd.DataFrame, rows_filter=None) -> pd.DataFrame:
    from predict.scorers import MoleculeInput, check_output
    smiles = key_smiles()
    rows = raw_rows(tier)
    groups = [(mid, g["candidate_key"].astype(str).tolist()) for mid, g in df.groupby("molecule_id", sort=False)]
    batch = []
    for mid, keys in groups:
        r = rows.get(mid, pd.DataFrame())
        if rows_filter is not None:
            r = rows_filter(r)
        batch.append(MoleculeInput(mid, r, keys, [smiles[k] for k in keys]))
    res = check_output(scorer, batch, scorer.score(batch, None))
    out = df.copy()
    X = np.vstack([res[m.molecule_id] for m in batch])
    key = pd.MultiIndex.from_tuples([(m.molecule_id, k) for m in batch for k in m.keys])
    vals = pd.DataFrame(X, index=key, columns=list(scorer.columns))
    j = vals.reindex(pd.MultiIndex.from_arrays([out["molecule_id"], out["candidate_key"].astype(str)]))
    for c in scorer.columns:
        out[c] = j[c].to_numpy()
    return out


def main() -> None:
    from predict.scorers import Context
    from predict.scorers.mist import ADDUCTS, MistScorer
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("checkpoints", "adducts", "dilution"))
    ap.add_argument("--checkpoint", default="mist_msg_noaug")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--checkpoints", nargs="+", default=list(CHECKPOINTS))
    ap.add_argument("--clean", nargs="+", default=["msg", "canopus"], help="the clean lists to intersect (build/rankers/mist/leakage/clean_<name>.txt)")
    ap.add_argument("--label", default="", help="a suffix for the output files")
    a = ap.parse_args()
    ctx = Context("benchmark", processes=a.threads, log=log)
    sets = molecule_sets(a.clean)
    doc = {"what": a.what, "clean_lists": a.clean, "sets": {k: len(v[1]["molecule_id"].unique()) for k, v in sets.items()}, "readings": {}, "seconds": {}}
    if a.what == "checkpoints":
        for ck in a.checkpoints:
            s = MistScorer(checkpoint=ck)
            s.prepare(ctx)
            for name, (tier, df) in sets.items():
                t0 = time.time()
                scored = score(s, tier, df)
                doc["readings"].setdefault(name, {})[ck] = read_columns(scored, COLS)
                doc["seconds"][f"{ck} {name}"] = round(time.time() - t0, 1)
                log(f"{ck} {name}: " + json.dumps({c: doc['readings'][name][ck][c] for c in COLS}))
    elif a.what == "dilution":
        for adduct in NATIVE:
            for name, (tier, df) in sets.items():
                rows = raw_rows(tier)
                others = [x for x in ADDUCTS if x != adduct]
                has = {m for m in df["molecule_id"].unique() if m in rows and (rows[m]["adduct"].astype(str) == adduct).any()
                       and rows[m]["adduct"].astype(str).isin(others).any()}
                if not has:
                    continue
                sub = df[df["molecule_id"].isin(has)]
                entry = {"molecules": len(has)}
                for rname, mapping in (("with", dict(ADDUCTS)), ("without", {k: v for k, v in ADDUCTS.items() if k != adduct})):
                    s = MistScorer(checkpoint=a.checkpoint, adducts=mapping, fallback=())
                    s.prepare(ctx)
                    entry[rname] = read_columns(score(s, tier, sub), ("mist_cos",))["mist_cos"]
                doc["readings"].setdefault(adduct, {})[name] = entry
                log(f"{adduct} {name}: " + json.dumps(entry))
    else:
        readings = {"default": dict(ADDUCTS), "native": dict(ADDUCTS) | {k: (v, v) for k, v in NATIVE.items()}}
        for adduct in NATIVE:
            keep = lambda r, ad=adduct: r[r["adduct"].astype(str) == ad].reset_index(drop=True) if len(r) else r  # noqa: E731
            for name, (tier, df) in sets.items():
                rows = raw_rows(tier)
                has = {m for m in df["molecule_id"].unique() if m in rows and (rows[m]["adduct"].astype(str) == adduct).any()}
                sub = df[df["molecule_id"].isin(has)]
                if not has:
                    continue
                entry = {"molecules": len(has)}
                for rname, mapping in readings.items():
                    s = MistScorer(checkpoint=a.checkpoint, adducts=mapping, fallback=())
                    s.prepare(ctx)
                    scored = score(s, tier, sub, keep)
                    entry[rname] = read_columns(scored, ("mist_cos",))["mist_cos"]
                entry["excluded (S4 order)"] = read_columns(sub.assign(none=np.nan), ())["s4"]
                doc["readings"].setdefault(adduct, {})[name] = entry
                log(f"{adduct} {name}: " + json.dumps(entry))
    OUT.mkdir(parents=True, exist_ok=True)
    out = f"select_{a.what}{('_' + a.label) if a.label else ''}"
    (OUT / f"{out}.json").write_text(json.dumps(doc, indent=1) + "\n")
    lines = [f"# mist: {a.what} (rankers/mist/select.py; clean lists {', '.join(a.clean)})", "", "Molecules: " + ", ".join(f"{k} {v}" for k, v in doc["sets"].items()), ""]
    if a.what == "checkpoints":
        for name, by in doc["readings"].items():
            lines += [f"## {name}", "", "| checkpoint | column | MRR@25 | hit@1 | within-formula MRR |", "|---|---|---|---|---|"]
            for ck, d in by.items():
                for c in COLS:
                    lines.append(f"| {ck} | {c} | {d[c]['mrr']} | {d[c]['hit@1']} | {d[c]['within_formula_mrr']} |")
            lines.append(f"| S4 | - | {next(iter(by.values()))['s4']['mrr']} | {next(iter(by.values()))['s4']['hit@1']} | |")
            lines.append("")
    elif a.what == "dilution":
        lines += ["| adduct | set | molecules | with its spectra: MRR (hit@1) | without: MRR (hit@1) |", "|---|---|---|---|---|"]
        for adduct, by in doc["readings"].items():
            for name, e in by.items():
                lines.append(f"| {adduct} | {name} | {e['molecules']} | {e['with']['mrr']} ({e['with']['hit@1']}) | {e['without']['mrr']} ({e['without']['hit@1']}) |")
    else:
        lines += ["| adduct | set | molecules | default MRR (hit@1) | native MRR (hit@1) | excluded = S4 MRR (hit@1) |", "|---|---|---|---|---|---|"]
        for adduct, by in doc["readings"].items():
            for name, e in by.items():
                f = lambda d: f"{d['mrr']} ({d['hit@1']})"  # noqa: E731
                lines.append(f"| {adduct} | {name} | {e['molecules']} | {f(e['default'])} | {f(e['native'])} | {f(e['excluded (S4 order)'])} |")
    (OUT / f"{out}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
