"""fragbde's pre-registered fallback (results/rankers/fragbde/README.md): per-class effective energies fitted out of
fold on tier 2 from spectra. These are FITTED, NOT PHYSICAL. Run only if the physical table fails stage 1's gate.

For every tier-2 class-2 molecule with the answer among S4's first 100 and at least one same-formula rival, every
single acyclic cut of the answer and of each rival is classed (predict/scorers/fragbde.bond_class) and called observed
when an ion of either side (sides of at least MIN_HEAVY heavy atoms: frag2.structure's `cleave`; frag2's hydrogen
shifts, carriers and tolerance) matches a peak of any usable spectrum. Per fold k of rankers/folds.py
(build/rankers/hygiene/folds_t2.json in the input root), over the molecules outside fold k:
  rho_c = [(k_a + 1) / (n_a + 2)] / [(k_r + 1) / (n_r + 2)]   (answer cuts n_a, observed k_a; rival cuts weighted
                                                                 1 / the molecule's number of rivals)
  g_c = rho_c / max rho,  E_c = E_REF - E0 ln g_c               (so that fragbde's weight of a one-cut fragment is g_c)
a class with fewer than MIN_ANSWER_CUTS answer cuts takes the default class's value (the bonds no class covers, fitted
the same way). Writes {"folds": {k: {class: E_c, ..., "default": E}}, "counts": ...} for stage1.py --energies.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/fragbde/fit.py \
      --out results/rankers/fragbde/fitted_energies.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402

MIN_ANSWER_CUTS = 20


def fold_map() -> dict[str, int]:
    """{molecule: fold} from the input root's folds_t2.json, checked against the plain tier-2 table's md5 (rankers/folds.py)."""
    from labtools.paths import input_path
    from rankers.folds import md5
    doc = json.loads(input_path("build/rankers/hygiene/folds_t2.json").read_text())
    table = input_path("build/merge/rerank_t2.parquet")
    if md5(table) != doc["table_md5"]:
        raise ValueError("folds_t2.json was drawn on another rerank_t2.parquet")
    return {m: int(k) for k, f in doc["folds"].items() for m in f}


def cuts(smiles: str):
    """(classes, sides (n, 2) NaN below MIN_HEAVY) of a structure's single acyclic cuts, in frag2's bridge order."""
    from rdkit import Chem, RDLogger
    import predict.scorers.frag2 as F2
    import predict.scorers.fragbde as B
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None or mol.GetNumAtoms() == 0:
        return [], np.zeros((0, 2))
    cls = [str(B.bond_class(b)) for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.SINGLE and not b.GetIsAromatic() and not b.IsInRing()]
    s = F2.structure(smiles)
    assert len(cls) == len(s.cleave)
    return cls, s.cleave


def observed(sides: np.ndarray, spectra) -> np.ndarray:
    import predict.scorers.frag2 as F2
    from predict.fragments import H_ATOM
    out = np.zeros(len(sides), bool)
    for sp in spectra:
        for carrier in sp.carriers:
            for k in F2.SHIFTS:
                ions = sides + k * H_ATOM + carrier  # NaN sides never match
                j = np.searchsorted(sp.mz, np.nan_to_num(ions, nan=-1.0))
                for jj in (np.clip(j - 1, 0, len(sp.mz) - 1), np.clip(j, 0, len(sp.mz) - 1)):
                    hit = np.abs(sp.mz[jj] - ions) <= F2._tol(sp.mz[jj])
                    out |= hit.any(axis=1)
    return out


def work(job):
    import predict.scorers.frag2 as F2
    mid, answer, rivals, spectra_raw = job
    spectra = [sp for sp in (F2.spectrum_of(*r) for r in spectra_raw) if sp is not None]
    counts: dict = {}
    for smi, w, who in [(answer, 1.0, "a")] + [(r, 1.0 / len(rivals), "r") for r in rivals]:
        cls, sides = cuts(smi)
        if not cls:
            continue
        obs = observed(sides, spectra) if spectra else np.zeros(len(cls), bool)
        for c, o in zip(cls, obs):
            d = counts.setdefault(c, {"n_a": 0.0, "k_a": 0.0, "n_r": 0.0, "k_r": 0.0})
            d[f"n_{who}"] += w
            d[f"k_{who}"] += w * bool(o)
    return mid, counts


def energies(counts: dict, e_ref: float, e0: float) -> dict:
    rho = {c: ((d["k_a"] + 1) / (d["n_a"] + 2)) / ((d["k_r"] + 1) / (d["n_r"] + 2)) for c, d in counts.items()}
    top = max(rho.values())
    e = {c: e_ref - e0 * np.log(r / top) for c, r in rho.items()}
    default = e.get("None", e_ref)
    out = {c: (round(float(v), 3) if counts[c]["n_a"] >= MIN_ANSWER_CUTS else round(float(default), 3)) for c, v in e.items() if c != "None"}
    out["default"] = round(float(default), 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="the per-fold tables (never overwritten; with --serve, an existing file is "
                                                  "checked against the fold tables recomputed here instead)")
    ap.add_argument("--serve", action="store_true", help="stage 2: also fit the table on every tier-2 molecule and write it "
                                                         "into predict/scorers/fragbde_params.json (\"fitted\"), the table the scorer serves")
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    a = ap.parse_args()
    from multiprocessing import get_context
    from rankers.common import candidate_table, dump, git_commit, key_smiles, log, raw_rows
    import predict.scorers.fragbde as B
    t0 = time.time()
    df = candidate_table(2, columns=["condition", "molecule_id", "candidate_key", "position", "composition", "is_answer"])
    df = df[df["condition"] == "class2"].sort_values(["molecule_id", "position"], kind="stable")
    smiles = key_smiles()
    rows = raw_rows(2)
    fold = fold_map()
    jobs = []
    for mid, g in df.groupby("molecule_id", sort=True):
        ans = g[g["is_answer"]]
        if ans.empty:
            continue
        riv = g[(g["composition"] == ans["composition"].iloc[0]) & ~g["is_answer"]]
        if riv.empty:
            continue
        r = rows.get(mid)
        spec = [] if r is None else [(np.asarray(m if m is not None else [], np.float64), np.asarray(i if i is not None else [], np.float64), p, ad)
                                     for m, i, p, ad in zip(r["ms2_mzs"], r["ms2_normalized_intensities"], r["precursor_mz"], r["adduct"])]
        jobs.append((mid, smiles[ans["candidate_key"].iloc[0]], [smiles[k] for k in riv["candidate_key"]], spec))
    log(f"{len(jobs):,} molecules with an answer and a rival")
    per = {}
    with get_context("spawn").Pool(a.processes) as pool:
        for mid, c in pool.imap(work, jobs, chunksize=8):
            per[mid] = c
    missing = [m for m in per if m not in fold]
    if missing:
        raise ValueError(f"{len(missing)} molecules without a fold, e.g. {missing[:3]}")
    doc = {"label": "fitted, not physical", "git_commit": git_commit(), "E_REF": B.E_REF, "E0": B.E0, "min_answer_cuts": MIN_ANSWER_CUTS,
           "molecules": len(per), "folds": {}, "counts": {}}
    for k in sorted(set(fold.values())):
        tot: dict = {}
        for mid, c in per.items():
            if fold[mid] == k:
                continue
            for cl, d in c.items():
                t = tot.setdefault(cl, {"n_a": 0.0, "k_a": 0.0, "n_r": 0.0, "k_r": 0.0})
                for f in t:
                    t[f] += d[f]
        doc["folds"][str(k)] = energies(tot, B.E_REF, B.E0)
        doc["counts"][str(k)] = {cl: {f: round(v, 3) for f, v in d.items()} for cl, d in sorted(tot.items())}
    doc["seconds"] = round(time.time() - t0, 1)
    out = Path(a.out)
    if out.exists():
        if not a.serve:
            raise SystemExit(f"{out} exists: completed evidence is never overwritten")
        old = json.loads(out.read_text())
        same = old["folds"] == doc["folds"]
        log(f"fold tables recomputed: identical to {out}: {same}")
        if not same:
            raise SystemExit("the recomputed fold tables differ from the committed ones")
    else:
        dump(doc, out)
        log(f"wrote {out}")
    if a.serve:
        tot: dict = {}
        for c in per.values():
            for cl, d in c.items():
                t = tot.setdefault(cl, {"n_a": 0.0, "k_a": 0.0, "n_r": 0.0, "k_r": 0.0})
                for f in t:
                    t[f] += d[f]
        params = Path(B.PARAMS_FILE)
        P = json.loads(params.read_text())
        P["fitted"] = {"about": ("FITTED, NOT PHYSICAL: the effective energies fragbde serves (version 2), fitted by "
                                 "rankers/fragbde/fit.py --serve on every tier-2 class-2 molecule with an answer and a same-formula "
                                 "rival among S4's first 100 (build/merge/rerank_t2.parquet), the rule of results/rankers/fragbde/README.md "
                                 "(the pre-registered fallback); the per-fold tables of the tier-2 out-of-fold rows are "
                                 "results/rankers/fragbde/fitted_energies.json"),
                       "molecules": len(per), "min_answer_cuts": MIN_ANSWER_CUTS, "git_commit": git_commit(),
                       "energies": energies(tot, B.E_REF, B.E0),
                       "counts": {cl: {f: round(v, 3) for f, v in d.items()} for cl, d in sorted(tot.items())}}
        params.write_text(json.dumps(P, indent=2) + "\n")
        log(f"wrote the served table into {params} ({len(P['fitted']['energies'])} energies)")


if __name__ == "__main__":
    main()
