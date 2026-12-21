"""ICEBERG's simulation energy chosen on clean tier-2 molecules (results/rankers/iceberg/README.md, Rule 2), as
rankers/glacier/policy.py chose GLACIER's: each answer against up to --rivals candidates of its heavy-atom composition among
S4's first 40 (the plain tier-2 table, class2), every comparable spectrum of the molecule compared with the simulation at
one fixed energy, read as the answer's within-group AUC and top-1 rate of the mean cosine, over all comparable spectra
("all") and per measured adduct.

  PYTHON_CPU_COUNT=6 .venv/bin/python -I rankers/iceberg/policy.py --tier 2 --keep-ids build/rankers/glacier/clean_ids.txt \
      --molecules 120 --out results/rankers/iceberg/policy_t2.json

The sample is drawn as GLACIER's policy drew it (molecules sorted by id with an answer and a rival, seed 0). Simulations go
to a cache of their own (build/rankers/iceberg/policy_cache/). The choice: the energy with the highest "all" AUC, energies
within --tie of the best tied, the tied energy nearest 35 eV chosen.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402

from rankers.common import BUILD, candidate_table, dump, git_commit, key_smiles, log, raw_rows, read_ids  # noqa: E402

ENERGIES = (20.0, 35.0, 50.0)
POSITIONS = 40


def groups_of(tier: int, keep, molecules: int, rivals: int, seed: int = 0) -> list:
    """GLACIER's policy sample: (molecule, [answer SMILES, rival SMILES...]) for `molecules` seeded molecules."""
    df = candidate_table(tier, columns=["condition", "molecule_id", "candidate_key", "position", "composition", "is_answer"])
    df = df[(df["condition"] == "class2") & (df["position"] <= POSITIONS)]
    if keep is not None:
        df = df[df["molecule_id"].isin(keep)]
    smiles = key_smiles()
    groups = []
    for mid, g in df.groupby("molecule_id", sort=True):
        ans = g[g["is_answer"]]
        if ans.empty:
            continue
        comp = ans["composition"].iloc[0]
        riv = g[(g["composition"] == comp) & ~g["is_answer"]].sort_values("position").head(rivals)
        if riv.empty:
            continue
        groups.append((mid, [smiles[ans["candidate_key"].iloc[0]]] + [smiles[k] for k in riv["candidate_key"]]))
    pick = np.random.default_rng(seed).choice(len(groups), size=min(molecules, len(groups)), replace=False)
    return [groups[i] for i in sorted(pick)]


def read(sc, S, groups, rows, energy: float, workers: int) -> dict:
    """Per measured adduct family and "all": AUC, top-1, the random top-1, the mean cosines of the answer and the rivals."""
    from predict.scorers.glacier._scorer import cosine
    S.FIXED_ENERGY = float(energy)
    plan = [(mid, sm, S.measured_spectra(rows.get(mid))) for mid, sm in groups]
    sc.simulate([(s, sp.adduct, sp.energy) for _, sm, sps in plan for s in sm for sp in sps], workers, log)
    per = {}
    for mid, sm, spectra in plan:
        if not spectra:
            continue
        r = rows.get(mid)
        fam = {}
        usable = S.measured_spectra(r)
        # measured_spectra keeps the comparable rows in order; their raw adducts, in the same order
        raw = [ad for ad, mz, it, p, ev in zip(r["adduct"], r["ms2_mzs"], r["ms2_normalized_intensities"], r["precursor_mz"], r["collision_energy_ev"])
               if S.measured_of(mz, it, p, ad, ev) is not None]
        for ad, sp in zip(raw, usable):
            fam.setdefault(ad, []).append(sp)
        fam["all"] = usable
        for ad, sps in fam.items():
            cos = np.array([[cosine(sp, *sc.sims[(s, sp.adduct, sp.energy)]) if sc.sims[(s, sp.adduct, sp.energy)] is not None else np.nan for sp in sps]
                            for s in sm])
            v = np.nanmean(cos, axis=1) if not np.isnan(cos).all() else np.full(len(sm), np.nan)
            if np.isnan(v[0]) or np.isnan(v[1:]).all():
                continue
            rv = v[1:][~np.isnan(v[1:])]
            d = per.setdefault(ad, {"auc": [], "top1": [], "random_top1": [], "cos_answer": [], "cos_rivals": []})
            d["auc"].append(float(np.mean((v[0] > rv) + 0.5 * (v[0] == rv))))
            d["top1"].append(float(v[0] > rv.max()))
            d["random_top1"].append(1.0 / (1 + len(rv)))
            d["cos_answer"].append(float(v[0]))
            d["cos_rivals"].append(float(rv.mean()))
    return {ad: {"molecules": len(d["auc"]), **{k: round(float(np.mean(x)), 4) for k, x in d.items()}} for ad, d in sorted(per.items())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, default=2)
    ap.add_argument("--keep-ids", default=None)
    ap.add_argument("--molecules", type=int, default=120)
    ap.add_argument("--rivals", type=int, default=9)
    ap.add_argument("--energies", type=float, nargs="+", default=list(ENERGIES))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tie", type=float, default=0.005)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import predict.scorers.iceberg._scorer as S
    from predict.scorers import Context
    os.environ[S.SIM_CACHE_ENV] = str(BUILD / "iceberg" / "policy_cache")
    os.environ[S.MAX_WORKERS_ENV] = str(a.workers)
    keep = read_ids(a.keep_ids)
    groups = groups_of(a.tier, keep, a.molecules, a.rivals)
    rows = raw_rows(a.tier)
    sc = S.IcebergScorer()
    sc.prepare(Context("benchmark", processes=a.workers, log=log))
    doc = {"tier": a.tier, "keep_ids": a.keep_ids, "molecules": len(groups), "rivals": a.rivals, "positions": POSITIONS, "git_commit": git_commit(),
           "rule": "results/rankers/iceberg/README.md, Rule 2", "energies": {}}
    for e in a.energies:
        t = time.time()
        doc["energies"][f"{e:g}"] = read(sc, S, groups, rows, e, a.workers) | {"seconds": round(time.time() - t, 1)}
        log(f"{e:g} eV: " + "; ".join(f"{ad} n {v['molecules']} auc {v['auc']} top1 {v['top1']}" for ad, v in doc["energies"][f"{e:g}"].items()
                                      if isinstance(v, dict)))
    auc = {k: v["all"]["auc"] for k, v in doc["energies"].items()}
    best = max(auc.values())
    tied = [float(k) for k, v in auc.items() if v >= best - a.tie]
    choice = min(tied, key=lambda e: (abs(e - 35.0), e))
    doc["choice"] = {"all_auc": auc, "best": best, "tied_within": a.tie, "tied": tied, "energy": choice}
    dump(doc, Path(a.out))
    log(f"chosen {choice:g} eV (all-spectra AUC {auc})")


if __name__ == "__main__":
    main()
