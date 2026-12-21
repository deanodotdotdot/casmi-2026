"""The glacier scorer's choices read on a sample (results/rankers/glacier/README.md, "Choices"): the simulation energy
(a spectrum's own, GLACIER's merged embedding, a fixed value) and the [M+H]+ proxies for [M+NH4]+ and the water losses,
each read as the answer's within-group AUC and top-1 rate of the cosine among the simulated members of its formula
group (the answer and up to --rivals same-composition candidates among S4's first 40), on leakage-clean tier-2 molecules
(the selection tier; tier 1 is the reading).

  .venv/bin/python -I rankers/glacier/policy.py --tier 2 --keep-ids build/rankers/glacier/clean_ids.txt --molecules 120 \
      --out results/rankers/glacier/policy_t2.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402

from rankers.common import candidate_table, dump, git_commit, key_smiles, log, raw_rows, read_ids  # noqa: E402

POLICIES = {"spectrum": "spectrum", "nan": "nan", "fixed20": 20.0, "fixed35": 35.0, "fixed50": 50.0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, default=2)
    ap.add_argument("--keep-ids", default=None)
    ap.add_argument("--molecules", type=int, default=120)
    ap.add_argument("--rivals", type=int, default=9)
    ap.add_argument("--policies", nargs="+", default=list(POLICIES))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import predict.scorers.glacier._scorer as S
    from predict.scorers import Context
    keep = read_ids(a.keep_ids)
    df = candidate_table(a.tier, columns=["condition", "molecule_id", "candidate_key", "position", "composition", "is_answer"])
    df = df[(df["condition"] == "class2") & (df["position"] <= S.TOP_POSITIONS)]
    if keep is not None:
        df = df[df["molecule_id"].isin(keep)]
    smiles = key_smiles()
    rows = raw_rows(a.tier)
    rng = np.random.default_rng(0)
    groups = []
    for mid, g in df.groupby("molecule_id", sort=True):
        ans = g[g["is_answer"]]
        if ans.empty:
            continue
        comp = ans["composition"].iloc[0]
        riv = g[(g["composition"] == comp) & ~g["is_answer"]].sort_values("position").head(a.rivals)
        if riv.empty:
            continue
        groups.append((mid, [smiles[ans["candidate_key"].iloc[0]]] + [smiles[k] for k in riv["candidate_key"]]))
    pick = rng.choice(len(groups), size=min(a.molecules, len(groups)), replace=False)
    groups = [groups[i] for i in sorted(pick)]
    sc = S.GlacierScorer()
    sc.prepare(Context("benchmark", processes=a.threads, log=log))
    doc = {"tier": a.tier, "keep_ids": a.keep_ids, "molecules": len(groups), "rivals": a.rivals, "git_commit": git_commit(), "policies": {}}
    for name in a.policies:
        pol = POLICIES[name]
        t0 = time.time()
        per_adduct = {}
        for mid, sm in groups:
            r = rows.get(mid)
            if isinstance(pol, float):
                S.ENERGY_POLICY = "spectrum"
                r = r.copy()
                r["collision_energy_ev"] = [[pol]] * len(r)
            else:
                S.ENERGY_POLICY = pol
            spectra = S.measured_spectra(r)
            raw_add = [x for x in r["adduct"]] if r is not None else []
            if not spectra:
                continue
            sc.simulate([(s, sp.adduct, S._ekey(sp.energy)) for s in sm for sp in spectra], log)
            # one reading per measured adduct family: every comparable spectrum of the molecule, and per raw adduct
            fam = {}
            usable = [S.measured_of(mz, it, p, ad, ev) for mz, it, p, ad, ev in zip(r["ms2_mzs"], r["ms2_normalized_intensities"], r["precursor_mz"], raw_add,
                                                                                     r["collision_energy_ev"])]
            for ad, sp in zip(raw_add, usable):
                if sp is not None:
                    fam.setdefault(ad, []).append(sp)
            fam["all"] = spectra
            for ad, sps in fam.items():
                cos = np.array([[S.cosine(sp, *sc.sims[(s, sp.adduct, S._ekey(sp.energy))]) if sc.sims[(s, sp.adduct, S._ekey(sp.energy))] is not None
                                 else np.nan for sp in sps] for s in sm])
                v = np.nanmean(cos, axis=1) if not np.isnan(cos).all() else np.full(len(sm), np.nan)
                if np.isnan(v[0]) or np.isnan(v[1:]).all():
                    continue
                rv = v[1:][~np.isnan(v[1:])]
                d = per_adduct.setdefault(ad, {"auc": [], "top1": [], "random_top1": [], "cos_answer": [], "cos_rivals": []})
                d["auc"].append(float(np.mean((v[0] > rv) + 0.5 * (v[0] == rv))))
                d["top1"].append(float(v[0] > rv.max()))
                d["random_top1"].append(1.0 / (1 + len(rv)))
                d["cos_answer"].append(float(v[0]))
                d["cos_rivals"].append(float(rv.mean()))
        doc["policies"][name] = {ad: {"molecules": len(d["auc"]), **{k: round(float(np.mean(x)), 4) for k, x in d.items()}} for ad, d in sorted(per_adduct.items())}
        doc["policies"][name]["seconds"] = round(time.time() - t0, 1)
        log(f"{name}: " + "; ".join(f"{ad} n {v['molecules']} auc {v['auc']} top1 {v['top1']}" for ad, v in doc["policies"][name].items() if isinstance(v, dict)))
    S.ENERGY_POLICY = "spectrum"
    dump(doc, Path(a.out))


if __name__ == "__main__":
    main()
