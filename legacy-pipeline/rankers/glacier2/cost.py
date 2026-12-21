"""The simulation cost of each glacier2 energy policy on the placeholder test file (results/rankers/glacier2/README.md,
"The energy policy"), from its spectra's adducts and energy lists only (nothing simulated): per molecule and simulated
adduct (a "unit": the candidates of one molecule simulated once at one adduct and energy), the distinct simulation
energies a policy needs, summed over the 400 molecules; the projected GLACIER simulations on Kaggle (S1's 37,565
simulations for its 384 units of [M+H]+ and [M+Na]+ at 35 eV, results/kaggle/v15/, i.e. 97.8 candidates per unit,
times the policy's units), and their hours at 129 ms per simulation (kernel v13's rate). The same counts on the dev
np slice (tier 1's only spectra with energies) and on the GLACIER-clean tier-2 molecules, for information.

  .venv/bin/python -I rankers/glacier2/cost.py --out results/rankers/glacier2/cost.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import pandas as pd  # noqa: E402

S1_SIMULATIONS, S1_UNITS = 37565, 384  # results/kaggle/v15 (GLACIER 4,083 s for 37,565 simulations) and the placeholder's [M+H]+-family + [M+Na]+ (molecule, adduct) pairs
KAGGLE_S = 0.129
BUDGET_H, BUDGET_PER_PAIR = 2.5, 3.0


def units(rows: pd.DataFrame, policy: str) -> dict:
    from predict.scorers.glacier2 import _scorer as S
    out = {}
    for mid, g in rows.groupby("molecule_id", sort=False):
        fams = {}
        for ad, ev in zip(g["adduct"], g["collision_energy_ev"]):
            f = S.FAMILY.get(ad)
            if f is not None:
                fams.setdefault(f, []).append(S.energy_list(ev))
        for f, lists in fams.items():
            es = {e for spec in S.policy_energies(policy, lists) for e in spec}
            out[f] = out.get(f, 0) + len(es)
            out["pairs_" + f] = out.get("pairs_" + f, 0) + 1
            if f in ("H", "Na") and 35.0 in es:  # glacier's own simulations (35 eV), shared with glacier in variant (i)
                out["shared35"] = out.get("shared35", 0) + 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from predict.scorers.glacier2 import _scorer as S
    from rankers.common import raw_rows, read_ids
    test = pd.read_parquet(ROOT / "data" / "competition" / "test.parquet", columns=["molecule_id", "adduct", "collision_energy_ev"])
    sets = {"placeholder": test}
    dev = read_ids(ROOT / "build" / "rankers" / "regroup" / "dev_all.txt")
    clean = read_ids(ROOT / "build" / "rankers" / "regroup" / "dev_glacier_clean.txt")
    a1 = pd.read_parquet(ROOT / "build" / "benchmark" / "tier1_answers.parquet", columns=["molecule_id", "slice"])
    np_dev = set(a1.loc[a1["slice"] == "np", "molecule_id"].astype(str)) & dev
    r1, r2 = raw_rows(1), raw_rows(2)
    sets["tier1_dev_np"] = pd.concat([r1[m].assign(molecule_id=m) for m in sorted(np_dev)], ignore_index=True)
    sets["tier2_glacier_clean"] = pd.concat([r2[m].assign(molecule_id=m) for m in sorted(clean & set(r2))], ignore_index=True)
    per_unit = S1_SIMULATIONS / S1_UNITS
    doc = {"s1": {"simulations": S1_SIMULATIONS, "units": S1_UNITS, "candidates_per_unit": round(per_unit, 2)}, "kaggle_s_per_simulation": KAGGLE_S,
           "budget": {"hours": BUDGET_H, "per_candidate_adduct": BUDGET_PER_PAIR}, "sets": {}}
    for name, rows in sets.items():
        d = {"molecules": int(rows["molecule_id"].nunique()), "policies": {}}
        for pol in S.POLICIES:
            u = units(rows, pol)
            fams = [f for f in ("H", "Na", "K", "N") if f in u]
            tot = sum(u[f] for f in fams)
            pairs = sum(u["pairs_" + f] for f in fams)
            rec = {"units": {f: u[f] for f in fams}, "units_total": tot, "per_candidate_adduct": round(tot / pairs, 3)}
            if name == "placeholder":
                sims = tot * per_unit
                both = S1_SIMULATIONS + (tot - u.get("shared35", 0)) * per_unit  # glacier (S1's) beside glacier2
                rec.update({"simulations": round(sims), "hours": round(sims * KAGGLE_S / 3600, 2),
                            "variant_i_simulations": round(both), "variant_i_hours": round(both * KAGGLE_S / 3600, 2),
                            "eligible": bool(sims * KAGGLE_S / 3600 <= BUDGET_H and tot / pairs <= BUDGET_PER_PAIR)})
            d["policies"][pol] = rec
        doc["sets"][name] = d
    fam = test.assign(f=test["adduct"].map(S.FAMILY)).groupby("molecule_id")["f"].agg(lambda v: set(v.dropna()))
    n_only = int(sum(1 for f in fam if "N" in f and "H" not in f))
    k = int(sum(1 for f in fam if "K" in f))
    new_units = n_only + k  # the shipped modes (fixed35, N shift, K direct): glacier2's simulations glacier does not make
    doc["shipped"] = {"policy": S.ENERGY_POLICY, "n_mode": S.N_MODE, "k_mode": S.K_MODE,
                      "note": "N shift compares the negative spectra with the [M+H]+ simulations at 35 eV, glacier's own wherever the molecule has an [M+H]+-family spectrum",
                      "placeholder_molecules_negative_without_H_family": n_only, "placeholder_molecules_with_K": k, "new_units_over_glacier": new_units,
                      "variant_i_simulations": round(S1_SIMULATIONS + new_units * per_unit), "variant_i_hours": round((S1_SIMULATIONS + new_units * per_unit) * KAGGLE_S / 3600, 2),
                      "variant_ii_simulations": round(S1_SIMULATIONS + new_units * per_unit), "variant_ii_hours": round((S1_SIMULATIONS + new_units * per_unit) * KAGGLE_S / 3600, 2)}
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    for pol, r in doc["sets"]["placeholder"]["policies"].items():
        print(pol, r)


if __name__ == "__main__":
    main()
