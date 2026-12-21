"""Window recall of the answer's formula before any enumerator exists: is the answer's monoisotopic mass inside the
union of the molecule's per-spectrum +-ppm windows (adduct labels as given, no calibration), and does the answer's
formula pass the physical validity rules? Tier 1 without the final slice; tier 2 whole. Prints counts only."""
import re, sys
sys.path.insert(0, "/home/dean/mass-spec")
import numpy as np, pandas as pd, pyarrow.parquet as pq
from clean.adducts import ADDUCTS
from pipeline.formula.elements import MASS

ROOT = "/home/dean/mass-spec"
FINAL = set(open(f"{ROOT}/legacy-pipeline/benchmark/frozen/final_slice_t1.txt").read().split())
TEN = ["C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"]

def counts(formula):
    c = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        c[el] = c.get(el, 0) + (int(n) if n else 1)
    return c

def rules(c):
    out = {}
    out["ten_elements"] = all(e in TEN for e in c)
    C, H = c.get("C", 0), c.get("H", 0)
    N, P, S = c.get("N", 0), c.get("P", 0), c.get("S", 0)
    X = sum(c.get(e, 0) for e in ("F", "Cl", "Br", "I"))
    out["carbon"] = C >= 1
    out["parity"] = (H + X + N + P) % 2 == 0
    rdbe = C - (H + X) / 2 + (N + P) / 2 + 1
    out["rdbe_ok"] = rdbe >= 0 and abs(rdbe - round(rdbe)) < 1e-9
    out["senior"] = H + X <= 2 * C + 3 * N + 3 * P + 4 * S + 2  # max valences N5 P5 S6
    out["all"] = all(out.values())
    return out

def neutral(mz, adduct):
    z, n, s = ADDUCTS[adduct]
    return (mz * abs(z) - s) / n

def read(tier):
    q = pq.read_table(f"{ROOT}/build/benchmark/tier{tier}_queries.parquet", columns=["molecule_id", "adduct", "precursor_mz"]).to_pandas()
    a = pq.read_table(f"{ROOT}/build/benchmark/tier{tier}_answers.parquet", columns=["molecule_id", "molecular_formula", "exact_mass", "slice"]).to_pandas()
    if tier == 1:
        a = a[~a.molecule_id.isin(FINAL)]
        q = q[q.molecule_id.isin(set(a.molecule_id))]
    return q, a

def main():
    for tier in (1, 2):
        q, a = read(tier)
        q["m"] = [neutral(mz, ad) for mz, ad in zip(q.precursor_mz, q.adduct)]
        per = q.groupby("molecule_id").m.agg(list)
        a = a.set_index("molecule_id")
        rows = []
        for mid, ms in per.items():
            if mid not in a.index:
                continue
            ans = a.loc[mid]
            c = counts(ans.molecular_formula)
            fm = sum(MASS.get(e, np.nan) * n for e, n in c.items())
            ms = np.asarray(ms)
            rec = {"molecule_id": mid, "slice": ans.slice, "formula_mass_minus_exact_mass_mDa": (fm - ans.exact_mass) * 1e3, **{f"rule_{k}": v for k, v in rules(c).items()}}
            for ppm in (5, 10):
                rec[f"union_{ppm}"] = bool((np.abs(ms - fm) / fm * 1e6 <= ppm).any())
                med = np.median(ms)
                rec[f"consensus_{ppm}"] = bool(abs(med - fm) / fm * 1e6 <= ppm)
            rows.append(rec)
        df = pd.DataFrame(rows)
        print(f"\n=== tier {tier}: {len(df):,} molecules" + (" (final slice excluded)" if tier == 1 else ""))
        print("answer formula mass vs the table's exact_mass: |diff| > 1 mDa for", int((df.formula_mass_minus_exact_mass_mDa.abs() > 1).sum()), "molecules (charged or isotope-labelled structures)")
        for k in ("ten_elements", "carbon", "parity", "rdbe_ok", "senior", "all"):
            print(f"  rule {k:13s}: fails {int((~df[f'rule_{k}']).sum()):4d}")
        bad = df[~df.rule_all]
        if len(bad):
            print("  failing formulas:", a.loc[bad.molecule_id, "molecular_formula"].value_counts().head(12).to_dict())
        for col in ("consensus_5", "union_5", "consensus_10", "union_10"):
            miss = int((~df[col]).sum())
            print(f"  {col:13s}: recall {df[col].mean()*100:6.2f} %   misses {miss}")
        if tier == 1:
            print("  by slice, union_10 misses:", (~df.union_10).groupby(df.slice).sum().to_dict(), "of", df.slice.value_counts().to_dict())
            print("  by slice, consensus_10 misses:", (~df.consensus_10).groupby(df.slice).sum().to_dict())
        both = df.rule_all & df.union_10
        print(f"  answer formula valid AND inside the +-10 ppm union: {both.mean()*100:.2f} %  ({int((~both).sum())} misses)")

main()
