"""Recall under a precision-aware tolerance (10 ppm of the neutral mass plus half of the recorded precursor's last
decimal), from the answers' masses alone, against the plain +-10 ppm windows; and the tolerance each label precision
gives at its median mass. Counts only (the measurement behind the stage's precision term)."""
import sys; sys.path.insert(0, "/home/dean/mass-spec")
import numpy as np, pandas as pd, pyarrow.parquet as pq
from pipeline.formula.rules import parse_formula, MASSES
from pipeline.formula.stage import neutral_mass, decimals_of
ROOT = "/home/dean/mass-spec"; FINAL = set(open(f"{ROOT}/legacy-pipeline/benchmark/frozen/final_slice_t1.txt").read().split())
for tier in (1, 2):
    a = pq.read_table(f"{ROOT}/build/benchmark/tier{tier}_answers.parquet", columns=["molecule_id", "molecular_formula", "slice"]).to_pandas().set_index("molecule_id")
    q = pq.read_table(f"{ROOT}/build/benchmark/tier{tier}_queries.parquet", columns=["molecule_id", "adduct", "precursor_mz"]).to_pandas()
    if tier == 1:
        q = q[~q.molecule_id.isin(FINAL)]
    fm = {m: (float(parse_formula(f) @ MASSES) if parse_formula(f) is not None else np.nan) for m, f in a.molecular_formula.items()}
    q["ans"] = q.molecule_id.map(fm); q["neutral"] = [neutral_mass(mz, ad) for mz, ad in zip(q.precursor_mz, q.adduct)]
    q["k"] = q.precursor_mz.map(lambda x: decimals_of(x) if decimals_of(x) is not None else 9)
    q["tol_da"] = q.neutral * 1e-5 + np.where(q.k <= 6, 0.5 * 10.0 ** (-q.k), 0.0)
    q["ok10"] = (q.neutral - q.ans).abs() <= q.neutral * 1e-5
    q["ok_round"] = (q.neutral - q.ans).abs() <= q.tol_da
    g = q.groupby("molecule_id").agg(ok10=("ok10", "any"), ok_round=("ok_round", "any"))
    g = g[g.index.map(lambda m: np.isfinite(fm[m]))]
    print(f"tier {tier}: molecules with a valid formula {len(g)}: within 10 ppm {int(g.ok10.sum())}; with the precision term {int(g.ok_round.sum())} (recovered {int((g.ok_round & ~g.ok10).sum())})")
    if tier == 1:
        for s in ("np", "tb", "gnps"):
            gg = g[g.index.isin(a.index[a.slice == s])]; print(f"   {s}: {int(gg.ok10.sum())} -> {int(gg.ok_round.sum())} of {len(gg)}")
    for k, gk in q.groupby("k"):
        if len(gk) > 20:
            m = gk.neutral.median(); print(f"   labels with {k} decimals: {len(gk):,} spectra, median mass {m:.0f}: tolerance {(m*1e-5 + (0.5*10**-k if k <= 6 else 0))/m*1e6:.1f} ppm")
