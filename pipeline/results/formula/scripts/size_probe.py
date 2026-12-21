"""How many formulas a +-10 ppm window holds under the physical rules alone (ten elements, no count caps, C >= 1,
even-electron parity, RDBE >= 0, SENIOR with max valences), on the test-like tier-1 masses (np and tb slices,
final slice excluded), with the time per query. Counts only; nothing is written."""
import sys, time
sys.path.insert(0, "/home/dean/mass-spec")
import numpy as np, pandas as pd, pyarrow.parquet as pq
import numba
from pipeline.formula.elements import MASS
from clean.adducts import ADDUCTS

ROOT = "/home/dean/mass-spec"
FINAL = set(open(f"{ROOT}/legacy-pipeline/benchmark/frozen/final_slice_t1.txt").read().split())
EL = ["C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"]
M = np.array([MASS[e] for e in EL])

@numba.njit(cache=False)
def count(lo, hi, m):
    mC, mH, mN, mO, mP, mS, mF, mCl, mBr, mI = m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9]
    n = 0
    for nI in range(int(hi / mI) + 1):
        r9 = nI * mI
        for nBr in range(int((hi - r9) / mBr) + 1):
            r8 = r9 + nBr * mBr
            for nCl in range(int((hi - r8) / mCl) + 1):
                r7 = r8 + nCl * mCl
                for nS in range(int((hi - r7) / mS) + 1):
                    r6 = r7 + nS * mS
                    for nP in range(int((hi - r6) / mP) + 1):
                        r5 = r6 + nP * mP
                        for nF in range(int((hi - r5) / mF) + 1):
                            r4 = r5 + nF * mF
                            X = nF + nCl + nBr + nI
                            for nO in range(int((hi - r4) / mO) + 1):
                                r3 = r4 + nO * mO
                                for nN in range(int((hi - r3) / mN) + 1):
                                    r2 = r3 + nN * mN
                                    for nC in range(1, int((hi - r2) / mC) + 1):
                                        r1 = r2 + nC * mC
                                        h0 = int(np.ceil((lo - r1) / mH - 1e-9))
                                        if h0 < 0:
                                            h0 = 0
                                        h1 = int(np.floor((hi - r1) / mH + 1e-9))
                                        for nH in range(h0, h1 + 1):
                                            mass = r1 + nH * mH
                                            if mass < lo or mass >= hi:
                                                continue
                                            if (nH + X + nN + nP) % 2 != 0:
                                                continue
                                            if 2 * nC - nH - X + nN + nP + 2 < 0:  # RDBE >= 0
                                                continue
                                            if nH + X > 2 * nC + 3 * nN + 3 * nP + 4 * nS + 2:  # SENIOR, max valences
                                                continue
                                            n += 1
    return n

def masses_np_tb():
    a = pq.read_table(f"{ROOT}/build/benchmark/tier1_answers.parquet", columns=["molecule_id", "exact_mass", "slice"]).to_pandas()
    a = a[a.slice.isin(["np", "tb"]) & ~a.molecule_id.isin(FINAL)]
    return np.sort(a.exact_mass.to_numpy())

def masses_placeholder():
    t = pq.read_table(f"{ROOT}/data/competition/test.parquet", columns=["molecule_id", "adduct", "precursor_mz"]).to_pandas()
    t["m"] = [(mz * abs(ADDUCTS[a][0]) - ADDUCTS[a][2]) / ADDUCTS[a][1] for mz, a in zip(t.precursor_mz, t.adduct)]
    return np.sort(t.groupby("molecule_id").m.median().to_numpy())

if __name__ == "__main__":
    count(300.0 * (1 - 1e-5), 300.0 * (1 + 1e-5), M)  # compile
    ms = masses_np_tb()
    ph = masses_placeholder()
    edges = [157, 300, 500, 700, 900, 1160]
    print("mass distribution (molecules per band 157-300 / 300-500 / 500-700 / 700-900 / 900-1159):")
    print("  np+tb      :", np.histogram(ms, edges)[0].tolist(), "of", len(ms), f"max {ms.max():.1f}")
    print("  placeholder:", np.histogram(ph, edges)[0].tolist(), "of", len(ph), f"max {ph.max():.1f}")
    rows, secs = [], []
    t_all = time.time()
    for m in ms:
        t0 = time.time()
        n = count(m * (1 - 1e-5), m * (1 + 1e-5), M)
        rows.append(n); secs.append(time.time() - t0)
    rows, secs = np.array(rows), np.array(secs)
    print(f"\n+-10 ppm, physical rules only, np+tb ({len(ms)} masses): total {rows.sum():,} formulas in {time.time()-t_all:.1f} s one thread")
    print(f"  per molecule: median {np.median(rows):,.0f}  p90 {np.percentile(rows, 90):,.0f}  max {rows.max():,}  (slowest query {secs.max():.1f} s)")
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (ms >= lo) & (ms < hi)
        if sel.any():
            print(f"  band {lo}-{hi}: n={sel.sum():3d}  median {np.median(rows[sel]):>12,.0f}  max {rows[sel].max():>12,}  rows in band {rows[sel].sum():>14,}  seconds {secs[sel].sum():6.1f}")
