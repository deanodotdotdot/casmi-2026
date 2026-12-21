"""What adding As, Se, B and Si costs: formulas per +-10 ppm window at three masses, with each extra element capped
at 2 (As, Se) or 1 (B, Si), under the physical rules extended to them (parity counts the odd-valence As and B; RDBE
adds Si and (As + B)/2), against the ten-element baseline. Also the growth with window width for the ten elements."""
import sys, time, math; sys.path.insert(0, "/home/dean/mass-spec")
import numpy as np, numba
from pipeline.formula.elements import MASS
from pipeline.formula import decompose as D
EL = ["C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "As", "Se", "B", "Si"]
M = np.array([MASS[e] for e in EL])

@numba.njit(cache=False)
def count14(lo, hi, m, lim):
    mC, mH, mN, mO, mP, mS, mF, mCl, mBr, mI, mAs, mSe, mB, mSi = m
    n = 0
    for nI in range(min(lim[9], int(hi / mI)) + 1):
        r13 = nI * mI
        for nSe in range(min(lim[11], int((hi - r13) / mSe)) + 1):
            r12 = r13 + nSe * mSe
            for nBr in range(min(lim[8], int((hi - r12) / mBr)) + 1):
                r11 = r12 + nBr * mBr
                for nAs in range(min(lim[10], int((hi - r11) / mAs)) + 1):
                    r10 = r11 + nAs * mAs
                    for nCl in range(min(lim[7], int((hi - r10) / mCl)) + 1):
                        r9 = r10 + nCl * mCl
                        for nSi in range(min(lim[13], int((hi - r9) / mSi)) + 1):
                            r8 = r9 + nSi * mSi
                            for nS in range(min(lim[5], int((hi - r8) / mS)) + 1):
                                r7 = r8 + nS * mS
                                for nP in range(min(lim[4], int((hi - r7) / mP)) + 1):
                                    r6 = r7 + nP * mP
                                    for nF in range(min(lim[6], int((hi - r6) / mF)) + 1):
                                        r5 = r6 + nF * mF
                                        X = nF + nCl + nBr + nI
                                        for nO in range(min(lim[3], int((hi - r5) / mO)) + 1):
                                            r4 = r5 + nO * mO
                                            for nN in range(min(lim[2], int((hi - r4) / mN)) + 1):
                                                r3 = r4 + nN * mN
                                                for nB in range(min(lim[12], int((hi - r3) / mB)) + 1):
                                                    r2 = r3 + nB * mB
                                                    for nC in range(1, min(lim[0], int((hi - r2) / mC)) + 1):
                                                        r1 = r2 + nC * mC
                                                        h0 = int(math.ceil((lo - r1) / mH - 1e-9))
                                                        if h0 < 0:
                                                            h0 = 0
                                                        h1 = int(math.floor((hi - r1) / mH + 1e-9))
                                                        for nH in range(h0, h1 + 1):
                                                            mass = r1 + nH * mH
                                                            if mass < lo or mass >= hi:
                                                                continue
                                                            if (nH + X + nN + nP + nAs + nB) % 2 != 0:
                                                                continue
                                                            if 2 * (nC + nSi) - nH - X + nN + nP + nAs + nB + 2 < 0:
                                                                continue
                                                            n += 1
    return n

BIG = 1 << 30
def lim(**caps):
    l = np.full(14, BIG, np.int64)
    for e in ("As", "Se", "B", "Si"):
        l[EL.index(e)] = caps.get(e, 0)
    return l

count14(299.0, 299.01, M, lim())  # compile
print("formulas per +-10 ppm window under the physical rules, by element set (caps: As, Se <= 2; B, Si <= 1):")
print(f"{'mass':>8} {'ten':>10} {'+Se':>10} {'+As':>10} {'+As+Se':>10} {'+B':>10} {'+Si':>10} {'all four':>12}   seconds(all four)")
for mass in (348.1838, 500.2563, 700.31):
    lo, hi = D.window_of(mass, 10)
    base = D.count_window(lo, hi)
    assert count14(lo, hi, M, lim()) == base
    vals = [count14(lo, hi, M, lim(Se=2)), count14(lo, hi, M, lim(As=2)), count14(lo, hi, M, lim(As=2, Se=2)), count14(lo, hi, M, lim(B=1)), count14(lo, hi, M, lim(Si=1))]
    t0 = time.time(); allf = count14(lo, hi, M, lim(As=2, Se=2, B=1, Si=1)); dt = time.time() - t0
    print(f"{mass:8.2f} {base:>10,} " + " ".join(f"{v:>10,}" for v in vals) + f" {allf:>12,}   {dt:.1f}")
print("\nten elements, growth with the window half-width:")
for mass in (348.1838, 700.31):
    print(f"  {mass:.2f} Da: " + ", ".join(f"+-{w} ppm {D.count_window(*D.window_of(mass, w)):,}" for w in (5, 10, 15, 20, 30)))
