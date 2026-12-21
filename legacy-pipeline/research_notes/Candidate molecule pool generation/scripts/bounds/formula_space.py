"""Q7: how many candidate formulas over C, H, N, O, P, S, F, Cl, Br, I lie within +/-5 ppm of a neutral mass, under
(i) permissive valence limits, (ii) the Seven Golden Rules, (iii) the proposed bounds; and how many distinct formulas
COCONUT, tier A and the whole pool actually hold in the same windows (neutral, unlabelled, closed-shell, single-component
rows only, the space the enumerator covers; RDKit CalcExactMolWt subtracts electron masses for charged species and
honours isotope labels, so charged or labelled rows are not comparable).

Enumerator: nested loops over I, Br, Cl, S, P, F, O, N, C (each bounded by the mass left), H solved from the mass
(at most one H count fits a 5 ppm window), kept when |mass - M| <= 5e-6 M, C >= 1, and the permissive valence test holds:
LEWIS parity (H + X + N + P even) and SENIOR (iii) with the maximum valences N5 P5 S6 (H + X <= 2C + 3N + 3P + 4S + 2);
SENIOR (ii) and the other rule sets are then applied to the enumerated arrays with rules.py.  Monoisotopic masses from
RDKit's periodic table (the same masses CalcExactMolWt uses).
Two window centres per nominal mass: the exact value (200.0000 ...) and the median RDKit mass of COCONUT molecules within
+/-0.5 Da of it (where real molecules sit).  Run: .venv/bin/python -I -B formula_space.py
"""
import sys
sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/bounds')
from common import *  # noqa: F401,F403
import rules
import re
import numpy as np, pandas as pd, pyarrow.parquet as pq
import numba
from multiprocessing import get_context

EL10 = ['C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I']
MASSES = [200.0, 300.0, 348.0, 500.0, 700.0, 900.0, 1100.0]
PPM = 5.0


@numba.njit(cache=False)
def kernel(M, tol, m, out, fill):
    mC, mH, mN, mO, mP, mS, mF, mCl, mBr, mI = m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9]
    hi = M + tol
    cnt = 0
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
                                        rem = M - (r2 + nC * mC)
                                        nH = int(np.floor(rem / mH + 0.5))
                                        if nH < 0:
                                            continue
                                        if abs(rem - nH * mH) > tol:
                                            continue
                                        if (nH + X + nN + nP) % 2 != 0:
                                            continue
                                        if nH + X > 2 * nC + 3 * nN + 3 * nP + 4 * nS + 2:
                                            continue
                                        if fill:
                                            out[cnt, 0] = nC; out[cnt, 1] = nH; out[cnt, 2] = nN; out[cnt, 3] = nO; out[cnt, 4] = nP
                                            out[cnt, 5] = nS; out[cnt, 6] = nF; out[cnt, 7] = nCl; out[cnt, 8] = nBr; out[cnt, 9] = nI
                                        cnt += 1
    return cnt


def element_masses():
    from rdkit import Chem
    pt = Chem.GetPeriodicTable()
    return np.array([pt.GetMostCommonIsotopeMass(e) for e in EL10])


def enumerate_window(M, ppm=PPM):
    m = element_masses()
    tol = M * ppm * 1e-6
    dummy = np.zeros((1, 10), np.int32)
    n = kernel(M, tol, m, dummy, False)
    out = np.zeros((n, 10), np.int32)
    kernel(M, tol, m, out, True)
    d = {e: out[:, i] for i, e in enumerate(EL10)}
    d['mass'] = out @ m
    return d


def parse_formula(f):
    c = dict.fromkeys(rules.ELEM, 0)
    other = 0
    for el, k in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        k = int(k) if k else 1
        if el in c:
            c[el] += k
        else:
            other += k
    return c, other


def pool_window_task(args):
    rg, windows, excl_path = args
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors as D
    RDLogger.DisableLog('rdApp.*')
    excl = set(open(excl_path).read().split())
    f = pq.ParquetFile(POOL)
    t = f.read_row_group(rg, columns=['molecule_key', 'smiles', 'exact_mass', 'tier', 'in_coconut']).to_pandas()
    rows = []
    for wi, (c, tol) in enumerate(windows):
        sel = t[(t.exact_mass >= c - tol - 0.01) & (t.exact_mass <= c + tol + 0.01) & ~t.molecule_key.isin(excl)]
        for key, smi, tier, inc in zip(sel.molecule_key, sel.smiles, sel.tier, sel.in_coconut):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            m = D.CalcExactMolWt(mol)
            if abs(m - c) <= tol:
                q = Chem.GetFormalCharge(mol)
                iso = sum(a.GetIsotope() != 0 for a in mol.GetAtoms())
                rad = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
                frags = len(Chem.GetMolFrags(mol))
                rows.append((wi, key, mol_formula(mol), tier, bool(inc), m, q == 0 and iso == 0 and rad == 0 and frags == 1))
    return rows


if __name__ == '__main__':
    t0 = time.time()
    p2 = pd.read_parquet(FEAT / 'P2.parquet', columns=['mass', 'formula', 'netq', 'n_iso', 'n_rad', 'n_frags'])
    p2['neutral_closed'] = (p2.netq == 0) & (p2.n_iso == 0) & (p2.n_rad == 0) & (p2.n_frags == 1)
    centres = []
    for M in MASSES:
        near = p2.mass[(p2.mass >= M - 0.5) & (p2.mass <= M + 0.5)]
        centres.append((M, 'exact', M))
        centres.append((M, 'coconut_median', float(np.median(near)) if len(near) else np.nan))
    windows = [(c, c * PPM * 1e-6) for _, _, c in centres]
    # observed formulas: COCONUT (features), tier A and whole pool (pool rows, RDKit formula and mass)
    f = pq.ParquetFile(POOL)
    ncol = f.schema_arrow.get_field_index('exact_mass')
    lo = min(c - t for c, t in windows) - 0.02
    hi = max(c + t for c, t in windows) + 0.02
    rgs = []
    for rg in range(f.metadata.num_row_groups):
        st = f.metadata.row_group(rg).column(ncol).statistics
        if any(st.min <= c + t + 0.01 and st.max >= c - t - 0.01 for c, t in windows):
            rgs.append(rg)
    with get_context('spawn').Pool(min(28, len(rgs))) as pool:
        obs = [r for rows in pool.imap_unordered(pool_window_task, [(rg, windows, str(DATA / 'excl_keys.txt')) for rg in rgs]) for r in rows]
    obs = pd.DataFrame(obs, columns=['w', 'key', 'formula', 'tier', 'in_coconut', 'mass', 'neutral_closed'])
    obs.to_parquet(OUT / 'q7_window_pool_rows.parquet', index=False)
    log(f'{len(obs):,} pool rows in the {len(windows)} windows ({time.time()-t0:.0f}s)')
    kernel(300.0, 0.0015, element_masses(), np.zeros((1, 10), np.int32), False)  # compile
    rows = []
    for wi, ((M, kind, c), (_, tol)) in enumerate(zip(centres, windows)):
        t1 = time.time()
        d = enumerate_window(c)
        n_perm = len(d['C'])
        d['netq'] = np.zeros(n_perm); d['n_metal'] = np.zeros(n_perm); d['n_other'] = np.zeros(n_perm)
        x = rules.derive(d)
        k = rules.kf_rules(d, x)
        bg = rules.proposed_bounds(d, x, tag='q9999')
        bt = rules.proposed_bounds(d, x, tag='q999')
        perm = np.asarray(x['senior_max'], bool)
        ground = np.asarray(x['senior_ground'], bool) & (np.asarray(x['rdbe_raw']) >= 0)
        rec = dict(M=M, centre=kind, centre_mass=round(c, 4), tol_mDa=round(tol * 1e3, 3),
                   i_permissive_maxvalence=int(perm.sum()), i_ground_valence_rdbe_ge0=int((perm & ground).sum()),
                   i_ground_CHNOPS_only=int((perm & ground & (d['F'] + d['Cl'] + d['Br'] + d['I'] == 0)).sum()),
                   ii_kf_common=int((perm & np.asarray(k['kf_all_common'])).sum()), ii_kf_extended=int((perm & np.asarray(k['kf_all_extended'])).sum()))
        rec['iii_proposed_generous_q9999'] = int((perm & np.asarray(bg['formula_all'])).sum())
        rec['iii_proposed_tight_q999'] = int((perm & np.asarray(bt['formula_all'])).sum())
        rec['iii_generous_CHNOPS_only'] = int((perm & np.asarray(bg['formula_all']) & (d['F'] + d['Cl'] + d['Br'] + d['I'] == 0)).sum())
        # observed distinct formulas in the window
        o_all = obs[obs.w == wi]
        cw_all = p2[(p2.mass - c).abs() <= tol]
        rec['obs_pool_rows_any_form'] = len(o_all)
        rec['obs_pool_formulas_any_form'] = o_all.formula.nunique()
        # the comparison set: neutral, unlabelled, closed-shell, single-component rows (the space the enumerator covers)
        o = o_all[o_all.neutral_closed]
        cw = cw_all[cw_all.neutral_closed]
        sets = {'coconut': set(cw.formula), 'tierA': set(o.formula[o.tier == 'A']), 'pool': set(o.formula)}
        for name, s in sets.items():
            rec[f'obs_{name}_formulas'] = len(s)
        rec['obs_pool_rows'] = len(o)
        rec['obs_tierA_rows'] = int((o.tier == 'A').sum())
        rec['obs_coconut_rows'] = len(cw)
        # how many of the observed pool formulas each rule set would have enumerated
        ops = sorted(sets['pool'])
        if ops:
            parsed = [parse_formula(s) for s in ops]
            od = {e: np.array([p[0][e] for p in parsed]) for e in rules.ELEM}
            od['n_other'] = np.array([p[1] for p in parsed]); od['n_metal'] = np.zeros(len(ops)); od['netq'] = np.zeros(len(ops)); od['mass'] = np.full(len(ops), c)
            ox = rules.derive(od); ok = rules.kf_rules(od, ox)
            ten = (od['B'] + od['Si'] + od['Se'] + od['As'] + od['n_other']) == 0
            rec['obs_pool_formulas_in_10_elements'] = int(ten.sum())
            rec['obs_pool_formulas_pass_permissive'] = int((ten & np.asarray(ox['senior_max'], bool)).sum())
            rec['obs_pool_formulas_pass_kf_common'] = int((ten & np.asarray(ok['kf_all_common'])).sum())
            rec['obs_pool_formulas_pass_generous'] = int((ten & np.asarray(rules.proposed_bounds(od, ox, tag='q9999')['formula_all'])).sum())
            rec['obs_pool_formulas_pass_tight'] = int((ten & np.asarray(rules.proposed_bounds(od, ox, tag='q999')['formula_all'])).sum())
            cs = sorted(sets['coconut'])
            if cs:
                pc = [parse_formula(s_) for s_ in cs]
                cd = {e: np.array([p_[0][e] for p_ in pc]) for e in rules.ELEM}
                cd['n_other'] = np.array([p_[1] for p_ in pc]); cd['n_metal'] = np.zeros(len(cs)); cd['netq'] = np.zeros(len(cs)); cd['mass'] = np.full(len(cs), c)
                cx = rules.derive(cd)
                cten = (cd['B'] + cd['Si'] + cd['Se'] + cd['As'] + cd['n_other']) == 0
                rec['obs_coconut_formulas_pass_generous'] = int((cten & np.asarray(rules.proposed_bounds(cd, cx, tag='q9999')['formula_all'])).sum())
        rows.append(rec)
        log(f"M={M} {kind} centre {c:.4f}: permissive {n_perm:,}; {time.time()-t1:.1f}s")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / 'q7_formula_space.csv', index=False)
    print(res.to_string())
    log(f'done in {time.time()-t0:.0f}s')
