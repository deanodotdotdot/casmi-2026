"""Derived formula columns, the Seven Golden Rules (Kind & Fiehn 2007, BMC Bioinformatics 8:105; numbers read from the
PMC full text, PMC1851972, Tables 1-4 and the Rule #2 text) and the proposed bounds, vectorised over element-count arrays.

Definitions (stated in the notes next to each table):
- rdbe_raw = C + Si + 1 - (H + F + Cl + Br + I)/2 + (N + P + B + As)/2  (Kind & Fiehn eq. 1, extended with B and As as
  trivalent; O, S, Se contribute 0), computed on the formula as written (formal charges ignored);
- rdbe_adj = rdbe_raw + netq/2  (each positive formal charge raises the atom's valence by one, each negative lowers it);
- LEWIS (even-electron formula) = rdbe_raw integer, i.e. H + halogens + N + P + B + As even;
- SENIOR (i) odd-valence atom count even, (ii) sum of valences >= 2 x the largest valence present, (iii) sum of valences
  >= 2 x (atoms - 1); with ground valences (C4 H1 N3 O2 P3 S2 X1 Si4 B3 Se2 As3) or with the maximum valences the paper
  allows (N5, P5, S6; also As5, Se6);
- nitrogen rule: nominal mass (C12 H1 N14 O16 P31 S32 F19 Cl35 Br79 I127 B11 Si28 Se80 As75) parity equals N parity;
- molecules with a metal or another element (Ge, Te, ...) get NaN for all of these and fail every formula rule.
"""
import numpy as np
import pandas as pd

ELEM = ['C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I', 'B', 'Si', 'Se', 'As']
VAL_GROUND = dict(C=4, H=1, N=3, O=2, P=3, S=2, F=1, Cl=1, Br=1, I=1, B=3, Si=4, Se=2, As=3)
VAL_MAX = dict(VAL_GROUND, N=5, P=5, S=6, Se=6, As=5)
NOMINAL = dict(C=12, H=1, N=14, O=16, P=31, S=32, F=19, Cl=35, Br=79, I=127, B=11, Si=28, Se=80, As=75)

# Table 1, the higher of the DNP and Wiley maxima per element (the paper: "For each element, the higher count was taken")
KF_T1 = {
    500: dict(C=39, H=72, N=20, O=20, P=9, S=10, F=16, Cl=10, Br=5, Si=8),
    1000: dict(C=78, H=126, N=25, O=27, P=9, S=14, F=34, Cl=12, Br=8, Si=14),
    2000: dict(C=156, H=236, N=32, O=63, P=9, S=14, F=48, Cl=12, Br=10, Si=15),
}
KF_DOMAIN = {'C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'Si'}   # "limited to elements C, H, N, S, O, P, F, Cl, Br and Si"
KF_HC = {'common': (0.2, 3.1), 'extended': (0.1, 6.0)}            # Table 2
KF_RATIO = {'common': dict(F=1.5, Cl=0.8, Br=0.8, N=1.3, O=1.2, P=0.3, S=0.8, Si=0.5),
            'extended': dict(F=6, Cl=2, Br=2, N=4, O=3, P=2, S=3, Si=1)}


def col(d, k):
    v = d[k] if k in d else 0
    return np.asarray(v, dtype=float) if not np.isscalar(v) else np.full(len(d['C']), float(v))


def derive(d):
    """d: mapping with element-count arrays (any missing element counts as 0), optional netq, n_metal, n_other, mass.
    Returns a DataFrame of derived columns."""
    n = len(np.asarray(d['C']))
    E = {k: col(d, k) for k in ELEM}
    netq = col(d, 'netq') if 'netq' in d else np.zeros(n)
    defined = (col(d, 'n_metal') == 0) & (col(d, 'n_other') == 0) if 'n_metal' in d else np.ones(n, bool)
    hal = E['F'] + E['Cl'] + E['Br'] + E['I']
    out = pd.DataFrame(index=np.arange(n))
    out['hal'] = hal
    C = E['C']
    with np.errstate(divide='ignore', invalid='ignore'):
        for k, num in (('H_C', E['H']), ('N_C', E['N']), ('O_C', E['O']), ('P_C', E['P']), ('S_C', E['S']), ('hal_C', hal),
                       ('F_C', E['F']), ('Cl_C', E['Cl']), ('Br_C', E['Br']), ('I_C', E['I']), ('Si_C', E['Si'])):
            out[k] = np.where(C > 0, num / np.where(C > 0, C, 1), np.nan)
    rdbe = C + E['Si'] + 1 - (E['H'] + hal) / 2 + (E['N'] + E['P'] + E['B'] + E['As']) / 2
    out['rdbe_raw'] = np.where(defined, rdbe, np.nan)
    out['rdbe_adj'] = out['rdbe_raw'] + netq / 2
    odd = E['H'] + hal + E['N'] + E['P'] + E['B'] + E['As']
    out['lewis'] = defined & (odd % 2 == 0)
    natoms = sum(E[k] for k in ELEM)
    for name, V in (('ground', VAL_GROUND), ('max', VAL_MAX)):
        sumv = sum(E[k] * V[k] for k in ELEM)
        maxv = np.zeros(n)
        for k in ELEM:
            maxv = np.where(E[k] > 0, np.maximum(maxv, V[k]), maxv)
        ok = defined & (odd % 2 == 0) & (sumv >= 2 * maxv) & (sumv >= 2 * (natoms - 1))
        out[f'senior_{name}'] = ok
    nominal = sum(E[k] * NOMINAL[k] for k in ELEM)
    out['nrule'] = defined & ((nominal % 2) == (E['N'] % 2))
    out['defined'] = defined
    return out


def kf_rules(d, x=None):
    """Boolean columns for the Seven Golden Rules that a formula can be tested against (rules 1, 2, 4, 5, 6; rule 3 needs
    isotope patterns and rule 7 applies to TMS derivatives only).  A formula with an element outside the rules' element set
    (I, B, Se, As, metals, others) fails every rule ('kf_domain' False)."""
    if x is None:
        x = derive(d)
    n = len(x)
    E = {k: col(d, k) for k in ELEM}
    mass = col(d, 'mass')
    domain = np.asarray(x['defined'], bool) & (E['I'] == 0) & (E['B'] == 0) & (E['Se'] == 0) & (E['As'] == 0)
    r = pd.DataFrame(index=np.arange(n))
    r['kf_domain'] = domain
    band = np.where(mass < 500, 500, np.where(mass < 1000, 1000, 2000))
    ok1 = domain.copy()
    for b, lim in KF_T1.items():
        sel = band == b
        for k, v in lim.items():
            ok1 &= ~sel | (E[k] <= v)
    r['kf1_counts'] = ok1
    r['kf2_lewis_senior'] = domain & np.asarray(x['lewis'], bool) & np.asarray(x['senior_max'], bool)
    C = E['C']
    for rng in ('common', 'extended'):
        lo, hi = KF_HC[rng]
        hc = np.asarray(x['H_C'])
        r[f'kf4_hc_{rng}'] = domain & (C > 0) & (hc >= lo) & (hc <= hi)
        ok5 = domain & (C > 0)
        for k, v in KF_RATIO[rng].items():
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where(C > 0, E[k] / np.where(C > 0, C, 1), np.inf)
            ok5 &= ratio <= v
        r[f'kf5_ratio_{rng}'] = ok5
    N, O, P, S = E['N'], E['O'], E['P'], E['S']
    ok6 = domain.copy()
    ok6 &= ~((N > 1) & (O > 1) & (P > 1) & (S > 1)) | ((N < 10) & (O < 20) & (P < 4) & (S < 3))
    ok6 &= ~((N > 3) & (O > 3) & (P > 3)) | ((N < 11) & (O < 22) & (P < 6))
    ok6 &= ~((O > 1) & (P > 1) & (S > 1)) | ((O < 14) & (P < 3) & (S < 3))
    ok6 &= ~((P > 1) & (S > 1) & (N > 1)) | ((P < 3) & (S < 3) & (N < 4))
    ok6 &= ~((N > 6) & (O > 6) & (S > 6)) | ((N < 19) & (O < 14) & (S < 8))
    r['kf6_hnops'] = ok6
    for rng in ('common', 'extended'):
        r[f'kf_all_{rng}'] = r['kf1_counts'] & r['kf2_lewis_senior'] & r[f'kf4_hc_{rng}'] & r[f'kf5_ratio_{rng}'] & r['kf6_hnops']
    return r



# ------------------------------------------------------------------------------------------------- the proposed bounds

_TH = {}


def thresholds(tag='q9999'):
    if tag not in _TH:
        import json
        from pathlib import Path
        _TH[tag] = json.loads((Path(__file__).resolve().parent / 'out' / f'bounds_thresholds_{tag}.json').read_text())
    return _TH[tag]


def proposed_bounds(d, x=None, tag='q9999'):
    """Boolean columns, one per proposed bound (True = kept), from out/bounds_thresholds_{tag}.json (derive_bounds.py).
    Formula bounds (F*) need only element counts and mass and therefore also apply to enumerated formulas; structure
    bounds (S*) need the molecule feature columns and are True when those columns are absent."""
    th = thresholds(tag)
    if x is None:
        x = derive(d)
    n = len(x)
    E = {k: col(d, k) for k in ELEM}
    mass = col(d, 'mass')
    b = pd.DataFrame(index=np.arange(n))
    defined = np.asarray(x['defined'], bool)
    b['F1_elements_CHNOPS_FClBrI'] = defined & (E['B'] == 0) & (E['Si'] == 0) & (E['Se'] == 0) & (E['As'] == 0)
    b['F2_even_electron_formula'] = np.asarray(x['lewis'], bool)
    radj = np.asarray(x['rdbe_adj'], float)
    b['F3_rdbe_ge_0'] = radj >= th['rdbe_adj_min']
    binv = bin_of(mass)
    ok_counts = np.ones(n, bool); ok_ratio = np.ones(n, bool); ok_hc = np.ones(n, bool); ok_rmax = np.ones(n, bool); ok_cmin = np.ones(n, bool)
    per_el = {k: np.ones(n, bool) for k in th['elements_allowed']}
    per_ratio = {k: np.ones(n, bool) for k in ('N_C', 'O_C', 'P_C', 'S_C', 'hal_C')}
    for i, bn in enumerate(BIN_NAMES_):
        sel = binv == i
        for k, v in th['count_caps'][bn].items():
            per_el[k] &= ~sel | (E[k] <= v)
        for k, v in th['ratio_caps'][bn].items():
            r = np.asarray(x[k], float)
            per_ratio[k] &= ~sel | (np.nan_to_num(r, nan=np.inf) <= v)
        hc = np.asarray(x['H_C'], float)
        ok_hc &= ~sel | ((hc >= th['hc_min'][bn]) & (hc <= th['hc_max'][bn]))
        ok_rmax &= ~sel | (radj <= th['rdbe_adj_max'][bn])
        ok_cmin &= ~sel | (E['C'] >= th['c_min'][bn])
    for k in th['elements_allowed']:
        b[f'F4_count_{k}'] = per_el[k]
    b['F5_HC_range'] = ok_hc
    for k in ('N_C', 'O_C', 'P_C', 'S_C', 'hal_C'):
        b[f'F6_ratio_{k}'] = per_ratio[k]
    b['F7_rdbe_max'] = ok_rmax
    b['F8_C_min'] = ok_cmin
    fcols = [c for c in b.columns if c.startswith('F')]
    b['formula_all'] = b[fcols].all(axis=1)
    # structure bounds
    have = 'n_frags' in d
    def c(name, default=0.0):
        return col(d, name) if have and name in d else np.full(n, default)
    b['S1_neutral_single_closed_shell'] = (c('netq') == 0) & (c('n_frags', 1) == 1) & (c('n_rad') == 0) & (c('n_iso') == 0)
    sc = th['struct_caps']
    b['S2_r3_count'] = c('n_r3') <= sc['n_r3']
    b['S3_r4_count'] = c('n_r4') <= sc['n_r4']
    for k in ('pat_OO', 'pat_NN_nonarom', 'pat_NO_neutral_single', 'pat_SS', 'pat_aminal', 'pat_hemiaminal', 'pat_orthoester'):
        b[f'S4_{k[4:]}_count'] = c(k) <= sc[k]
    forb = np.ones(n, bool)
    for g in th['forbidden_groups']:
        forb &= c('pat_' + g) == 0
    b['S5_no_forbidden_groups'] = forb
    scols = [c_ for c_ in b.columns if c_.startswith('S')]
    b['structure_all'] = b[scols].all(axis=1)
    b['all'] = b['formula_all'] & b['structure_all']
    if have and 'np' in d:
        b['soft_np_min'] = np.nan_to_num(col(d, 'np'), nan=-99) >= th['soft']['np_min']
        b['soft_sa_max'] = np.nan_to_num(col(d, 'sa'), nan=99) <= th['soft']['sa_max']
    return b


BIN_EDGES_ = [(157.0, 300.0), (300.0, 500.0), (500.0, 800.0), (800.0, 1159.0000001)]
BIN_NAMES_ = ['157-300', '300-500', '500-800', '800-1159']


def bin_of(mass):
    mass = np.asarray(mass, float)
    out = np.full(mass.shape, -1, dtype=np.int8)
    for i, (lo, hi) in enumerate(BIN_EDGES_):
        out[(mass >= lo) & (mass < hi)] = i
    return out
