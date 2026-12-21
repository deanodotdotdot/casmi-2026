"""Shared definitions for the empirical-bounds measurement (research notes: empirical_bounds.md).

Run every entry script as /home/dean/mass-spec/.venv/bin/python -I -B <script>; each adds this directory to sys.path.
Nothing here reads final-slice rows beyond the molecule_ids/keys needed to drop them.
"""
import sys
sys.dont_write_bytecode = True
import hashlib, json, os, re, time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path('/home/dean/mass-spec')
WORK = Path('/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/bounds')
DATA = WORK / 'data'
FEAT = WORK / 'features'
OUT = WORK / 'out'
for d in (DATA, FEAT, OUT):
    d.mkdir(parents=True, exist_ok=True)

POOL = ROOT / 'build/pool/pool.parquet'
TIER1 = ROOT / 'build/benchmark/tier1_answers.parquet'
FINAL_SLICE = ROOT / 'benchmark/frozen/final_slice_t1.txt'
COHORT = ROOT / 'results/evaluation/class3-absent/exp1/cohort.json'
PANEL = ROOT / 'results/evaluation/class3-temporal/exp1/panel.json'
COCONUT = ROOT / 'data/coconut/coconut_csv-10-2026.csv'
NP67 = Path('/home/dean/mass-spec-c3x-np67/build/c3x_np67/np67')

MASS_LO, MASS_HI = 157.0, 1159.0
BINS = [(157.0, 300.0), (300.0, 500.0), (500.0, 800.0), (800.0, 1159.0000001)]
BIN_NAMES = ['157-300', '300-500', '500-800', '800-1159']
POPS = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7']
POP_NAMES = {
    'P1': 'test-like (tier-1 np+tb, minus final slice)',
    'P2': 'COCONUT 2.0',
    'P3': 'pool tier A',
    'P4': 'whole pool (sample)',
    'P5': 'absent cohort (dev)',
    'P6': 'temporal panel (dev)',
    'P7': 'NP67 generated (sample)',
}


def bin_index(mass):
    """-1 outside [157, 1159]; 0..3 for the four mass bins (lower edge inclusive; the last bin includes 1159)."""
    mass = np.asarray(mass, float)
    out = np.full(mass.shape, -1, dtype=np.int8)
    for i, (lo, hi) in enumerate(BINS):
        out[(mass >= lo) & (mass < hi)] = i
    return out


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ final-slice exclusion

def load_exclusion():
    """(set of final-slice molecule_ids, set of keys to drop from every other population).

    The key set is the tier-1 final slice's molecule_key values plus its inchikey14 values (the pool's PubChem rows are
    keyed by InChIKey first block, the benchmark's rows by the metric key, so a row is dropped when either matches)."""
    import pandas as pd
    final_ids = {l.strip() for l in open(FINAL_SLICE) if l.strip() and not l.startswith('#')}
    t = pd.read_parquet(TIER1, columns=['molecule_id', 'molecule_key', 'inchikey14'])
    sub = t[t['molecule_id'].isin(final_ids)]
    assert len(sub) == len(final_ids), (len(sub), len(final_ids))
    keys = set(sub['molecule_key']) | set(sub['inchikey14'])
    keys.discard(None)
    return final_ids, keys


# ---------------------------------------------------------------------------------------------------------- the metric

_TE = None


def metric_key(smiles):
    """benchmark/scorer.py key_and_composition's key: stereo removed, RDKit canonical tautomer, InChIKey first block; None
    if RDKit cannot parse the SMILES or InChI cannot take it (the same logic, reimplemented here to avoid importing the
    repository's benchmark package in hundreds of workers; checked equal on 3,000 molecules below in tests)."""
    global _TE
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    if _TE is None:
        _TE = rdMolStandardize.TautomerEnumerator()
    try:
        key = Chem.MolToInchiKey(_TE.Canonicalize(mol))[:14] or None
    except Exception:  # noqa: BLE001
        try:
            key = Chem.MolToInchiKey(mol)[:14] or None
        except Exception:  # noqa: BLE001
            key = None
    return key


def metric_keys_chunk(smiles_list):
    return [metric_key(s) for s in smiles_list]


# ------------------------------------------------------------------------------------------------- the feature vector

COUNT_ELEMENTS = ['C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I', 'B', 'Si', 'Se', 'As']
METALS = set('''Li Be Na Mg Al K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Cs Ba La Ce Pr
Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr
Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv'''.split())
# 'other' = an element that is neither in COUNT_ELEMENTS nor a metal (Ge, Sb, Te, noble gases, dummy atoms ...)

# SMARTS counted per molecule (unique matches).  Keep the names stable: tables read them by name.
PATTERNS = {
    # the hetero-hetero bonds the brief asks for
    'OO': '[#8]-[#8]',
    'NN_any': '[#7]~[#7]',
    'NN_arom': '[#7]:[#7]',
    'NN_nonarom': '[#7]-,=,#[#7]',
    'NO_any': '[#7]~[#8]',
    'NO_arom': '[#7]:[#8]',
    'NO_nonarom': '[#7]-,=,#[#8]',
    'nitro': '[$([#7+](=[#8])[#8-]),$([#7](=[#8])=[#8])]',
    'Noxide_nonnitro': '[#7+;!$([#7+](=[#8]))]-[#8-]',
    'NO_neutral_single': '[#7;+0]-[#8;+0]',
    'SS': '[#16]-[#16]',
    'NplusOminus': '[#7+]-[#8-]',
    # sulfur and phosphorus groups
    'sulfoxide': '[#16;X3](=O)',
    'sulfone': '[#16;X4](=O)(=O)([#6])[#6]',
    'sulfonamide': '[#16;X4](=O)(=O)[#7]',
    'sulfate_ester': '[#8;X2][#16;X4](=O)(=O)[#8]',
    'sulfonic_acid': '[#16;X4](=O)(=O)[OX2H,OX1-]',
    'thiol': '[#16;X2;H1]',
    'thioketone': '[#6;X3]=[#16;X1]',
    'thioamide': '[#7][#6;X3](=[#16;X1])',
    'phosphate': '[#15;X4](=O)([#8])([#8])[#8]',
    'phosphonate': '[#15;X4](=O)([#6])([#8])[#8]',
    'phosphine': '[#15;X3;!$([#15]=*)]',
    'P_N': '[#15]-[#7]',
    # reactive or synthesis-flavoured groups
    'acyl_halide': '[CX3](=[OX1])[F,Cl,Br,I]',
    'sulfonyl_halide': '[SX4](=O)(=O)[F,Cl,Br,I]',
    'halogen_on_NOS': '[#7,#8,#16]-[F,Cl,Br,I]',
    'azide': '[#7;X2]=[#7+]=[#7-]',
    'diazo': '[#6;X3]=[#7+]=[#7-]',
    'azo': '[#6][#7;X2;+0]=[#7;X2;+0][#6]',
    'hydrazine_NN_single': '[#7;X3;+0]-[#7;X3;+0]',
    'isocyanate': '[#7;X2]=[#6;X2]=[#8]',
    'isothiocyanate': '[#7;X2]=[#6;X2]=[#16]',
    'carbodiimide': '[#7;X2]=[#6;X2]=[#7;X2]',
    'ketene': '[#6;X3]=[#6;X2]=[#8]',
    'allene': '[#6]=[#6;X2]=[#6]',
    'nitrile': '[#6;X2]#[#7;X1]',
    'isonitrile': '[#6-]#[#7+]',
    'nitroso': '[#7;X2;+0]=[#8;X1]',
    'vinyl_halide': '[#6;X3]=[#6;X3][F,Cl,Br,I]',
    'gem_dihalide': '[#6;X4]([F,Cl,Br,I])[F,Cl,Br,I]',
    'CF3': '[#6;X4](F)(F)F',
    'aryl_F': 'c[F]',
    'alkyl_F': '[#6;X4][F]',
    'aryl_Cl': 'c[Cl]',
    'alkyl_Cl': '[#6;X4][Cl]',
    'aryl_Br': 'c[Br]',
    'alkyl_Br': '[#6;X4][Br]',
    'aryl_I': 'c[I]',
    'aminal': '[#7;X3;+0;!$(N=*)][#6;X4][#7;X3;+0;!$(N=*)]',
    'hemiaminal': '[#7;X3;+0][#6;X4][OX2H]',
    'orthoester': '[#6;X4]([OX2])([OX2])[OX2]',
    'dithioacetal': '[#6;X4]([SX2])[SX2]',
    'thioaminal': '[#6;X4]([#7;X3])[SX2]',
    'beta_lactam': '[#7;r4]1[#6;r4][#6;r4][#6;r4]1=O',
    'quat_ammonium': '[#7;X4+]',
    'sulfonium': '[#16;X3+]',
    'phosphonium': '[#15;X4+]',
    # small and strained rings
    'epoxide': '[#8;X2;r3]',
    'aziridine': '[#7;r3]',
    'thiirane': '[#16;r3]',
    'cyclopropene': '[#6;r3]=[#6;r3]',
    'cyclobutene': '[#6;r4]=[#6;r4]',
    'oxetane': '[#8;X2;r4]',
    'azetidine': '[#7;X3;r4]',
    # sugar rings: the ring O (R1), the anomeric ring C with an exocyclic O or N, then ring carbons with exocyclic O or N at positions
    # 3 and 4 (pyranose) or 3 (furanose); any further substituents are allowed, so 2- and 6-deoxy sugars and amino sugars match.
    'pyranose': '[OX2;R1]1[CX4;R1]([OX2,NX3])[CX4;R1][CX4;R1]([OX2,NX3])[CX4;R1]([OX2,NX3])[CX4;R1]1',
    'furanose': '[OX2;R1]1[CX4;R1]([OX2,NX3])[CX4;R1][CX4;R1]([OX2,NX3])[CX4;R1]1',
    # glycosidic: as above with the anomeric substituent an ether-type O (no H) or an N
    'pyranose_glycosidic': '[OX2;R1]1[CX4;R1]([$([OX2;H0]),$([NX3])])[CX4;R1][CX4;R1]([OX2,NX3])[CX4;R1]([OX2,NX3])[CX4;R1]1',
    'furanose_glycosidic': '[OX2;R1]1[CX4;R1]([$([OX2;H0]),$([NX3])])[CX4;R1][CX4;R1]([OX2,NX3])[CX4;R1]1',
}

NUMERIC = (['mass'] + COUNT_ELEMENTS +
           ['n_metal', 'n_other', 'netq', 'n_pos', 'n_neg', 'n_rad', 'n_iso', 'n_frags', 'heavy',
            'n_rings', 'largest_ring', 'n_r3', 'n_r4', 'n_macro', 'n_arom_rings', 'fsp3', 'np', 'sa'] +
           ['pat_' + k for k in PATTERNS])
FEATURE_INDEX = {n: i for i, n in enumerate(NUMERIC)}

_W = {}


def _worker_init():
    from rdkit import Chem, RDLogger, RDConfig
    RDLogger.DisableLog('rdApp.*')
    import contextlib, io
    for sub in ('NP_Score', 'SA_Score'):
        d = os.path.join(RDConfig.RDContribDir, sub)
        if d not in sys.path:
            sys.path.append(d)
    import npscorer, sascorer  # RDKit Contrib modules, the same two predict/scorers/poolprior.py uses
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        model = npscorer.readNPModel()
    _W['np'] = (npscorer, model)
    _W['sa'] = sascorer
    _W['pats'] = {k: Chem.MolFromSmarts(v) for k, v in PATTERNS.items()}
    bad = [k for k, v in _W['pats'].items() if v is None]
    assert not bad, bad


def formula_string(counts):
    """Hill-ordered formula string from a Counter of element symbols (H counted, charge ignored)."""
    keys = sorted(k for k in counts if counts[k] > 0)
    if 'C' in counts and counts['C'] > 0:
        order = ['C'] + (['H'] if counts.get('H', 0) > 0 else []) + [k for k in keys if k not in ('C', 'H')]
    else:
        order = keys
    return ''.join(f"{k}{counts[k] if counts[k] != 1 else ''}" for k in order)


def mol_formula(mol):
    """Hill formula string of a parsed RDKit mol: H counts include implicit and explicit H; isotopes are counted under their element; charge is ignored."""
    counts = Counter()
    hs = 0
    for a in mol.GetAtoms():
        sym = a.GetSymbol()
        counts[sym] += 1
        if sym != 'H':
            hs += a.GetTotalNumHs()
    counts['H'] += hs
    return formula_string(counts)


def featurize_batch(smiles_list):
    """(n x len(NUMERIC) float64 array, list of Hill formula strings); NaN row and None formula when RDKit cannot parse."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors as D
    if not _W:
        _worker_init()
    n = len(smiles_list)
    X = np.full((n, len(NUMERIC)), np.nan)
    formulas = [None] * n
    pats = _W['pats']
    npscorer, model = _W['np']
    sascorer = _W['sa']
    fi = FEATURE_INDEX
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        counts = Counter()
        n_metal = n_other = n_iso = hs = n_pos = n_neg = 0
        for a in mol.GetAtoms():
            sym = a.GetSymbol()
            counts[sym] += 1
            if sym != 'H':
                hs += a.GetTotalNumHs()
            if sym in METALS:
                n_metal += 1
            elif sym not in COUNT_ELEMENTS:
                n_other += 1
            if a.GetIsotope() != 0:
                n_iso += 1
            q = a.GetFormalCharge()
            if q > 0:
                n_pos += 1
            elif q < 0:
                n_neg += 1
        counts['H'] += hs
        formulas[i] = formula_string(counts)
        row = X[i]
        row[fi['mass']] = D.CalcExactMolWt(mol)
        for el in COUNT_ELEMENTS:
            row[fi[el]] = counts.get(el, 0)
        row[fi['n_metal']], row[fi['n_other']], row[fi['n_iso']] = n_metal, n_other, n_iso
        row[fi['netq']] = sum(a.GetFormalCharge() for a in mol.GetAtoms())
        row[fi['n_pos']], row[fi['n_neg']] = n_pos, n_neg
        row[fi['n_rad']] = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
        row[fi['n_frags']] = len(Chem.GetMolFrags(mol))
        row[fi['heavy']] = mol.GetNumHeavyAtoms()
        sizes = [len(r) for r in mol.GetRingInfo().AtomRings()]
        row[fi['n_rings']] = len(sizes)
        row[fi['largest_ring']] = max(sizes, default=0)
        row[fi['n_r3']] = sum(s == 3 for s in sizes)
        row[fi['n_r4']] = sum(s == 4 for s in sizes)
        row[fi['n_macro']] = sum(s >= 12 for s in sizes)
        row[fi['n_arom_rings']] = D.CalcNumAromaticRings(mol)
        row[fi['fsp3']] = D.CalcFractionCSP3(mol) if counts.get('C', 0) > 0 else np.nan
        try:
            row[fi['np']] = float(npscorer.scoreMol(mol, model))
        except Exception:  # noqa: BLE001
            row[fi['np']] = np.nan
        try:
            row[fi['sa']] = float(sascorer.calculateScore(mol))
        except Exception:  # noqa: BLE001
            row[fi['sa']] = np.nan
        for name, pat in pats.items():
            row[fi['pat_' + name]] = len(mol.GetSubstructMatches(pat, uniquify=True, maxMatches=1000))
    return X, formulas
