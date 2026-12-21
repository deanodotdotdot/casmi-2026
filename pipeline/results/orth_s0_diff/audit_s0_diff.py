"""S0-2: matched measured close-isomer contrast and anchor-free slate audit (gates Track A `F2-DiffCross-Measured`).

Zero compute units, CPU only, zero rank metrics. Four stages, each writes its section of `s0_diff_report.json`:

  pairs     clean non-`enveda-180` matched measured close-isomer pair pool from unbanned `clean/combined.parquet`,
            tautomer flags, deterministic edit types, split-before-sampling (pair-graph components + Murcko scaffolds).
  snr       ground-truth physical signal-to-noise: close-isomer spectral divergence against same-molecule replicates,
            and whether differential peaks localize on WL diff-atom fragments (against swapped-isomer nulls).
  slates    `formula_hard_negatives_tanimoto_v2_csr.npz` density by K, three slate samplers (answer-centred,
            answer-first random pivot, pivot-first exchangeable), spectrum-blind centrality AUC, WL diff-atom speed,
            WL diff atoms against exact MCS edit atoms, stereo invariance.
  exposure  dev04 S_sel (folds 0-4, component-hash 70%, 8 inspected Enveda molecules excluded): overlap of shortlist
            rivals with the W13 pack (train / hard-negative-only / unseen) and score shift of shipped channels.

Run (from the worktree root):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 \
      .venv/bin/python -I pipeline/results/orth_s0_diff/audit_s0_diff.py --stage all

Every data file is opened through `Guard`, which refuses any path naming CASMI, `sealed_1_3` or a frozen evaluation
output, and records path, size and SHA-256 of what was opened. A `sys.addaudithook` hook records (and refuses) every
Python-level `open` of a locked path as a second line of defence.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.paths import INPUTS, OUT  # noqa: E402

RESULT_DIR = ROOT / "pipeline" / "results" / "orth_s0_diff"
WORK = OUT / "orth_s0_diff"
REPORT = RESULT_DIR / "s0_diff_report.json"
N_PROC = 4
SEED = 20261207

DEV_DATASETS = {
    "enveda_natural_products": "3a087f5cd97bb869",
    "timsbench_plant_standards": "8b1bbda511116c24",
    "public_natural_products": "f242d50756e10c63",
    "gnps_timstof_stress": "39e5eb4ccb6b1cca",
}
DEV_FOLDS = ["0", "1", "2", "3", "4"]
INSPECTED = {
    "ev-083fcd23cc8c93a5", "ev-310ea49e40a7b5f5", "ev-5ecad5c0ef007346", "ev-680e20d354e0c5c1",
    "ev-79a6d17846ae643c", "ev-3cc18bc9deb71d44", "ev-2380823eb4c738cc", "ev-36e3ca9f1118757a",
}
LOCKED_TOKENS = ("casmi", "sealed_1_3", "final_slice_t1_outcome")
MZ_TOL = 0.010  # 10 mDa
H_MASS = 1.00782503207
E_MASS = 0.00054857990946
TANI_MIN = 0.50


def is_s_sel(cid: str) -> bool:
    """The swarm's exact 70/30 selection rule on the raw global component_id (g_ prefix kept, no dataset prefix)."""
    h = hashlib.sha256(f"orth_split_v1|{cid}".encode("utf-8")).digest()[:8]
    return (int.from_bytes(h, "big") / float(1 << 64)) < 0.70


# --------------------------------------------------------------------------------------------------- opened-path audit

def _is_locked(path: str) -> bool:
    p = str(path).lower()
    return any(t in p for t in LOCKED_TOKENS)


_AUDIT_OPENS: set[str] = set()


def _audit_hook(event: str, args) -> None:
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.fsdecode(args[0]) if not isinstance(args[0], str) else args[0]
        if _is_locked(p):
            raise PermissionError(f"locked path refused by audit hook: {p}")
        if "/build/" in p or "/legacy-pipeline/" in p:
            _AUDIT_OPENS.add(os.path.abspath(p))


sys.addaudithook(_audit_hook)


class Guard:
    """Instrumented reader: refuses locked paths, records every data file opened with size and SHA-256."""

    def __init__(self) -> None:
        self.opened: dict[str, dict] = {}

    def check(self, path: Path) -> Path:
        path = Path(path)
        if _is_locked(str(path)):
            raise PermissionError(f"locked path refused: {path}")
        rp = str(path.resolve())
        if rp not in self.opened:
            self.opened[rp] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        return path

    def parquet(self, path: Path, **kw) -> pd.DataFrame:
        self.check(path)
        with open(path, "rb") as fh:
            return pq.read_table(fh, **kw).to_pandas()

    def parquet_file(self, path: Path) -> pq.ParquetFile:
        self.check(path)
        return pq.ParquetFile(open(path, "rb"))

    def npz(self, path: Path) -> dict:
        self.check(path)
        with open(path, "rb") as fh:
            z = np.load(fh, allow_pickle=False)
            return {k: z[k] for k in z.files}

    def npy_mmap(self, path: Path) -> np.ndarray:
        self.check(path)
        return np.load(path, mmap_mode="r", allow_pickle=False)

    def manifest(self) -> dict:
        locked = [p for p in set(self.opened) | _AUDIT_OPENS if _is_locked(p)]
        return {
            "guarded_reads": dict(sorted(self.opened.items())),
            "python_open_audit_paths": sorted(_AUDIT_OPENS),
            "n_locked_paths_opened": len(locked),
            "locked_tokens": list(LOCKED_TOKENS),
            "note": "pyarrow/numpy reads go through Guard with Python file handles; the audit hook records every "
                    "Python-level open under build/ or legacy-pipeline/ and raises on locked paths.",
        }


_SHA_CACHE: dict[str, str] = {}


def sha256_file(path: Path) -> str:
    rp = str(Path(path).resolve())
    if rp in _SHA_CACHE:
        return _SHA_CACHE[rp]
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    _SHA_CACHE[rp] = h.hexdigest()
    return _SHA_CACHE[rp]


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_report() -> dict:
    return json.loads(REPORT.read_text()) if REPORT.exists() else {}


def save_report(rep: dict) -> None:
    REPORT.write_text(json.dumps(rep, indent=1, sort_keys=False, default=_json_default) + "\n")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(type(o))


def rnd(x, n=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return None
    return round(float(x), n)


# --------------------------------------------------------------------------------------------------- chemistry helpers

def _rdkit():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    return Chem


def stereo_free_mol(smi: str):
    Chem = _rdkit()
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return m


def canon_sf(smi: str) -> str | None:
    Chem = _rdkit()
    m = stereo_free_mol(smi)
    return None if m is None else Chem.MolToSmiles(m, isomericSmiles=False)


def wl_hashes(mol, R: int = 3) -> list[list[int]]:
    """Stereo-free Weisfeiler-Lehman atom labels for radii 0..R (bond-order aware). Deterministic (int tuples only)."""
    n = mol.GetNumAtoms()
    lab = []
    for a in mol.GetAtoms():
        lab.append(hash((a.GetAtomicNum(), a.GetDegree(), a.GetTotalNumHs(), int(a.GetIsAromatic()),
                         int(a.IsInRing()), a.GetFormalCharge())))
    nbrs = [[] for _ in range(n)]
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = int(round(b.GetBondTypeAsDouble() * 2))
        nbrs[i].append((bt, j))
        nbrs[j].append((bt, i))
    out = [lab]
    for _ in range(R):
        prev = out[-1]
        out.append([hash((prev[i], tuple(sorted((bt, prev[j]) for bt, j in nbrs[i])))) for i in range(n)])
    return out


def wl_diff_atoms(ha: list[int], hb: list[int]) -> set[int]:
    """Atoms of A whose radius-r WL label occurs more often in A than in B (multiset difference, all copies marked)."""
    ca, cb = Counter(ha), Counter(hb)
    over = {h for h, c in ca.items() if c > cb.get(h, 0)}
    return {i for i, h in enumerate(ha) if h in over}


def morgan_fp(mol):
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return gen.GetFingerprint(mol)


def murcko(mol) -> str:
    from rdkit.Chem.Scaffolds import MurckoScaffold
    Chem = _rdkit()
    try:
        s = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(s, isomericSmiles=False)
    except Exception:
        return ""


def skeleton_key(mol) -> str:
    """Heavy-atom skeleton: element-labelled graph, all bonds single, no aromaticity, charges or hydrogens."""
    Chem = _rdkit()
    rw = Chem.RWMol(Chem.RemoveHs(mol))
    for a in rw.GetAtoms():
        a.SetIsAromatic(False)
        a.SetFormalCharge(0)
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(0)
    for b in rw.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
    try:
        return Chem.MolToSmiles(rw.GetMol(), isomericSmiles=False, canonical=True)
    except Exception:
        return ""


def hetero_h_signature(mol) -> tuple:
    """Per skeleton-equivalence class, the sorted H counts of heteroatoms (for the proton-shift valence check)."""
    Chem = _rdkit()
    rw = Chem.RWMol(Chem.RemoveHs(mol))
    hs = [a.GetTotalNumHs() for a in rw.GetAtoms()]
    for a in rw.GetAtoms():
        a.SetIsAromatic(False)
        a.SetFormalCharge(0)
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(0)
    for b in rw.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
    m2 = rw.GetMol()
    ranks = list(Chem.CanonicalRankAtoms(m2, breakTies=False))
    cls = defaultdict(list)
    for a, r in zip(rw.GetAtoms(), ranks):
        if a.GetAtomicNum() not in (6, 1):
            cls[r].append(hs[a.GetIdx()])
    return tuple(sorted((r, tuple(sorted(v))) for r, v in cls.items()))


_FG_SMARTS = {
    "hydroxyl": "[OX2H][#6]",
    "methoxy": "[OX2]([CH3])[#6]",
    "carbonyl": "[CX3]=[OX1]",
    "carboxyl": "C(=O)[OX2H1]",
    "ester": "[#6]C(=O)[OX2][#6]",
    "amine": "[NX3;!$(N-C=O)]",
    "amide": "C(=O)[NX3]",
    "c_methyl": "[CH3][#6]",
    "ether": "[OD2]([#6])[#6]",
    "halogen": "[F,Cl,Br,I]",
    "sulfur": "[#16]",
    "phosphorus": "[#15]",
}
_FG_PAT = None


def fg_counts(mol) -> tuple:
    global _FG_PAT
    Chem = _rdkit()
    if _FG_PAT is None:
        _FG_PAT = {k: Chem.MolFromSmarts(v) for k, v in _FG_SMARTS.items()}
    return tuple(len(mol.GetSubstructMatches(p)) for p in _FG_PAT.values())


def fg_atoms(mol, name: str) -> set[int]:
    Chem = _rdkit()
    pat = Chem.MolFromSmarts(_FG_SMARTS[name])
    return {i for m in mol.GetSubstructMatches(pat) for i in m}


def classify_edit(ma, mb, sa: str, sb: str, skel_eq: bool, scaf_a: str, scaf_b: str) -> str:
    """Deterministic edit type (no MCS, no timeouts)."""
    if skel_eq:
        return "bond_or_proton_shift"
    if scaf_a == "" and scaf_b == "":
        return "acyclic"
    if scaf_a != scaf_b:
        return "ring_scaffold_change"
    if fg_counts(ma) != fg_counts(mb):
        return "functional_group_interconversion"
    wa, wb = wl_hashes(ma, 2), wl_hashes(mb, 2)
    da = wl_diff_atoms(wa[2], wb[2])
    db = wl_diff_atoms(wb[2], wa[2])
    meo = (fg_atoms(ma, "methoxy") & da) or (fg_atoms(mb, "methoxy") & db)
    meth = (fg_atoms(ma, "c_methyl") & da) or (fg_atoms(mb, "c_methyl") & db)
    oh = (fg_atoms(ma, "hydroxyl") & da) or (fg_atoms(mb, "hydroxyl") & db)
    if meo or meth:
        return "methyl_methoxy_position"
    if oh:
        return "hydroxyl_position"
    return "other_position"


# ------------------------------------------------------------------------------------------------- per-molecule worker

def _mol_worker(chunk: list[tuple[str, str]]) -> list[dict]:
    Chem = _rdkit()
    out = []
    for ik, smi in chunk:
        m = stereo_free_mol(smi)
        if m is None:
            out.append({"ik14": ik, "ok": False})
            continue
        fp = morgan_fp(m)
        out.append({
            "ik14": ik, "ok": True,
            "smiles_sf": Chem.MolToSmiles(m, isomericSmiles=False),
            "murcko": murcko(m),
            "n_heavy": m.GetNumHeavyAtoms(),
            "fp": fp.ToBase64(),
        })
    return out


def _taut_worker(chunk: list[tuple[str, str]]) -> list[dict]:
    """Canonical tautomer (TautomerEnumerator maxTautomers=1000), skeleton key, heteroatom-H signature, FG counts."""
    Chem = _rdkit()
    from rdkit.Chem.MolStandardize import rdMolStandardize
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(1000)
    out = []
    for ik, smi in chunk:
        m = stereo_free_mol(smi)
        t0 = time.perf_counter()
        try:
            ct = Chem.MolToSmiles(te.Canonicalize(m), isomericSmiles=False)
        except Exception:
            ct = ""
        out.append({"ik14": ik, "taut_canon": ct, "taut_sec": time.perf_counter() - t0,
                    "skeleton": skeleton_key(m), "hetero_h": repr(hetero_h_signature(m))})
    return out


def _chunks(seq, n):
    return [seq[i:i + n] for i in range(0, len(seq), n)]


def pmap(fn, items, chunk=500):
    res = []
    with ProcessPoolExecutor(max_workers=N_PROC) as ex:
        for r in ex.map(fn, _chunks(items, chunk)):
            res.extend(r)
    return res


# ------------------------------------------------------------------------------------------------------- ban list

def build_ban(G: Guard) -> tuple[set[str], dict]:
    """15,330-key ban: frozen excludes + final_slice_t1 (via identity.load_protected) + dev04 answer keys read
    for exclusion only (metric_key, plain_ik14 columns of the 4 allowlisted answers.parquet; no spectra, no outcomes).
    collect_banned_keys(include_dev04=True) is NOT called: it loads the unfiltered dev04 cube."""
    from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
    from pipeline.evaluation import identity as ID
    frozen = ROOT / "legacy-pipeline/benchmark/frozen"
    for f in ("final_slice_t1.txt", "tier1.json", "alias_keys_t1.json", "exclude_keys.txt", "exclude_alias_keys.txt"):
        G.check(frozen / f)
    banned, st = collect_banned_keys(ROOT, include_dev04=False)
    prot = ID.load_protected(frozen)
    assert set(prot["keys"]) <= banned
    metric, plain = set(), set()
    for ds, h in DEV_DATASETS.items():
        a = G.parquet(INPUTS / "evaluation" / ds / h / "answers.parquet", columns=["metric_key", "plain_ik14"])
        metric |= set(a["metric_key"].dropna().astype(str))
        plain |= set(a["plain_ik14"].dropna().astype(str))
    canonical = banned | metric
    full = canonical | plain
    st = dict(st, dev04_metric_keys=len(metric), canonical_total=len(canonical),
              plain_ik14_extra=len(full - canonical), applied_total=len(full),
              protected_keys=prot["n_keys"])
    assert len(canonical) == 15330, len(canonical)
    return full, st


# ======================================================================================================== stage: pairs

META_COLS = ["ingest_lib", "normalized_smiles", "inchikey14", "molecule_key", "molecular_formula", "ionization_mode",
             "instrument_type", "instrument_class", "adduct", "precursor_mz", "num_peaks", "collision_energy_ev",
             "collision_energy_orig", "observation_key", "source_id"]


def load_meta(G: Guard, banned: set[str]) -> tuple[pd.DataFrame, dict]:
    df = G.parquet(INPUTS / "clean/combined.parquet", columns=META_COLS)
    df["row"] = np.arange(len(df), dtype=np.int64)
    n0 = len(df)
    bmask = df["inchikey14"].isin(banned) | df["molecule_key"].isin(banned)
    df = df[~bmask]
    assert not df["inchikey14"].isin(banned).any() and not df["molecule_key"].isin(banned).any()
    n_unb = len(df)
    df = df[(df["ingest_lib"] != "enveda-180") & (df["num_peaks"] > 0) & df["normalized_smiles"].notna()
            & df["molecular_formula"].notna() & df["inchikey14"].notna()]
    ce = df["collision_energy_ev"].map(lambda v: tuple(np.round(np.asarray(v, float), 1)) if v is not None and len(v) else ())
    df = df.assign(ce_sig=ce.map(lambda t: ",".join(f"{x:g}" for x in t)),
                   ce_kind=ce.map(lambda t: "missing" if len(t) == 0 else ("single" if len(t) == 1 else "stepped")),
                   ce_mean=ce.map(lambda t: float(np.mean(t)) if len(t) else np.nan))
    df = df.drop(columns=["collision_energy_ev"])
    st = {"combined_rows": n0, "rows_banned_removed": int(bmask.sum()), "rows_unbanned": n_unb,
          "rows_non_e180_with_peaks": len(df), "unique_ik14_non_e180": int(df["inchikey14"].nunique()),
          "post_filter_ban_overlap": 0}
    return df.reset_index(drop=True), st


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def stage_pairs(G: Guard, rep: dict) -> None:
    from rdkit import DataStructs
    banned, ban_st = build_ban(G)
    log("ban", ban_st)
    meta, mst = load_meta(G, banned)
    log("meta", mst)
    gcols = ["molecular_formula", "adduct", "instrument_class", "ingest_lib"]
    mols_per_group = meta.groupby(gcols)["inchikey14"].nunique()
    multi = mols_per_group[mols_per_group >= 2].reset_index()[gcols]
    sub = meta.merge(multi, on=gcols)
    log("rows in multi-molecule groups", len(sub), "groups", len(multi))
    ik_smi = sub.drop_duplicates("inchikey14")[["inchikey14", "normalized_smiles"]]
    items = list(zip(ik_smi["inchikey14"], ik_smi["normalized_smiles"]))
    log("featurizing molecules", len(items))
    mrec = pd.DataFrame(pmap(_mol_worker, items, 1000))
    n_bad = int((~mrec["ok"]).sum())
    mrec = mrec[mrec["ok"]].drop(columns=["ok"]).set_index("ik14")
    fps = {ik: DataStructs.CreateFromBitString("") for ik in []}
    from rdkit.DataStructs import ExplicitBitVect
    for ik, b64 in mrec["fp"].items():
        v = ExplicitBitVect(2048)
        v.FromBase64(b64)
        fps[ik] = v
    # all same-group measured pairs
    rows = []
    n_same_group_pairs = 0
    gmols = sub.groupby(gcols)["inchikey14"].agg(lambda s: sorted(set(s) & set(fps)))
    for gkey, iks in gmols.items():
        if len(iks) < 2:
            continue
        n_same_group_pairs += len(iks) * (len(iks) - 1) // 2
        for i in range(len(iks) - 1):
            sims = DataStructs.BulkTanimotoSimilarity(fps[iks[i]], [fps[k] for k in iks[i + 1:]])
            for j, s in enumerate(sims):
                if s >= TANI_MIN:
                    rows.append((*gkey, iks[i], iks[i + 1 + j], float(s)))
    pairs = pd.DataFrame(rows, columns=gcols + ["ik_a", "ik_b", "tanimoto"])
    log("close pairs (group level)", len(pairs))
    pairs["sf_a"] = pairs["ik_a"].map(mrec["smiles_sf"])
    pairs["sf_b"] = pairs["ik_b"].map(mrec["smiles_sf"])
    ident = pairs["sf_a"] == pairs["sf_b"]
    # tautomer / skeleton features for molecules in close pairs
    pm = sorted(set(pairs["ik_a"]) | set(pairs["ik_b"]))
    log("tautomer canonicalization on", len(pm))
    t0 = time.time()
    trec = pd.DataFrame(pmap(_taut_worker, [(k, mrec.at[k, "smiles_sf"]) for k in pm], 200)).set_index("ik14")
    taut_wall = time.time() - t0
    for side in ("a", "b"):
        pairs[f"taut_{side}"] = pairs[f"ik_{side}"].map(trec["taut_canon"])
        pairs[f"skel_{side}"] = pairs[f"ik_{side}"].map(trec["skeleton"])
        pairs[f"hh_{side}"] = pairs[f"ik_{side}"].map(trec["hetero_h"])
    pairs["identical_stereofree"] = ident
    pairs["taut_strict"] = (pairs["taut_a"] == pairs["taut_b"]) & (pairs["taut_a"] != "")
    pairs["skeleton_equal"] = (pairs["skel_a"] == pairs["skel_b"]) & (pairs["skel_a"] != "")
    pairs["taut_probable"] = pairs["skeleton_equal"] & (pairs["hh_a"] != pairs["hh_b"])
    pairs["tautomer_flag"] = pairs["taut_strict"] | pairs["taut_probable"] | pairs["identical_stereofree"]
    # edit types on unique molecule pairs
    up = pairs.drop_duplicates(["ik_a", "ik_b"])[["ik_a", "ik_b", "sf_a", "sf_b", "skeleton_equal"]]
    log("classifying edits on unique pairs", len(up))
    et = pmap(_edit_worker, [(r.ik_a, r.ik_b, r.sf_a, r.sf_b, bool(r.skeleton_equal),
                              mrec.at[r.ik_a, "murcko"], mrec.at[r.ik_b, "murcko"]) for r in up.itertuples()], 500)
    etd = {(a, b): e for a, b, e in et}
    pairs["edit_type"] = [etd[(a, b)] for a, b in zip(pairs["ik_a"], pairs["ik_b"])]
    pairs["polarity"] = pairs["adduct"].str[-1].map({"+": "pos", "-": "neg"}).fillna("other")
    pairs["is_cho"] = pairs["molecular_formula"].str.fullmatch(r"(C\d*|H\d*|O\d*)+")
    clean = pairs[~pairs["tautomer_flag"]].copy()
    log("clean pairs", len(clean))

    # -------- split-before-sampling: union(pair-graph components, Murcko scaffolds) -> clusters -> hash split
    cm = sorted(set(clean["ik_a"]) | set(clean["ik_b"]))
    idx = {k: i for i, k in enumerate(cm)}
    uf_comp = UF(len(cm))
    for a, b in zip(clean["ik_a"], clean["ik_b"]):
        uf_comp.union(idx[a], idx[b])
    comp = np.array([uf_comp.find(i) for i in range(len(cm))])
    uf = UF(len(cm))
    for a, b in zip(clean["ik_a"], clean["ik_b"]):
        uf.union(idx[a], idx[b])
    scaf_first = {}
    for k in cm:
        s = mrec.at[k, "murcko"]
        if not s:
            continue  # acyclic: scaffold group is the molecule itself
        if s in scaf_first:
            uf.union(idx[k], scaf_first[s])
        else:
            scaf_first[s] = idx[k]
    clus = np.array([uf.find(i) for i in range(len(cm))])
    csize = Counter(clus)
    largest = max(csize.values())
    split_mode = "cluster_hash"
    if largest > 0.20 * len(cm):
        split_mode = "scaffold_hash_drop_cross"
    mol_split = {}
    if split_mode == "cluster_hash":
        for k in cm:
            c = cm[clus[idx[k]]]
            mol_split[k] = "val" if _h01(f"s0diff_split|{c}") < 0.15 else "train"
    else:
        # assign each scaffold (acyclic: the molecule) by hash; component stays whole by union with scaffolds
        # inside the cluster is impossible, so cross-split pairs are dropped after the split is fixed.
        for k in cm:
            s = mrec.at[k, "murcko"] or f"acyclic|{k}"
            mol_split[k] = "val" if _h01(f"s0diff_split|{s}") < 0.15 else "train"
    clean["split_a"] = clean["ik_a"].map(mol_split)
    clean["split_b"] = clean["ik_b"].map(mol_split)
    cross = clean["split_a"] != clean["split_b"]
    n_cross = int(cross.sum())
    clean = clean[~cross].copy()
    clean["split"] = clean["split_a"]
    # recompute components on the kept graph and verify disjointness
    cm2 = sorted(set(clean["ik_a"]) | set(clean["ik_b"]))
    idx2 = {k: i for i, k in enumerate(cm2)}
    uf2 = UF(len(cm2))
    for a, b in zip(clean["ik_a"], clean["ik_b"]):
        uf2.union(idx2[a], idx2[b])
    comp_of = {k: cm2[uf2.find(idx2[k])] for k in cm2}
    clean["component"] = clean["ik_a"].map(comp_of)
    tr = clean[clean["split"] == "train"]
    va = clean[clean["split"] == "val"]
    mtr, mva = set(tr["ik_a"]) | set(tr["ik_b"]), set(va["ik_a"]) | set(va["ik_b"])
    ctr, cva = set(tr["component"]), set(va["component"])
    s_tr = {mrec.at[k, "murcko"] for k in mtr} - {""}
    s_va = {mrec.at[k, "murcko"] for k in mva} - {""}
    split_assert = {"molecule_overlap": len(mtr & mva), "component_overlap": len(ctr & cva),
                    "scaffold_overlap": len(s_tr & s_va)}
    assert split_assert == {"molecule_overlap": 0, "component_overlap": 0, "scaffold_overlap": 0}, split_assert

    # -------- write manifest
    WORK.mkdir(parents=True, exist_ok=True)
    keep = gcols + ["polarity", "ik_a", "ik_b", "sf_a", "sf_b", "tanimoto", "edit_type", "is_cho", "skeleton_equal",
                    "split", "component"]
    clean = clean.sort_values(["split", "molecular_formula", "adduct", "ingest_lib", "ik_a", "ik_b"])
    clean[keep].to_parquet(WORK / "close_isomer_pairs.parquet", index=False)
    flagged = pairs[pairs["tautomer_flag"]][gcols + ["ik_a", "ik_b", "sf_a", "sf_b", "tanimoto", "taut_strict",
                                                     "taut_probable", "identical_stereofree", "edit_type"]]
    flagged.to_parquet(WORK / "tautomer_flagged_pairs.parquet", index=False)
    molt = mrec.loc[sorted(set(clean["ik_a"]) | set(clean["ik_b"])), ["smiles_sf", "murcko", "n_heavy"]]
    molt = molt.assign(split=[mol_split[k] for k in molt.index]).reset_index().rename(columns={"index": "ik14"})
    molt.to_parquet(WORK / "close_isomer_molecules.parquet", index=False)
    # spectra rows of pair molecules inside their groups (for the SNR stage)
    keys = pd.concat([clean[gcols + ["ik_a"]].rename(columns={"ik_a": "inchikey14"}),
                      clean[gcols + ["ik_b"]].rename(columns={"ik_b": "inchikey14"})]).drop_duplicates()
    srows = meta.merge(keys, on=gcols + ["inchikey14"])[gcols + ["inchikey14", "row", "observation_key", "source_id",
                                                                 "precursor_mz", "num_peaks", "ce_sig", "ce_kind",
                                                                 "ce_mean", "instrument_type"]]
    srows.to_parquet(WORK / "pair_spectrum_rows.parquet", index=False)

    def dist(df, col, unique=False):
        return {str(k): int(v) for k, v in df[col].value_counts().items()}

    uniq_clean = clean.drop_duplicates(["ik_a", "ik_b"])
    files = {}
    for f in ("close_isomer_pairs.parquet", "tautomer_flagged_pairs.parquet", "close_isomer_molecules.parquet",
              "pair_spectrum_rows.parquet"):
        p = WORK / f
        files[f"build/orth_s0_diff/{f}"] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    n_pairs_all = len(pairs)
    rep["pairs"] = {
        "definition": "non-enveda-180, unbanned, both molecules measured in the same (molecular_formula, adduct, "
                      "instrument_class, ingest_lib) group; Morgan r=2 2048-bit Tanimoto >= 0.50 on stereo-stripped "
                      "canonical molecules; group-level pairs (a molecule pair measured in two groups counts twice)",
        "ban": ban_st,
        "rows": mst,
        "n_molecules_featurized": len(items), "n_unparseable": n_bad,
        "same_group_measured_pairs_all_tanimoto": n_same_group_pairs,
        "groups_with_ge2_molecules": int(len(multi)),
        "close_pairs_before_tautomer_filter": n_pairs_all,
        "tautomer_audit": {
            "identical_stereofree_smiles": int(pairs["identical_stereofree"].sum()),
            "strict_canonical_tautomer_equal": int(pairs["taut_strict"].sum()),
            "probable_proton_shift_skeleton_and_heteroatom_H": int(pairs["taut_probable"].sum()),
            "skeleton_equal_any": int(pairs["skeleton_equal"].sum()),
            "flagged_total": int(pairs["tautomer_flag"].sum()),
            "tautomer_artifact_share": rnd(pairs["tautomer_flag"].mean()),
            "tautomer_strict_share": rnd(pairs["taut_strict"].mean()),
            "canonicalize_wall_sec": rnd(taut_wall, 1),
            "canonicalize_max_sec_per_molecule": rnd(trec["taut_sec"].max(), 3),
            "rule": "flag = canonical tautomer equal (TautomerEnumerator maxTautomers=1000) OR (identical "
                    "heavy-atom skeleton AND heteroatom H counts differ: proton shift) OR identical stereo-free SMILES; "
                    "skeleton-equal pairs whose H moves only on carbon (double-bond position isomers) are kept",
        },
        "clean_pairs_before_split": int(len(pairs) - pairs["tautomer_flag"].sum()),
        "split": {
            "mode": split_mode,
            "rule": "clusters = union of pair-graph connected components and shared Murcko scaffolds; if the largest "
                    "cluster exceeds 20% of molecules, the split unit falls back to the Murcko scaffold (acyclic: the "
                    "molecule) and pairs crossing the split are dropped; val share 15% by sha256 hash",
            "largest_cluster_molecules": int(largest), "n_clusters": len(csize), "molecules": len(cm),
            "cross_split_pairs_dropped": n_cross,
            "overlap_asserts": split_assert,
            "train": {"pairs": len(tr), "unique_molecule_pairs": int(tr.drop_duplicates(["ik_a", "ik_b"]).shape[0]),
                      "molecules": len(mtr), "components": len(ctr), "scaffolds": len(s_tr)},
            "val": {"pairs": len(va), "unique_molecule_pairs": int(va.drop_duplicates(["ik_a", "ik_b"]).shape[0]),
                    "molecules": len(mva), "components": len(cva), "scaffolds": len(s_va)},
        },
        "clean": {
            "pairs": len(clean), "unique_molecule_pairs": len(uniq_clean),
            "unique_molecules": len(set(clean["ik_a"]) | set(clean["ik_b"])),
            "connected_components": int(clean["component"].nunique()),
            "tanimoto_median": rnd(clean["tanimoto"].median()),
            "by_polarity": dist(clean, "polarity"),
            "by_adduct": dist(clean, "adduct"),
            "by_instrument_class": dist(clean, "instrument_class"),
            "by_ingest_lib_top20": dict(list(dist(clean, "ingest_lib").items())[:20]),
            "cho_pairs": int(clean["is_cho"].sum()), "cho_share": rnd(clean["is_cho"].mean()),
            "by_edit_type": dist(clean, "edit_type"),
            "by_edit_type_unique_molecule_pairs": dist(uniq_clean, "edit_type"),
        },
        "files": files,
    }
    save_report(rep)


def _h01(s: str) -> float:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big") / float(1 << 64)


def _edit_worker(chunk):
    out = []
    for ika, ikb, sa, sb, skel_eq, sca, scb in chunk:
        ma, mb = stereo_free_mol(sa), stereo_free_mol(sb)
        out.append((ika, ikb, classify_edit(ma, mb, sa, sb, skel_eq, sca, scb)))
    return out


# ========================================================================================================== stage: snr

def load_spectra_rows(G: Guard, rows: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    want = np.unique(rows)
    pf = G.parquet_file(INPUTS / "clean/combined.parquet")
    out = {}
    start = 0
    for batch in pf.iter_batches(batch_size=200_000, columns=["ms2_mzs", "ms2_normalized_intensities"]):
        n = batch.num_rows
        lo, hi = np.searchsorted(want, [start, start + n])
        if hi > lo:
            loc = want[lo:hi] - start
            mz = batch.column(0).take(loc).to_pylist()
            it = batch.column(1).take(loc).to_pylist()
            for r, a, b in zip(want[lo:hi], mz, it):
                out[int(r)] = (np.asarray(a, float), np.asarray(b, float))
        start += n
    return out


def prep(spec, prec):
    mz, it = spec
    keep = (it > 0) & (mz < prec - MZ_TOL)
    mz, it = mz[keep], it[keep]
    o = np.argsort(mz)
    mz, it = mz[o], it[o]
    if len(it):
        it = it / it.max()
    return mz, it


def align(a, b):
    """Greedy one-to-one peak alignment within 10 mDa (highest intensity first). Returns union m/z, Ia, Ib."""
    mza, ia = a
    mzb, ib = b
    usedb = np.zeros(len(mzb), bool)
    pa = np.full(len(mza), -1)
    for i in np.argsort(-ia):
        if len(mzb) == 0:
            break
        lo, hi = np.searchsorted(mzb, [mza[i] - MZ_TOL, mza[i] + MZ_TOL])
        best, bd = -1, 1e9
        for j in range(lo, hi):
            if not usedb[j] and abs(mzb[j] - mza[i]) < bd:
                best, bd = j, abs(mzb[j] - mza[i])
        if best >= 0:
            usedb[best] = True
            pa[i] = best
    mz = list(mza) + [mzb[j] for j in range(len(mzb)) if not usedb[j]]
    Ia = list(ia) + [0.0] * int((~usedb).sum())
    Ib = [ib[pa[i]] if pa[i] >= 0 else 0.0 for i in range(len(mza))] + [ib[j] for j in range(len(mzb)) if not usedb[j]]
    return np.asarray(mz), np.asarray(Ia), np.asarray(Ib)


def _entropy(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def _weight(p):
    s = _entropy(p)
    if s < 3:
        w = 0.25 + s * 0.25
        p = np.power(p, w)
        p = p / p.sum()
    return p


def sims(a, b):
    mz, Ia, Ib = align(a, b)
    if len(mz) == 0 or Ia.sum() == 0 or Ib.sum() == 0:
        return None
    cos = float((Ia * Ib).sum() / math.sqrt((Ia ** 2).sum() * (Ib ** 2).sum()))
    pa, pb = _weight(Ia / Ia.sum()), _weight(Ib / Ib.sum())
    ent = 1 - (2 * _entropy((pa + pb) / 2) - _entropy(pa) - _entropy(pb)) / math.log(4)
    d = np.abs(Ia - Ib)
    return {"cos": cos, "ent": float(ent), "frac_diff": float((d > 0.05).mean()), "n_union": len(mz),
            "mz": mz, "Ia": Ia, "Ib": Ib}


_ELEM_MASS = {1: 1.00782503207, 6: 12.0, 7: 14.0030740048, 8: 15.99491461956, 9: 18.99840322, 15: 30.97376163,
              16: 31.97207100, 17: 34.96885268, 35: 78.9183371, 53: 126.904473, 14: 27.9769265325, 11: 22.9897692809,
              5: 11.0093054, 34: 79.9165213}


def fragment_pieces(mol, max_cut_pairs: int = 600):
    """Bounded bond-cut pieces: every single acyclic-bond cut, every same-ring bond pair, and acyclic bond pairs
    (capped). Each piece: (frozenset atoms, neutral mass of heavy atoms + their implicit H)."""
    n = mol.GetNumAtoms()
    amass = np.array([_ELEM_MASS.get(a.GetAtomicNum(), 0.0) + a.GetTotalNumHs() * H_MASS for a in mol.GetAtoms()])
    adj = [[] for _ in range(n)]
    bonds = []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[i].append((j, b.GetIdx()))
        adj[j].append((i, b.GetIdx()))
        bonds.append(b)
    acyc = [b.GetIdx() for b in bonds if not b.IsInRing()]
    ring_pairs = []
    for ring in mol.GetRingInfo().BondRings():
        for x in range(len(ring)):
            for y in range(x + 1, len(ring)):
                ring_pairs.append((ring[x], ring[y]))
    cutsets = [(c,) for c in acyc] + ring_pairs
    ap = [(acyc[x], acyc[y]) for x in range(len(acyc)) for y in range(x + 1, len(acyc))]
    cutsets += ap[:max_cut_pairs]
    pieces = set()
    for cs in cutsets:
        cut = set(cs)
        seen = [False] * n
        for s in range(n):
            if seen[s]:
                continue
            comp, st = [], [s]
            seen[s] = True
            while st:
                u = st.pop()
                comp.append(u)
                for v, bi in adj[u]:
                    if bi not in cut and not seen[v]:
                        seen[v] = True
                        st.append(v)
            if len(comp) < n:
                pieces.add(frozenset(comp))
    return [(p, float(amass[list(p)].sum())) for p in pieces], float(amass.sum())


def ion_masses(neutral: float, pol: str) -> np.ndarray:
    ks = np.array([-1, 0, 1, 2]) if pol == "pos" else np.array([-2, -1, 0, 1])
    return neutral + ks * H_MASS + (-E_MASS if pol == "pos" else E_MASS)


def _piece_arrays(mol, pol: str):
    """Pieces as a boolean atom-membership matrix plus their candidate ion m/z matrix (pieces x 4)."""
    pieces, _ = fragment_pieces(mol)
    n = mol.GetNumAtoms()
    P = np.zeros((len(pieces), n), bool)
    masses = np.zeros(len(pieces))
    for i, (atoms, m) in enumerate(pieces):
        P[i, list(atoms)] = True
        masses[i] = m
    ions = np.stack([ion_masses(m, pol) for m in masses]) if len(masses) else np.zeros((0, 4))
    return P, masses, ions


def _match(ions: np.ndarray, mz: float) -> np.ndarray:
    return np.where((np.abs(ions - mz) <= MZ_TOL).any(1))[0] if len(ions) else np.zeros(0, int)


def _snr_worker(chunk):
    out = []
    for rec in chunk:
        out.append(_localize_one(*rec))
    return out


def _localize_one(pid, sa, sb, sc, pol, mz, Ia, Ib, noise):
    """Diff-atom localization for one measured pair. sc = stereo-free SMILES of a same-formula decoy C (or None).
    For each differential peak (|dI| > replicate noise) and each stable peak (both > 0.05, |dI| <= noise), the peak is
    explained from the bond-cut pieces of the isomer where it is more intense; 'touch' = some explaining piece contains a
    WL diff atom of that isomer against its measured partner; the null uses diff atoms against the decoy C instead."""
    ma, mb = stereo_free_mol(sa), stereo_free_mol(sb)
    mc = stereo_free_mol(sc) if sc else None
    wa, wb = wl_hashes(ma, 3), wl_hashes(mb, 3)
    wc = wl_hashes(mc, 3) if mc is not None else None
    Pa, Ma, Xa = _piece_arrays(ma, pol)
    Pb, Mb, Xb = _piece_arrays(mb, pol)
    ca, cb = set(np.round(Ma, 3)), set(np.round(Mb, 3))
    ua = np.array(sorted(ca - cb))
    ub = np.array(sorted(cb - ca))
    Ua = np.stack([ion_masses(m, pol) for m in ua]) if len(ua) else np.zeros((0, 4))
    Ub = np.stack([ion_masses(m, pol) for m in ub]) if len(ub) else np.zeros((0, 4))
    d = Ia - Ib
    peaks = []
    for k in range(len(mz)):
        if abs(d[k]) > noise:
            kind = "diff"
        elif Ia[k] > 0.05 and Ib[k] > 0.05:
            kind = "stable"
        else:
            continue
        hi_a = bool(d[k] > 0) if kind == "diff" else bool(Ia[k] >= Ib[k])
        mi = _match(Xa if hi_a else Xb, mz[k])
        own = len(_match(Ua if hi_a else Ub, mz[k])) > 0
        other = len(_match(Ub if hi_a else Ua, mz[k])) > 0
        peaks.append((kind, hi_a, mi, own, other))
    res = {"pid": pid}
    rng = np.random.default_rng(SEED + int(pid))
    n_draw = 50
    for r in (1, 2, 3):
        va = np.zeros(ma.GetNumAtoms(), bool)
        va[list(wl_diff_atoms(wa[r], wb[r]))] = True
        vb = np.zeros(mb.GetNumAtoms(), bool)
        vb[list(wl_diff_atoms(wb[r], wa[r]))] = True
        res[f"diff_frac_a_r{r}"] = float(va.mean())
        if wc is not None:
            na = np.zeros_like(va)
            na[list(wl_diff_atoms(wa[r], wc[r]))] = True
            nbv = np.zeros_like(vb)
            nbv[list(wl_diff_atoms(wb[r], wc[r]))] = True
        rand_a = _rand_masks(rng, len(va), int(va.sum()), n_draw)
        rand_b = _rand_masks(rng, len(vb), int(vb.sum()), n_draw)
        cnt = Counter()
        for kind, hi_a, mi, own, other in peaks:
            P, dv, rnd_m = (Pa, va, rand_a) if hi_a else (Pb, vb, rand_b)
            cnt[f"{kind}_n"] += 1
            if len(mi) == 0:
                continue
            cnt[f"{kind}_expl"] += 1
            cnt[f"{kind}_touch"] += bool((P[mi] & dv).any())
            # expected touch for a random atom set of the same size (50 draws)
            cnt[f"{kind}_touch_rand"] += float(((P[mi][None, :, :] & rnd_m[:, None, :]).any(2).any(1)).mean())
            if wc is not None:
                nv = na if hi_a else nbv
                cnt[f"{kind}_null_n"] += 1
                cnt[f"{kind}_null_touch"] += bool((P[mi] & nv).any())
                rn = _rand_masks(rng, len(nv), int(nv.sum()), 10)
                cnt[f"{kind}_null_touch_rand"] += float(((P[mi][None, :, :] & rn[:, None, :]).any(2).any(1)).mean())
            if r == 2:
                cnt[f"{kind}_own_unique"] += own
                cnt[f"{kind}_other_unique"] += other
        for k, v in cnt.items():
            res[f"{k}_r{r}"] = float(v)
    return res


def _rand_masks(rng, n: int, k: int, draws: int) -> np.ndarray:
    m = np.zeros((draws, n), bool)
    if k <= 0 or n == 0:
        return m
    for d in range(draws):
        m[d, rng.choice(n, min(k, n), replace=False)] = True
    return m


def stage_snr(G: Guard, rep: dict) -> None:
    rng = np.random.default_rng(SEED)
    pairs = pd.read_parquet(WORK / "close_isomer_pairs.parquet")
    srows = pd.read_parquet(WORK / "pair_spectrum_rows.parquet")
    molt = pd.read_parquet(WORK / "close_isomer_molecules.parquet").set_index("ik14")
    gcols = ["molecular_formula", "adduct", "instrument_class", "ingest_lib"]
    tr = pairs[pairs["split"] == "train"].reset_index(drop=True)
    # deterministic stratified sample (strata: polarity x instrument_class x edit_type), proportional, min 1
    tr["stratum"] = tr["polarity"] + "|" + tr["instrument_class"] + "|" + tr["edit_type"]
    tr["_h"] = [_h01(f"snr|{a}|{b}|{'|'.join(map(str, g))}") for a, b, g in
                zip(tr["ik_a"], tr["ik_b"], tr[gcols].itertuples(index=False))]
    N = 2000
    alloc = (tr["stratum"].value_counts() / len(tr) * N).round().clip(lower=1).astype(int)
    samp = pd.concat([g.nsmallest(alloc[s], "_h") for s, g in tr.groupby("stratum")]).reset_index(drop=True)
    log("snr sample", len(samp))
    sg = srows.groupby(gcols + ["inchikey14"])

    def rows_of(g, ik):
        return sg.get_group(tuple(g) + (ik,))

    recs = []
    for r in samp.itertuples(index=False):
        g = [getattr(r, c) for c in gcols]
        A, B = rows_of(g, r.ik_a), rows_of(g, r.ik_b)
        # choose the acquisition-matched spectra: same CE signature if possible, else closest mean CE
        m = A.merge(B, on="ce_sig", suffixes=("_a", "_b"))
        m = m[m["ce_sig"] != ""] if (m["ce_sig"] != "").any() else m
        if len(m):
            x = m.sort_values(["observation_key_a", "observation_key_b"]).iloc[0]
            ra, rb = int(x["row_a"]), int(x["row_b"])
            ce_match = "exact" if x["ce_sig"] != "" else "both_missing"
        else:
            a0 = A.sort_values("observation_key").iloc[0]
            bb = B.assign(dd=(B["ce_mean"] - a0["ce_mean"]).abs().fillna(1e9)).sort_values(["dd", "observation_key"])
            ra, rb, ce_match = int(a0["row"]), int(bb.iloc[0]["row"]), "nearest"
        # same-molecule same-acquisition replicate for A (same group, same CE signature, different observation)
        ce_a = srows.loc[srows["row"] == ra, "ce_sig"].iloc[0]
        repA = A[(A["ce_sig"] == ce_a) & (A["row"] != ra)].sort_values("observation_key")
        rr = int(repA.iloc[0]["row"]) if len(repA) else -1
        recs.append({"ik_a": r.ik_a, "ik_b": r.ik_b, "formula": r.molecular_formula, "adduct": r.adduct,
                     "polarity": r.polarity, "edit_type": r.edit_type, "component": r.component, "row_a": ra,
                     "row_b": rb, "row_rep": rr, "ce_match": ce_match, "ce_sig": ce_a,
                     "prec": float(A.loc[A["row"] == ra, "precursor_mz"].iloc[0])})
    S = pd.DataFrame(recs)
    # extra replicate baseline: same-molecule same-acquisition replicates across all train pair molecules
    trm = set(tr["ik_a"]) | set(tr["ik_b"])
    rep_pool = srows[srows["inchikey14"].isin(trm) & (srows["ce_sig"] != "")]
    rep_pool = rep_pool.assign(_h=[_h01(f"rep|{o}") for o in rep_pool["observation_key"]])
    dup = rep_pool.groupby(gcols + ["inchikey14", "ce_sig"])
    rp = []
    for k, g in dup:
        if len(g) >= 2:
            g = g.sort_values("_h")
            rp.append((int(g.iloc[0]["row"]), int(g.iloc[1]["row"]), float(g.iloc[0]["precursor_mz"]), k[1]))
    rp = sorted(rp, key=lambda t: _h01(f"rp|{t[0]}|{t[1]}"))[:4000]
    need = np.array(list(S["row_a"]) + list(S["row_b"]) + [x for x in S["row_rep"] if x >= 0]
                    + [x for t in rp for x in t[:2]], dtype=np.int64)
    log("loading spectra rows", len(np.unique(need)))
    spec = load_spectra_rows(G, need)
    out = []
    for r in S.itertuples(index=False):
        a, b = prep(spec[r.row_a], r.prec), prep(spec[r.row_b], r.prec)
        s = sims(a, b)
        rr = sims(a, prep(spec[r.row_rep], r.prec)) if r.row_rep >= 0 else None
        out.append({"iso": s, "rep": rr})
    rep_all = []
    for ra, rb, prec, add in rp:
        s = sims(prep(spec[ra], prec), prep(spec[rb], prec))
        if s:
            rep_all.append(s)

    def summ(lst):
        lst = [x for x in lst if x]
        if not lst:
            return None
        return {"n": len(lst), "one_minus_cos_mean": rnd(np.mean([1 - x["cos"] for x in lst])),
                "one_minus_cos_median": rnd(np.median([1 - x["cos"] for x in lst])),
                "one_minus_entropy_sim_mean": rnd(np.mean([1 - x["ent"] for x in lst])),
                "frac_diff_peaks_gt005_mean": rnd(np.mean([x["frac_diff"] for x in lst]))}

    iso = [o["iso"] for o in out]
    iso_exact = [o["iso"] for o, r in zip(out, S.itertuples()) if r.ce_match == "exact"]
    rep_matched = [o["rep"] for o in out]
    iso_with_rep = [o["iso"] for o in out if o["rep"]]
    # per-peak replicate noise: 95th percentile of |dI| over aligned replicate peaks
    rep_both = np.concatenate([np.abs(x["Ia"] - x["Ib"])[(x["Ia"] > 0) & (x["Ib"] > 0)] for x in rep_all if len(x["Ia"])])
    rep_any = np.concatenate([np.abs(x["Ia"] - x["Ib"]) for x in rep_all if len(x["Ia"])])
    noise = float(max(0.05, np.quantile(rep_both, 0.95)))
    big = np.concatenate([np.maximum(x["Ia"], x["Ib"]) >= 0.2 for x in rep_all if len(x["Ia"])])
    gone = np.concatenate([(np.minimum(x["Ia"], x["Ib"]) == 0) for x in rep_all if len(x["Ia"])])
    rep_noise = {"abs_dI_p95_peaks_in_both": rnd(noise), "abs_dI_p95_all_aligned": rnd(np.quantile(rep_any, 0.95)),
                 "share_peaks_ge02_absent_in_other_replicate": rnd(gone[big].mean())}

    def ratio(key):
        a, b = summ(iso_exact), summ(rep_all)
        return rnd(a[key] / b[key]) if a and b and b[key] else None

    def paired_boot(metric, ce_only):
        ix = [i for i, (o, r) in enumerate(zip(out, S.itertuples())) if o["iso"] and o["rep"]
              and (not ce_only or r.ce_match in ("exact", "both_missing"))]
        d = np.array([out[i]["iso"][metric] - out[i]["rep"][metric] for i in ix])
        if metric in ("cos", "ent"):
            d = -d  # divergence = 1 - similarity
        return _boot_mean(d, S.loc[ix, "component"].to_numpy())

    boot = {"ce_matched": {"one_minus_cos": paired_boot("cos", True), "one_minus_entropy_sim": paired_boot("ent", True),
                           "frac_diff_peaks": paired_boot("frac_diff", True)},
            "any_ce": {"one_minus_cos": paired_boot("cos", False)}}
    # ---- localization
    f_of = dict(zip(pairs["ik_a"], pairs["molecular_formula"])) | dict(zip(pairs["ik_b"], pairs["molecular_formula"]))
    fpool = defaultdict(list)
    for k, f in sorted(f_of.items()):
        fpool[f].append(k)
    jobs = []
    for i, (r, o) in enumerate(zip(S.itertuples(index=False), out)):
        if not o["iso"] or r.polarity not in ("pos", "neg") or r.adduct not in ("[M+H]+", "[M-H]-"):
            continue
        cands = [k for k in fpool[r.formula] if k not in (r.ik_a, r.ik_b)]
        sc = molt.at[cands[int(_h01(f'null|{i}') * len(cands))], "smiles_sf"] if cands else None
        jobs.append((i, molt.at[r.ik_a, "smiles_sf"], molt.at[r.ik_b, "smiles_sf"], sc, r.polarity,
                     o["iso"]["mz"], o["iso"]["Ia"], o["iso"]["Ib"], noise))
    log("localization jobs", len(jobs))
    t0 = time.time()
    loc = pd.DataFrame(pmap(_snr_worker, jobs, 25)).fillna(0)
    loc_wall = time.time() - t0
    loc["component"] = S.loc[loc["pid"], "component"].to_numpy()
    locrep = {"n_pairs": len(loc), "wall_sec": rnd(loc_wall, 1), "noise_threshold_abs_dI": rnd(noise),
              "scope": "[M+H]+ and [M-H]- pairs of the SNR sample; pieces = bounded bond-cut fragments (all single "
                       "acyclic cuts, same-ring bond pairs, <=600 acyclic bond pairs), ion = piece mass +/- k H, 10 mDa"}
    for r in (1, 2, 3):
        def rate(num, den):
            n, d = loc[f"{num}_r{r}"].sum(), loc[f"{den}_r{r}"].sum()
            return rnd(n / d) if d else None
        # per-pair paired difference: touch rate (true diff atoms) - touch rate (decoy diff atoms), differential peaks
        has = loc[f"diff_null_n_r{r}"] > 0
        lt = (loc.loc[has, f"diff_touch_r{r}"] / loc.loc[has, f"diff_expl_r{r}"].clip(lower=1)).to_numpy()
        ln = (loc.loc[has, f"diff_null_touch_r{r}"] / loc.loc[has, f"diff_null_n_r{r}"].clip(lower=1)).to_numpy()
        st_has = has & (loc[f"stable_expl_r{r}"] > 0)
        ls = (loc.loc[st_has, f"stable_touch_r{r}"] / loc.loc[st_has, f"stable_expl_r{r}"]).to_numpy()
        ld = (loc.loc[st_has, f"diff_touch_r{r}"] / loc.loc[st_has, f"diff_expl_r{r}"].clip(lower=1)).to_numpy()
        e = loc[f"diff_expl_r{r}"] > 0
        obs_minus_rand = ((loc.loc[e, f"diff_touch_r{r}"] - loc.loc[e, f"diff_touch_rand_r{r}"])
                          / loc.loc[e, f"diff_expl_r{r}"]).to_numpy()
        hn = has & e
        dec_minus_rand = ((loc.loc[hn, f"diff_null_touch_r{r}"] - loc.loc[hn, f"diff_null_touch_rand_r{r}"])
                          / loc.loc[hn, f"diff_null_n_r{r}"]).to_numpy()
        true_vs_dec = ((loc.loc[hn, f"diff_touch_r{r}"] - loc.loc[hn, f"diff_touch_rand_r{r}"])
                       / loc.loc[hn, f"diff_expl_r{r}"]).to_numpy() - dec_minus_rand
        es = loc[f"stable_expl_r{r}"] > 0
        st_minus_rand = ((loc.loc[es, f"stable_touch_r{r}"] - loc.loc[es, f"stable_touch_rand_r{r}"])
                         / loc.loc[es, f"stable_expl_r{r}"]).to_numpy()
        locrep[f"r{r}"] = {
            "size_matched_enrichment_differential_obs_minus_random_atoms":
                _boot_mean(obs_minus_rand, loc.loc[e, "component"].to_numpy()),
            "size_matched_enrichment_stable_obs_minus_random_atoms":
                _boot_mean(st_minus_rand, loc.loc[es, "component"].to_numpy()),
            "size_matched_enrichment_decoy_partner_obs_minus_random_atoms":
                _boot_mean(dec_minus_rand, loc.loc[hn, "component"].to_numpy()),
            "true_minus_decoy_size_matched_enrichment": _boot_mean(true_vs_dec, loc.loc[hn, "component"].to_numpy()),
            "mean_diff_atom_frac": rnd(loc[f"diff_frac_a_r{r}"].mean()),
            "differential_peaks": int(loc[f"diff_n_r{r}"].sum()),
            "differential_explained_share": rate("diff_expl", "diff_n"),
            "differential_touch_true_diff_atoms": rate("diff_touch", "diff_expl"),
            "differential_touch_decoy_diff_atoms_null": rate("diff_null_touch", "diff_null_n"),
            "stable_peaks": int(loc[f"stable_n_r{r}"].sum()),
            "stable_touch_true_diff_atoms": rate("stable_touch", "stable_expl"),
            "paired_lift_true_minus_decoy": _boot_mean(lt - ln, loc.loc[has, "component"].to_numpy()),
            "paired_lift_differential_minus_stable": _boot_mean(ld - ls, loc.loc[st_has, "component"].to_numpy()),
        }
    loc2 = {
        "differential_own_unique_composition": int(loc["diff_own_unique_r2"].sum()),
        "differential_other_unique_composition": int(loc["diff_other_unique_r2"].sum()),
        "stable_own_unique_composition": int(loc["stable_own_unique_r2"].sum()),
        "stable_other_unique_composition": int(loc["stable_other_unique_r2"].sum()),
    }
    o_, t_ = loc2["differential_own_unique_composition"], loc2["differential_other_unique_composition"]
    loc2["direction_precision_own_over_own_plus_other"] = rnd(o_ / (o_ + t_)) if o_ + t_ else None
    for kind in ("diff", "stable"):
        dd = loc[(loc[f"{kind}_own_unique_r2"] + loc[f"{kind}_other_unique_r2"]) > 0]
        x = (dd[f"{kind}_own_unique_r2"] / (dd[f"{kind}_own_unique_r2"] + dd[f"{kind}_other_unique_r2"])).to_numpy()
        loc2[f"{kind}_per_pair_own_share_vs_swapped_0.5"] = _boot_mean(x, dd["component"].to_numpy())
    locrep["direction_test_r2"] = loc2
    rep["snr"] = {
        "sample": {"pairs": len(S), "split": "train only (val untouched)", "strata": "polarity x instrument_class x "
                   "edit_type, proportional, deterministic sha256 order", "ce_exact_match": int((S["ce_match"] == "exact").sum()),
                   "ce_both_missing": int((S["ce_match"] == "both_missing").sum()),
                   "ce_nearest_only": int((S["ce_match"] == "nearest").sum()),
                   "with_matched_replicate_of_A": int((S["row_rep"] >= 0).sum()),
                   "replicate_pool_pairs": len(rep_all)},
        "isomer_all": summ(iso), "isomer_ce_exact": summ(iso_exact),
        "replicate_pool_same_molecule_same_group_same_ce": summ(rep_all),
        "replicate_matched_to_sample_A": summ(rep_matched),
        "isomer_on_pairs_with_matched_replicate": summ(iso_with_rep),
        "snr_ratio_isomer_ce_exact_over_replicate": {"one_minus_cos": ratio("one_minus_cos_mean"),
                                                    "one_minus_entropy_sim": ratio("one_minus_entropy_sim_mean"),
                                                    "frac_diff_peaks": ratio("frac_diff_peaks_gt005_mean")},
        "paired_isomer_minus_matched_replicate": boot,
        "replicate_noise": rep_noise,
        "localization": locrep,
    }
    save_report(rep)


def _boot_mean(x: np.ndarray, clusters: np.ndarray, n_boot: int = 2000) -> dict:
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"n": 0}
    rng = np.random.default_rng(SEED)
    cl = pd.Series(x).groupby(clusters)
    sums, cnts = cl.sum().to_numpy(), cl.count().to_numpy()
    k = len(sums)
    bs = []
    for _ in range(n_boot):
        ix = rng.integers(0, k, k)
        bs.append(sums[ix].sum() / cnts[ix].sum())
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return {"n": len(x), "clusters": k, "mean": rnd(x.mean()), "ci95": [rnd(lo), rnd(hi)]}


# ======================================================================================================= stage: slates

def _popcnt_tani(fp: np.ndarray, pool: np.ndarray) -> np.ndarray:
    inter = np.bitwise_count(pool & fp).sum(1)
    union = np.bitwise_count(pool | fp).sum(1)
    return inter / np.maximum(union, 1)


def _slate_feat_worker(chunk):
    """Spectrum-blind centrality features of each slate member (WL r=2 on stereo-free graphs)."""
    out = []
    for sid, smis, ans_pos in chunk:
        mols = [stereo_free_mol(s) for s in smis]
        hs = [wl_hashes(m, 2)[2] for m in mols]
        sets = [set(h) for h in hs]
        K = len(mols)
        for i in range(K):
            fr = [len(wl_diff_atoms(hs[i], hs[j])) / max(1, len(hs[i])) for j in range(K) if j != i]
            others = set().union(*[sets[j] for j in range(K) if j != i])
            ua = sum(1 for h in hs[i] if h not in others) / max(1, len(hs[i]))
            out.append((sid, i, int(i == ans_pos), min(fr), ua))
    return out


def _within_slate_auc(df: pd.DataFrame, col: str) -> dict:
    """Mean over slates of P(answer feature > rival feature) + 0.5 P(tie); bootstrap CI over slates."""
    vals = []
    for _, g in df.groupby("sid"):
        a = g.loc[g["is_ans"] == 1, col].to_numpy()
        r = g.loc[g["is_ans"] == 0, col].to_numpy()
        if len(a) != 1 or len(r) == 0:
            continue
        vals.append(((r < a[0]).sum() + 0.5 * (r == a[0]).sum()) / len(r))
    v = np.asarray(vals)
    rng = np.random.default_rng(SEED)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(1000)]
    return {"auc": rnd(v.mean()), "ci95": [rnd(np.quantile(bs, 0.025)), rnd(np.quantile(bs, 0.975))],
            "abs_dev_from_half": rnd(abs(v.mean() - 0.5)), "n_slates": len(v)}


def _mcs_worker(chunk):
    from rdkit.Chem import rdFMCS
    Chem = _rdkit()
    out = []
    for sa, sb in chunk:
        ma, mb = stereo_free_mol(sa), stereo_free_mol(sb)
        t0 = time.perf_counter()
        r = rdFMCS.FindMCS([ma, mb], timeout=600, atomCompare=rdFMCS.AtomCompare.CompareElements,
                           bondCompare=rdFMCS.BondCompare.CompareOrder, ringMatchesRingOnly=True,
                           completeRingsOnly=False, matchValences=False)
        dt = time.perf_counter() - t0
        q = Chem.MolFromSmarts(r.smartsString)
        match = ma.GetSubstructMatch(q) if q is not None else ()
        edit = set(range(ma.GetNumAtoms())) - set(match)
        wa, wb = wl_hashes(ma, 3), wl_hashes(mb, 3)
        row = {"canceled": bool(r.canceled), "sec": dt, "n_edit": len(edit), "n_atoms": ma.GetNumAtoms()}
        for rr in (1, 2, 3):
            d = wl_diff_atoms(wa[rr], wb[rr])
            tp = len(d & edit)
            row[f"tp{rr}"], row[f"np{rr}"] = tp, len(d)
            # neighbourhood-tolerant recall: an MCS edit atom counts as found if a WL diff atom is within 1 bond
            near = set(d)
            for i in d:
                near |= {n.GetIdx() for n in ma.GetAtomWithIdx(i).GetNeighbors()}
            row[f"tpn{rr}"] = len(near & edit)
        out.append(row)
    return out


def stage_slates(G: Guard, rep: dict) -> None:
    rng = np.random.default_rng(SEED)
    pdir = INPUTS / "w13_unified_timstof_pack"
    z = G.npz(pdir / "formula_hard_negatives_tanimoto_v2_csr.npz")
    mols = G.parquet(pdir / "molecules.parquet", columns=["mol_idx", "ik14", "smiles", "formula_key", "is_cho",
                                                           "is_train_mol", "is_hard_neg_only", "has_stereo_tokens"])
    assert (mols["mol_idx"].to_numpy() == np.arange(len(mols))).all()
    real = G.parquet(pdir / "real_spectra.parquet", columns=["mol_idx"])["mol_idx"].unique()
    sim = G.parquet(pdir / "sim_spectra.parquet", columns=["mol_idx"])["mol_idx"].unique()
    is_real = np.zeros(len(mols), bool)
    is_real[real] = True
    is_sim = np.zeros(len(mols), bool)
    is_sim[sim] = True
    q = z["query_mol_indices"]
    ptr = z["indptr"]
    nb = z["mol_indices"]
    tq = z["tanimoto_q8"]
    deg_all = np.diff(ptr)
    ge = np.concatenate([[0], np.cumsum(tq >= 128)])
    deg05 = ge[ptr[1:]] - ge[ptr[:-1]]  # q8 = round(255 T): 0.50 -> 128
    fk = mols["formula_key"].to_numpy()
    # split-before-sampling: the split unit is the formula (all same-formula isomers share one split, so no slate
    # can straddle splits); val = 10% of formulas by sha256 hash, fixed before any slate is drawn.
    uf = np.unique(fk)
    val_f = {int(f) for f in uf if _h01(f"s0diff_formula|{int(f)}") < 0.10}
    q_val = np.array([int(fk[m]) in val_f for m in q])
    density = {}
    for K in (4, 6, 8, 12, 16):
        ok = deg05 >= K - 1
        density[f"K{K}"] = {
            "queries_all": int(ok.sum()), "queries_real_spectra": int((ok & is_real[q]).sum()),
            "queries_sim_only": int((ok & ~is_real[q] & is_sim[q]).sum()),
            "train_split": int((ok & ~q_val).sum()), "val_split": int((ok & q_val).sum()),
            "train_real": int((ok & ~q_val & is_real[q]).sum()), "val_real": int((ok & q_val & is_real[q]).sum()),
        }
    # rival exposure inside the CSR
    rival_train = mols["is_train_mol"].to_numpy()[nb]
    csr_rep = {"queries": len(q), "rivals_total": len(nb), "rivals_ge05": int((tq >= 128).sum()),
               "rival_is_train_mol_share": rnd(rival_train.mean()),
               "neighbor_cap_max": int(deg_all.max()), "split_unit": "formula_key (sha256, 10% val)",
               "val_formulas": len(val_f), "formulas": len(uf),
               "molecule_overlap_train_val": 0, "density_by_K": density}
    # verify the formula split gives zero molecule overlap among rivals
    rv = np.repeat(q_val, deg_all)
    rival_val_fk = np.array([int(fk[m]) in val_f for m in nb[:2_000_000]])
    csr_rep["rival_split_mismatch_first_2M"] = int((rv[:2_000_000] != rival_val_fk).sum())
    # ----- slate samplers on a deterministic train-split subset
    fp = G.npy_mmap(pdir / "morgan4096_packed.npy")
    order = np.argsort(fk, kind="stable")
    fks = fk[order]
    is_train = mols["is_train_mol"].to_numpy()
    cand_q = np.where((deg05 >= 3) & ~q_val)[0]
    pick = cand_q[np.argsort([_h01(f"slq|{int(q[i])}") for i in cand_q])[:3000]]
    smiles = mols["smiles"].to_numpy()

    def pool_of(m):
        lo, hi = np.searchsorted(fks, [fk[m], fk[m] + np.uint64(1)]) if fk[m] < np.iinfo(np.uint64).max else (0, 0)
        return order[lo:hi]

    def ball(p, pool, T):
        return pool[T >= TANI_MIN]

    slates = {"answer_centred": [], "answer_first_random_pivot": [], "pivot_first_exchangeable": []}
    ksz = []
    for qi in pick:
        a = int(q[qi])
        pool = pool_of(a)
        if len(pool) > 20000:
            pool = np.concatenate([[a], pool[rng.choice(len(pool), 20000, replace=False)]])
            pool = np.unique(pool)
        Ta = _popcnt_tani(np.asarray(fp[a]), np.asarray(fp[pool]))
        Na = pool[(Ta >= TANI_MIN) & (pool != a)]
        if len(Na) < 3:
            continue
        K = int(rng.integers(4, min(16, len(Na) + 1) + 1))
        # (i) answer-centred: answer + K-1 nearest rivals
        nn = pool[np.argsort(-np.where(pool == a, -1, Ta), kind="stable")][:K - 1]
        slates["answer_centred"].append((a, [a] + list(nn)))
        # (ii) answer-first random pivot: pivot uniform in N(a); K-1 rivals uniform in B(p)\{a}; answer inserted
        p = int(rng.choice(Na))
        Tp = _popcnt_tani(np.asarray(fp[p]), np.asarray(fp[pool]))
        Bp = pool[(Tp >= TANI_MIN) & (pool != a)]
        if len(Bp) >= K - 1:
            sl = list(rng.choice(Bp, K - 1, replace=False))
            sl.insert(int(rng.integers(0, K)), a)
            slates["answer_first_random_pivot"].append((a, sl))
        ksz.append(K)
    # (iii) pivot-first exchangeable: pivot uniform over formula members of the sampled formulas; ball B(p); answer =
    # uniform train molecule (with spectra) in B(p); K-1 rivals uniform from B(p)\{answer}. The answer is a uniform
    # member of the ball among train molecules, so ball geometry carries no answer information.
    fsel = np.unique(fk[q[pick]])
    for f in fsel[:3000]:
        lo, hi = np.searchsorted(fks, [f, f + np.uint64(1)])
        pool = order[lo:hi]
        if len(pool) > 20000:
            pool = np.unique(pool[rng.choice(len(pool), 20000, replace=False)])
        for _try in range(3):
            p = int(rng.choice(pool))
            Tp = _popcnt_tani(np.asarray(fp[p]), np.asarray(fp[pool]))
            Bp = pool[Tp >= TANI_MIN]
            tr_in = Bp[is_train[Bp] & (is_real[Bp] | is_sim[Bp])]
            if len(Bp) >= 4 and len(tr_in):
                a = int(rng.choice(tr_in))
                K = int(rng.integers(4, min(16, len(Bp)) + 1))
                rest = Bp[Bp != a]
                sl = list(rng.choice(rest, K - 1, replace=False))
                sl.insert(int(rng.integers(0, K)), a)
                slates["pivot_first_exchangeable"].append((a, sl))
                break
    # ----- spectrum-blind centrality features
    def degrees(sl):
        """Same-formula Tanimoto>=0.5 degree of each slate member (pools above 5,000 subsampled evenly and scaled)."""
        pool = pool_of(sl[0])
        sub = pool[np.linspace(0, len(pool) - 1, 5000).astype(int)] if len(pool) > 5000 else pool
        F = np.asarray(fp[np.sort(sub)])
        S = np.asarray(fp[np.asarray(sl)])
        out = []
        for i in range(len(sl)):
            T = _popcnt_tani(S[i], F)
            out.append(float((T >= TANI_MIN).sum()) * len(pool) / len(sub) - 1.0)
        return out

    auc_rep = {}
    for name, lst in slates.items():
        lst = lst[:1500]
        rows = []
        jobs = []
        for sid, (a, sl) in enumerate(lst):
            F = np.asarray(fp[np.asarray(sl)])
            T = np.array([_popcnt_tani(F[i], F) for i in range(len(sl))])
            np.fill_diagonal(T, np.nan)
            dg = degrees(sl)
            for i, m in enumerate(sl):
                rows.append({"sid": sid, "pos": i, "is_ans": int(m == a), "mean_tanimoto_to_slate": np.nanmean(T[i]),
                             "degree": dg[i], "is_train_mol": int(is_train[m]),
                             "has_real_spectra": int(is_real[m])})
            jobs.append((sid, [smiles[m] for m in sl], sl.index(a)))
        df = pd.DataFrame(rows)
        wl = pd.DataFrame(pmap(_slate_feat_worker, jobs, 50), columns=["sid", "pos", "is_ans", "min_diff_atom_frac",
                                                                       "u_a_unique_frac"])
        df = df.merge(wl.drop(columns=["is_ans"]), on=["sid", "pos"])
        auc_rep[name] = {"n_slates": len(lst), "K_mean": rnd(df.groupby("sid").size().mean(), 2),
                         "answer_position_uniform_chi2_p": _pos_uniform(df)}
        for col in ("mean_tanimoto_to_slate", "min_diff_atom_frac", "u_a_unique_frac", "degree", "is_train_mol",
                    "has_real_spectra"):
            auc_rep[name][col] = _within_slate_auc(df, col)
    # ----- WL diff-atom speed on 16-candidate slates
    big = [s for _, s in slates["pivot_first_exchangeable"] if len(s) >= 12][:300]
    t0 = time.perf_counter()
    n_sl = 0
    for sl in big:
        ms = [stereo_free_mol(smiles[m]) for m in sl]
        hs = [wl_hashes(m, 3) for m in ms]
        for i in range(len(ms)):
            for j in range(len(ms)):
                if i != j:
                    for r in (1, 2, 3):
                        wl_diff_atoms(hs[i][r], hs[j][r])
        n_sl += 1
    t_sl = (time.perf_counter() - t0) / max(1, n_sl) * 1000
    # ----- WL vs exact MCS edit atoms on the measured close-isomer pairs (<= 40 heavy atoms)
    mp = pd.read_parquet(WORK / "close_isomer_pairs.parquet")
    mp = mp[mp["split"] == "train"].drop_duplicates(["ik_a", "ik_b"])
    molt = pd.read_parquet(WORK / "close_isomer_molecules.parquet").set_index("ik14")
    mp = mp[mp["ik_a"].map(molt["n_heavy"]).le(40) & mp["ik_b"].map(molt["n_heavy"]).le(40)]
    mp = mp.assign(_h=[_h01(f"mcs|{a}|{b}") for a, b in zip(mp["ik_a"], mp["ik_b"])]).nsmallest(400, "_h")
    t0 = time.time()
    mc = pd.DataFrame(pmap(_mcs_worker, list(zip(mp["sf_a"], mp["sf_b"])), 10))
    mcs_rep = {"pairs": len(mc), "timeouts": int(mc["canceled"].sum()), "timeout_sec": 600,
               "max_sec": rnd(mc["sec"].max(), 2), "median_sec": rnd(mc["sec"].median(), 3),
               "wall_sec": rnd(time.time() - t0, 1), "mean_edit_atoms": rnd(mc["n_edit"].mean(), 2),
               "edit_type_mix": mp["edit_type"].value_counts().to_dict()}
    for r in (1, 2, 3):
        tp, npred, ned = mc[f"tp{r}"].sum(), mc[f"np{r}"].sum(), mc["n_edit"].sum()
        mcs_rep[f"r{r}"] = {"precision": rnd(tp / npred if npred else np.nan), "recall": rnd(tp / ned if ned else np.nan),
                            "recall_within_1_bond": rnd(mc[f"tpn{r}"].sum() / ned if ned else np.nan),
                            "mean_wl_diff_atoms": rnd(mc[f"np{r}"].mean(), 2)}
    # ----- stereo invariance on stereo-bearing pack molecules
    st_idx = np.where(mols["has_stereo_tokens"].to_numpy())[0]
    st_idx = st_idx[np.argsort([_h01(f"st|{i}") for i in st_idx])[:2000]]
    max_dev, n_bad = 0, 0
    Chem = _rdkit()
    for i in st_idx:
        s = smiles[i]
        m1 = Chem.MolFromSmiles(s)
        if m1 is None:
            n_bad += 1
            continue
        h_raw = wl_hashes(m1, 3)  # labels never read chirality
        m2 = stereo_free_mol(Chem.MolToSmiles(m1, isomericSmiles=False))
        h_sf = wl_hashes(m2, 3)
        c_raw = canon_sf(s)
        c_sf = Chem.MolToSmiles(m2, isomericSmiles=False)
        dev = int(sorted(h_raw[3]) != sorted(h_sf[3])) + int(c_raw != c_sf)
        f1 = np.array(list(morgan_fp(stereo_free_mol(s))), dtype=np.int8)
        f2 = np.array(list(morgan_fp(m2)), dtype=np.int8)
        dev += int(np.abs(f1 - f2).max())
        max_dev = max(max_dev, dev)
    # ----- consistency of the measured-pair split with the formula-level slate split, and a unified rule for F2
    pmol = pd.read_parquet(WORK / "close_isomer_molecules.parquet")
    pkf = mols.drop_duplicates("ik14").set_index("ik14")["formula_key"]
    pmol = pmol[pmol["ik14"].isin(pkf.index)].copy()
    pmol["fk"] = pmol["ik14"].map(pkf).astype("uint64")
    pmol["slate_val"] = [int(f) in val_f for f in pmol["fk"]]
    pv = set(pmol.loc[pmol["split"] == "val", "fk"].astype(int))
    pt = set(pmol.loc[pmol["split"] == "train", "fk"].astype(int))
    unified_val_f = val_f | pv
    conflict_f = pv & pt
    n_pt_in_conflict = int(((pmol["split"] == "train") & pmol["fk"].astype(int).isin(conflict_f)).sum())
    q_val_u = np.array([int(fk[m]) in unified_val_f for m in q])
    split_check = {
        "pair_molecules_in_pack": len(pmol),
        "independent_splits_pair_val_in_slate_train_formulas": int(((pmol["split"] == "val") & ~pmol["slate_val"]).sum()),
        "independent_splits_pair_train_in_slate_val_formulas": int(((pmol["split"] == "train") & pmol["slate_val"]).sum()),
        "formulas_holding_pair_train_and_pair_val": len(conflict_f),
        "unified_rule": "slate val formulas = 10% formula hash UNION formulas of every pair-val molecule; pair-train "
                        "pairs inside those formulas are dropped from training (they would share a formula pool with "
                        "val slates)",
        "unified_val_formulas": len(unified_val_f),
        "unified_pair_train_molecules_dropped": n_pt_in_conflict + int(((pmol["split"] == "train")
                                                                         & pmol["fk"].astype(int).isin(val_f - pv)).sum()),
        "unified_K8_train_queries_real": int(((deg05 >= 7) & ~q_val_u & is_real[q]).sum()),
        "unified_K8_val_queries_real": int(((deg05 >= 7) & q_val_u & is_real[q]).sum()),
    }
    rep["slates"] = {
        "pair_vs_slate_split_check": split_check,
        "csr": csr_rep,
        "samplers": {
            "answer_centred": "answer + K-1 nearest same-formula rivals (current practice)",
            "answer_first_random_pivot": "pivot uniform among answer's Tanimoto>=0.5 rivals (never the answer); K-1 "
                                         "rivals uniform within Tanimoto>=0.5 of the pivot; answer at a uniform position",
            "pivot_first_exchangeable": "pivot uniform over the formula pool; ball B(p) = Tanimoto>=0.5 of pivot; "
                                        "answer = uniform train molecule with spectra in B(p); K-1 rivals uniform "
                                        "from B(p); answer at a uniform position",
            "K": "uniform integer in [4, min(16, available)]", "fingerprint": "pack morgan4096_packed (popcount)",
            "pool_cap": "formula pools above 20,000 members subsampled to 20,000",
        },
        "blind_centrality_auc": auc_rep,
        "wl_speed_ms_per_slate": {"slates": n_sl, "mean_K": rnd(np.mean([len(s) for s in big]), 2),
                                  "ms_per_slate_parse_plus_all_pairs_r123": rnd(t_sl, 2)},
        "wl_vs_mcs": mcs_rep,
        "stereo_invariance": {"molecules_with_stereo_tokens_checked": len(st_idx), "unparseable": n_bad,
                              "Stereo_inv_max_abs_dev": float(max_dev),
                              "checks": "WL r=3 label multiset, stereo-free canonical SMILES, Morgan r=2 bits: raw "
                                        "stereo SMILES vs stereo-stripped re-ingested SMILES"},
    }
    save_report(rep)


def _pos_uniform(df: pd.DataFrame):
    from scipy.stats import chisquare
    a = df[df["is_ans"] == 1]
    K = df.groupby("sid").size()
    rel = ((a.set_index("sid")["pos"] + 0.5) / (K.loc[a["sid"]].to_numpy())).to_numpy()
    obs = np.histogram(rel, bins=4, range=(0, 1))[0]
    return rnd(chisquare(obs).pvalue)


# ===================================================================================================== stage: exposure

def stage_exposure(G: Guard, rep: dict) -> None:
    from rdkit import DataStructs
    cube = INPUTS / "dev04_cube"
    mol = G.parquet(cube / "molecules.parquet", columns=["molecule_id", "dataset", "fold", "is_dev04"],
                    filters=[("is_dev04", "==", True), ("fold", "in", DEV_FOLDS)])
    assert set(mol["fold"]) <= set(DEV_FOLDS) and mol["is_dev04"].all()
    sp = []
    for ds, h in DEV_DATASETS.items():
        ids = mol.loc[mol["dataset"] == ds, "molecule_id"].tolist()
        s = G.parquet(INPUTS / "evaluation" / ds / h / "splits.parquet",
                      columns=["case_id", "component_id", "scaffold_group_id", "fold"],
                      filters=[("case_id", "in", ids), ("fold", "in", DEV_FOLDS)])
        sp.append(s.assign(dataset=ds))
    sp = pd.concat(sp)
    m = mol.merge(sp.rename(columns={"case_id": "molecule_id", "fold": "split_fold"}), on=["dataset", "molecule_id"])
    assert len(m) == len(mol) and (m["fold"] == m["split_fold"]).all()
    m["s_sel"] = m["component_id"].map(is_s_sel)
    sel = m[m["s_sel"] & ~m["molecule_id"].isin(INSPECTED)]
    sel_ids = sel["molecule_id"].tolist()
    log("S_sel molecules", len(sel), "of", len(m))
    base = G.parquet(cube / "base_candidates.parquet",
                     columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "formula_key", "is_answer",
                              "in_shortlist"], filters=[("molecule_id", "in", sel_ids)])
    base = base.merge(sel[["dataset", "molecule_id", "scaffold_group_id"]], on=["dataset", "molecule_id"])
    kc = ["dataset", "molecule_id", "key", "orig_row"]
    ch = {}
    for path, cols in ((cube / "channels/ranker_ens4.parquet", ["cos_ens4_mean"]),
                       (cube / "channels/flare_v1_v2.parquet", ["flare_v2_score_fe"]),
                       (INPUTS / "w14_t07_w13c1_bugfixes/w13c1_v2_dev04_scores_t07.parquet", ["h2"])):
        c = G.parquet(path, columns=kc + cols, filters=[("molecule_id", "in", sel_ids)])
        base = base.merge(c, on=kc, how="left")
    base = base.rename(columns={"cos_ens4_mean": "ranker_ens4", "flare_v2_score_fe": "flare_v2", "h2": "w13_t07_h2"})
    pk = G.parquet(INPUTS / "w13_unified_timstof_pack/molecules.parquet",
                   columns=["ik14", "is_train_mol", "is_hard_neg_only"])
    pk = pk.drop_duplicates("ik14").set_index("ik14")
    base["exposure"] = np.where(~base["key"].isin(pk.index), "unseen",
                                np.where(base["key"].map(pk["is_train_mol"]).fillna(False), "train_mol",
                                         np.where(base["key"].map(pk["is_hard_neg_only"]).fillna(False),
                                                  "hard_neg_only", "unseen")))
    ans = base[base["is_answer"]]
    n_ans_in_pack = int(ans["key"].isin(pk.index).sum())
    assert n_ans_in_pack == 0, n_ans_in_pack
    # Tanimoto to the answer (stereo-free Morgan r=2) and same-formula flag
    afk = ans.groupby("molecule_id")["formula_key"].agg(lambda s: set(s))
    asmi = ans.groupby("molecule_id")["smiles"].first()
    fpc = {}

    def fpof(s):
        if s not in fpc:
            mm = stereo_free_mol(s) if isinstance(s, str) else None
            fpc[s] = morgan_fp(mm) if mm is not None else None
        return fpc[s]

    riv = base[~base["is_answer"] & base["molecule_id"].isin(afk.index)].copy()
    riv["same_formula"] = [fk in afk[mid] for fk, mid in zip(riv["formula_key"], riv["molecule_id"])]
    tan = []
    for mid, s in zip(riv["molecule_id"], riv["smiles"]):
        fa, fb = fpof(asmi[mid]), fpof(s)
        tan.append(DataStructs.TanimotoSimilarity(fa, fb) if fa is not None and fb is not None else np.nan)
    riv["tani_ans"] = tan
    cnt = {}
    for scope, d in (("all_candidates", riv), ("shortlist", riv[riv["in_shortlist"]]),
                     ("same_formula_shortlist", riv[riv["in_shortlist"] & riv["same_formula"]])):
        cnt[scope] = {k: int(v) for k, v in d["exposure"].value_counts().items()}
        cnt[scope]["share_seen_any"] = rnd((d["exposure"] != "unseen").mean())
    # within-molecule z-scored channel scores; regression with molecule fixed effects
    shift = {}
    d0 = riv[riv["in_shortlist"]].copy()
    d0["tbin"] = pd.cut(d0["tani_ans"], [-0.01, 0.2, 0.35, 0.5, 0.65, 0.8, 1.01], labels=False)
    for chn in ("w13_t07_h2", "flare_v2", "ranker_ens4"):
        d = d0[d0[chn].notna()].copy()
        g = d.groupby("molecule_id")[chn]
        d["z"] = (d[chn] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
        d = d[d["z"].notna()]
        res = {}
        for lvl in ("hard_neg_only", "train_mol"):
            dd = d[d["exposure"].isin([lvl, "unseen"])].copy()
            dd["x"] = (dd["exposure"] == lvl).astype(float)
            # fixed effects: molecule x same_formula x tanimoto bin (exact stratification), then within-stratum
            # difference seen - unseen, averaged with weights; clustered bootstrap over scaffold groups
            dd["stratum"] = dd["molecule_id"] + "|" + dd["same_formula"].astype(str) + "|" + dd["tbin"].astype(str)
            st = dd.groupby("stratum").filter(lambda s: s["x"].nunique() == 2)
            if len(st) == 0:
                res[lvl] = {"n_strata": 0}
                continue
            per = st.groupby("stratum").apply(lambda s: pd.Series({
                "diff": s.loc[s["x"] == 1, "z"].mean() - s.loc[s["x"] == 0, "z"].mean(),
                "w": min((s["x"] == 1).sum(), (s["x"] == 0).sum()),
                "scaf": s["scaffold_group_id"].iloc[0]}), include_groups=False)
            res[lvl] = _wboot(per, "diff", "w", "scaf")
            res[lvl]["raw_mean_z_seen"] = rnd(dd.loc[dd["x"] == 1, "z"].mean())
            res[lvl]["raw_mean_z_unseen"] = rnd(dd.loc[dd["x"] == 0, "z"].mean())
            res[lvl]["n_seen_rivals"] = int((dd["x"] == 1).sum())
        shift[chn] = res
    # difference-in-differences: the pack-trained channel (w13_t07_h2) against channels built before the pack existed
    # (dev04_cube built 2026-12-01; pack built 2026-12-04), on common rows and identical strata
    did = {}
    dc = d0.dropna(subset=["w13_t07_h2", "flare_v2", "ranker_ens4"]).copy()
    for chn in ("w13_t07_h2", "flare_v2", "ranker_ens4"):
        g = dc.groupby("molecule_id")[chn]
        dc[f"z_{chn}"] = (dc[chn] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    dc = dc.dropna(subset=[f"z_{c}" for c in ("w13_t07_h2", "flare_v2", "ranker_ens4")])
    for lvl in ("hard_neg_only", "train_mol"):
        dd = dc[dc["exposure"].isin([lvl, "unseen"])].copy()
        dd["x"] = (dd["exposure"] == lvl).astype(float)
        dd["stratum"] = dd["molecule_id"] + "|" + dd["same_formula"].astype(str) + "|" + dd["tbin"].astype(str)
        st = dd.groupby("stratum").filter(lambda s: s["x"].nunique() == 2)
        for ctrl in ("flare_v2", "ranker_ens4"):
            per = st.groupby("stratum").apply(lambda s: pd.Series({
                "diff": (s.loc[s["x"] == 1, "z_w13_t07_h2"].mean() - s.loc[s["x"] == 0, "z_w13_t07_h2"].mean())
                - (s.loc[s["x"] == 1, f"z_{ctrl}"].mean() - s.loc[s["x"] == 0, f"z_{ctrl}"].mean()),
                "w": min((s["x"] == 1).sum(), (s["x"] == 0).sum()),
                "scaf": s["scaffold_group_id"].iloc[0]}), include_groups=False)
            did[f"{lvl}__h2_minus_{ctrl}"] = _wboot(per, "diff", "w", "scaf")
    rep["exposure"] = {
        "population": {"dev04_folds_0_4": len(m), "s_sel_molecules": int(m["s_sel"].sum()),
                       "inspected_excluded": int((m["s_sel"] & m["molecule_id"].isin(INSPECTED)).sum()),
                       "used_molecules": len(sel), "by_dataset": sel["dataset"].value_counts().to_dict(),
                       "candidate_rows": len(base), "answers": len(ans)},
        "answers_in_pack": n_ans_in_pack,
        "rival_exposure_counts": cnt,
        "score_shift_seen_minus_unseen_z": shift,
        "difference_in_differences_pack_trained_h2_vs_pre_pack_channels": did,
        "method": "within-molecule z-score of each channel over shortlist rows; strata = molecule x same-formula-as-"
                  "answer x Tanimoto-to-answer bin (6 bins); weighted mean of within-stratum (seen - unseen) z "
                  "difference, weights = min(n_seen, n_unseen); 95% CI = scaffold_group_id cluster bootstrap (2,000)",
    }
    save_report(rep)


def _wboot(per: pd.DataFrame, col: str, w: str, cl: str, n_boot: int = 2000) -> dict:
    rng = np.random.default_rng(SEED)
    per = per.dropna(subset=[col])
    g = per.groupby(cl)
    sw = (per[col] * per[w]).groupby(per[cl]).sum().to_numpy()
    ww = g[w].sum().to_numpy()
    k = len(sw)
    bs = []
    for _ in range(n_boot):
        ix = rng.integers(0, k, k)
        bs.append(sw[ix].sum() / ww[ix].sum())
    return {"n_strata": len(per), "clusters": k, "mean_dz": rnd(sw.sum() / ww.sum()),
            "ci95": [rnd(np.quantile(bs, 0.025)), rnd(np.quantile(bs, 0.975))]}


# =============================================================================================================== main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=["pairs", "snr", "slates", "exposure", "all"], default="all")
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    G = Guard()
    rep = load_report()
    stages = ["pairs", "snr", "slates", "exposure"] if a.stage == "all" else [a.stage]
    for s in stages:
        t0 = time.time()
        log("stage", s)
        {"pairs": stage_pairs, "snr": stage_snr, "slates": stage_slates, "exposure": stage_exposure}[s](G, rep)
        rep = load_report()
        rep.setdefault("timing_sec", {})[s] = round(time.time() - t0, 1)
        import resource
        rep.setdefault("peak_rss_gib", {})[s] = {
            "main": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
            "largest_worker": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20, 2)}
        man = rep.setdefault("opened_path_manifest", {})
        man[s] = G.manifest()
        save_report(rep)
        log("stage done", s, round(time.time() - t0, 1))
        G = Guard()


if __name__ == "__main__":
    main()
