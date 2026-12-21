"""Variants of the analogue term read on the captured datasets (analogue_variants.py capture), 17 November 2026.

For each variant the analogue term K(c) of every shortlisted candidate is computed again from the captured analogue
lists (each molecule's own reference spectra hidden, as in the reading), ana = log((eps + K) / (eps + the mean of K
over the shortlisted candidates of c's formula)) (the equal centring of the default set), f, l and an are fitted again
together as fit.py --fit fragments --glacier-runs fits them (comparison sets: the shortlisted candidates of the
answer's formula and class; the offset the ranker's score plus GLACIER's term; the development datasets' molecules of
folds 0 to 4 that neither the ranker nor GLACIER saw; L-BFGS-B, L2 1e-4, every set weighing the same), and the order
is read again: the shortlisted rows by the new score, the other rows as captured, a condition's library hits
(formula-only's promoted candidates under it) first.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/analogue_variants_read.py dev [--variants NAME ...] [--out FILE.json]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/analogue_variants_read.py record ROUND.json ...   (the committed record)
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/analogue_variants_read.py external --variant NAME  (once, at the end)
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/analogue_variants_read.py write-set NAME  (the new weight set)
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/analogue_variants_read.py check-stage DATASET RUN  (the stage against this harness)

`dev` checks first that the default term computed here equals the captured one and that the shipped weights give the
reading's places; the results page is pipeline/results/isomer_rank/analogue_variants.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula import rules  # noqa: E402

CAPTURED = ROOT / "build" / "analogue_variants"
TREE = Path("/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share")
READING = ROOT / "pipeline/results/evaluation/readings/pubchem-only-share/per_molecule.csv"
STRUCTURES = Path("/home/dean/mass-spec/build/isomer_rank/analogue/structures.parquet")
CLEANED = Path("/home/dean/mass-spec/build/clean/combined.parquet")
REFERENCE = Path("/home/dean/mass-spec/build/isomer_rank/reference")
VIEW = "up_to_3_spectra"
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
EXTERNAL = ("casmi2022_transfer", "casmi2017")
SHIPPED = {"f": 3.0212, "l": -0.1639, "an": 2.2037}
EPS = 0.05
L2 = 1e-4
ZERO_DA = 0.02
SUB_MAX = 20  # analogues of the default list whose substructure relation to each candidate is tested (a variant uses its first `subtop`)
FC_TOL = 0.02  # Da: the formula difference's mass against the shift
KNOWN_TOL = 0.01
KNOWN_SHIFTS = np.array([0.0, 2.01565, 14.01565, 15.99491, 18.01056, 27.99491, 28.0313, 30.01056, 31.98983, 42.01057, 43.98983, 44.0262, 56.0626,
                         68.0626, 79.95682, 79.96633, 86.00039, 132.04226, 146.05791, 146.03678, 152.01096, 162.05282, 162.03169, 176.03209,
                         176.04734, 294.09508, 308.11073, 324.10565])
FP_TYPES = ("m1", "m2", "m3", "ap", "tt", "rdk")

# ------------------------------------------------------------------------------------------------------------ variants
# Each variant: the list its analogues come from (ent: each library molecule's best spectrum by the entropy similarity,
# both polarities pooled, as the stage; cos: by the modified cosine; pos/neg: one polarity's), how many it keeps, the
# structural similarity, the spectral weight s and its power, the pooling over analogues, a filter or weight of the
# analogues, and the per-mode combination.
BASE = dict(list="ent", depth=100, sim="m2", s="ent", power=3, pool="max", filt=None, shiftw=None, mode=None, eps=EPS, subtop=5)


def V(**kw):
    return {**BASE, **kw}


VARIANTS = {
    "default": V(),
    # (a) the structural similarity
    "morgan_r1": V(sim="m1"), "morgan_r3": V(sim="m3"), "morgan_r2_counts": V(sim="m2c"), "atom_pair": V(sim="ap"), "atom_pair_counts": V(sim="apc"),
    "torsion": V(sim="tt"), "rdkit_path": V(sim="rdk"), "tversky_by_shift": V(sim="tv_m2"), "tversky_by_shift_ap": V(sim="tv_ap"),
    "substructure_top5": V(sim="sub_m2"), "substructure_top1": V(sim="sub_m2", subtop=1), "substructure_top10": V(sim="sub_m2", subtop=10),
    "substructure_top20": V(sim="sub_m2", subtop=20), "scaffold": V(sim="scaf_m2"), "mean_m2_ap": V(sim="m2+ap"),
    # (b) the pooling
    "power_1": V(power=1), "power_2": V(power=2), "power_5": V(power=5), "power_8": V(power=8),
    "top3_mean": V(pool="top3"), "top5_mean": V(pool="top5"), "weighted_mean": V(pool="wmean"), "weighted_sum": V(pool="sum"),
    "known_shift_weight": V(shiftw="known"),
    # (c) the mass-shift evidence: the formula difference of candidate and analogue against the shift
    "formula_consistent": V(filt="fc"), "formula_consistent_group": V(filt="fc2"), "formula_consistent_soft": V(filt="fcsoft"),
    "formula_consistent_substructure": V(filt="fc2", sim="sub_m2"),
    # (d) the spectral match
    "eps_0.01": V(eps=0.01), "eps_0.02": V(eps=0.02), "eps_0.1": V(eps=0.1), "eps_0.2": V(eps=0.2),
    "cosine_list": V(list="cos", s="cos"), "cosine_weight": V(s="cos"), "min_sim_0.5": V(filt="min0.5"), "matched_6": V(filt="matched6"),
    "depth_10": V(depth=10), "depth_25": V(depth=25), "depth_50": V(depth=50), "depth_200": V(depth=200), "depth_300": V(depth=300),
    # (e) the library searched
    "no_enamine_library": V(filt="no_e180"), "coconut_only": V(filt="coconut"),
    # (f) the modes
    "mode_mean": V(mode="mean"), "mode_best": V(mode="best"), "mode_max": V(mode="max"),
    # combinations of the single variants that gained on the development folds (second round)
    "sub5_top5": V(sim="sub_m2", pool="top5"), "sub5_top3": V(sim="sub_m2", pool="top3"), "sub10_top5": V(sim="sub_m2", subtop=10, pool="top5"),
    "sub5_mode_mean": V(sim="sub_m2", mode="mean"), "top5_mode_mean": V(pool="top5", mode="mean"),
    "sub5_top5_mode_mean": V(sim="sub_m2", pool="top5", mode="mean"),
    "fc_sub5_top5": V(filt="fc2", sim="sub_m2", pool="top5"), "fc_sub5_top5_mode_mean": V(filt="fc2", sim="sub_m2", pool="top5", mode="mean"),
    "fc_sub10": V(filt="fc2", sim="sub_m2", subtop=10), "fc_sub20": V(filt="fc2", sim="sub_m2", subtop=20),
    # third round
    "sub5_top3_mode_mean": V(sim="sub_m2", pool="top3", mode="mean"), "fc_sub5_top3": V(filt="fc2", sim="sub_m2", pool="top3"),
    "sub5_top3_cosine_weight": V(sim="sub_m2", pool="top3", s="cos"), "sub5_top3_power5": V(sim="sub_m2", pool="top3", power=5),
    "sub3_top3": V(sim="sub_m2", subtop=3, pool="top3"), "sub5_top2": V(sim="sub_m2", pool="top2"),
}

# ------------------------------------------------------------------------------------------------------------- loading


def reading() -> pd.DataFrame:
    d = pd.read_csv(READING, low_memory=False)
    return d[d.view == VIEW].set_index("case_id")


def glacier_seen(ds: str) -> pd.Series:
    from pipeline.evaluation import catalog
    p = catalog.population(ds)
    p = p[p.in_primary_denominator].set_index("case_id")
    return p.in_massspecgym_any_split.fillna(False).astype(bool)


def promoted(ds: str, cond: str) -> dict:
    r = pq.read_table(TREE / ds / VIEW / f"isomer_rank_formula_only_{cond}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    r = r[r.promoted].sort_values(["molecule_id", "rank"])
    return {m: g.key.tolist() for m, g in r.groupby("molecule_id")}


def library_flags(keys: np.ndarray) -> pd.DataFrame:
    """Per library key: whether every reference spectrum of it is from enveda-180 (the Enamine HLL-200 screening
    library), and whether the isomer index files it in COCONUT (looked up under its formula)."""
    cache = CAPTURED / "library_flags.parquet"
    have = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=["key", "all_e180", "in_coconut"])
    todo = sorted(set(keys) - set(have.key))
    if todo:
        from pipeline.formula_to_isomer.lookup import Index
        t0 = time.time()
        ref_keys = np.array([k.decode() for k in np.load(REFERENCE / "keys.npy")], object)
        sk = np.load(REFERENCE / "spectrum_key.npy")
        so = np.load(REFERENCE / "spectrum_observation_key.npy", allow_pickle=False)
        so = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in so], object)
        c = pq.read_table(CLEANED, columns=["observation_key", "ingest_lib", "molecule_key", "molecular_formula"]).to_pandas()
        lib = dict(zip(c.observation_key, c.ingest_lib))
        formula = c.drop_duplicates("molecule_key").set_index("molecule_key").molecular_formula
        del c
        print(f"  library flags: the reference file and the cleaned table read ({time.time() - t0:.0f} s)", flush=True)
        want_i = np.flatnonzero(pd.Series(ref_keys).isin(set(todo)).to_numpy())
        sel = np.flatnonzero(np.isin(sk, want_i))
        s = pd.DataFrame({"key": ref_keys[sk[sel]], "lib": [lib.get(o) for o in so[sel]]})
        e180 = s.groupby("key").lib.agg(lambda x: bool((x == "enveda-180").all()))
        print(f"  library flags: sources ({time.time() - t0:.0f} s)", flush=True)
        idx = Index()
        counts = {k: rules.parse_formula(formula.get(k)) for k in todo}
        fk = {}
        for k, v in counts.items():
            if v is not None:
                try:
                    fk[k] = int(rules.pack_keys(v.reshape(1, -1))[0])
                except ValueError:
                    pass
        coconut = {}
        by_f: dict = {}
        for k, f in fk.items():
            by_f.setdefault(f, []).append(k)
        import pyarrow as pa
        import pyarrow.compute as pc
        for f, ks in by_f.items():
            e = idx.entries(f)
            hit = e.filter(pc.is_in(e.column("key"), value_set=pa.array(ks, pa.large_string()))).select(["key", "in_coconut"]).to_pydict()
            m = dict(zip(hit["key"], hit["in_coconut"]))
            for k in ks:
                coconut[k] = bool(m.get(k, False))
        new = pd.DataFrame({"key": todo, "all_e180": [bool(e180.get(k, False)) for k in todo], "in_coconut": [coconut.get(k, False) for k in todo]})
        have = pd.concat([have, new], ignore_index=True)
        have.to_parquet(cache, index=False)
        print(f"library flags of {len(todo):,} keys ({time.time() - t0:.0f} s); {int(new.all_e180.sum()):,} enveda-180 only, {int(new.in_coconut.sum()):,} in COCONUT",
              flush=True)
    return have.set_index("key")


# ------------------------------------------------------------------------------------------------------- the workers

_FP_CACHE: dict = {}
_GEN: dict = {}
_LIB: dict = {}


def _gens():
    if not _GEN:
        from rdkit import RDLogger
        from rdkit.Chem import rdFingerprintGenerator as G
        RDLogger.DisableLog("rdApp.*")
        _GEN.update(m1=G.GetMorganGenerator(radius=1, fpSize=2048), m2=G.GetMorganGenerator(radius=2, fpSize=2048),
                    m3=G.GetMorganGenerator(radius=3, fpSize=2048), ap=G.GetAtomPairGenerator(fpSize=2048), tt=G.GetTopologicalTorsionGenerator(fpSize=2048),
                    rdk=G.GetRDKitFPGenerator(maxPath=7, fpSize=2048))
    return _GEN


def _fp(smiles: str):
    """{type: count vector (2048,) float32}, the RDKit mol, its exact mass and its counts over rules.ELEMENTS (None for
    an element outside them), or None when RDKit cannot read the SMILES."""
    if smiles in _FP_CACHE:
        return _FP_CACHE[smiles]
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if m is None:
        out = None
    else:
        g = _gens()
        fps = {}
        for t in FP_TYPES:
            fps[t] = np.minimum(g[t].GetCountFingerprintAsNumPy(m), 255).astype(np.uint8)
        f = rdMolDescriptors.CalcMolFormula(m)
        counts = rules.parse_formula(f)
        try:
            from rdkit.Chem.Scaffolds import MurckoScaffold
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
        except Exception:  # noqa: BLE001
            scaf = ""
        out = (fps, m, float(Descriptors.ExactMolWt(m)), counts, scaf)
    if len(_FP_CACHE) > 20_000:
        _FP_CACHE.clear()
    _FP_CACHE[smiles] = out
    return out


def _sims(C: dict, A: dict, kinds) -> dict:
    """Similarity matrices (n candidates x m analogues) of the kinds asked for."""
    from scipy.spatial.distance import cdist
    out = {}
    cache = {}

    def bits(t):
        if t not in cache:
            cb, ab = (C[t] > 0).astype(np.float32), (A[t] > 0).astype(np.float32)
            inter = cb @ ab.T
            pc, pa = cb.sum(1)[:, None], ab.sum(1)[None, :]
            cache[t] = (inter, pc, pa)
        return cache[t]

    for k in kinds:
        if k in FP_TYPES:
            inter, pc, pa = bits(k)
            union = pc + pa - inter
            out[k] = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        elif k.endswith("c") and k[:-1] in FP_TYPES:
            t = k[:-1]
            l1 = cdist(C[t], A[t], "cityblock")
            sc, sa = C[t].sum(1)[:, None], A[t].sum(1)[None, :]
            mx = (sc + sa + l1) / 2
            out[k] = np.where(mx > 0, (sc + sa - l1) / 2 / np.maximum(mx, 1e-9), 0.0)
        elif k.startswith("tv_"):
            inter, pc, pa = bits(k[3:])
            out[k + "_a"] = np.where(pa > 0, inter / np.maximum(pa, 1), 0.0)  # the analogue's bits found in the candidate
            out[k + "_c"] = np.where(pc > 0, inter / np.maximum(pc, 1), 0.0)  # the candidate's bits found in the analogue
    return out


def _known(shift: np.ndarray) -> np.ndarray:
    return (np.abs(np.abs(shift)[:, None] - KNOWN_SHIFTS[None, :]) <= KNOWN_TOL).any(1)


def _lists(an: pd.DataFrame) -> dict:
    """The molecule's analogue lists, best first: ent and cos pooled over the polarities (each library molecule's best
    entry by -sim, |shift|, key position: AnalogueIndex.analogues' order), pos and neg one polarity's by ent."""
    out = {}
    for name in ("ent", "cos"):
        x = an[an.list == name]
        if len(x) == 0:
            out[name] = x
            continue
        sim = x[name].to_numpy()
        o = np.lexsort((x.key_index.to_numpy(), np.abs(x["shift"].to_numpy()), -sim))
        x = x.iloc[o]
        out[name] = x[~x.key_index.duplicated()].reset_index(drop=True)
    x = an[an.list == "ent"]
    out["pos"] = x[x.polarity == 1].sort_values("position").reset_index(drop=True)
    out["neg"] = x[x.polarity == -1].sort_values("position").reset_index(drop=True)
    return out


def _K(v: dict, L: pd.DataFrame, S: dict, keys: np.ndarray, cmass: np.ndarray, ccounts: np.ndarray, flags: pd.DataFrame, lib_info: dict,
       sub: np.ndarray | None) -> np.ndarray:
    """K of every candidate under variant v over the analogue list L (already in its order). S: similarity matrices
    over the analogue keys of the molecule (columns in `col` order of lib_info)."""
    n = len(keys)
    if len(L) == 0:
        return np.zeros(n)
    x = L
    if v["filt"] == "matched6":
        x = x[x.matched >= 6]
    if v["filt"] == "no_e180":
        x = x[~flags.all_e180.reindex(x.key).fillna(False).to_numpy(bool)]
    if v["filt"] == "coconut":
        x = x[flags.in_coconut.reindex(x.key).fillna(False).to_numpy(bool)]
    x = x.iloc[:v["depth"]]
    if v["filt"] == "min0.5":
        x = x[x.ent >= 0.5]
    if len(x) == 0:
        return np.zeros(n)
    col = np.array([lib_info["col"][k] for k in x.key], np.int64)
    s = x[v["s"]].to_numpy(np.float64) ** v["power"]
    shift = x["shift"].to_numpy(np.float64)
    sim = v["sim"]
    if sim.startswith("tv_"):
        a, c = S[sim + "_a"][:, col], S[sim + "_c"][:, col]
        base = S[sim[3:]][:, col]
        T = np.where(shift[None, :] > ZERO_DA, a, np.where(shift[None, :] < -ZERO_DA, c, base))
    elif sim == "sub_m2":
        T = S["m2"][:, col].copy()
        if sub is not None:
            pos = {k: i for i, k in enumerate(lib_info["sub_keys"][:v["subtop"]])}
            for j, k in enumerate(x.key):
                if k in pos:
                    T[:, j] = np.where(sub[:, pos[k]], 1.0, T[:, j])
    elif sim == "scaf_m2":
        T = S["m2"][:, col].copy()
        cs = lib_info["cand_scaffold"]
        for j, k in enumerate(x.key):
            a = lib_info["scaffold"][k]
            if a:
                T[:, j] = np.where(cs == a, 1.0, T[:, j])
    elif sim == "m2+ap":
        T = (S["m2"][:, col] + S["ap"][:, col]) / 2
    else:
        T = S[sim][:, col]
    T = np.where(keys[:, None] == x.key.to_numpy(object)[None, :], 1.0, T)
    w = np.ones((n, len(x)))
    if v["shiftw"] == "known":
        w = w * np.where(_known(shift), 1.0, 0.5)[None, :]
    if v["filt"] in ("fc", "fc2", "fcsoft"):
        amass = np.array([lib_info["mass"][k] for k in x.key], np.float64)
        err = cmass[:, None] - amass[None, :] - shift[None, :]
        ok = np.abs(err) <= FC_TOL
        if v["filt"] == "fc2":
            acounts = np.stack([lib_info["counts"][k] if lib_info["counts"][k] is not None else np.full(len(rules.ELEMENTS), -10**6) for k in x.key])
            d = ccounts[:, None, :] - acounts[None, :, :]
            same_sign = ((d >= 0).all(2) | (d <= 0).all(2)) & (acounts[None, :, 0] > -10**5)
            ok = ok & same_sign
        w = w * (np.where(ok, 1.0, 0.5) if v["filt"] == "fcsoft" else ok)
    vals = s[None, :] * T * w
    if v["pool"] == "max":
        return vals.max(1)
    if v["pool"] in ("top2", "top3", "top5"):
        k = int(v["pool"][3:])
        part = -np.sort(-vals, axis=1)[:, :k]
        return np.pad(part, ((0, 0), (0, k - part.shape[1]))).mean(1)
    if v["pool"] == "wmean":
        den = (s[None, :] * w).sum(1)
        return np.where(den > 0, vals.sum(1) / np.maximum(den, 1e-12), 0.0)
    if v["pool"] == "sum":
        return vals.sum(1)
    raise ValueError(v["pool"])


def molecule_K(payload) -> tuple:
    """K of each shortlisted candidate of one molecule under every variant: (molecule_id, valid (n,), K (n, variants))."""
    mid, smiles, keys, fkeys, an, lib_smiles, variants, flags = payload
    n = len(smiles)
    fps = [_fp(s) for s in smiles]
    valid = np.array([f is not None for f in fps])
    K = np.zeros((n, len(variants)))
    if n == 0 or not valid.any() or an is None or len(an) == 0:
        return mid, valid, K
    L = _lists(an)
    need = set()
    for v in variants.values():
        lst = ("pos", "neg") if v["mode"] else (v["list"],)
        for name in lst:
            need.update(L[name].key.iloc[:max(v["depth"], 300 if v["filt"] in ("no_e180", "coconut", "matched6") else 0)].tolist())
    need = sorted(need)
    lib = {k: _fp(lib_smiles.get(k)) for k in need}
    have = [k for k in need if lib[k] is not None]
    lib_info = {"col": {k: i for i, k in enumerate(have)}, "mass": {k: lib[k][2] for k in have}, "counts": {k: lib[k][3] for k in have},
                "scaffold": {k: lib[k][4] for k in have}, "cand_scaffold": np.array([f[4] if f is not None else None for f in fps], object)}
    zero = np.zeros(2048, np.uint8)
    C = {t: np.stack([f[0][t] if f is not None else zero for f in fps]).astype(np.float32) for t in FP_TYPES}
    A = {t: (np.stack([lib[k][0][t] for k in have]) if have else np.zeros((0, 2048), np.uint8)).astype(np.float32) for t in FP_TYPES}
    kinds = set()
    for v in variants.values():
        s = v["sim"]
        kinds.update({"sub_m2": ["m2"], "scaf_m2": ["m2"], "m2+ap": ["m2", "ap"]}.get(s, [s, s[3:]] if s.startswith("tv_") else [s]))
    S = _sims(C, A, kinds)
    # drop the analogues RDKit cannot read
    for name in L:
        L[name] = L[name][L[name].key.isin(lib_info["col"])].reset_index(drop=True)
    # the substructure relation of each candidate to the first SUB_TOP analogues of the default list, in the shift's direction
    sub = None
    if any(v["sim"] == "sub_m2" for v in variants.values()):
        top = L["ent"].iloc[:max(v["subtop"] for v in variants.values() if v["sim"] == "sub_m2")]
        sub = np.zeros((n, len(top)), bool)
        for j, (k, sh) in enumerate(zip(top.key, top["shift"])):
            am = lib[k][1]
            for i, f in enumerate(fps):
                if f is None or abs(sh) <= ZERO_DA:
                    continue
                sub[i, j] = f[1].HasSubstructMatch(am) if sh > 0 else am.HasSubstructMatch(f[1])
        lib_info["sub_keys"] = top.key.tolist()
    fk = np.asarray(fkeys, np.uint64)
    ccounts = rules.unpack_keys(fk)
    cmass = rules.mass_of(ccounts)
    keys = np.asarray(keys, object)
    for j, (name, v) in enumerate(variants.items()):
        if v["mode"]:
            kp = _K({**v, "list": "pos"}, L["pos"], S, keys, cmass, ccounts, flags, lib_info, sub)
            kn = _K({**v, "list": "neg"}, L["neg"], S, keys, cmass, ccounts, flags, lib_info, sub)
            hp, hn = len(L["pos"]) > 0, len(L["neg"]) > 0
            if v["mode"] == "max":
                K[:, j] = np.maximum(kp, kn)
            elif v["mode"] == "mean":
                K[:, j] = (kp * hp + kn * hn) / max(hp + hn, 1)
            else:
                bp = L["pos"].ent.iloc[0] if hp else -1
                bn = L["neg"].ent.iloc[0] if hn else -1
                K[:, j] = kp if bp >= bn else kn
        else:
            K[:, j] = _K(v, L[v["list"]], S, keys, cmass, ccounts, flags, lib_info, sub)
    K[~valid] = 0.0
    return mid, valid, K


# ---------------------------------------------------------------------------------------------------------- the reading

class Data:
    """One dataset's captured rows, analogues and reading columns."""

    def __init__(self, ds: str, molecules=None):
        self.ds = ds
        d = CAPTURED / ds
        self.rows = pd.read_parquet(d / "rows.parquet")
        self.an = pd.read_parquet(d / "analogues.parquet")
        r = reading()
        r = r[r.dataset == ds]
        gs = glacier_seen(ds)
        r = r.assign(glacier_seen=gs.reindex(r.index).fillna(False).astype(bool).to_numpy())
        self.info = r
        if molecules is not None:
            keep = set(molecules)
            self.rows = self.rows[self.rows.molecule_id.isin(keep)]
            self.an = self.an[self.an.molecule_id.isin(keep)]
            self.info = self.info[self.info.index.isin(keep)]
        self.rows = self.rows.sort_values(["molecule_id", "row"]).reset_index(drop=True)
        self.short = self.rows[self.rows.shortlisted].reset_index(drop=True)
        self.prom = {c: promoted(ds, c) for c in ("twins", "noref")}


def compute_K(datas: list, variants: dict, processes: int) -> dict:
    """{dataset: (valid, K)} over each dataset's shortlisted rows (Data.short order)."""
    from multiprocessing import get_context
    keys = set()
    for d in datas:
        keys.update(d.an.key.unique())
    flags = library_flags(np.array(sorted(keys), object))
    st = pq.read_table(STRUCTURES, columns=["molecule_key", "smiles"]).to_pandas()
    lib_smiles_all = dict(zip(st.molecule_key, st.smiles))
    out = {}
    for d in datas:
        t0 = time.time()
        by_an = dict(tuple(d.an.groupby("molecule_id")))
        payloads = []
        bounds = {}
        for m, g in d.short.groupby("molecule_id", sort=False):
            an = by_an.get(m)
            ks = set(an.key) if an is not None else set()
            payloads.append((m, g.smiles.tolist(), g.key.to_numpy(object), g.formula_key.to_numpy(np.uint64), an,
                             {k: lib_smiles_all.get(k) for k in ks}, variants, flags.loc[flags.index.intersection(list(ks))]))
            bounds[m] = g.index.to_numpy()
        valid = np.zeros(len(d.short), bool)
        K = np.zeros((len(d.short), len(variants)))
        with get_context("fork").Pool(processes) as pool:
            for mid, v, k in pool.imap_unordered(molecule_K, payloads, chunksize=4):
                valid[bounds[mid]] = v
                K[bounds[mid]] = k
        out[d.ds] = (valid, K)
        print(f"  {d.ds}: K of {len(d.short):,} shortlisted rows under {len(variants)} variants ({time.time() - t0:.0f} s)", flush=True)
    return out


def ana_of(short: pd.DataFrame, valid: np.ndarray, K: np.ndarray, eps: float) -> np.ndarray:
    """ana = log((eps + K) / (eps + the mean of K over the molecule's valid shortlisted rows of c's formula)); 0 for
    an invalid row."""
    g = (short.molecule_id.astype(str) + "|" + short.formula_key.astype(str)).to_numpy()
    codes = pd.factorize(g)[0]
    num = np.bincount(codes, weights=np.where(valid, K, 0.0))
    den = np.bincount(codes, weights=valid.astype(float))
    mean = np.where(den > 0, num / np.maximum(den, 1), 0.0)[codes]
    return np.where(valid, np.log(eps + K) - np.log(eps + mean), 0.0)


def maximise(X, off, ans, seg, lens, weight):
    from scipy.optimize import minimize
    row_weight = np.repeat(weight, lens)
    target = (X[ans] * weight[:, None]).sum(0)

    def loss(w):
        z = X @ w + off
        top = np.maximum.reduceat(z, seg)
        e = np.exp(z - np.repeat(top, lens))
        total = np.add.reduceat(e, seg)
        ll = (weight * (z[ans] - top - np.log(total))).sum()
        grad = target - X.T @ (row_weight * e / np.repeat(total, lens))
        return -ll + L2 * (w @ w), -grad + 2 * L2 * w

    return minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")


def comparison_sets(short: pd.DataFrame) -> pd.DataFrame:
    """fit.py's comparison sets: per molecule fitted on, the shortlisted rows of the answer's formula and class, the
    answer the first accepted candidate row; a set needs the answer and one other row."""
    acc = short[short.first_accepted]
    a = acc[["dataset", "molecule_id", "formula_key", "annotated", "row"]].rename(columns={"row": "answer_row"})
    s = short.merge(a, on=["dataset", "molecule_id", "formula_key", "annotated"], how="inner")
    s = s[s.groupby(["dataset", "molecule_id"]).key.transform("size") >= 2]
    s = s.assign(is_answer=s.row == s.answer_row)
    s = s[s.groupby(["dataset", "molecule_id"]).is_answer.transform("any")]
    return s.sort_values(["dataset", "molecule_id", "rank"], kind="stable").reset_index(drop=True)


def fit(s: pd.DataFrame, ana_col: str) -> dict:
    code = pd.factorize(s.dataset + "|" + s.molecule_id)[0]
    seg = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
    ans = np.flatnonzero(s.is_answer.to_numpy())
    lens = np.diff(np.r_[seg, len(code)])
    X = s[["raw_frag", "raw_loss", ana_col]].to_numpy(np.float64)
    off = (s.prior + s.formula + s.spectral + s.simulated).to_numpy(np.float64)
    r = maximise(X, off, ans, seg, lens, np.full(len(seg), 1.0 / len(seg)))
    return {"f": round(float(r.x[0]), 4), "l": round(float(r.x[1]), 4), "an": round(float(r.x[2]), 4), "sets": int(len(seg)),
            "mean_log_probability": round(-float(r.fun), 4)}


def places(d: Data, ana: np.ndarray, w_by_mol: dict) -> pd.DataFrame:
    """Per molecule: the answer's place with the library off and under twins and noref (formula-only's promoted
    candidates first), the shortlisted rows scored with the weights w_by_mol[molecule] = (f, l, an)."""
    r = d.rows
    total = r.total.to_numpy().copy()
    sh = r.shortlisted.to_numpy()
    s = d.short
    f = np.array([w_by_mol[m][0] for m in s.molecule_id])
    l_ = np.array([w_by_mol[m][1] for m in s.molecule_id])
    an = np.array([w_by_mol[m][2] for m in s.molecule_id])
    new = (s.prior + s.formula + s.spectral + s.simulated).to_numpy() + f * s.raw_frag.to_numpy() + l_ * s.raw_loss.to_numpy() + an * ana
    total[np.flatnonzero(sh)] = new  # d.short is d.rows[shortlisted] in the same order
    mol = pd.factorize(r.molecule_id)[0]
    o = np.lexsort((r.row.to_numpy(), r.formula_rank.to_numpy(), -total, mol))
    out = []
    keys = r.key.to_numpy(object)
    acc = r.accepted.to_numpy()
    mids = r.molecule_id.to_numpy(object)
    starts = np.flatnonzero(np.r_[True, mol[o][1:] != mol[o][:-1]])
    ends = np.r_[starts[1:], len(o)]
    for a, b in zip(starts, ends):
        idx = o[a:b]
        m = mids[idx[0]]
        ks = keys[idx]
        hit = np.flatnonzero(acc[idx])
        rec = {"molecule_id": m, "nolib": hit[0] + 1 if len(hit) else np.inf}
        accepted = set(ks[hit])
        for c in ("twins", "noref"):
            p = d.prom[c].get(m, [])
            if not accepted:
                rec[c] = np.inf
                continue
            pi = [i for i, k in enumerate(p) if k in accepted]
            if pi:
                rec[c] = pi[0] + 1
            else:
                ps = set(p)
                rest = [k for k in ks if k not in ps]
                j = next((i for i, k in enumerate(rest) if k in accepted), None)
                rec[c] = len(p) + j + 1 if j is not None else np.inf
        out.append(rec)
    return pd.DataFrame(out).set_index("molecule_id")


def rr(p):
    p = np.asarray(p, float)
    return np.where(p <= 25, 1.0 / np.where(np.isfinite(p), p, 1), 0.0)


def boot(diff, n=2000, seed=0):
    diff = np.asarray(diff, float)
    if len(diff) == 0:
        return (np.nan, np.nan)
    g = np.random.default_rng(seed)
    m = diff[g.integers(0, len(diff), (n, len(diff)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def within_formula(d: Data, K: np.ndarray, valid: np.ndarray, mols) -> dict:
    """The answer's place by K alone among the valid shortlisted candidates of its formula (ties: half against it), and
    the share placed first (no candidate at or above it)."""
    s = d.short.assign(K=K, valid=valid)
    s = s[s.molecule_id.isin(set(mols)) & s.valid]
    a = s[s.accepted].sort_values(["molecule_id", "row"]).groupby("molecule_id").head(1)
    pl, first, n = [], [], []
    by = dict(tuple(s.groupby(["molecule_id", "formula_key"])))
    for _, x in a.iterrows():
        g = by[(x.molecule_id, x.formula_key)]
        if len(g) < 2:
            continue
        others = g[g.row != x.row].K.to_numpy()
        gt, eq = (others > x.K).sum(), (others == x.K).sum()
        pl.append(1 + gt + eq / 2)
        first.append(gt == 0 and eq == 0)
        n.append(len(g))
    return {"molecules": len(pl), "median_place": float(np.median(pl)) if pl else None, "share_first": round(float(np.mean(first)), 3) if pl else None,
            "candidates_median": float(np.median(n)) if n else None}


# ---------------------------------------------------------------------------------------------------------- commands

def dev_molecules(info: pd.DataFrame) -> pd.Index:
    """The development reading's molecules: folds 0 to 4, those the ranker never saw (Public natural products: the
    never-seen; the other two datasets were never trained on)."""
    f = info.fold.astype(str)
    return info.index[f.isin([str(k) for k in range(5)]) & ~info.trained_on.astype(bool)]


def run_dev(names, processes: int, out: Path, datasets=DEV) -> dict:
    variants = {n: VARIANTS[n] for n in names}
    if "default" not in variants:
        variants = {"default": VARIANTS["default"], **variants}
    datas = []
    for ds in datasets:
        info = reading()
        info = info[info.dataset == ds]
        datas.append(Data(ds, molecules=dev_molecules(info)))
    t0 = time.time()
    Ks = compute_K(datas, variants, processes)
    print(f"K computed ({time.time() - t0:.0f} s)", flush=True)
    # the check: the default variant's ana is the captured raw_ana
    checks = {}
    for d in datas:
        valid, K = Ks[d.ds]
        a0 = ana_of(d.short, valid, K[:, 0], EPS)
        checks[d.ds] = float(np.abs(a0 - d.short.raw_ana.to_numpy()).max())
    print(f"default ana against the captured raw_ana, max |diff|: {checks}", flush=True)
    results = {"check_default_ana_max_abs_diff": checks, "variants": {}}
    rows_all = []
    for j, (name, v) in enumerate(variants.items()):
        shorts = []
        for d in datas:
            valid, K = Ks[d.ds]
            shorts.append(d.short.assign(dataset=d.ds, ana_v=ana_of(d.short, valid, K[:, j], v["eps"]),
                                         fold=d.info.fold.reindex(d.short.molecule_id).astype(str).to_numpy(),
                                         fitted=(~d.info.trained_on.astype(bool) & ~d.info.glacier_seen).reindex(d.short.molecule_id).to_numpy(bool)))
        sh = pd.concat(shorts, ignore_index=True)
        first = pd.concat([d.rows[d.rows.accepted].groupby("molecule_id").row.min().rename("first_row").reset_index().assign(dataset=d.ds) for d in datas])
        sh = sh.merge(first, on=["dataset", "molecule_id"], how="left")
        sh["first_accepted"] = sh.row == sh.first_row
        s = comparison_sets(sh[sh.fitted & sh.fold.isin([str(k) for k in range(5)])])
        full = fit(s, "ana_v")
        per_fold = {k: fit(s[s.fold != str(k)], "ana_v") for k in range(5)}
        res = {"variant": v, "fit_all": full, "fit_by_fold": per_fold, "datasets": {}}
        for d, x in zip(datas, shorts):
            within = within_formula(d, Ks[d.ds][1][:, j], Ks[d.ds][0], d.info.index)
            wm = {m: (per_fold[int(f)]["f"], per_fold[int(f)]["l"], per_fold[int(f)]["an"]) for m, f in zip(d.info.index, d.info.fold.astype(str))}
            p = places(d, x.ana_v.to_numpy(), wm).reindex(d.info.index)
            p["dataset"], p["variant"] = d.ds, name
            rows_all.append(p.rename_axis("molecule_id").reset_index())
            res["datasets"][d.ds] = {"within_formula": within}
        results["variants"][name] = res
        print(f"{name}: fit {full}", flush=True)
    pl = pd.concat(rows_all, ignore_index=True)
    pl.to_parquet(out.with_suffix(".places.parquet"), index=False)
    # the shipped weights with the default term: the reproduction of the reading
    rep = {}
    for d in datas:
        valid, K = Ks[d.ds]
        p = places(d, d.short.raw_ana.to_numpy(), {m: (SHIPPED["f"], SHIPPED["l"], SHIPPED["an"]) for m in d.info.index}).reindex(d.info.index)
        for c in ("nolib", "twins", "noref"):
            ref = d.info[f"place_ranker_glacier_fragments_analogues_{c}"]
            both = ref.notna()
            rep[f"{d.ds}:{c}"] = {"molecules": int(len(p)), "same_place": int((p[c][both] == ref[both]).sum()), "compared": int(both.sum()),
                                  "mrr_reading": round(float(rr(ref.fillna(np.inf)).mean()), 4), "mrr_harness": round(float(rr(p[c]).mean()), 4)}
    results["reproduction_with_shipped_weights"] = rep
    print(json.dumps(rep, indent=1), flush=True)
    out.write_text(json.dumps(results, indent=1, default=str) + "\n")
    return results


RECORD = ROOT / "pipeline/results/isomer_rank/analogue_variants.json"
READ_ROWS = [("enveda_natural_products", "noref"), ("enveda_natural_products", "twins"), ("timsbench_plant_standards", "twins"),
             ("public_natural_products", "twins"), ("public_natural_products", "noref")]


def record(rounds: list[Path], out: Path = RECORD) -> dict:
    """The committed record of the development rounds: per variant (its first reading), its definition, its fit (all
    folds and by fold), the answer's place inside its formula by K alone, and per development reading the MRR@25 with
    the paired difference against the default term (both cross-fitted by fold) and its 95 % bootstrap interval."""
    rec = {"what": "variants of the analogue term on the development folds (pipeline/results/isomer_rank/scripts/analogue_variants_read.py)",
           "rounds": [str(p.name) for p in rounds], "readings": [f"{ds} {c}" for ds, c in READ_ROWS],
           "conditions": {"twins": "board-like: the query's library twins hidden", "noref": "every reference spectrum of the molecule hidden"},
           "molecules": "folds 0 to 4; Public natural products: those the ranker never saw (trained_on false)", "variants": {}}
    for p in rounds:
        res = json.loads(p.read_text())
        rec.setdefault("check_default_ana_max_abs_diff", res["check_default_ana_max_abs_diff"])
        rec.setdefault("reproduction_with_shipped_weights", res["reproduction_with_shipped_weights"])
        pl = pd.read_parquet(p.with_suffix(".places.parquet")).rename(columns={"case_id": "molecule_id"})
        base = pl[pl.variant == "default"].set_index(["dataset", "molecule_id"])
        for name, r in res["variants"].items():
            if name in rec["variants"]:
                continue
            x = pl[pl.variant == name].set_index(["dataset", "molecule_id"])
            reads = {}
            for ds, c in READ_ROWS:
                b, v = rr(base.loc[ds][c]), rr(x.loc[ds][c])
                lo, hi = boot(v - b)
                reads[f"{ds} {c}"] = {"molecules": int(len(v)), "mrr": round(float(v.mean()), 4), "difference": round(float((v - b).mean()), 4),
                                      "interval_95": [round(lo, 4), round(hi, 4)], "up": int((v > b).sum()), "down": int((v < b).sum())}
            rec["variants"][name] = {"definition": r["variant"], "fit_all": r["fit_all"], "fit_by_fold": r["fit_by_fold"],
                                     "within_formula": {ds: v["within_formula"] for ds, v in r["datasets"].items()}, "readings": reads, "round": p.name}
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"wrote {out}: {len(rec['variants'])} variants")
    return rec


def summarise(out: Path) -> None:
    res = json.loads(out.read_text())
    pl = pd.read_parquet(out.with_suffix(".places.parquet")).rename(columns={"case_id": "molecule_id"})
    have = set(pl.dataset)
    rows = [(ds, c) for ds, c in [("enveda_natural_products", "noref"), ("enveda_natural_products", "twins"), ("timsbench_plant_standards", "twins"),
            ("public_natural_products", "twins"), ("public_natural_products", "noref")] if ds in have]
    base = pl[pl.variant == "default"].set_index(["dataset", "molecule_id"])
    lines = []
    head = "variant | f, l, an | " + " | ".join(f"{ds.split('_')[0]} {c}" for ds, c in rows) + " | within formula: median place / first (enveda, pnp)"
    lines.append(head)
    for name, r in res["variants"].items():
        x = pl[pl.variant == name].set_index(["dataset", "molecule_id"])
        cells = []
        for ds, c in rows:
            b = rr(base.loc[ds][c])
            v = rr(x.loc[ds][c])
            diff = v - b
            lo, hi = boot(diff)
            cells.append(f"{v.mean():.3f} ({diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}])")
        fa = r["fit_all"]
        wf = r["datasets"]
        wtxt = ", ".join(f"{wf[ds]['within_formula']['median_place']}/{wf[ds]['within_formula']['share_first']}" for ds in ("enveda_natural_products", "public_natural_products") if ds in wf)
        lines.append(f"{name} | {fa['f']}, {fa['l']}, {fa['an']} (ll {fa['mean_log_probability']}) | " + " | ".join(cells) + f" | {wtxt}")
    print("\n".join(lines))


def run_external(name: str, processes: int, dev_json: Path, out: Path) -> dict:
    """The external check, read once: the variant with its weights fitted on every development fold (dev_json's
    fit_all) against the default set as shipped (the reading), board-like (twins hidden), paired by molecule."""
    dev = json.loads(dev_json.read_text())
    if name not in dev["variants"]:
        raise SystemExit(f"{name} was not read on the development folds ({dev_json})")
    w = dev["variants"][name]["fit_all"]
    variants = {"default": VARIANTS["default"], name: VARIANTS[name]}
    if dev["variants"][name].get("definition", dev["variants"][name].get("variant")) != VARIANTS[name]:
        raise SystemExit(f"{dev_json}: {name} was read with another definition than this script's")
    res = {"variant": name, "definition": variants[name], "weights": {k: w[k] for k in ("f", "l", "an")}, "shipped": SHIPPED, "datasets": {}}
    lines = []
    for ds in EXTERNAL:
        d = Data(ds)
        Ks = compute_K([d], variants, processes)
        valid, K = Ks[ds]
        a0 = ana_of(d.short, valid, K[:, 0], EPS)
        check = float(np.abs(a0 - d.short.raw_ana.to_numpy()).max())
        base = places(d, d.short.raw_ana.to_numpy(), {m: (SHIPPED["f"], SHIPPED["l"], SHIPPED["an"]) for m in d.info.index}).reindex(d.info.index)
        var = places(d, ana_of(d.short, valid, K[:, 1], variants[name]["eps"]), {m: (w["f"], w["l"], w["an"]) for m in d.info.index}).reindex(d.info.index)
        ref = d.info["place_ranker_glacier_fragments_analogues_twins"]
        both = ref.notna()
        info = d.info
        stratum = ~info.trained_on.astype(bool) & info.reachable.astype(bool) & (info.n_target_references_surviving.fillna(0) == 0)
        sets = {"key row: never seen, no reference spectrum left, annotated answer": stratum & ~info.pubchem_only.astype(bool),
                "PubChem-only answers of the same stratum": stratum & info.pubchem_only.astype(bool),
                "the whole stratum": stratum, "the whole dataset": pd.Series(True, index=info.index)}
        rows = {}
        for label, m in sets.items():
            b, v = rr(base.twins[m.to_numpy()]), rr(var.twins[m.to_numpy()])
            diff = v - b
            lo, hi = boot(diff)
            rows[label] = {"molecules": int(m.sum()), "default": round(float(b.mean()), 4), "variant": round(float(v.mean()), 4),
                           "difference": round(float(diff.mean()), 4), "interval_95": [round(lo, 4), round(hi, 4)],
                           "up": int((diff > 0).sum()), "down": int((diff < 0).sum())}
            lines.append(f"{ds} | {label} | {m.sum()} | {b.mean():.3f} -> {v.mean():.3f} | {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | {(diff > 0).sum()} up, {(diff < 0).sum()} down")
        res["datasets"][ds] = {"check_default_ana_max_abs_diff": check,
                               "reproduction": {"same_place": int((base.twins[both] == ref[both]).sum()), "compared": int(both.sum()),
                                                "mrr_reading": round(float(rr(ref.fillna(np.inf)).mean()), 4), "mrr_harness": round(float(rr(base.twins).mean()), 4)},
                               "board_like": rows}
        print(json.dumps(res["datasets"][ds]["reproduction"]), f"default ana check {check}", flush=True)
    out.write_text(json.dumps(res, indent=1, default=str) + "\n")
    print("\n".join(lines))
    return res


NEW_SET = "ranker-glacier-fragments-analogues-substructure"
FROM_SET = "ranker-glacier-fragments-analogues"
FORM_OF = {"sub5_top3": {"substructure": 5, "pool": "top3", "modes": "pooled"}}  # the harness's variant: the stage's analogue_form


def write_set(name: str, dev_json: Path) -> Path:
    """The weight set of the chosen variant: the default set's block with f, l and an fitted again on the development
    folds (dev_json's fit_all: fit.py's rule around GLACIER's term, reproduced by this harness for the default set to
    the fourth decimal) and the variant's analogue_form; nothing typed."""
    from pipeline.isomer_rank import analogue_term as AT
    from pipeline.isomer_rank import weights as W
    from pipeline.formula_to_isomer.index import git_commit
    dev = json.loads(Path(dev_json).read_text())
    r = dev["variants"][name]
    r = {**r, "variant": r.get("variant", r.get("definition"))}
    if r["variant"] != VARIANTS[name]:
        raise SystemExit(f"{dev_json}: {name} was read with another definition than this script's")
    if dev["variants"]["default"]["fit_all"]["f"] != SHIPPED["f"] or dev["variants"]["default"]["fit_all"]["an"] != SHIPPED["an"]:
        raise SystemExit(f"{dev_json}: the default set's fit does not reproduce the shipped weights")
    form = AT.check_form(FORM_OF[name])
    base = json.loads(W.set_file(FROM_SET).read_text())
    fa = r["fit_all"]
    block = {k: v for k, v in base.items() if k != "provenance"}
    block.update({"f": fa["f"], "l": fa["l"], "an": fa["an"], "analogue_form": form})
    folds = r["fit_by_fold"]
    block["provenance"] = {
        "fitted_by": "pipeline/results/isomer_rank/scripts/analogue_variants_read.py dev (f, l and an together around GLACIER's term, as fit.py --fit fragments "
                     "--glacier-runs fits them; c and GLACIER's setting are ranker-glacier's, held)",
        "written_by": f"pipeline/results/isomer_rank/scripts/analogue_variants_read.py write-set {name} (from the record: nothing fitted, no number typed)",
        "record": str(Path(dev_json).resolve().relative_to(ROOT)) if Path(dev_json).resolve().is_relative_to(ROOT) else str(dev_json), "date": time.strftime("%Y-%m-%d"), "git_commit": git_commit(),
        "extends_the_default": f"{FROM_SET} with another form of the analogue term (analogue_form) and its own f, l and an",
        "variant": name, "page": "pipeline/results/isomer_rank/analogue_variants.md",
        "sets": [f"evaluation:{ds}" for ds in DEV],
        "molecules": "the natural-product development datasets' molecules of folds 0 to 4 that neither the ranker nor GLACIER saw, whose answer is in the "
                     "shortlist with at least one other candidate of its formula and class",
        "comparison_sets": fa["sets"], "l2": L2, "mean_log_probability_of_the_answer_within_its_set": fa["mean_log_probability"],
        "spread_between_folds": {k: {"min": min(f[k] for f in folds.values()), "max": max(f[k] for f in folds.values())} for k in ("f", "l", "an")},
        "decision": "a candidate set, not the default: proposed by the experiment of 17 November 2026"}
    path = W.set_file(NEW_SET)
    path.write_text(json.dumps(block, indent=1) + "\n")
    print(f"wrote {path}: f {fa['f']}, l {fa['l']}, an {fa['an']}, analogue_form {form}")
    return path


def check_stage(ds: str, run: Path, name: str, dev_json: Path) -> dict:
    """The stage's run of the new set (library off, the analogue search hiding each molecule's own spectra) against
    this harness's order of the same variant and weights: the same first 100 keys, rank by rank, per molecule."""
    dev = json.loads(Path(dev_json).read_text())
    w = dev["variants"][name]["fit_all"]
    d = Data(ds)
    Ks = compute_K([d], {name: VARIANTS[name]}, 5)
    valid, K = Ks[ds]
    ana = ana_of(d.short, valid, K[:, 0], VARIANTS[name]["eps"])
    r = d.rows
    total = r.total.to_numpy().copy()
    s = d.short
    total[np.flatnonzero(r.shortlisted.to_numpy())] = ((s.prior + s.formula + s.spectral + s.simulated).to_numpy() + w["f"] * s.raw_frag.to_numpy()
                                                       + w["l"] * s.raw_loss.to_numpy() + w["an"] * ana)
    mol = pd.factorize(r.molecule_id)[0]
    o = np.lexsort((r.row.to_numpy(), r.formula_rank.to_numpy(), -total, mol))
    h = pd.DataFrame({"molecule_id": r.molecule_id.to_numpy()[o], "key": r.key.to_numpy()[o], "score": total[o]})
    h["rank"] = h.groupby("molecule_id").cumcount() + 1
    h = h[h["rank"] <= 100]
    st = pq.read_table(run / "ranked.parquet", columns=["molecule_id", "rank", "key", "score", "analogue"]).to_pandas()
    j = st.merge(h, on=["molecule_id", "rank"], how="outer", suffixes=("_stage", "_harness"), indicator=True)
    same = (j._merge == "both") & (j.key_stage == j.key_harness)
    out = {"dataset": ds, "rows_stage": int(len(st)), "rows_harness": int(len(h)), "same_key_at_each_rank": int(same.sum()),
           "molecules_identical_first_100": int(j.assign(s=same).groupby("molecule_id").s.all().sum()), "molecules": int(st.molecule_id.nunique()),
           "max_abs_score_difference": float(np.abs(j.score_stage - j.score_harness)[same].max())}
    print(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    d = sub.add_parser("dev")
    d.add_argument("--variants", nargs="*", default=list(VARIANTS))
    d.add_argument("--processes", type=int, default=5)
    d.add_argument("--datasets", nargs="*", default=list(DEV))
    d.add_argument("--out", default=str(CAPTURED / "dev.json"))
    e = sub.add_parser("external")
    e.add_argument("--variant", required=True)
    e.add_argument("--processes", type=int, default=5)
    e.add_argument("--dev", default=str(RECORD))
    e.add_argument("--out", default=str(CAPTURED / "external.json"))
    ws = sub.add_parser("write-set")
    ws.add_argument("variant")
    ws.add_argument("--dev", default=str(RECORD))
    cs = sub.add_parser("check-stage")
    cs.add_argument("dataset")
    cs.add_argument("run")
    cs.add_argument("--variant", default="sub5_top3")
    cs.add_argument("--dev", default=str(RECORD))
    rc = sub.add_parser("record")
    rc.add_argument("rounds", nargs="+")
    s = sub.add_parser("summary")
    s.add_argument("--out", default=str(CAPTURED / "dev.json"))
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if a.command == "dev":
        run_dev(a.variants, a.processes, Path(a.out), tuple(a.datasets))
        summarise(Path(a.out))
    elif a.command == "external":
        run_external(a.variant, a.processes, Path(a.dev), Path(a.out))
    elif a.command == "record":
        record([Path(x) for x in a.rounds])
    elif a.command == "write-set":
        write_set(a.variant, Path(a.dev))
    elif a.command == "check-stage":
        check_stage(a.dataset, Path(a.run), a.variant, Path(a.dev))
    elif a.command == "summary":
        summarise(Path(a.out))


if __name__ == "__main__":
    main()
