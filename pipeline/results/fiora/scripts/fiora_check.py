"""FIORA checked as a forward model the way GLACIER was (11 November 2026).

The question: is FIORA's simulated spectrum of a structure good enough, in negative mode, to make training spectra
for structures that have no measured spectrum? GLACIER, the simulator already measured here, was trained on [M+H]+ and
[M+Na]+ only; FIORA OS v1.0.0 (github.com/BAMeScience/fiora, MIT; trained on MSnLib v7 only) is the one eligible model
trained on [M-H]-.

The read is the archived one (legacy: results/rankers/glacier2/README.md, "The adduct read"; rankers/glacier2/policy.py),
on the same molecules, candidates, spectra and cosine:

- A molecule's class-2 candidate list (build/merge/rerank_t<tier>_top300.parquet, the first 100): the answer and its
  first 9 rivals of the same heavy-atom composition, in the list's order.
- Every query spectrum of the family (build/benchmark/tier<tier>_queries.parquet, already cleaned) is compared with
  each candidate's simulation below the same cut: the matched-peak cosine on sqrt intensities (0.01 Da or 15 ppm).
- A candidate's value is the mean over the spectra; the molecule's reading is the answer's AUC within the group (the
  share of rivals it beats, ties a half; 0.5 is chance) and whether it is first. Means over molecules, 2,000 bootstrap
  resamples, seed 0. Settings are paired: a molecule counts where every setting gives the answer and a rival a value.

Sets: (a) the tier-2 molecules GLACIER never trained on (build/rankers/regroup/dev_glacier_clean.txt), Orbitrap and
QTOF spectra; (b) the test-like tier-1 molecules (slices np and tb, timsTOF), without the held-out final slice
(legacy-pipeline/benchmark/frozen/final_slice_t1.txt), which is never read. A molecule is "seen by FIORA" when its key
has a pluskal_ms2 (MSnLib) row in the cleaned table: MSnLib v8 there, v7 in FIORA's training, so the flag is cautious.

Families: N, the negative spectra ([M-H]-, formate, chloride, [M-H2O-H]-) against the [M-H]- simulation below the
[M-H]- ion; H ([M+H]+, and [M+NH4]+ and the water losses as its proxies) against the [M+H]+ simulation.

Settings: `glacier35`, GLACIER's stored simulations at 35 eV (build/rankers/glacier/sim_cache; negative mode as the
[M+H]+ simulation moved by -2 protons, the archived choice); FIORA at a fixed energy of 20, 35 and 60 (`fiora20`,
`fiora35`, `fiora60`), the three summed (`fiora_sum`), and at each spectrum's own energy (`fiora_spec`). FIORA's energy
input is on the scale its training library records, a normalised collision energy (`scale` below measures that), so a
spectrum's eV is converted back: NCE = eV x 500 / precursor m/z, rounded to 5, kept within 10 to 80, 35 where none.

Written before any reading. The primary reading is the N family on the molecules of (a) that FIORA did not see,
`fiora35` against `glacier35` (the same fixed-energy policy for both, nothing chosen on the result). FIORA passes the
check if its mean AUC there is at least GLACIER's (the archived 0.70) with the paired interval not below zero. The
other settings, the H family, set (b) and the molecules FIORA saw are reported, not deciding.

Run with FIORA's own environment (build/fiora/venv; FIORA's pinned versions), never the project's:

  build/fiora/venv/bin/python -I pipeline/results/fiora/scripts/fiora_check.py selftest
  build/fiora/venv/bin/python -I pipeline/results/fiora/scripts/fiora_check.py scale
  build/fiora/venv/bin/python -I pipeline/results/fiora/scripts/fiora_check.py read --processes 16
  build/fiora/venv/bin/python -I pipeline/results/fiora/scripts/fiora_check.py energy   # added after the read: how FIORA responds to the energy

FIORA's code is imported from build/fiora/downloads/fiora_repo (read in full before it ran) and its weights are loaded
by its own `load_from_state_dict` (torch.load, weights_only=True). peaks_of, cosine, auc_top1 and the bootstrap are
copies of the archive's (predict/scorers/glacier2/_scorer.py, predict/scorers/glacier/_scorer.py,
rankers/glacier2/policy.py), so that the numbers compare.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
BUILD = ROOT / "build" / "fiora"
RESULTS = ROOT / "pipeline" / "results" / "fiora"
FIORA_REPO = BUILD / "downloads" / "fiora_repo"
MODEL = FIORA_REPO / "fiora" / "resources" / "models" / "fiora_OS_v1.0.0.pt"
STATE_SHA256 = "83221e187991f116a8aed1bf272dd656cf31721a177dcbb0239f414c8df31a0e"
SIM_CACHE = BUILD / "sim_cache"
GLACIER_CACHE = ROOT / "build" / "rankers" / "glacier" / "sim_cache"
CLEAN_IDS = ROOT / "build" / "rankers" / "regroup" / "dev_glacier_clean.txt"
FINAL_SLICE = ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt"
COMBINED = ROOT / "build" / "clean" / "combined.parquet"
POOL = ROOT / "build" / "pool" / "pool.parquet"

# clean/adducts.py
PROTON, NH4, CL, HCOOH = 1.007276, 18.033823, 34.969402, 46.005479
# predict/scorers/glacier2/_scorer.py and predict/scorers/glacier/_scorer.py (the archive)
FAMILY = {"[M+H]+": "H", "[M+NH4]+": "H", "[M-H2O+H]+": "H", "[M-2H2O+H]+": "H",
          "[M-H]-": "N", "[M+CH2O2-H]-": "N", "[M+Cl]-": "N", "[M-H2O-H]-": "N"}
ION_LOSS = {"[M+NH4]+": NH4 - PROTON, "[M+CH2O2-H]-": HCOOH, "[M+Cl]-": CL + PROTON}
TOL_DA, TOL_PPM = 0.01, 15.0
FLOOR, MEASURED_TOP, SIMULATED_TOP, BELOW_PRECURSOR = 0.005, 60, 100, 1.5
GLACIER_EV = 35.0
FIORA_ADDUCT = {"N": "[M-H]-", "H": "[M+H]+"}
FIXED = (20.0, 35.0, 60.0)
FALLBACK_NCE, ROUND_NCE, NCE_RANGE = 35.0, 5.0, (10.0, 80.0)
G, RIVALS, BOOT, SEED = 100, 9, 2000, 0
SETS = {"a": (2, "tier-2 molecules GLACIER never trained on (Orbitrap and QTOF spectra)"),
        "b": (1, "test-like tier-1 molecules, slices np and tb (timsTOF), final slice excluded")}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# The archive's comparison, copied

def peaks_of(mz, it, precursor_mz, adduct):
    """A cleaned row's peaks as the archive compares them: at or above FLOOR of the base peak, at or below the cut
    (the compared ion minus BELOW_PRECURSOR), the MEASURED_TOP strongest; (cut, mz, unit sqrt weights)."""
    if adduct not in FAMILY or precursor_mz is None or not np.isfinite(precursor_mz) or mz is None or len(mz) == 0:
        return None
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o] / it.max()
    cut = float(precursor_mz) - ION_LOSS.get(adduct, 0.0) - BELOW_PRECURSOR
    keep = (it >= FLOOR) & (mz <= cut)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return None
    if len(mz) > MEASURED_TOP:
        o = np.sort(np.argsort(-it, kind="stable")[:MEASURED_TOP])
        mz, it = mz[o], it[o]
    w = np.sqrt(it)
    return cut, mz, w / np.linalg.norm(w)


def cosine(cut: float, mmz: np.ndarray, mw: np.ndarray, smz: np.ndarray, sit: np.ndarray) -> float:
    """The matched-peak cosine of a measured spectrum and a simulation (sqrt intensities, one-to-one greedy matching)."""
    keep = smz <= cut
    smz, sit = smz[keep], sit[keep]
    if len(smz) > SIMULATED_TOP:
        o = np.sort(np.argsort(-sit, kind="stable")[:SIMULATED_TOP])
        smz, sit = smz[o], sit[o]
    b = np.sqrt(np.clip(sit, 0, None))
    nb = np.linalg.norm(b)
    if len(b) == 0 or nb == 0:
        return 0.0
    tol = np.maximum(TOL_DA, TOL_PPM * 1e-6 * mmz)
    lo = np.searchsorted(smz, mmz - tol, "left")
    hi = np.searchsorted(smz, mmz + tol, "right")
    cnt = hi - lo
    if cnt.sum() == 0:
        return 0.0
    i = np.repeat(np.arange(len(mmz)), cnt)
    j = np.concatenate([np.arange(x, y) for x, y in zip(lo, hi) if y > x])
    prod = mw[i] * b[j]
    o = np.lexsort((j, i, -prod))
    used_i, used_j, s = np.zeros(len(mmz), bool), np.zeros(len(b), bool), 0.0
    for k in o:
        if not used_i[i[k]] and not used_j[j[k]]:
            used_i[i[k]] = used_j[j[k]] = True
            s += prod[k]
    return float(s / nb)


def summed(sims: list) -> tuple[np.ndarray, np.ndarray]:
    """Simulations at several energies summed: each scaled to its own base peak, intensities added per 0.01 Da bin."""
    sims = [s for s in sims if s is not None and len(s[0])]
    if not sims:
        return np.zeros(0), np.zeros(0)
    mz = np.concatenate([s[0] for s in sims])
    it = np.concatenate([s[1] / s[1].max() for s in sims])
    b = np.floor(mz * (149999 / 1500.0)).astype(np.int64)
    o = np.lexsort((-it, b))
    b, mz, it = b[o], mz[o], it[o]
    first = np.r_[True, b[1:] != b[:-1]]
    tot = np.add.reduceat(it, np.flatnonzero(first))
    return mz[first], tot


def auc_top1(v: np.ndarray):
    if np.isnan(v[0]):
        return None
    r = v[1:][~np.isnan(v[1:])]
    if len(r) == 0:
        return None
    return float(np.mean((v[0] > r) + 0.5 * (v[0] == r))), float(v[0] > r.max())


def boot_mean(x: np.ndarray) -> list[float]:
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(x), (BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def energy_list(ev) -> tuple[float, ...]:
    if ev is None:
        return ()
    out = []
    for v in list(np.atleast_1d(np.asarray(ev, dtype=object))):
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(f) and f >= 0:
            out.append(f)
    return tuple(out)


def spec_nce(ev, precursor_mz: float) -> float:
    """A spectrum's own energy on FIORA's scale: the mean of its eV list turned back into a normalised energy."""
    e = energy_list(ev)
    if not e or not np.isfinite(precursor_mz) or precursor_mz <= 0:
        return FALLBACK_NCE
    nce = float(np.mean(e)) * 500.0 / float(precursor_mz)
    nce = ROUND_NCE * np.floor(nce / ROUND_NCE + 0.5)
    return float(min(max(nce, NCE_RANGE[0]), NCE_RANGE[1]))


# ---------------------------------------------------------------------------------------------------------------------
# FIORA

_W: dict = {}


def _init(repo: str, model_path: str) -> None:
    import torch
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
    from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
    from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
    from fiora.GNN.FioraModel import FioraModel
    from fiora.MOL.Metabolite import Metabolite
    from fiora.MS.SimulationFramework import SimulationFramework
    model = FioraModel.load_from_state_dict(model_path)  # params JSON + state dict, torch.load(weights_only=True)
    model.eval()
    sets = model.model_params.get("setup_features_categorical_set")
    # fiora/cli/predict.py, build_metabolites
    setup = CovariateFeatureEncoder(feature_list=["collision_energy", "molecular_weight", "precursor_mode", "instrument", "element_composition"],
                                    sets_overwrite=sets)
    rt = CovariateFeatureEncoder(feature_list=["molecular_weight", "precursor_mode", "instrument"], sets_overwrite=sets)
    setup.normalize_features["collision_energy"]["max"] = 100.0
    setup.normalize_features["molecular_weight"]["max"] = 1000.0
    rt.normalize_features["molecular_weight"]["max"] = 1000.0
    _W.update(torch=torch, model=model, fw=SimulationFramework(None, dev="cpu"), Metabolite=Metabolite, setup=setup, rt=rt,
              node=AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"]),
              bond=BondFeatureEncoder(feature_list=["bond_type", "ring_type"]))


def _simulate(task: tuple) -> list:
    """(smiles, [(adduct, energy), ...]) -> [(smiles, adduct, energy, mz, intensity, error)], as fiora-predict does it."""
    smiles, conds = task
    w = _W
    try:
        m = w["Metabolite"](smiles)
        m.create_molecular_structure_graph()
        m.compute_graph_attributes(w["node"], w["bond"])
        out, fragmented = [], False
        for adduct, ce in conds:
            m.add_metadata({"name": "x", "collision_energy": float(ce), "instrument": "HCD", "precursor_mode": adduct}, w["setup"], w["rt"])
            if not fragmented:
                m.fragment_MOL(depth=1)
                fragmented = True
            with w["torch"].no_grad():
                st = w["fw"].simulate_and_score(m, w["model"], "compiled_probsALL", query_peaks=None, min_intensity=0.001)
            pk = st["sim_peaks"]
            o = np.argsort(np.asarray(pk["mz"], np.float64), kind="stable")
            out.append((smiles, adduct, float(ce), [float(pk["mz"][k]) for k in o], [float(pk["intensity"][k]) for k in o], ""))
        return out
    except Exception as e:  # noqa: BLE001  a structure FIORA cannot read or fragment has no simulation
        return [(smiles, a, float(c), [], [], f"{type(e).__name__}: {e}"[:200]) for a, c in conds]


class Sims:
    """FIORA's simulations by (SMILES, adduct, energy), kept in parquet shards under build/fiora/sim_cache."""

    def __init__(self):
        self.sims, self.errors = {}, {}
        SIM_CACHE.mkdir(parents=True, exist_ok=True)
        for p in sorted(SIM_CACHE.glob("part-*.parquet")):
            for r in pd.read_parquet(p).itertuples(index=False):
                self._put(r.smiles, r.adduct, r.energy, r.mz, r.intensity, r.error)

    def _put(self, smiles, adduct, energy, mz, it, error):
        k = (smiles, adduct, float(energy))
        if error:
            self.errors[k] = error
            self.sims[k] = None
        else:
            self.sims[k] = (np.asarray(mz, np.float64), np.asarray(it, np.float64))

    def get(self, smiles, adduct, energy):
        return self.sims.get((smiles, adduct, float(energy)))

    def ensure(self, wanted: set, processes: int) -> dict:
        todo: dict = {}
        for s, a, e in sorted(k for k in wanted if k not in self.sims):
            todo.setdefault(s, []).append((a, e))
        made, t0 = 0, time.time()
        if todo:
            import multiprocessing as mp
            log(f"FIORA: {sum(len(v) for v in todo.values()):,} simulations of {len(todo):,} structures on {processes} processes")
            rows = []
            with mp.get_context("spawn").Pool(processes, initializer=_init, initargs=(str(FIORA_REPO), str(MODEL))) as pool:
                for n, res in enumerate(pool.imap_unordered(_simulate, list(todo.items()), chunksize=8), 1):
                    rows += res
                    if n % 2000 == 0:
                        log(f"  {n:,} of {len(todo):,} structures ({time.time() - t0:.0f} s)")
            made = len(rows)
            df = pd.DataFrame(rows, columns=["smiles", "adduct", "energy", "mz", "intensity", "error"])
            part = SIM_CACHE / f"part-{len(list(SIM_CACHE.glob('part-*.parquet'))):05d}.parquet"
            df.to_parquet(part, index=False)
            for r in rows:
                self._put(*r)
        return {"simulations_made": made, "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------------------------------------------------
# The inputs

def read_ids(path: Path) -> set[str]:
    return {x.strip() for x in path.read_text().splitlines() if x.strip() and not x.startswith("#")}


def msnlib_keys() -> set[str]:
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    t = ds.dataset(COMBINED).to_table(columns=["molecule_key"], filter=pc.field("ingest_lib") == "pluskal_ms2")
    return set(t["molecule_key"].to_pylist())


def key_smiles(tier: int, keys: set[str]) -> dict[str, str]:
    """Candidate key -> the pool's SMILES, through the archive's caches (the strings GLACIER's cache is keyed by)."""
    out: dict[str, str] = {}
    for p in (ROOT / "build" / "rankers" / "_common" / "key_smiles.parquet", ROOT / "build" / "rankers" / "scope" / f"key_smiles_t{tier}_top300.parquet"):
        if p.exists():
            df = pd.read_parquet(p)
            k, s = df.columns[0], df.columns[1]
            df = df[df[k].isin(keys)]
            out.update(zip(df[k], df[s]))
    missing = sorted(keys - set(out))
    if missing:
        import pyarrow.parquet as pq
        t = pq.read_table(POOL, columns=["molecule_key", "smiles"], filters=[("molecule_key", "in", missing)]).to_pandas()
        out.update(zip(t["molecule_key"], t["smiles"]))
    return out


def load_set(name: str, seen: set[str]) -> dict:
    """The set's molecules: the answer and its rivals (SMILES), the query rows by family, and the flags."""
    tier, _ = SETS[name]
    ans = pd.read_parquet(ROOT / "build" / "benchmark" / f"tier{tier}_answers.parquet", columns=["molecule_id", "molecule_key", "slice"])
    ans["molecule_id"] = ans["molecule_id"].astype(str)
    glacier_clean = read_ids(CLEAN_IDS)
    if name == "a":
        ids = set(ans["molecule_id"]) & glacier_clean
    else:
        final = read_ids(FINAL_SLICE)
        ids = set(ans.loc[ans["slice"].isin(["np", "tb"]), "molecule_id"]) - final
        assert not ids & final
    d = pd.read_parquet(ROOT / "build" / "merge" / f"rerank_t{tier}_top300.parquet",
                        columns=["condition", "molecule_id", "candidate_key", "position", "composition", "is_answer"],
                        filters=[("condition", "==", "class2"), ("position", "<=", G)])
    d["molecule_id"] = d["molecule_id"].astype(str)
    d = d[d["molecule_id"].isin(ids)].sort_values(["molecule_id", "position"])
    grp = []
    for mid, x in d.groupby("molecule_id", sort=True):
        a = x[x["is_answer"]]
        if a.empty or not isinstance(a["composition"].iloc[0], str):
            continue
        riv = x[(x["composition"] == a["composition"].iloc[0]) & ~x["is_answer"]].head(RIVALS)
        if riv.empty:
            continue
        grp.append((mid, [a["candidate_key"].iloc[0]] + list(riv["candidate_key"])))
    smiles = key_smiles(tier, {k for _, ks in grp for k in ks})
    q = pd.read_parquet(ROOT / "build" / "benchmark" / f"tier{tier}_queries.parquet")
    q["molecule_id"] = q["molecule_id"].astype(str)
    rows = {mid: g.reset_index(drop=True) for mid, g in q.groupby("molecule_id", sort=False)}
    meta = pd.read_parquet(ROOT / "build" / "benchmark" / f"tier{tier}_meta.parquet", columns=["spectrum_id", "instrument_class"])
    inst = dict(zip(meta["spectrum_id"], meta["instrument_class"]))
    key_of = dict(zip(ans["molecule_id"], ans["molecule_key"]))
    mols, lost = {}, 0
    for mid, ks in grp:
        if ks[0] not in smiles:
            lost += 1
            continue
        sm = [smiles[k] for k in ks if k in smiles]
        r = rows.get(mid)
        if r is None or len(sm) < 2:
            continue
        spectra = []
        for mz, it, p, ad, ev, sid in zip(r["ms2_mzs"], r["ms2_normalized_intensities"], r["precursor_mz"], r["adduct"], r["collision_energy_ev"], r["spectrum_id"]):
            fam = FAMILY.get(ad) if isinstance(ad, str) else None
            if fam is None:
                continue
            pk = peaks_of(mz, it, p, ad)
            if pk is not None:
                spectra.append({"family": fam, "adduct": ad, "cut": pk[0], "mz": pk[1], "w": pk[2], "nce": spec_nce(ev, p),
                                "has_energy": len(energy_list(ev)) > 0, "instrument": inst.get(sid, "?")})
        if spectra:
            mols[mid] = {"smiles": sm, "spectra": spectra, "fiora_seen": key_of.get(mid) in seen, "glacier_clean": mid in glacier_clean}
    log(f"set {name}: {len(ids):,} molecules, {len(grp):,} with the answer and a same-composition rival in the first {G}, "
        f"{len(mols):,} with comparable spectra ({lost} answers without a SMILES)")
    return mols


def glacier_sims(wanted: set[str]) -> dict:
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    import pyarrow as pa
    t = ds.dataset(sorted(str(p) for p in GLACIER_CACHE.glob("part-*.parquet"))).to_table(
        filter=(pc.field("adduct") == "[M+H]+") & (pc.field("energy") == GLACIER_EV) & pc.field("smiles").isin(pa.array(sorted(wanted))))
    out = {}
    for s, mz, it in zip(t["smiles"].to_pylist(), t["mz"].to_pylist(), t["intensity"].to_pylist()):
        out[s] = (np.asarray(mz, np.float64), np.asarray(it, np.float64))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The read

SETTINGS = ("glacier35", "fiora20", "fiora35", "fiora60", "fiora_sum", "fiora_spec")


def candidate_values(mol: dict, family: str, fiora: Sims, glacier: dict, spectrum_filter=None) -> dict[str, np.ndarray]:
    """setting -> the candidates' values (the mean cosine over the family's spectra; NaN without a simulation)."""
    sps = [s for s in mol["spectra"] if s["family"] == family and (spectrum_filter is None or spectrum_filter(s))]
    if not sps:
        return {}
    ad = FIORA_ADDUCT[family]
    shift = -2 * PROTON if family == "N" else 0.0
    out = {st: np.full(len(mol["smiles"]), np.nan) for st in SETTINGS}
    for c, sm in enumerate(mol["smiles"]):
        g = glacier.get(sm)
        if g is not None:
            out["glacier35"][c] = float(np.mean([cosine(s["cut"], s["mz"], s["w"], g[0] + shift, g[1]) for s in sps]))
        fixed = {e: fiora.get(sm, ad, e) for e in FIXED}
        for e in FIXED:
            f = fixed[e]
            if f is not None:
                out[f"fiora{e:.0f}"][c] = float(np.mean([cosine(s["cut"], s["mz"], s["w"], f[0], f[1]) for s in sps]))
        if all(f is not None for f in fixed.values()):
            smz, sit = summed(list(fixed.values()))
            out["fiora_sum"][c] = float(np.mean([cosine(s["cut"], s["mz"], s["w"], smz, sit) for s in sps]))
        own = [fiora.get(sm, ad, s["nce"]) for s in sps]
        if all(f is not None for f in own):
            out["fiora_spec"][c] = float(np.mean([cosine(s["cut"], s["mz"], s["w"], f[0], f[1]) for s, f in zip(sps, own)]))
    return out


def summarise(per: dict[str, dict], base: str = "glacier35", settings=SETTINGS) -> dict:
    """per[setting][molecule] = (auc, top1): the paired summary over the molecules every setting has."""
    have = [set(per.get(s, {})) for s in settings]
    common = sorted(set.intersection(*have)) if have else []
    doc = {"molecules": len(common), "settings": {}}
    if not common:
        return doc
    arr = {s: np.array([per[s][m] for m in common]) for s in settings}
    for s, a in arr.items():
        d = {"auc": round(float(a[:, 0].mean()), 4), "auc_ci": boot_mean(a[:, 0]), "top1": round(float(a[:, 1].mean()), 4)}
        if s != base and base in arr:
            diff = a[:, 0] - arr[base][:, 0]
            d["auc_minus_" + base] = round(float(diff.mean()), 4)
            d["auc_minus_" + base + "_ci"] = boot_mean(diff)
        doc["settings"][s] = d
    return doc


def read_family(mols: dict, family: str, fiora: Sims, glacier: dict) -> dict:
    def per_of(spectrum_filter=None, keep=None) -> dict:
        per = {s: {} for s in SETTINGS}
        for mid, mol in mols.items():
            if keep is not None and not keep(mol):
                continue
            for st, v in candidate_values(mol, family, fiora, glacier, spectrum_filter).items():
                r = auc_top1(v)
                if r is not None:
                    per[st][mid] = r
        return per

    per = per_of()
    doc = {"all": summarise(per),
           "fiora_unseen": summarise({s: {m: v for m, v in d.items() if not mols[m]["fiora_seen"]} for s, d in per.items()}),
           "fiora_seen": summarise({s: {m: v for m, v in d.items() if mols[m]["fiora_seen"]} for s, d in per.items()}),
           "neither_trained_on": summarise({s: {m: v for m, v in d.items() if not mols[m]["fiora_seen"] and mols[m]["glacier_clean"]} for s, d in per.items()}),
           "glacier_alone": summarise({"glacier35": per["glacier35"]}, settings=("glacier35",))}
    direct = FIORA_ADDUCT[family]
    doc["direct_adduct_only"] = {"adduct": direct, "fiora_unseen": summarise(per_of(lambda s: s["adduct"] == direct, lambda m: not m["fiora_seen"]))}
    doc["with_energy_listed"] = {"all": summarise(per_of(lambda s: s["has_energy"])),
                                 "fiora_unseen": summarise(per_of(lambda s: s["has_energy"], lambda m: not m["fiora_seen"]))}
    doc["by_instrument_fiora_unseen"] = {}
    for inst in sorted({s["instrument"] for m in mols.values() for s in m["spectra"] if s["family"] == family}):
        doc["by_instrument_fiora_unseen"][inst] = summarise(per_of(lambda s, i=inst: s["instrument"] == i, lambda m: not m["fiora_seen"]))
    got = [fiora.get(sm, direct, 35.0) for m in mols.values() for sm in m["smiles"]]
    sizes = [len(f[0]) for f in got if f is not None]
    doc["fiora35_peaks_per_simulation_median"] = float(np.median(sizes)) if sizes else None
    return doc


def cmd_read(args) -> None:
    t0 = time.time()
    seen = msnlib_keys()
    log(f"MSnLib (pluskal_ms2) molecules in the cleaned table: {len(seen):,}")
    sets = {name: load_set(name, seen) for name in args.sets}
    wanted, structures = set(), set()
    for mols in sets.values():
        for mol in mols.values():
            fams = {s["family"] for s in mol["spectra"]}
            for sm in mol["smiles"]:
                structures.add(sm)
                for fam in fams:
                    for e in FIXED:
                        wanted.add((sm, FIORA_ADDUCT[fam], e))
                    for s in mol["spectra"]:
                        if s["family"] == fam:
                            wanted.add((sm, FIORA_ADDUCT[fam], s["nce"]))
    fiora = Sims()
    made = fiora.ensure(wanted, args.processes)
    failed = sorted({k[0] for k in wanted if fiora.sims.get(k) is None})
    log(f"FIORA: {len(wanted):,} simulations wanted, {made['simulations_made']:,} made now ({made['seconds']} s); {len(failed)} of {len(structures):,} structures failed")
    glacier = glacier_sims(structures)
    log(f"GLACIER: {len(glacier):,} of {len(structures):,} structures have a stored [M+H]+ simulation at {GLACIER_EV:.0f} eV")
    doc = {"what": "FIORA OS v1.0.0 beside GLACIER as a forward model: the answer's AUC among same-composition rivals",
           "written": time.strftime("%Y-%m-%d %H:%M"), "git_commit": git_commit(), "fiora": fiora_provenance(),
           "constants": {"G": G, "rivals": RIVALS, "boot": BOOT, "seed": SEED, "fixed_energies": FIXED, "glacier_ev": GLACIER_EV,
                         "tol_da": TOL_DA, "tol_ppm": TOL_PPM, "below_precursor": BELOW_PRECURSOR},
           "msnlib_molecules": len(seen), "fiora_simulations": {"wanted": len(wanted), **made, "structures": len(structures), "structures_failed": len(failed),
                                                                 "errors": sorted({fiora.errors[k] for k in fiora.errors})[:10]},
           "glacier_structures_with_simulation": len(glacier), "sets": {}}
    for name, mols in sets.items():
        d = {"description": SETS[name][1], "molecules": len(mols), "fiora_seen": sum(m["fiora_seen"] for m in mols.values()),
             "glacier_clean": sum(m["glacier_clean"] for m in mols.values()), "families": {}}
        for fam in ("N", "H"):
            d["families"][fam] = read_family(mols, fam, fiora, glacier)
            a = d["families"][fam]
            for sub in ("all", "fiora_unseen", "neither_trained_on"):
                s = a[sub]
                if s["molecules"]:
                    log(f"set {name} {fam} {sub} ({s['molecules']}): " + "; ".join(
                        f"{k} {v['auc']:.4f}" + (f" ({v['auc_minus_glacier35']:+.4f} [{v['auc_minus_glacier35_ci'][0]:+.4f}, {v['auc_minus_glacier35_ci'][1]:+.4f}])" if "auc_minus_glacier35" in v else f" [{v['auc_ci'][0]:.4f}, {v['auc_ci'][1]:.4f}]")
                        for k, v in s["settings"].items()))
            g = a["glacier_alone"]
            if g["molecules"]:
                log(f"set {name} {fam} GLACIER alone ({g['molecules']}): {g['settings']['glacier35']['auc']:.4f} {g['settings']['glacier35']['auc_ci']}")
        doc["sets"][name] = d
    doc["seconds"] = round(time.time() - t0, 1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / args.out).write_text(json.dumps(doc, indent=1) + "\n")
    log(f"wrote {RESULTS / args.out}")


# ---------------------------------------------------------------------------------------------------------------------
# The two preliminary checks

def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def fiora_provenance() -> dict:
    sha = hashlib.sha256(Path(str(MODEL).replace(".pt", "_state.pt")).read_bytes()).hexdigest()
    assert sha == STATE_SHA256, f"FIORA's state file changed: {sha}"
    try:
        commit = subprocess.run(["git", "-C", str(FIORA_REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = "unknown"
    params = json.loads(Path(str(MODEL).replace(".pt", "_params.json")).read_text())
    import torch
    import torch_geometric
    import rdkit
    return {"repository": "https://github.com/BAMeScience/fiora", "commit": commit, "state_sha256": sha, "version": params.get("version"),
            "training_library": params.get("training_library"), "precursor_modes": params.get("setup_features_categorical_set", {}).get("precursor_mode"),
            "torch": torch.__version__, "torch_geometric": torch_geometric.__version__, "rdkit": rdkit.__version__}


def cmd_selftest(args) -> None:
    """FIORA's own acceptance test (tests/test_fiora_predict.py): its example input against its expected output, each
    spectrum's sqrt cosine above 0.99, through this script's simulation path."""
    prov = fiora_provenance()
    _init(str(FIORA_REPO), str(MODEL))
    from fiora.MS.spectral_scores import spectral_cosine
    inp = pd.read_csv(FIORA_REPO / "examples" / "example_input.csv")
    expected, cur = [], None
    for line in (FIORA_REPO / "examples" / "expected_output.mgf").read_text().splitlines():
        line = line.strip()
        if line == "BEGIN IONS":
            cur = {"mz": [], "intensity": []}
        elif line == "END IONS":
            expected.append(cur)
        elif line and "=" not in line and cur is not None:
            a, b = line.split(" ")[:2]
            cur["mz"].append(float(a))
            cur["intensity"].append(float(b))
    assert len(expected) == len(inp)
    cos = []
    for r, exp in zip(inp.itertuples(index=False), expected):
        (_, _, _, mz, it, err), = _simulate((r.SMILES, [(r.Precursor_type, float(r.CE))]))
        assert not err, err
        cos.append(float(spectral_cosine(exp, {"mz": mz, "intensity": it}, transform=np.sqrt)))
    doc = {"fiora": prov, "examples": len(cos), "sqrt_cosine_min": round(min(cos), 6), "sqrt_cosine_mean": round(float(np.mean(cos)), 6), "passed": bool(min(cos) > 0.99)}
    print(json.dumps(doc, indent=1))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "selftest.json").write_text(json.dumps(doc, indent=1) + "\n")
    assert doc["passed"]


def cmd_scale(args) -> None:
    """Which scale FIORA's energy input is on. MSnLib records a normalised collision energy (NCE); the cleaned table
    also holds its conversion to eV (NCE x precursor m/z / 500). On MSnLib spectra with one energy, FIORA is run with
    the NCE and with the eV; the one its training used fits better. Precursors under 300 or over 700 m/z only, where
    the two numbers differ by more than 40 %."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    t = ds.dataset(COMBINED).to_table(
        columns=["molecule_key", "normalized_smiles", "adduct", "precursor_mz", "collision_energy_orig", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
        filter=(pc.field("ingest_lib") == "pluskal_ms2") & pc.field("adduct").isin(["[M+H]+", "[M-H]-"])
        & pc.field("collision_energy_orig").isin(["20.0", "30.0", "45.0", "60.0"]) & ((pc.field("precursor_mz") < 300) | (pc.field("precursor_mz") > 700))).to_pandas()
    t = t.sort_values(["molecule_key", "adduct", "collision_energy_orig"]).groupby(["molecule_key", "adduct"], sort=True).head(1)
    rng = np.random.default_rng(SEED)
    pick = np.concatenate([rng.choice(np.flatnonzero((t["adduct"] == a).to_numpy()), args.n, replace=False) for a in ("[M+H]+", "[M-H]-")])
    t = t.iloc[np.sort(pick)].reset_index(drop=True)
    tasks = [(r.normalized_smiles, [(r.adduct, float(r.collision_energy_orig)), (r.adduct, float(r.collision_energy_ev[0]))]) for r in t.itertuples(index=False)]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(args.processes, initializer=_init, initargs=(str(FIORA_REPO), str(MODEL))) as pool:
        res = pool.map(_simulate, tasks, chunksize=8)
    rows = []
    for r, sims in zip(t.itertuples(index=False), res):
        pk = peaks_of(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, r.adduct)
        if pk is None or any(s[5] for s in sims):
            continue
        c = [cosine(pk[0], pk[1], pk[2], np.asarray(s[3]), np.asarray(s[4])) for s in sims]
        rows.append((r.adduct, "low" if r.precursor_mz < 300 else "high", c[0], c[1]))
    df = pd.DataFrame(rows, columns=["adduct", "mz_range", "cos_nce", "cos_ev"])
    doc = {"what": "FIORA on MSnLib spectra (its training library): the recorded NCE against its eV conversion as the energy input",
           "spectra": len(df), "groups": {}}
    for label, sub in [("all", df)] + [(f"{a} {m}", df[(df["adduct"] == a) & (df["mz_range"] == m)]) for a in ("[M+H]+", "[M-H]-") for m in ("low", "high")]:
        if len(sub) == 0:
            continue
        d = (sub["cos_nce"] - sub["cos_ev"]).to_numpy()
        doc["groups"][label] = {"spectra": len(sub), "cosine_with_nce": round(float(sub["cos_nce"].mean()), 4), "cosine_with_ev": round(float(sub["cos_ev"].mean()), 4),
                                "nce_minus_ev": round(float(d.mean()), 4), "nce_minus_ev_ci": boot_mean(d)}
    print(json.dumps(doc, indent=1))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "energy_scale.json").write_text(json.dumps(doc, indent=1) + "\n")


def cmd_energy(args) -> None:
    """How much FIORA's spectrum changes between a low and a high energy, beside how much measured spectra change.
    MSnLib molecules measured at NCE 20 and at NCE 60 under the same adduct (molecules FIORA trained on, so the most
    favourable case for it). Cosines are this script's, below the precursor; the precursor's share of a spectrum's
    summed intensity and the number of peaks at or above 1 % of the base peak are read on the whole spectrum."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    t = ds.dataset(COMBINED).to_table(
        columns=["molecule_key", "normalized_smiles", "adduct", "precursor_mz", "collision_energy_orig", "ms2_mzs", "ms2_normalized_intensities"],
        filter=(pc.field("ingest_lib") == "pluskal_ms2") & pc.field("adduct").isin(["[M+H]+", "[M-H]-"]) & pc.field("collision_energy_orig").isin(["20.0", "60.0"])).to_pandas()
    t = t.sort_values(["molecule_key", "adduct", "collision_energy_orig"]).groupby(["molecule_key", "adduct", "collision_energy_orig"], sort=True).head(1)
    w = t.pivot(index=["molecule_key", "adduct"], columns="collision_energy_orig", values=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "normalized_smiles"]).dropna()
    rng = np.random.default_rng(SEED)
    picks = []
    for adduct in ("[M+H]+", "[M-H]-"):
        sub = w[w.index.get_level_values("adduct") == adduct]
        picks.append(sub.iloc[np.sort(rng.choice(len(sub), args.n, replace=False))])
    pick = pd.concat(picks)
    tasks = [(r[("normalized_smiles", "20.0")], [(ad, 20.0), (ad, 60.0)]) for (_, ad), r in pick.iterrows()]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(args.processes, initializer=_init, initargs=(str(FIORA_REPO), str(MODEL))) as pool:
        res = pool.map(_simulate, tasks, chunksize=8)

    def cos(a, b, pmz, ad):
        pk = peaks_of(a[0], a[1], pmz, ad)
        return np.nan if pk is None else cosine(pk[0], pk[1], pk[2], np.asarray(b[0], np.float64), np.asarray(b[1], np.float64))

    def share(s, pmz):
        mz, it = np.asarray(s[0], np.float64), np.asarray(s[1], np.float64)
        return float(it[np.abs(mz - pmz) <= 0.02].sum() / it.sum())

    def peaks(s):
        it = np.asarray(s[1], np.float64)
        return int((it >= 0.01 * it.max()).sum())

    rows = []
    for ((_, ad), r), sims in zip(pick.iterrows(), res):
        if any(s[5] for s in sims):
            continue
        pmz = float(r[("precursor_mz", "20.0")])
        m20, m60 = (r[("ms2_mzs", "20.0")], r[("ms2_normalized_intensities", "20.0")]), (r[("ms2_mzs", "60.0")], r[("ms2_normalized_intensities", "60.0")])
        s20, s60 = (sims[0][3], sims[0][4]), (sims[1][3], sims[1][4])
        rows.append({"adduct": ad, "measured_20_vs_60": cos(m20, m60, pmz, ad), "fiora_20_vs_60": cos(s20, s60, pmz, ad),
                     "measured20_fiora20": cos(m20, s20, pmz, ad), "measured20_fiora60": cos(m20, s60, pmz, ad),
                     "measured60_fiora60": cos(m60, s60, pmz, ad), "measured60_fiora20": cos(m60, s20, pmz, ad),
                     "measured_precursor_share_20": share(m20, pmz), "measured_precursor_share_60": share(m60, pmz),
                     "fiora_precursor_share_20": share(s20, pmz), "fiora_precursor_share_60": share(s60, pmz),
                     "measured_peaks_20": peaks(m20), "measured_peaks_60": peaks(m60), "fiora_peaks_20": peaks(s20), "fiora_peaks_60": peaks(s60)})
    df = pd.DataFrame(rows)
    doc = {"what": "FIORA's response to the collision energy beside the measured one: MSnLib molecules at NCE 20 and NCE 60, same adduct",
           "molecules": len(df), "means": {}}
    for label, sub in [("all", df), ("[M+H]+", df[df["adduct"] == "[M+H]+"]), ("[M-H]-", df[df["adduct"] == "[M-H]-"])]:
        doc["means"][label] = {"molecules": len(sub), **{c: round(float(sub[c].mean()), 4) for c in df.columns if c != "adduct"}}
    for e, other in ((60, 20), (20, 60)):  # a measured spectrum with no peak below the cut has no cosine and is left out
        d = (df[f"measured{e}_fiora{e}"] - df[f"measured{e}_fiora{other}"]).dropna().to_numpy()
        doc[f"matched_minus_mismatched_at_{e}"] = {"spectra": len(d), "mean": round(float(d.mean()), 4), "ci": boot_mean(d)}
    print(json.dumps(doc, indent=1))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "energy_response.json").write_text(json.dumps(doc, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    e = sub.add_parser("energy")
    e.add_argument("--n", type=int, default=300, help="molecules per polarity")
    e.add_argument("--processes", type=int, default=16)
    s = sub.add_parser("scale")
    s.add_argument("--n", type=int, default=300, help="spectra per polarity")
    s.add_argument("--processes", type=int, default=16)
    r = sub.add_parser("read")
    r.add_argument("--sets", nargs="+", default=["a", "b"], choices=list(SETS))
    r.add_argument("--processes", type=int, default=16)
    r.add_argument("--out", default="check.json")
    args = ap.parse_args()
    {"selftest": cmd_selftest, "scale": cmd_scale, "energy": cmd_energy, "read": cmd_read}[args.cmd](args)


if __name__ == "__main__":
    main()
