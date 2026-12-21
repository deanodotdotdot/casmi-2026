"""Test-time augmentation of the query for the ranker's cosine, read from the default set's existing runs (17 November
2026).

The ranker (sim67) embeds a query spectrum from its 100 most intense peaks, the precursor m/z as a pseudo-peak, an
adduct id and a collision-energy token. A "view" changes one of these inputs; each view of each query spectrum is
embedded, and a candidate's cosine is read with one view, or averaged over several views:

    cos-mean   the mean over the views of the candidate's cosine to each view (= the cosine with the plain mean of the
               views' unit vectors)
    emb-mean   the cosine with the normalised mean of the views' unit vectors

each pooled over the molecule's spectra by the stage's arithmetic (contrastive.weighted_mean, the archive's adduct
weights). The views:

    given           the stage's input, unchanged
    e_unknown       the energy token `unknown`
    e_minus, e_plus every marked 5 eV bin shifted one bin down / up (clamped to the 30 bins; `unknown` unchanged)
    e_single        a spectrum with two or more energy bins: the mean of its views with each bin alone (else: given)
    top60, top40    only the 60 / 40 most intense peaks
    rel01, rel03    only the peaks at or above 1 % / 3 % of the base peak
    sqrt            the intensities' square roots (renormalised to the base peak by the featuriser)
    drop0..drop7    each peak kept with probability 0.8 (seed: the draw, the molecule id and the spectrum's position;
                    the most intense peak kept when no peak is)
    a_unknown       the adduct token `unknown`
    prec_formula    the precursor pseudo-peak at the m/z of the candidate formula's exact mass for the spectrum's adduct
                    (one embedding per spectrum and formula of the molecule's first 100)

The harness reorders the default set's library-off run (each molecule's first 100 with every term; the shortlist held
at the default's: order only) and assembles the library conditions as pipeline_readings.py does; its machinery is that of
the hub-correction experiment (branch exp-hubness, scripts/hub_correction.py), which reproduces every place. The new
score is the default's score with the ranker's term replaced:

    new score(c) = score(c) - b0 * cos(c) + b * cos_view(c)          (b0 = 24.8251, the default's b)

b either held at b0, or "relative": b0 times the ratio of the weights the answers' conditional log-likelihood fits to the
variant's cosine and to the run's cosine on the same folds (the ranker-ensemble branch's scaling, so that only the
cosine changes), cross-fitted by fold.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_tta.py vectors [--datasets ...] [--checkpoint sim67]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_tta.py views [--datasets ...] [--views v1,v2] [--separate]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_tta.py development [--datasets ...] [--correlations] [--sets] [--extra JSON]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_tta.py choose --variant V --why ...
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_tta.py stress
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_tta.py external
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_tta.py tables

Each view is embedded at the full 101 rows, as the stage does (cutting a batch to its longest spectrum moves the
output by up to 0.047); a view whose model input equals the given one for a spectrum is not embedded again. The given
view's embeddings are the cosine caches' own (embedded again they agree exactly).

Writes build/isomer_rank/tta/ (this checkout) and pipeline/results/isomer_rank/ranker_tta.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.results.isomer_rank.scripts.evaluation_refit import paired  # noqa: E402

TREE = Path(os.environ.get("TTA_TREE", "/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share"))
COSINES = Path("/home/dean/mass-spec/build/evaluation_cosines/sim67")
RANKERS = Path("/home/dean/mass-spec/build/isomer_rank/ranker")
SHA = {"sim67": "247494853cca"}
VIEW = "up_to_3_spectra"
BASE = "ranker_glacier_fragments_analogues"
B0 = 24.8251
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
EXTERNAL = ("casmi2022_transfer", "casmi2017")
STRESS = "gnps_timstof_stress"
# the ranker-ensemble branch's sample of the stress set (150 PubChem-only and 150 annotated answers, seed 0, of the
# never-seen molecules of folds 0 to 4), read-only
STRESS_SAMPLE = Path("/home/dean/mass-spec-exp-ranker-ensemble/build/ranker_ensemble/subsets/gnps_timstof_stress/molecules.txt")
OUT = ROOT / "build" / "isomer_rank" / "tta"
RECORD = ROOT / "pipeline" / "results" / "isomer_rank" / "ranker_tta.json"
CUT = 25
CONDS = ("nolib", "twins", "noref")
FOLDS = ("0", "1", "2", "3", "4")
DROPS = 8
P_KEEP = 0.8
SIMPLE_VIEWS = ("given", "e_unknown", "e_minus", "e_plus", "e_single", "top60", "top40", "rel01", "rel03", "sqrt",
                *[f"drop{k}" for k in range(DROPS)], "a_unknown")
FORMULA_VIEW = "prec_formula"


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


# ------------------------------------------------------------------------------------------------- the molecules

def molecules(ds: str) -> pd.DataFrame:
    d = pd.read_parquet(TREE / ds / VIEW / "per_molecule.parquet")
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["reachable"] = d.structure_availability.eq("independently_available")
    d["no_reference_left"] = d.n_target_references_surviving.fillna(0).eq(0)
    d["klass"] = np.where(d.pubchem_only.isna(), "unknown", np.where(d.pubchem_only.fillna(False).astype(bool), "pubchem_only", "annotated"))
    d["fold"] = d.fold.astype(str)
    return d


def population(ds: str) -> set:
    """The molecules read: every one of the external check; folds 0 to 4 of the development datasets, Public natural
    products' never-seen only; the stress set's sample of the ranker-ensemble branch."""
    d = molecules(ds)
    if ds in EXTERNAL:
        return set(d.index)
    if ds == STRESS:
        ids = set(STRESS_SAMPLE.read_text().split())
        assert ids <= set(d.index[d.fold.isin(FOLDS) & ~d.trained_on]), "the stress sample is not of the never-seen molecules of folds 0 to 4"
        return ids
    sel = d.fold.isin(FOLDS)
    if ds == "public_natural_products":
        sel &= ~d.trained_on
    return set(d.index[sel])


def ranked(ds: str) -> pd.DataFrame:
    run = TREE / ds / VIEW / f"isomer_rank_{BASE}_nolib"
    rec = json.loads((run / "record.json").read_text())
    c = rec["config"]
    assert c["weights_set"] == "ranker-glacier-fragments-analogues" and abs(c["q"] - 1 / 3) < 1e-12 and not c.get("annotated_first", False), run
    assert rec["input"].get("reference") is None, f"{run}: not library off"
    assert Path(rec["input"]["cosines"]) == COSINES / ds, rec["input"]["cosines"]
    r = pq.read_table(run / "ranked.parquet").to_pandas()
    assert not r.promoted.any()
    return r.sort_values(["molecule_id", "rank"], kind="stable").reset_index(drop=True)


def spectra_file(ds: str) -> Path:
    rec = json.loads((TREE / ds / VIEW / f"isomer_rank_{BASE}_nolib" / "record.json").read_text())
    return Path(rec["input"]["spectra"])


def promoted(ds: str, cond: str) -> dict:
    r = pq.read_table(TREE / ds / VIEW / f"isomer_rank_formula_only_{cond}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    r = r[r.promoted].sort_values(["molecule_id", "rank"])
    return {m: g.key.tolist() for m, g in r.groupby("molecule_id", sort=False)}


def cache_rows(ds: str, r: pd.DataFrame) -> np.ndarray:
    """Each ranked row's row in the candidates file (the cache's rows: the first row of its key in its molecule)."""
    from pipeline.formula_rank.stage import sha256
    cand = TREE / ds / VIEW / "formula_to_isomer" / "candidates.parquet"
    rec = json.loads((COSINES / ds / "record.json").read_text())
    assert sha256(cand) == rec["candidates"]["sha256"], f"{cand} is not the cache's candidates"
    t = pq.read_table(cand, columns=["molecule_id", "key"], read_dictionary=["molecule_id"])
    want = pa.array(sorted(set(r.molecule_id)), pa.string())
    mid = t.column("molecule_id").combine_chunks()
    keep = pc.is_in(mid.dictionary, value_set=want).to_numpy(zero_copy_only=False)[mid.indices.to_numpy()]
    idx = np.flatnonzero(keep)
    sub = pd.DataFrame({"molecule_id": t.column("molecule_id").take(pa.array(idx)).to_pylist(), "key": t.column("key").take(pa.array(idx)).to_pylist(), "row": idx})
    del t, mid
    sub = sub.drop_duplicates(["molecule_id", "key"], keep="first")
    m = r[["molecule_id", "key"]].merge(sub, on=["molecule_id", "key"], how="left")
    assert m.row.notna().all() and len(m) == len(r)
    return m.row.to_numpy(np.int64)


def checkpoint_path(name: str) -> Path:
    return RANKERS / f"{name}.pt"


# ------------------------------------------------------------------------------------------------- the candidates' vectors

def cmd_vectors(a) -> None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    from pipeline.isomer_rank import contrastive, fingerprint
    RDLogger.DisableLog("rdApp.*")
    OUT.mkdir(parents=True, exist_ok=True)
    ranker = contrastive.Ranker(checkpoint_path(a.checkpoint), threads=a.threads)
    if a.checkpoint in SHA:
        assert ranker.sha256.startswith(SHA[a.checkpoint]), ranker.sha256
    for ds in a.datasets:
        out = OUT / f"{ds}.{a.checkpoint}.candidates.npz"
        if out.exists():
            log(f"{ds}: {out} exists")
            continue
        t0 = time.time()
        r = ranked(ds)
        r = r[r.molecule_id.isin(population(ds))].reset_index(drop=True)
        rows = cache_rows(ds, r)
        cache = np.load(COSINES / ds / "cosine.npy", mmap_mode="r")
        cos = np.asarray(cache[rows], np.float64)
        assert np.allclose(cos * B0, r.spectral.to_numpy(), atol=1e-6), "the run's spectral column is not b0 times the cache's cosine"
        smiles = r.smiles.tolist()
        fps = fingerprint.fingerprints(smiles, processes=a.processes)
        vec = np.empty((len(smiles), 1024), np.float32)
        for s in range(0, len(smiles), 8192):
            e = min(s + 8192, len(smiles))
            vec[s:e] = ranker.embed_dense(fps.dense(s, e))
        vec[~fps.ok] = np.nan
        mass = np.full(len(smiles), np.nan)
        for i, s in enumerate(smiles):
            mo = Chem.MolFromSmiles(s)
            if mo is not None:
                mass[i] = CalcExactMolWt(mo)
        log(f"{ds}: {len(r):,} rows of {r.molecule_id.nunique():,} molecules embedded with {a.checkpoint} in {time.time() - t0:.0f} s; "
            f"{(~fps.ok).sum()} without a fingerprint")
        np.savez(out, vec=vec.astype(np.float16), rows=rows, cos=cos, molecule_id=r.molecule_id.to_numpy(str), rank=r["rank"].to_numpy(),
                 formula_key=r.formula_key.to_numpy(np.int64), mass=mass)


# ------------------------------------------------------------------------------------------------- the views

def energy_hot(energies) -> np.ndarray:
    from pipeline.isomer_rank.featurise import energy_multihot
    return energy_multihot(energies).astype(np.float32)


def shifted(hot: np.ndarray, by: int) -> np.ndarray:
    from pipeline.isomer_rank.featurise import ENERGY_UNKNOWN, N_ENERGY_BINS
    if hot[ENERGY_UNKNOWN]:
        return hot.copy()
    out = np.zeros_like(hot)
    for b in np.flatnonzero(hot[:N_ENERGY_BINS]):
        out[min(max(b + by, 0), N_ENERGY_BINS - 1)] = 1
    return out


def top(mz, it, k):
    if len(mz) <= k:
        return mz, it
    keep = np.sort(np.argsort(it)[-k:])
    return mz[keep], it[keep]


def above(mz, it, frac):
    if not len(it):
        return mz, it
    keep = it >= frac * it.max()
    return mz[keep], it[keep]


def dropout(mz, it, draw: int, mid: str, pos: int):
    if not len(it):
        return mz, it
    rng = np.random.default_rng([draw, zlib.crc32(mid.encode()), pos])
    keep = rng.random(len(it)) < P_KEEP
    if not keep.any():
        keep[int(np.argmax(it))] = True
    return mz[keep], it[keep]


def same_input(x, y) -> bool:
    from pipeline.isomer_rank.featurise import preprocess_spectrum
    return (x[2] == y[2] and x[3] == y[3] and x[4] == y[4] and np.array_equal(x[5], y[5])
            and np.array_equal(preprocess_spectrum(x[0], x[1], x[2]), preprocess_spectrum(y[0], y[1], y[2])))


def embed(ranker, items: list, ref: list | None = None, ref_vecs: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """(n, d) float32 unit vectors of (mz, it, precursor, adduct id, instrument id, energy row) items: the arithmetic of
    contrastive.Ranker.embed_spectra with the inputs given (every batch of 128 at the full 101 rows: the model's output
    depends on the padding rows). An item whose model input equals that of the same position of `ref` takes its vector
    from `ref_vecs` (not embedded again). Returns the vectors and the number embedded."""
    import torch
    from pipeline.isomer_rank.featurise import Batch, preprocess_spectrum
    out = np.empty((len(items), 1024), np.float32)
    todo = []
    for j, x in enumerate(items):
        if ref is not None and same_input(x, ref[j]):
            out[j] = ref_vecs[j]
        else:
            todo.append(j)
    with torch.no_grad(), ranker.model.autocast(ranker.device):
        for i in range(0, len(todo), 128):
            sel = todo[i:i + 128]
            spec = np.stack([preprocess_spectrum(items[j][0], items[j][1], items[j][2]) for j in sel])
            b = Batch(torch.from_numpy(spec), torch.tensor([items[j][3] for j in sel]), torch.tensor([items[j][4] for j in sel]),
                      torch.from_numpy(np.stack([items[j][5] for j in sel]).astype(np.float32)))
            out[sel] = ranker.model.encode_spectra(b).cpu().numpy()
    return out, len(todo)


VIEW_ORDER = ("e_unknown", "e_minus", "e_plus", "e_single", "top60", "top40", "rel01", "rel03", "sqrt", "a_unknown", FORMULA_VIEW,
              *[f"drop{k}" for k in range(DROPS)])


def cmd_views(a) -> None:
    from clean.adducts import precursor_mz
    from pipeline.isomer_rank import contrastive
    from pipeline.isomer_rank.featurise import ENERGY_UNKNOWN, N_ENERGY_BINS, UNKNOWN_ID, adduct_id, instrument_id
    from pipeline.isomer_rank.stage import read_spectra
    ranker = contrastive.Ranker(checkpoint_path(a.checkpoint), threads=a.threads)
    want = list(VIEW_ORDER) if not a.views else [v for v in a.views.split(",") if v in VIEW_ORDER]
    for ds in a.datasets:
        out = OUT / f"{ds}.{a.checkpoint}.views.npz"
        old = dict(np.load(out)) if out.exists() else {}
        if a.separate:
            if not old:
                raise SystemExit(f"{out} does not exist yet: --separate adds views beside it")
            for f in OUT.glob(f"{ds}.{a.checkpoint}.view.*.npz"):
                old.update(dict(np.load(f)))
        todo = [v for v in want if f"v_{v}" not in old and not (v == FORMULA_VIEW and "prec_vec" in old)]
        if not todo and old:
            log(f"{ds}: {out} holds every view asked")
            continue
        t0 = time.time()
        sp = pd.read_parquet(COSINES / ds / "spectra.parquet")
        pop = sorted(population(ds) & set(sp.molecule_id))  # a molecule without a spectrum read has no candidate either
        qv = np.load(COSINES / ds / "query_vectors.npy", mmap_mode="r")
        sel = np.flatnonzero(sp.molecule_id.isin(set(pop)).to_numpy())
        sp = sp.iloc[sel].reset_index(drop=True)
        given_cache = np.asarray(qv[sel], np.float32)
        spec = read_spectra(spectra_file(ds), pop, ranker_columns=True)
        order = np.argsort(spec["mol"], kind="stable")
        off = spec["off"]
        assert len(order) == len(sp), (len(order), len(sp))
        mids = np.array(pop, object)[spec["mol"][order]]
        assert (mids == sp.molecule_id.to_numpy(object)).all()
        assert (np.diff(off)[order] == sp.n_peaks.to_numpy()).all()
        assert np.allclose(np.array(spec["precursor"], np.float64)[order], sp.precursor_mz.to_numpy())
        base = []
        for i in order:
            mz, it = spec["mz"][off[i]:off[i + 1]].copy(), spec["it"][off[i]:off[i + 1]].copy()
            base.append((mz, it, float(spec["precursor"][i]), adduct_id(spec["adduct"][i]), instrument_id(spec["instrument"][i]), energy_hot(spec["energies"][i])))
        pos = sp.position.to_numpy()
        adducts = np.array(spec["adduct"], object)[order]
        multi = [j for j, x in enumerate(base) if not x[5][ENERGY_UNKNOWN] and x[5][:N_ENERGY_BINS].sum() >= 2]
        res = dict(old)
        if "v_given" not in res:
            if a.checkpoint == "sim67":
                res["v_given"] = given_cache  # the cache's own (embedded again they agree exactly: Enveda natural products, 0.0)
                res["given_vs_cache"] = np.float64(0.0)
            else:
                res["v_given"], _ = embed(ranker, base)
                res["given_vs_cache"] = np.float64(np.nan)
        G = res["v_given"]
        res.update({"molecule_id": mids.astype(str), "position": pos, "adduct": adducts.astype(str), "n_peaks": sp.n_peaks.to_numpy(),
                    "multi_energy": np.isin(np.arange(len(base)), multi)})
        seconds = dict(json.loads(str(res["seconds"]))) if "seconds" in res else {}
        unk = np.zeros(N_ENERGY_BINS + 1, np.float32)
        unk[ENERGY_UNKNOWN] = 1
        maker = {"e_unknown": lambda: [(m, t, p, ad, ins, unk) for m, t, p, ad, ins, e in base],
                 "e_minus": lambda: [(m, t, p, ad, ins, shifted(e, -1)) for m, t, p, ad, ins, e in base],
                 "e_plus": lambda: [(m, t, p, ad, ins, shifted(e, +1)) for m, t, p, ad, ins, e in base],
                 "top60": lambda: [(*top(m, t, 60), p, ad, ins, e) for m, t, p, ad, ins, e in base],
                 "top40": lambda: [(*top(m, t, 40), p, ad, ins, e) for m, t, p, ad, ins, e in base],
                 "rel01": lambda: [(*above(m, t, 0.01), p, ad, ins, e) for m, t, p, ad, ins, e in base],
                 "rel03": lambda: [(*above(m, t, 0.03), p, ad, ins, e) for m, t, p, ad, ins, e in base],
                 "sqrt": lambda: [(m, np.sqrt(t), p, ad, ins, e) for m, t, p, ad, ins, e in base],
                 "a_unknown": lambda: [(m, t, p, UNKNOWN_ID["adduct"], ins, e) for m, t, p, ad, ins, e in base],
                 **{f"drop{k}": (lambda k=k: [(*dropout(m, t, k, str(mids[j]), int(pos[j])), p, ad, ins, e) for j, (m, t, p, ad, ins, e) in enumerate(base)])
                    for k in range(DROPS)}}
        for v in todo:
            t1 = time.time()
            if v in maker:
                res[f"v_{v}"], n = embed(ranker, maker[v](), base, G)
            elif v == "e_single":  # each bin alone: the mean of the unit vectors (the cosine's mean) over a stepped spectrum's bins
                single = G.copy()
                items, owner = [], []
                for j in multi:
                    m, t, p, ad, ins, e = base[j]
                    for bb in np.flatnonzero(e[:N_ENERGY_BINS]):
                        h = np.zeros_like(e)
                        h[bb] = 1
                        items.append((m, t, p, ad, ins, h))
                        owner.append(j)
                ev, n = embed(ranker, items)
                owner = np.array(owner)
                for j in multi:
                    single[j] = ev[owner == j].mean(0)
                res["v_e_single"] = single
            else:  # the precursor at each formula's exact mass for the spectrum's adduct
                z = np.load(OUT / f"{ds}.{a.checkpoint}.candidates.npz")
                fm = pd.DataFrame({"molecule_id": z["molecule_id"], "fk": z["formula_key"], "mass": z["mass"]}).dropna().drop_duplicates(["molecule_id", "fk"])
                spec_of = pd.Series(np.arange(len(base))).groupby(mids).apply(list).to_dict()
                items, keys, ppm = [], [], []
                for mid, fk, mass in fm.itertuples(index=False):
                    for j in spec_of.get(mid, []):
                        m, t, p, ad, ins, e = base[j]
                        pm = precursor_mz(float(mass), adducts[j])
                        ppm.append((p - pm) / pm * 1e6)
                        items.append((m, t, pm, ad, ins, e))
                        keys.append((j, fk))
                res["prec_vec"], n = embed(ranker, items)
                res["prec_spec"] = np.array([k[0] for k in keys], np.int64)
                res["prec_fk"] = np.array([k[1] for k in keys], np.int64)
                res["prec_ppm"] = np.array(ppm)
            seconds[v] = [round(time.time() - t1, 1), int(n)]
            if a.separate:  # this view alone, in its own file (another process may write the dataset's file)
                keys_v = [f"v_{v}"] if v != FORMULA_VIEW else ["prec_vec", "prec_spec", "prec_fk", "prec_ppm"]
                np.savez(OUT / f"{ds}.{a.checkpoint}.view.{v}.npz", **{k: res[k] for k in keys_v}, seconds=np.array(json.dumps({v: seconds[v]})))
            else:
                res["seconds"] = np.array(json.dumps(seconds))
                np.savez(out, **res)
            log(f"{ds}: {v}: {n:,} of {len(base):,} spectra embedded in {time.time() - t1:.0f} s")
        log(f"{ds}: views in {time.time() - t0:.0f} s")


# ------------------------------------------------------------------------------------------------- the places

class Molecule:
    """One molecule's first 100 candidates with what the places need (the hub-correction harness's), and its views."""

    def __init__(self, mid, g: pd.DataFrame, acc: set, prom: dict, C: np.ndarray, fk: np.ndarray, Q: dict, P: dict, w: np.ndarray):
        self.id = mid
        self.score = g.score.to_numpy(np.float64)
        self.n = len(g)
        self.cos = g.spectral.to_numpy(np.float64) / B0
        self.fk = fk
        keys = g.key.to_numpy(object)
        self.acc = np.array([k in acc for k in keys], bool)
        self.prom = {}
        for c in ("twins", "noref"):
            first = prom[c].get(mid, [])
            pa_ = next((i + 1 for i, k in enumerate(first) if k in acc), None)
            self.prom[c] = (len(first), pa_, np.array([k in set(first) for k in keys], bool))
        self.C = C  # (n, d) the candidates' vectors (NaN without a fingerprint), per checkpoint: {name: array}
        self.Q = Q  # {checkpoint: {view: (s, d)}} the used spectra's view vectors
        self.P = P  # {checkpoint: {(spectrum index among the used, fk): (d,)}}
        self.w = w  # (s,) the used spectra's adduct weights
        self._cache = {}

    def places(self, new: np.ndarray) -> dict:
        out = {}
        idx = np.arange(self.n)
        for cond in CONDS:
            if cond == "nolib":
                P, pa_, mask = 0, None, np.zeros(self.n, bool)
            else:
                P, pa_, mask = self.prom[cond]
            if pa_ is not None:
                out[cond] = float(pa_)
                continue
            cand = np.flatnonzero(self.acc & ~mask)
            if len(cand) == 0:
                out[cond] = np.nan
                continue
            keep = ~mask
            best = np.inf
            for a in cand:
                ahead = keep & ((new > new[a]) | ((new == new[a]) & (idx < a)))
                best = min(best, int(ahead.sum()))
            out[cond] = float(P + 1 + best)
        return out

    def view_cos(self, views: tuple, how: str = "cos-mean", ck: str = "sim67") -> np.ndarray:
        """The pooled cosine of each candidate with the views `views` combined by `how` (module docstring)."""
        key = (views, how, ck)
        if key in self._cache:
            return self._cache[key]
        from pipeline.isomer_rank.contrastive import weighted_mean
        C = self.C[ck]
        good = np.isfinite(C).all(axis=1)
        Cg = np.where(good[:, None], C, 0.0).astype(np.float32)
        simple = [v for v in views if v != FORMULA_VIEW]
        s = len(self.w)
        base = np.zeros((s, C.shape[1]), np.float32)
        for v in simple:
            base += self.Q[ck][v]
        out = np.empty(self.n)
        if FORMULA_VIEW in views:
            sims = np.empty((s, self.n), np.float32)
            for f in np.unique(self.fk):
                rows = np.flatnonzero(self.fk == f)
                M = base.copy()
                for j in range(s):
                    M[j] += self.P[ck].get((j, int(f)), self.Q[ck]["given"][j])
                M /= len(views)
                if how == "emb-mean":
                    M /= np.linalg.norm(M, axis=1, keepdims=True)
                sims[:, rows] = M @ Cg[rows].T
        else:
            M = base / len(views)
            if how == "emb-mean":
                M = M / np.linalg.norm(M, axis=1, keepdims=True)
            sims = M @ Cg.T
        out = weighted_mean(sims, self.w)
        if not good.all():
            out[~good] = out[good].min() if good.any() else np.nan
        self._cache[key] = out
        return out


class Empty:
    def __init__(self, mid):
        self.id = mid

    def places(self, new) -> dict:
        return {c: np.nan for c in CONDS}


def load(ds: str, checkpoints=("sim67",)) -> tuple[pd.DataFrame, list, dict]:
    from pipeline.evaluation import catalog
    from pipeline.isomer_rank.contrastive import ADDUCT_WEIGHTS, DEFAULT_ADDUCT_WEIGHT, used_spectra
    d = molecules(ds)
    only = population(ds)
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    prom = {c: promoted(ds, c) for c in ("twins", "noref")}
    r = ranked(ds)
    r = r[r.molecule_id.isin(only)].reset_index(drop=True)
    zc = {ck: np.load(OUT / f"{ds}.{ck}.candidates.npz") for ck in checkpoints}
    zv = {}
    for ck in checkpoints:
        zv[ck] = dict(np.load(OUT / f"{ds}.{ck}.views.npz"))
        for f in sorted(OUT.glob(f"{ds}.{ck}.view.*.npz")):
            zv[ck].update({k: v for k, v in np.load(f).items() if k != "seconds"})
    z0, v0 = zc[checkpoints[0]], zv[checkpoints[0]]
    assert (z0["molecule_id"] == r.molecule_id.to_numpy(str)).all() and (z0["rank"] == r["rank"].to_numpy()).all()
    vec = {ck: zc[ck]["vec"].astype(np.float32) for ck in checkpoints}
    sp_mid = v0["molecule_id"]
    finite = np.isfinite(v0["v_given"]).all(axis=1)
    w_all = np.array([ADDUCT_WEIGHTS.get(x, DEFAULT_ADDUCT_WEIGHT) for x in v0["adduct"]], np.float32)
    spec_idx = pd.Series(np.arange(len(sp_mid))).groupby(sp_mid).apply(lambda s: s.to_numpy()).to_dict()
    vnames = [k[2:] for k in v0 if k.startswith("v_")]
    V = {ck: {v: zv[ck][f"v_{v}"] for v in vnames} for ck in checkpoints}
    prec = {}
    for ck in checkpoints:
        prec[ck] = {}
        if "prec_vec" not in zv[ck]:
            continue
        ps, pf, pv = zv[ck]["prec_spec"], zv[ck]["prec_fk"], zv[ck]["prec_vec"]
        for i in range(len(ps)):
            prec[ck].setdefault(int(ps[i]), {})[int(pf[i])] = pv[i]
    mols = []
    starts = np.flatnonzero(np.r_[True, z0["molecule_id"][1:] != z0["molecule_id"][:-1]])
    ends = np.r_[starts[1:], len(r)]
    info = {"max_abs_given_vs_run": 0.0, "candidates_without_a_vector": int((~np.isfinite(vec[checkpoints[0]]).all(axis=1)).sum())}
    for s0, s1 in zip(starts, ends):
        mid = z0["molecule_id"][s0]
        g = r.iloc[s0:s1]
        idx = spec_idx[mid]
        u = used_spectra(v0["n_peaks"][idx] > 0, finite[idx])
        ui = idx[u]
        Q = {ck: {v: V[ck][v][ui] for v in vnames} for ck in checkpoints}
        P = {ck: {(j, f): x for j, sj in enumerate(ui) for f, x in prec[ck].get(int(sj), {}).items()} for ck in checkpoints}
        m = Molecule(mid, g, acc.get(mid, set()), prom, {ck: vec[ck][s0:s1] for ck in checkpoints}, z0["formula_key"][s0:s1], Q, P, w_all[ui])
        if "sim67" in checkpoints:
            c = m.view_cos(("given",))
            info["max_abs_given_vs_run"] = max(info["max_abs_given_vs_run"], float(np.nanmax(np.abs(c - m.cos))))
        mols.append(m)
    for mid in sorted(only - set(r.molecule_id)):  # a molecule without a candidate counts, at 0
        mols.append(Empty(mid))
    info["given_view_vs_cache_query_vectors"] = float(v0["given_vs_cache"])
    info["views"] = sorted(vnames) + ([FORMULA_VIEW] if "prec_vec" in v0 else [])
    return d, mols, info


def rr(place: float) -> float:
    return 0.0 if not (place <= CUT) else 1.0 / place


def check_reproduction(d: pd.DataFrame, mols: list) -> dict:
    diff = 0
    for m in mols:
        if not isinstance(m, Molecule):
            continue
        pl = m.places(m.score)
        for c in CONDS:
            ref = d.at[m.id, f"place_{BASE}_{c}"]
            mine = pl[c]
            if not ((np.isnan(mine) and (pd.isna(ref) or ref > 100)) or mine == ref):
                diff += 1
    return {"molecules": len(mols), "places_that_differ": diff}


# ------------------------------------------------------------------------------------------------- the variants

def var_cos(m: Molecule, var) -> np.ndarray:
    """var: None (the run's cosine), or (views, how, checkpoints): the mean over the checkpoints of each checkpoint's
    view-combined cosine."""
    if var is None:
        return m.cos
    views, how, cks = var
    return np.mean([m.view_cos(tuple(views), how, ck) for ck in cks], axis=0)


def new_score(m: Molecule, var, b: float) -> np.ndarray:
    return m.score - B0 * m.cos + b * var_cos(m, var)


def fit_b(mols: list, var) -> float:
    """b by the conditional log-likelihood of the molecules whose answer is among their first 100, library off; the rest
    of the score held (fit.py's, L2 1e-4 on b as the ranker-ensemble branch fitted)."""
    from scipy.optimize import minimize
    data = []
    for m in mols:
        if not isinstance(m, Molecule) or not m.acc.any():
            continue
        data.append((var_cos(m, var), m.score - B0 * m.cos, m.acc))

    def nll(x):
        b = x[0]
        f, g = 1e-4 * b * b, 2e-4 * b
        for X, off, acc in data:
            s = off + b * X
            mx = s.max()
            e = np.exp(s - mx)
            p = e / e.sum()
            pa_ = p[acc] / p[acc].sum()
            f -= np.log(p[acc].sum())
            g -= pa_ @ X[acc] - p @ X
        return f, np.array([g])

    r = minimize(nll, np.array([B0]), jac=True, method="L-BFGS-B")
    return float(r.x[0])


def table(mols: list, d: pd.DataFrame, var, b: float) -> pd.DataFrame:
    rows = []
    for m in mols:
        pl = m.places(new_score(m, var, b)) if isinstance(m, Molecule) else m.places(None)
        reach = bool(d.at[m.id, "reachable"])
        rows.append((m.id, *[rr(pl[x]) if (reach or x == "nolib") else 0.0 for x in CONDS], pl["nolib"]))
    return pd.DataFrame(rows, columns=["molecule_id", *CONDS, "place_nolib"]).set_index("molecule_id")


def dev_data(checkpoints=("sim67",), datasets=DEV) -> tuple[dict, dict]:
    data, checks = {}, {}
    for ds in datasets:
        d, mols, info = load(ds, checkpoints)
        checks[ds] = {**check_reproduction(d, mols), **info}
        data[ds] = (d, mols)
        log(f"{ds}: {len(mols)} molecules, reproduction {checks[ds]}")
    return data, checks


def crossfit(data: dict, var, mode: str) -> tuple[pd.DataFrame, dict]:
    """Each fold read with b fitted on the other four (pooled over the development datasets): `held` b = b0;
    `relative` b0 * b(variant) / b(run's cosine)."""
    allm = [(ds, m, d.at[m.id, "fold"]) for ds, (d, mols) in data.items() for m in mols]
    frames, params = [], {}
    for f in FOLDS:
        if mode == "held":
            b = B0
        else:
            train = [m for _, m, ff in allm if ff != f]
            b = B0 * fit_b(train, var) / fit_b(train, None)
        params[f] = b
        for ds, (d, mols) in data.items():
            sel = [m for m in mols if d.at[m.id, "fold"] == f]
            t = table(sel, d, var, b)
            t["dataset"], t["fold"] = ds, f
            frames.append(t)
    return pd.concat(frames), params


def readings(base: pd.DataFrame, new: pd.DataFrame) -> dict:
    new = new.loc[base.index]
    out = {}
    groups = {**{ds: (base.dataset == ds).to_numpy() for ds in DEV if (base.dataset == ds).any()}, "pooled": np.ones(len(base), bool)}
    for g, sel in groups.items():
        out[g] = {c: paired(base[c].to_numpy()[sel], new[c].to_numpy()[sel]) for c in ("noref", "twins")}
    return out


def correlations(data: dict, views: list) -> dict:
    """Spearman's rank correlation of the given view's cosine with each view's, among the answer's same-formula
    candidates of the first 100 (molecules with 3 or more), and among the whole first 100; median over molecules."""
    from scipy.stats import spearmanr
    out = {}
    for ds, (d, mols) in data.items():
        res = {}
        for v in views:
            same, whole = [], []
            for m in mols:
                if not isinstance(m, Molecule):
                    continue
                g = m.view_cos(("given",))
                x = m.view_cos((v,))
                whole.append(spearmanr(g, x).statistic)
                if m.acc.any():
                    f = m.fk[np.flatnonzero(m.acc)[0]]
                    sel = m.fk == f
                    if sel.sum() >= 3:
                        same.append(spearmanr(g[sel], x[sel]).statistic)
            res[v] = {"answer_formula": round(float(np.nanmedian(same)), 3), "molecules": len(same), "first_100": round(float(np.nanmedian(whole)), 3)}
        out[ds] = res
    return out


def variants() -> list:
    """(label, (views, how, checkpoints) or None, mode)."""
    alone = [v for v in SIMPLE_VIEWS if v != "given" and not v.startswith("drop")] + ["drop0", FORMULA_VIEW]
    out = [(f"alone: {v}", ((v,), "cos-mean", ("sim67",)), "held") for v in alone]
    out += [("alone: dropout, mean of 8 draws", (tuple(f"drop{k}" for k in range(DROPS)), "cos-mean", ("sim67",)), "held")]
    out += [(f"alone: {v}, b relative", ((v,), "cos-mean", ("sim67",)), "relative") for v in alone]
    return out


SETS = {
    "energy (given, unknown, -1, +1)": ("given", "e_unknown", "e_minus", "e_plus"),
    "energy (given, -1, +1)": ("given", "e_minus", "e_plus"),
    "energy (given, single bins)": ("given", "e_single"),
    "peaks (100, 60, 40, 1 %, 3 %)": ("given", "top60", "top40", "rel01", "rel03"),
    "dropout (given + 8 draws)": ("given", *[f"drop{k}" for k in range(DROPS)]),
    "adduct (given, unknown)": ("given", "a_unknown"),
    "precursor (given, formula)": ("given", FORMULA_VIEW),
}


def cmd_development(a) -> None:
    data, checks = dev_data(tuple(dict.fromkeys(("sim67", *a.checkpoints.split(",")))), tuple(a.datasets))
    avail = set.intersection(*[set(c["views"]) for c in checks.values()])
    base = pd.concat([table(mols, d, None, B0).assign(dataset=ds, fold=d.fold.reindex([m.id for m in mols]).to_numpy())
                      for ds, (d, mols) in data.items()])
    rec = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    rec.update({"tree": str(TREE), "view": VIEW, "reproduction": checks})
    if a.correlations:
        t0 = time.time()
        for ds, res in correlations(data, [v for v in (*SIMPLE_VIEWS, FORMULA_VIEW) if v != "given" and v in avail]).items():
            rec.setdefault("correlations", {}).setdefault(ds, {}).update(res)
        log(f"correlations ({time.time() - t0:.0f} s): {json.dumps(rec['correlations'])}")
        RECORD.write_text(json.dumps(rec, indent=1, default=float))
    rec.setdefault("variants", {})
    per = {}
    todo = variants()
    if a.sets:
        todo = []
    sets = {} if a.extra_only else dict(SETS)
    sets.update(json.loads(a.extra or "{}"))
    cks = tuple(a.checkpoints.split(","))
    extra = [(f"{name} [{how}, b {mode}]" + ("" if cks == ("sim67",) else f" {{{'+'.join(cks)}}}"), (tuple(views), how, cks), mode)
             for name, views in sets.items() for how in ("cos-mean", "emb-mean") for mode in ("relative", "held")]
    for lab, var, mode in todo + extra:
        if (lab in rec["variants"] and not a.again) or not set(var[0]) <= avail:
            continue
        t0 = time.time()
        t, params = crossfit(data, var, mode)
        res = readings(base, t)
        rec["variants"][lab] = {"views": list(var[0]), "how": var[1], "checkpoints": list(var[2]), "b_mode": mode, "b_by_fold": params, "cross_fitted": res,
                                "datasets": list(data)}
        per[lab] = t
        x = res["pooled"]
        per_ds = "; ".join(f"{ds[:6]} noref {res[ds]['noref']['difference']:+.4f} twins {res[ds]['twins']['difference']:+.4f}" for ds in DEV if ds in res)
        log(f"{lab}: b {min(params.values()):.2f}..{max(params.values()):.2f}; pooled noref {x['noref']['difference']:+.4f} {x['noref']['interval']}, "
            f"twins {x['twins']['difference']:+.4f} {x['twins']['interval']}; {per_ds} ({time.time() - t0:.0f} s)")
        RECORD.write_text(json.dumps(rec, indent=1, default=float))
    if per:
        path = OUT / "development_per_molecule.parquet"
        old = pd.read_parquet(path) if path.exists() else None
        new = pd.concat([t.assign(variant=lab) for lab, t in per.items()] + [base.assign(variant="default")])
        if old is not None:
            new = pd.concat([old[~old.variant.isin(new.variant.unique())], new])
        new.to_parquet(path)


# ------------------------------------------------------------------------------------------------- the choice and the reads

def cmd_choose(a) -> None:
    rec = json.loads(RECORD.read_text())
    v = rec["variants"][a.variant]
    data, _ = dev_data()
    var = (tuple(v["views"]), v["how"], tuple(v["checkpoints"]))
    allm = [m for _, (d, mols) in data.items() for m in mols]
    b = B0 * fit_b(allm, var) / fit_b(allm, None) if v["b_mode"] == "relative" else B0
    rec["chosen"] = {"label": a.variant, "views": v["views"], "how": v["how"], "checkpoints": v["checkpoints"], "b_mode": v["b_mode"], "b": b, "why": a.why,
                     "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(f"chosen {a.variant}: b = {b:.4f}")


def chosen(rec: dict):
    c = rec["chosen"]
    return (tuple(c["views"]), c["how"], tuple(c["checkpoints"])), c["b"]


def reading_by_class(d: pd.DataFrame, mols: list, var, b: float, strata: dict) -> dict:
    base = table(mols, d, None, B0)
    n = table(mols, d, var, b).loc[base.index]
    out = {}
    for s, sel_fn in strata.items():
        sel = sel_fn(d.loc[base.index]).to_numpy()
        out[s] = {"board-like (twins hidden)": paired(base.twins.to_numpy()[sel], n.twins.to_numpy()[sel]),
                  "no reference": paired(base.noref.to_numpy()[sel], n.noref.to_numpy()[sel]),
                  "hit@25 board-like": [round(float((base.twins.to_numpy()[sel] > 0).mean()), 3), round(float((n.twins.to_numpy()[sel] > 0).mean()), 3)]}
    return out


def cmd_stress(a) -> None:
    rec = json.loads(RECORD.read_text())
    var, b = chosen(rec)
    d, mols, info = load(STRESS, tuple(var[2]))
    chk = {**check_reproduction(d, mols), **info}
    strata = {"every answer": lambda x: x.klass.ne("x"), "annotated answers": lambda x: x.klass.eq("annotated"), "PubChem-only answers": lambda x: x.klass.eq("pubchem_only")}
    rec["stress_guard"] = {"reproduction": chk, **reading_by_class(d, mols, var, b, strata)}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(json.dumps(rec["stress_guard"]))


def cmd_external(a) -> None:
    rec = json.loads(RECORD.read_text())
    if "external" in rec and not a.again:
        raise SystemExit("the external check was read already: the first reading counts")
    var, b = chosen(rec)
    rec["external"] = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "label": rec["chosen"]["label"], "b": b}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    for ds in EXTERNAL:
        d, mols, info = load(ds, tuple(var[2]))
        chk = {**check_reproduction(d, mols), **info}
        never = lambda x: ~x.trained_on & x.reachable & x.no_reference_left  # noqa: E731
        strata = {"whole dataset": lambda x: x.klass.ne("x")}
        if ds == "casmi2022_transfer":
            strata = {"key row: never seen, no reference spectrum left, annotated answer": lambda x: never(x) & x.klass.eq("annotated"),
                      "PubChem-only answers of the same stratum": lambda x: never(x) & x.klass.eq("pubchem_only"),
                      "the whole stratum (never seen, no reference spectrum left)": never, **strata}
        rec["external"][ds] = {"reproduction": chk, **reading_by_class(d, mols, var, b, strata)}
        log(f"{ds}: {json.dumps(rec['external'][ds])}")
    c = rec["external"]["casmi2022_transfer"]
    key = c["key row: never seen, no reference spectrum left, annotated answer"]["board-like (twins hidden)"]["difference"]
    pub = c["PubChem-only answers of the same stratum"]["board-like (twins hidden)"]["difference"]
    rec["external"]["forecast"] = {"rule": "the board has moved by 0.26 to 0.57 of the key row's gain (the protocol)", "board_now": 0.409,
                                   "range": [round(0.409 + 0.26 * key, 4), round(0.409 + 0.57 * key, 4)],
                                   "manager_regression": {"what": "0.44 x key-row change + 0.63 x PubChem-only-row change: the manager's regression over the ten "
                                                                  "scored pipelines, not the repository's rule", "value": round(0.44 * key + 0.63 * pub, 4)}}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(json.dumps(rec["external"]["forecast"]))


def fmt(x: dict) -> str:
    return f"{x['difference']:+.4f} [{x['interval'][0]:+.4f}, {x['interval'][1]:+.4f}]"


def cmd_tables(a) -> None:
    """The record's readings as markdown tables (printed; the page copies them)."""
    rec = json.loads(RECORD.read_text())
    cor = rec["correlations"]
    dss = [d for d in DEV if d in cor]
    views = list(dict.fromkeys(v for d in dss for v in cor[d]))
    print("| view | " + " | ".join(dss) + " |")
    print("|---|" + "---|" * len(dss))
    for v in views:
        print(f"| {v} | " + " | ".join(f"{cor[d][v]['answer_formula']:.3f} ({cor[d][v]['molecules']})" if v in cor[d] else "not read" for d in dss) + " |")
    print()
    print("| variant | b (by fold) | pooled, no reference | pooled, board-like | Enveda, no reference | Enveda, board-like | TIMS Bench, board-like | Public NP never seen, no reference | Public NP never seen, board-like |")
    print("|---|---|---|---|---|---|---|---|---|")
    for lab, v in rec["variants"].items():
        if a.only and not any(x in lab for x in a.only):
            continue
        r = v["cross_fitted"]
        bs = list(v["b_by_fold"].values())
        cell = lambda d, c: fmt(r[d][c]) if d in r else "not read"  # noqa: E731
        print(f"| {lab} | {min(bs):.2f} to {max(bs):.2f} | {cell('pooled', 'noref')} | {cell('pooled', 'twins')} | {cell('enveda_natural_products', 'noref')} | "
              f"{cell('enveda_natural_products', 'twins')} | {cell('timsbench_plant_standards', 'twins')} | {cell('public_natural_products', 'noref')} | "
              f"{cell('public_natural_products', 'twins')} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("vectors", "views"):
        s = sub.add_parser(name)
        s.add_argument("--datasets", nargs="+", default=list(DEV))
        s.add_argument("--checkpoint", default="sim67")
        s.add_argument("--threads", type=int, default=6)
        s.add_argument("--processes", type=int, default=6)
        s.add_argument("--views", default=None, help="comma-separated: only these views (default every one)")
        s.add_argument("--separate", action="store_true", help="write each view to its own file beside the dataset's (two processes on one dataset)")
    s = sub.add_parser("development")
    s.add_argument("--datasets", nargs="+", default=list(DEV))
    s.add_argument("--sets", action="store_true", help="only the sets of views (SETS and --extra), not each view alone")
    s.add_argument("--extra", default=None, help='JSON {label: [views]}: more sets of views')
    s.add_argument("--extra-only", action="store_true", help="only the sets of --extra")
    s.add_argument("--checkpoints", default="sim67", help="comma-separated: the checkpoints whose view-combined cosines are averaged")
    s.add_argument("--again", action="store_true")
    s.add_argument("--correlations", action="store_true", help="read the views' rank correlations of these datasets (merged into the record)")
    s = sub.add_parser("choose")
    s.add_argument("--variant", required=True)
    s.add_argument("--why", required=True)
    sub.add_parser("stress")
    s = sub.add_parser("tables")
    s.add_argument("--only", nargs="*", default=None)
    s = sub.add_parser("external")
    s.add_argument("--again", action="store_true")
    a = ap.parse_args()
    {"vectors": cmd_vectors, "views": cmd_views, "development": cmd_development, "choose": cmd_choose, "stress": cmd_stress,
     "external": cmd_external, "tables": cmd_tables}[a.cmd](a)


if __name__ == "__main__":
    main()
