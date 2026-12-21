"""The iceberg scorer (rankers/README.md; results/rankers/iceberg/README.md): ICEBERG's simulated spectrum of each
candidate of a same-formula group among S4's first TOP_POSITIONS keys, compared with the molecule's measured spectra,
beside GLACIER's (predict/scorers/glacier): a second forward simulator.

Which candidates: the first TOP_POSITIONS keys in S4's order whose heavy-atom composition occurs at least twice among
them (GLACIER's rule; a variant may set another scope through Context.extra[TOP_POSITIONS_KEY], "iceberg_top_positions").
As for GLACIER, this is the one place a value depends on the keys' order; benchmark tables and serving pass S4's order.
Which spectra, the energy and the comparison: GLACIER's own functions (predict.scorers.glacier._scorer.measured_of and
cosine), so the rule cannot drift: positive [M+H]+ spectra and the [M+H]+ proxies ([M+NH4]+, [M-H2O+H]+,
[M-2H2O+H]+) compared with ICEBERG's [M+H]+ simulation, [M+Na]+ with its [M+Na]+ simulation (a column of its own), [M+K]+
and negative spectra no value (MassSpecGym, the checkpoints' training set, holds only [M+H]+ and [M+Na]+); the measured
spectrum as the pipeline cleaned it, its 60 strongest peaks above 0.5 % of the base peak below the fragment cut; the
simulation's 100 strongest peaks below the cut; the cosine of sqrt intensities, peaks matched one to one within
max(0.01 Da, 15 ppm). One energy, FIXED_ENERGY, for every spectrum (chosen on clean tier-2 molecules by
rankers/iceberg/policy.py), instrument QTOF.
Columns: over the [M+H]+-family spectra, the mean and the max of the cosine, its rank (1 + members above), gap (the value
minus the best other member) and z within the simulated members of the candidate's formula group, the number of those
spectra; the mean cosine over the [M+Na]+ spectra; and iceberg_minus_glacier_cos, the mean cosine minus GLACIER's
glacier_cos for the same candidate (GLACIER's scorer, the same module-level instance the variant runs before this one,
so on the prediction path its simulations are already in memory; in a benchmark run this scorer refuses to let GLACIER
simulate, so that GLACIER's shared cache is never written from here). NaN where a value does not exist.

Simulations: one (SMILES, adduct, energy) pair at a time on one torch thread (so a value never depends on what else is
simulated or on the thread count), in a spawned pool of min(Context.processes, MAX_WORKERS) workers (MAX_WORKERS_ENV
raises the cap on the laptop) when there are enough of them, else in this process; each keeps its STORE_TOP strongest
peaks; cached in memory and, on the laptop, under build/rankers/iceberg/sim_cache (parquet parts, float64, so a cached
value is exactly the computed one; SIM_CACHE_ENV names another directory). On Kaggle the directory does not exist and
nothing is written.
"""
from __future__ import annotations
from predict.paths import input_path, output_path


import os
import time
from pathlib import Path

import numpy as np

from predict.scorers import Context, MoleculeInput, Scorer, find_input
from predict.scorers.glacier._scorer import Measured, composition, cosine, measured_of

ROOT = Path(__file__).resolve().parent.parent.parent.parent
DATASET = input_path("build/rankers/iceberg/kaggle_dataset")
GEN_CKPT, INTEN_CKPT = "msg_gen.ckpt", "msg_inten_cosine.ckpt"
SIM_CACHE = output_path("build/rankers/iceberg/sim_cache")
SIM_CACHE_ENV = "ICEBERG_SIM_CACHE"
TOP_POSITIONS = 40  # the scope G, chosen by Rule 1 (results/rankers/iceberg/timing.json); Context.extra[TOP_POSITIONS_KEY] overrides
TOP_POSITIONS_KEY = "iceberg_top_positions"
FIXED_ENERGY = 35.0  # eV, chosen by Rule 2 (rankers/iceberg/policy.py, results/rankers/iceberg/policy_t2.json)
INSTRUMENT = "QTOF"
STORE_TOP = 256
MAX_WORKERS, MAX_WORKERS_ENV = 4, "ICEBERG_MAX_WORKERS"
POOL_MIN_TASKS = 48  # fewer SMILES to simulate: in this process
COLUMNS = ("iceberg_cos", "iceberg_cos_max", "iceberg_cos_rank", "iceberg_cos_gap", "iceberg_cos_z", "iceberg_n", "iceberg_na_cos",
           "iceberg_minus_glacier_cos")


def sim_cache_dir() -> Path:
    v = os.environ.get(SIM_CACHE_ENV)
    return Path(v) if v else SIM_CACHE


def max_workers() -> int:
    v = os.environ.get(MAX_WORKERS_ENV)
    return int(v) if v else MAX_WORKERS


def top_positions(ctx) -> int:
    v = (getattr(ctx, "extra", None) or {}).get(TOP_POSITIONS_KEY)
    return TOP_POSITIONS if v is None else int(v)


def checkpoints() -> tuple[Path, Path]:
    gen = find_input(GEN_CKPT, local=DATASET / GEN_CKPT)
    inten = find_input(INTEN_CKPT, local=DATASET / INTEN_CKPT)
    if gen is None or inten is None:
        raise FileNotFoundError(f"{GEN_CKPT} / {INTEN_CKPT}: neither build/rankers/iceberg/kaggle_dataset/ nor a Kaggle input dataset holds them")
    return gen, inten


def strongest(mz, it) -> tuple[np.ndarray, np.ndarray]:
    """A simulation as kept (in memory and in the disk cache alike): its STORE_TOP strongest peaks, m/z ascending."""
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    if len(mz) > STORE_TOP:
        o = np.sort(np.argsort(-it, kind="stable")[:STORE_TOP])
        mz, it = mz[o], it[o]
    return mz, it


def measured_spectra(rows) -> list[Measured]:
    """The comparable spectra of a molecule (GLACIER's measured_of), at ICEBERG's energy."""
    out = []
    if rows is None or len(rows) == 0:
        return out
    evs = rows["collision_energy_ev"] if "collision_energy_ev" in rows.columns else [None] * len(rows)
    for mz, it, p, a, ev in zip(rows["ms2_mzs"], rows["ms2_normalized_intensities"], rows["precursor_mz"], rows["adduct"], evs):
        m = measured_of(mz, it, p, a, ev)
        if m is not None:
            out.append(Measured(m.adduct, float(FIXED_ENERGY), m.cut, m.mz, m.w))
    return out


# ------------------------------------------------------------------------------------------- the worker processes

_WORKER_MODEL = None


def _worker_init(gen: str, inten: str) -> None:
    global _WORKER_MODEL
    import torch
    torch.set_num_threads(1)
    from . import load
    _WORKER_MODEL = load(gen, inten, threads=1)


def _run_task(model, task) -> list:
    """(smiles, adducts, energy) -> [(mz, intensity) or None per adduct], on one thread."""
    from . import simulate_many
    smiles, adducts, energy = task
    sims = simulate_many(model, smiles, adducts, energy, INSTRUMENT)
    return [None if s is None else strongest(s.mz, s.intensity) for s in sims]


def _worker_task(task) -> list:
    return _run_task(_WORKER_MODEL, task)


class IcebergScorer(Scorer):
    name = "iceberg"
    columns = COLUMNS
    version = "1"

    def __init__(self):
        self.model = None
        self.paths = None
        self.sims: dict = {}  # (smiles, adduct, energy) -> (mz, intensity) or None
        self.comp: dict = {}
        self.cos: dict = {}
        self.new: list = []
        self.disk_loaded = False
        self.timing = {"simulations": 0, "simulate_s": 0.0, "compare_s": 0.0, "glacier_s": 0.0, "workers": 0}

    def prepare(self, ctx: Context) -> None:
        if self.paths is None:
            self.paths = checkpoints()
            ctx.log(f"iceberg: {self.paths[0]} and {self.paths[1]}")
        if not self.disk_loaded:
            self.disk_loaded = True
            self.cache_dir = sim_cache_dir()
            if self.cache_dir.is_dir():
                import pyarrow.parquet as pq
                t = time.time()
                for p in sorted(self.cache_dir.glob("part-*.parquet")):
                    tab = pq.read_table(p).to_pydict()
                    for s, a, e, mz, it in zip(tab["smiles"], tab["adduct"], tab["energy"], tab["mz"], tab["intensity"]):
                        self.sims[(s, a, e)] = None if mz is None else strongest(mz, it)
                if self.sims:
                    ctx.log(f"iceberg: {len(self.sims):,} cached simulations ({time.time() - t:.1f} s)")

    def local_model(self):
        if self.model is None:
            from . import load
            self.model = load(*self.paths)
        return self.model

    def simulate(self, pairs: list, processes: int = 1, log=print) -> None:
        """Simulate the pairs not yet known, one SMILES per task (its adducts together), in a pool or in this process."""
        todo = [p for p in dict.fromkeys(pairs) if p not in self.sims]
        if not todo:
            return
        by = {}
        for s, a, e in todo:
            by.setdefault((s, e), []).append(a)
        tasks = [(s, tuple(ads), e) for (s, e), ads in by.items()]
        workers = max(1, min(int(processes or 1), max_workers()))
        t = time.time()
        done = 0

        def record(task, res):
            nonlocal done
            s, ads, e = task
            for a, r in zip(ads, res):
                self.sims[(s, a, e)] = r
                self.new.append((s, a, e))
            done += len(ads)
            if len(self.new) >= 2000:
                log(f"iceberg: {done:,}/{len(todo):,} simulations ({time.time() - t:.0f} s)")
                self.flush()

        if workers > 1 and len(tasks) >= POOL_MIN_TASKS:
            from multiprocessing import get_context
            with get_context("spawn").Pool(workers, initializer=_worker_init, initargs=tuple(str(p) for p in self.paths)) as pool:
                for task, res in zip(tasks, pool.imap(_worker_task, tasks, chunksize=4)):
                    record(task, res)
        else:
            import torch
            before = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                model = self.local_model()
                for task in tasks:
                    record(task, _run_task(model, task))
            finally:
                torch.set_num_threads(before)
            workers = 1
        secs = time.time() - t
        self.timing["simulations"] += len(todo)
        self.timing["simulate_s"] += secs
        self.timing["workers"] = max(self.timing["workers"], workers)
        log(f"iceberg: {len(todo):,} simulations in {secs:.1f} s on {workers} worker(s) ({1000 * secs / len(todo):.1f} ms each, wall)")
        self.flush()

    def flush(self) -> None:
        """Append the new simulations to the laptop's disk cache (nothing on Kaggle, where it does not exist)."""
        cache = getattr(self, "cache_dir", None) or sim_cache_dir()
        if not self.new or not cache.parent.is_dir():
            self.new = []
            return
        import pyarrow as pa
        import pyarrow.parquet as pq
        cache.mkdir(parents=True, exist_ok=True)
        rows, self.new = self.new, []
        mz = [None if self.sims[k] is None else self.sims[k][0] for k in rows]
        it = [None if self.sims[k] is None else self.sims[k][1] for k in rows]
        t = pa.table({"smiles": pa.array([k[0] for k in rows], pa.string()), "adduct": pa.array([k[1] for k in rows], pa.string()),
                      "energy": pa.array([k[2] for k in rows], pa.float64()), "mz": pa.array(mz, pa.list_(pa.float64())),
                      "intensity": pa.array(it, pa.list_(pa.float64()))})
        i = len(list(cache.glob("part-*.parquet")))
        tmp = cache / f".part-{i:05d}.parquet.tmp"
        pq.write_table(t, tmp, compression="zstd")
        tmp.rename(cache / f"part-{i:05d}.parquet")

    def chosen(self, m: MoleculeInput, positions: int) -> list[int]:
        """Indices of the keys simulated: the first `positions` whose composition occurs twice or more among them."""
        top = list(range(min(int(positions), len(m.keys))))
        comps = []
        for i in top:
            s = m.smiles[i]
            if s not in self.comp:
                self.comp[s] = composition(s)
            comps.append(self.comp[s])
        count = {}
        for c in comps:
            if c is not None:
                count[c] = count.get(c, 0) + 1
        return [i for i, c in zip(top, comps) if c is not None and count[c] >= 2]

    def pairs(self, molecules: list[MoleculeInput], ctx) -> list:
        """The (SMILES, adduct, energy) pairs a score call simulates (rankers/iceberg presimulates them)."""
        g = top_positions(ctx)
        out = []
        for m in molecules:
            spectra = measured_spectra(m.rows)
            if spectra:
                out += [(m.smiles[i], sp.adduct, sp.energy) for i in self.chosen(m, g) for sp in spectra]
        return out

    def glacier_cos(self, molecules: list[MoleculeInput], ctx) -> dict:
        """GLACIER's glacier_cos per molecule (an array over the keys), from GLACIER's scorer on the same inputs."""
        from predict.scorers.glacier import SCORER as G
        from predict.scorers.glacier import _scorer as GS
        t = time.time()
        G.prepare(ctx)
        from predict.paths import active
        if ctx.mode == "benchmark" and not active():  # legacy runs must not append shared GLACIER simulations
            g = GS.top_positions(ctx)
            need = []
            for m in molecules:
                spectra = GS.measured_spectra(m.rows)
                if spectra:
                    need += [(m.smiles[i], sp.adduct, GS._ekey(sp.energy)) for i in G.chosen(m, g) for sp in spectra]
            missing = [p for p in dict.fromkeys(need) if p not in G.sims]
            if missing:
                raise RuntimeError(f"iceberg: GLACIER lacks {len(missing):,} simulations (first {missing[0]}); score glacier first, "
                                   "or set GLACIER_SIM_CACHE to a cache that holds them")
        out = G.score(molecules, ctx)
        col = GS.COLUMNS.index("glacier_cos")
        self.timing["glacier_s"] += time.time() - t
        return {mid: X[:, col] for mid, X in out.items()}

    def score(self, molecules: list[MoleculeInput], ctx: Context) -> dict[str, np.ndarray]:
        plan = []
        g = top_positions(ctx)
        for m in molecules:
            spectra = measured_spectra(m.rows)
            idx = self.chosen(m, g) if spectra else []
            plan.append((m, spectra, idx))
        pairs = [(m.smiles[i], sp.adduct, sp.energy) for m, spectra, idx in plan for i in idx for sp in spectra]
        self.simulate(pairs, int(ctx.processes or 1), ctx.log)
        gl = self.glacier_cos([m for m, _, idx in plan if idx], ctx) if any(idx for _, _, idx in plan) else {}
        t = time.time()
        out = {}
        for m, spectra, idx in plan:
            X = np.full((len(m.keys), len(COLUMNS)), np.nan)
            if idx:
                sig = (m.molecule_id, tuple((sp.adduct, sp.energy, len(sp.mz), float(sp.mz.sum())) for sp in spectra))
                cos = np.full((len(idx), len(spectra)), np.nan)
                for r, i in enumerate(idx):
                    ck = (sig, m.smiles[i])
                    if ck not in self.cos:  # a molecule's spectra are the same under every benchmark condition
                        v = np.full(len(spectra), np.nan)
                        for c, sp in enumerate(spectra):
                            sim = self.sims[(m.smiles[i], sp.adduct, sp.energy)]
                            if sim is not None:
                                v[c] = cosine(sp, *sim)
                        self.cos[ck] = v
                    cos[r] = self.cos[ck]
                h = np.array([sp.adduct == "[M+H]+" for sp in spectra])  # the [M+H]+ family: direct and proxies
                ch = np.where(h[None, :], cos, np.nan)
                ok = ~np.isnan(ch)
                n = ok.sum(axis=1)
                mean = np.where(n > 0, np.nansum(ch, axis=1) / np.maximum(n, 1), np.nan)
                mx = np.where(n > 0, np.max(np.where(ok, ch, -np.inf), axis=1), np.nan)
                cna = np.where(~h[None, :], cos, np.nan)
                nna = (~np.isnan(cna)).sum(axis=1)
                X[idx, 0], X[idx, 1], X[idx, 5] = mean, mx, np.where(n > 0, n, np.nan)
                X[idx, 6] = np.where(nna > 0, np.nansum(cna, axis=1) / np.maximum(nna, 1), np.nan)
                gv = np.asarray(gl[m.molecule_id], np.float64)[idx]
                X[idx, 7] = np.where(~np.isnan(mean) & ~np.isnan(gv), mean - gv, np.nan)
                comps = np.array([self.comp[m.smiles[i]] for i in idx], dtype=object)
                for c in set(comps):
                    sel = np.flatnonzero((comps == c) & ~np.isnan(mean))
                    if len(sel) == 0:
                        continue
                    v = mean[sel]
                    rows = np.array(idx)[sel]
                    X[rows, 2] = 1 + (v[None, :] > v[:, None]).sum(axis=1)
                    if len(sel) >= 2:
                        srt = np.sort(v)
                        X[rows, 3] = v - np.where(v == srt[-1], srt[-2], srt[-1])
                        sd = v.std()
                        X[rows, 4] = (v - v.mean()) / sd if sd > 0 else 0.0
            out[m.molecule_id] = X
        self.timing["compare_s"] += time.time() - t
        return out


SCORER = IcebergScorer()
