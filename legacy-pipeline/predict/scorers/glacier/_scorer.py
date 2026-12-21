"""The glacier scorer (rankers/README.md; results/rankers/glacier/README.md): GLACIER's simulated spectrum of each
candidate of a same-formula group among S4's first TOP_POSITIONS keys, compared with the molecule's measured spectra.

Which candidates: the first TOP_POSITIONS (40) keys in S4's order whose heavy-atom composition occurs at least twice
among those 40 (the isomers S5 has to separate). A variant may set another scope G through Context.extra
(TOP_POSITIONS_KEY, "glacier_top_positions": the rerank block's scorer_extra, or rankers/score.py --glacier-top): the
first G keys and the multi-member groups among them; without it, 40 as before (results/rankers/scope/README.md). This is the one place a value depends on the keys' order (which
candidates are simulated): benchmark tables and the prediction path both pass S4's order, so it cannot skew.
Which spectra: positive spectra whose adduct GLACIER simulates directly ([M+H]+, [M+Na]+) or through the [M+H]+
proxy (PROXY: [M+NH4]+, which mostly fragments as [M+H]+ after losing NH3, and the in-source water losses
[M-H2O+H]+ and [M-2H2O+H]+, whose fragments are [M+H]+ fragments); [M+K]+ and every negative spectrum get no value.
Energy: a fixed FIXED_ENERGY (35 eV) for every spectrum (ENERGY_POLICY "fixed": on leakage-clean tier-2 molecules
it beat each spectrum's own energy and GLACIER's merged embedding; results/rankers/glacier/policy_t2.json), so each
candidate needs one simulation per adduct. Instrument: QTOF (the release checkpoints know Orbitrap and QTOF; the test is
timsTOF, a QTOF).
Comparison: the measured spectrum as the pipeline cleaned it (the contract forbids cleaning again), its peaks at or above FLOOR of the base peak and below the
fragment cut (the [M+H]+ or [M+Na]+ ion of the molecule minus BELOW_PRECURSOR), the MEASURED_TOP strongest; the
simulation's merged peaks below the same cut, the SIMULATED_TOP strongest; the cosine of sqrt intensities with peaks
matched one to one, greedily by intensity product, within max(TOL_DA, TOL_PPM * m/z).
Columns: over the molecule's [M+H]+-family spectra (direct and proxies), the mean and the max of the cosine, its rank
(1 + members above), gap (the value minus the best other member) and z within the simulated members of the candidate's
formula group, and the number of those spectra; the mean cosine over its [M+Na]+ spectra (a column of its own: on the
policy sample it carried little signal). NaN where nothing is simulated or comparable.

Simulations keep their STORE_TOP strongest peaks and are cached by (SMILES, adduct, energy) in memory and, on the laptop, under build/rankers/glacier/sim_cache
(parquet shards; float64, so a cached value is exactly the computed one; the environment variable SIM_CACHE_ENV names
another directory, so that a run reads and appends its own cache); they are run one pair at a time (batch 1),
so a value never depends on what else is simulated with it.

Local layout (WORKERS_ENV, results/rankers/perf/README.md): with GLACIER_WORKERS=<N>x<T> (e.g. 8x2) in the environment the
uncached simulations run on N spawned worker processes of T torch threads each, still one pair at a time, the results put
back in the serial order (so the cache's parts hold the same rows in the same order). T must be one of LOCAL_THREADS, the
thread counts whose simulations are bit-identical on this laptop to the 4 threads of the default (1, 2, 4 and 8 reproduce
4 threads bit for bit, 3 does not; results/rankers/perf/glacier_variants.json). It is a property of the run, never of a
variant: without the variable (the kernel) a run simulates in its own process on min(MAX_THREADS, processes) threads, as
before. Use it only where the identity was shown (this laptop, the dry run's and the project's torch); a new machine or
torch needs `rankers/perf/glacier_profile.py layout` first.
"""
from __future__ import annotations
from predict.paths import input_path, output_path


import math
import time
from pathlib import Path

import numpy as np

from clean.adducts import NH4, PROTON
from predict.scorers import Context, MoleculeInput, Scorer, find_input

ROOT = Path(__file__).resolve().parent.parent.parent.parent
LOCAL_CHECKPOINT = input_path("build/rankers/glacier/kaggle_dataset/glacier_msg.ckpt")
SIM_CACHE = output_path("build/rankers/glacier/sim_cache")
TOP_POSITIONS = 40
TOP_POSITIONS_KEY = "glacier_top_positions"  # Context.extra's key for another scope G (default TOP_POSITIONS)
SIM_CACHE_ENV = "GLACIER_SIM_CACHE"  # a directory replacing SIM_CACHE (read and appended), when set


def sim_cache_dir() -> Path:
    """The simulation cache's directory: $GLACIER_SIM_CACHE when set, else SIM_CACHE."""
    import os
    v = os.environ.get(SIM_CACHE_ENV)
    return Path(v) if v else SIM_CACHE


MAX_THREADS = 4  # torch threads at most (min with Context.processes); $GLACIER_MAX_THREADS raises it on the laptop
MAX_THREADS_ENV = "GLACIER_MAX_THREADS"


def max_threads() -> int:
    import os
    v = os.environ.get(MAX_THREADS_ENV)
    return int(v) if v else MAX_THREADS


WORKERS_ENV = "GLACIER_WORKERS"  # "<N>x<T>": N worker processes of T torch threads (the local layout; unset: in-process)
LOCAL_THREADS = (1, 2, 4, 8)  # thread counts bit-identical to 4 on the laptop (glacier_variants.json)
WORKER_CHUNK = 16  # pairs per task


DEFAULT_MIN_PAIRS = 256  # below this many uncached simulations, spawning workers costs more than it saves


def workers_layout(pairs: int | None = None) -> tuple[int, int] | None:
    """(processes, threads) for the uncached simulations, or None for the in-process layout.

    $GLACIER_WORKERS=<N>x<T> sets it, and "off" forces in-process. Unset, a batch of at least DEFAULT_MIN_PAIRS on a
    machine with 8 or more usable CPUs outside Kaggle uses all of them: usable // 4 workers of 4 torch threads, each doing
    what the 4-thread in-process default (the kernel) does. Simulations are not bit-identical across machines or thread
    counts (on the remote box 4 and 8 threads agree to about 1e-5, 1 thread differs more), so 4 threads per worker
    keeps a run as close to the kernel as this machine allows."""
    import os
    v = os.environ.get(WORKERS_ENV, "").strip().lower()
    if v in ("off", "0", "none"):
        return None
    if not v:
        cpus = len(os.sched_getaffinity(0)) or 1  # the CPUs this process may use (an agent's taskset share)
        if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or cpus < 8 or (pairs is not None and pairs < DEFAULT_MIN_PAIRS):
            return None
        return cpus // 4, 4
    n, _, t = v.partition("x")
    n, t = int(n), int(t or 1)
    if n < 1 or t not in LOCAL_THREADS:
        raise ValueError(f"{WORKERS_ENV}={v!r}: <processes>x<threads> with threads in {LOCAL_THREADS} (the counts bit-identical to 4 threads)")
    return n, t


_WORKER_MODEL = None


def _worker_init(path: str, threads: int) -> None:
    global _WORKER_MODEL
    from . import load
    _WORKER_MODEL = load(path, threads=threads)


def _worker_simulate(chunk: list) -> list:
    """One worker's share: each (SMILES, adduct, energy key) simulated alone (batch 1), kept as the scorer keeps it."""
    from . import simulate
    out = []
    for s, a, e in chunk:
        sim = simulate(_WORKER_MODEL, [s], [float("nan") if e < 0 else e], a, INSTRUMENT, batch_size=1)[0]
        out.append(None if sim is None else strongest(sim.mz, sim.intensity))
    return out


def top_positions(ctx) -> int:
    """The scope G of a run: Context.extra[TOP_POSITIONS_KEY] when given, else TOP_POSITIONS."""
    v = (getattr(ctx, "extra", None) or {}).get(TOP_POSITIONS_KEY)
    return TOP_POSITIONS if v is None else int(v)
INSTRUMENT = "QTOF"
DIRECT = {"[M+H]+": "[M+H]+", "[M+Na]+": "[M+Na]+"}
PROXY = {"[M+NH4]+": "[M+H]+", "[M-H2O+H]+": "[M+H]+", "[M-2H2O+H]+": "[M+H]+"}
ENERGY_POLICY = "fixed"  # "fixed": FIXED_ENERGY for every spectrum (chosen, rankers/glacier/policy.py); "spectrum": a
#                          spectrum's own energy when it lists one, NaN otherwise; "nan": always GLACIER's merged embedding
FIXED_ENERGY = 35.0
TOL_DA, TOL_PPM = 0.01, 15.0
FLOOR, MEASURED_TOP, SIMULATED_TOP, BELOW_PRECURSOR = 0.005, 60, 100, 1.5
STORE_TOP = 256  # a simulation keeps its 256 strongest merged peaks (GLACIER merges to about 1,300 positive peaks)
NH3 = NH4 - PROTON
COLUMNS = ("glacier_cos", "glacier_cos_max", "glacier_cos_rank", "glacier_cos_gap", "glacier_cos_z", "glacier_n", "glacier_na_cos")


def energy_of(ev) -> float:
    """The simulation energy of a spectrum's collision_energy_ev under ENERGY_POLICY (NaN: GLACIER's merged embedding)."""
    if ENERGY_POLICY == "fixed":
        return FIXED_ENERGY
    if ENERGY_POLICY == "nan" or ev is None:
        return float("nan")
    ev = [float(e) for e in np.atleast_1d(ev) if e is not None and np.isfinite(float(e))]
    if len(ev) != 1:
        return float("nan")
    return float(round(ev[0], 1))


class Measured:
    """One comparable spectrum: the adduct GLACIER simulates for it, the energy, the fragment cut and the peaks."""
    __slots__ = ("adduct", "energy", "cut", "mz", "w")

    def __init__(self, adduct, energy, cut, mz, w):
        self.adduct, self.energy, self.cut, self.mz, self.w = adduct, energy, cut, mz, w


def measured_of(mz, it, precursor_mz, adduct, ev) -> Measured | None:
    """One comparable spectrum from a row cleaned by the pipeline (the contract: never cleaned again here)."""
    sim = (DIRECT.get(adduct) or PROXY.get(adduct)) if isinstance(adduct, str) else None
    if sim is None or precursor_mz is None or not np.isfinite(precursor_mz) or mz is None or len(mz) == 0:
        return None
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    o = np.argsort(mz, kind="stable")  # a cleaned row is sorted already
    mz, it = mz[o], it[o] / it.max()
    ion = float(precursor_mz) - (NH3 if adduct == "[M+NH4]+" else 0.0)  # the [M+H]+ ion for NH4; the precursor otherwise
    cut = ion - BELOW_PRECURSOR
    keep = (it >= FLOOR) & (mz <= cut)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return None
    if len(mz) > MEASURED_TOP:
        o = np.sort(np.argsort(-it, kind="stable")[:MEASURED_TOP])
        mz, it = mz[o], it[o]
    w = np.sqrt(it)
    return Measured(sim, energy_of(ev), cut, mz, w / np.linalg.norm(w))


def measured_spectra(rows) -> list[Measured]:
    out = []
    if rows is None or len(rows) == 0:
        return out
    evs = rows["collision_energy_ev"] if "collision_energy_ev" in rows.columns else [None] * len(rows)
    for mz, it, p, a, ev in zip(rows["ms2_mzs"], rows["ms2_normalized_intensities"], rows["precursor_mz"], rows["adduct"], evs):
        m = measured_of(mz, it, p, a, ev)
        if m is not None:
            out.append(m)
    return out


def cosine(m: Measured, smz: np.ndarray, sit: np.ndarray) -> float:
    """The matched-peak cosine of a measured spectrum and a simulation (sqrt intensities, one-to-one greedy matching)."""
    keep = smz <= m.cut
    smz, sit = smz[keep], sit[keep]
    if len(smz) > SIMULATED_TOP:
        o = np.sort(np.argsort(-sit, kind="stable")[:SIMULATED_TOP])
        smz, sit = smz[o], sit[o]
    b = np.sqrt(np.clip(sit, 0, None))
    nb = np.linalg.norm(b)
    if len(b) == 0 or nb == 0:
        return 0.0
    tol = np.maximum(TOL_DA, TOL_PPM * 1e-6 * m.mz)
    lo = np.searchsorted(smz, m.mz - tol, "left")
    hi = np.searchsorted(smz, m.mz + tol, "right")
    cnt = hi - lo
    if cnt.sum() == 0:
        return 0.0
    i = np.repeat(np.arange(len(m.mz)), cnt)
    j = np.concatenate([np.arange(x, y) for x, y in zip(lo, hi) if y > x])
    prod = m.w[i] * b[j]
    o = np.lexsort((j, i, -prod))
    used_i, used_j, s = np.zeros(len(m.mz), bool), np.zeros(len(b), bool), 0.0
    for k in o:
        if not used_i[i[k]] and not used_j[j[k]]:
            used_i[i[k]] = used_j[j[k]] = True
            s += prod[k]
    return float(s / nb)


def strongest(mz, it) -> tuple[np.ndarray, np.ndarray]:
    """A simulation as kept (in memory and in the disk cache alike): its STORE_TOP strongest merged peaks, m/z ascending."""
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    if len(mz) > STORE_TOP:
        o = np.sort(np.argsort(-it, kind="stable")[:STORE_TOP])
        mz, it = mz[o], it[o]
    return mz, it


def composition(smiles: str) -> str | None:
    from collections import Counter
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return None
    c = Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() > 1)
    return "".join(f"{el}{c[el]}" for el in sorted(c))


def _ekey(e: float) -> float:
    return -1.0 if math.isnan(e) else float(e)


class GlacierScorer(Scorer):
    name = "glacier"
    columns = COLUMNS
    version = "2"  # 2: rows taken as cleaned by the pipeline (1 cleaned them again)

    def __init__(self):
        self.model = None
        self.sims: dict = {}  # (smiles, adduct, energy key) -> (mz, intensity) or None
        self.comp: dict = {}
        self.cos: dict = {}  # (molecule signature, smiles) -> per-spectrum cosines
        self.new: list = []
        self.disk_loaded = False
        self.timing = {"simulations": 0, "simulate_s": 0.0, "compare_s": 0.0}
        self.pool, self.pool_layout = None, None  # the local layout's workers (workers_layout), started on first use

    def prepare(self, ctx: Context) -> None:
        if self.model is None:
            import torch
            from . import load
            path = find_input("glacier_msg.ckpt", local=LOCAL_CHECKPOINT)
            if path is None:
                raise FileNotFoundError("glacier_msg.ckpt: neither build/rankers/glacier/kaggle_dataset/ nor a Kaggle input dataset holds it")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.device = device
            self.path = path
            self.model = load(path, threads=max(1, min(max_threads(), int(ctx.processes or 1))), device=device)
            ctx.log(f"glacier: {path} on {device}")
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
                    ctx.log(f"glacier: {len(self.sims):,} cached simulations ({time.time() - t:.1f} s)")

    def simulate(self, pairs: list, log=print) -> None:
        from . import simulate
        todo = [p for p in dict.fromkeys(pairs) if p not in self.sims]
        if not todo:
            return
        t = time.time()
        layout = workers_layout(len(todo)) if self.device == "cpu" else None
        if layout is None:
            results = ((None if sim is None else strongest(sim.mz, sim.intensity))
                       for sim in (simulate(self.model, [s], [float("nan") if e < 0 else e], a, INSTRUMENT, batch_size=1, device=self.device)[0]
                                   for s, a, e in todo))
        else:  # the local layout: the same simulations on the workers, back in this order (imap keeps it)
            chunks = [todo[i:i + WORKER_CHUNK] for i in range(0, len(todo), WORKER_CHUNK)]
            results = (r for part in self.workers(layout, log).imap(_worker_simulate, chunks) for r in part)
        for n, (key, kept) in enumerate(zip(todo, results)):
            self.sims[key] = kept
            self.new.append(key)
            if (n + 1) % 2000 == 0:
                log(f"glacier: {n + 1:,}/{len(todo):,} simulations ({time.time() - t:.0f} s)")
                self.flush()
        secs = time.time() - t
        self.timing["simulations"] += len(todo)
        self.timing["simulate_s"] += secs
        where = "" if layout is None else f" on {layout[0]} processes of {layout[1]} threads"
        log(f"glacier: {len(todo):,} simulations in {secs:.1f} s ({1000 * secs / len(todo):.1f} ms each){where}")
        self.flush()

    def workers(self, layout: tuple[int, int], log=print):
        """The local layout's worker pool (spawned once, closed at exit)."""
        if self.pool is None or self.pool_layout != layout:
            import atexit
            from multiprocessing import get_context
            self.close()
            self.pool = get_context("spawn").Pool(layout[0], initializer=_worker_init, initargs=(str(self.path), layout[1]))
            self.pool_layout = layout
            atexit.register(self.close)
            log(f"glacier: local layout {WORKERS_ENV}={layout[0]}x{layout[1]} ({layout[0]} worker processes of {layout[1]} torch threads)")
        return self.pool

    def close(self) -> None:
        if self.pool is not None:
            self.pool.terminate()
            self.pool, self.pool_layout = None, None

    def flush(self) -> None:
        """Append the new simulations to the laptop's disk cache (nothing on Kaggle, where it does not exist)."""
        cache = getattr(self, "cache_dir", None) or sim_cache_dir()
        if not self.new or not cache.parent.is_dir():
            self.new = []
            return
        import pyarrow as pa
        import pyarrow.parquet as pq
        cache.mkdir(parents=True, exist_ok=True)
        rows = self.new
        self.new = []
        mz = [None if self.sims[k] is None else self.sims[k][0] for k in rows]
        it = [None if self.sims[k] is None else self.sims[k][1] for k in rows]
        t = pa.table({"smiles": pa.array([k[0] for k in rows], pa.string()), "adduct": pa.array([k[1] for k in rows], pa.string()),
                      "energy": pa.array([k[2] for k in rows], pa.float64()), "mz": pa.array(mz, pa.list_(pa.float64())),
                      "intensity": pa.array(it, pa.list_(pa.float64()))})
        i = len(list(cache.glob("part-*.parquet")))
        tmp = cache / f".part-{i:05d}.parquet.tmp"
        pq.write_table(t, tmp, compression="zstd")
        tmp.rename(cache / f"part-{i:05d}.parquet")

    def chosen(self, m: MoleculeInput, positions: int = TOP_POSITIONS) -> list[int]:
        """Indices of the keys simulated: the first `positions` (TOP_POSITIONS) whose composition occurs twice or more
        among them."""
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

    def score(self, molecules: list[MoleculeInput], ctx: Context) -> dict[str, np.ndarray]:
        plan = []
        g = top_positions(ctx)
        for m in molecules:
            spectra = measured_spectra(m.rows)
            idx = self.chosen(m, g) if spectra else []
            plan.append((m, spectra, idx))
        pairs = [(m.smiles[i], sp.adduct, _ekey(sp.energy)) for m, spectra, idx in plan for i in idx for sp in spectra]
        self.simulate(pairs, ctx.log)
        t = time.time()
        out = {}
        for m, spectra, idx in plan:
            X = np.full((len(m.keys), len(COLUMNS)), np.nan)
            if idx:
                sig = (m.molecule_id, tuple((sp.adduct, _ekey(sp.energy), len(sp.mz), float(sp.mz.sum())) for sp in spectra))
                cos = np.full((len(idx), len(spectra)), np.nan)
                for r, i in enumerate(idx):
                    ck = (sig, m.smiles[i])
                    if ck not in self.cos:  # a molecule's spectra are the same under every benchmark condition
                        v = np.full(len(spectra), np.nan)
                        for c, sp in enumerate(spectra):
                            sim = self.sims[(m.smiles[i], sp.adduct, _ekey(sp.energy))]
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
                comps = np.array([self.comp[m.smiles[i]] for i in idx], dtype=object)
                for c in set(comps):
                    g = np.flatnonzero((comps == c) & ~np.isnan(mean))
                    if len(g) == 0:
                        continue
                    v = mean[g]
                    rows = np.array(idx)[g]
                    X[rows, 2] = 1 + (v[None, :] > v[:, None]).sum(axis=1)
                    if len(g) >= 2:
                        srt = np.sort(v)
                        X[rows, 3] = v - np.where(v == srt[-1], srt[-2], srt[-1])
                        sd = v.std()
                        X[rows, 4] = (v - v.mean()) / sd if sd > 0 else 0.0
            out[m.molecule_id] = X
        self.timing["compare_s"] += time.time() - t
        return out


SCORER = GlacierScorer()
