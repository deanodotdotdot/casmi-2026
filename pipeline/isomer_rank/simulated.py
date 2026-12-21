"""GLACIER's simulated spectrum as a term of the score (the set ranker-glacier): the query's spectra against GLACIER's [M+H]+ simulation of
each of a molecule's first TOP candidates (pipeline/results/simulated_feature/README.md, where the term was measured
and its weight fitted).

  term(c) = c * glacier(c), for the molecule's first TOP candidates by the ranker's score (library hits not set first);
            none for the others, and none for a molecule without a comparable spectrum

glacier(c) is the mean over the molecule's comparable query spectra of the archive's matched-peak cosine (copied below
from pipeline/results/fiora/scripts/fiora_check.py, itself a copy of the archive's GLACIER scorer) with GLACIER's
simulation of c at ADDUCT, ENERGY eV and INSTRUMENT:

- the [M+H]+ family ([M+H]+, [M+NH4]+, [M-H2O+H]+, [M-2H2O+H]+) is compared with the simulation as it is; the negative
  family ([M-H]-, [M+CH2O2-H]-, [M+Cl]-, [M-H2O-H]-) with the simulation moved by -2 protons; each below its compared
  ion minus BELOW_PRECURSOR Da; [M+Na]+, [M+K]+ and any other adduct are not compared;
- square-rooted intensities; the measured spectrum's MEASURED_TOP strongest peaks at FLOOR of its base peak or more,
  the simulation's SIMULATED_TOP strongest below the cut; peaks matched one to one within max(TOL_DA, TOL_PPM),
  the strongest products first;
- a candidate GLACIER cannot simulate (an empty simulation) has cosine 0.

The simulations come from stores of GLACIER's runs (contract simulations/v1, pipeline/glacier/README.md) or are made
here, one structure at a time on THREADS torch threads per process, as the stores were made (pipeline/glacier/bulk.py),
so that a value made here is the store's value on the same machine.

On this box (the shared inputs hold glacier/: pipeline/paths.py) the stage reads by default the stores that exist
(STORES, the shared inputs') and this checkout's cache (CACHE, in its own build/), and appends what it simulates to that
cache, so that a structure is simulated once for every later run of the checkout: default_stores() and
default_cache(). Each worktree has its own cache, so that a branch that changes how GLACIER's spectra are made cannot
put them before another branch's runs. On Kaggle the code ships without build/, so nothing is read or written there.
The environment changes both defaults: PIPELINE_LOCAL_SIMULATIONS=off turns them off (the tests set it, so that they
run as the notebook does; stores or a cache named on the command line still apply), PIPELINE_SIMULATION_CACHE=DIR
names the cache (the main checkout's, for a branch that leaves GLACIER's code as it is). A simulation that raised is not cached; an empty one
(GLACIER simulated nothing) is, so it is not tried again. A simulation that raised scores 0, and the run stops when
more than MAX_RAISED_SHARE of the structures the term reads raised (simulate_missing): a share of all of them, not of
those simulated in the run, since a structure that raised is simulated again by every later run. A store or cache shard that names another setting (GLACIER's
checkpoint, adduct, energy, instrument) is not read, nor a shard that cannot be read; a cache that cannot be written
is left alone, and the run goes on.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np

from pipeline.paths import GLACIER_V2_NEG_STORE, GLACIER_V2_POS_STORE, INPUTS, OUT  # noqa: E402 (pipeline/paths.py: the shared inputs, the main checkout's build/ from a worktree; this checkout's)

ROOT = Path(__file__).resolve().parents[2]
BUILD = INPUTS  # GLACIER's stores are shared inputs, read by every checkout on this box
ADDUCT, ENERGY, INSTRUMENT = "[M+H]+", 35.0, "QTOF"  # GLACIER's setting the term was measured with
TOP = 100  # the candidates simulated per molecule: the evaluation runner's 100 the weight was fitted on
THREADS, CHUNK = 4, 16  # torch threads per process, structures per task: pipeline/glacier/bulk.py's layout
GPU_BATCH_SIZE = 32  # base CUDA batch size for molecules <= 60 heavy atoms (halved for 61..75, quartered for >75)
MULTI_GPU_MIN_STRUCTURES = 64  # minimum structures before spawning multi-GPU workers (e.g., Kaggle T4x2)
# The share of the structures GLACIER's term reads in one run that may raise before the run stops: a few failing is
# normal (the bulk run: 4 of 831,511 raised; the scored Kaggle run: 0 of 39,238), but a GLACIER that fails for many of
# them (a missing package, a broken install) would leave the score without the term and nothing would fail. The share
# is of every structure the term reads, the stores' included: a structure that raised is not cached, so a later run
# simulates it again, and a share of the run's own simulations would stop that run for one such structure.
MAX_RAISED_SHARE = 0.01
STORES = (BUILD / "glacier" / "simulations" / "MH_35eV",  # 831,511 annotated structures (pipeline/results/glacier)
          BUILD / "simulated_feature" / "simulations" / "MH_35eV",  # the evaluation datasets' candidates (results/simulated_feature)
          BUILD / "glacier" / "isomers" / "simulations" / "MH_35eV")  # 714,928 PubChem-only isomers (results/isomer_finetune)
POS_STORES = (GLACIER_V2_POS_STORE,)  # shared read-only positive GLACIER v2 store (SHA-256 verified)
NEG_STORES = (GLACIER_V2_NEG_STORE,)  # shared read-only negative GLACIER v2 store (SHA-256 verified)
CACHE = OUT / "glacier" / "cache" / "MH_35eV"  # what the stage simulated on this box, appended run by run
ENV_LOCAL, ENV_CACHE = "PIPELINE_LOCAL_SIMULATIONS", "PIPELINE_SIMULATION_CACHE"


def local_off() -> bool:
    return os.environ.get(ENV_LOCAL, "").strip().lower() in ("off", "0", "no", "false")


def default_cache() -> Path | None:
    """The cache the stage reads first and appends to: PIPELINE_SIMULATION_CACHE when set, else CACHE (this checkout's)
    when the shared inputs hold glacier/ (this box, from any checkout); None when PIPELINE_LOCAL_SIMULATIONS is off or elsewhere (Kaggle)."""
    if local_off():
        return None
    named = os.environ.get(ENV_CACHE, "").strip()
    if named:
        return Path(named)
    return CACHE if (BUILD / "glacier").is_dir() else None


def default_stores() -> list[Path]:
    """The stores read by default: those of STORES that exist; none when PIPELINE_LOCAL_SIMULATIONS is off."""
    return [] if local_off() else [d for d in STORES if d.is_dir()]


def default_pos_stores() -> list[Path]:
    """Shared read-only positive GLACIER v2 stores that exist; empty when PIPELINE_LOCAL_SIMULATIONS is off or on Kaggle."""
    if local_off() or os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return []
    return [d for d in POS_STORES if d.is_dir()]


def default_neg_stores() -> list[Path]:
    """Shared read-only negative GLACIER v2 stores that exist; empty when PIPELINE_LOCAL_SIMULATIONS is off or on Kaggle."""
    if local_off() or os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return []
    return [d for d in NEG_STORES if d.is_dir()]

# the archive's comparison (pipeline/results/fiora/scripts/fiora_check.py; legacy: predict/scorers/glacier/_scorer.py)
PROTON, NH4, CL, HCOOH = 1.007276, 18.033823, 34.969402, 46.005479  # clean/adducts.py
FAMILY = {"[M+H]+": "H", "[M+NH4]+": "H", "[M-H2O+H]+": "H", "[M-2H2O+H]+": "H",
          "[M-H]-": "N", "[M+CH2O2-H]-": "N", "[M+Cl]-": "N", "[M-H2O-H]-": "N"}
FAMILY_POS_EXTENDED = {**FAMILY, "[M+Na]+": "H", "[M+K]+": "H"}
ION_LOSS = {"[M+NH4]+": NH4 - PROTON, "[M+CH2O2-H]-": HCOOH, "[M+Cl]-": CL + PROTON}
TOL_DA, TOL_PPM = 0.01, 15.0
FLOOR, MEASURED_TOP, SIMULATED_TOP, BELOW_PRECURSOR = 0.005, 60, 100, 1.5
ENERGY_GRID = (20.0, 35.0, 40.0, 60.0, 80.0)
ENVEDA_MERGE_WEIGHTS = ((20.0, 0.507), (40.0, 0.331), (60.0, 0.162))
METRICS = ("cosine", "entropy", "hybrid")
NULL_ENERGY_POLICIES = ("35ev", "merge204060")
NEG_NULL_ENERGY_POLICIES = ("35ev", "merge204060", "inherit", "match")
MERGE_MODES = ("bpi", "equal")
METRIC_SCOPES = ("all", "pos_only")
NEG_MODES = ("mh35", "adduct_energy")
ION_LOSS_MODES = ("legacy", "keep_formate_mh", "precursor_only")
POS_MODES = ("mh", "adduct_energy")
NEG_INSTRUMENTS = ("timsTOF", "Orbitrap", "QTOF", "auto")
_STORE_ADDUCT_ALIASES = {
    "[M+CHO2]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M-H4O2+H]+": "[M-2H2O+H]+",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H3N+H]+": "[M+NH4]+",
}
BPI_DECAY_RATE = 0.0285  # calibrated from Enveda 20/40/60 eV BPI decay (0.507 / 0.331 / 0.162)
RULE = ("c * the mean over the molecule's comparable query spectra of the archive's matched-peak cosine with GLACIER's [M+H]+ simulation at 35 eV "
        "(QTOF) of each of its first TOP candidates by the ranker's score: the [M+H]+ family against the simulation, the negative family against it "
        "moved by -2 protons, below the compared ion minus 1.5 Da; [M+Na]+ and [M+K]+ not compared; sqrt intensities, the measured 60 and "
        "simulated 100 strongest peaks, one-to-one matching within max(0.01 Da, 15 ppm); an empty simulation scores 0; no term for the other "
        "candidates or for a molecule without a comparable spectrum; the order: score + term, ties by the formula's rank, then the candidates' order")


def peaks_of(mz, it, precursor_mz, adduct, ion_loss_mode: str = "legacy", *, allow_extended_adducts: bool = False, strip_ion_loss: bool = True):
    """A cleaned row's peaks as the archive compares them: at or above FLOOR of the base peak, at or below the cut
    (the compared ion minus BELOW_PRECURSOR), the MEASURED_TOP strongest; (cut, mz, unit sqrt weights).

    `ion_loss_mode`: 'legacy' (exact ION_LOSS cut), 'keep_formate_mh' (omit HCOOH cut on [M+CH2O2-H]- so [M-H]- is
    retained while precursor is still stripped), or 'precursor_only' (strip only precursor - BELOW_PRECURSOR).
    When `allow_extended_adducts=True`, also admits `[M+Na]+` and `[M+K]+` (native GLACIER v3 positive routing).
    When `strip_ion_loss=False`, keeps peaks up to `precursor_mz - BELOW_PRECURSOR` instead of subtracting `ION_LOSS`,
    preserving intact `[M-H]-` and Cl-retaining `[F+Cl]-` fragments (for `adduct_ion_channels=True` negative models)
    and intact `[M+H]+` / `[F+NH4]+` fragments (for `pos_adduct_channels=True` positive models)."""
    if ion_loss_mode not in ION_LOSS_MODES:
        raise ValueError(f"ion_loss_mode {ion_loss_mode!r}: one of {ION_LOSS_MODES}")
    fam_map = FAMILY_POS_EXTENDED if allow_extended_adducts else FAMILY
    if adduct not in fam_map or precursor_mz is None or not np.isfinite(precursor_mz) or mz is None or len(mz) == 0:
        return None
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o] / it.max()
    if (not strip_ion_loss) or ion_loss_mode == "precursor_only":
        ion_loss = 0.0
    elif ion_loss_mode == "keep_formate_mh" and adduct == "[M+CH2O2-H]-":
        ion_loss = 0.0
    else:
        ion_loss = ION_LOSS.get(adduct, 0.0)
    cut = float(precursor_mz) - ion_loss - BELOW_PRECURSOR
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


def comparable(mz, it, precursor_mz, adduct, ion_loss_mode: str = "legacy", *, allow_extended_adducts: bool = False, strip_ion_loss: bool = True):
    """A query spectrum as GLACIER's simulation is compared with it: (cut, m/z, unit sqrt weights, shift of the
    simulation), or None when its adduct has no comparison or nothing is left below the cut."""
    p = peaks_of(mz, it, precursor_mz, adduct, ion_loss_mode=ion_loss_mode, allow_extended_adducts=allow_extended_adducts, strip_ion_loss=strip_ion_loss)
    if p is None:
        return None
    fam_map = FAMILY_POS_EXTENDED if allow_extended_adducts else FAMILY
    shift = -2 * PROTON if fam_map[adduct] == "N" else 0.0
    return p[0], p[1], p[2], shift


def candidate_cosine(spectra: list, sim_mz, sim_it) -> float:
    """The mean over a molecule's comparable spectra of the archive's cosine with one simulation (0 for an empty one)."""
    sim_mz, sim_it = np.asarray(sim_mz, np.float64), np.asarray(sim_it, np.float64)
    return float(np.mean([cosine(cut, mz, w, sim_mz + shift, sim_it) for cut, mz, w, shift in spectra]))


# ------------------------------------------------------------------------------------------------------ the spectra

def query_spectra(path, molecules: list[str]) -> tuple[dict, dict]:
    """{molecule code: [comparable spectra]} for the molecules (sorted ids; a code is the position there) and the
    counts. Every row of the cleaned file is read, its adduct label through clean.adducts.norm_adduct."""
    import pyarrow.parquet as pq

    from clean.adducts import norm_adduct
    t = pq.read_table(path, columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
                      filters=[("molecule_id", "in", list(molecules))] if molecules else None)
    pos = {m: i for i, m in enumerate(molecules)}
    out: dict = {}
    counts = {"rows": t.num_rows, "compared": 0, "not_compared_adduct": 0, "nothing_below_the_cut": 0}
    for m, a, p, mz, it in zip(*(t.column(c).to_pylist() for c in ("molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"))):
        if m not in pos:
            continue
        a = norm_adduct(a)
        if a not in FAMILY:
            counts["not_compared_adduct"] += 1
            continue
        c = comparable(mz, it, p, a)
        if c is None:
            counts["nothing_below_the_cut"] += 1
            continue
        counts["compared"] += 1
        out.setdefault(pos[m], []).append(c)
    counts["molecules_with_a_comparable_spectrum"] = len(out)
    return out, counts


# -------------------------------------------------------------------------------------------------- the simulations

def _matches(setting: dict | None, glacier_sha256: str | None, adduct: str = ADDUCT, energy: float = ENERGY,
             instrument: str = INSTRUMENT, *, require_sha256: bool = False) -> bool:
    """Whether a store's or a shard's setting (None: it names none) matches the requested checkpoint, adduct, energy and
    instrument. When `require_sha256=True` and `glacier_sha256` is provided, a missing or empty checkpoint SHA-256 is rejected."""
    if not setting:
        return not (require_sha256 and glacier_sha256)
    sha = setting.get("checkpoint_sha256")
    if glacier_sha256:
        if sha:
            if sha != glacier_sha256:
                return False
        elif require_sha256:
            return False
    e = setting.get("energy_ev")
    sa = setting.get("adduct")
    sa_norm = None if sa is None else _STORE_ADDUCT_ALIASES.get(sa, sa)
    ad_norm = _STORE_ADDUCT_ALIASES.get(adduct, adduct)
    return sa_norm in (None, ad_norm) and (e is None or float(e) == float(energy)) and setting.get("instrument") in (None, instrument)


def store_setting(directory: Path) -> dict | None:
    """A store's setting from its record.json (bulk.py's): checkpoint_sha256, adduct, energy_ev, instrument."""
    r = Path(directory) / "record.json"
    try:
        rec = json.loads(r.read_text()) if r.exists() else None
    except (OSError, ValueError):
        return None
    return None if not isinstance(rec, dict) else {k: rec.get(k) for k in ("checkpoint_sha256", "adduct", "energy_ev", "instrument")}


def shard_setting(schema) -> dict | None:
    """A cache shard's setting from its metadata (append_to_store's); None for a shard that names none (bulk.py's)."""
    md = schema.metadata or {}
    if b"glacier_sha256" not in md:
        return None
    text = lambda k: (md.get(k) or b"").decode() or None  # noqa: E731
    return {"checkpoint_sha256": text(b"glacier_sha256"), "adduct": text(b"adduct"), "energy_ev": text(b"energy"), "instrument": text(b"instrument")}


def store_lookup(stores, smiles: set, glacier_sha256: str | None = None, log=None,
                 adduct: str = ADDUCT, energy: float = ENERGY, instrument: str = INSTRUMENT,
                 *, require_sha256: bool = False) -> dict:
    """{smiles: (mz, intensity)} of the given SMILES held by the stores (simulations/v1 shards); the first store
    holding a SMILES wins, and within a store the first shard. A SMILES GLACIER could not simulate is held with empty
    arrays. Per store, every shard's SMILES are matched against the wanted ones at once, and only the shards with a
    match are read; the arrays are float64 views of the shard's buffers, the values as stored.

    A store whose record.json, or a shard whose metadata, names another setting (another GLACIER checkpoint when
    `glacier_sha256` is given, another adduct, energy or instrument) is skipped, and so is a shard that cannot be read
    (a file left half-written); `log` is told of each. When `require_sha256=True` and `glacier_sha256` is provided,
    every accepted shard must carry an explicit matching `glacier_sha256` (or belong to a store whose `record.json`
    matches `glacier_sha256`)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    say = log or (lambda *a: None)
    out: dict = {}
    want = set(smiles)
    for d in stores or ():
        if not want:
            break
        d_setting = store_setting(d)
        if not _matches(d_setting, glacier_sha256, adduct=adduct, energy=energy, instrument=instrument):
            say(f"  GLACIER: the store {d} names another setting ({d_setting}): skipped")
            continue
        dir_sha_ok = bool(glacier_sha256 and d_setting and d_setting.get("checkpoint_sha256") == glacier_sha256)
        parts, cols, skipped = [], [], 0
        for p in sorted(Path(d).glob("part-*.parquet")):
            try:
                f = pq.ParquetFile(p)
                s_setting = shard_setting(f.schema_arrow)
                need_shard_sha = bool(require_sha256 and glacier_sha256 and not (s_setting is None and dir_sha_ok))
                if not _matches(s_setting, glacier_sha256, adduct=adduct, energy=energy, instrument=instrument, require_sha256=need_shard_sha):
                    skipped += 1
                    continue
                cols.append(f.read(columns=["smiles"]).column("smiles").cast(pa.large_string()).combine_chunks())
                parts.append(p)
            except (OSError, pa.ArrowException) as e:
                say(f"  GLACIER: {p} cannot be read ({type(e).__name__}): skipped")
        if skipped:
            say(f"  GLACIER: {skipped} shard(s) of {d} name another setting: skipped")
        if not parts:
            continue
        hit = pc.is_in(pa.chunked_array(cols, pa.large_string()), value_set=pa.array(list(want), pa.large_string()))
        hit = hit.to_numpy(zero_copy_only=False) if hasattr(hit, "to_numpy") else np.asarray(hit)
        start = 0
        for p, c in zip(parts, cols):
            h = hit[start:start + len(c)]
            start += len(c)
            if not h.any():
                continue
            try:
                t = pq.read_table(p, columns=["smiles", "mz", "intensity"]).filter(pa.array(h))
            except (OSError, pa.ArrowException) as e:
                say(f"  GLACIER: {p} payload cannot be read ({type(e).__name__}): skipped")
                continue
            sm = t.column("smiles").to_pylist()
            arrays = []
            for name in ("mz", "intensity"):
                a = t.column(name).combine_chunks()
                off = a.offsets.to_numpy()
                vals = a.values.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                arrays.append((off, vals))
            (om, vm), (oi, vi) = arrays
            for i, x in enumerate(sm):
                if x in want:
                    out[x] = (vm[om[i]:om[i + 1]], vi[oi[i]:oi[i + 1]])
                    want.discard(x)
        if not want:
            break
    return out


_MODEL = None
_IS_TIMSTOF = False
_SIM_ADDUCT = ADDUCT
_SIM_ENERGY = ENERGY
_SIM_INSTRUMENT = INSTRUMENT


def _init(checkpoint: str, threads: int, adduct: str = ADDUCT, energy: float = ENERGY, instrument: str = INSTRUMENT) -> None:
    global _MODEL, _IS_TIMSTOF, _SIM_ADDUCT, _SIM_ENERGY, _SIM_INSTRUMENT
    from pipeline.glacier.timstof import is_timstof_checkpoint, load_checkpoint
    _SIM_ADDUCT, _SIM_ENERGY, _SIM_INSTRUMENT = adduct, float(energy), instrument
    _IS_TIMSTOF = is_timstof_checkpoint(checkpoint)
    if _IS_TIMSTOF:
        _MODEL = load_checkpoint(checkpoint, threads=threads, device="cpu")
    else:
        from pipeline.glacier import load
        _MODEL = load(checkpoint, threads=threads)


def _simulate(chunk: list) -> list:
    """[smiles, ...] -> [(smiles, glacier_smiles, mz, intensity, peaks_merged, error), ...], each structure alone
    (batch 1), as bulk.py's _work."""
    from pipeline.glacier import simulate, strongest
    if _IS_TIMSTOF:
        from pipeline.glacier.timstof import simulate_timstof
    rows = []
    for smiles in chunk:
        gs, mz, it, merged, err = None, np.zeros(0), np.zeros(0), 0, ""
        try:
            if _IS_TIMSTOF:
                sim = simulate_timstof(_MODEL, [smiles], [_SIM_ENERGY], _SIM_ADDUCT, _SIM_INSTRUMENT, batch_size=1)[0]
            else:
                sim = simulate(_MODEL, [smiles], [_SIM_ENERGY], _SIM_ADDUCT, _SIM_INSTRUMENT, batch_size=1)[0]
            if sim is not None:
                gs, merged = sim.smiles, len(sim.mz)
                mz, it = strongest(sim.mz, sim.intensity)
        except Exception as e:  # noqa: BLE001  one structure must not stop the stage: it scores 0 and is counted (simulate_missing stops it when many raise)
            err = f"{type(e).__name__}: {e}"[:300]
        rows.append((smiles, gs, mz, it, merged, err))
    return rows


def append_to_store(directory, rows: list, keys: dict | None = None, glacier_sha256: str | None = None,
                    adduct: str = ADDUCT, energy: float = ENERGY, instrument: str = INSTRUMENT) -> Path | None:
    """Append simulations to a store (contract simulations/v1) as one new shard: `rows` as _simulate gives them, the
    raised ones left out; `keys` maps a SMILES to its competition key. The shard is written under a temporary name
    and renamed, under a name of its own (part-c<time>-<pid>-<random>.parquet), so that runs appending at once do not
    collide; writes.jsonl beside the shards logs each append. Returns the shard, or None when nothing was appended."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows = [r for r in rows if not r[5]]
    if not rows:
        return None
    directory = Path(directory)
    if INPUTS.resolve() != OUT.resolve() and directory.resolve().is_relative_to(INPUTS.resolve()):
        raise PermissionError(f"refusing to write GLACIER simulations inside shared read-only INPUTS: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    keys = keys or {}
    t = pa.table({"molecule_key": pa.array([keys.get(r[0]) for r in rows], pa.string()), "smiles": pa.array([r[0] for r in rows], pa.string()),
                  "glacier_smiles": pa.array([r[1] for r in rows], pa.string()), "adduct": pa.array([adduct] * len(rows), pa.string()),
                  "energy": pa.array([float(energy)] * len(rows), pa.float64()), "instrument": pa.array([instrument] * len(rows), pa.string()),
                  "mz": pa.array([np.asarray(r[2], np.float64) for r in rows], pa.list_(pa.float64())),
                  "intensity": pa.array([np.asarray(r[3], np.float64) for r in rows], pa.list_(pa.float64())),
                  "peaks_merged": pa.array([int(r[4]) for r in rows], pa.int32()), "error": pa.array([""] * len(rows), pa.string())})
    t = t.replace_schema_metadata({"glacier_sha256": glacier_sha256 or "", "adduct": adduct, "energy": str(float(energy)), "instrument": instrument,
                                   "written": time.strftime("%Y-%m-%d %H:%M:%S")})
    part = directory / f"part-c{time.strftime('%Y%m%d%H%M%S')}-{os.getpid()}-{uuid.uuid4().hex[:8]}.parquet"
    tmp = part.with_suffix(".parquet.tmp")
    pq.write_table(t, tmp, compression="zstd")
    with open(tmp, "rb") as f:  # on disk before it takes the name the readers look for
        os.fsync(f.fileno())
    tmp.rename(part)
    with open(directory / "writes.jsonl", "a") as f:
        f.write(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "shard": part.name, "rows": len(rows), "glacier_sha256": glacier_sha256,
                            "adduct": adduct, "energy": float(energy), "instrument": instrument}) + "\n")
    return part


def _resolve_device(device: str | None = "auto") -> str:
    """Resolve GLACIER inference device: `"auto"` selects `"cuda"` when CUDA is available, else `"cpu"`."""
    if device == "cpu":
        return "cpu"
    import torch
    if device is None or device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    dev = str(device)
    if dev.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"GLACIER requested device={dev!r}, but CUDA is not available")
    return dev


def _size_buckets(items: list[tuple[int, str, int]], base_batch: int = GPU_BATCH_SIZE) -> list[list[tuple[int, str, int]]]:
    """Partition `(orig_idx, smiles, heavy_atoms)` items (pre-sorted by heavy_atoms) into size-safe GPU batches.
    Modeled after `simulate_gpu.py`: <=60 heavy atoms use `base_batch`, 61..75 use `max(4, base_batch // 2)`,
    and >75 use `max(2, base_batch // 4)`, never mixing small (<=60) with large (>60) or medium (<=75) with >75."""
    base = max(1, int(base_batch))
    ordered = sorted(items, key=lambda x: (x[2], x[1], x[0]))
    buckets: list[list[tuple[int, str, int]]] = []
    n, i = len(ordered), 0
    while i < n:
        ha = int(ordered[i][2])
        if ha <= 60:
            bs, cap = base, 60
        elif ha <= 75:
            bs, cap = min(base, max(4, base // 2)), 75
        else:
            bs, cap = min(base, max(2, base // 4)), None
        j = min(n, i + bs)
        if cap is not None:
            while j > i + 1 and int(ordered[j - 1][2]) > cap:
                j -= 1
        buckets.append(ordered[i:j])
        i = j
    return buckets


def _model_max_degree(model) -> int:
    """Return Graphormer degree_encoder embedding table size (default 8) for pre-GPU index bounds checks."""
    try:
        return int(model.root_module.graph_node_feature.degree_encoder.num_embeddings)
    except AttributeError:
        from pipeline.glacier.timstof import MAX_DEGREE
        return MAX_DEGREE


def _simulate_gpu_one(model, smiles: str, device: str, adduct: str = ADDUCT, energy: float = ENERGY,
                      instrument: str = INSTRUMENT, is_timstof: bool = False) -> tuple:
    """Simulate one structure on `device`, catching any exception so one bad SMILES never fails a batch."""
    import torch

    from pipeline.glacier import simulate, strongest
    from pipeline.glacier.timstof import simulable_smiles
    if is_timstof:
        from pipeline.glacier.timstof import simulate_timstof
    gs, mz, it, merged, err = None, np.zeros(0), np.zeros(0), 0, ""
    try:
        if simulable_smiles(smiles, adduct=adduct, max_degree=_model_max_degree(model)) is None:
            return (smiles, None, np.zeros(0), np.zeros(0), 0, "")
        if is_timstof:
            sim = simulate_timstof(model, [smiles], [float(energy)], adduct, instrument, batch_size=1, device=device)[0]
        else:
            sim = simulate(model, [smiles], [float(energy)], adduct, instrument, batch_size=1, device=device)[0]
        if sim is not None:
            gs, merged = sim.smiles, len(sim.mz)
            mz, it = strongest(sim.mz, sim.intensity)
    except Exception as e:  # noqa: BLE001
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        err = f"{type(e).__name__}: {e}"[:300]
    return (smiles, gs, mz, it, merged, err)


def _simulate_gpu_buckets(model, smiles_list: list[str], device: str, batch_size: int = GPU_BATCH_SIZE, log=None,
                          adduct: str = ADDUCT, energy: float = ENERGY, instrument: str = INSTRUMENT,
                          is_timstof: bool = False) -> list:
    """Run batched fp32 GPU GLACIER simulation over `smiles_list` using size-safe bucketing, with pre-GPU bounds
    validation (preventing fatal CUDA device-side asserts on degree >= 8 / <3-atom / 0-bond / unkekulizable structures;
    pre-filtered structures return empty arrays on GPU rather than raising as on CPU) and automatic single-structure
    fallback on any batch exception so one bad SMILES never kills a batch."""
    import torch
    from rdkit import Chem, RDLogger

    from pipeline.glacier import simulate, strongest
    from pipeline.glacier.timstof import simulable_smiles
    if is_timstof:
        from pipeline.glacier.timstof import simulate_timstof
    RDLogger.DisableLog("rdApp.*")
    max_deg = _model_max_degree(model)
    rows: list = [None] * len(smiles_list)
    valid: list[tuple[int, str, int]] = []
    for idx, s in enumerate(smiles_list):
        try:
            canon = simulable_smiles(s, adduct=adduct, max_degree=max_deg)
            if canon is None:
                rows[idx] = (s, None, np.zeros(0), np.zeros(0), 0, "")
                continue
            mol = Chem.MolFromSmiles(canon)
            if mol is None:
                rows[idx] = (s, None, np.zeros(0), np.zeros(0), 0, "")
                continue
            valid.append((idx, s, int(mol.GetNumAtoms())))
        except Exception as e:  # noqa: BLE001
            rows[idx] = (s, None, np.zeros(0), np.zeros(0), 0, f"{type(e).__name__}: {e}"[:300])
    buckets = _size_buckets(valid, base_batch=batch_size)
    t0, last, done = time.time(), time.time(), len(smiles_list) - len(valid)
    for bucket in buckets:
        bsmiles = [s for _, s, _ in bucket]
        try:
            if is_timstof:
                sims = simulate_timstof(model, bsmiles, [float(energy)] * len(bsmiles), adduct, instrument, batch_size=len(bsmiles), device=device)
            else:
                sims = simulate(model, bsmiles, [float(energy)] * len(bsmiles), adduct, instrument, batch_size=len(bsmiles), device=device)
            for (idx, s, _), sim in zip(bucket, sims):
                if sim is not None:
                    mz, it = strongest(sim.mz, sim.intensity)
                    rows[idx] = (s, sim.smiles, mz, it, len(sim.mz), "")
                else:
                    rows[idx] = (s, None, np.zeros(0), np.zeros(0), 0, "")
        except Exception:  # noqa: BLE001  fall back to single-structure simulation so one bad SMILES never kills a batch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            for idx, s, _ in bucket:
                rows[idx] = _simulate_gpu_one(model, s, device, adduct=adduct, energy=energy, instrument=instrument, is_timstof=is_timstof)
        done += len(bucket)
        if log is not None and time.time() - last > 60:
            el = time.time() - t0
            log(f"    GLACIER GPU ({device}): {done:,} of {len(smiles_list):,} structures ({done / max(el, 1e-6):.1f} per second)")
            last = time.time()
    return rows


def _simulate_gpu_shard(args: tuple) -> list:
    """Spawned GPU worker: select `device`, disable TF32, load GLACIER on `device`, simulate its shard in size-safe fp32 batches."""
    if len(args) == 5:
        checkpoint, device, smiles_list, batch_size, threads = args
        adduct, energy, instrument = ADDUCT, ENERGY, INSTRUMENT
    else:
        checkpoint, device, smiles_list, batch_size, threads, adduct, energy, instrument = args
    import torch

    from pipeline.glacier.timstof import is_timstof_checkpoint, load_checkpoint
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    is_timstof = is_timstof_checkpoint(checkpoint)
    if is_timstof:
        model = load_checkpoint(checkpoint, threads=threads, device=device)
    else:
        from pipeline.glacier import load
        model = load(checkpoint, threads=threads, device=device)
    try:
        return _simulate_gpu_buckets(model, smiles_list, device=device, batch_size=batch_size, log=print,
                                     adduct=adduct, energy=energy, instrument=instrument, is_timstof=is_timstof)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _validate_multi_setting(adduct: str, energy: float, instrument: str, is_timstof: bool, model=None) -> tuple[str, float, str]:
    """Validate `(adduct, energy, instrument)` upfront for `simulate_missing_multi`."""
    import math
    from pipeline.glacier import ADDUCTS as LEGACY_ADDUCTS
    from pipeline.glacier import INSTRUMENTS as LEGACY_INSTRUMENTS
    from pipeline.glacier.timstof import SUPPORTED_ADDUCTS, normalize_glacier_adduct

    ad = str(adduct)
    ev = float("nan") if energy is None else float(energy)
    inst = str(instrument)
    if not math.isnan(ev) and (not math.isfinite(ev) or ev < 0.0):
        raise ValueError(f"collision energy must be a nonnegative finite value in eV (or None): {energy!r}")
    if is_timstof:
        norm_ad = normalize_glacier_adduct(ad)
        if norm_ad not in SUPPORTED_ADDUCTS and ad not in SUPPORTED_ADDUCTS:
            raise ValueError(f"unsupported adduct {ad!r}; expected one of {SUPPORTED_ADDUCTS}")
        if model is not None:
            valid_inst = model.inten_instruments if getattr(model, "inten_instruments", ()) else ("Orbitrap", "QTOF")
            if inst not in valid_inst and not (not getattr(model, "inten_instruments", ()) and inst == "timsTOF"):
                raise ValueError(f"instrument {inst!r} not in {valid_inst}")
    else:
        if ad not in LEGACY_ADDUCTS:
            raise ValueError(f"adduct {ad!r}: the release checkpoints were trained on {LEGACY_ADDUCTS}")
        if inst not in LEGACY_INSTRUMENTS:
            raise ValueError(f"instrument {inst!r}: one of {LEGACY_INSTRUMENTS}")
    return ad, ev, inst


def _size_tier(heavy_atoms: int, base_batch: int) -> tuple[int, int]:
    """Return `(tier_id, max_batch_items)` matching `_size_buckets` heavy-atom caps (`<=60`, `61..75`, `>75`)."""
    base = max(1, int(base_batch))
    ha = int(heavy_atoms)
    if ha <= 60:
        return 0, base
    if ha <= 75:
        return 1, min(base, max(4, base // 2))
    return 2, min(base, max(2, base // 4))


def _run_prepared_multi_batch(
    model,
    batch_items: list[tuple[str, dict, tuple[str, float, str]]],
    device: str,
    is_timstof: bool,
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Run one molecule-grouped multi-(adduct, energy, instrument) batch from precomputed `features_of()` dicts.
    Deduplicates Graphormer inputs per unique SMILES when `is_timstof` and multiple settings share a molecule so
    `edge_input` H2D transfer, `GraphAttnBias`, and atom/degree embeddings run strictly once per unique SMILES
    (exact FP32 parity < 1e-5). Validates all embedding indices on CPU before transferring tensors to `device`."""
    import warnings
    import torch

    from pipeline.glacier import merge_rows, strongest
    from pipeline.glacier.timstof import prepare, prepare_dedup, to_device, validate_batch_indices

    adducts = [item[2][0] for item in batch_items]
    energies = [item[2][1] for item in batch_items]
    instruments = [item[2][2] for item in batch_items]
    inten_insts = getattr(model, "inten_instruments", ()) if is_timstof else ()

    unique_feats: list[dict] = []
    mol_idx: list[int] = []
    seen_pos: dict[str, int] = {}
    for canon, feat, _ in batch_items:
        p = seen_pos.get(canon)
        if p is None:
            p = len(unique_feats)
            seen_pos[canon] = p
            unique_feats.append(feat)
        mol_idx.append(p)

    use_dedup = is_timstof and len(unique_feats) < len(batch_items)
    if use_dedup:
        cpu_batch = prepare_dedup(unique_feats, mol_idx, energies, adducts, instruments, inten_insts)
    else:
        feats = [item[1] for item in batch_items]
        cpu_batch = prepare(feats, energies, adducts, instruments, inten_insts)
    validate_batch_indices(cpu_batch, model)
    batch = to_device(cpu_batch, device)
    uniq_idx = inv_idx = None
    if is_timstof and not use_dedup and len(batch_items) > 1:
        seen_c: dict[str, int] = {}
        u_list: list[int] = []
        inv_list: list[int] = []
        for idx, item in enumerate(batch_items):
            uid = seen_c.get(item[0])
            if uid is None:
                uid = len(u_list)
                seen_c[item[0]] = uid
                u_list.append(idx)
            inv_list.append(uid)
        if len(u_list) < len(batch_items):
            uniq_idx = torch.tensor(u_list, dtype=torch.long, device=batch["num_atoms"].device)
            inv_idx = torch.tensor(inv_list, dtype=torch.long, device=batch["num_atoms"].device)

    from pipeline.amp_utils import amp_context

    with torch.inference_mode(), amp_context(batch["num_atoms"].device, use_amp=bool(is_timstof)), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
        if is_timstof:
            pred = model.forward(
                batch["graphormer"],
                batch["num_atoms"],
                batch["adducts"],
                batch["collision_engs"],
                root_form_vecs=batch["root_form_vecs"],
                masses=batch["masses"],
                adduct_mass_shifts=batch["adduct_mass_shifts"],
                atom_form_vecs=batch["atom_form_vecs"],
                adj_matrices=batch["adj_matrices"],
                atom_hs=batch["atom_hs"],
                total_hs=batch["total_hs"],
                instruments=batch["instruments"],
                inten_instruments=batch.get("inten_instruments"),
                is_timstof=batch.get("is_timstof"),
                _unique_mol_idx=uniq_idx,
                _mol_inv_idx=inv_idx,
                unique_graphormer=batch.get("unique_graphormer"),
                mol_idx=batch.get("mol_idx"),
                fast_inference=(batch["num_atoms"].device.type != "cpu"),
            )
        else:
            pred = model.forward(
                batch["graphormer"],
                batch["num_atoms"],
                batch["adducts"],
                batch["collision_engs"],
                root_form_vecs=batch["root_form_vecs"],
                masses=batch["masses"],
                adduct_mass_shifts=batch["adduct_mass_shifts"],
                atom_form_vecs=batch["atom_form_vecs"],
                adj_matrices=batch["adj_matrices"],
                atom_hs=batch["atom_hs"],
                total_hs=batch["total_hs"],
                instruments=batch["instruments"] if getattr(model, "embed_instrument", False) else None,
            )
        res = model._assemble_spec_frag(pred, batch["adduct_mass_shifts"])

    upper, nbins = float(model.upper_limit), int(model.num_bins)
    out: list[tuple[np.ndarray, np.ndarray, int]] = []
    for j in range(len(batch_items)):
        spec = res["spec"][j].detach().cpu().numpy().astype(np.float64)
        mz_m, it_m = merge_rows(spec[:, 0], spec[:, 1], upper, nbins)
        mz, it = strongest(mz_m, it_m)
        out.append((mz, it, len(mz_m)))
    return out


def _simulate_multi_buckets(
    model,
    mol_jobs: list[tuple[str, list[tuple[str, float, str]]]],
    device: str,
    batch_size: int = GPU_BATCH_SIZE,
    log=None,
    is_timstof: bool = False,
) -> list[tuple[tuple[str, float, str], tuple]]:
    """Run molecule-grouped multi-(adduct, energy, instrument) GLACIER simulation over `mol_jobs`.

    Computes Graphormer `features_of()` strictly once per unique valid canonical SMILES, preserves pre-GPU
    `simulable_smiles` and `validate_batch_indices` guards, keeps all requested `(adduct, energy, instrument)` jobs of
    a molecule together in size-safe buckets (`<=60`, `61..75`, `>75` heavy atoms), and falls back to single-job
    execution on any batch exception without recomputing `features_of()`."""
    import torch
    from rdkit import Chem, RDLogger

    from pipeline.glacier import timstof as _timstof

    RDLogger.DisableLog("rdApp.*")
    max_deg = _model_max_degree(model)
    results: list[tuple[tuple[str, float, str], tuple]] = []

    canon_ha: dict[str, int] = {}
    canon_settings: dict[str, set[tuple[str, float, str]]] = {}
    canon_setting_to_raws: dict[tuple[str, tuple[str, float, str]], list[str]] = {}
    total_jobs = sum(len(settings) for _, settings in mol_jobs)
    done_jobs = 0

    for raw_smi, settings in mol_jobs:
        if not settings:
            continue
        # Validate every requested setting for this raw SMILES upfront via pre-GPU simulable_smiles guard
        first_adduct = settings[0][0]
        try:
            canon = _timstof.simulable_smiles(raw_smi, adduct=first_adduct, max_degree=max_deg)
            if canon is None:
                for st in settings:
                    results.append((st, (raw_smi, None, np.zeros(0), np.zeros(0), 0, "")))
                    done_jobs += 1
                continue
            # Also validate remaining adducts in case any setting names a distinct adduct
            for st in settings[1:]:
                _timstof.normalize_glacier_adduct(st[0])
            mol = Chem.MolFromSmiles(canon)
            if mol is None:
                for st in settings:
                    results.append((st, (raw_smi, None, np.zeros(0), np.zeros(0), 0, "")))
                    done_jobs += 1
                continue
            ha = int(mol.GetNumAtoms())
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:300]
            for st in settings:
                results.append((st, (raw_smi, None, np.zeros(0), np.zeros(0), 0, err)))
                done_jobs += 1
            continue
        canon_ha[canon] = ha
        c_set = canon_settings.setdefault(canon, set())
        for st in settings:
            c_set.add(st)
            canon_setting_to_raws.setdefault((canon, st), []).append(raw_smi)

    ordered_canons = sorted(canon_ha, key=lambda c: (canon_ha[c], c))
    buf: list[tuple[str, dict, tuple[str, float, str]]] = []
    cur_tier: int | None = None
    cur_bs: int = max(1, int(batch_size))
    t0, last = time.time(), time.time()

    def _flush() -> None:
        nonlocal done_jobs, last
        if not buf:
            return
        try:
            outs = _run_prepared_multi_batch(model, buf, device=device, is_timstof=is_timstof)
            for (c, _, st), (mz, it, merged) in zip(buf, outs):
                for raw_s in canon_setting_to_raws[(c, st)]:
                    results.append((st, (raw_s, c, mz, it, merged, "")))
                    done_jobs += 1
        except Exception:  # noqa: BLE001  fall back to single-job execution reusing already-computed features
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            for item in buf:
                c, _, st = item
                try:
                    mz, it, merged = _run_prepared_multi_batch(model, [item], device=device, is_timstof=is_timstof)[0]
                    for raw_s in canon_setting_to_raws[(c, st)]:
                        results.append((st, (raw_s, c, mz, it, merged, "")))
                        done_jobs += 1
                except Exception as e1:  # noqa: BLE001
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    err = f"{type(e1).__name__}: {e1}"[:300]
                    for raw_s in canon_setting_to_raws[(c, st)]:
                        results.append((st, (raw_s, None, np.zeros(0), np.zeros(0), 0, err)))
                        done_jobs += 1
        buf.clear()
        if log is not None and time.time() - last > 60:
            el = time.time() - t0
            log(f"    GLACIER multi ({device}): {done_jobs:,} of {total_jobs:,} jobs ({done_jobs / max(el, 1e-6):.1f} per second)")
            last = time.time()

    _feat_chunk_size = 256
    for chunk_start in range(0, len(ordered_canons), _feat_chunk_size):
        chunk_canons = ordered_canons[chunk_start : chunk_start + _feat_chunk_size]
        chunk_feats: list[dict | None] = [None] * len(chunk_canons)
        chunk_errs: list[str] = [""] * len(chunk_canons)
        try:
            if _timstof.features_of is not _timstof._ORIG_FEATURES_OF:
                batch_feats = [_timstof.features_of(c) for c in chunk_canons]
            else:
                batch_feats = _timstof.features_of_batch(chunk_canons, canonicalized=True)
            for idx_c, f_c in enumerate(batch_feats):
                chunk_feats[idx_c] = f_c
        except Exception:  # noqa: BLE001  fall back to per-molecule featurization so one bad SMILES never fails the chunk
            for idx_c, canon_c in enumerate(chunk_canons):
                try:
                    chunk_feats[idx_c] = _timstof.features_of(canon_c)
                except Exception as e:  # noqa: BLE001
                    chunk_errs[idx_c] = f"{type(e).__name__}: {e}"[:300]

        for canon, feat, err in zip(chunk_canons, chunk_feats, chunk_errs):
            c_settings = sorted(canon_settings[canon])
            tier, bs = _size_tier(canon_ha[canon], batch_size)
            if buf and (tier != cur_tier or len(buf) + len(c_settings) > cur_bs):
                _flush()
            cur_tier, cur_bs = tier, bs
            if feat is None:
                for st in c_settings:
                    for raw_s in canon_setting_to_raws[(canon, st)]:
                        results.append((st, (raw_s, None, np.zeros(0), np.zeros(0), 0, err)))
                        done_jobs += 1
                continue
            for st in c_settings:
                buf.append((canon, feat, st))
                if len(buf) >= cur_bs:
                    _flush()
            if device == "cpu" and is_timstof and buf:
                # Flush per unique SMILES on CPU: zero atom/fragment padding while still deduplicating GraphAttnBias across energies.
                _flush()
    _flush()
    return results


def _simulate_gpu_multi_shard(args: tuple) -> list:
    """Spawned GPU worker for `simulate_missing_multi`: select `device`, disable TF32, load GLACIER once, simulate shard."""
    checkpoint, device, mol_jobs_shard, batch_size, threads = args
    import torch

    from pipeline.glacier.timstof import is_timstof_checkpoint, load_checkpoint
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    is_timstof = is_timstof_checkpoint(checkpoint)
    if is_timstof:
        model = load_checkpoint(checkpoint, threads=threads, device=device)
    else:
        from pipeline.glacier import load
        model = load(checkpoint, threads=threads, device=device)
    try:
        return _simulate_multi_buckets(model, mol_jobs_shard, device=device, batch_size=batch_size, log=print, is_timstof=is_timstof)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _simulate_cpu_multi_shard(args: tuple) -> list:
    """Spawned CPU worker for `simulate_missing_multi`: load GLACIER once on `threads` CPU threads, grouping each
    molecule's multi-setting jobs together (zero padding overhead, deduplicated GraphAttnBias)."""
    checkpoint, mol_jobs_shard, threads = args
    from pipeline.glacier.timstof import is_timstof_checkpoint, load_checkpoint
    is_timstof = is_timstof_checkpoint(checkpoint)
    if is_timstof:
        model = load_checkpoint(checkpoint, threads=threads, device="cpu")
    else:
        from pipeline.glacier import load
        model = load(checkpoint, threads=threads)
    try:
        # Keep batch_size=1 on CPU for exact 1e-6 FP32 parity with simulate_missing and bulk.py stores
        # (while features_of is still computed once per unique SMILES across all settings).
        return _simulate_multi_buckets(model, mol_jobs_shard, device="cpu", batch_size=1, log=None, is_timstof=is_timstof)
    finally:
        del model


def simulate_missing_multi(
    jobs_by_setting: dict[tuple[str, float, str], list[str]],
    checkpoint,
    expected_sha256: str | None,
    processes: int = 1,
    threads: int = THREADS,
    log=print,
    caches: dict[tuple[str, float, str], Path | None] | None = None,
    keys: dict[str, str] | None = None,
    max_raised_share: float | None = None,
    of_by_setting: dict[tuple[str, float, str], int] | None = None,
    device: str = "auto",
    batch_size: int = GPU_BATCH_SIZE,
    model_cache: dict | None = None,
) -> tuple[dict[tuple[str, float, str], dict], dict]:
    """Molecule-grouped multi-(adduct, energy, instrument) GLACIER simulation for one checkpoint.

    Groups all requested `(adduct, energy_ev, instrument)` simulation jobs for `checkpoint` into a single GPU pool
    (or single CPU pool / in-process model load), computes Graphormer `features_of()` strictly once per unique valid
    SMILES across all settings, enforces pre-GPU `simulable_smiles` and `validate_batch_indices` guards with
    single-job exception fallback, writes per-setting cache shards when `caches` is supplied, and enforces
    `max_raised_share`. Returns `(out_by_setting, counts)` where `out_by_setting[(adduct, energy, instrument)]` maps
    each requested `smiles` to `(mz, intensity)`."""
    from pipeline.glacier import bulk
    from pipeline.glacier.timstof import is_timstof_checkpoint, load_checkpoint

    t0 = time.time()
    resolved_device = _resolve_device(device)
    max_raised_share = MAX_RAISED_SHARE if max_raised_share is None else max_raised_share

    norm_jobs: dict[tuple[str, float, str], list[str]] = {}
    norm_caches: dict[tuple[str, float, str], Path | None] = {}
    norm_of: dict[tuple[str, float, str], int] = {}
    for raw_k, smis in (jobs_by_setting or {}).items():
        k = (str(raw_k[0]), float(raw_k[1]), str(raw_k[2]))
        uniq = list(dict.fromkeys(smis))
        norm_jobs[k] = uniq
        if caches and raw_k in caches:
            norm_caches[k] = caches[raw_k]
        elif caches and k in caches:
            norm_caches[k] = caches[k]
        if of_by_setting and raw_k in of_by_setting:
            norm_of[k] = int(of_by_setting[raw_k])
        elif of_by_setting and k in of_by_setting:
            norm_of[k] = int(of_by_setting[k])

    non_empty = {k: v for k, v in norm_jobs.items() if v}
    total_jobs = sum(len(v) for v in non_empty.values())
    mol_to_settings: dict[str, list[tuple[str, float, str]]] = {}
    for k in sorted(non_empty):
        for s in non_empty[k]:
            mol_to_settings.setdefault(s, []).append(k)
    ordered_mols = sorted(mol_to_settings.items(), key=lambda kv: (len(kv[0]), kv[0]))

    of_total = sum(max(norm_of.get(k, len(v)), len(v)) for k, v in non_empty.items())
    counts: dict = {
        "simulated_here": total_jobs,
        "total_jobs": total_jobs,
        "unique_smiles": len(ordered_mols),
        "settings": len(non_empty),
        "empty": 0,
        "raised": 0,
        "first_error": None,
        "max_raised_share": max_raised_share,
        "raised_share_of": of_total,
        "processes": processes,
        "threads": threads,
        "cached": 0,
        "device": resolved_device,
        "by_setting": {},
    }
    out_by_setting: dict[tuple[str, float, str], dict] = {k: {} for k in norm_jobs}
    if total_jobs == 0:
        return out_by_setting, {**counts, "seconds": 0.0}

    got = bulk.sha256(checkpoint)
    if expected_sha256 is not None and got != expected_sha256:
        raise ValueError(f"{checkpoint}: SHA-256 {got[:12]}..., the term's weight was fitted with GLACIER's release checkpoint {expected_sha256[:12]}...")

    is_timstof = is_timstof_checkpoint(str(checkpoint))
    for ad, ev, inst in sorted(non_empty):
        _validate_multi_setting(ad, ev, inst, is_timstof=is_timstof)

    all_res: list[list] = []
    if resolved_device.startswith("cuda"):
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if resolved_device == "cuda":
            n_gpus = torch.cuda.device_count()
            devices = (
                [f"cuda:{i}" for i in range(n_gpus)]
                if (n_gpus > 1 and total_jobs >= max(MULTI_GPU_MIN_STRUCTURES, n_gpus) and len(ordered_mols) >= 2)
                else ["cuda:0"]
            )
            devices = devices[:len(ordered_mols)]
        else:
            devices = [resolved_device]
        counts["gpus"] = len(devices)
        counts["batch_size"] = int(batch_size)
        log(
            f"    GLACIER GPU multi: {total_jobs:,} jobs across {len(non_empty)} setting(s) "
            f"({len(ordered_mols):,} unique SMILES, {total_jobs / max(len(ordered_mols), 1):.2f}x reuse) "
            f"on {len(devices)} GPU(s) ({', '.join(devices)}), batch_size={batch_size} (fp32, TF32 off)"
        )
        if len(devices) == 1:
            torch.cuda.set_device(devices[0])
            ck_key = ("glacier_model", str(Path(checkpoint).resolve()))
            cached_m = model_cache.get(ck_key) if model_cache is not None else None
            if cached_m is not None:
                model = cached_m.to(devices[0])
            elif is_timstof:
                model = load_checkpoint(str(checkpoint), threads=threads, device=devices[0])
            else:
                from pipeline.glacier import load
                model = load(str(checkpoint), threads=threads, device=devices[0])
            try:
                for ad, ev, inst in sorted(non_empty):
                    _validate_multi_setting(ad, ev, inst, is_timstof=is_timstof, model=model)
                all_res = [_simulate_multi_buckets(model, ordered_mols, device=devices[0], batch_size=int(batch_size), log=log, is_timstof=is_timstof)]
            finally:
                if model_cache is not None:
                    model_cache[ck_key] = model.to("cpu")
                del model
                torch.cuda.empty_cache()
        else:
            torch.cuda.empty_cache()
            shards = [ordered_mols[r::len(devices)] for r in range(len(devices))]
            worker_args = [(str(checkpoint), dev, shard, int(batch_size), int(threads)) for dev, shard in zip(devices, shards) if shard]
            pool = mp.get_context("spawn").Pool(len(worker_args))
            try:
                all_res = list(pool.map(_simulate_gpu_multi_shard, worker_args))
            finally:
                pool.close()
                pool.join()
    else:
        n_workers = min(max(1, int(processes)), len(ordered_mols))
        log(
            f"    GLACIER CPU multi: {total_jobs:,} jobs across {len(non_empty)} setting(s) "
            f"({len(ordered_mols):,} unique SMILES, {total_jobs / max(len(ordered_mols), 1):.2f}x reuse) "
            f"on {n_workers} x {threads} threads"
        )
        if n_workers <= 1:
            ck_key = ("glacier_model", str(Path(checkpoint).resolve()))
            cached_m = model_cache.get(ck_key) if model_cache is not None else None
            if cached_m is not None:
                model = cached_m
            elif is_timstof:
                model = load_checkpoint(str(checkpoint), threads=threads, device="cpu")
            else:
                from pipeline.glacier import load
                model = load(str(checkpoint), threads=threads)
            try:
                for ad, ev, inst in sorted(non_empty):
                    _validate_multi_setting(ad, ev, inst, is_timstof=is_timstof, model=model)
                all_res = [_simulate_multi_buckets(model, ordered_mols, device="cpu", batch_size=1, log=log, is_timstof=is_timstof)]
            finally:
                if model_cache is not None:
                    model_cache[ck_key] = model
                del model
        else:
            shards = [ordered_mols[r::n_workers] for r in range(n_workers)]
            worker_args = [(str(checkpoint), shard, int(threads)) for shard in shards if shard]
            pool = mp.get_context("spawn").Pool(len(worker_args))
            try:
                all_res = list(pool.map(_simulate_cpu_multi_shard, worker_args))
            finally:
                pool.close()
                pool.join()

    made_by_setting: dict[tuple[str, float, str], list] = {k: [] for k in non_empty}
    per_set_counts: dict[tuple[str, float, str], dict] = {
        k: {"simulated_here": len(v), "empty": 0, "raised": 0, "first_error": None, "cached": 0}
        for k, v in non_empty.items()
    }
    for res in all_res:
        for st, row in res:
            s, gs, mz, it, merged, err = row
            out_by_setting[st][s] = (mz, it)
            made_by_setting[st].append(row)
            sc = per_set_counts[st]
            is_empty = int(len(mz) == 0)
            is_raised = int(bool(err))
            counts["empty"] += is_empty
            counts["raised"] += is_raised
            sc["empty"] += is_empty
            sc["raised"] += is_raised
            if err:
                msg = f"{s}: {err}"[:400]
                if counts["first_error"] is None:
                    counts["first_error"] = msg
                if sc["first_error"] is None:
                    sc["first_error"] = msg

    counts["seconds"] = round(time.time() - t0, 1)
    counts["seconds_per_structure"] = round(counts["seconds"] / max(total_jobs, 1), 4)
    counts["seconds_per_job"] = counts["seconds_per_structure"]

    for st in sorted(non_empty):
        cdir = norm_caches.get(st)
        if cdir is not None:
            ad, ev, inst = st
            try:
                part = append_to_store(cdir, made_by_setting[st], keys, got, adduct=ad, energy=ev, instrument=inst)
            except OSError as e:
                err_s = f"{type(e).__name__}: {e}"[:300]
                part, per_set_counts[st]["cache_error"] = None, err_s
                log(f"    GLACIER: the cache {cdir} could not be written ({err_s}); the run goes on without it")
            n_cached = sum(1 for r in made_by_setting[st] if not r[5]) if part is not None else 0
            per_set_counts[st]["cached"] = n_cached
            counts["cached"] += n_cached
            if part is not None:
                log(f"    GLACIER: {n_cached:,} simulations appended to the cache {cdir} ({part.name})")

    for st, sc in sorted(per_set_counts.items()):
        counts["by_setting"][f"{st[0]}|{st[2]}|{st[1]:g}"] = sc

    raised, n = counts["raised"], counts["raised_share_of"]
    what = (
        f"the {n:,} multi-setting simulations made in this run" if n == total_jobs else
        f"the {n:,} structure-setting jobs GLACIER's term reads ({total_jobs:,} of them simulated in this run, the others held by the stores)"
    )
    if raised and (raised == n or raised / n > max_raised_share):
        raise RuntimeError(
            f"GLACIER: {raised:,} of {what} raised ({raised / n:.2%}; "
            f"{'all of them' if raised == n else f'the limit is {max_raised_share:.0%}'}): without them the score would run without "
            f"GLACIER's term for those candidates. The first error: {counts['first_error']}"
        )
    if raised:
        log(
            f"    GLACIER: {raised:,} of {what} raised ({raised / n:.2%}, within the limit of {max_raised_share:.0%}); they score 0. "
            f"The first error: {counts['first_error']}"
        )
    return out_by_setting, counts


def simulate_missing(smiles: list, checkpoint, expected_sha256: str | None, processes: int = 1, threads: int = THREADS, log=print,
                     cache=None, keys: dict | None = None, max_raised_share: float | None = None, of: int | None = None,
                     device: str = "auto", batch_size: int = GPU_BATCH_SIZE,
                     adduct: str = ADDUCT, energy: float = ENERGY, instrument: str = INSTRUMENT) -> tuple[dict, dict]:
    """GLACIER's simulations of `smiles` ({smiles: (mz, intensity)}) and the counts.

    With `device="auto"` (default), uses batched non-TF32 fp32 CUDA inference when CUDA is available (automatically
    sharding across multiple GPUs when `torch.cuda.device_count() > 1`, e.g., Kaggle T4x2, with single-structure
    fallback on any batch exception), and otherwise runs the exact CPU path (in-process when `processes` is 1, else a
    spawn pool of `processes` workers on `threads` torch threads each). Supports both archived `glacier_msg.ckpt` and
    `TrainableGLACIER` timsTOF checkpoints (`pipeline/glacier/timstof.py`). With `cache`, what was simulated (but not
    what raised) is appended to that store (append_to_store; `keys`: SMILES to competition key).

    A structure whose simulation raises scores 0 and is counted (`raised`, with the first error's text in
    `first_error`). When more than `max_raised_share` (None: MAX_RAISED_SHARE) of the structures the caller's term reads
    raise (`of`: their number, the ones held by the stores included; None: those of this call), or all of them, the
    call stops with a RuntimeError once the others are cached: the term would otherwise be missing from the score
    without a failure."""
    from pipeline.glacier import bulk
    t0 = time.time()
    resolved_device = _resolve_device(device)
    max_raised_share = MAX_RAISED_SHARE if max_raised_share is None else max_raised_share
    counts = {"simulated_here": len(smiles), "empty": 0, "raised": 0, "first_error": None, "max_raised_share": max_raised_share,
              "raised_share_of": len(smiles) if of is None else max(int(of), len(smiles)), "processes": processes, "threads": threads, "cached": 0,
              "device": resolved_device}
    if not smiles:
        return {}, {**counts, "seconds": 0.0}
    got = bulk.sha256(checkpoint)
    if expected_sha256 is not None and got != expected_sha256:
        raise ValueError(f"{checkpoint}: SHA-256 {got[:12]}..., the term's weight was fitted with GLACIER's release checkpoint {expected_sha256[:12]}...")
    out, done, last, made = {}, 0, time.time(), []
    if resolved_device.startswith("cuda"):
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if resolved_device == "cuda":
            n_gpus = torch.cuda.device_count()
            devices = [f"cuda:{i}" for i in range(n_gpus)] if (n_gpus > 1 and len(smiles) >= max(MULTI_GPU_MIN_STRUCTURES, n_gpus)) else ["cuda:0"]
        else:
            devices = [resolved_device]
        counts["gpus"] = len(devices)
        counts["batch_size"] = int(batch_size)
        log(f"    GLACIER GPU: {len(smiles):,} structures on {len(devices)} GPU(s) ({', '.join(devices)}), batch_size={batch_size} (fp32, TF32 off)")
        if len(devices) == 1:
            from pipeline.glacier.timstof import is_timstof_checkpoint, load_checkpoint
            torch.cuda.set_device(devices[0])
            is_timstof = is_timstof_checkpoint(str(checkpoint))
            if is_timstof:
                model = load_checkpoint(str(checkpoint), threads=threads, device=devices[0])
            else:
                from pipeline.glacier import load
                model = load(str(checkpoint), threads=threads, device=devices[0])
            try:
                all_res = [_simulate_gpu_buckets(model, list(smiles), device=devices[0], batch_size=int(batch_size), log=log,
                                                 adduct=adduct, energy=energy, instrument=instrument, is_timstof=is_timstof)]
            finally:
                del model
                torch.cuda.empty_cache()
        else:
            # Release any parent CUDA cache before spawning multi-GPU workers sharing cuda:0
            torch.cuda.empty_cache()
            # Round-robin after length sort so each GPU receives a balanced mix of molecule sizes
            ordered = sorted(smiles, key=lambda s: (len(s), s))
            shards = [ordered[r::len(devices)] for r in range(len(devices))]
            worker_args = [(str(checkpoint), dev, shard, int(batch_size), int(threads), adduct, float(energy), instrument)
                           for dev, shard in zip(devices, shards) if shard]
            pool = mp.get_context("spawn").Pool(len(worker_args))
            try:
                all_res = list(pool.map(_simulate_gpu_shard, worker_args))
            finally:
                pool.close()
                pool.join()
        for res in all_res:
            for s, gs, mz, it, merged, err in res:
                out[s] = (mz, it)
                counts["empty"] += int(len(mz) == 0)
                counts["raised"] += int(bool(err))
                if err and counts["first_error"] is None:
                    counts["first_error"] = f"{s}: {err}"[:400]
            made += res
            done += len(res)
    else:
        tasks = [smiles[a:a + CHUNK] for a in range(0, len(smiles), CHUNK)]
        if processes <= 1:
            _init(str(checkpoint), threads, adduct, energy, instrument)
            results = map(_simulate, tasks)
            pool = None
        else:
            pool = mp.get_context("spawn").Pool(processes, initializer=_init, initargs=(str(checkpoint), threads, adduct, energy, instrument))
            results = pool.imap(_simulate, tasks, chunksize=1)
        try:
            for res in results:
                for s, gs, mz, it, merged, err in res:
                    out[s] = (mz, it)
                    counts["empty"] += int(len(mz) == 0)
                    counts["raised"] += int(bool(err))
                    if err and counts["first_error"] is None:
                        counts["first_error"] = f"{s}: {err}"[:400]
                made += res
                done += len(res)
                if time.time() - last > 60:
                    el = time.time() - t0
                    log(f"    GLACIER: {done:,} of {len(smiles):,} structures ({done / el:.1f} per second)")
                    last = time.time()
        finally:
            if pool is not None:
                pool.close()
                pool.join()
    counts["seconds"] = round(time.time() - t0, 1)
    counts["seconds_per_structure"] = round(counts["seconds"] / len(smiles), 4)
    if cache is not None:
        try:
            part = append_to_store(cache, made, keys, got, adduct=adduct, energy=energy, instrument=instrument)
        except OSError as e:  # the cache is a speed-up: a write that fails is logged, and the run goes on
            part, counts["cache_error"] = None, f"{type(e).__name__}: {e}"[:300]
            log(f"    GLACIER: the cache {cache} could not be written ({counts['cache_error']}); the run goes on without it")
        counts["cached"] = sum(1 for r in made if not r[5]) if part is not None else 0
        if part is not None:
            log(f"    GLACIER: {counts['cached']:,} simulations appended to the cache {cache} ({part.name})")
    raised, n = counts["raised"], counts["raised_share_of"]
    what = (f"the {n:,} simulations made in this run" if n == len(smiles) else
            f"the {n:,} structures GLACIER's term reads ({len(smiles):,} of them simulated in this run, the others held by the stores)")
    if raised and (raised == n or raised / n > max_raised_share):
        raise RuntimeError(f"GLACIER: {raised:,} of {what} raised ({raised / n:.2%}; "
                           f"{'all of them' if raised == n else f'the limit is {max_raised_share:.0%}'}): without them the score would run without "
                           f"GLACIER's term for those candidates. The first error: {counts['first_error']}")
    if raised:
        log(f"    GLACIER: {raised:,} of {what} raised ({raised / n:.2%}, within the limit of {max_raised_share:.0%}); they score 0. "
            f"The first error: {counts['first_error']}")
    return out, counts


def usable_cache(cache, log=print) -> Path | None:
    """The cache to append to: `cache` once it is a directory this process can write (created when missing), else None
    (logged): the run then neither fails nor writes. Never writes into shared `INPUTS` from a worktree."""
    if cache is None:
        return None
    cache = Path(cache)
    if INPUTS.resolve() != OUT.resolve() and cache.resolve().is_relative_to(INPUTS.resolve()):
        log(f"  GLACIER: refusing to write cache inside shared read-only INPUTS ({cache}); nothing is appended")
        return None
    try:
        cache.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        log(f"  GLACIER: the cache {cache} cannot be created ({type(e).__name__}); nothing is appended")
        return None
    if not cache.is_dir() or not os.access(cache, os.W_OK | os.X_OK):
        log(f"  GLACIER: the cache {cache} cannot be written; nothing is appended")
        return None
    return cache


# ---------------------------------------------------------------------------------------------------- the cosines

_SPECTRA: dict = {}
_SIMS: dict = {}


def _cuda_initialized() -> bool:
    """Whether PyTorch CUDA has already been initialized in this process (fork() after CUDA init can deadlock)."""
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    try:
        return bool(torch.cuda.is_initialized())
    except Exception:
        return False


def _cosines(task: list) -> list:
    """[(row, molecule code, smiles), ...] -> [(row, cosine), ...], read against the forked globals."""
    return [(r, candidate_cosine(_SPECTRA[m], *_SIMS[s])) for r, m, s in task]


def _cosines_spawn(args: tuple) -> list:
    """Spawn-safe chunk worker taking only its chunk's spectra and simulation subsets."""
    task, spectra_sub, sims_sub = args
    return [(r, candidate_cosine(spectra_sub[m], *sims_sub[s])) for r, m, s in task]


def cosines(mol: np.ndarray, smiles: np.ndarray, spectra: dict, sims: dict, processes: int = 1) -> np.ndarray:
    """GLACIER's cosine of each given row (molecule code `mol`, its SMILES), every row's molecule having comparable
    spectra; in a fork pool on CPU when `processes` > 1 (exact legacy behavior), or a spawn pool when CUDA has been
    initialized in this process to avoid CUDA-after-fork deadlocks."""
    global _SPECTRA, _SIMS
    _SPECTRA, _SIMS = spectra, sims
    items = list(zip(range(len(mol)), np.asarray(mol).tolist(), list(smiles)))
    out = np.full(len(items), np.nan)
    try:
        if processes > 1 and len(items) > 2000:
            tasks = [items[a:a + 2000] for a in range(0, len(items), 2000)]
            if _cuda_initialized():
                spawn_tasks = [
                    (t, {m: spectra[m] for _, m, _ in t}, {s: sims[s] for _, _, s in t})
                    for t in tasks
                ]
                pool = mp.get_context("spawn").Pool(processes)
                try:
                    for part in pool.imap(_cosines_spawn, spawn_tasks, chunksize=1):
                        for r, v in part:
                            out[r] = v
                finally:
                    pool.close()
                    pool.join()
            else:
                with mp.get_context("fork").Pool(processes) as pool:
                    for part in pool.imap(_cosines, tasks, chunksize=1):
                        for r, v in part:
                            out[r] = v
        else:
            for r, v in _cosines(items):
                out[r] = v
    finally:
        _SPECTRA, _SIMS = {}, {}
    return out


def first_rows(mol: np.ndarray, perm: np.ndarray, top: int = TOP) -> np.ndarray:
    """The rows (sorted) that are among their molecule's first `top` in the order `perm` (rows by molecule, then rank)."""
    pm = mol[perm]
    starts = np.searchsorted(pm, np.arange(int(pm.max()) + 1 if len(pm) else 0))
    rank = np.arange(len(perm)) - starts[pm] + 1
    return np.sort(perm[rank <= top])


# ------------------------------------------------------------------ opt-in polarity routing, energy matching & entropy

def _parse_positive_energies(collision_energy_ev) -> list[float]:
    if collision_energy_ev is None or isinstance(collision_energy_ev, bool):
        return []
    if isinstance(collision_energy_ev, (list, tuple, np.ndarray)):
        vals = []
        for x in collision_energy_ev:
            if isinstance(x, bool):
                continue
            try:
                fx = float(x)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fx) and fx > 0.0:
                vals.append(fx)
        return vals
    try:
        fx = float(collision_energy_ev)
    except (TypeError, ValueError):
        return []
    return [fx] if (np.isfinite(fx) and fx > 0.0) else []


def resolve_energy_plan(
    collision_energy_ev,
    grid: tuple[float, ...] = ENERGY_GRID,
    null_policy: str = "35ev",
    merge_mode: str = "bpi",
    single_interp: bool = False,
) -> tuple[tuple[float, float], ...]:
    """Map a query spectrum's `collision_energy_ev` to normalized `(grid_energy_ev, weight)` pairs on `grid`.

    - Missing/null/empty CE:
        - `null_policy == "35ev"` -> `((35.0, 1.0),)`
        - `null_policy == "merge204060"` -> `ENVEDA_MERGE_WEIGHTS` (`20/40/60 eV` with `0.507/0.331/0.162`)
    - Single positive CE: snaps to nearest energy in `grid` (or linearly interpolates between bracketing grid points
      when `single_interp=True`).
    - Multi-step merged CE (e.g. `[20, 40, 60]`, `[20, 50]`, `[20, 40, 60, 80]`, `[10, 30]`):
        - Exact `[20, 40, 60]` under `merge_mode == "bpi"` uses `ENVEDA_MERGE_WEIGHTS`.
        - General stepped merges weight each step equally (`merge_mode == "equal"`) or by exponential BPI decay
          `exp(-0.0285 * max(0, e - 20))` (`merge_mode == "bpi"`) and project off-grid steps onto bracketing grid
          energies by linear interpolation.
    """
    import math

    if null_policy not in NULL_ENERGY_POLICIES:
        raise ValueError(f"null_policy {null_policy!r}: one of {NULL_ENERGY_POLICIES}")
    if merge_mode not in MERGE_MODES:
        raise ValueError(f"merge_mode {merge_mode!r}: one of {MERGE_MODES}")
    sgrid = tuple(sorted({float(g) for g in grid}))
    if not sgrid:
        raise ValueError("energy grid must not be empty")

    pos = _parse_positive_energies(collision_energy_ev)
    if not pos:
        if null_policy == "35ev":
            return ((35.0 if 35.0 in sgrid else min(sgrid, key=lambda g: (abs(g - 35.0), g)), 1.0),)
        # merge204060
        if all(e in sgrid for e, _ in ENVEDA_MERGE_WEIGHTS):
            return ENVEDA_MERGE_WEIGHTS
        pos = [20.0, 40.0, 60.0]

    steps = sorted({round(e, 3) for e in pos})
    if len(steps) == 1:
        e = steps[0]
        if not single_interp or e <= sgrid[0] or e >= sgrid[-1] or e in sgrid:
            g = min(sgrid, key=lambda x: (abs(x - e), x))
            return ((g, 1.0),)
        for lo, hi in zip(sgrid[:-1], sgrid[1:]):
            if lo <= e <= hi:
                alpha = (e - lo) / (hi - lo)
                return ((lo, round(1.0 - alpha, 6)), (hi, round(alpha, 6)))
        return ((sgrid[-1], 1.0),)

    if merge_mode == "bpi" and len(steps) == 3 and all(abs(a - b) <= 0.5 for a, b in zip(steps, (20.0, 40.0, 60.0))):
        if all(e in sgrid for e, _ in ENVEDA_MERGE_WEIGHTS):
            return ENVEDA_MERGE_WEIGHTS

    acc: dict[float, float] = {}
    for e in steps:
        w = 1.0 if merge_mode == "equal" else math.exp(-BPI_DECAY_RATE * max(0.0, e - 20.0))
        if e <= sgrid[0]:
            acc[sgrid[0]] = acc.get(sgrid[0], 0.0) + w
        elif e >= sgrid[-1]:
            acc[sgrid[-1]] = acc.get(sgrid[-1], 0.0) + w
        else:
            placed = False
            for lo, hi in zip(sgrid[:-1], sgrid[1:]):
                if lo <= e <= hi:
                    if e == lo:
                        acc[lo] = acc.get(lo, 0.0) + w
                    elif e == hi:
                        acc[hi] = acc.get(hi, 0.0) + w
                    else:
                        alpha = (e - lo) / (hi - lo)
                        acc[lo] = acc.get(lo, 0.0) + w * (1.0 - alpha)
                        acc[hi] = acc.get(hi, 0.0) + w * alpha
                    placed = True
                    break
            if not placed:
                g = min(sgrid, key=lambda x: (abs(x - e), x))
                acc[g] = acc.get(g, 0.0) + w
    tot = sum(acc.values())
    return tuple((g, w / tot) for g, w in sorted(acc.items()) if w > 0.0)


def merge_energy_spectra(parts: list[tuple[np.ndarray, np.ndarray, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a weighted stepped-merge spectrum from `(mz, intensity, weight)` grid simulations in 0.01 Da bins."""
    if len(parts) == 1:
        mz, it, _ = parts[0]
        return np.asarray(mz, np.float64), np.asarray(it, np.float64)
    mzs, its = [], []
    for mz, it, w in parts:
        if len(mz) == 0 or w <= 0.0:
            continue
        it64 = np.asarray(it, np.float64)
        mx = float(it64.max())
        if not np.isfinite(mx) or mx <= 0.0:
            continue
        mzs.append(np.asarray(mz, np.float64))
        its.append((it64 / mx) * float(w))
    if not mzs:
        return np.zeros(0, np.float64), np.zeros(0, np.float64)
    mz_all = np.concatenate(mzs)
    it_all = np.concatenate(its)
    b = np.floor(mz_all * (149999 / 1500.0)).astype(np.int64)
    o = np.lexsort((-it_all, b))
    b, mz_all, it_all = b[o], mz_all[o], it_all[o]
    first = np.r_[True, b[1:] != b[:-1]]
    return mz_all[first], np.add.reduceat(it_all, np.flatnonzero(first))


try:
    from numba import njit as _njit
except ImportError:  # pragma: no cover
    def _njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

_LN4 = float(np.log(4.0))


@_njit(cache=True)
def _entropy_weights_glacier(it):
    n = it.shape[0]
    p = np.empty(n, np.float64)
    total = 0.0
    for i in range(n):
        v = it[i]
        if np.isfinite(v) and v > 0.0:
            total += v
    if not np.isfinite(total) or total <= 0.0:
        for i in range(n):
            p[i] = 0.0
        return p, False
    s = 0.0
    for i in range(n):
        v = it[i]
        if np.isfinite(v) and v > 0.0:
            pi = v / total
            p[i] = pi
            if pi > 0.0:
                s -= pi * np.log(pi)
        else:
            p[i] = 0.0
    if not np.isfinite(s):
        return p, False
    if s < 3.0:
        w = 0.25 + 0.25 * s
        wtot = 0.0
        for i in range(n):
            if p[i] > 0.0:
                pw = p[i] ** w
                p[i] = pw
                wtot += pw
        if not np.isfinite(wtot) or wtot <= 0.0:
            return p, False
        for i in range(n):
            p[i] /= wtot
    return p, True


@_njit(cache=True)
def _glacier_entropy_core(mmz, mit, smz, sit, tol_da, tol_ppm):
    na, nb = mmz.shape[0], smz.shape[0]
    if na == 0 or nb == 0:
        return 0.0
    n = 0
    j0 = 0
    for i in range(na):
        tol = tol_ppm * 1e-6 * mmz[i]
        if tol < tol_da:
            tol = tol_da
        lo = mmz[i] - tol
        hi = mmz[i] + tol
        while j0 < nb and smz[j0] < lo - 1e-9:
            j0 += 1
        j = j0
        while j < nb and smz[j] <= hi + 1e-9:
            if abs(mmz[i] - smz[j]) <= tol:
                n += 1
            j += 1
    if n == 0:
        return 0.0
    pa, ok_a = _entropy_weights_glacier(mit)
    pb, ok_b = _entropy_weights_glacier(sit)
    if not ok_a or not ok_b:
        return 0.0
    pi = np.empty(n, np.int64)
    pj = np.empty(n, np.int64)
    w = np.empty(n, np.float64)
    k = 0
    j0 = 0
    for i in range(na):
        tol = tol_ppm * 1e-6 * mmz[i]
        if tol < tol_da:
            tol = tol_da
        lo = mmz[i] - tol
        hi = mmz[i] + tol
        while j0 < nb and smz[j0] < lo - 1e-9:
            j0 += 1
        j = j0
        while j < nb and smz[j] <= hi + 1e-9:
            if abs(mmz[i] - smz[j]) <= tol:
                av = pa[i]
                bv = pb[j]
                pi[k] = i
                pj[k] = j
                if av > 0.0 and bv > 0.0:
                    ab = av + bv
                    w[k] = ab * np.log(ab) - av * np.log(av) - bv * np.log(bv)
                else:
                    w[k] = 0.0
                k += 1
            j += 1
    order = np.argsort(-w, kind="mergesort")
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    s = 0.0
    for t in range(n):
        p = order[t]
        if used_a[pi[p]] or used_b[pj[p]]:
            continue
        used_a[pi[p]] = True
        used_b[pj[p]] = True
        s += w[p]
    sim = s / _LN4
    if sim < 0.0:
        return 0.0
    if sim > 1.0:
        return 1.0
    return sim


def entropy_similarity(cut: float, mmz: np.ndarray, mw: np.ndarray, smz: np.ndarray, sit: np.ndarray) -> float:
    """Li et al. (Nature Methods 2021) weighted spectral entropy similarity with GLACIER's exact peak filter
    (below `cut`, top `SIMULATED_TOP` simulated peaks, `max(TOL_DA, TOL_PPM)` greedy 1-to-1 matching).
    Note: `mw` is the unit sqrt-intensity vector from `peaks_of`, so `mw * mw` equals normalized linear intensities."""
    keep = smz <= cut
    smz, sit = smz[keep], sit[keep]
    if len(smz) > SIMULATED_TOP:
        o = np.sort(np.argsort(-sit, kind="stable")[:SIMULATED_TOP])
        smz, sit = smz[o], sit[o]
    if len(smz) == 0 or len(mmz) == 0:
        return 0.0
    return float(_glacier_entropy_core(
        np.ascontiguousarray(mmz, np.float64),
        np.ascontiguousarray(mw * mw, np.float64),
        np.ascontiguousarray(smz, np.float64),
        np.ascontiguousarray(sit, np.float64),
        TOL_DA,
        TOL_PPM,
    ))


def _validate_entropy_weight(entropy_weight: float) -> float:
    if isinstance(entropy_weight, bool):
        raise ValueError(f"entropy_weight {entropy_weight!r}: must be a finite value in [0, 1]")
    ew = float(entropy_weight)
    if not np.isfinite(ew) or not (0.0 <= ew <= 1.0):
        raise ValueError(f"entropy_weight {entropy_weight!r}: must be a finite value in [0, 1]")
    return ew


def spectrum_similarity(cut: float, mmz: np.ndarray, mw: np.ndarray, smz: np.ndarray, sit: np.ndarray,
                        metric: str = "cosine", entropy_weight: float = 0.5) -> float:
    """Compare one measured spectrum against one simulation under `cosine`, `entropy`, or `hybrid`."""
    ew = _validate_entropy_weight(entropy_weight)
    if metric == "cosine":
        return cosine(cut, mmz, mw, smz, sit)
    if metric == "entropy":
        return entropy_similarity(cut, mmz, mw, smz, sit)
    if metric == "hybrid":
        c = cosine(cut, mmz, mw, smz, sit)
        e = entropy_similarity(cut, mmz, mw, smz, sit)
        return float((1.0 - ew) * c + ew * e)
    raise ValueError(f"metric {metric!r}: one of {METRICS}")


def query_spectra_routed(
    path,
    molecules: list[str],
    grid: tuple[float, ...] = ENERGY_GRID,
    null_policy: str = "35ev",
    merge_mode: str = "bpi",
    energy_match: bool = True,
    single_interp: bool = False,
    neg_mode: str | None = None,
    neg_instrument: str = "timsTOF",
    pos_mode: str = "mh",
    neg_null_policy: str | None = None,
    pos_adducts: set[str] | frozenset[str] | tuple[str, ...] | None = None,
    neg_preserve_adduct_ions: bool = False,
    pos_preserve_adduct_ions: bool = False,
    ion_loss_mode: str = "legacy",
) -> tuple[dict, dict]:
    """Read comparable query spectra with polarity family (`H` or `N`) and resolved collision-energy plan per spectrum.
    When `neg_mode` is None and `pos_mode == "mh"` (legacy `-2 H+` shifted negative mode), returns 6-tuples
    `{mol_code: [(cut, mz, w, shift, family, plan), ...]}`. When `neg_mode` is `'mh35'` or `'adduct_energy'`
    (native unshifted negative mode) or `pos_mode == 'adduct_energy'`, returns 8-tuples
    `{mol_code: [(cut, mz, w, shift, family, plan, adduct_override, inst_override), ...]}` with `shift == 0.0` for
    native negative spectra.

    Opt-in GLACIER v3 & forensic extensions (all default to exact legacy behavior):
    - `neg_null_policy`: `None` or `'35ev'` keeps legacy 35 eV fallback on null CE for negative `adduct_energy`;
      `'inherit'` / `'match'` honors `null_policy` (e.g. `merge204060`); `'merge204060'` enables 20/40/60 eV merge on null CE.
    - `pos_adducts`: optional collection of supported positive adducts (e.g. incl. `'[M+Na]+'` / `'[M+K]+'`) routed
      natively when `pos_mode == 'adduct_energy'`.
    - `neg_preserve_adduct_ions` / `pos_preserve_adduct_ions`: when `True`, sets `strip_ion_loss=False` so intact
      `[M-H]-`, `[F+Cl]-`, `[M+H]+`, and `[F+NH4]+` ions are preserved instead of stripped by `ION_LOSS`.
    - `ion_loss_mode`: controls `peaks_of()`'s precursor/adduct neutral-loss cutoff (`'legacy'`, `'keep_formate_mh'`, or `'precursor_only'`)."""
    import pyarrow.parquet as pq

    from clean.adducts import norm_adduct
    if pos_mode not in POS_MODES:
        raise ValueError(f"pos_mode {pos_mode!r}: one of {POS_MODES}")
    if ion_loss_mode not in ION_LOSS_MODES:
        raise ValueError(f"ion_loss_mode {ion_loss_mode!r}: one of {ION_LOSS_MODES}")
    if neg_null_policy is not None and neg_null_policy not in NEG_NULL_ENERGY_POLICIES:
        raise ValueError(f"neg_null_policy {neg_null_policy!r}: one of {NEG_NULL_ENERGY_POLICIES}")
    if neg_mode is not None:
        if neg_mode not in NEG_MODES:
            raise ValueError(f"neg_mode {neg_mode!r}: one of {NEG_MODES}")
        if neg_instrument not in NEG_INSTRUMENTS:
            raise ValueError(f"neg_instrument {neg_instrument!r}: one of {NEG_INSTRUMENTS}")
    eff_neg_null = "35ev" if neg_null_policy is None else (null_policy if neg_null_policy in ("inherit", "match") else neg_null_policy)
    extra_pos = set(pos_adducts) if (pos_adducts is not None and pos_mode == "adduct_energy") else set()
    allowed_adducts = set(FAMILY) | (extra_pos & set(FAMILY_POS_EXTENDED))
    use_8tuple = (neg_mode is not None) or (pos_mode != "mh")
    schema_names = pq.read_schema(path).names
    cols = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    has_ce = "collision_energy_ev" in schema_names
    if has_ce:
        cols.append("collision_energy_ev")
    has_inst = neg_mode is not None and neg_instrument == "auto" and "instrument_type" in schema_names
    if has_inst:
        cols.append("instrument_type")
    if has_inst:
        from clean.instruments import instrument_class
    t = pq.read_table(path, columns=cols, filters=[("molecule_id", "in", list(molecules))] if molecules else None)
    pos = {m: i for i, m in enumerate(molecules)}
    out: dict = {}
    counts = {
        "rows": t.num_rows, "compared": 0, "compared_pos": 0, "compared_neg": 0,
        "not_compared_adduct": 0, "nothing_below_the_cut": 0, "has_collision_energy_col": has_ce,
    }
    ce_col = t.column("collision_energy_ev").to_pylist() if has_ce else [None] * t.num_rows
    inst_col = t.column("instrument_type").to_pylist() if has_inst else [None] * t.num_rows
    for m, a, p, mz, it, ce, raw_inst in zip(
        *(t.column(c).to_pylist() for c in ("molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities")),
        ce_col,
        inst_col,
    ):
        if m not in pos:
            continue
        a = norm_adduct(a)
        if a not in allowed_adducts:
            counts["not_compared_adduct"] += 1
            continue
        fam = FAMILY_POS_EXTENDED[a]
        if fam == "H":
            strip_il = not (bool(pos_preserve_adduct_ions) and pos_mode == "adduct_energy")
        else:
            strip_il = not (bool(neg_preserve_adduct_ions) and neg_mode is not None)
        c = comparable(mz, it, p, a, ion_loss_mode=ion_loss_mode, allow_extended_adducts=(a in extra_pos), strip_ion_loss=strip_il)
        if c is None:
            counts["nothing_below_the_cut"] += 1
            continue
        if fam == "H":
            plan = resolve_energy_plan(ce, grid=grid, null_policy=null_policy, merge_mode=merge_mode,
                                       single_interp=single_interp) if energy_match else ((35.0, 1.0),)
            counts["compared_pos"] += 1
            pos_ad = a if pos_mode == "adduct_energy" else None
            entry = (c[0], c[1], c[2], c[3], fam, plan) if not use_8tuple else (c[0], c[1], c[2], c[3], fam, plan, pos_ad, None)
        else:
            counts["compared_neg"] += 1
            if neg_mode is None:
                entry = (c[0], c[1], c[2], c[3], fam, ((35.0, 1.0),)) if not use_8tuple else (c[0], c[1], c[2], c[3], fam, ((35.0, 1.0),), None, None)
            else:
                if neg_mode == "mh35":
                    neg_plan = ((35.0, 1.0),)
                    neg_ad = "[M-H]-"
                else:
                    neg_plan = resolve_energy_plan(ce, grid=grid, null_policy=eff_neg_null, merge_mode=merge_mode,
                                                   single_interp=single_interp)
                    neg_ad = a
                if neg_instrument == "auto":
                    ic = instrument_class(str(raw_inst)) if raw_inst is not None else ""
                    neg_inst = ic if ic in ("Orbitrap", "QTOF", "timsTOF") else "timsTOF"
                else:
                    neg_inst = neg_instrument
                entry = (c[0], c[1], c[2], 0.0, fam, neg_plan, neg_ad, neg_inst)
        counts["compared"] += 1
        out.setdefault(pos[m], []).append(entry)
    counts["molecules_with_a_comparable_spectrum"] = len(out)
    counts["molecules_with_pos"] = sum(1 for specs in out.values() if any(s[4] == "H" for s in specs))
    counts["molecules_with_neg"] = sum(1 for specs in out.values() if any(s[4] == "N" for s in specs))
    return out, counts


def candidate_routed_similarity(
    spectra: list,
    smiles: str,
    pos_sims_by_energy: dict[float, dict],
    neg_sims: dict,
    metric: str = "cosine",
    metric_scope: str = "all",
    entropy_weight: float = 0.5,
    pos_scale: float = 1.0,
    neg_sims_by_key: dict[tuple[str, float, str], dict] | None = None,
    pos_sims_by_key: dict[tuple[str, float], dict] | None = None,
) -> float:
    """Mean over a molecule's comparable spectra of polarity-routed, energy-matched GLACIER similarity.
    Supports both legacy `-2 H+` shifted negative mode (`neg_sims_by_key is None`) and native unshifted negative
    mode (`neg_sims_by_key` keyed by `(adduct, energy_ev, instrument)`), plus optional native positive adduct
    routing (`pos_sims_by_key` keyed by `(adduct, energy_ev)`)."""
    vals = []
    merged_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    for entry in spectra:
        cut, mmz, mw, shift, fam, plan = entry[:6]
        if fam == "N":
            if neg_sims_by_key is not None:
                neg_ad = entry[6] if len(entry) >= 7 and entry[6] is not None else "[M-H]-"
                neg_inst = entry[7] if len(entry) >= 8 and entry[7] is not None else "timsTOF"
                if len(plan) == 1:
                    ev = plan[0][0]
                    smz, sit = neg_sims_by_key[(neg_ad, ev, neg_inst)][smiles]
                    smz = np.asarray(smz, np.float64)
                    sit = np.asarray(sit, np.float64)
                else:
                    mkey = ("N", neg_ad, neg_inst, plan)
                    if mkey not in merged_cache:
                        parts = [
                            (neg_sims_by_key[(neg_ad, ev, neg_inst)][smiles][0],
                             neg_sims_by_key[(neg_ad, ev, neg_inst)][smiles][1], wt)
                            for ev, wt in plan
                        ]
                        merged_cache[mkey] = merge_energy_spectra(parts)
                    smz, sit = merged_cache[mkey]
            else:
                smz, sit = neg_sims[smiles]
                smz = np.asarray(smz, np.float64) + shift
                sit = np.asarray(sit, np.float64)
            m_use = metric if metric_scope == "all" else "cosine"
            vals.append(spectrum_similarity(cut, mmz, mw, smz, sit, metric=m_use, entropy_weight=entropy_weight))
        else:
            if pos_sims_by_key is not None:
                pos_ad = entry[6] if len(entry) >= 7 and entry[6] is not None else "[M+H]+"
                if len(plan) == 1:
                    ev = plan[0][0]
                    d_ev = pos_sims_by_key.get((pos_ad, ev))
                    if d_ev is None:
                        d_ev = pos_sims_by_key[("[M+H]+", ev)]
                    smz, sit = d_ev[smiles]
                    smz = np.asarray(smz, np.float64)
                    sit = np.asarray(sit, np.float64)
                else:
                    mkey = ("H", pos_ad, plan)
                    if mkey not in merged_cache:
                        parts = []
                        for ev, wt in plan:
                            d_ev = pos_sims_by_key.get((pos_ad, ev))
                            if d_ev is None:
                                d_ev = pos_sims_by_key[("[M+H]+", ev)]
                            parts.append((d_ev[smiles][0], d_ev[smiles][1], wt))
                        merged_cache[mkey] = merge_energy_spectra(parts)
                    smz, sit = merged_cache[mkey]
            else:
                if len(plan) == 1:
                    ev = plan[0][0]
                    smz, sit = pos_sims_by_energy[ev][smiles]
                    smz = np.asarray(smz, np.float64)
                    sit = np.asarray(sit, np.float64)
                else:
                    mkey = ("H", plan)
                    if mkey not in merged_cache:
                        parts = [(pos_sims_by_energy[ev][smiles][0], pos_sims_by_energy[ev][smiles][1], wt) for ev, wt in plan]
                        merged_cache[mkey] = merge_energy_spectra(parts)
                    smz, sit = merged_cache[mkey]
            v = spectrum_similarity(cut, mmz, mw, smz, sit, metric=metric, entropy_weight=entropy_weight)
            vals.append(v * pos_scale)
    return float(np.mean(vals)) if vals else 0.0


_ROUTED_STATE: tuple = ()


def _routed_worker(task: list) -> list:
    spectra, pos_sims_by_energy, neg_sims, metric, metric_scope, entropy_weight, pos_scale, neg_sims_by_key, pos_sims_by_key = _ROUTED_STATE
    return [
        (r, candidate_routed_similarity(spectra[m], s, pos_sims_by_energy, neg_sims,
                                        metric=metric, metric_scope=metric_scope,
                                        entropy_weight=entropy_weight, pos_scale=pos_scale,
                                        neg_sims_by_key=neg_sims_by_key, pos_sims_by_key=pos_sims_by_key))
        for r, m, s in task
    ]


def _routed_worker_spawn(args: tuple) -> list:
    task, spectra_sub, pos_sub, neg_sub, metric, metric_scope, entropy_weight, pos_scale, nkey_sub, pkey_sub = args
    return [
        (r, candidate_routed_similarity(spectra_sub[m], s, pos_sub, neg_sub,
                                        metric=metric, metric_scope=metric_scope,
                                        entropy_weight=entropy_weight, pos_scale=pos_scale,
                                        neg_sims_by_key=nkey_sub, pos_sims_by_key=pkey_sub))
        for r, m, s in task
    ]


def routed_cosines(
    mol: np.ndarray,
    smiles: np.ndarray,
    spectra: dict,
    pos_sims_by_energy: dict[float, dict],
    neg_sims: dict,
    processes: int = 1,
    metric: str = "cosine",
    metric_scope: str = "all",
    entropy_weight: float = 0.5,
    pos_scale: float = 1.0,
    neg_sims_by_key: dict[tuple[str, float, str], dict] | None = None,
    pos_sims_by_key: dict[tuple[str, float], dict] | None = None,
) -> np.ndarray:
    """Parallel polarity-routed, energy-matched GLACIER similarities (fork on CPU, spawn if CUDA initialized)."""
    global _ROUTED_STATE
    if metric not in METRICS:
        raise ValueError(f"metric {metric!r}: one of {METRICS}")
    if metric_scope not in METRIC_SCOPES:
        raise ValueError(f"metric_scope {metric_scope!r}: one of {METRIC_SCOPES}")
    ew = _validate_entropy_weight(entropy_weight)
    _ROUTED_STATE = (spectra, pos_sims_by_energy, neg_sims, metric, metric_scope, ew, float(pos_scale), neg_sims_by_key, pos_sims_by_key)
    items = list(zip(range(len(mol)), np.asarray(mol).tolist(), list(smiles)))
    out = np.full(len(items), np.nan)
    try:
        if processes > 1 and len(items) > 1000:
            chunk = max(500, (len(items) + processes * 4 - 1) // (processes * 4))
            tasks = [items[a:a + chunk] for a in range(0, len(items), chunk)]
            if _cuda_initialized():
                spawn_tasks = []
                for t in tasks:
                    ms = {m for _, m, _ in t}
                    ss = {s for _, _, s in t}
                    sp_sub = {m: spectra[m] for m in ms}
                    p_sub = {ev: {s: d[s] for s in ss if s in d} for ev, d in pos_sims_by_energy.items()}
                    n_sub = {s: neg_sims[s] for s in ss if s in neg_sims}
                    nkey_sub = (
                        None if neg_sims_by_key is None
                        else {k: {s: d[s] for s in ss if s in d} for k, d in neg_sims_by_key.items()}
                    )
                    pkey_sub = (
                        None if pos_sims_by_key is None
                        else {k: {s: d[s] for s in ss if s in d} for k, d in pos_sims_by_key.items()}
                    )
                    spawn_tasks.append((t, sp_sub, p_sub, n_sub, metric, metric_scope, ew, float(pos_scale), nkey_sub, pkey_sub))
                pool = mp.get_context("spawn").Pool(processes)
                try:
                    for part in pool.imap(_routed_worker_spawn, spawn_tasks, chunksize=1):
                        for r, v in part:
                            out[r] = v
                finally:
                    pool.close()
                    pool.join()
            else:
                with mp.get_context("fork").Pool(processes) as pool:
                    for part in pool.imap(_routed_worker, tasks, chunksize=1):
                        for r, v in part:
                            out[r] = v
        else:
            for r, v in _routed_worker(items):
                out[r] = v
    finally:
        _ROUTED_STATE = ()
    return out
