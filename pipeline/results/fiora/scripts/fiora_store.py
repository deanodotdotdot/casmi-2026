"""A store of FIORA's simulated spectra, made beforehand in FIORA's own environment (17 November 2026).

The ranking stage does not import FIORA: a scorer reads this store. The builder takes a task list (a parquet file with
the columns smiles, adduct and energy: FIORA's precursor mode, "[M+H]+" or "[M-H]-", and its energy input on the
normalised scale its training library records) and writes what FIORA simulates as parquet shards
(part-NNNNN.parquet: smiles, adduct, energy, mz, intensity, error) in the store's directory. It skips what the store
holds, so that a stopped run goes on where it stopped, and it writes a shard every FLUSH structures.

FIORA is run as pipeline/results/fiora/scripts/fiora_check.py ran it on 11 November (FIORA OS v1.0.0, its repository
and weights in the main checkout's build/fiora/downloads, read-only; the weights loaded by FIORA's own
load_from_state_dict, torch.load with weights_only=True), one torch thread per process, the instrument "HCD", the
fragmentation depth 1 and the minimum intensity 0.001 of fiora-predict.

  PY312 -I pipeline/results/fiora/scripts/fiora_store.py --tasks TASKS.parquet --store DIR --processes 7

FIORA's environment is the main checkout's build/fiora/venv (FIORA's pinned versions: torch 2.6.0+cpu,
torch_geometric 2.6.1, RDKit 2024.09.6). Its interpreter link names /usr/bin/python3.12, which the box no longer has
(17 November 2026), so the builder runs on a CPython 3.12 of its own choosing (PY312: uv's
~/.local/share/uv/python/cpython-3.12.3-linux-x86_64-gnu/bin/python3.12, the project's .venv's base) and adds that
environment's site-packages itself (FIORA_SITE), read-only. Run it from this checkout so that the store is written in
this checkout's build/.
"""
from __future__ import annotations

import site
import sys
from pathlib import Path

MAIN = Path("/home/dean/mass-spec")  # FIORA's install is the main checkout's (read-only)
FIORA_SITE = MAIN / "build" / "fiora" / "venv" / "lib" / "python3.12" / "site-packages"
if __name__ in ("__main__", "__mp_main__") and not any("build/fiora/venv" in p for p in sys.path):  # imported, it adds nothing
    site.addsitedir(str(FIORA_SITE))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FIORA_REPO = MAIN / "build" / "fiora" / "downloads" / "fiora_repo"
MODEL = FIORA_REPO / "fiora" / "resources" / "models" / "fiora_OS_v1.0.0.pt"
STATE_SHA256 = "83221e187991f116a8aed1bf272dd656cf31721a177dcbb0239f414c8df31a0e"
FLUSH = 1000

_W: dict = {}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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
    model = FioraModel.load_from_state_dict(model_path)
    model.eval()
    sets = model.model_params.get("setup_features_categorical_set")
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


def held(store: Path) -> set:
    out = set()
    for p in sorted(store.glob("part-*.parquet")):
        t = pd.read_parquet(p, columns=["smiles", "adduct", "energy"])
        out |= set(zip(t.smiles, t.adduct, t.energy.astype(float)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", required=True, type=Path)
    ap.add_argument("--store", required=True, type=Path)
    ap.add_argument("--processes", type=int, default=7)
    a = ap.parse_args()
    sha = hashlib.sha256(Path(str(MODEL).replace(".pt", "_state.pt")).read_bytes()).hexdigest()
    if sha != STATE_SHA256:
        raise SystemExit(f"{MODEL}: SHA-256 {sha}, not FIORA OS v1.0.0's {STATE_SHA256}")
    a.store.mkdir(parents=True, exist_ok=True)
    t = pd.read_parquet(a.tasks)
    have = held(a.store)
    todo: dict = {}
    for s, ad, e in zip(t.smiles, t.adduct, t.energy.astype(float)):
        if (s, ad, e) not in have:
            todo.setdefault(s, []).append((ad, e))
    todo = {s: sorted(set(v)) for s, v in todo.items()}
    items = list(todo.items())  # in the task list's order: the first datasets first
    log(f"{sum(len(v) for _, v in items):,} simulations of {len(items):,} structures to make, {len(have):,} held; {a.processes} processes")
    if not items:
        return
    import multiprocessing as mp
    t0, rows, n = time.time(), [], 0

    def flush():
        nonlocal rows
        if rows:
            k = len(list(a.store.glob("part-*.parquet")))
            pd.DataFrame(rows, columns=["smiles", "adduct", "energy", "mz", "intensity", "error"]).to_parquet(a.store / f"part-{k:05d}.parquet", index=False)
            rows = []

    with mp.get_context("spawn").Pool(a.processes, initializer=_init, initargs=(str(FIORA_REPO), str(MODEL))) as pool:
        for res in pool.imap(_simulate, items, chunksize=4):
            rows += res
            n += 1
            if n % FLUSH == 0:
                flush()
                log(f"  {n:,} of {len(items):,} structures ({time.time() - t0:.0f} s, {n / (time.time() - t0):.1f} per s)")
    flush()
    log(f"done: {n:,} structures in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
