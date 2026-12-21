"""The query dashboard's server: the page and its data, on this box, with the standard library's HTTP server.

  .venv/bin/python -I pipeline/dashboard/server.py [--port 8765] [--host 127.0.0.1] [--work DIR]

It serves the datasets that pipeline/dashboard/prepare.py wrote to build/dashboard/ (--work names another directory).
It listens on this box only (127.0.0.1); from a laptop, forward the port over SSH and open the page there:

  ssh -N -L 8765:localhost:8765 <this box>        then open http://localhost:8765

What it computes on request, from the prepared tables and the shared reference spectra: the structure drawings (RDKit),
GLACIER's simulation of a guess against each query spectrum (the cosine as GLACIER's term computes it), and the guess's
reference spectra against each query spectrum of the same adduct (the library cosine's pair cosine), with the query's
own twins marked hidden, as the library hid them.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.dashboard import GUESSES, NAMES, PACKAGE, REFERENCE, WORK  # noqa: E402

STATIC = PACKAGE / "static"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".svg": "image/svg+xml", ".json": "application/json"}
MAX_REFERENCE = 60  # reference spectra sent per guess, the best first
PER_SPECTRUM = 15  # and at least the best this many of each query spectrum, so that each one's best is listed
TOL_DA, TOL_PPM = 0.01, 15.0  # GLACIER's term's matching tolerance: max(0.01 Da, 15 ppm)
QUERY_FIELDS = ["molecule_id", "answer_formula", "exact_mass", "place", "place_library_off", "status", "n_candidates", "answer_gap", "fold",
                "development", "trained_on", "no_reference_left", "pubchem_only", "answer_key", "adducts", "n_query_spectra", "n_promoted",
                "first_key", "precursor_mz"]


def clean(x):
    """A value made JSON-safe: numpy scalars as Python ones, NaN and infinities as null, arrays as lists."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return [clean(v) for v in x.tolist()]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(float(x)) else float(x)
    if x is pd.NA or x is pd.NaT or x is None:
        return None
    return x


# ------------------------------------------------------------------------------------------------------ the data

class Dataset:
    """One prepared dataset, loaded once."""

    def __init__(self, directory: Path):
        self.dir = directory
        self.record = json.loads((directory / "record.json").read_text())
        self.queries = pd.read_parquet(directory / "queries.parquet")
        self.query_index = {m: i for i, m in enumerate(self.queries.molecule_id)}
        g = pd.read_parquet(directory / "guesses.parquet")
        g["formula_key"] = g.formula_key.map(lambda v: None if pd.isna(v) else str(int(v)))
        self.guesses = g
        self.by_molecule = g.groupby("molecule_id").indices
        s = pd.read_parquet(directory / "spectra.parquet")
        self.spectra = {m: d.reset_index(drop=True) for m, d in s.groupby("molecule_id")}
        sims = pd.read_parquet(directory / "simulations.parquet")
        self.simulations = {sm: (np.asarray(mz, np.float64), np.asarray(it, np.float64)) for sm, mz, it in zip(sims.smiles, sims.mz, sims.intensity)}
        h = pd.read_parquet(directory / "hide.parquet")
        self.hidden = h.groupby("molecule_id").observation_key.agg(set).to_dict()

    def summary(self) -> dict:
        r = self.record
        return {"id": r["dataset"], "name": NAMES.get(r["dataset"], r["dataset"]), "queries": r["counts"]["queries"], "weights_set": r["weights_set"],
                "by_status": r["counts"]["by_status"], "date": r["date"], "check": r.get("check"), "order": r["order"], "share": r["share"],
                "gap": r.get("gap"), "prior_split": r["prior_split"], "fragment": r["fragment"], "unscored": r.get("unscored"), "guesses": GUESSES}

    def query_table(self) -> dict:
        q = self.queries[[c for c in QUERY_FIELDS if c in self.queries.columns]]
        return {"columns": list(q.columns), "rows": clean(q.to_numpy(dtype=object).tolist())}

    def query(self, molecule: str) -> dict:
        i = self.query_index[molecule]
        q = self.queries.iloc[i].to_dict()
        rows = self.by_molecule.get(molecule)
        g = self.guesses.iloc[rows] if rows is not None else self.guesses.iloc[[]]
        g = g.sort_values("place", na_position="last")
        spectra = []
        for _, s in self.spectra.get(molecule, pd.DataFrame()).iterrows():
            mz, it = np.asarray(s.ms2_mzs, np.float64), np.asarray(s.ms2_normalized_intensities, np.float64)
            spectra.append({"spectrum_id": s.spectrum_id, "adduct": s.adduct, "ionization_mode": s.ionization_mode, "instrument_type": s.instrument_type,
                            "precursor_mz": s.precursor_mz, "collision_energy": s.collision_energy_orig, "n_peaks": len(mz),
                            "mz": mz, "intensity": it / it.max() if len(it) and it.max() > 0 else it})
        return clean({"query": q, "guesses": g.to_dict("records"), "spectra": spectra})


class Data:
    def __init__(self, work: Path):
        self.work = work
        self.lock = threading.Lock()
        self.loaded: dict[str, Dataset] = {}
        self._reference = None

    def available(self) -> list[str]:
        order = list(NAMES)
        found = [d.name for d in self.work.iterdir() if (d / "record.json").exists()] if self.work.is_dir() else []
        return sorted(found, key=lambda d: (order.index(d) if d in order else len(order), d))

    def dataset(self, name: str) -> Dataset:
        if name not in self.available():
            raise KeyError(f"no prepared dataset {name!r} in {self.work}")
        with self.lock:
            if name not in self.loaded:
                t0 = time.time()
                self.loaded[name] = Dataset(self.work / name)
                print(f"loaded {name} in {time.time() - t0:.1f} s", flush=True)
            return self.loaded[name]

    def reference(self):
        with self.lock:
            if self._reference is None:
                from pipeline.isomer_rank.reference import Reference
                self._reference = Reference(REFERENCE)
            return self._reference


# ------------------------------------------------------------------------------------------------------ the spectra

def matched(a: np.ndarray, b: np.ndarray, ppm: float | None) -> np.ndarray:
    """Per peak of `a` (m/z): whether a peak of `b` lies within the tolerance (max(TOL_DA, ppm) or TOL_DA alone)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros(len(a), bool)
    b = np.sort(b)
    tol = np.maximum(TOL_DA, (ppm or 0.0) * 1e-6 * a)
    i = np.searchsorted(b, a - tol, "left")
    return (i < len(b)) & (np.abs(b[np.minimum(i, len(b) - 1)] - a) <= tol)


def glacier_view(ds: Dataset, molecule: str, smiles: str) -> dict:
    from pipeline.isomer_rank import simulated
    sim = ds.simulations.get(smiles)
    if sim is None:
        return {"available": False, "why": "the stores hold no simulation of this structure: GLACIER's term was not computed for it "
                                           "(it applies to each query's first 100 candidates by the ranker's score)"}
    smz, sit = sim
    if len(smz) == 0:
        return {"available": False, "why": "GLACIER's simulation of this structure is empty (the term scores it 0)"}
    sit = sit / sit.max() if sit.max() > 0 else sit
    per = []
    for _, s in ds.spectra.get(molecule, pd.DataFrame()).iterrows():
        mz, it = np.asarray(s.ms2_mzs, np.float64), np.asarray(s.ms2_normalized_intensities, np.float64)
        c = simulated.comparable(mz, it, s.precursor_mz, s.adduct)
        if c is None:
            per.append({"spectrum_id": s.spectrum_id, "comparable": False, "shift": 0.0, "cosine": None,
                        "why": f"{s.adduct} is not compared with GLACIER's [M+H]+ simulation" if s.adduct not in simulated.FAMILY
                        else "no peak is left below the precursor"})
            continue
        cut, cmz, w, shift = c
        per.append({"spectrum_id": s.spectrum_id, "comparable": True, "shift": shift, "cut": cut,
                    "cosine": simulated.cosine(cut, cmz, w, smz + shift, sit),
                    "query_matched": matched(mz, smz + shift, TOL_PPM), "simulation_matched": matched(smz + shift, mz, TOL_PPM)})
    return {"available": True, "mz": smz, "intensity": sit, "per_spectrum": per}


def reference_view(data: Data, ds: Dataset, molecule: str, key: str) -> dict:
    from pipeline.isomer_rank import cosine as C
    ref = data.reference()
    k = int(ref.key_index([key])[0])
    if k < 0:
        return {"count": 0, "spectra": []}
    A = len(ref.adducts)
    lo, hi = np.searchsorted(ref.group_codes, [k * A, (k + 1) * A])
    if hi <= lo:
        return {"count": 0, "spectra": []}
    rows = np.arange(int(ref.group_starts[lo]), int(ref.group_starts[hi]))
    hidden = ds.hidden.get(molecule, set())
    queries = ds.spectra.get(molecule, pd.DataFrame())
    out = []
    for i in rows:
        a = ref.adducts[int(ref.spectrum_adduct[i])]
        p0, p1 = int(ref.spectrum_peak_starts[i]), int(ref.spectrum_peak_starts[i + 1])
        rmz, rit = np.asarray(ref.peak_mz[p0:p1], np.float64), np.asarray(ref.peak_intensity[p0:p1], np.float64)
        obs = ref.spectrum_observation_key[i]
        obs = obs.decode() if isinstance(obs, bytes) else str(obs)
        cos = {}
        for _, s in queries.iterrows():
            if s.adduct == a:
                cos[s.spectrum_id] = C.cosine(np.asarray(s.ms2_mzs, np.float64), np.asarray(s.ms2_normalized_intensities, np.float64), rmz, rit)
        out.append({"row": int(i), "adduct": a, "precursor_mz": float(ref.spectrum_precursor_mz[i]), "observation_key": obs,
                    "hidden": obs in hidden, "same_adduct": bool(cos), "cosines": cos, "best": max(cos.values()) if cos else None,
                    "mz": rmz, "intensity": rit / rit.max() if len(rit) and rit.max() > 0 else rit})
    out.sort(key=lambda r: (not r["same_adduct"], r["hidden"], -(r["best"] if r["best"] is not None else -1)))
    # the library cosine as the stage computes it: per query spectrum, the best cosine over the visible reference
    # spectra of its adduct; their mean over the query spectra that have one (stage.library_cosines)
    per = []
    for _, s in queries.iterrows():
        vis = [r["cosines"][s.spectrum_id] for r in out if s.spectrum_id in r["cosines"] and not r["hidden"]]
        hid = sum(1 for r in out if s.spectrum_id in r["cosines"] and r["hidden"])
        per.append({"spectrum_id": s.spectrum_id, "adduct": s.adduct, "visible": len(vis), "hidden": hid, "best": max(vis) if vis else None})
    got = [p["best"] for p in per if p["best"] is not None]
    # the spectra sent: the best PER_SPECTRUM of each query spectrum (hidden ones included), then the rest in order
    chosen = []
    for _, s in queries.iterrows():
        mine = sorted((r for r in out if s.spectrum_id in r["cosines"]), key=lambda r: -r["cosines"][s.spectrum_id])
        chosen += [r["row"] for r in mine[:PER_SPECTRUM]]
    chosen = set(chosen)
    shown = [r for r in out if r["row"] in chosen]
    shown += [r for r in out if r["row"] not in chosen][:max(0, MAX_REFERENCE - len(shown))]
    shown.sort(key=lambda r: (not r["same_adduct"], r["hidden"], -(r["best"] if r["best"] is not None else -1)))
    for r in shown:
        r["query_matched"] = {s.spectrum_id: matched(np.asarray(s.ms2_mzs, np.float64), r["mz"], None) for _, s in queries.iterrows()}
        r["reference_matched"] = {s.spectrum_id: matched(r["mz"], np.asarray(s.ms2_mzs, np.float64), None) for _, s in queries.iterrows()}
    return {"count": len(out), "shown": len(shown), "spectra": shown, "per_spectrum": per,
            "library_cosine": float(np.mean(got)) if got else None}


# ------------------------------------------------------------------------------------------------------ the drawings

@lru_cache(maxsize=50000)
def structure_svg(smiles: str, width: int, height: int, dark: bool) -> str:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Draw import rdMolDraw2D
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        m = Chem.MolFromSmiles(smiles, sanitize=False)
    d = rdMolDraw2D.MolDraw2DSVG(width, height)
    o = d.drawOptions()
    if dark:
        rdMolDraw2D.SetDarkMode(o)
    o.clearBackground = False
    o.padding = 0.06
    o.bondLineWidth = 1.5 if width < 200 else 2.0
    o.minFontSize = 9
    if m is None:
        return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><text x="8" y="20" font-size="12">unreadable</text></svg>'
    try:
        rdMolDraw2D.PrepareAndDrawMolecule(d, m)
    except Exception:  # noqa: BLE001 - a structure RDKit cannot draw still gets a box
        return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><text x="8" y="20" font-size="12">not drawable</text></svg>'
    d.FinishDrawing()
    return d.GetDrawingText()


# ------------------------------------------------------------------------------------------------------ the server

def make_handler(data: Data):
    class Handler(BaseHTTPRequestHandler):
        server_version = "QueryDashboard/1"

        def log_message(self, fmt, *args):  # quiet: only errors
            if args and str(args[1] if len(args) > 1 else "").startswith(("4", "5")):
                sys.stderr.write(f"{self.address_string()} {fmt % args}\n")

        def send(self, body: bytes, ctype: str, status=HTTPStatus.OK, cache: bool = False):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def json(self, obj, status=HTTPStatus.OK):
            self.send(json.dumps(clean(obj), allow_nan=False).encode(), "application/json", status)

        def file(self, path: Path, cache: bool = False):
            if not path.is_file():
                return self.json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            self.send(path.read_bytes(), TYPES.get(path.suffix, "application/octet-stream"), cache=cache)

        def do_GET(self):  # noqa: N802 - the http.server name
            u = urlparse(self.path)
            p = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path in ("/", "/index.html"):
                    return self.file(STATIC / "index.html")
                if u.path.startswith("/static/"):
                    name = u.path[len("/static/"):]
                    if "/" in name or name.startswith("."):
                        return self.json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                    return self.file(STATIC / name)
                if u.path == "/vendor/plotly.min.js":
                    import plotly
                    return self.file(Path(plotly.__file__).parent / "package_data" / "plotly.min.js", cache=True)
                if u.path == "/api/datasets":
                    return self.json({"datasets": [data.dataset(d).summary() for d in data.available()], "work": str(data.work)})
                if u.path == "/api/queries":
                    return self.json(data.dataset(p["dataset"]).query_table())
                if u.path == "/api/query":
                    return self.json(data.dataset(p["dataset"]).query(p["molecule"]))
                if u.path == "/api/spectra":
                    ds = data.dataset(p["dataset"])
                    m, key = p["molecule"], p["key"]
                    rows = ds.by_molecule.get(m)
                    g = ds.guesses.iloc[rows] if rows is not None else ds.guesses.iloc[[]]
                    g = g[g.key == key]
                    if g.empty:
                        return self.json({"error": f"{key} is not a guess of {m}"}, HTTPStatus.NOT_FOUND)
                    return self.json({"key": key, "glacier": glacier_view(ds, m, g.smiles.iloc[0]), "reference": reference_view(data, ds, m, key)})
                if u.path == "/api/structure.svg":
                    w, h = min(int(p.get("w", 160)), 800), min(int(p.get("h", 120)), 800)
                    svg = structure_svg(p["smiles"], w, h, p.get("dark") == "1")
                    return self.send(svg.encode(), "image/svg+xml", cache=True)
                return self.json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except KeyError as e:
                return self.json({"error": f"missing or unknown: {e}"}, HTTPStatus.BAD_REQUEST)
            except (BrokenPipeError, ConnectionResetError):
                return None
            except Exception as e:  # noqa: BLE001 - the page shows the error, the server stays up
                import traceback
                traceback.print_exc()
                return self.json({"error": f"{type(e).__name__}: {e}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1", help="the address to listen on (default this box only)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--work", default=str(WORK), help="the prepared datasets (prepare.py's output)")
    a = ap.parse_args()
    data = Data(Path(a.work))
    found = data.available()
    if not found:
        raise SystemExit(f"no prepared dataset in {a.work}: run pipeline/dashboard/prepare.py first")
    server = ThreadingHTTPServer((a.host, a.port), make_handler(data))
    print(f"the query dashboard on http://{a.host}:{a.port} ({len(found)} datasets: {', '.join(found)})", flush=True)
    print(f"from a laptop: ssh -N -L {a.port}:localhost:{a.port} <this box>, then open http://localhost:{a.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
