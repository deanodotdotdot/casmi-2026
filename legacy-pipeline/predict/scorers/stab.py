"""The stab scorer (results/rankers/stab/README.md, track en-stability): the ground-state energy of each candidate
relative to the candidates of identical molecular formula and net charge among S4's first TOP_POSITIONS keys, from
GFN2-xTB (the `xtb` program, LGPL-3.0, https://github.com/grimme-lab/xtb, release 6.7.1; gas phase, no thermal or
entropic terms). Hypothesis (the user's): among isomers, the true structure tends to be the more stable one.

Which candidates: the first TOP_POSITIONS (100) keys in S4's order (a variant may set another scope through
Context.extra[TOP_POSITIONS_KEY], as glacier does), grouped by their molecular formula label: RDKit's CalcMolFormula
of the structure the energy is computed for (every element with its hydrogens, and the net charge as a trailing +/-),
groups of two or more. Every other candidate, and every member of a singleton group, gets NaN in every column. This
is the one place a value depends on the keys' order (which candidates are scored); the table and serving paths both
pass S4's order.

The structure: the candidate's SMILES, its tautomer canonicalised with RDKit's TautomerEnumerator (default settings,
the canonicaliser the metric key uses, benchmark/scorer.py), stereochemistry as the SMILES gives it (what the
canonicaliser keeps of it); unspecified stereo centres take whatever the seeded embedding gives them. NaN (status
in parentheses) for a SMILES RDKit cannot parse ("parse"), more than one fragment ("fragments"), an element beyond
radon or a dummy atom ("element"), more than MAX_HEAVY heavy atoms ("size"), no embedding ("embed"), an RDKit step
(tautomer, embeddings, force field) past RDKIT_LIMIT seconds of wall time ("rdkit-timeout"), a structure's process
dying without a record ("crash"), or no GFN2 energy on any conformer ("xtb": an SCC failure, a crash, a timeout, a
rearranged geometry under GEOMETRY "opt"). Each structure runs in a forked child process so that the RDKit step can
be stopped; xtb calls have their own timeouts.

The energy (kcal/mol): the lowest over conformers. N_CONFORMERS ETKDGv3 embeddings (seed SEED, one thread, retried
once with random coordinates), each optimised with MMFF94 (UFF when MMFF lacks parameters, the raw embedding when
both do), then GEOMETRY "sp": GFN2-xTB single points on the KEEP_CONFORMERS lowest force-field conformers; or
GEOMETRY "opt": a GFN2-xTB optimisation (--opt normal) of the KEEP_OPT lowest. Charge from the formal charges,
unpaired electrons from RDKit's radical count. Every xtb call runs with one thread (OMP_NUM_THREADS=1).

Columns, within the candidate's formula group G (members with a finite energy; at least two of them, else NaN):
  stab_rel      E - min E over G, kcal/mol (>= 0; lower = more stable): the primary column
  stab_rank     1 + the members of G with a strictly lower E (1 = the most stable)
  stab_z        (E - mean) / standard deviation over G (ddof 0); NaN when the deviation is 0
  stab_gap      E - the lowest E among the other members of G, kcal/mol (negative only for the most stable member:
                by how much it beats the next-best)
  stab_group_n  |G| counted over every member, failures included (NaN for a singleton)

The energies are cached per (structure SMILES, SIGNATURE) in ENERGY_CACHE (JSON lines), so the benchmark's
conditions and the prediction path never compute a structure twice. Without the xtb binary (named by $STAB_XTB, never
discovered) every column is NaN (logged once).
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from predict.scorers import Context, MoleculeInput, Scorer

ROOT = Path(__file__).resolve().parent.parent.parent
COLUMNS = ("stab_rel", "stab_rank", "stab_z", "stab_gap", "stab_group_n")
TOP_POSITIONS = 100
TOP_POSITIONS_KEY = "stab_top_positions"
XTB_VERSION = "6.7.1"
XTB_ENV = "STAB_XTB"  # path of the xtb binary: an explicit opt-in, never discovered (e.g. build/stab/xtb/xtb-dist/bin/xtb)
HARTREE_KCAL = 627.5094740631
N_CONFORMERS = 10
KEEP_CONFORMERS = 3
KEEP_OPT = 1
SEED = 61453
MAX_HEAVY = 100
GEOMETRY = "opt"  # "sp" or "opt": the pre-registered cost rule chose "opt" (results/rankers/stab/geometry.json)
TIMEOUT_SP, TIMEOUT_OPT = 300, 1800  # seconds per xtb call
RDKIT_LIMIT = 300.0  # seconds of wall time for one structure's RDKit step (tautomer, embeddings, force field); past it
#                      the structure is NaN, "rdkit-timeout" (PREREGISTRATION.md, amendment 1: a structure stalled the
#                      first energies run inside RDKit's embedding, which has no time limit of its own; the slowest
#                      structure that still embeds takes 108 s, results/rankers/stab/rdkit_scan.json)
SIGNATURE = (f"gfn2-xtb{XTB_VERSION}|{GEOMETRY}|etkdg3-n{N_CONFORMERS}-k{KEEP_CONFORMERS}-o{KEEP_OPT}-s{SEED}|mmff94"
             f"|taut-canon|rdkit-limit{RDKIT_LIMIT:g}s")
ENERGY_CACHE = ROOT / "build" / "rankers" / "stab" / "energies.jsonl"

_TE = None
_ENERGY_RE = re.compile(r"\|\s*TOTAL ENERGY\s+(-?\d+\.\d+)\s+Eh\s*\|")


# --- the structure ---------------------------------------------------------------------------------------------------

def structure(smiles: str):
    """(RDKit mol of the structure scored, status): the tautomer-canonical form of the SMILES with its stereo as
    given; (None, status) when it cannot be scored."""
    global _TE
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return None, "parse"
    if len(Chem.GetMolFrags(mol)) > 1:
        return None, "fragments"
    if any(a.GetAtomicNum() == 0 or a.GetAtomicNum() > 86 for a in mol.GetAtoms()):
        return None, "element"
    if mol.GetNumHeavyAtoms() > MAX_HEAVY:
        return None, "size"
    if _TE is None:
        _TE = rdMolStandardize.TautomerEnumerator()
    try:
        canon = _TE.Canonicalize(mol)
        if canon is not None and Chem.MolToSmiles(canon):
            mol = canon
    except Exception:  # noqa: BLE001  (the SMILES as given, as the metric key falls back)
        pass
    return mol, "ok"


def formula_label(smiles: str) -> str | None:
    """The group label: RDKit's CalcMolFormula of the SMILES (elements with hydrogens, net charge as a trailing +/-;
    the tautomer canonicaliser moves hydrogens only, so the structure scored has the same label); None when RDKit
    cannot parse it."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    return None if mol is None else rdMolDescriptors.CalcMolFormula(mol)


# --- the energy ------------------------------------------------------------------------------------------------------

def xtb_binary() -> Path | None:
    """The xtb binary named by $STAB_XTB, or None: the scorer runs no external program unless it is named."""
    v = os.environ.get(XTB_ENV)
    p = Path(v) if v else None
    return p if p is not None and p.is_file() and os.access(p, os.X_OK) else None


def xtb_env(xtb: Path) -> dict:
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_MAX_ACTIVE_LEVELS="1",
               OMP_STACKSIZE="1G", XTBPATH=str(xtb.parent.parent / "share" / "xtb"))
    return env


def parse_energy(stdout: str) -> float:
    """The last TOTAL ENERGY (Eh) of an xtb run's output, NaN when there is none."""
    hits = _ENERGY_RE.findall(stdout or "")
    return float(hits[-1]) if hits else float("nan")


def xyz_block(mol, conf_id: int) -> str:
    conf = mol.GetConformer(conf_id)
    lines = [str(mol.GetNumAtoms()), ""]
    for a in mol.GetAtoms():
        p = conf.GetAtomPosition(a.GetIdx())
        lines.append(f"{a.GetSymbol():<3s} {p.x: .8f} {p.y: .8f} {p.z: .8f}")
    return "\n".join(lines) + "\n"


def read_xyz(path: Path) -> np.ndarray:
    rows = path.read_text().splitlines()
    n = int(rows[0].split()[0])
    return np.array([[float(v) for v in r.split()[1:4]] for r in rows[2:2 + n]])


def connectivity(mol, xyz: np.ndarray) -> np.ndarray:
    """Heavy-atom adjacency by distance (1.25 x the sum of covalent radii): the check that a GFN2 optimisation kept
    the constitution."""
    from rdkit import Chem
    pt = Chem.GetPeriodicTable()
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    r = np.array([pt.GetRcovalent(mol.GetAtomWithIdx(i).GetAtomicNum()) for i in heavy])
    x = xyz[heavy]
    d = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1))
    adj = d < 1.25 * (r[:, None] + r[None, :])
    np.fill_diagonal(adj, False)
    return adj


def run_xtb(xtb: Path, mol, conf_id: int, charge: int, uhf: int, opt: bool) -> tuple[float, str]:
    """(GFN2 total energy in Eh, status) of one conformer: a single point, or an optimisation from it."""
    work = Path(tempfile.mkdtemp(prefix="stab-xtb-"))
    try:
        (work / "in.xyz").write_text(xyz_block(mol, conf_id))
        cmd = [str(xtb), "in.xyz", "--gfn", "2", "--chrg", str(int(charge)), "--uhf", str(int(uhf)), "--norestart"]
        if opt:
            cmd += ["--opt", "normal"]
        try:
            p = subprocess.run(cmd, cwd=work, env=xtb_env(xtb), capture_output=True, text=True,
                               timeout=TIMEOUT_OPT if opt else TIMEOUT_SP)
        except subprocess.TimeoutExpired:
            return float("nan"), "timeout"
        e = parse_energy(p.stdout)
        if p.returncode != 0 or not math.isfinite(e):
            return float("nan"), f"exit{p.returncode}"
        if opt:
            out = work / "xtbopt.xyz"
            if not out.is_file():
                return float("nan"), "noopt"
            if not np.array_equal(connectivity(mol, read_xyz(work / "in.xyz")), connectivity(mol, read_xyz(out))):
                return float("nan"), "rearranged"
        return e, "ok"
    finally:
        shutil.rmtree(work, ignore_errors=True)


def conformers(mol):
    """(mol with hydrogens and its conformers, force-field energies, force field name) or (None, None, status)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mh = Chem.AddHs(mol)
    p = AllChem.ETKDGv3()
    p.randomSeed = SEED
    p.numThreads = 1
    cids = list(AllChem.EmbedMultipleConfs(mh, N_CONFORMERS, p))
    if not cids:
        p.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mh, N_CONFORMERS, p))
    if not cids:
        return None, None, "embed"
    if AllChem.MMFFHasAllMoleculeParams(mh):
        res, ff = AllChem.MMFFOptimizeMoleculeConfs(mh, numThreads=1, maxIters=2000), "mmff"
    elif AllChem.UFFHasAllMoleculeParams(mh):
        res, ff = AllChem.UFFOptimizeMoleculeConfs(mh, numThreads=1, maxIters=2000), "uff"
    else:
        res, ff = [(0, 0.0)] * len(cids), "none"
    e = np.array([r[1] for r in res], np.float64)
    order = sorted(range(len(cids)), key=lambda i: (e[i] if math.isfinite(e[i]) else math.inf, i))
    return mh, [cids[i] for i in order], ff


_RDKIT_DONE = b"R"  # the child's marker on its pipe: the RDKit step is over (the time limit stops applying)


def structure_energy(smiles: str, geometry: str | None = None, xtb: Path | None = None,
                     limit: float | None = None) -> dict:
    """One structure's record: energy (kcal/mol, NaN on failure), status, force field, conformers tried and
    succeeded, seconds (RDKit and xtb, one core). `xtb` None: the conformers only (status "no-xtb").

    The work runs in a forked child (os.fork: pool workers are daemonic and may not start multiprocessing children).
    The child writes _RDKIT_DONE on a pipe when its RDKit step is over, then the record as JSON. If the marker (or a
    record) does not arrive within `limit` seconds of wall time (default RDKIT_LIMIT), the child is killed and the
    record is NaN with status "rdkit-timeout"; a child that exits without a record gives "crash". After the marker the
    parent waits without a limit: every xtb call has its own timeout. Linux (fork) only."""
    import select
    import signal
    geometry = geometry or GEOMETRY
    limit = RDKIT_LIMIT if limit is None else float(limit)
    t0 = time.time()
    base = {"smiles": smiles, "energy": float("nan"), "ff": None, "tried": 0, "ok": 0, "geometry": geometry}
    rfd, wfd = os.pipe()
    pid = os.fork()
    if pid == 0:  # the child: compute, write, and leave without running the parent's exit handlers
        code = 0
        try:
            os.close(rfd)
            with os.fdopen(wfd, "wb") as w:
                def done():
                    w.write(_RDKIT_DONE)
                    w.flush()
                try:
                    rec = _structure_energy(smiles, geometry, xtb, done)
                except Exception as e:  # noqa: BLE001  (one structure's failure is its NaN)
                    rec = {**base, "status": f"error:{type(e).__name__}", "seconds": time.time() - t0}
                w.write(json.dumps(rec).encode())
        except BaseException:  # noqa: BLE001
            code = 1
        finally:
            os._exit(code)
    os.close(wfd)
    buf, rdkit_over, eof = b"", False, False
    try:
        while True:
            if not rdkit_over:
                left = t0 + limit - time.time()
                if left <= 0 or not select.select([rfd], [], [], left)[0]:
                    return {**base, "status": "rdkit-timeout", "seconds": time.time() - t0}
            chunk = os.read(rfd, 1 << 16)
            if not chunk:
                eof = True
                break
            buf += chunk
            if buf.startswith(_RDKIT_DONE):
                rdkit_over = True
    finally:
        os.close(rfd)
        if not eof:  # a timeout, or the parent interrupted: the child must not outlive its structure
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        os.waitpid(pid, 0)
    body = buf[len(_RDKIT_DONE):] if buf.startswith(_RDKIT_DONE) else buf
    try:
        return json.loads(body.decode()) if body else {**base, "status": "crash", "seconds": time.time() - t0}
    except ValueError:
        return {**base, "status": "crash", "seconds": time.time() - t0}


def _structure_energy(smiles: str, geometry: str, xtb: Path | None, rdkit_done=None) -> dict:
    """structure_energy's work, in the calling process; `rdkit_done` is called when the RDKit step is over."""
    from rdkit import Chem
    t0 = time.time()
    rec = {"smiles": smiles, "energy": float("nan"), "status": "ok", "ff": None, "tried": 0, "ok": 0, "geometry": geometry}
    mol, status = structure(smiles)
    if mol is None:
        return {**rec, "status": status, "seconds": time.time() - t0}
    charge = Chem.GetFormalCharge(mol)
    uhf = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
    mh, order, ff = conformers(mol)
    if mh is None:
        return {**rec, "status": ff, "seconds": time.time() - t0}
    rec["ff"] = ff
    rec["seconds_rdkit"] = time.time() - t0
    if rdkit_done is not None:
        rdkit_done()
    if xtb is None:
        return {**rec, "status": "no-xtb", "seconds": time.time() - t0}
    keep = order[:KEEP_OPT if geometry == "opt" else KEEP_CONFORMERS]
    es, why = [], []
    for cid in keep:
        e, s = run_xtb(xtb, mh, cid, charge, uhf, geometry == "opt")
        es.append(e)
        why.append(s)
    ok = [e for e in es if math.isfinite(e)]
    rec.update(tried=len(keep), ok=len(ok), conformer_status=why, seconds=time.time() - t0)
    if ok:
        rec["energy"] = min(ok) * HARTREE_KCAL
    else:
        rec["status"] = "xtb"
    return rec


def _worker(args):
    smiles, geometry, xtb = args
    try:
        return structure_energy(smiles, geometry, Path(xtb) if xtb else None)
    except Exception as e:  # noqa: BLE001  (one structure's failure is its NaN, never the run's)
        return {"smiles": smiles, "energy": float("nan"), "status": f"error:{type(e).__name__}", "geometry": geometry}


def compute_iter(smiles_list, processes: int = 1, geometry: str | None = None):
    """structure_energy over many SMILES, `processes` spawn workers (one thread each), yielded as they complete (in
    any order with several workers), so a caller can keep every finished structure while a slow one runs."""
    geometry = geometry or GEOMETRY
    xtb = xtb_binary()
    jobs = [(s, geometry, str(xtb) if xtb else None) for s in smiles_list]
    if processes <= 1 or len(jobs) < 2:
        for j in jobs:
            yield _worker(j)
        return
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(processes, maxtasksperchild=200) as pool:
        yield from pool.imap_unordered(_worker, jobs, chunksize=1)


def compute(smiles_list, processes: int = 1, geometry: str | None = None, log=print) -> list[dict]:
    """compute_iter's records in the input order (one record per distinct SMILES, repeated for repeats)."""
    smiles_list = list(smiles_list)
    distinct = list(dict.fromkeys(smiles_list))
    by = {}
    for i, r in enumerate(compute_iter(distinct, processes, geometry), 1):
        by[r["smiles"]] = r
        if i % 200 == 0:
            log(f"stab: {i}/{len(distinct)} structures")
    return [dict(by[s]) for s in smiles_list]


# --- the group columns -----------------------------------------------------------------------------------------------

def group_columns(energy: np.ndarray, labels: list) -> np.ndarray:
    """COLUMNS for one molecule's scored candidates: `energy` (kcal/mol, NaN = none) and their formula labels (None =
    no group), aligned. Independent of the order of the candidates."""
    energy = np.asarray(energy, np.float64)
    n = len(energy)
    X = np.full((n, len(COLUMNS)), np.nan)
    labels = np.array([("" if lb is None else lb) for lb in labels], dtype=object)
    for lb in set(labels.tolist()):
        if lb == "":
            continue
        g = np.flatnonzero(labels == lb)
        if len(g) < 2:
            continue
        X[g, 4] = len(g)
        f = g[np.isfinite(energy[g])]
        if len(f) < 2:
            continue
        e = energy[f]
        lo = e.min()
        X[f, 0] = e - lo
        X[f, 1] = 1 + (e[None, :] < e[:, None]).sum(axis=1)
        sd = e.std()
        if sd > 0:
            X[f, 2] = (e - e.mean()) / sd
        srt = np.sort(e)
        best_other = np.where(e == srt[0], srt[1], srt[0])  # a tie at the minimum gives 0 to both
        X[f, 3] = e - best_other
    return X


# --- the scorer ------------------------------------------------------------------------------------------------------

def top_positions(ctx) -> int:
    v = (getattr(ctx, "extra", None) or {}).get(TOP_POSITIONS_KEY)
    return TOP_POSITIONS if v is None else int(v)


class StabScorer(Scorer):
    name = "stab"
    version = "1"
    columns = COLUMNS

    def __init__(self, cache: Path | None = None):
        self.cache_path = Path(cache) if cache else ENERGY_CACHE
        self.energy: dict[str, float] = {}
        self.label: dict[str, str | None] = {}
        self.loaded = False
        self.warned = False

    def prepare(self, ctx: Context) -> None:
        if self.loaded:
            return
        self.loaded = True
        if self.cache_path.is_file():
            for line in self.cache_path.read_text().splitlines():
                r = json.loads(line)
                if r.get("signature") == SIGNATURE and r.get("status") != "no-xtb":
                    self.energy[r["smiles"]] = float(r["energy"]) if r["energy"] is not None else float("nan")

    def ensure(self, smiles_list, processes: int = 1, log=print) -> None:
        """Energies of the SMILES not cached yet, computed and appended to the cache."""
        new = sorted({s for s in smiles_list if s not in self.energy})
        if not new:
            return
        if xtb_binary() is None:
            if not self.warned:
                log(f"stab: no xtb binary (${XTB_ENV} unset or not executable); every column is NaN")
                self.warned = True
            for s in new:
                self.energy[s] = float("nan")
            return
        t = time.time()
        recs = compute(new, processes, log=log)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a") as f:
            for r in recs:
                e = r.get("energy")
                self.energy[r["smiles"]] = float(e) if e is not None and math.isfinite(e) else float("nan")
                f.write(json.dumps({**r, "energy": e if e is not None and math.isfinite(e) else None, "signature": SIGNATURE}) + "\n")
        log(f"stab: {len(new)} structures in {time.time() - t:.0f} s")

    def labels(self, smiles_list) -> list:
        for s in smiles_list:
            if s not in self.label:
                self.label[s] = formula_label(s)
        return [self.label[s] for s in smiles_list]

    def chosen(self, m: MoleculeInput, positions: int = TOP_POSITIONS) -> list[int]:
        """Indices of the keys scored: the first `positions` whose formula label occurs twice or more among them."""
        top = list(range(min(int(positions), len(m.keys))))
        lab = self.labels([m.smiles[i] for i in top])
        count: dict = {}
        for c in lab:
            if c is not None:
                count[c] = count.get(c, 0) + 1
        return [i for i, c in zip(top, lab) if c is not None and count[c] >= 2]

    def score(self, molecules: list[MoleculeInput], ctx: Context) -> dict[str, np.ndarray]:
        g = top_positions(ctx)
        plan = [(m, self.chosen(m, g)) for m in molecules]
        self.ensure([m.smiles[i] for m, idx in plan for i in idx], ctx.processes, ctx.log)
        out = {}
        for m, idx in plan:
            X = np.full((len(m.keys), len(COLUMNS)), np.nan)
            if idx:
                e = np.array([self.energy.get(m.smiles[i], np.nan) for i in idx], np.float64)
                X[idx] = group_columns(e, [self.label[m.smiles[i]] for i in idx])
            out[m.molecule_id] = X
        return out


SCORER = StabScorer()
