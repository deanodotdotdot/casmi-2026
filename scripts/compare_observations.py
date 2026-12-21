"""What the sources rated yes / yes, flagged add as observations, relative to train.

Every record that passes the audit's filters (see count_new_molecules.py) is classified against train's spectra of
the same molecule: new molecule; molecule known but the adduct is new; adduct known but the instrument class is
new; instrument known but the collision energy is new; or a replicate of conditions train already has. For the
spectra of molecules train has, the best cosine (0.01 Da bins, top 50 peaks, square-root intensities) against up
to 30 train spectra of the same molecule and adduct says how different the new observation is.
Writes results/data_audit/observations.json and prints a table.

Run: uv run --with rdata --no-sync python -I scripts/compare_observations.py
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_raw as A  # noqa: E402
import count_new_molecules as C  # noqa: E402

A.SAMPLE_BYTES = 10**10
TRAIN = A.DATA / "competition" / "train.parquet"
MAX_COSINE_PER_SOURCE = 3000
MAX_TRAIN_REFS = 30


def instrument_class(text: str | None, source: str) -> str:
    """Coarse instrument class from a free-text instrument string, with the source name as a fallback hint."""
    s = (text or "").lower()
    hint = source.lower()
    if "tims" in s or s.strip() == "tof" or "tims_bench" in hint:
        return "timsTOF"
    if any(k in s for k in ("orbitrap", "qft", "itft", "exactive", "exploris", "hybrid ft", "fusion", "id-x", "iq-x", "q-ex")):
        return "Orbitrap"
    if any(k in s for k in ("qtof", "q-tof", "zenotof", "impact", "maxis", "6530", "6546", "esi-tof", "lc-esi-tof", "tof")):
        return "QTOF"
    if "qqq" in s or re.search(r"-qq\b|esi-qq", s) or s.endswith("-q"):
        return "QQQ"
    if "ion trap" in s or "ltq" in s or s.endswith("-it"):
        return "ion trap"
    if "ft-icr" in s or "fticr" in s:
        return "FT-ICR"
    if "alkaloids_qe" in hint or "hcd_natural" in hint:
        return "Orbitrap"
    if "tof_alkaloids" in hint:
        return "QTOF"
    return "unknown"


def energy_key(ev_list, units, ce, precursor_mz):
    """Energies bucketed to 5 eV as a tuple; NCE converted with train's rule; 'unknown' when absent."""
    if ev_list is not None:
        vals = [float(v) for v in ev_list]
    elif ce is None:
        return "unknown"
    else:
        v = abs(float(ce))
        if units == "NCE" and precursor_mz:
            v = v * precursor_mz / 500.0
        vals = [v]
    return tuple(sorted(int(round(v / 5.0)) * 5 for v in vals))


def binned(peaks: np.ndarray) -> dict:
    """Sparse unit vector of a spectrum: 0.01 Da bins of the 50 strongest peaks above 0.1% of the base, sqrt weights."""
    mz, it = peaks[:, 0], peaks[:, 1]
    keep = it >= 0.001 * it.max()
    mz, it = mz[keep], it[keep]
    if len(mz) > 50:
        top = np.argsort(-it)[:50]
        mz, it = mz[top], it[top]
    w = np.sqrt(it)
    vec = defaultdict(float)
    for m, x in zip(np.round(mz, 2), w):
        vec[m] += x
    norm = np.sqrt(sum(v * v for v in vec.values()))
    return {k: v / norm for k, v in vec.items()} if norm > 0 else {}


def cosine(a: dict, b: dict) -> float:
    """Cosine of two sparse unit vectors (exact bin match)."""
    if len(a) > len(b):
        a, b = b, a
    return float(sum(v * b.get(k, 0.0) for k, v in a.items()))


def train_index():
    """Per molecule: the adduct, instrument and energy combinations train has, plus row indices per (molecule, adduct)."""
    t = pq.read_table(TRAIN, columns=["inchikey14", "adduct", "instrument_type", "collision_energy_ev"]).to_pandas()
    adducts, insts, energies, rows = defaultdict(set), defaultdict(set), defaultdict(set), defaultdict(list)
    inst_cache = {}
    for i, (k, a, inst, ev) in enumerate(zip(t["inchikey14"].to_numpy(), t["adduct"].to_numpy(), t["instrument_type"].to_numpy(), t["collision_energy_ev"])):
        if inst not in inst_cache:
            inst_cache[inst] = instrument_class(inst if isinstance(inst, str) else None, "train")
        ic = inst_cache[inst]
        adducts[k].add(a)
        insts[(k, a)].add(ic)
        energies[(k, a, ic)].add(energy_key(ev, None, None, None) if ev is not None else "unknown")
        rows[(k, a)].append(i)
    return adducts, insts, energies, rows


def train_peaks(row_indices: list[int]) -> dict[int, np.ndarray]:
    """Peak arrays of the given train rows, read by row group."""
    pf = pq.ParquetFile(TRAIN)
    offsets = np.concatenate([[0], np.cumsum([pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])])
    rows = np.sort(np.unique(np.asarray(row_indices, dtype=np.int64)))
    out = {}
    for rg in np.unique(np.searchsorted(offsets, rows, side="right") - 1):
        local = rows[(rows >= offsets[rg]) & (rows < offsets[rg + 1])] - offsets[rg]
        part = pf.read_row_group(int(rg), columns=["ms2_mzs", "ms2_normalized_intensities"]).take(pa.array(local)).to_pandas()
        for li, m, it in zip(local, part["ms2_mzs"], part["ms2_normalized_intensities"]):
            if m is not None and len(m):
                out[int(li + offsets[rg])] = np.column_stack([np.asarray(m, float), np.asarray(it, float)])
    return out


def main() -> None:
    """Classify every admitted spectrum of the rated sources against train and summarise per source."""
    import rdata
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog("rdApp.*")
    adducts, insts, energies, rows = train_index()
    print(f"train indexed: {len(adducts):,} molecules", file=sys.stderr, flush=True)
    mol_cache: dict = {}
    per_source, pending = {}, []  # pending: (source, mol, adduct, category, peaks) for the cosine step
    rng = random.Random(0)
    for item in A.all_sources(rdata):
        name, records = item[0], item[1]
        table = next((t for t in (C.YES, C.FLAGGED) if any(name.startswith(s) or s in name for s in t)), None)
        if table is None:
            continue
        group = "yes" if table is C.YES else "flagged"
        extra = next(v for s, v in table.items() if name.startswith(s) or s in name)
        cat = Counter()
        cands = []
        for r in records:
            if extra is not None and not extra(r):
                continue
            pk = r.get("peaks")
            if pk is None or len(pk) < 2:
                continue
            adduct = A.norm_adduct(r.get("adduct"))
            if adduct is None and r.get("adduct"):
                continue
            key14, mass = None, None
            ik = r.get("inchikey")
            if isinstance(ik, str) and re.match(r"^[A-Z]{14}-", ik.strip()):
                key14 = ik.strip()[:14]
            smi = r.get("smiles")
            if isinstance(smi, str) and smi and smi not in ("N/A", "n/a"):
                if smi not in mol_cache:
                    mol = Chem.MolFromSmiles(smi)
                    if mol is not None:
                        mol = max(Chem.GetMolFrags(mol, asMols=True), key=lambda m: m.GetNumHeavyAtoms())
                    mol_cache[smi] = (Chem.MolToInchiKey(mol)[:14], ExactMolWt(mol), Chem.GetFormalCharge(mol)) if mol is not None else None
                c = mol_cache[smi]
                if c is not None:
                    key14 = key14 or c[0]
                    if c[2] == 0:
                        mass = c[1]
            if key14 is None:
                continue
            if mass is not None and adduct in A.ADDUCTS and r.get("precursor_mz"):
                pred = A.precursor_from_mass(mass, adduct)
                if abs(r["precursor_mz"] - pred) / pred * 1e6 > 20:
                    continue
            ic = instrument_class(r.get("instrument"), name)
            ek = energy_key(None, r.get("ce_units"), r.get("ce"), r.get("precursor_mz"))
            if key14 not in adducts:
                c_name = "new molecule"
            elif adduct not in adducts[key14]:
                c_name = "new adduct"
            elif ic not in insts[(key14, adduct)]:
                c_name = "new instrument class"
            elif ek not in energies[(key14, adduct, ic)]:
                c_name = "new energy"
            else:
                c_name = "replicate of known conditions"
            cat[c_name] += 1
            cat[f"adduct:{adduct}"] += 1
            cat[f"instrument:{ic}"] += 1
            if c_name != "new molecule":
                cands.append((name, key14, adduct, c_name, pk))
        per_source[name] = {"group": group, "counts": dict(cat)}
        if len(cands) > MAX_COSINE_PER_SOURCE:
            cands = rng.sample(cands, MAX_COSINE_PER_SOURCE)
        pending += cands
        print(f"{group:8s} {name:46s} kept {sum(v for k, v in cat.items() if ':' not in k):7,} | "
              + " | ".join(f"{k} {cat.get(k, 0):,}" for k in ("new molecule", "new adduct", "new instrument class", "new energy", "replicate of known conditions")),
              file=sys.stderr, flush=True)
    # cosine against train's spectra of the same molecule and adduct
    needed = {}
    for _, k, a, _, _ in pending:
        if (k, a) not in needed:
            idx = rows.get((k, a), [])
            needed[(k, a)] = idx if len(idx) <= MAX_TRAIN_REFS else rng.sample(idx, MAX_TRAIN_REFS)
    print(f"cosine step: {len(pending):,} spectra against {sum(len(v) for v in needed.values()):,} train rows", file=sys.stderr, flush=True)
    peaks = train_peaks([i for v in needed.values() for i in v])
    ref_vecs = {ka: [binned(peaks[i]) for i in idx if i in peaks] for ka, idx in needed.items()}
    best = defaultdict(lambda: defaultdict(list))
    for name, k, a, c_name, pk in pending:
        refs = ref_vecs.get((k, a))
        if not refs:
            continue
        v = binned(pk)
        best[name][c_name].append(max(cosine(v, rv) for rv in refs))
    for name, by_cat in best.items():
        summary = {}
        for c_name, vals in by_cat.items():
            arr = np.array(vals)
            summary[c_name] = {"n": int(len(arr)), "median_best_cosine": float(np.median(arr)), "share_ge_0.99": float((arr >= 0.99).mean()),
                               "share_ge_0.9": float((arr >= 0.9).mean()), "share_lt_0.5": float((arr < 0.5).mean())}
        per_source[name]["cosine_to_train"] = summary
    A.OUT.mkdir(parents=True, exist_ok=True)
    (A.OUT / "observations.json").write_text(json.dumps(per_source, indent=1) + "\n")
    # table
    print("| source | group | kept spectra | new molecule | new adduct | new instrument | new energy | replicate | replicates: median best cosine / share ≥ 0.99 | non-replicates: median best cosine |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    tot = Counter()
    for name, d in per_source.items():
        c = d["counts"]
        kept = sum(v for k, v in c.items() if ":" not in k)
        cs = d.get("cosine_to_train", {})
        rep = cs.get("replicate of known conditions", {})
        non = [x for k, v in cs.items() if k != "replicate of known conditions" for x in [v]]
        non_med = np.median([v["median_best_cosine"] for v in non]) if non else float("nan")
        print(f"| {name} | {d['group']} | {kept:,} | {c.get('new molecule', 0):,} | {c.get('new adduct', 0):,} | {c.get('new instrument class', 0):,} | "
              f"{c.get('new energy', 0):,} | {c.get('replicate of known conditions', 0):,} | "
              f"{rep.get('median_best_cosine', float('nan')):.2f} / {rep.get('share_ge_0.99', float('nan')):.0%} | {non_med:.2f} |")
        for k in ("new molecule", "new adduct", "new instrument class", "new energy", "replicate of known conditions"):
            tot[(d["group"], k)] += c.get(k, 0)
    print("\ntotals:", dict(tot))


if __name__ == "__main__":
    main()
