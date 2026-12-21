"""Exposure and visibility evidence: corpus overlap with pinned snapshots, structure availability in the pool snapshot,
acquisition twins in the cleaned reference library, nested reference subsets, source-provenance links, and the GNPS
multiplex chemistry groups.

Corpus membership is an observation about a snapshot (competition train, the cleaned library, MassSpecGym's labels and
split); it is not proof that any checkpoint trained on a molecule. No training receipt exists for the existing models,
so checkpoint exposure stays `exposure_unknown`.

Twins: a cleaned-library row is a twin of an acquisition when it is the same source record (its source_id equals the
acquisition's source record id: the cleaned library keeps train rows as train:<row> and each public source's own id),
when its 20-strongest-peak fingerprint (clean.peaks.fingerprint over clean.peaks.clean_peaks, the library's own
processing) equals the acquisition's, or when it is a near-identical copy of it (near_identical: re-exports that
re-round m/z, intensity or the precursor). Fingerprint matches between different molecules are kept and labelled.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from collections import defaultdict
from multiprocessing import get_context

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from clean.chem import normalize_many
from clean.peaks import clean_peaks, fingerprint
from pipeline.evaluation.views import process_query_peaks


def _h(*parts) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ corpora and keys
def cached_normalize(strings, processes: int, cache=None, fields=("molecule_key",)) -> dict:
    """{string: {field: value} or None} through clean.chem.normalize, read from / written to a parquet cache file when
    `cache` is given. The cache is keyed by its caller (input hashes and code digests), so a hit is the same computation."""
    strings = sorted(set(strings))
    if cache is not None and Path(cache).exists():
        d = pq.read_table(cache).to_pandas()
        got = {s: (None if pd.isna(r[fields[0]]) else {f: r[f] for f in fields}) for s, r in zip(d["s"], d.to_dict("records"))}
        if set(strings) <= got.keys():
            return {s: got[s] for s in strings}
    norm = normalize_many(strings, processes=processes)
    out = {s: ({f: x[f] for f in fields} if x else None) for s, x in norm.items()}
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        tab = pd.DataFrame({"s": strings, **{f: [out[s][f] if out.get(s) else None for s in strings] for f in fields}})
        pq.write_table(pa.Table.from_pandas(tab, preserve_index=False), cache)
    return out


def corpus_identities(train_path, combined_path, msg_labels, msg_split, processes: int, log=print, cache=None) -> dict:
    """Metric-key sets of the comparison corpora and the reference rows for the InChIKey resolver. Keys come from the
    cleaned table's SMILES->molecule_key map (clean.chem's key, the metric key) and clean.chem.normalize for every
    structure the map lacks, as the six-source audit computed them."""
    comb = pq.read_table(combined_path, columns=["normalized_smiles", "molecule_key", "inchikey", "inchikey14"]).to_pandas()
    smap = comb[["normalized_smiles", "molecule_key"]].drop_duplicates()
    if smap["normalized_smiles"].duplicated().any():
        raise ValueError("ambiguous SMILES -> molecule_key map in the cleaned library")
    known = dict(zip(smap["normalized_smiles"], smap["molecule_key"]))
    train = pq.read_table(train_path, columns=["normalized_smiles", "inchikey", "inchikey14"]).to_pandas().drop_duplicates()
    msg = pd.read_csv(msg_labels, sep="\t", usecols=["spec", "smiles"])
    split = pd.read_csv(msg_split, sep="\t")
    msg = msg.merge(split, left_on="spec", right_on="name", how="left", validate="1:1")
    if msg["split"].isna().any():
        raise ValueError("MassSpecGym spectra without a split")
    missing = (set(train["normalized_smiles"].dropna()) | set(msg["smiles"].dropna())) - known.keys()
    log(f"  normalizing {len(missing):,} corpus structures absent from the cleaned table's key map")
    norm = cached_normalize(missing, processes, cache)
    known.update({s: (x["molecule_key"] if x else None) for s, x in norm.items()})
    train["molecule_key"] = train["normalized_smiles"].map(known)
    msg["molecule_key"] = msg["smiles"].map(known)
    if train["molecule_key"].isna().any() or msg["molecule_key"].isna().any():
        raise ValueError("unresolved comparison identity")
    out = {"competition_train": set(train["molecule_key"]), "cleaned_reference": set(comb["molecule_key"]),
           "massspecgym_any_split": set(msg["molecule_key"]),
           **{f"massspecgym_{s}": set(g["molecule_key"]) for s, g in msg.groupby("split")},
           "competition_train_plain": set(train["inchikey14"].dropna()), "cleaned_reference_plain": set(comb["inchikey14"].dropna())}
    rows = list(zip(train["inchikey"], train["normalized_smiles"], train["molecule_key"])) + \
        list(zip(comb["inchikey"], comb["normalized_smiles"], comb["molecule_key"]))
    return {"sets": out, "resolver_rows": rows}


def corpus_flags(cases: pd.DataFrame, answers: pd.DataFrame, sets: dict) -> pd.DataFrame:
    """Per case: membership by any accepted metric key (primary, comparable to the audit) and by any accepted metric or
    plain key (alias-inclusive)."""
    keys = answers.groupby("case_id")["metric_key"].agg(set).to_dict()
    plain = answers.groupby("case_id")["plain_ik14"].agg(set).to_dict()
    train_any = sets["competition_train"] | sets["competition_train_plain"]  # built once, not per case
    ref_any = sets["cleaned_reference"] | sets["cleaned_reference_plain"]
    rows = []
    for c in cases["case_id"]:
        k = keys.get(c, set())
        kp = k | plain.get(c, set())
        r = {"case_id": c}
        for name in ("competition_train", "cleaned_reference", "massspecgym_any_split", "massspecgym_train", "massspecgym_val", "massspecgym_test"):
            r[f"in_{name}"] = bool(k & sets.get(name, set()))
        r["in_competition_train_alias_inclusive"] = bool(kp & train_any)
        r["in_cleaned_reference_alias_inclusive"] = bool(kp & ref_any)
        r["absent_train_reference_msg"] = not (r["in_competition_train"] or r["in_cleaned_reference"] or r["in_massspecgym_any_split"])
        r["checkpoint_exposure"] = "exposure_unknown"
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ structure availability
POOL_FLAGS = ["cid", "in_coconut", "in_library", "in_chebi", "in_norman", "in_pubchemlite", "in_taxonomy", "in_pathway", "pmid_count"]


def pool_availability(pool_path, keys: set) -> pd.DataFrame:
    """Aggregated pool flags per key (any row under that key)."""
    f = pq.ParquetFile(pool_path)
    value_set = pa.array(sorted(keys), pa.large_string())
    parts = []
    for g in range(f.metadata.num_row_groups):
        t = f.read_row_group(g, columns=["molecule_key", *POOL_FLAGS])
        mk = t.column("molecule_key")
        if not pa.types.is_large_string(mk.type):
            mk = mk.cast(pa.large_string())
        t = t.filter(pc.is_in(mk, value_set=value_set))
        if t.num_rows:
            parts.append(t.to_pandas())
    if not parts:
        return pd.DataFrame(columns=["key", "in_pubchem", "in_coconut", "in_library", "in_chebi", "in_norman", "pool_rows", "max_pmid_count"])
    d = pd.concat(parts)
    d["in_pubchem"] = d["cid"] > 0
    agg = d.groupby("molecule_key").agg(in_pubchem=("in_pubchem", "any"), in_coconut=("in_coconut", "any"), in_library=("in_library", "any"),
                                        in_chebi=("in_chebi", "any"), in_norman=("in_norman", "any"), in_pubchemlite=("in_pubchemlite", "any"),
                                        in_taxonomy=("in_taxonomy", "any"), pool_rows=("cid", "size"), max_pmid_count=("pmid_count", "max"))
    return agg.reset_index().rename(columns={"molecule_key": "key"})


def availability_strata(cases: pd.DataFrame, answers: pd.DataFrame, avail: pd.DataFrame) -> pd.DataFrame:
    by_key = avail.set_index("key").to_dict("index")
    keys = answers.groupby("case_id").apply(lambda g: set(g["metric_key"]) | set(g["plain_ik14"]), include_groups=False).to_dict()
    rows = []
    for c in cases["case_id"]:
        hits = [by_key[k] for k in sorted(keys.get(c, set())) if k in by_key]
        any_ = lambda f: any(bool(h[f]) for h in hits)  # noqa: E731
        indep = any_("in_pubchem") or any_("in_coconut") or any_("in_chebi") or any_("in_norman")
        stratum = ("independently_available" if indep else "library_only" if any_("in_library") else "unresolved")
        rows.append({"case_id": c, "structure_availability": stratum,
                     "pubchem_only": bool(any_("in_pubchem") and not any_("in_coconut")), "in_pubchem": any_("in_pubchem"),
                     "in_coconut": any_("in_coconut"), "in_library_pool_flag": any_("in_library"), "in_chebi": any_("in_chebi"),
                     "max_pmid_count": max([int(h["max_pmid_count"]) for h in hits], default=None)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ twins
def _fp_of(args):
    mz, it, pm = args
    res = clean_peaks(mz, it, pm)
    if res is None:
        return None
    return fingerprint(res[0], res[1])


def acquisition_fingerprints(peaks: dict, precursors: dict, processes: int) -> dict:
    """{acquisition id: library-style fingerprint} computed with the library's own peak processing (label-free)."""
    ids = sorted(peaks)
    args = [(peaks[i][0], peaks[i][1], precursors.get(i)) for i in ids]
    with get_context("spawn").Pool(processes) as pool:
        fps = pool.map(_fp_of, args, chunksize=500)
    return {i: f for i, f in zip(ids, fps) if f}


def _fp_batch(table: pa.Table) -> list:
    mzs = table.column("ms2_mzs").to_pylist()
    its = table.column("ms2_normalized_intensities").to_pylist()
    return [fingerprint(np.asarray(m, float), np.asarray(i, float)) if m else None for m, i in zip(mzs, its)]


def library_index(combined_path, wanted_fps: set, wanted_ids: set, log=print, wanted_rows: set = frozenset()) -> pd.DataFrame:
    """Cleaned-library rows whose fingerprint, source_id or row ordinal is wanted: row ordinal, source_id, ingest_lib,
    molecule_key, fingerprint. The whole library is fingerprinted once in batches."""
    f = pq.ParquetFile(combined_path)
    out, start = [], 0
    for b in f.iter_batches(batch_size=50_000, columns=["source_id", "ingest_lib", "molecule_key", "ms2_mzs", "ms2_normalized_intensities"]):
        t = pa.Table.from_batches([b])
        fps = _fp_batch(t)
        sid = t.column("source_id").to_pylist()
        for i, (fp, s) in enumerate(zip(fps, sid)):
            if fp in wanted_fps or s in wanted_ids or (start + i) in wanted_rows:
                out.append((start + i, s, t.column("ingest_lib")[i].as_py(), t.column("molecule_key")[i].as_py(), fp))
        start += t.num_rows
    log(f"  fingerprinted {start:,} cleaned-library rows; {len(out):,} candidate twin rows")
    return pd.DataFrame(out, columns=["library_row", "library_source_id", "library_ingest_lib", "library_molecule_key", "library_fingerprint"])


def twins(acq: pd.DataFrame, fps: dict, lib: pd.DataFrame, case_keys: dict, near: pd.DataFrame | None = None) -> pd.DataFrame:
    """(acquisition, library row) twin links with their kind and whether the row carries the case's identity. Kinds, in
    precedence: same_source_record (source evidence), peak_fingerprint_copy (identical 20-peak fingerprint),
    near_identical_peaks (the tolerance test: an export copy or a genuine near-identical acquisition; both are kept out
    of the references of reference conditions, which only makes those conditions stricter)."""
    by_sid = lib.groupby("library_source_id")["library_row"].apply(list).to_dict()
    by_fp = lib.groupby("library_fingerprint")["library_row"].apply(list).to_dict()
    by_near = near.groupby("acquisition_id")["library_row"].apply(list).to_dict() if near is not None and len(near) else {}
    info = lib.set_index("library_row")
    rows = []
    for r in acq.itertuples(index=False):
        links = {}
        for row in by_sid.get(r.source_record_id, []):
            links[row] = "same_source_record"
        fp = fps.get(r.acquisition_id)
        for row in by_fp.get(fp, []) if fp else []:
            links.setdefault(row, "peak_fingerprint_copy")
        for row in by_near.get(r.acquisition_id, []):
            links.setdefault(row, "near_identical_peaks")
        for row, kind in sorted(links.items()):
            mk = info.at[row, "library_molecule_key"] if row in info.index else None
            rows.append({"acquisition_id": r.acquisition_id, "case_id": r.case_id, "library_row": int(row),
                         "library_source_id": info.at[row, "library_source_id"] if row in info.index else None,
                         "library_ingest_lib": info.at[row, "library_ingest_lib"] if row in info.index else None,
                         "library_molecule_key_is_case_identity": bool(mk in case_keys.get(r.case_id, set())), "link": kind})
    return pd.DataFrame(rows, columns=["acquisition_id", "case_id", "library_row", "library_source_id", "library_ingest_lib",
                                       "library_molecule_key_is_case_identity", "link"])


def _below(mz, it, limit: float):
    """Peaks at or below `limit`, renormalized to their own maximum (so a base peak beyond the limit in one copy and not
    the other cannot rescale every intensity)."""
    keep = mz <= limit
    mz, it = mz[keep], it[keep]
    return (mz, it / it.max()) if len(mz) else (mz, it)


def _strong(it, strong: float, fallback: float, min_n: int):
    """The peaks a copy test compares: those at >= `strong` relative intensity, or at >= `fallback` when fewer than
    `min_n` reach `strong` (a precursor-dominated spectrum is not compared on its base peak alone)."""
    s = it >= strong
    return s if s.sum() >= min_n else it >= fallback


def matched_fraction(xmz, xit, ymz, yit, mz_tol: float, it_tol: float, sel) -> float | None:
    """The share of x's selected peaks with a peak of y within mz_tol whose intensity is within it_tol (the three
    nearest y peaks are tried). None when nothing is selected."""
    if not sel.any() or len(ymz) == 0:
        return None
    xm, xi = xmz[sel], xit[sel]
    j = np.searchsorted(ymz, xm)
    ok = np.zeros(len(xm), bool)
    for k in (j - 2, j - 1, j, j + 1):
        kk = np.clip(k, 0, len(ymz) - 1)
        ok |= (k >= 0) & (k < len(ymz)) & (np.abs(ymz[kk] - xm) <= mz_tol) & (np.abs(yit[kk] - xi) <= it_tol)
    return float(ok.mean())


def greedy_cosine(xmz, xit, ymz, yit, mz_tol: float) -> tuple[float, int]:
    """Cosine over peak pairs within mz_tol chosen greedily by intensity product (each peak used once), and the number
    of pairs."""
    if len(xmz) == 0 or len(ymz) == 0:
        return 0.0, 0
    lo = np.searchsorted(ymz, xmz - mz_tol)
    hi = np.searchsorted(ymz, xmz + mz_tol, side="right")
    n = hi - lo
    if not n.any():
        return 0.0, 0
    i = np.repeat(np.arange(len(xmz)), n)
    j = np.concatenate([np.arange(a, b) for a, b in zip(lo[n > 0], hi[n > 0])])
    prod = xit[i] * yit[j]
    order = np.argsort(-prod, kind="stable")
    used_x, used_y, num, pairs = set(), set(), 0.0, 0
    for k in order:
        a, b = int(i[k]), int(j[k])
        if a in used_x or b in used_y:
            continue
        used_x.add(a); used_y.add(b); num += float(prod[k]); pairs += 1
    den = float(np.sqrt((xit ** 2).sum() * (yit ** 2).sum()))
    return (num / den if den else 0.0), pairs


def near_identical(a, b, rule: dict) -> bool:
    """A copy of one acquisition under the tolerances of `rule` (definitions/common.json twin_rule): precursors within
    precursor_da; peaks compared below the lower precursor + boundary_above_precursor_da (the region where a copy's
    re-rounded precursor moves the organiser cut is ignored) and renormalized; then either peak-for-peak agreement (at
    least min_fraction of each spectrum's compared peaks matched in m/z and intensity, both ways) or a greedy cosine of
    at least cosine.min over at least cosine.min_pairs pairs with cosine.min_matched_fraction of each spectrum's
    compared peaks matched in m/z."""
    (apm, amz, ait), (bpm, bmz, bit) = a, b
    if apm is None or bpm is None or abs(apm - bpm) > rule["precursor_da"]:
        return False
    lim = min(apm, bpm) + rule["boundary_above_precursor_da"]
    amz, ait = _below(np.asarray(amz, float), np.asarray(ait, float), lim)
    bmz, bit = _below(np.asarray(bmz, float), np.asarray(bit, float), lim)
    if len(amz) == 0 or len(bmz) == 0:
        return False
    sa = _strong(ait, rule["strong"], rule["fallback_strong"], rule["min_compared_peaks"])
    sb = _strong(bit, rule["strong"], rule["fallback_strong"], rule["min_compared_peaks"])
    fa = matched_fraction(amz, ait, bmz, bit, rule["mz_da"], rule["intensity"], sa)
    fb = matched_fraction(bmz, bit, amz, ait, rule["mz_da"], rule["intensity"], sb)
    if fa is not None and fb is not None and min(fa, fb) >= rule["min_fraction"]:
        return True
    c = rule["cosine"]
    ma = matched_fraction(amz, ait, bmz, bit, c["mz_da"], 1.0, sa)
    mb = matched_fraction(bmz, bit, amz, ait, c["mz_da"], 1.0, sb)
    if ma is None or mb is None or min(ma, mb) < c["min_matched_fraction"]:
        return False
    cs, n = greedy_cosine(amz, ait, bmz, bit, c["mz_da"])
    return cs >= c["min"] and n >= c["min_pairs"]


def _near_case(args):
    acq, refs, rule = args
    out = set()
    for aid, a in acq:
        for row, b in refs:
            if (aid, row) not in out and near_identical(a, b, rule):
                out.add((aid, row))
    return sorted(out)


def library_spectra(combined_path, rows: set) -> dict:
    """{library row: (precursor, m/z array, intensity array)} for the requested rows."""
    f = pq.ParquetFile(combined_path)
    out, start = {}, 0
    for b in f.iter_batches(batch_size=100_000, columns=["precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]):
        n = b.num_rows
        want = [i for i in range(n) if start + i in rows]
        if want:
            t = pa.Table.from_batches([b]).take(pa.array(want))
            pm = t.column("precursor_mz").to_pylist()
            mz = t.column("ms2_mzs").to_pylist()
            it = t.column("ms2_normalized_intensities").to_pylist()
            for i, w in enumerate(want):
                out[start + w] = (pm[i], np.asarray(mz[i] or [], float), np.asarray(it[i] or [], float))
        start += n
    return out


def near_twins(attached: pd.DataFrame, peaks: dict, refs: pd.DataFrame, combined_path, rule: dict, processes: int, log=print) -> pd.DataFrame:
    """(acquisition, library row) pairs that are near-identical copies, between each case's attached acquisitions (in
    the library's processing, clean.peaks.clean_peaks, and under the organiser's query rule) and its target-reference rows."""
    lib = library_spectra(combined_path, set(refs["library_row"]))
    by_case = refs.groupby("case_id")["library_row"].apply(list).to_dict()
    tasks = []
    for case_id, g in attached.groupby("case_id", sort=True):
        rows = by_case.get(case_id)
        if not rows:
            continue
        acq = []
        for r in g.itertuples(index=False):
            mz, it = peaks.get(r.acquisition_id, (None, None))
            if mz is None or len(mz) == 0 or r.precursor_mz is None or pd.isna(r.precursor_mz):
                continue
            pm = float(r.precursor_mz)
            # the query in the library's processing, and under the organiser's rule alone (the library row may come from
            # an export that kept peaks clean_peaks drops from this one): a copy under either is a twin
            for res in (clean_peaks(mz, it, pm), process_query_peaks(mz, it, pm)):
                if res is not None and len(res[0]):
                    acq.append((r.acquisition_id, (pm, np.asarray(res[0], float), np.asarray(res[1], float))))
        if acq:
            tasks.append((acq, [(row, lib[row]) for row in rows if row in lib], rule))
    with get_context("spawn").Pool(processes) as pool:
        found = [x for part in pool.map(_near_case, tasks, chunksize=8) for x in part]
    log(f"  near-identical twins: {len(found):,} (acquisition, library row) pairs over {len(tasks):,} cases")
    return pd.DataFrame(found, columns=["acquisition_id", "library_row"])


def target_references(combined_path, case_keys: dict) -> pd.DataFrame:
    """Cleaned-library rows of each case's accepted metric keys: (case_id, library_row, library_source_id, ingest_lib)."""
    key_to_cases = defaultdict(set)
    for c, ks in case_keys.items():
        for k in ks:
            key_to_cases[k].add(c)
    t = pq.read_table(combined_path, columns=["molecule_key", "source_id", "ingest_lib"])
    mk = t.column("molecule_key").to_numpy(zero_copy_only=False)
    mask = pc.is_in(t.column("molecule_key"), value_set=pa.array(sorted(key_to_cases))).to_numpy(zero_copy_only=False)
    idx = np.flatnonzero(mask)
    sid = t.column("source_id").take(pa.array(idx)).to_pylist()
    lib = t.column("ingest_lib").take(pa.array(idx)).to_pylist()
    rows = []
    for i, s, l in zip(idx, sid, lib):
        for c in sorted(key_to_cases[mk[i]]):
            rows.append((c, int(i), s, l))
    return pd.DataFrame(rows, columns=["case_id", "library_row", "library_source_id", "library_ingest_lib"])


def reference_subsets(refs: pd.DataFrame, excluded_rows: dict, seed: str, limits) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-case counts, nested subset rows): target references after removing the case's twin rows, permuted by
    sha256(seed|case|source id); the first 1, 3 and 10 form nested subsets."""
    counts, keep = [], []
    for c, g in refs.groupby("case_id", sort=True):
        ex = excluded_rows.get(c, set())
        surv = g[~g["library_row"].isin(ex)]
        order = sorted(surv.itertuples(index=False), key=lambda r: _h(seed, c, r.library_source_id, r.library_row))
        for rank, r in enumerate(order[: max(limits)]):
            keep.append({"case_id": c, "library_row": r.library_row, "library_source_id": r.library_source_id,
                         "library_ingest_lib": r.library_ingest_lib, "rank": rank, **{f"in_reference_limit_{k}": rank < k for k in limits}})
        counts.append({"case_id": c, "n_target_references": int(len(g)), "n_target_reference_twins_removed": int(len(g) - len(surv)),
                       "n_target_references_surviving": int(len(surv))})
    return pd.DataFrame(counts), pd.DataFrame(keep)


# ------------------------------------------------------------------------------------------------ GNPS multiplex
_NAME = re.compile(r"known isomers:\s*(\d+)\s*;\s*isobaric peaks:\s*(\d+)", re.I)


def multiplex_structures(paths, processes: int, log=print, cache=None) -> pd.DataFrame:
    """Distinct multiplex structures with their metric keys and the source's ambiguity counts."""
    rows = []
    for p in paths:  # header lines only: NAME and SMILES of each BEGIN IONS block (peak lines are skipped unparsed)
        name = smiles = None
        with open(p, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("BEGIN IONS"):
                    name = smiles = None
                elif line.startswith("NAME="):
                    name = line[5:].strip()
                elif line.startswith("SMILES="):
                    smiles = line[7:].strip() or None
                elif line.startswith("END IONS"):
                    m = _NAME.search(name or "")
                    rows.append((smiles, int(m.group(1)) if m else None, int(m.group(2)) if m else None, p.name))
    d = pd.DataFrame(rows, columns=["smiles", "known_isomers", "isobaric_peaks", "partition"])
    log(f"  multiplex: {len(d):,} entries, {d['smiles'].nunique():,} distinct SMILES")
    norm = cached_normalize(set(d["smiles"].dropna()), processes, cache, fields=("molecule_key", "normalized_smiles"))
    d["metric_key"] = d["smiles"].map(lambda s: norm[s]["molecule_key"] if norm.get(s) else None)
    d["normalized_smiles"] = d["smiles"].map(lambda s: norm[s]["normalized_smiles"] if norm.get(s) else None)
    return d


def _morgan(smiles):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return DataStructs.BitVectToText(gen.GetFingerprint(mol))


_REF = None


def _init_ref(texts):
    global _REF
    from rdkit import DataStructs
    _REF = [DataStructs.CreateFromBitString(t) for t in texts]


def _nearest(text):
    from rdkit import DataStructs
    q = DataStructs.CreateFromBitString(text)
    sims = DataStructs.BulkTanimotoSimilarity(q, _REF)
    i = int(np.argmax(sims))
    return float(sims[i]), i


def multiplex_groups(cases: pd.DataFrame, answers: pd.DataFrame, mp: pd.DataFrame, threshold: float, processes: int) -> pd.DataFrame:
    """Per GNPS case: confirmed multiplex product (exact metric key), multiplex-related (nearest Tanimoto >= threshold),
    or other/unresolved provenance; with the source's ambiguity counts and the nearest similarity."""
    keyset = mp.dropna(subset=["metric_key"]).groupby("metric_key").agg(
        entries=("smiles", "size"), max_known_isomers=("known_isomers", "max"), max_isobaric_peaks=("isobaric_peaks", "max"))
    ref_smiles = sorted(set(mp["normalized_smiles"].dropna()))
    with get_context("spawn").Pool(processes) as pool:
        ref_fp = pool.map(_morgan, ref_smiles, chunksize=500)
    ref = [(s, f) for s, f in zip(ref_smiles, ref_fp) if f]
    case_smiles = dict(zip(cases["case_id"], cases["primary_answer_smiles"]))
    keys = answers.groupby("case_id")["metric_key"].agg(set).to_dict()
    qs = sorted(case_smiles)
    q_fp = [_morgan(case_smiles[c]) for c in qs]
    with get_context("spawn").Pool(processes, initializer=_init_ref, initargs=([f for _, f in ref],)) as pool:
        near = pool.map(_nearest, [f for f in q_fp if f], chunksize=20)
    it = iter(near)
    rows = []
    for c, f in zip(qs, q_fp):
        sim, idx = next(it) if f else (None, None)
        hit = [k for k in sorted(keys.get(c, set())) if k in keyset.index]
        if hit:
            g, info = "confirmed_multiplex_product", keyset.loc[hit[0]]
        elif sim is not None and sim >= threshold:
            g, info = "multiplex_related_structure", None
        else:
            g, info = "other_or_unresolved_provenance", None
        rows.append({"case_id": c, "gnps_chemistry_group": g, "nearest_multiplex_tanimoto": sim,
                     "multiplex_entries": int(info["entries"]) if info is not None else 0,
                     "multiplex_max_known_isomers": float(info["max_known_isomers"]) if info is not None else None,
                     "multiplex_max_isobaric_peaks": float(info["max_isobaric_peaks"]) if info is not None else None})
    return pd.DataFrame(rows)
