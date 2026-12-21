"""CPU-only formula audit. Run with python -I; outputs remain beside this script.

Reads only dev04 identities, with predicates pushed into every per-query read.
Indexed mass search equals enumeration followed by formula_keys.npy restriction;
check_enumeration verifies this independently with the shipped enumerator.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
from clean.adducts import ADDUCTS, norm_adduct
from pipeline.formula import rules
from pipeline.formula import stage as FS
from pipeline.formula_rank import score as FR
from pipeline.formula_rank import spectra as SP
from pipeline.formula_rank.stage import ppm_penalty, member
from pipeline.formula_to_isomer import stage as CUT
from pipeline.formula_to_isomer.structures import neutral_form
from pipeline.paths import INPUTS
from pipeline.subformula_ranker import tokenizer as TK

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
FOLDS = ["0", "1", "2", "3", "4"]
READS = []
CONFIG = dict(ppm=15.0, timstof_ppm_offset=1.45, mode="window5_prior_ppm", chance_window=5.0,
              density_prior=0.12, top=100, top_high_mw=250, high_mw_threshold=500.0, min_share=1.4e-5)


def log(s):
    print(time.strftime("[%H:%M:%S]"), s, flush=True)


def read(path, *, columns=None, filters=None):
    p = Path(path)
    s = str(p).lower()
    if "casmi" in s or "sealed_1_3" in s or "external_check" in s:
        raise PermissionError(p)
    if not filters:
        raise ValueError(f"per-query read needs a dev-only predicate: {p}")
    t = pq.read_table(p, columns=columns, filters=filters)
    READS.append(dict(path=str(p), filters=filters, rows=len(t)))
    return t.to_pandas()


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key_formula(k):
    return "".join(e + (str(int(n)) if n != 1 else "") for e, n in zip(rules.ELEMENTS, rules.unpack_keys([k])[0]) if n)


def load_metadata():
    mols = read(INPUTS / "dev04_cube/molecules.parquet",
                filters=[("is_dev04", "==", True), ("fold", "in", FOLDS)])
    assert set(mols.dataset) == set(DATASETS) and mols.is_dev04.all() and mols.fold.isin(FOLDS).all()
    ix = json.loads((INPUTS / "evaluation/index.json").read_text())
    rows = []
    spectra = {}
    for ds in DATASETS:
        ids = sorted(mols.loc[mols.dataset == ds, "molecule_id"].astype(str))
        answers = read(ix["datasets"][ds]["answers"], filters=[("case_id", "in", ids)])
        population = read(ix["datasets"][ds]["population"], filters=[("case_id", "in", ids)])
        answers = answers.groupby("case_id", sort=False)
        population = population.set_index("case_id")
        sp = read(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra/spectra/spectra.parquet",
                  filters=[("molecule_id", "in", ids)])
        spectra.update({(ds, str(mid)): g.to_dict("records") for mid, g in sp.groupby("molecule_id", sort=False)})
        for r in mols.loc[mols.dataset == ds].to_dict("records"):
            mid = str(r["molecule_id"])
            a = answers.get_group(mid)
            keys, fks = [], []
            for ar in a.to_dict("records"):
                keys.append(str(ar["metric_key"]))
                nf = neutral_form(ar["answer_smiles"])
                if nf.drop is None:
                    fks.append(int(nf.formula_key))
            pr = population.loc[mid]
            r.update(truth_keys=sorted(set(keys)), truth_formula_keys=sorted(set(fks)),
                     primary_key=str(pr["primary_metric_key"]), primary_smiles=str(pr["primary_answer_smiles"]))
            rows.append(r)
    return pd.DataFrame(rows), spectra


def windows(specs):
    pairs, raw = [], []
    for r in specs:
        a = norm_adduct(r["adduct"])
        mz = r["precursor_mz"]
        if a not in ADDUCTS or mz is None or not np.isfinite(mz) or mz <= 0:
            continue
        calibrated = float(mz)
        if "timstof" in str(r.get("instrument_type", "")).lower():
            calibrated /= 1.0 + CONFIG["timstof_ppm_offset"] * 1e-6
        dec = FS.decimals_of(float(mz))
        if FS.in_range(calibrated, a, ppm=15., precision=dec is not None, decimals=dec):
            pairs.append((a, calibrated))
            raw.append(float(mz))
    return FS.windows_of(pairs, ppm=15., raw_mzs=raw)


def load_index():
    idir = INPUTS / "formula_to_isomer/index"
    k = np.load(idir / "formula_keys.npy", allow_pickle=False)
    starts = np.load(idir / "formula_starts.npy", allow_pickle=False)
    c = rules.unpack_keys(k)
    m = rules.mass_of(c)
    valid = rules.valid(c)
    order = np.argsort(m, kind="stable")
    return k, c, m, np.diff(starts), valid, order


_INDEX = None
_SORTED_MASS = None
_SHARED_FEATURES = None


def load_query_data(dataset, molecule_id):
    global _SHARED_FEATURES
    d=dict(np.load(ART/dataset/(molecule_id+".npz"),allow_pickle=False))
    overlay=ART/"shared_adduct_features.npz"
    if overlay.exists():
        if _SHARED_FEATURES is None:
            _SHARED_FEATURES=np.load(overlay,allow_pickle=False)
        key=dataset+"__"+molecule_id
        if key in _SHARED_FEATURES.files:
            x=_SHARED_FEATURES[key]
            assert x.shape==(len(d["fk"]),2) and np.array_equal(x[:,0].view(np.uint64),d["fk"])
            d["features"]=d["features"].copy()
            d["features"][:,1]=x[:,1]
    return d


def init_worker():
    global _INDEX, _SORTED_MASS
    _INDEX = load_index()
    _SORTED_MASS = _INDEX[2][_INDEX[5]]


def candidates(w):
    k, c, m, entries, valid, order = _INDEX
    sm = _SORTED_MASS
    parts = [order[np.searchsorted(sm, lo, side="left"):np.searchsorted(sm, hi, side="left")]
             for lo, hi in zip(w.starts, w.ends)]
    ii = np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.int64)
    return ii[valid[ii]]


def score_formulas(counts, masses, w, specs):
    target = SP.Targets(SP.spectra_of_specs([(r["ms2_mzs"], r["ms2_normalized_intensities"],
                                            r["precursor_mz"], norm_adduct(r["adduct"])) for r in specs]))
    scores = FR.formula_scores(counts.astype(np.int64), target, window=5., prior=.12)
    pp, _, _ = FS.evidence(masses, w)
    penalty = ppm_penalty(pp, free=3., slope=.03, cap=.50)
    scores[:, 1] -= penalty
    scores[:, 2] -= penalty
    return scores


def m2_features(fk, specs):
    tic, support, labels = [], [], []
    formula = key_formula(fk)
    mass = float(rules.mass_of(rules.unpack_keys([fk]))[0])
    for r in specs:
        a = norm_adduct(r["adduct"])
        if a not in TK.ADDUCT_LIST:
            continue
        mz = np.asarray(r["ms2_mzs"], float)
        it = np.asarray(r["ms2_normalized_intensities"], float)
        keep = (mz <= float(r["precursor_mz"]) - SP.BELOW_PRECURSOR)
        tok = TK.tokenize_spectrum(mz[keep], it[keep], float(r["precursor_mz"]), formula, a)
        pit = tok["peak_rel_inten"]
        frac = float(np.dot(pit, tok["assigned_flag"]) / pit.sum()) if pit.sum() else 0.
        tic.append(frac)
        labels.append(a)
        raw_mz = float(r["precursor_mz"])
        q = raw_mz / (1 + 1.45e-6) if "timstof" in str(r.get("instrument_type", "")).lower() else raw_mz
        n = FS.neutral_mass(q, a)
        support.append(float(abs(mass - n) <= FS.half_width(q, a, 15., decimals=FS.decimals_of(raw_mz))))
    if not tic:
        return 0., 0., 0.
    by = [float(np.mean([x for x, a in zip(tic, labels) if a == lab])) for lab in sorted(set(labels))]
    multiview = len(by) > 1
    return float(np.mean(tic)), (float(np.mean(support)) + .5 * (float(np.min(by)) + float(np.mean(by)))) if multiview else 0., float(np.mean(support))


def score_query(task):
    meta, specs, feature_cap = task
    t0 = time.perf_counter()
    k, counts, masses, entries, valid, order = _INDEX
    w = windows(specs)
    ii = candidates(w)
    scores = score_formulas(counts[ii], masses[ii], w, specs)
    llr = scores[:, 2]
    oo = np.lexsort((k[ii], np.where(np.isfinite(llr), -llr, np.inf)))
    ii, scores = ii[oo], scores[oo]
    fk, llr, en = k[ii], scores[:, 2], entries[ii]
    finite = np.isfinite(llr)
    cut = np.zeros(len(fk), bool)
    if finite.any():
        cap = 250 if masses[ii[np.flatnonzero(finite)[0]]] >= 500 else 100
        cut[finite] = CUT.cut(np.zeros(int(finite.sum()), np.int64), en[finite], llr[finite], cap,
                              rule="share", min_share=1.4e-5)["taken"]
    ftrue = set(meta["truth_formula_keys"])
    hit = np.array([int(f) in ftrue for f in fk]) & finite
    true_pos = np.flatnonzero(hit)
    rank = int(true_pos[0] + 1) if len(true_pos) else None
    true_llr = float(llr[true_pos[0]]) if len(true_pos) else None
    top_llr = float(llr[0]) if len(llr) and finite[0] else None
    ftr = np.asarray(sorted(ftrue), np.uint64)
    fmass = rules.mass_of(rules.unpack_keys(ftr)) if len(ftr) else np.array([])
    in_win = any(lo <= mass < hi for mass in fmass for lo, hi in zip(w.starts, w.ends))
    indb = bool(member(k, ftr).any())
    survive = bool((hit & cut).any())
    # Feature support is label-independent: first N scored formulas, never append truth.
    feat = np.zeros((len(fk), 3), np.float32)
    measured = finite & (np.arange(len(fk)) < feature_cap)
    for j in np.flatnonzero(measured):
        feat[j] = m2_features(int(fk[j]), specs)
    label_valid = sum(norm_adduct(r["adduct"]) in ADDUCTS for r in specs)
    inferred_top, inferred_truth, n_inf = 0, 0, 0
    for r in specs:
        a = norm_adduct(r["adduct"])
        if a not in TK.ADDUCT_LIST:
            continue
        n_inf += 1
        pol = "pos" if a.endswith("+") else "neg"
        if len(fk) and finite[0]:
            inferred_top += TK.infer_adduct_from_precursor(r["precursor_mz"], key_formula(int(fk[0])), polarity=pol) == a
        inferred_truth += any(TK.infer_adduct_from_precursor(r["precursor_mz"], key_formula(f), polarity=pol) == a for f in ftrue)
    labels = sorted(set(norm_adduct(r["adduct"]) for r in specs) - {None})
    meta.update(rank=rank, true_llr=true_llr, top1_llr=top_llr,
                llr_error=true_llr-top_llr if true_llr is not None and top_llr is not None else None,
                survive=survive, in_window=in_win, in_db_formula=indb, n_scored=int(finite.sum()),
                dropped_before_generation=not survive, survives_rank2plus=survive and rank != 1,
                failure_reason="survives" if survive else "outside_window" if not in_win else "no_db_formula" if not indb else "unscored" if rank is None else "share_or_cap_cut",
                n_views=len(specs), adducts=labels, multi_adduct=len(labels)>1,
                dual_polarity=any(a.endswith("+") for a in labels) and any(a.endswith("-") for a in labels),
                n_label_valid=label_valid, n_adduct_inferred=n_inf, n_top1_adduct_agree=inferred_top,
                n_truth_adduct_agree=inferred_truth, feature_formulas=int(measured.sum()),
                truth_feature_measured=bool((hit & measured).any()), seconds=time.perf_counter()-t0,
                windows=list(zip(w.starts.tolist(), w.ends.tolist())))
    out = ART / meta["dataset"] / (meta["molecule_id"]+".npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, fk=fk, llr=llr, n_entries=en, cut=cut, truth=hit,
                        features=feat, measured=measured)
    return meta


def check_enumeration(meta, spectra, n=8):
    """Independent exact enumeration and scoring parity over stratified real queries."""
    from pipeline.formula.decompose import enumerate_window_masses, limits_for
    rows = []
    selected = meta.sort_values("neutral_mass").iloc[np.linspace(0, len(meta)-1, n).astype(int)]
    for r in selected.to_dict("records"):
        specs = spectra[(r["dataset"], r["molecule_id"])]
        w = windows(specs)
        if r["neutral_mass"] > 700:
            continue  # full enumeration has billions of unindexed formulas; no truncation of audit candidates
        pieces = [enumerate_window_masses(lo, hi, limits_for(FS.ELEMENT_SET))[0] for lo, hi in zip(w.starts, w.ends)]
        c = np.concatenate(pieces) if pieces else np.zeros((0, 10), np.int64)
        keys = rules.pack_keys(c)
        expected = np.sort(np.unique(keys[member(_INDEX[0], keys)]))
        actual = np.sort(_INDEX[0][candidates(w)])
        assert np.array_equal(expected, actual), (r["molecule_id"], len(expected), len(actual))
        rows.append(dict(dataset=r["dataset"], molecule_id=r["molecule_id"], mass=r["neutral_mass"],
                         enumerated=len(keys), indexed=len(actual), parity=True))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4, choices=range(1,5))
    ap.add_argument("--feature-cap", type=int, default=30)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--check-enumeration", action="store_true")
    args = ap.parse_args()
    ART.mkdir(parents=True, exist_ok=True)
    meta, spectra = load_metadata()
    meta.to_json(ART / "metadata.json", orient="records", indent=1)
    if args.limit:
        meta = meta.groupby("dataset", sort=False).head(args.limit)
    previous = {}
    journal = ART / "molecule_audit.jsonl"
    if args.resume and journal.exists():
        previous = {(r["dataset"], r["molecule_id"]): r for r in map(json.loads, journal.read_text().splitlines())}
    tasks = [(r, spectra[(r["dataset"], r["molecule_id"])], args.feature_cap) for r in meta.to_dict("records")
             if (r["dataset"], r["molecule_id"]) not in previous]
    log(f"{len(meta)} dev04 queries; {len(tasks)} remaining; workers={args.workers}; M2 top={args.feature_cap}")
    init_worker()
    if args.check_enumeration:
        checks = check_enumeration(meta, spectra)
        (HERE / "enumeration_parity.json").write_text(json.dumps(checks, indent=2)+"\n")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool, journal.open("a" if args.resume else "w") as f:
        for i, r in enumerate(pool.map(score_query, tasks, chunksize=1)):
            f.write(json.dumps(r)+"\n")
            f.flush()
            previous[(r["dataset"],r["molecule_id"])] = r
            if i % 20 == 0:
                log(f"{i+1}/{len(tasks)} queries in {time.perf_counter()-t0:.1f}s; last={r['seconds']:.3f}s")
    selected = [previous[(r.dataset,r.molecule_id)] for r in meta.itertuples()]
    (HERE / "molecule_audit.json").write_text(json.dumps(selected, indent=1)+"\n")
    record = dict(config=CONFIG, reads=READS, queries=len(selected), elapsed=time.perf_counter()-t0,
                  feature_cap=args.feature_cap, index_keys_sha256=digest(INPUTS/"formula_to_isomer/index/formula_keys.npy"),
                  maxrss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  child_maxrss_kb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                  gpu_cu=0., forbidden_data_reads=0)
    (HERE/"audit.record.json").write_text(json.dumps(record,indent=2)+"\n")
    log(f"complete: {len(selected)} queries")


if __name__ == "__main__":
    main()
