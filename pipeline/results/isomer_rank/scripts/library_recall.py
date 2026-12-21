"""True library hits that the library rule misses (experiment of 18 November 2026, branch exp-library-recall).

The ranking stage promotes a candidate whose reference spectra match the query at a mean cosine of 0.7 or more. This
harness asks whether another similarity between the query and a candidate's reference spectra recovers true hits that
the rule misses, without more wrong promotions. It reads the vendor set's library-off order (captured with
combined.py's capture), and every (candidate, query spectrum, reference spectrum) pair of the candidates with a
reference key, with several similarities per pair.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/library_recall.py capture DATASET   # the vendor set, library off
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/library_recall.py pairs DATASET     # every pair, every similarity
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/library_recall.py describe | dev | external

Read-only on every build/ but this checkout's; writes under build/library_recall/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

VENDOR = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"
DEFAULT = "ranker-glacier-fragments-analogues"
OUT = ROOT / "build" / "library_recall"
COMBINED_CACHE = Path("/home/dean/mass-spec-exp-combined/build/glacier/cache/MH_35eV")  # read only


def capture(ds: str, processes: int) -> None:
    import combined as C
    C.STORES = C.STORES + [COMBINED_CACHE]
    C.capture(ds, "S_" + VENDOR, processes, False, out_root=OUT / "captures")


# ------------------------------------------------------------------------------------------------- pairs and similarities

TREE = Path("/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share")  # read only
VIEW = "up_to_3_spectra"
TABLE = Path("/home/dean/mass-spec/build/clean/combined.parquet")  # read only: the references' instrument and source
SIM67_CACHE = Path("/home/dean/mass-spec/build/evaluation_cosines/sim67")  # read only: the query spectra's embeddings
EMB_LIB = Path("/home/dean/mass-spec-exp-embedding-analogues/build/isomer_rank/embedding_library")  # read only (546 MiB)
DEV_FOLDS = ("0", "1", "2", "3", "4")
EXTERNAL = ("casmi2022_transfer", "casmi2017")

try:
    from numba import njit, prange
except ImportError:  # pragma: no cover
    prange = range

    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]


@njit(cache=True)
def _entropy_weights(it):
    p = it / it.sum()
    s = 0.0
    for v in p:
        if v > 0:
            s -= v * np.log(v)
    if s < 3.0:
        p = p ** (0.25 + 0.25 * s)
        p = p / p.sum()
    return p


@njit(cache=True)
def _cos_ent(am, ai, bm, bi, tol, slack):
    """The stage's cosine (cosine.py's _cosine, line for line), and over the same matching the entropy similarity (Li et
    al. 2021's weighting) and the matched peaks."""
    na, nb = am.shape[0], bm.shape[0]
    if na == 0 or nb == 0:
        return 0.0, 0.0, 0
    n = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - slack:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + slack:
            if abs(am[i] - bm[j]) <= tol:
                n += 1
            j += 1
    if n == 0:
        return 0.0, 0.0, 0
    sa = np.sqrt(ai)
    sb = np.sqrt(bi)
    ea = _entropy_weights(ai)
    eb = _entropy_weights(bi)
    pi = np.empty(n, np.int64)
    pj = np.empty(n, np.int64)
    w = np.empty(n, np.float64)
    k = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - slack:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + slack:
            if abs(am[i] - bm[j]) <= tol:
                pi[k] = i
                pj[k] = j
                w[k] = sa[i] * sb[j]
                k += 1
            j += 1
    order = np.argsort(-w, kind="mergesort")
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    s = 0.0
    ent = 0.0
    m = 0
    for t in range(n):
        p = order[t]
        if used_a[pi[p]] or used_b[pj[p]]:
            continue
        used_a[pi[p]] = True
        used_b[pj[p]] = True
        s += w[p]
        a, b = ea[pi[p]], eb[pj[p]]
        if a > 0 and b > 0:
            ent += (a + b) * np.log(a + b) - a * np.log(a) - b * np.log(b)
        m += 1
    return s / (np.sqrt(np.sum(sa * sa)) * np.sqrt(np.sum(sb * sb))), ent / np.log(4.0), m


@njit(parallel=True, cache=True)
def _pairs_cos_ent(q, r, qmz, qit, qoff, rmz, rit, roff, tol, slack):
    cos = np.empty(q.shape[0], np.float64)
    ent = np.empty(q.shape[0], np.float64)
    cnt = np.empty(q.shape[0], np.int32)
    for p in prange(q.shape[0]):
        a, b = q[p], r[p]
        cos[p], ent[p], cnt[p] = _cos_ent(qmz[qoff[a]:qoff[a + 1]], qit[qoff[a]:qoff[a + 1]], rmz[roff[b]:roff[b + 1]], rit[roff[b]:roff[b + 1]], tol, slack)
    return cos, ent, cnt


def merge_peaks(mzs: list, its: list, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Several spectra as one: each scaled to a base peak of 1, pooled, sorted by m/z; a peak within tol of the current
    group's first peak joins it (intensities summed, m/z intensity-weighted); the result scaled to a base peak of 1."""
    mz = np.concatenate(mzs)
    it = np.concatenate([x / x.max() for x in its])
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o]
    if len(mz) == 0:
        return mz, it
    starts = [0]
    g0 = mz[0]
    for i in range(1, len(mz)):
        if mz[i] - g0 > tol:
            starts.append(i)
            g0 = mz[i]
    starts = np.asarray(starts)
    s_it = np.add.reduceat(it, starts)
    s_mz = np.add.reduceat(mz * it, starts) / s_it
    return s_mz, s_it / s_it.max()


def dataset_molecules(ds: str) -> pd.DataFrame:
    """The reading's molecules with the strata's flags (combined.py's definitions)."""
    d = pd.read_parquet(TREE / ds / VIEW / "per_molecule.parquet")
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["reachable"] = d.structure_availability.eq("independently_available")
    d["no_reference_left"] = d.n_target_references_surviving.fillna(0).eq(0)
    d["klass"] = np.where(d.pubchem_only.isna(), "unknown", np.where(d.pubchem_only.fillna(False).astype(bool), "pubchem_only", "annotated"))
    d["fold"] = d.fold.astype(str).str.replace(".0", "", regex=False)
    return d


def stage_rows(candidates: Path):
    """library_term.py's stage_rows: the stage's candidate rows (the first of each (molecule, key))."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    mols = pq.read_table(candidates / "molecules.parquet", columns=["molecule_id"]).to_pandas()
    molecules = sorted(mols.molecule_id)
    t = pq.read_table(candidates / "candidates.parquet", columns=["molecule_id", "key"])
    mol = pc.index_in(t.column("molecule_id"), value_set=pa.array(molecules, pa.string())).to_numpy().astype(np.int64)
    keys = t.column("key").combine_chunks().cast(pa.string())
    ki = pc.dictionary_encode(keys).indices.to_numpy().astype(np.int64)
    _, first = np.unique(mol * (int(ki.max()) + 1 if len(ki) else 1) + ki, return_index=True)
    rows = np.sort(first)
    return molecules, rows, mol[rows], np.asarray(keys.take(pa.array(rows)).to_pylist(), object)


def pairs(ds: str) -> None:
    """Every (candidate with a reference key, query spectrum of its molecule, reference spectrum of the candidate under
    the query spectrum's adduct) visible with the twins hidden (board-like), with the stage's cosine (checked against
    cosine.py), the entropy similarity and the matched peaks; per (candidate, adduct) the cosine of the merged query
    spectra and merged references; per (candidate, query spectrum) the embedding cosine to the embeddings file's row of
    the candidate's key (when that row is visible); and the answers' references under any adduct."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from clean.adducts import norm_adduct
    from pipeline.evaluation import catalog
    from pipeline.isomer_rank import REFERENCE_DIR, stage
    from pipeline.isomer_rank.cosine import SLACK, TOL_DA, pair_cosines, cosine as stage_cosine
    from pipeline.isomer_rank.reference import Reference
    t0 = time.time()
    run = TREE / ds / VIEW
    rec = json.loads((run / f"isomer_rank_{DEFAULT.replace('-', '_')}_nolib" / "record.json").read_text())
    spectra_path = stage.resolve(rec["input"]["spectra"])
    molecules, rows, mol, keys = stage_rows(run / "formula_to_isomer")
    dm = dataset_molecules(ds)
    keep_mol = np.ones(len(molecules), bool)
    if ds not in EXTERNAL:
        dev = set(dm.index[dm.fold.isin(DEV_FOLDS)])
        keep_mol = np.array([m in dev for m in molecules])
    spec = stage.read_spectra(spectra_path, molecules)
    # the file's rows the stage read, in its order (read_spectra's own filter), for the instrument and the embeddings
    ft = pq.read_table(spectra_path, columns=["molecule_id", "adduct", "instrument_type", "collision_energy_ev"]).to_pandas()
    pos = {m: i for i, m in enumerate(molecules)}
    kept = [i for i, (m, a) in enumerate(zip(ft.molecule_id, ft.adduct)) if m in pos and norm_adduct(a) in stage.ADDUCTS]
    if len(kept) != len(spec["mol"]):
        raise SystemExit(f"{ds}: {len(kept)} file rows against {len(spec['mol'])} spectra read")
    file_row = np.asarray(kept, np.int64)
    ref = Reference(REFERENCE_DIR)
    key_index = ref.key_index(pa.array(keys.tolist(), pa.string()))
    cand = np.flatnonzero((key_index >= 0) & keep_mol[mol])
    smol = spec["mol"]
    order = np.argsort(smol, kind="stable")
    per = np.bincount(smol, minlength=len(molecules))
    first = np.r_[0, np.cumsum(per)][:-1]
    acode = np.array([ref.adduct_code.get(a, -1) for a in spec["adduct"]], np.int64)
    k = per[mol[cand]]
    item_cand = np.repeat(cand, k)
    item_spec = order[np.repeat(first[mol[cand]], k) + (np.arange(int(k.sum())) - np.repeat(np.cumsum(k) - k, k))]
    start, stop = ref.groups(key_index[item_cand], acode[item_spec])
    has = stop > start
    item_cand, item_spec, start, stop = item_cand[has], item_spec[has], start[has], stop[has]
    m_ = stop - start
    pair_item = np.repeat(np.arange(len(item_cand)), m_)
    pair_ref = np.repeat(start, m_) + (np.arange(int(m_.sum())) - np.repeat(np.cumsum(m_) - m_, m_))
    hidden, _ = stage.read_hide(run / "hide_twins.parquet", molecules, ref)
    shown = ~np.isin(mol[item_cand[pair_item]] * ref.n + pair_ref, hidden)
    pair_item, pair_ref = pair_item[shown], pair_ref[shown]
    q = np.asarray(item_spec[pair_item], np.int64)
    r = np.asarray(pair_ref, np.int64)
    rmz, rit, roff = np.asarray(ref.peak_mz), np.asarray(ref.peak_intensity), np.asarray(ref.spectrum_peak_starts)
    cos, ent, matched = _pairs_cos_ent(q, r, spec["mz"], spec["it"], spec["off"], rmz, rit, roff, float(TOL_DA), float(SLACK))
    check = pair_cosines(q, r, spec["mz"], spec["it"], spec["off"], rmz, rit, roff, TOL_DA)
    if not np.array_equal(cos, check):
        raise SystemExit(f"{ds}: the cosine differs from the stage's on {int((cos != check).sum())} pairs")
    t1 = time.time()
    out = OUT / "pairs" / ds
    out.mkdir(parents=True, exist_ok=True)
    names = np.asarray(molecules, object)
    P = pd.DataFrame({"cand": item_cand[pair_item].astype(np.int64), "spec": q.astype(np.int32), "ref": r, "cos": cos, "ent": ent, "matched": matched})
    P.to_parquet(out / "pairs.parquet", index=False)
    # the merged cosine, per (candidate, query adduct): the molecule's spectra of the adduct merged, the candidate's
    # visible references under it merged
    P["adduct"] = acode[P.spec.to_numpy()]
    merged = []
    for (c, a), g in P.groupby(["cand", "adduct"], sort=False):
        qs = np.unique(g.spec.to_numpy())
        rs = np.unique(g.ref.to_numpy())
        qm, qi = merge_peaks([spec["mz"][spec["off"][i]:spec["off"][i + 1]] for i in qs if spec["off"][i + 1] > spec["off"][i]],
                             [spec["it"][spec["off"][i]:spec["off"][i + 1]] for i in qs if spec["off"][i + 1] > spec["off"][i]], TOL_DA)
        rl = [j for j in rs if roff[j + 1] > roff[j]]
        if len(qm) == 0 or not rl:
            merged.append((c, a, 0.0))
            continue
        rm, ri = merge_peaks([rmz[roff[j]:roff[j + 1]] for j in rl], [rit[roff[j]:roff[j + 1]] for j in rl], TOL_DA)
        merged.append((c, a, stage_cosine(qm, qi, rm, ri)))
    pd.DataFrame(merged, columns=["cand", "adduct", "merged_cos"]).to_parquet(out / "merged.parquet", index=False)
    t2 = time.time()
    # the embedding cosine: the query spectrum's sim67 embedding (the cosine cache's rows follow the spectra file's) and
    # the embeddings file's one row of the candidate's key, unless that row's spectrum is hidden from the molecule
    qv = np.load(SIM67_CACHE / ds / "query_vectors.npy", mmap_mode="r")
    cs = pq.read_table(SIM67_CACHE / ds / "spectra.parquet", columns=["molecule_id", "n_peaks"]).to_pandas()
    if len(cs) != len(ft) or not (cs.molecule_id.to_numpy() == ft.molecule_id.to_numpy()).all():
        raise SystemExit(f"{ds}: the cosine cache's spectra are not the file's rows")
    lib_keys = np.load(EMB_LIB / "keys.npy", allow_pickle=False)
    lib_obs = np.load(EMB_LIB / "observation_key.npy", allow_pickle=False)
    E = np.load(EMB_LIB / "embeddings.npy", mmap_mode="r")
    lk = pd.Series(np.arange(len(lib_keys)), index=pd.Index(np.asarray(lib_keys).astype(str)))
    rc_keys = keys[cand].astype(str)
    lrow = lk.reindex(rc_keys).to_numpy()
    has_row = np.isfinite(lrow)
    lrow = np.where(has_row, lrow, -1).astype(np.int64)
    lib_ref = np.full(len(cand), -1, np.int64)
    if has_row.any():
        lib_ref[has_row] = ref.spectra_of_observation_keys(np.asarray(lib_obs)[lrow[has_row]].astype(str).tolist())
    if (has_row & (lib_ref < 0)).any():
        raise SystemExit(f"{ds}: {int((has_row & (lib_ref < 0)).sum())} rows of the embeddings file name a spectrum the reference file does not hold")
    lib_hidden = np.isin(mol[cand] * ref.n + lib_ref, hidden) & (lib_ref >= 0)
    emb = []
    qn = {}
    for i_c, c in enumerate(cand):
        if lrow[i_c] < 0 or lib_hidden[i_c]:
            continue
        e = np.asarray(E[lrow[i_c]], np.float32)
        mm = mol[c]
        for s_ in order[first[mm]:first[mm] + per[mm]]:
            fr = file_row[s_]
            if cs.n_peaks.iat[fr] <= 0:
                continue
            v = qn.get(fr)
            if v is None:
                v = np.asarray(qv[fr], np.float32)
                v = v / np.linalg.norm(v) if np.isfinite(v).all() and np.linalg.norm(v) > 0 else None
                qn[fr] = v
            if v is None:
                continue
            emb.append((c, s_, float(v @ e), int(ref.spectrum_adduct[lib_ref[i_c]]) == acode[s_] if lib_ref[i_c] >= 0 else False))
    pd.DataFrame(emb, columns=["cand", "spec", "emb_cos", "same_adduct"]).to_parquet(out / "embedding.parquet", index=False)
    t3 = time.time()
    # the references' instrument and source, by observation key
    used = np.unique(np.r_[r, lib_ref[lib_ref >= 0]])
    obs = np.asarray(ref.spectrum_observation_key)[used]
    meta = pq.read_table(TABLE, columns=["observation_key", "instrument_type", "ingest_lib", "collision_energy_ev", "source_id"],
                         filters=[("observation_key", "in", pa.array(np.asarray(obs).astype(str).tolist(), pa.string()))]).to_pandas()
    meta = meta.drop_duplicates("observation_key").set_index("observation_key").reindex(np.asarray(obs).astype(str))
    pd.DataFrame({"ref": used, "instrument": meta.instrument_type.to_numpy(), "lib": meta.ingest_lib.to_numpy(),
                  "adduct": np.asarray(ref.spectrum_adduct)[used].astype(np.int64)}).to_parquet(out / "references.parquet", index=False)
    # the candidates, the spectra, the answers' references under any adduct
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    is_ans = np.array([keys[c] in acc.get(molecules[mol[c]], ()) for c in cand])
    pd.DataFrame({"cand": cand, "molecule_id": names[mol[cand]], "key": keys[cand], "mol": mol[cand], "answer": is_ans, "lib_row": lrow,
                  "lib_hidden": lib_hidden}).to_parquet(out / "candidates.parquet", index=False)
    pd.DataFrame({"spec": np.arange(len(smol)), "mol": smol, "molecule_id": names[smol], "adduct": spec["adduct"], "adduct_code": acode,
                  "instrument": ft.instrument_type.to_numpy()[file_row], "n_peaks": np.diff(spec["off"])}).to_parquet(out / "spectra.parquet", index=False)
    arows = []
    for i_c in np.flatnonzero(is_ans):
        c = cand[i_c]
        allr = ref.spectra_of_keys(np.array([key_index[c]]))
        vis = allr[~np.isin(mol[c] * ref.n + allr, hidden)]
        qa = set(acode[order[first[mol[c]]:first[mol[c]] + per[mol[c]]]].tolist())
        arows.append((names[mol[c]], keys[c], len(allr), len(vis), int(np.isin(np.asarray(ref.spectrum_adduct)[vis], list(qa)).sum())))
    pd.DataFrame(arows, columns=["molecule_id", "key", "refs_all", "refs_visible", "refs_visible_query_adduct"]).to_parquet(out / "answer_refs.parquet", index=False)
    rec = {"dataset": ds, "molecules": int(keep_mol.sum()), "candidates_with_a_reference_key": int(len(cand)), "pairs_visible": int(len(P)),
           "merged_items": len(merged), "embedding_items": len(emb), "seconds": {"pairs": round(t1 - t0, 1), "merged": round(t2 - t1, 1),
           "embedding": round(t3 - t2, 1), "total": round(time.time() - t0, 1)}}
    (out / "pairs.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(rec, flush=True)


# ----------------------------------------------------------------------------------------------- the reading's tables

CUT = 25
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
COMBINED_TREE = Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined")  # read only
SIMS = ("a_mean_cos", "b_best_cos", "c1_mean_entropy", "c2_merged_cos", "d_embedding")
RULE_CUT = 0.7


def inst_class(x) -> str:
    s = str(x).lower()
    if "tims" in s:
        return "timsTOF"
    if "tof" in s:
        return "QTOF"
    if any(w in s for w in ("orbitrap", "qft", "itft", "exactive", "lumos", "fusion", "ft")):
        return "Orbitrap"
    return "other"


def features(ds: str, cond: str) -> pd.DataFrame:
    """Per candidate with a reference key and at least one similarity under the condition (twins: board-like; noref:
    every reference spectrum of the molecule's answer hidden as well): the five similarities, the counts and the
    instrument flags."""
    from pipeline.isomer_rank import REFERENCE_DIR, stage
    from pipeline.isomer_rank.reference import Reference
    d = OUT / "pairs" / ds
    C = pd.read_parquet(d / "candidates.parquet")
    P = pd.read_parquet(d / "pairs.parquet")
    S = pd.read_parquet(d / "spectra.parquet")
    R = pd.read_parquet(d / "references.parquet").set_index("ref")
    M = pd.read_parquet(d / "merged.parquet")
    E = pd.read_parquet(d / "embedding.parquet")
    if cond == "twins" and (d / "embedding_replacement.parquet").exists():
        E = pd.concat([E, pd.read_parquet(d / "embedding_replacement.parquet").drop(columns=["ref"])], ignore_index=True)
    mol_of = pd.Series(C.mol.to_numpy(), index=C.cand.to_numpy())
    if cond == "noref":
        ref = Reference(REFERENCE_DIR)
        run = TREE / ds / VIEW
        molecules = sorted(pd.read_parquet(run / "formula_to_isomer" / "molecules.parquet", columns=["molecule_id"]).molecule_id)
        codes, _ = stage.read_hide(run / "hide_noref.parquet", molecules, ref)
        pm = mol_of.reindex(P.cand.to_numpy()).to_numpy().astype(np.int64)
        hid = np.isin(pm * ref.n + P.ref.to_numpy(), codes)
        touched = set(P.cand.to_numpy()[hid])
        P = P[~hid]
        M = M[~M.cand.isin(touched)]  # a candidate with a hidden reference: its merged spectrum is not read (the answers only)
        lib_obs = np.load(EMB_LIB / "observation_key.npy", allow_pickle=False)
        lr = C.lib_row.to_numpy()
        lref = np.full(len(C), -1, np.int64)
        ok = lr >= 0
        lref[ok] = ref.spectra_of_observation_keys(np.asarray(lib_obs)[lr[ok]].astype(str).tolist())
        lhid = np.isin(C.mol.to_numpy() * ref.n + lref, codes) & (lref >= 0)
        E = E[~E.cand.isin(set(C.cand.to_numpy()[lhid]))]
    qinst = S.instrument.map(inst_class).to_numpy()
    rinst = R.instrument.map(inst_class)
    P = P.assign(same_inst=qinst[P.spec.to_numpy()] == rinst.reindex(P.ref.to_numpy()).to_numpy())
    P = P.sort_values(["cand", "spec", "cos"], ascending=[True, True, False], kind="stable")
    g = P.groupby(["cand", "spec"], sort=False)
    it = g.agg(best=("cos", "first"), best_same_inst=("same_inst", "first"), ent=("ent", "max"), n_refs=("cos", "size"),
               any_same_inst=("same_inst", "max")).reset_index()
    F = it.groupby("cand").agg(a_mean_cos=("best", "mean"), b_best_cos=("best", "max"), c1_mean_entropy=("ent", "mean"),
                               n_spec=("best", "size"), n_refs=("n_refs", "sum"), best_same_inst=("best_same_inst", "max"),
                               any_same_inst=("any_same_inst", "max"))
    F["c2_merged_cos"] = M.groupby("cand").merged_cos.mean().reindex(F.index)
    emb = E.groupby("cand").emb_cos.mean()
    F = F.join(emb.rename("d_embedding"), how="outer")
    F = C.set_index("cand").join(F, how="inner")
    return F.reset_index()


def order_table(ds: str, which: str) -> pd.DataFrame:
    """The library-off order: (molecule_id, key, lo_rank, accepted). vendor: this checkout's capture of the vendor set
    (development datasets) or the exp-combined reading's run (CASMI); default: the pubchem-only-share reading's run."""
    from pipeline.evaluation import catalog
    if which == "vendor" and ds not in EXTERNAL:
        r = pd.read_parquet(OUT / "captures" / ("S_" + VENDOR) / ds / "rows.parquet", columns=["molecule_id", "key", "rank", "accepted"])
        return r.rename(columns={"rank": "lo_rank"})
    if which == "vendor":
        path = COMBINED_TREE / ds / VIEW / f"isomer_rank_{VENDOR.replace('-', '_')}__set_nolib" / "ranked.parquet"
    else:
        path = TREE / ds / VIEW / f"isomer_rank_{DEFAULT.replace('-', '_')}_nolib" / "ranked.parquet"
    import pyarrow.parquet as pq
    r = pq.read_table(path, columns=["molecule_id", "rank", "key"]).to_pandas().rename(columns={"rank": "lo_rank"})
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    r["accepted"] = [k in acc.get(m, ()) for m, k in zip(r.molecule_id, r.key)]
    return r


class Reading:
    """One dataset under one condition and one library-off order: the candidates with similarities joined to their
    library-off rank, and the answers' best rank, per molecule."""

    def __init__(self, ds: str, cond: str, which: str, mols: list):
        self.ds, self.cond = ds, cond
        F = features(ds, cond)
        F = F[F.molecule_id.isin(set(mols))].copy()
        O = order_table(ds, which)
        O = O[O.molecule_id.isin(set(mols))]
        self.mols = list(mols)
        code = {m: i for i, m in enumerate(self.mols)}
        F["m"] = F.molecule_id.map(code).astype(np.int64)
        F = F.merge(O[["molecule_id", "key", "lo_rank"]], on=["molecule_id", "key"], how="left")
        F["lo_rank"] = F.lo_rank.fillna(np.inf)
        self.F = F.reset_index(drop=True)
        acc = O[O.accepted]
        self.acc = acc.assign(m=acc.molecule_id.map(code).astype(np.int64))[["m", "key", "lo_rank"]].reset_index(drop=True)
        dm = dataset_molecules(ds).reindex(self.mols)
        self.reach = dm.reachable.fillna(False).to_numpy(bool)
        self.n = len(self.mols)

    def places(self, promoted: np.ndarray, key_sim: np.ndarray) -> np.ndarray:
        """Each molecule's answer place: the promoted candidates first by key_sim descending (then the library-off
        rank), then every other candidate in the library-off order; inf when the answer is in neither."""
        F = self.F
        n = self.n
        pr = np.flatnonzero(promoted)
        m = F.m.to_numpy()
        lo = F.lo_rank.to_numpy()
        n_prom = np.bincount(m[pr], minlength=n)
        o = pr[np.lexsort((lo[pr], -key_sim[pr], m[pr]))]
        mo = m[o]
        pos = np.arange(len(o)) - np.searchsorted(mo, mo)
        place = np.full(n, np.inf)
        ans = F.answer.to_numpy()[o]
        np.minimum.at(place, mo[ans], pos[ans] + 1.0)
        prom_keys = set(zip(m[pr].tolist(), F.key.to_numpy()[pr].tolist()))
        A = self.acc
        unp = np.array([(mm, k) not in prom_keys for mm, k in zip(A.m.to_numpy(), A.key.to_numpy())], bool)
        a_lo = np.full(n, np.inf)
        if unp.any():
            np.minimum.at(a_lo, A.m.to_numpy()[unp], A.lo_rank.to_numpy()[unp])
        before = np.bincount(m[pr], weights=(lo[pr] < a_lo[m[pr]]).astype(float), minlength=n)
        p2 = np.where(np.isfinite(a_lo), n_prom + a_lo - before, np.inf)
        return np.minimum(place, p2)

    def rr(self, place: np.ndarray) -> np.ndarray:
        return np.where(self.reach & (place <= CUT), 1.0 / np.where(np.isfinite(place), place, 1.0), 0.0)

    def promote(self, sim: str, cut: float) -> np.ndarray:
        v = self.F[sim].to_numpy()
        return np.isfinite(v) & (v >= cut)


def promote_e(R: "Reading", cut: float, e_sim: str, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(e): the rule as it is, or e_sim at cut or more and the candidate within the first k by the library-off order;
    the promoted ordered by the rule's cosine (the rule's own first), then e_sim."""
    a = R.promote("a_mean_cos", RULE_CUT)
    v = R.F[e_sim].to_numpy()
    extra = np.isfinite(v) & (v >= cut) & (R.F.lo_rank.to_numpy() <= k)
    key = np.where(a, 10.0 + np.nan_to_num(R.F.a_mean_cos.to_numpy()), np.nan_to_num(v))
    return a | extra, key


def boot(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def dev_mols(ds: str, never_seen: bool) -> list:
    dm = dataset_molecules(ds)
    sel = dm.fold.isin(DEV_FOLDS)
    if never_seen:
        sel &= ~dm.trained_on
    return sorted(dm.index[sel])


def per_molecule_view(R: "Reading", ds: str) -> pd.DataFrame:
    """Per molecule: the answer's and the best wrong candidate's similarities (each similarity), the rule's promotions,
    the answer's library-off rank and its place under the rule, the strata's flags."""
    F = R.F
    out = pd.DataFrame(index=pd.Index(R.mols, name="molecule_id"))
    for sim in SIMS:
        a = F[F.answer].groupby("molecule_id")[sim].max()
        w = F[~F.answer].groupby("molecule_id")[sim].max()
        out[f"ans_{sim}"] = a.reindex(out.index)
        out[f"wrong_{sim}"] = w.reindex(out.index)
    rule = R.promote("a_mean_cos", RULE_CUT)
    out["wrong_promoted"] = pd.Series(rule & ~F.answer.to_numpy(), index=F.index).groupby(F.molecule_id).sum().reindex(out.index).fillna(0).astype(int)
    ai = F[F.answer].groupby("molecule_id").agg(any_same_inst=("any_same_inst", "max"), best_same_inst=("best_same_inst", "max"))
    out = out.join(ai)
    A = R.acc.groupby("m").lo_rank.min()
    out["answer_lo_rank"] = A.reindex(range(R.n)).fillna(np.inf).to_numpy()
    out["place_rule"] = R.places(rule, F.a_mean_cos.to_numpy())
    dm = dataset_molecules(ds).reindex(R.mols)
    out["reference_left"] = ~dm.no_reference_left.to_numpy(bool)
    out["trained_on"] = dm.trained_on.to_numpy(bool)
    out["klass"] = dm.klass.to_numpy()
    out["fold"] = dm.fold.to_numpy()
    ar = pd.read_parquet(OUT / "pairs" / ds / "answer_refs.parquet").groupby("molecule_id").agg(
        refs_visible=("refs_visible", "max"), refs_visible_query_adduct=("refs_visible_query_adduct", "max"))
    out = out.join(ar)
    S = pd.read_parquet(OUT / "pairs" / ds / "spectra.parquet")
    out["mh_only"] = S.groupby("molecule_id").adduct.agg(lambda x: set(x) == {"[M+H]+"}).reindex(out.index).fillna(False).to_numpy()
    out["query_instrument"] = S.groupby("molecule_id").instrument.agg(lambda x: inst_class(x.iloc[0])).reindex(out.index).to_numpy()
    return out


def describe(a) -> None:
    res = {}
    for ds, which, never in (("enveda_natural_products", "vendor", False), ("timsbench_plant_standards", "vendor", False),
                             ("public_natural_products", "vendor", True), ("public_natural_products", "default", False),
                             ("gnps_timstof_stress", "default", False)):
        mols = dev_mols(ds, never)
        R = Reading(ds, "twins", which, mols)
        v = per_molecule_view(R, ds)
        v.to_parquet(OUT / f"describe_{ds}_{which}{'_never_seen' if never else ''}.parquet")
        rl = v[v.reference_left]
        has = rl[rl.ans_a_mean_cos.notna()]
        found = has[has.ans_a_mean_cos >= RULE_CUT]
        missed = has[has.ans_a_mean_cos < RULE_CUT]
        other_adduct = rl[(rl.refs_visible.fillna(0) > 0) & (rl.refs_visible_query_adduct.fillna(0) == 0)]
        lo = missed.answer_lo_rank
        pl = missed.place_rule
        r = {"order": which, "molecules": len(v), "never_seen_only": never, "reference_left": len(rl),
             "answer_has_a_library_cosine": len(has), "true_hits_promoted": len(found), "true_hits_missed": len(missed),
             "missed_share_of_reference_left": round(len(missed) / max(len(rl), 1), 3),
             "reference_left_only_under_another_adduct": len(other_adduct),
             "missed_library_off_rank": {"1": int((lo == 1).sum()), "2-5": int(((lo >= 2) & (lo <= 5)).sum()), "6-25": int(((lo >= 6) & (lo <= 25)).sum()),
                                         ">25": int((lo > 25).sum())},
             "missed_place_under_the_rule": {"1": int((pl == 1).sum()), "2-5": int(((pl >= 2) & (pl <= 5)).sum()), "6-25": int(((pl >= 6) & (pl <= 25)).sum()),
                                             ">25": int((pl > 25).sum())},
             "missed_mean_rr_under_the_rule": round(float(pd.Series(R.rr(v.place_rule.to_numpy()), index=v.index).reindex(missed.index).mean()) if len(pl) else float("nan"), 4),
             "missed_answer_cosine_median": round(float(missed.ans_a_mean_cos.median()), 3) if len(missed) else None,
             "missed_with_a_wrong_promotion": int((missed.wrong_promoted > 0).sum()),
             "molecules_with_a_wrong_promotion": {"reference_left": int((rl.wrong_promoted > 0).sum()),
                                                  "no_reference_left": int((v[~v.reference_left].wrong_promoted > 0).sum()),
                                                  "no_reference_left_molecules": int((~v.reference_left).sum())},
             "wrong_candidates_promoted": int(v.wrong_promoted.sum()),
             "split_same_instrument_reference": {
                 "with": {"answers": int(has.any_same_inst.fillna(False).astype(bool).sum()),
                          "missed": int(missed.any_same_inst.fillna(False).astype(bool).sum())},
                 "without": {"answers": int((~has.any_same_inst.fillna(False).astype(bool)).sum()),
                             "missed": int((~missed.any_same_inst.fillna(False).astype(bool)).sum())}},
             "split_adduct": {"[M+H]+ only": {"answers": int(has.mh_only.sum()), "missed": int(missed.mh_only.sum())},
                              "other adducts": {"answers": int((~has.mh_only).sum()), "missed": int((~missed.mh_only).sum())}},
             "query_instrument": v.query_instrument.value_counts().to_dict()}
        sep = {}
        for sim in SIMS:
            x = rl[rl[f"ans_{sim}"].notna()]
            av, wv = x[f"ans_{sim}"].to_numpy(), x[f"wrong_{sim}"].fillna(-np.inf).to_numpy()
            sep[sim] = {"answers_with_it": int(len(x)), "answer_above_best_wrong": round(float(((av > wv) + 0.5 * (av == wv)).mean()), 3) if len(x) else None,
                        "answer_median": round(float(np.median(av)), 3) if len(x) else None,
                        "best_wrong_median": round(float(np.median(wv[np.isfinite(wv)])), 3) if np.isfinite(wv).any() else None}
        r["separation_answer_vs_best_wrong"] = sep
        key = f"{ds} ({which} order{', never seen' if never else ''})"
        res[key] = r
        print(key, json.dumps(r, default=str), flush=True)
    (OUT / "describe.json").write_text(json.dumps(res, indent=1, default=str) + "\n")


GRID = {"b_best_cos": np.round(np.arange(0.50, 1.0001, 0.01), 2), "c1_mean_entropy": np.round(np.arange(0.30, 1.0001, 0.01), 2),
        "c2_merged_cos": np.round(np.arange(0.40, 1.0001, 0.01), 2), "d_embedding": np.round(np.arange(0.30, 1.0001, 0.01), 2),
        "a_mean_cos": np.round(np.arange(0.50, 1.0001, 0.01), 2)}
E_SIM, E_K, E_EXTRA = "c1_mean_entropy", 3, 0.0  # (e): set after the describe step, before any ranking metric (see RULE)
RULE = ("Written on 18 November 2026 at 11:58 CET, after the describe step and before any ranking metric of a variant. "
        "Similarities: (a) the rule as it is (per query spectrum the best cosine over the candidate's visible references under its adduct, "
        "the mean over spectra, cut 0.7); (b) the best spectrum's best cosine; (c1) the mean over spectra of the best entropy similarity; "
        "(c2) the cosine of the molecule's query spectra merged with the candidate's visible references merged, per query adduct, the mean "
        "over adducts; (d) the mean over query spectra of the cosine between sim67's embedding of the query and of the candidate's one "
        "spectrum in the embeddings file (a stand-in from the file's own plan when that spectrum is a twin); (e) the rule as it is, or "
        "(c1) at the cut or more and the candidate within the first 3 of the vendor set's library-off order (c1 chosen because it "
        "separates the answer from the best wrong candidate at least as well as (a) on Enveda natural products and Public natural "
        "products and second on TIMS Bench plant standards; (d) separates worst). Promoted candidates go first by their similarity "
        "((e): the rule's own first). The cut of each variant, out of fold (each fold's cut chosen on the other four, pooled over Enveda "
        "natural products, TIMS Bench plant standards and Public natural products never seen): the lowest cut on a grid of 0.01 at "
        "which the share of molecules where it promotes anything with every reference of the molecule hidden is at most the rule's. "
        "Paired against the vendor set by molecule, board-like. A variant passes when (1) on Enveda natural products + TIMS Bench plant "
        "standards and on Public natural products never seen, the difference over the molecules with a reference left has a 95 % "
        "bootstrap interval above 0; (2) with every reference hidden, it fires on no more molecules than the rule on each dataset; (3) "
        "with every reference hidden, the difference over all molecules is -0.002 or more on both groups. Among the passing variants, "
        "the largest mean of the two groups' differences over the molecules with a reference left is read once on CASMI 2022 transfer "
        "and CASMI 2017. None passing: no external reading.")


def variant_promote(R: "Reading", v: str, cut: float) -> tuple[np.ndarray, np.ndarray]:
    if v == "e_combination":
        return promote_e(R, cut, E_SIM, E_K)
    return R.promote(v, cut), R.F[v].to_numpy()


def fires(R: "Reading", promoted: np.ndarray) -> np.ndarray:
    """(n,) bool: the molecule has a promoted candidate."""
    return np.bincount(R.F.m.to_numpy()[promoted], minlength=R.n) > 0


def dev(a) -> None:
    sets = [("enveda_natural_products", False), ("timsbench_plant_standards", False), ("public_natural_products", True)]
    reads = {}
    for ds, never in sets:
        mols = dev_mols(ds, never)
        reads[ds] = {c: Reading(ds, c, "vendor", mols) for c in ("twins", "noref")}
    folds = {ds: dataset_molecules(ds).reindex(reads[ds]["twins"].mols).fold.to_numpy() for ds, _ in sets}
    refl = {ds: ~dataset_molecules(ds).reindex(reads[ds]["twins"].mols).no_reference_left.to_numpy(bool) for ds, _ in sets}
    variants = ["b_best_cos", "c1_mean_entropy", "c2_merged_cos", "d_embedding"] + (["e_combination"] if E_SIM else [])
    base = {ds: {c: reads[ds][c].rr(reads[ds][c].places(reads[ds][c].promote("a_mean_cos", RULE_CUT), reads[ds][c].F.a_mean_cos.to_numpy()))
                 for c in ("twins", "noref")} for ds, _ in sets}
    rule_fire = {ds: fires(reads[ds]["noref"], reads[ds]["noref"].promote("a_mean_cos", RULE_CUT)) for ds, _ in sets}
    out = {"rule": RULE, "variants": {}, "curves": {}}
    per = []
    for v in variants:
        grid = GRID.get(v, GRID["d_embedding"] if v == "e_combination" else None) if v != "e_combination" else GRID[E_SIM]
        # each cut's noref fire and twins promotions, per dataset
        fire_at, prom_at = {}, {}
        for ds, _ in sets:
            Rn, Rt = reads[ds]["noref"], reads[ds]["twins"]
            fire_at[ds] = np.stack([fires(Rn, variant_promote(Rn, v, t)[0]) for t in grid])
            prom_at[ds] = [variant_promote(Rt, v, t)[0] for t in grid]
        chosen = {}
        for f in DEV_FOLDS:
            num = np.zeros(len(grid))
            den = 0.0
            rule = 0.0
            for ds, _ in sets:
                o = folds[ds] != f
                num += fire_at[ds][:, o].sum(axis=1)
                rule += rule_fire[ds][o].sum()
                den += o.sum()
            budget = rule / den + (E_EXTRA if v == "e_combination" else 0.0)
            okc = np.flatnonzero(num / den <= budget + 1e-12)
            chosen[f] = float(grid[okc[0]]) if len(okc) else float(grid[-1])
        num = sum(fire_at[ds].sum(axis=1) for ds, _ in sets)
        den = sum(reads[ds]["noref"].n for ds, _ in sets)
        budget = sum(rule_fire[ds].sum() for ds, _ in sets) / den + (E_EXTRA if v == "e_combination" else 0.0)
        okc = np.flatnonzero(num / den <= budget + 1e-12)
        res = {"cut_by_fold": chosen, "final_cut": float(grid[okc[0]]) if len(okc) else float(grid[-1])}
        for ds, _ in sets:
            rr_t = np.zeros(reads[ds]["twins"].n)
            rr_n = np.zeros(reads[ds]["noref"].n)
            prom_true = prom_wrong = fire_n = 0
            for f in DEV_FOLDS:
                sel = folds[ds] == f
                for c in ("twins", "noref"):
                    R = reads[ds][c]
                    pr, key = variant_promote(R, v, chosen[f])
                    rr = R.rr(R.places(pr, key))
                    if c == "twins":
                        rr_t[sel] = rr[sel]
                        insel = sel[R.F.m.to_numpy()] & pr
                        prom_true += int((insel & R.F.answer.to_numpy()).sum())
                        prom_wrong += int((insel & ~R.F.answer.to_numpy()).sum())
                    else:
                        rr_n[sel] = rr[sel]
                        fire_n += int(fires(R, pr)[sel].sum())
            per.append(pd.DataFrame({"dataset": ds, "molecule_id": reads[ds]["twins"].mols, "variant": v, "fold": folds[ds], "reference_left": refl[ds],
                                     "rr_vendor_twins": base[ds]["twins"], "rr_twins": rr_t, "rr_vendor_noref": base[ds]["noref"], "rr_noref": rr_n}))
            Rt = reads[ds]["twins"]
            rp = Rt.promote("a_mean_cos", RULE_CUT)
            res[ds] = {"promoted_true": prom_true, "promoted_wrong": prom_wrong, "noref_molecules_fired": fire_n,
                       "rule": {"promoted_true": int((rp & Rt.F.answer.to_numpy()).sum()), "promoted_wrong": int((rp & ~Rt.F.answer.to_numpy()).sum()),
                                "noref_molecules_fired": int(rule_fire[ds].sum())}}
        out["variants"][v] = res
        # the curve: true hits promoted (twins, molecules with a reference left) against the noref fire share, pooled
        cur = []
        for i, t in enumerate(grid):
            th = sum(int((prom_at[ds][i] & reads[ds]["twins"].F.answer.to_numpy()).sum()) for ds, _ in sets)
            wr = sum(int((prom_at[ds][i] & ~reads[ds]["twins"].F.answer.to_numpy()).sum()) for ds, _ in sets)
            fr = sum(int(fire_at[ds][i].sum()) for ds, _ in sets) / sum(reads[ds]["noref"].n for ds, _ in sets)
            cur.append([float(t), th, wr, round(fr, 4)])
        out["curves"][v] = cur
        log(f"{v}: cuts {chosen}")
    # the rule's own curve
    cur = []
    for t in GRID["a_mean_cos"]:
        th = sum(int((reads[ds]["twins"].promote("a_mean_cos", t) & reads[ds]["twins"].F.answer.to_numpy()).sum()) for ds, _ in sets)
        wr = sum(int((reads[ds]["twins"].promote("a_mean_cos", t) & ~reads[ds]["twins"].F.answer.to_numpy()).sum()) for ds, _ in sets)
        fr = sum(int(fires(reads[ds]["noref"], reads[ds]["noref"].promote("a_mean_cos", t)).sum()) for ds, _ in sets) / sum(reads[ds]["noref"].n for ds, _ in sets)
        cur.append([float(t), th, wr, round(fr, 4)])
    out["curves"]["a_mean_cos"] = cur
    per = pd.concat(per, ignore_index=True)
    per.to_parquet(OUT / "dev_per_molecule.parquet", index=False)
    groups = {"Enveda natural products + TIMS Bench plant standards": ["enveda_natural_products", "timsbench_plant_standards"],
              "Public natural products, never seen": ["public_natural_products"]}
    for v in variants:
        x = per[per.variant == v]
        rows = {}
        for gname, dss in groups.items():
            g = x[x.dataset.isin(dss)]
            for lab, sel, c in (("reference left, board-like", g.reference_left, "twins"), ("no reference left, board-like", ~g.reference_left, "twins"),
                                ("all molecules, board-like", g.reference_left | True, "twins"), ("all molecules, every reference hidden", g.reference_left | True, "noref")):
                y = g[sel]
                d = (y[f"rr_{c}"] - y[f"rr_vendor_{c}"]).to_numpy()
                lo, hi = boot(d)
                rows[f"{gname} | {lab}"] = {"n": int(len(y)), "vendor": round(float(y[f"rr_vendor_{c}"].mean()), 4) if len(y) else None,
                                            "variant": round(float(y[f"rr_{c}"].mean()), 4) if len(y) else None,
                                            "diff": round(float(d.mean()), 4) if len(y) else None, "lo": round(lo, 4), "hi": round(hi, 4),
                                            "up": int((d > 0).sum()), "down": int((d < 0).sum())}
        out["variants"][v]["readings"] = rows
        r1 = rows["Enveda natural products + TIMS Bench plant standards | reference left, board-like"]
        r2 = rows["Public natural products, never seen | reference left, board-like"]
        fire_ok = all(out["variants"][v][ds]["noref_molecules_fired"] <= out["variants"][v][ds]["rule"]["noref_molecules_fired"] + (
            np.ceil(E_EXTRA * reads[ds]["noref"].n) if v == "e_combination" else 0) for ds, _ in sets)
        nr = [rows[f"{g} | all molecules, every reference hidden"]["diff"] for g in groups]
        out["variants"][v]["passes"] = bool(r1["lo"] > 0 and r2["lo"] > 0 and fire_ok and min(nr) >= -0.002)
        log(f"{v}: {json.dumps(rows)} passes {out['variants'][v]['passes']}")
    (OUT / "dev.json").write_text(json.dumps(out, indent=1, default=str) + "\n")


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


def replace_embeddings(ds: str, threads: int) -> None:
    """The board-like stand-in for the embeddings file's row of an answer whose one embedded spectrum is a twin (the
    molecule's own acquisition, hidden): the spectrum the file's plan would have chosen among the key's visible
    spectra (reference_embeddings.py's order: adduct, instrument class, at least 5 peaks, the hash of the observation
    key), embedded with the same tower and arithmetic; its cosine to each query spectrum, as embedding.parquet's."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    import reference_embeddings as RE
    from pipeline.isomer_rank import REFERENCE_DIR, stage
    from pipeline.isomer_rank.contrastive import Ranker
    from pipeline.isomer_rank.featurise import query_batch
    from pipeline.isomer_rank.reference import Reference
    torch.set_num_threads(threads)
    d = OUT / "pairs" / ds
    C = pd.read_parquet(d / "candidates.parquet")
    S = pd.read_parquet(d / "spectra.parquet")
    run = TREE / ds / VIEW
    ref = Reference(REFERENCE_DIR)
    molecules = sorted(pd.read_parquet(run / "formula_to_isomer" / "molecules.parquet", columns=["molecule_id"]).molecule_id)
    hidden, _ = stage.read_hide(run / "hide_twins.parquet", molecules, ref)
    need = C[C.answer & C.lib_hidden]
    key_index = ref.key_index(pa.array(need.key.tolist(), pa.string()))
    picks = []
    for (c, m), ki in zip(zip(need.cand, need.mol), key_index):
        sp = ref.spectra_of_keys(np.array([ki]))
        sp = sp[~np.isin(m * ref.n + sp, hidden)]
        if len(sp) == 0:
            continue
        picks.append((c, m, sp))
    allsp = np.unique(np.concatenate([x[2] for x in picks])) if picks else np.zeros(0, np.int64)
    obs = np.asarray(ref.spectrum_observation_key)[allsp]
    t = pq.read_table(TABLE, columns=["observation_key", "instrument_class", "collision_energy_ev"],
                      filters=[("observation_key", "in", pa.array(obs.astype(str).tolist(), pa.string()))]).to_pandas()
    t = t.drop_duplicates("observation_key").set_index("observation_key").reindex(obs.astype(str))
    instr = pd.Series([RE.INSTRUMENT_RANK.get(x, 3) for x in t.instrument_class], index=allsp)
    energy = pd.Series(list(t.collision_energy_ev), index=allsp)
    adducts = ref.adducts
    a_rank_of = np.array([RE.ADDUCT_RANK.get(x, 3 if x.startswith("[2M") or x.startswith("[3M") else 2) for x in adducts], np.int8)
    ps = np.asarray(ref.spectrum_peak_starts)
    chosen = []
    for c, m, sp in picks:
        arank = a_rank_of[np.asarray(ref.spectrum_adduct, np.int64)[sp]]
        few = (np.diff(ps)[sp] < 5).astype(np.int8)
        hsh = RE.h64(np.asarray(ref.spectrum_observation_key)[sp])
        o = np.lexsort((hsh, few, instr.reindex(sp).to_numpy(), arank))
        chosen.append((c, m, int(sp[o[0]])))
    ids = sorted({x[2] for x in chosen})
    r = Ranker(RE.RANKER, threads=threads, log=lambda s_: None)
    vec = {}
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        for i in range(0, len(ids), RE.BATCH):
            b_ids = ids[i:i + RE.BATCH]
            mzs = [np.asarray(ref.peak_mz[ps[j]:ps[j + 1]]) for j in b_ids]
            its = [np.asarray(ref.peak_intensity[ps[j]:ps[j + 1]]) for j in b_ids]
            prec = [float(ref.spectrum_precursor_mz[j]) for j in b_ids]
            add = [adducts[int(ref.spectrum_adduct[j])] for j in b_ids]
            en = [list(map(float, e)) if e is not None else None for e in energy.reindex(b_ids)]
            b = query_batch(mzs, its, prec, add, ["unknown"] * len(b_ids), en)
            e = r.model.encode_spectra(b).float().numpy()
            e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
            for j, v in zip(b_ids, e.astype(np.float16)):
                vec[j] = np.asarray(v, np.float32)
    qv = np.load(SIM67_CACHE / ds / "query_vectors.npy", mmap_mode="r")
    cs = pq.read_table(SIM67_CACHE / ds / "spectra.parquet", columns=["molecule_id", "n_peaks"]).to_pandas()
    ft = pq.read_table(stage.resolve(json.loads((run / f"isomer_rank_{DEFAULT.replace('-', '_')}_nolib" / "record.json").read_text())["input"]["spectra"]),
                       columns=["molecule_id", "adduct"]).to_pandas()
    # the stage's spectra (spectra.parquet's spec) in file order: the file rows of the stage's molecules with a known adduct
    from clean.adducts import norm_adduct
    pos = set(molecules)
    file_row = np.asarray([i for i, (mm, a_) in enumerate(zip(ft.molecule_id, ft.adduct)) if mm in pos and norm_adduct(a_) in stage.ADDUCTS], np.int64)
    rows = []
    for c, m, j in chosen:
        e = vec[j]
        for s_ in S.spec[S.mol == m].to_numpy():
            fr = file_row[s_]
            if cs.n_peaks.iat[fr] <= 0:
                continue
            v = np.asarray(qv[fr], np.float32)
            if not np.isfinite(v).all() or np.linalg.norm(v) == 0:
                continue
            rows.append((c, s_, float((v / np.linalg.norm(v)) @ e), int(ref.spectrum_adduct[j]) == int(S.adduct_code.iat[s_]), j))
    pd.DataFrame(rows, columns=["cand", "spec", "emb_cos", "same_adduct", "ref"]).to_parquet(d / "embedding_replacement.parquet", index=False)
    log(f"[{ds}] {len(need)} answers with their embedded spectrum hidden, {len(chosen)} with a visible spectrum, {len(ids)} embedded "
        f"({time.time() - t0:.0f} s), {len(rows)} items")


def external(a) -> None:
    """The chosen variant's external reading, once: CASMI 2022 transfer and CASMI 2017, board-like (twins hidden), the
    variant at its final cut over the vendor set's library-off order, paired by molecule against the vendor set and the
    default set (each with the rule as it is over its own order); both baselines checked against their recorded places."""
    dev_res = json.loads((OUT / "dev.json").read_text())
    v = a.variant
    cut = float(dev_res["variants"][v]["final_cut"])
    res = {"variant": v, "cut": cut, "datasets": {}}
    for ds in EXTERNAL:
        dm = dataset_molecules(ds)
        mols = sorted(dm.index)
        Rv = Reading(ds, "twins", "vendor", mols)
        Rd = Reading(ds, "twins", "default", mols)
        rr_v = Rv.rr(Rv.places(Rv.promote("a_mean_cos", RULE_CUT), Rv.F.a_mean_cos.to_numpy()))
        rr_d = Rd.rr(Rd.places(Rd.promote("a_mean_cos", RULE_CUT), Rd.F.a_mean_cos.to_numpy()))
        pr, key = variant_promote(Rv, v, cut)
        rr_x = Rv.rr(Rv.places(pr, key))
        # the baselines against their recorded places
        rec_d = dm.reindex(mols)["place_ranker_glacier_fragments_analogues_twins"].fillna(np.inf).to_numpy()
        pm = pd.read_parquet(COMBINED_TREE / ds / VIEW / "per_molecule.parquet")
        pm = pm.set_index("case_id") if "case_id" in pm.columns else pm
        rec_v = pm.reindex(mols)[f"place_{VENDOR.replace('-', '_')}__set_twins"].fillna(np.inf).to_numpy()
        rr_of = lambda pl, R: R.rr(pl)  # noqa: E731
        check = {"default_equal": int((rr_of(rec_d, Rd) == rr_d).sum()), "vendor_equal": int((rr_of(rec_v, Rv) == rr_v).sum()), "molecules": len(mols)}
        d = dm.reindex(mols)
        never = (~d.trained_on & d.reachable & d.no_reference_left).to_numpy()
        ann, pub = d.klass.eq("annotated").to_numpy(), d.klass.eq("pubchem_only").to_numpy()
        refl = ~d.no_reference_left.to_numpy(bool)
        allm = np.ones(len(mols), bool)
        if ds == "casmi2022_transfer":
            strata = [("key row: never seen, no reference spectrum left, annotated answer", never & ann), ("PubChem-only answers of the same stratum", never & pub),
                      ("the whole stratum (never seen, no reference spectrum left)", never), ("whole dataset", allm),
                      ("reference left (twins hidden)", refl), ("reference left, never seen", refl & ~d.trained_on.to_numpy())]
        else:
            strata = [("whole dataset", allm), ("never seen, no reference spectrum left", never), ("the same, annotated answer", never & ann),
                      ("the same, PubChem-only answer", never & pub), ("reference left (twins hidden)", refl)]
        rows = []
        for lab, sel in strata:
            r = {"row": lab, "n": int(sel.sum()), "default": round(float(rr_d[sel].mean()), 4), "vendor": round(float(rr_v[sel].mean()), 4),
                 "variant": round(float(rr_x[sel].mean()), 4)}
            for nm, b in (("vs_default", rr_d), ("vs_vendor", rr_v)):
                dd = rr_x[sel] - b[sel]
                lo, hi = boot(dd)
                r[nm] = {"diff": round(float(dd.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4), "up": int((dd > 0).sum()), "down": int((dd < 0).sum())}
            rows.append(r)
            log(f"[{ds}] {lab:62s} n {r['n']:4d} default {r['default']:.4f} vendor {r['vendor']:.4f} variant {r['variant']:.4f} "
                f"vs default {r['vs_default']['diff']:+.4f} [{r['vs_default']['lo']:+.4f}, {r['vs_default']['hi']:+.4f}] "
                f"vs vendor {r['vs_vendor']['diff']:+.4f} [{r['vs_vendor']['lo']:+.4f}, {r['vs_vendor']['hi']:+.4f}]")
        prom_true = int((pr & Rv.F.answer.to_numpy()).sum())
        prom_wrong = int((pr & ~Rv.F.answer.to_numpy()).sum())
        rp = Rv.promote("a_mean_cos", RULE_CUT)
        res["datasets"][ds] = {"baselines_reproduced": check, "rows": rows,
                               "promotions": {"variant": {"true": prom_true, "wrong": prom_wrong},
                                              "rule": {"true": int((rp & Rv.F.answer.to_numpy()).sum()), "wrong": int((rp & ~Rv.F.answer.to_numpy()).sum())}}}
        log(f"[{ds}] baselines reproduced: {check}; promotions {res['datasets'][ds]['promotions']}")
    key = res["datasets"]["casmi2022_transfer"]["rows"][0]["vs_default"]["diff"]
    refl = next(r for r in res["datasets"]["casmi2022_transfer"]["rows"] if r["row"] == "reference left (twins hidden)")
    res["forecast"] = {"repository_rule": {"low": round(0.409 + 0.26 * key, 4), "high": round(0.409 + 0.57 * key, 4)},
                       "own_estimate_not_the_repository_rule": {
                           "what": "the gain over the vendor set on CASMI 2022 transfer's molecules with a reference left, times 0.16 to 0.19 (the archive's share of the hidden test with a public reference)",
                           "low": round(0.16 * refl["vs_vendor"]["diff"], 4), "high": round(0.19 * refl["vs_vendor"]["diff"], 4)}}
    log(f"forecast: {res['forecast']}")
    (OUT / f"external_{v}.json").write_text(json.dumps(res, indent=1) + "\n")


def guard(a) -> None:
    """The protocol's development guard, read before the external check and never fitted on: GNPS timsTOF stress, the
    molecules the ranker never saw, folds 0 to 4, by the answer's class; the variant at its final cut against the rule
    as it is, both over the default set's library-off order (the vendor set's order is not captured on this dataset;
    the rule does not read the order, only the place of what it does not promote)."""
    dev_res = json.loads((OUT / "dev.json").read_text())
    v = a.variant
    cut = float(dev_res["variants"][v]["final_cut"])
    ds = "gnps_timstof_stress"
    mols = dev_mols(ds, True)
    dm = dataset_molecules(ds).reindex(mols)
    out = {"variant": v, "cut": cut, "order": "the default set's library-off order", "molecules": len(mols), "rows": []}
    for cond in ("twins", "noref"):
        R = Reading(ds, cond, "default", mols)
        rr0 = R.rr(R.places(R.promote("a_mean_cos", RULE_CUT), R.F.a_mean_cos.to_numpy()))
        pr, key = variant_promote(R, v, cut)
        rr1 = R.rr(R.places(pr, key))
        f0, f1 = fires(R, R.promote("a_mean_cos", RULE_CUT)), fires(R, pr)
        refl = ~dm.no_reference_left.to_numpy(bool)
        for klass in ("annotated", "pubchem_only"):
            for lab, sel in (("all", np.ones(len(mols), bool)), ("reference left", refl), ("no reference left", ~refl)):
                sel = sel & dm.klass.eq(klass).to_numpy()
                d = rr1[sel] - rr0[sel]
                lo, hi = boot(d)
                r = {"condition": "board-like" if cond == "twins" else "every reference hidden", "answers": klass, "molecules": lab, "n": int(sel.sum()),
                     "rule": round(float(rr0[sel].mean()), 4), "variant": round(float(rr1[sel].mean()), 4), "diff": round(float(d.mean()), 4),
                     "lo": round(lo, 4), "hi": round(hi, 4), "up": int((d > 0).sum()), "down": int((d < 0).sum()),
                     "fired_rule": int(f0[sel].sum()), "fired_variant": int(f1[sel].sum())}
                out["rows"].append(r)
                log(f"guard {r['condition']:22s} {klass:13s} {lab:18s} n {r['n']:5d} {r['rule']:.4f} -> {r['variant']:.4f} {r['diff']:+.4f} "
                    f"[{lo:+.4f}, {hi:+.4f}] fired {r['fired_rule']} -> {r['fired_variant']}")
    (OUT / f"guard_{v}.json").write_text(json.dumps(out, indent=1) + "\n")


NEW_SET = VENDOR + "-library-entropy"


def write_set(a) -> Path:
    """The vendor set, entry for entry, with the library rule of the variant read (the entropy similarity at the cut
    chosen on the development folds, dev.json's final_cut). No number typed."""
    from pipeline.isomer_rank import weights as W
    from pipeline.isomer_rank.reference import git_commit
    dev_res = json.loads((OUT / "dev.json").read_text())
    v = dev_res["variants"]["c1_mean_entropy"]
    block = {k: x for k, x in json.loads(W.set_file(VENDOR).read_text()).items() if k != "provenance"}
    block["library_similarity"] = "entropy"
    block["library_cutoff"] = float(v["final_cut"])
    block["provenance"] = {
        "written_by": "pipeline/results/isomer_rank/scripts/library_recall.py write-set (no number typed)", "date": time.strftime("%Y-%m-%d"),
        "git_commit": git_commit(), "page": "pipeline/results/isomer_rank/library_recall.md",
        "of": f"{VENDOR}, entry for entry as recorded (its own provenance holds how its weights were fitted)",
        "library_rule": "the library rule with the entropy similarity in place of the cosine (per query spectrum the best over the candidate's "
                        "references under its adduct, the mean over spectra), at the cut at which it fires on no more development molecules "
                        "with every reference hidden than the rule as it is (Enveda natural products, TIMS Bench plant standards, Public natural "
                        f"products never seen; folds 0 to 4); the cut by fold {v['cut_by_fold']}, on all five folds {v['final_cut']}",
        "decision": "a candidate set, not the default (library_recall.md)"}
    path = W.set_file(NEW_SET)
    path.write_text(json.dumps(block, indent=1, ensure_ascii=False) + "\n")
    log(f"wrote {path}")
    return path


def end_to_end(a) -> None:
    """The new set through the ranking stage itself, the library on with the twins hidden (board-like), on the
    reading's inputs and the three checkpoints' cosine caches, against the harness's places of the same variant at the
    same cut over the vendor set's order (the capture, library off), molecule by molecule."""
    from pipeline.isomer_rank import REFERENCE_DIR, stage
    import combined as C
    dev_res = json.loads((OUT / "dev.json").read_text())
    cut = float(dev_res["variants"]["c1_mean_entropy"]["final_cut"])
    res = {}
    for ds in a.datasets:
        run = TREE / ds / VIEW
        o = OUT / "end_to_end" / ds
        if not (o / "ranked.parquet").exists():
            cos = [str(C.MAIN / "build/evaluation_cosines/sim67" / ds), str(C.ENS / "cosines_full/sim50" / ds), str(C.ENS / "cosines_full/final30" / ds)]
            stores = [str(d) for d in C.STORES + [COMBINED_CACHE] if d.is_dir()]
            spectra = json.loads((run / f"isomer_rank_{DEFAULT.replace('-', '_')}_nolib" / "record.json").read_text())["input"]["spectra"]
            stage.run(run / "formula_to_isomer", spectra, o, reference=REFERENCE_DIR, hide=run / "hide_twins.parquet", weights=NEW_SET, cosines=cos,
                      threads=1, processes=a.processes, analogue_reference=REFERENCE_DIR, analogue_hide=run / "hide_noref.parquet", structures=None,
                      simulations=stores, simulation_cache=ROOT / "build" / "glacier" / "cache" / "MH_35eV", log=lambda s_: None)
        import pyarrow.parquet as pq
        from pipeline.evaluation import catalog
        r = pq.read_table(o / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted", "library_cosine"]).to_pandas()
        acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        r = r[[k in acc.get(m, ()) for m, k in zip(r.molecule_id, r.key)]]
        st = r.groupby("molecule_id")["rank"].min()
        mols = dev_mols(ds, False) if ds not in EXTERNAL else sorted(dataset_molecules(ds).index)
        R = Reading(ds, "twins", "vendor", mols)
        pr, key = variant_promote(R, "c1_mean_entropy", cut)
        h = pd.Series(R.places(pr, key), index=mols)
        s_ = st.reindex(mols).fillna(np.inf).to_numpy()
        same = int((R.rr(s_) == R.rr(h.to_numpy())).sum())
        res[ds] = {"molecules": len(mols), "same_reciprocal_rank": same, "mrr_stage": round(float(R.rr(s_).mean()), 4),
                   "mrr_harness": round(float(R.rr(h.to_numpy()).mean()), 4), "stage_record": str(o / "record.json"),
                   "library_seconds": json.loads((o / "record.json").read_text()).get("timing_s", {}).get("library")}
        log(f"[{ds}] end to end: {res[ds]}")
    f = OUT / "end_to_end.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps({**old, **res}, indent=1) + "\n")


def dev_vs_default(a) -> None:
    """The chosen variant's development reading paired against the default set too (its board-like and no-reference
    places of the pubchem-only-share reading), beside the vendor set."""
    per = pd.read_parquet(OUT / "dev_per_molecule.parquet")
    x = per[per.variant == a.variant].copy()
    for ds in x.dataset.unique():
        dm = dataset_molecules(ds)
        sel = x.dataset == ds
        for c, col in (("twins", f"place_{DEFAULT.replace('-', '_')}_twins"), ("noref", f"place_{DEFAULT.replace('-', '_')}_noref")):
            pl = dm.reindex(x.molecule_id[sel])[col].fillna(np.inf).to_numpy()
            reach = dm.reindex(x.molecule_id[sel]).reachable.fillna(False).to_numpy(bool)
            x.loc[sel, f"rr_default_{c}"] = np.where(reach & (pl <= CUT), 1 / np.where(np.isfinite(pl), pl, 1), 0)
    out = {}
    for g, dss in {"Enveda + TIMS Bench": ["enveda_natural_products", "timsbench_plant_standards"], "Public NP never seen": ["public_natural_products"]}.items():
        y = x[x.dataset.isin(dss)]
        for lab, sel, c in (("reference left, board-like", y.reference_left, "twins"), ("all, board-like", y.reference_left | True, "twins"),
                            ("all, every reference hidden", y.reference_left | True, "noref")):
            z = y[sel]
            for base in ("default", "vendor"):
                d = (z[f"rr_{c}"] - z[f"rr_{base}_{c}"]).to_numpy()
                lo, hi = boot(d)
                out[f"{g} | {lab} | vs {base}"] = {"n": len(z), "base": round(float(z[f"rr_{base}_{c}"].mean()), 4), "variant": round(float(z[f"rr_{c}"].mean()), 4),
                                                    "diff": round(float(d.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4)}
                log(f"{g:22s} {lab:30s} vs {base:8s} {out[f'{g} | {lab} | vs {base}']}")
    (OUT / "dev_vs_default.json").write_text(json.dumps(out, indent=1) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("capture")
    c.add_argument("dataset")
    c.add_argument("--processes", type=int, default=2)
    c = sub.add_parser("pairs")
    c.add_argument("datasets", nargs="+")
    sub.add_parser("describe")
    sub.add_parser("dev")
    sub.add_parser("write-set")
    c = sub.add_parser("dev-vs-default")
    c.add_argument("variant")
    c = sub.add_parser("end-to-end")
    c.add_argument("datasets", nargs="+")
    c.add_argument("--processes", type=int, default=2)
    c = sub.add_parser("guard")
    c.add_argument("variant")
    c = sub.add_parser("external")
    c.add_argument("variant")
    c = sub.add_parser("replace")
    c.add_argument("datasets", nargs="+")
    c.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    if a.command == "describe":
        describe(a)
    elif a.command == "dev":
        dev(a)
    elif a.command == "dev-vs-default":
        dev_vs_default(a)
    elif a.command == "write-set":
        write_set(a)
    elif a.command == "end-to-end":
        end_to_end(a)
    elif a.command == "guard":
        guard(a)
    elif a.command == "external":
        external(a)
    elif a.command == "replace":
        for ds in a.datasets:
            replace_embeddings(ds, a.threads)
    elif a.command == "capture":
        capture(a.dataset, a.processes)
    elif a.command == "pairs":
        for ds in a.datasets:
            pairs(ds)


if __name__ == "__main__":
    main()
