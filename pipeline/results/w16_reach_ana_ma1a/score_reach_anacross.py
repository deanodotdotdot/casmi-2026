"""W16-1A Part A (AnaCross): score every dev04 Stage-2 Reach live-pool row with the installed 2-seed F7-AnaCross.

Three stages (the GPU stage is `colab_score_anacross.py`):
  pack      (CPU, 0 CU)  contexts, stores, units and slate jobs of one molecule chunk -> one numeric bundle
                         (`orth_anacross.scoring.save_bundle` layout, allow_pickle=False, with its SHA-256 identity
                         `bundle_digest`) and a reconstruction sidecar (`*_recon.npz` + `*_rows.parquet`);
  local     (CPU)        pack + score on this machine + finalize (benchmark and parity runs);
  finalize  (CPU, 0 CU)  read the z values of every checkpoint, average them with `scoring.ensemble_z` (AGENTS.md
                         spread-ratio calibration), turn them into the exact least-squares potential of every context
                         and write the per-row feature table.

Population: the dev04 molecules (`is_dev04`, folds 0..4) of the four dev datasets and their `noref_live` /
`twins_live` Reach pools (`track2_reach_v2/score_cache/pools`: the pools that `boardsim_ac` and the T15 episodes read).

Contexts (one per molecule, variant and formula of the variant's pool rows). Nodes = the variant's pool rows of that
formula plus the molecule's shortlisted known candidates of that formula (Cond B: the answer removed from the knowns).
The production scorer (`pipeline/orth_anacross/prod_scorer.py`) builds its contexts from the shortlist only; here the
novel rows join their formula's knowns, so a novel's potential is read against the knowns it must beat.

Variants:
  noref_A, noref_B        hidden = the molecule's `hide_noref` spectra
  twins_A, twins_B        hidden = the molecule's `hide_twins` spectra
  noref_B_co072           Tier 3B cluster-out (boardsim `Class3B_cluster`, T15 `cluster_out_072`): noref_B plus every
                          reference structure with Morgan r2 2048 Tanimoto >= 0.72 to the answer added to the exclusion
                          (the `boardsim_ac_data.compute_congener_exclusions(regime="tier3b", tau_cluster=0.72)` rule)
  noref_B_co065           the same at 0.65 (T15 `cluster_out_065`)

Exclusion (strict cross-set exclusion; the same set in every variant except the cluster-out ones): every key and
stereo-free ik14 of the molecule's whole original shortlist (answer included), of every Stage-2 pool row of the
molecule (both modes, both conditions) and of the answer(s). No query candidate, known or generated, is ever a
relative, so the answer can never be a relative, under Cond B either.

`--real-only`: relatives restricted to reference structures with at least one non-enveda-180 spectrum.

Every read goes through the MA-0C `strict_io` guard v2 (dev04 rows only; 0 CASMI; 0 `sealed_1_3`).

    .venv/bin/python -I pipeline/results/w16_reach_ana_ma1a/score_reach_anacross.py pack --chunk 0 --n-chunks 4
    .venv/bin/python -I pipeline/results/w16_reach_ana_ma1a/score_reach_anacross.py local --limit-per-ds 4 --tag bench
    .venv/bin/python -I pipeline/results/w16_reach_ana_ma1a/score_reach_anacross.py finalize --z-dir Z
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.results.w15_ma0c_reach_w13c1 import strict_io  # noqa: E402

strict_io.install_read_guards()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.orth_anacross import common as C  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.orth_anacross import scoring as SC  # noqa: E402
from pipeline.orth_anacross.contexts import Builder, potentials  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
OUT_DIR = OUT / "w16_reach_ana_ma1a"
ANA_DIR = INPUTS / "orth_anacross"
CKPTS = [ANA_DIR / "anacross_seed1.pt", ANA_DIR / "anacross_seed2.pt"]
REF_STRUCTS = ANA_DIR / "ref_structs_v1.parquet"
REF_META = ANA_DIR / "ref_meta.npz"
POOLS_DIR = INPUTS / "track2_reach_v2" / "score_cache" / "pools"
CUBE = INPUTS / "dev04_cube"
DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
VARIANTS: tuple[str, ...] = ("noref_A", "noref_B", "noref_B_co072", "noref_B_co065", "twins_A", "twins_B")
CO_TAU = {"noref_B_co072": 0.72, "noref_B_co065": 0.65}
POPULATION = "w16_reach_pools"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def spectra_path(ds: str) -> Path:
    return INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"


def hide_path(ds: str, mode: str) -> Path:
    return INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"


def split_variant(var: str) -> tuple[str, str]:
    parts = var.split("_")
    return parts[0], parts[1]


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(known rows of the dev04 cube: shortlist + answers, live pool rows) of the dev04 molecules."""
    pairs = strict_io.dev04_pairs()
    b = pq.read_table(CUBE / "base_candidates.parquet",
                      columns=["dataset", "molecule_id", "key", "smiles", "formula_key", "in_shortlist", "is_answer"]).to_pandas()
    b["molecule_id"] = b["molecule_id"].astype(str)
    b = b[[(d, m) in pairs for d, m in zip(b["dataset"], b["molecule_id"])]]
    b = b[b["in_shortlist"].astype(bool) | b["is_answer"].astype(bool)]
    frames = []
    for ds in DATASETS:
        ids = {m for d, m in pairs if d == ds}
        for mode in ("noref", "twins"):
            t = pq.read_table(POOLS_DIR / f"{ds}_{mode}_live.parquet",
                              columns=["molecule_id", "condition", "key", "smiles", "formula_key"]).to_pandas()
            t["molecule_id"] = t["molecule_id"].astype(str)
            t = t[t["molecule_id"].isin(ids)]
            t.insert(0, "dataset", ds)
            t["mode"] = mode
            frames.append(t)
    p = pd.concat(frames, ignore_index=True)
    p = p[p["smiles"].astype(str).str.len() > 0].reset_index(drop=True)
    p["formula_key"] = p["formula_key"].astype(str)
    b["formula_key"] = b["formula_key"].astype(str)
    return b.reset_index(drop=True), p


def select_molecules(pool: pd.DataFrame, *, limit_per_ds: int | None, chunk: int | None, n_chunks: int) -> list[tuple[str, str]]:
    mols = sorted(set(zip(pool["dataset"], pool["molecule_id"])))
    if limit_per_ds:
        return [x for ds in DATASETS for x in [m for m in mols if m[0] == ds][:limit_per_ds]]
    if chunk is None:
        return mols
    # Balanced by pool rows, deterministic: molecules in sorted order dealt to the lightest chunk.
    sizes = pool.groupby(["dataset", "molecule_id"]).size().to_dict()
    loads = [0] * n_chunks
    owner: dict[tuple[str, str], int] = {}
    for m in sorted(mols, key=lambda x: (-sizes[x], x)):
        j = int(np.argmin(loads))
        owner[m] = j
        loads[j] += sizes[m]
    return [m for m in mols if owner[m] == chunk]


def congener_names(rs, fp_answer: np.ndarray, t_min: float) -> set[str]:
    """Keys and ik14s of reference structures with Morgan r2 2048 Tanimoto >= t_min to one packed answer fingerprint."""
    inter = np.bitwise_count(rs.fp & fp_answer[None, :]).sum(-1, dtype=np.int64)
    pa_ = int(np.bitwise_count(fp_answer).sum())
    union = rs.pop + pa_ - inter
    t = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    rows = np.flatnonzero(t >= t_min)
    return {str(k) for k in rs.keys[rows]} | {str(k) for k in rs.ik14[rows] if k}


# ----------------------------------------------------------------------------- pack


def pack(mols: Sequence[tuple[str, str]], known: pd.DataFrame, pool: pd.DataFrame, *, variants: Sequence[str],
         real_only: bool, n_proc: int) -> dict[str, Any]:
    """Builder with every context of `mols` x `variants`, its stores, units and jobs, plus the reconstruction tables."""
    t0 = time.time()
    tm: dict[str, float] = {}
    ms = set(mols)
    known = known[[x in ms for x in zip(known["dataset"], known["molecule_id"])]]
    pool = pool[[x in ms for x in zip(pool["dataset"], pool["molecule_id"])]]
    cache: dict[str, Any] = {}
    from pipeline.isomer_rank import REFERENCE_DIR
    from pipeline.isomer_rank.reference import Reference

    t = time.time()
    reference = Reference(REFERENCE_DIR)
    ref_side = PS.load_reference_side(cache, reference, REF_STRUCTS, REF_META, log=_log)
    rs, rsp = ref_side["rs"], ref_side["rsp"]
    allowed = ref_side["allowed"].copy()
    if real_only:
        nonr = np.array([k >= 0 and not rsp.e180_only(int(k)) for k in ref_side["ref_kidx"]], bool)
        allowed &= nonr
        _log(f"real-only relatives: {int(allowed.sum()):,} of {int(ref_side['allowed'].sum()):,} allowed structures")
    tm["reference"] = round(time.time() - t, 1)

    t = time.time()
    qspecs_of: dict[tuple[str, str], list] = {}
    hides: dict[tuple[str, str, str], np.ndarray] = {}
    for ds in DATASETS:
        ids = [m for d, m in mols if d == ds]
        if not ids:
            continue
        cache.pop("query_key", None)
        for m, recs in PS.read_query_spectra(cache, spectra_path(ds), ids).items():
            qspecs_of[(ds, m)] = recs
        for mode in ("noref", "twins"):
            h, _ = PS.read_hides({}, hide_path(ds, mode), reference, ids)
            for m, v in h.items():
                hides[(ds, mode, m)] = v
    tm["inputs"] = round(time.time() - t, 1)

    t = time.time()
    sl = known[known["in_shortlist"].astype(bool)]
    all_smiles = sorted(set(known["smiles"].astype(str)) | set(pool["smiles"].astype(str)))
    cand_chem = PS.candidate_chemistry(cache, all_smiles, n_proc)
    rec_of: dict[str, dict] = {}
    for s in all_smiles:
        r = cand_chem.get(s)
        if r is not None:
            rec_of.setdefault(r["smiles"], r)
    node_smiles = np.array(sorted(rec_of), dtype=object)
    node_of = {s: i for i, s in enumerate(node_smiles)}
    nc = C.ChemTable([rec_of[s] for s in node_smiles])

    def node(s: str) -> int:
        r = cand_chem.get(str(s))
        return node_of[r["smiles"]] if r is not None else -1

    tm["chemistry"] = round(time.time() - t, 1)
    _log(f"{len(mols):,} molecules; {len(all_smiles):,} SMILES -> {len(node_smiles):,} stereo-free nodes "
         f"({tm['chemistry']} s)")
    B = Builder(rs, rsp, ref_side["ref_kidx"], allowed, nc, node_smiles, n_proc)
    qspecs: list[dict[str, Any]] = []
    spec_ids: dict[tuple[str, str], list[int]] = {}
    ctx_meta: list[dict[str, Any]] = []
    empty = np.zeros(0, np.int64)
    sl_by = {k: g for k, g in sl.groupby(["dataset", "molecule_id"], sort=False)}
    ans_by = {k: g for k, g in known[known["is_answer"].astype(bool)].groupby(["dataset", "molecule_id"], sort=False)}
    pool_by = {k: g for k, g in pool.groupby(["dataset", "molecule_id"], sort=False)}
    n_co = {v: 0 for v in CO_TAU}
    t = time.time()
    for mi, (ds, mid) in enumerate(mols):
        specs = qspecs_of.get((ds, mid), [])
        if not specs:
            continue
        spec_ids[(ds, mid)] = list(range(len(qspecs), len(qspecs) + len(specs)))
        qspecs += specs
        kn = sl_by.get((ds, mid), sl.iloc[:0])
        an = ans_by.get((ds, mid), known.iloc[:0])
        pl = pool_by[(ds, mid)]
        kn_nodes = np.array([node(s) for s in kn["smiles"].astype(str)], np.int64)
        pl_nodes = np.array([node(s) for s in pl["smiles"].astype(str)], np.int64)
        an_nodes = [node(s) for s in an["smiles"].astype(str)]
        tkeys = set(an["key"].astype(str))
        names = (set(kn["key"].astype(str)) | set(pl["key"].astype(str)) | tkeys
                 | {nc.ik14[n] for n in np.r_[kn_nodes, pl_nodes, np.asarray(an_nodes, np.int64)] if n >= 0 and nc.ik14[n]})
        excl = frozenset(x for x in names if x)
        excl_by: dict[str, frozenset] = {}
        for var, tau in CO_TAU.items():
            if var in variants:
                co: set[str] = set()
                for n in an_nodes:
                    if n >= 0:
                        co |= congener_names(rs, nc.fp["fp2"][n], tau)
                excl_by[var] = frozenset(excl | co)
                n_co[var] += len(co)
        kn_ans = kn["key"].astype(str).isin(tkeys).to_numpy()
        kn_fk = kn["formula_key"].astype(str).to_numpy()
        for var in variants:
            mode, cond = split_variant(var)
            pv = pl[(pl["mode"] == mode) & (pl["condition"].astype(str) == cond)]
            if pv.empty:
                continue
            hidden = hides.get((ds, mode, mid), empty)
            ex = excl_by.get(var, excl)
            pv_nodes = np.array([node(s) for s in pv["smiles"].astype(str)], np.int64)
            pv_fk = pv["formula_key"].astype(str).to_numpy()
            for f in sorted(set(pv_fk.tolist())):
                nov = set(pv_nodes[(pv_fk == f) & (pv_nodes >= 0)].tolist())
                km = (kn_fk == f) & (kn_nodes >= 0) & ((~kn_ans) if cond == "B" else True)
                kno = set(kn_nodes[km].tolist())
                nodes = sorted(nov | kno)
                if len(nodes) < 2 or not nov:
                    continue
                ci = B.add_context(var, nodes, ex, hidden, [spec_ids[(ds, mid)]],
                                   {"novel_nodes": sorted(nov), "known_nodes": sorted(kno)})
                ctx_meta.append({"ci": ci, "ds": ds, "mid": mid, "variant": var, "formula_key": f})
        if (mi + 1) % 100 == 0:
            _log(f"  contexts {mi + 1}/{len(mols)}: {len(B.contexts):,} contexts, {len(B.jobs):,} jobs "
                 f"({time.time() - t:.0f} s, search {B.search_seconds:.0f} s, RSS {_rss_gb():.2f} GB)")
    tm["contexts"] = round(time.time() - t, 1)
    _log(f"{len(B.contexts):,} contexts, {len(B.jobs):,} jobs, {len(B.units):,} units ({tm['contexts']} s)")
    t = time.time()
    st, sinfo = B.stores(qspecs, chem_cache=ref_side["rel_chem"])
    uq, uc, ju = B.unit_arrays()
    tm["stores"] = round(time.time() - t, 1)
    _log(f"stores built ({tm['stores']} s): {json.dumps(sinfo)}; RSS {_rss_gb():.2f} GB")

    # Reconstruction tables (numeric / string arrays only).
    ptr_n, nodes_flat, nov_flat, kno_flat, nrel_flat, e180_flat = [0], [], [], [], [], []
    sptr, slate_ptr, slate_mem = [0], [0], []
    for m in ctx_meta:
        c = B.contexts[m["ci"]]
        nset, kset = set(c["novel_nodes"]), set(c["known_nodes"])
        for n, cr in zip(c["nodes"], c["cand_rows"]):
            rl = B.cand_rows[cr][1]
            nodes_flat.append(n)
            nov_flat.append(n in nset)
            kno_flat.append(n in kset)
            nrel_flat.append(len(rl))
            top = rl[:C.M_REL]
            e180_flat.append(float(np.mean([B.rel_rows[e][4] for e in top])) if top else np.nan)
        ptr_n.append(len(nodes_flat))
        for s in c["slates"]:
            slate_mem.extend(int(x) for x in s)
            slate_ptr.append(len(slate_mem))
        sptr.append(len(slate_ptr) - 1)
    ci_of = {m["ci"]: i for i, m in enumerate(ctx_meta)}
    refs = np.array([(ci_of.get(ci, -1), qi, si, m) for ci, qi, si, m in B.refs], np.int64).reshape(-1, 4)
    recon = {
        "ctx_variant": np.array([m["variant"] for m in ctx_meta], dtype=str),
        "ctx_dataset": np.array([m["ds"] for m in ctx_meta], dtype=str),
        "ctx_molecule_id": np.array([m["mid"] for m in ctx_meta], dtype=str),
        "ctx_formula_key": np.array([m["formula_key"] for m in ctx_meta], dtype=str),
        "ctx_node_ptr": np.asarray(ptr_n, np.int64), "ctx_nodes": np.asarray(nodes_flat, np.int64),
        "ctx_node_is_novel": np.asarray(nov_flat, bool), "ctx_node_is_known": np.asarray(kno_flat, bool),
        "ctx_node_n_relatives": np.asarray(nrel_flat, np.int64), "ctx_node_e180_share": np.asarray(e180_flat, np.float64),
        "ctx_slate_ptr": np.asarray(sptr, np.int64), "slate_ptr": np.asarray(slate_ptr, np.int64),
        "slate_members": np.asarray(slate_mem, np.int64), "ctx_n_spectra": np.array(
            [len(B.contexts[m["ci"]]["queries"][0]) for m in ctx_meta], np.int64),
        "refs": refs, "node_smiles": np.asarray(node_smiles, dtype=str),
    }
    # Pool rows of the packed variants, mapped to their stereo-free node.
    pv_all = []
    for var in variants:
        mode, cond = split_variant(var)
        pv = pool[(pool["mode"] == mode) & (pool["condition"].astype(str) == cond)].copy()
        pv["variant"] = var
        pv_all.append(pv)
    rows = pd.concat(pv_all, ignore_index=True).drop(columns=["mode"])
    rows["node"] = [node(s) for s in rows["smiles"].astype(str)]
    kkeys = pd.DataFrame({"dataset": sl["dataset"].to_numpy(), "molecule_id": sl["molecule_id"].to_numpy(),
                          "key": sl["key"].astype(str).to_numpy(), "formula_key": sl["formula_key"].astype(str).to_numpy(),
                          "node": [node(s) for s in sl["smiles"].astype(str)]})
    info = {"molecules": len(mols), "molecules_with_spectra": len(spec_ids), "contexts": len(ctx_meta),
            "jobs": int(len(ju)), "units": int(len(uq)), "stores": sinfo, "timing_s": tm,
            "congener_names_added": n_co, "real_only": bool(real_only), "variants": list(variants),
            "reference_allowed_structures": int(allowed.sum()), "peak_rss_gb": round(_rss_gb(), 2),
            "pack_seconds": round(time.time() - t0, 1)}
    return {"stores": st, "uq": uq, "uc": uc, "ju": ju, "recon": recon, "rows": rows, "known_keys": kkeys, "info": info}


def recon_digest(recon: dict[str, np.ndarray], rows: pd.DataFrame, known_keys: pd.DataFrame) -> str:
    """SHA-256 over every reconstruction sidecar: the recon arrays AND the pool-row and known-key tables. The bundle
    digest includes it, so finalize can reject a stale, reordered or mismatched sidecar (fail closed)."""
    h = hashlib.sha256()
    for k in sorted(recon):
        SC._hash_array(h, k, recon[k])
    for name, df in (("rows", rows), ("known_keys", known_keys)):
        h.update(f"{name}:{','.join(map(str, df.columns))}:{len(df)}".encode())
        SC._hash_array(h, name, pd.util.hash_pandas_object(df, index=False).to_numpy())
    return h.hexdigest()


def load_sidecars(stem: Path) -> tuple[dict[str, np.ndarray], pd.DataFrame, pd.DataFrame]:
    recon = dict(np.load(Path(f"{stem}_recon.npz"), allow_pickle=False))
    rows = pq.read_table(Path(f"{stem}_rows.parquet")).to_pandas()
    kk = pq.read_table(Path(f"{stem}_known_keys.parquet")).to_pandas()
    return recon, rows, kk


def verified_sidecars(stem: Path, expected: str) -> tuple[dict[str, np.ndarray], pd.DataFrame, pd.DataFrame]:
    """The sidecars of `stem`, only if their recomputed digest equals the bundle's recon digest."""
    recon, rows, kk = load_sidecars(stem)
    got = recon_digest(recon, rows, kk)
    if got != expected:
        raise ValueError(f"{stem}: reconstruction sidecar digest {got[:16]} != bundle recon_digest {expected[:16]}; refusing")
    return recon, rows, kk


def save_pack(p: dict[str, Any], stem: Path) -> dict[str, Any]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    rd = recon_digest(p["recon"], p["rows"], p["known_keys"])
    dig = SC.bundle_digest(POPULATION, len(p["ju"]), p["uq"], p["uc"], p["ju"], p["stores"], recon_digest=rd)
    arrs: dict[str, np.ndarray] = {}
    for name, pre in SC.STORE_PREFIX.items():
        for k, v in getattr(p["stores"], name).items():
            arrs[pre + k] = np.asarray(v)
    arrs.update({"unit_q": np.asarray(p["uq"], np.int64), "unit_c": np.asarray(p["uc"], np.int64),
                 "job_units": np.asarray(p["ju"], np.int64),
                 "x__n_real_jobs": np.array([len(p["ju"])], np.int64), "x__population": np.array([POPULATION]),
                 "x__bundle_digest": np.array([dig]), "x__recon_digest": np.array([rd])})
    bundle = Path(f"{stem}_bundle.npz")
    np.savez_compressed(bundle, **arrs)
    np.savez_compressed(Path(f"{stem}_recon.npz"), **p["recon"])
    pq.write_table(pa.Table.from_pandas(p["rows"], preserve_index=False), Path(f"{stem}_rows.parquet"))
    pq.write_table(pa.Table.from_pandas(p["known_keys"], preserve_index=False), Path(f"{stem}_known_keys.parquet"))
    ident = SC.bundle_identity(bundle)  # re-read and verify the digest against the saved arrays
    assert ident["bundle_digest"] == dig
    verified_sidecars(stem, rd)  # the written sidecars must round-trip to the same digest
    return {"bundle": str(bundle), "bundle_bytes": bundle.stat().st_size, "bundle_sha256": sha256_file(bundle),
            "bundle_digest": dig, "recon_digest": rd, "recon": f"{stem}_recon.npz", "rows": f"{stem}_rows.parquet"}


# ----------------------------------------------------------------------------- finalize


class _Recon:
    """The `refs` / `contexts` view of a reconstruction sidecar that `contexts.potentials` reads."""

    def __init__(self, r: dict[str, np.ndarray]) -> None:
        self.r = r
        self.refs = [tuple(int(x) for x in row) for row in r["refs"]]
        self.contexts = []
        sp, slp, mem = r["ctx_slate_ptr"], r["slate_ptr"], r["slate_members"]
        for i in range(len(r["ctx_variant"])):
            a, b = int(r["ctx_node_ptr"][i]), int(r["ctx_node_ptr"][i + 1])
            slates = [mem[slp[j]:slp[j + 1]] for j in range(int(sp[i]), int(sp[i + 1]))]
            self.contexts.append({"nodes": r["ctx_nodes"][a:b].tolist(), "slates": slates,
                                  "queries": [list(range(int(r["ctx_n_spectra"][i])))]})


def finalize(recon: dict[str, np.ndarray], rows: pd.DataFrame, z: np.ndarray,
             known_keys: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per pool row of every variant: raw potential, coverage, context known max potential, relatives;
    per known node of every context: its potential, so a record's own top-25 knowns can be compared)."""
    R = _Recon(recon)
    pots = potentials(R, z, list(range(len(R.contexts))))
    rec, krec = [], []
    ns = recon["node_smiles"]
    for i in range(len(R.contexts)):
        a, b = int(recon["ctx_node_ptr"][i]), int(recon["ctx_node_ptr"][i + 1])
        ph = pots[i][0]
        ok = bool(np.all(np.isfinite(ph)) and float(np.std(ph)) > PS.STD_EPS)
        kn = recon["ctx_node_is_known"][a:b]
        kmax = float(np.max(ph[kn])) if (ok and kn.any()) else np.nan
        nov = recon["ctx_node_is_novel"][a:b]
        for j in np.flatnonzero(kn):
            krec.append((str(recon["ctx_dataset"][i]), str(recon["ctx_molecule_id"][i]), str(recon["ctx_variant"][i]),
                         str(recon["ctx_formula_key"][i]), int(recon["ctx_nodes"][a + j]),
                         float(ph[j]) if ok else np.nan))
        for j in np.flatnonzero(nov):
            rec.append((str(recon["ctx_dataset"][i]), str(recon["ctx_molecule_id"][i]), str(recon["ctx_variant"][i]),
                        int(recon["ctx_nodes"][a + j]), float(ph[j]) if ok else np.nan, ok, b - a, int(kn.sum()), kmax,
                        int(recon["ctx_node_n_relatives"][a + j]), float(recon["ctx_node_e180_share"][a + j])))
    df = pd.DataFrame(rec, columns=["dataset", "molecule_id", "variant", "node", "pot", "covered", "ctx_n_nodes",
                                    "ctx_n_known", "ctx_known_max_pot", "n_relatives", "e180_rel_share"])
    df = df.drop_duplicates(["dataset", "molecule_id", "variant", "node"])
    out = rows.merge(df, on=["dataset", "molecule_id", "variant", "node"], how="left")
    out["covered"] = out["covered"].fillna(False).astype(bool)
    out["node_smiles"] = [str(ns[n]) if n >= 0 else "" for n in out["node"]]
    kdf = pd.DataFrame(krec, columns=["dataset", "molecule_id", "variant", "formula_key", "node", "pot"])
    if known_keys is not None:  # one row per shortlisted known key of the context's formula
        kdf = kdf.merge(known_keys, on=["dataset", "molecule_id", "formula_key", "node"], how="inner")
    return out, kdf


def load_z(files: Sequence[Path], digest: str, n_jobs: int, K: int) -> np.ndarray:
    """One checkpoint's z [n_jobs, K] from its shard files (each carrying the bundle digest and its job range)."""
    z = np.full((n_jobs, K), np.nan, np.float32)
    seen = np.zeros(n_jobs, bool)
    for f in files:
        with np.load(f, allow_pickle=False) as d:
            if str(d["bundle_digest"][0]) != digest:
                raise ValueError(f"{f}: bundle digest mismatch")
            a, b = int(d["job_lo"][0]), int(d["job_hi"][0])
            zz = d["z"]
            z[a:b, :zz.shape[1]] = zz
            seen[a:b] = True
    if not seen.all():
        raise ValueError(f"z shards cover {int(seen.sum())} of {n_jobs} jobs")
    return z


def score_local(bundle: Path, out_dir: Path, threads: int) -> list[Path]:
    """Score a bundle on this machine with the same sharded remote code (CPU, float32)."""
    from pipeline.results.w16_reach_ana_ma1a import colab_score_anacross as CS

    CS.remote_main([bundle], [Path(p) for p in CKPTS], out_dir, batch_units=512, workers=0, shard_jobs=10**9,
                   blind_jobs=500, threads=threads)
    return sorted(out_dir.glob("*.npz"))


def run_finalize(stems: Sequence[Path], z_dir: Path, out_pq: Path, receipt_path: Path, extra: dict[str, Any]) -> None:
    """Ensemble the checkpoints over ALL chunks (one spread per checkpoint), then potentials per chunk."""
    per_chunk = []
    for stem in stems:
        ident = SC.bundle_identity(Path(f"{stem}_bundle.npz"))
        ju = ident["job_units"]
        dig = ident["bundle_digest"]
        rd = str(ident["recon_digest"])
        verified_sidecars(stem, rd)  # fail closed before any score is read
        zs = [load_z(sorted(z_dir.glob(f"{dig[:16]}_ck{i}_*.npz")), dig, len(ju), ju.shape[1]) for i in range(len(CKPTS))]
        per_chunk.append((stem, dig, zs, rd))
    # One spread per checkpoint over every job of every chunk (scoring.ensemble_z: rescale only when the max / min
    # spread ratio exceeds 1.25), then the same scales and mean applied chunk by chunk.
    zcat = [np.concatenate([c[2][i].ravel() for c in per_chunk]).reshape(-1, 1) for i in range(len(CKPTS))]
    _, _, ens = SC.ensemble_z(zcat)
    scales = ens.get("scales", [1.0] * len(CKPTS))
    frames, kframes = [], []
    for stem, dig, zs, rd in per_chunk:
        # Both checkpoints share the NaN padding (same job_units), so the mean keeps padding as NaN.
        z = np.mean(np.stack([zz.astype(np.float64) * float(s) for zz, s in zip(zs, scales)]), axis=0)
        recon, rows, kk = verified_sidecars(stem, rd)
        f_n, f_k = finalize(recon, rows, z, kk)
        frames.append(f_n)
        kframes.append(f_k)
    out = pd.concat(frames, ignore_index=True)
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(out, preserve_index=False), out_pq)
    known_pq = out_pq.with_name(out_pq.stem + "_known.parquet")
    pq.write_table(pa.Table.from_pandas(pd.concat(kframes, ignore_index=True), preserve_index=False), known_pq)
    rec = {"schema_version": "w16_reach_anacross_scores/v2", "ensemble": ens, "chunks": [str(s) for s in stems],
           "bundle_digests": [c[1] for c in per_chunk], "recon_digests": [c[3] for c in per_chunk], "rows": int(len(out)), "rows_covered": int(out["covered"].sum()),
           "rows_by_variant": out.groupby("variant").size().to_dict(),
           "covered_by_variant": out.groupby("variant")["covered"].mean().round(4).to_dict(),
           "path": str(out_pq), "size_bytes": out_pq.stat().st_size, "sha256": sha256_file(out_pq),
           "known_path": str(known_pq), "known_sha256": sha256_file(known_pq),
           "checkpoints": [{"path": str(p), "sha256": sha256_file(p)} for p in CKPTS],
           "ref_structs_sha256": sha256_file(REF_STRUCTS), "ref_meta_sha256": sha256_file(REF_META), **extra,
           **strict_io.lock_receipt()}
    receipt_path.write_text(json.dumps(rec, indent=2, default=str) + "\n", encoding="utf-8")
    _log(f"finalized {len(out):,} rows ({int(out['covered'].sum()):,} covered) -> {out_pq}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pack", "local", "finalize"))
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--n-chunks", type=int, default=4)
    ap.add_argument("--limit-per-ds", type=int, default=0, help="benchmark: first N molecules per dataset")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--real-only", action="store_true")
    ap.add_argument("--n-proc", type=int, default=6)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--z-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    t0 = time.time()
    pack_dir = OUT_DIR / "ana_packs" / args.tag
    if args.cmd in ("pack", "local"):
        known, pool = load_inputs()
        mols = select_molecules(pool, limit_per_ds=args.limit_per_ds or None, chunk=args.chunk, n_chunks=args.n_chunks)
        name = f"chunk{args.chunk}of{args.n_chunks}" if args.chunk is not None else ("sample" if args.limit_per_ds else "all")
        p = pack(mols, known, pool, variants=args.variants, real_only=args.real_only, n_proc=args.n_proc)
        saved = save_pack(p, pack_dir / name)
        rec = {"schema_version": "w16_reach_anacross_pack/v1", "tag": args.tag, "name": name, **p["info"], **saved,
               "elapsed_seconds": round(time.time() - t0, 1), **strict_io.lock_receipt()}
        (pack_dir / f"{name}_pack_receipt.json").write_text(json.dumps(rec, indent=2, default=str) + "\n")
        _log(json.dumps({k: rec[k] for k in ("molecules", "contexts", "jobs", "units", "bundle_bytes", "peak_rss_gb",
                                              "pack_seconds")}))
        if args.cmd == "local":
            z_dir = pack_dir / f"{name}_z_local"
            t = time.time()
            score_local(Path(saved["bundle"]), z_dir, args.threads)
            secs = time.time() - t
            run_finalize([pack_dir / name], z_dir, pack_dir / f"{name}_features.parquet",
                         RES_DIR / f"reach_anacross_receipt_{args.tag}_{name}.json",
                         {"local_scoring_seconds": round(secs, 1), "pack": rec,
                          "job_ckpt_per_second": round(len(p["ju"]) * len(CKPTS) / max(secs, 1e-9), 2)})
        return 0
    stems = sorted({Path(str(f)[: -len("_bundle.npz")]) for f in pack_dir.glob("*_bundle.npz")})
    run_finalize(stems, args.z_dir, OUT_DIR / f"reach_anacross_scores_{args.tag}.parquet",
                 RES_DIR / f"reach_anacross_receipt_{args.tag}.json", {})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
