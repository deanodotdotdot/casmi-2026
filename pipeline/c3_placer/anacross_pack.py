"""F7-AnaCross potentials for the placer's candidate sets: pack (CPU) -> score (GPU or CPU) -> finalize (CPU).

Adapted from the W16-1A Reach AnaCross packer (branch w16-reach-ana-ma1a, `score_reach_anacross.py`) and the
production scorer (`pipeline/orth_anacross/prod_scorer.py`); the scoring kernels are the shipped ones
(`orth_anacross.contexts.Builder`, `orth_anacross.scoring`).

Contexts: one per (episode, formula group of the episode's candidate set with >= 2 stereo-free nodes). The nodes are
the episode's own candidates (known rivals and generated rows), so every potential in one episode is read against the
same rivals the placer compares.

Exclusion (strict cross-set; nothing of the query is ever a relative):
  every key and stereo-free ik14 of the molecule's whole original shortlist (answer included), every candidate of
  the episode, every answer key and every deleted key; for `B_tier3b` additionally every reference structure with
  Morgan r2 2048 Tanimoto >= 0.72 to an answer (the boardsim Tier 3B rule). Hidden spectra: the condition's hide file
  (`hide_twins` for A_twins, `hide_noref` otherwise).

The bundle carries the `orth_anacross` SHA-256 identity (`bundle_digest`); saved z values are loaded only against it.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

POPULATION = "w16_c3_placer_sets"
TAU_TIER3B = 0.72


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def congener_names(rs, fp_answer: np.ndarray, t_min: float) -> set[str]:
    """Keys and ik14s of reference structures with Morgan r2 2048 Tanimoto >= t_min to one packed fingerprint."""
    inter = np.bitwise_count(rs.fp & fp_answer[None, :]).sum(-1, dtype=np.int64)
    pa_ = int(np.bitwise_count(fp_answer).sum())
    union = rs.pop + pa_ - inter
    t = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    rows = np.flatnonzero(t >= t_min)
    return {str(k) for k in rs.keys[rows]} | {str(k) for k in rs.ik14[rows] if k}


def pack(queries: pd.DataFrame, cands: pd.DataFrame, *, shortlist_keys: Mapping[tuple[str, str], set[str]],
         answer_smiles: Mapping[tuple[str, str], Sequence[str]], spectra_of: Mapping[str, Path],
         hide_of: Mapping[tuple[str, str], Path], stem: Path, n_proc: int = 4, reference=None, ref_structs=None,
         ref_meta=None, log: Callable = _log, cache: dict | None = None) -> dict[str, Any]:
    from pipeline.orth_anacross import common as C
    from pipeline.orth_anacross import prod_scorer as PS
    from pipeline.orth_anacross import scoring as SC
    from pipeline.orth_anacross.contexts import Builder

    t0 = time.time()
    cache = {} if cache is None else cache  # the live stage passes the production scorer's cache (reference side, chemistry)
    if reference is None:
        from pipeline.isomer_rank import REFERENCE_DIR
        from pipeline.isomer_rank.reference import Reference

        reference = Reference(REFERENCE_DIR)
    ref_side = PS.load_reference_side(cache, reference, ref_structs, ref_meta, log=log)
    rs = ref_side["rs"]
    mols = sorted(set(zip(queries["dataset"].astype(str), queries["molecule_id"].astype(str))))
    qspecs_of: dict[tuple[str, str], list] = {}
    hides: dict[tuple[str, str, str], np.ndarray] = {}
    for ds in sorted({d for d, _ in mols}):
        ids = [m for d, m in mols if d == ds]
        cache.pop("query_key", None)
        for m, recs in PS.read_query_spectra(cache, spectra_of[ds], ids).items():
            qspecs_of[(ds, m)] = recs
        for mode in ("noref", "twins"):
            hp = hide_of.get((ds, mode))
            if hp is None:
                continue
            h, _ = PS.read_hides({}, hp, reference, ids)
            for m, v in h.items():
                hides[(ds, mode, m)] = v
    smiles = sorted(set(cands["smiles"].astype(str)) | {s for v in answer_smiles.values() for s in v})
    cand_chem = PS.candidate_chemistry(cache, smiles, n_proc)
    rec_of: dict[str, dict] = {}
    for s in smiles:
        r = cand_chem.get(s)
        if r is not None:
            rec_of.setdefault(r["smiles"], r)
    node_smiles = np.array(sorted(rec_of), dtype=object)
    node_of = {s: i for i, s in enumerate(node_smiles)}
    nc = C.ChemTable([rec_of[s] for s in node_smiles])

    def node(s: str) -> int:
        r = cand_chem.get(str(s))
        return node_of[r["smiles"]] if r is not None else -1

    B = Builder(rs, ref_side["rsp"], ref_side["ref_kidx"], ref_side["allowed"], nc, node_smiles, n_proc)
    qspecs: list[dict[str, Any]] = []
    spec_ids: dict[tuple[str, str], list[int]] = {}
    ctx_meta: list[dict[str, Any]] = []
    co_cache: dict[tuple[str, str], frozenset] = {}
    by = {k: g for k, g in cands.groupby("episode_id", sort=False)}
    empty = np.zeros(0, np.int64)
    for q in queries.itertuples(index=False):
        ds, mid, cond = str(q.dataset), str(q.molecule_id), str(q.condition)
        specs = qspecs_of.get((ds, mid), [])
        g = by.get(q.episode_id)
        if not specs or g is None:
            continue
        if (ds, mid) not in spec_ids:
            spec_ids[(ds, mid)] = list(range(len(qspecs), len(qspecs) + len(specs)))
            qspecs += specs
        nodes = np.array([node(s) for s in g["smiles"].astype(str)], np.int64)
        truth = set(json.loads(q.truth_json))
        names = (set(g["key"].astype(str)) | set(shortlist_keys.get((ds, mid), set())) | truth
                 | set(json.loads(q.excluded_json)) | {nc.ik14[n] for n in nodes if n >= 0 and nc.ik14[n]})
        ans_nodes = [node(s) for s in answer_smiles.get((ds, mid), [])]
        names |= {nc.ik14[n] for n in ans_nodes if n >= 0 and nc.ik14[n]}
        if cond == "B_tier3b":
            if (ds, mid) not in co_cache:
                if not any(n >= 0 for n in ans_nodes):
                    raise ValueError(f"{ds}:{mid}: no parsable answer structure; the Tier 3B congener exclusion is "
                                     "impossible (pass every answer form, tautomers included, in answer_smiles)")
                co: set[str] = set()
                for n in ans_nodes:
                    if n >= 0:
                        co |= congener_names(rs, nc.fp["fp2"][n], TAU_TIER3B)
                co_cache[(ds, mid)] = frozenset(co)
            names |= co_cache[(ds, mid)]
        excl = frozenset(x for x in names if x)
        hidden = hides.get((ds, "twins" if cond == "A_twins" else "noref", mid), empty)
        fks = g["formula_key"].astype(str).to_numpy()
        for f in sorted(set(fks.tolist())):
            nn = sorted(set(nodes[(fks == f) & (nodes >= 0)].tolist()))
            if len(nn) < 2:
                continue
            ci = B.add_context(cond, nn, excl, hidden, [spec_ids[(ds, mid)]], {"episode_id": q.episode_id,
                                                                              "formula_key": f})
            ctx_meta.append({"ci": ci, "episode_id": q.episode_id, "formula_key": f})
    st, sinfo = B.stores(qspecs, chem_cache=ref_side["rel_chem"])
    uq, uc, ju = B.unit_arrays()
    n_real = len(B.jobs)
    recon = {"node_smiles": node_smiles.tolist(), "refs": [list(map(int, r)) for r in B.refs],
             "contexts": [{"episode_id": c.get("episode_id"), "formula_key": c.get("formula_key"),
                           "nodes": [int(n) for n in c["nodes"]], "slates": [[int(x) for x in s] for s in c["slates"]],
                           "queries": [[int(x) for x in qq] for qq in c["queries"]]} for c in B.contexts]}
    rtxt = json.dumps(recon, sort_keys=True)
    import hashlib

    rdig = hashlib.sha256(rtxt.encode()).hexdigest()
    digest = SC.bundle_digest(POPULATION, n_real, uq, uc, ju, st, recon_digest=rdig)
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    SC.save_bundle(stem.with_suffix(".npz"), st, uq, uc, ju, extra={
        "population": np.array([POPULATION]), "n_real_jobs": np.array([n_real]), "bundle_digest": np.array([digest]),
        "recon_digest": np.array([rdig])})
    stem.with_suffix(".recon.json").write_text(rtxt)
    info = {"episodes": int(len(queries)), "contexts": len(B.contexts), "jobs": n_real, "units": int(len(uq)),
            "stores": sinfo, "bundle_digest": digest, "recon_digest": rdig, "seconds": round(time.time() - t0, 1)}
    log(f"anacross pack: {json.dumps(info)}")
    return info


def score_bundles_remote(bundles: Sequence[Path], ckpts: Sequence[Path], out_dir: Path, *, device: str | None = None,
                         deadline: float | None = None, log: Callable = _log) -> dict[str, Any]:
    import torch

    from pipeline.orth_anacross import scoring as SC

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for b in bundles:
        ident = SC.bundle_identity(b)
        st, uq, uc, ju, _ = SC.load_bundle(b)
        for ck in ckpts:
            dst = out_dir / f"{Path(b).stem}__{Path(ck).stem}.npz"
            if dst.is_file():
                done.append(dst.name)
                continue
            if deadline is not None and time.time() > deadline:
                log("  watchdog: deadline reached before an AnaCross job; stopping cleanly")
                return {"done": done, "complete": False, "device": str(dev)}
            model = SC.load_model(ck, dev)
            z = SC.score_bundle(model, st, uq, uc, ju, dev, log=lambda *_: None)
            np.savez(dst, z=z, bundle_digest=np.array([ident["bundle_digest"]]))
            done.append(dst.name)
            log(f"  anacross {Path(b).stem} x {Path(ck).stem}: {z.shape}")
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    return {"done": done, "complete": True, "device": str(dev)}


def finalize(stem: Path, z_files: Sequence[Path], cands: pd.DataFrame) -> pd.DataFrame:
    """(episode_id, key, anacross_pot) from the checkpoints' z values (spread-ratio calibrated mean)."""
    from pipeline.orth_anacross import scoring as SC
    from pipeline.orth_anacross.contexts import potentials

    ident = SC.bundle_identity(Path(stem).with_suffix(".npz"))
    zs = []
    for f in z_files:
        with np.load(f, allow_pickle=False) as d:
            if str(d["bundle_digest"][0]) != ident["bundle_digest"]:
                raise ValueError(f"{f}: z values of another bundle")
            zs.append(d["z"])
    z, _, _ = SC.ensemble_z(zs, n_real_jobs=ident["n_real_jobs"])
    recon = json.loads(Path(stem).with_suffix(".recon.json").read_text())
    ctxs = [{"nodes": c["nodes"], "slates": [np.asarray(s, np.int64) for s in c["slates"]], "queries": c["queries"]}
            for c in recon["contexts"]]
    lite = SimpleNamespace(refs=[tuple(r) for r in recon["refs"]], contexts=ctxs)
    pots = potentials(lite, z, list(range(len(ctxs))))
    node_smiles = recon["node_smiles"]
    rows = []
    by = {k: g for k, g in cands.groupby("episode_id", sort=False)}
    from pipeline.orth_anacross import prod_scorer as PS

    cache: dict[str, Any] = {}
    chem = PS.candidate_chemistry(cache, sorted(set(cands["smiles"].astype(str))), 1)
    node_of = {s: i for i, s in enumerate(node_smiles)}
    for ci, c in enumerate(recon["contexts"]):
        ph = pots[ci][0]
        if not np.all(np.isfinite(ph)) or float(np.std(ph)) <= 1e-12:
            continue
        pos = {n: i for i, n in enumerate(c["nodes"])}
        g = by.get(c["episode_id"])
        if g is None:
            continue
        for k, s, fk in zip(g["key"].astype(str), g["smiles"].astype(str), g["formula_key"].astype(str)):
            r = chem.get(s)
            n = node_of.get(r["smiles"]) if r is not None else None
            if fk == c["formula_key"] and n is not None and n in pos:
                rows.append({"episode_id": c["episode_id"], "key": k, "anacross_pot": float(ph[pos[n]])})
    return pd.DataFrame(rows, columns=["episode_id", "key", "anacross_pot"])
