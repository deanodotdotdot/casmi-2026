"""Live condition-symmetric two-hop generator for the Class 3 placer (a plug-in of `live_stage.GENERATORS`).

The Big 1B-SYM generator (`pipeline/results/w16_big1b_sym_pools/sym_pools.py` and `report.py`), step for step, on the
live run's own inputs:
  1. blind Top-3 formulas: the molecule's candidate rows grouped by formula, ranked by formula LLR (`blind_top3`);
  2. spectral parents: the Tier 3A hybrid Top-50 of the run-time parent pool (`parent_pool.py`) outside the
     molecule's shortlist and its excluded keys, renumbered, Top-25 (`condition_parents`);
  3. known-key filter: every index structure of the target formula (`index.arrow`);
  4. the beam (`generate`, below): one-hop curated / MMP edits, two-hop delta pairs and 2-cut bridge swaps, products
     with the exact target formula;
  5. pre-ranking: W13-C1 v2 H1 (`z` within formula) + the formula LLR -> Top-100; MA-1A Head-2 (`gen_h2`, used only
     here, never in `combiner_v2`) -> `0.45 z(H1) + 0.55 z(H2) + w_f * LLR` -> Top-`top_k` rows, best first.
The rows carry the placer's `PluginCandidate` fields (`schema.TWOHOP`): formula_llr, gen_h1_z, gen_h2, parent_modcos,
parent_n_matched, n_routes, min_parent_rank, edit_hops; the live stage scores them on the Stage-2 stack.

Config (`generators.twohop` of the bundle config):
  {"enabled": true, "h2_checkpoint_file": "w15_ma1a_joint_rxn_ema.pt", "top_k": 25, "formula_weight": 2.0887,
   "n_parents": 25, "top_keep": 100, "workers": 4}
Parity runs only (never in a shipped config): "emulate_file", a JSON {molecule_id: {"exclude_parent": [keys],
"delete_known": [keys]}} that reproduces an offline evaluation condition (the answer kept out of the parents; the
answer's keys taken out of the known set when the condition deleted them from the database).
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

DEFAULTS = {"top_k": 25, "formula_weight": 2.0887, "n_parents": 25, "top_keep": 100, "workers": 4}
_POOL: dict[str, Any] = {}


def fstr(fk: int) -> str:
    from pipeline.formula import rules

    return "".join(e + (str(int(n)) if n != 1 else "") for e, n in zip(rules.ELEMENTS, rules.unpack_keys([int(fk)])[0]) if n)


def zscore(v) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    return (a - a.mean()) / max(float(a.std()), 1e-8)


def blind_top3(df) -> list[tuple[int, float]]:
    """Top-3 formulas of the molecule's candidate rows by formula LLR (spectrum-derived, label-free)."""
    if df.empty:
        return []
    fg = df.groupby("formula_key", sort=False)["formula_llr"].max().sort_values(ascending=False, kind="stable")
    return [(int(k), float(v)) for k, v in fg.iloc[:3].items()]


def condition_parents(top: Sequence[Mapping[str, Any]], shortlist_ik14: set[str], n: int) -> list[dict[str, Any]]:
    """Top-50 minus the shortlist, renumbered 1..n."""
    rows = [r for r in sorted(top, key=lambda r: r["rank"]) if r["parent_ik14"] not in shortlist_ik14][:n]
    return [dict(parent_rank=i, retrieval_rank=int(r["rank"]), parent_key=str(r["parent_ik14"]),
                 parent_smiles=str(r["parent_smiles"]), parent_formula_key=int(r["parent_formula_key"]),
                 parent_modcos=float(r["score_modcos"]), parent_n_matched=int(r["n_matched"]),
                 parent_hybrid=float(r["score_hybrid"])) for i, r in enumerate(rows, 1)]


# ----------------------------------------------------------------------------- beam worker (sym_pools.generate)

LIB = None
H1_CACHE: dict[str, np.ndarray] = {}
_KEYS: dict[str, str] = {}


def init_worker(lib_path: str) -> None:
    global LIB
    from pipeline.formula_to_isomer import mmp_edit_gen as MEG
    from pipeline.threading_guard import mp_worker_initializer

    mp_worker_initializer(1)
    LIB = MEG.MMPLibrary.from_json(Path(lib_path))


def _h1(smi, logits):
    from pipeline.subformula_ranker.fp_targets import compute_fp_5286

    bits = H1_CACHE.get(smi)
    if bits is None:
        bits = np.flatnonzero(compute_fp_5286(smi))
        if len(H1_CACHE) > 10000:
            H1_CACHE.clear()
        H1_CACHE[smi] = bits
    return float(np.sum(logits[bits], dtype=np.float64))


def _key(smi):
    from pipeline.formula_to_isomer import structures

    k = _KEYS.get(smi)
    if k is None:
        if len(_KEYS) > 50000:
            _KEYS.clear()
        k = _KEYS[smi] = structures.competition_key(smi)
    return k


def generate_task(task):
    """`sym_pools.generate`, line for line. task = (task_id, parents, blind formulas, H1 logits by formula, known keys
    by formula)."""
    from rdkit import Chem

    from pipeline.c3_placer import twohop_prm as PRM
    from pipeline.formula import rules
    from pipeline.formula_to_isomer import mmp_edit_gen as MEG
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG

    tid, parents, forms, logits_by_f, known_by_f = task
    t0 = time.perf_counter()
    out, counts = {}, defaultdict(int)
    curated = PRM.CURATED_1HOP_BY_DELTA
    mmp_deltas = set(LIB.nonzero_deltas[:64]) | {LIB.zero_delta}
    deltas = set(curated) | mmp_deltas

    def apply(smi, delta, counts_target, maxprod=2):
        fk = int(rules.pack_keys(counts_target[None, :])[0])
        m = Chem.MolFromSmiles(smi)
        prod = {}
        if m is None:
            return []
        for rx in curated.get(delta, ()):
            for cs in VNG.apply_reaction_to_mol(m, rx, counts_target, max_products=maxprod):
                prod.setdefault(cs, "curated:" + rx.name)
        if delta in mmp_deltas:
            for r in MEG.apply_mmp_transforms_to_mol(smi, fk, delta, LIB, max_products=maxprod):
                prod.setdefault(r["smiles"], "mmp1:" + r["mmp_tx"])
        return list(prod.items())

    for fr, (fk, llr) in enumerate(forms, 1):
        tc = rules.unpack_keys([int(fk)])[0].astype(np.int64)
        logits = logits_by_f[int(fk)]
        known = known_by_f[int(fk)]
        for p in parents:
            pc = rules.unpack_keys([int(p["parent_formula_key"])])[0].astype(np.int64)
            delta = tuple(int(x) for x in tc - pc)
            pmol = Chem.MolFromSmiles(p["parent_smiles"])
            if pmol is None:
                continue

            def record(smi, source, hops):
                ck = _key(smi)
                if not ck or ck == p["parent_key"]:
                    return
                if ck in known:
                    return
                cc = VNG._mol_neutral_counts(Chem.MolFromSmiles(smi))
                if cc is None or not np.array_equal(cc, tc):
                    counts["formula_mismatch_skipped"] += 1  # offline this raised; live, skip the product
                    return
                old = out.get(ck)
                if old is not None:
                    old["n_routes"] += 1
                    if int(p["parent_rank"]) < old["min_parent_rank"]:
                        old["min_parent_rank"] = int(p["parent_rank"])
                        old["best_parent_key"] = p["parent_key"]
                    return
                out[ck] = dict(key=ck, smiles=smi, formula_key=int(fk), formula_rank=fr, formula_llr=float(llr),
                               h1=_h1(smi, logits), source=source, edit_hops=hops, parent_key=p["parent_key"],
                               best_parent_key=p["parent_key"], min_parent_rank=int(p["parent_rank"]), n_routes=1)

            for smi, route in apply(p["parent_smiles"], delta, tc):
                record(smi, route, 1)
            pairs = []
            for d1 in deltas:
                d2 = tuple(d - a for d, a in zip(delta, d1))
                if d2 in deltas:
                    pri = (0 if d1 in curated else 1) + (0 if d2 in curated else 1)
                    freq = LIB.delta_counts.get(d1, 0) + LIB.delta_counts.get(d2, 0)
                    pairs.append((pri, -freq, d1, d2))
            pairs.sort()
            counts["delta_pairs_available"] += len(pairs)
            for _, _, d1, d2 in pairs[:2]:
                ic = pc + np.array(d1, dtype=np.int64)
                if (ic < 0).any() or (ic > rules.KEY_MAX).any() or not rules.valid(ic)[0]:
                    continue
                inter = apply(p["parent_smiles"], d1, ic)
                counts["intermediates"] += len(inter)
                inter.sort(key=lambda r: (-_h1(r[0], logits), r[0]))
                for ismi, r1 in inter[:2]:
                    for cs, r2 in apply(ismi, d2, tc):
                        record(cs, r1 + " >> " + r2, 2)
            for cs, route in PRM.apply_2cut_bridge_swaps(pmol, int(fk), delta, max_products=8):
                record(cs, route, 2)
            if len(out) > 3000:
                keep = sorted(out, key=lambda k: (-out[k]["h1"], k))[:2000]
                out = {k: out[k] for k in keep}
    rows = list(out.values())
    counts["generated_unique"] = len(rows)
    return tid, rows, dict(counts), time.perf_counter() - t0


# ----------------------------------------------------------------------------- the plug-in


def _spectra_records(spectra_path: Path, mids: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    import pyarrow.parquet as pq

    from pipeline.c3_placer.parent_pool import usable_spectrum

    t = pq.read_table(spectra_path, filters=[("molecule_id", "in", list(mids))]).to_pandas()
    out = {str(m): [r for r in g.to_dict("records") if usable_spectrum(r)] for m, g in t.groupby("molecule_id", sort=False)}
    return {m: v for m, v in out.items() if v}


def _pool(opts: Mapping[str, Any], capture: Mapping[str, Any], log) -> Any:
    from pipeline.c3_placer.parent_pool import ParentPool

    store = opts.get("deep_reach_predicted_parent_store")
    if not store or not Path(store).is_file():
        raise FileNotFoundError(f"two-hop needs deep_reach_predicted_parent_store (coconut_glacier_parents.parquet): {store}")
    if capture.get("pidx") is None or capture.get("ref") is None:
        raise ValueError("two-hop needs the deep-reach reference parent index (a reference library in the run)")
    if not bool(opts.get("reach_exclude_e180_parents", False)):
        raise ValueError("two-hop parents follow the e180-only exclusion of the offline pool: reach_exclude_e180_parents")
    protected: list[str] = []
    try:
        from pipeline.evaluation import identity
        from pipeline.paths import ROOT

        frozen = ROOT / "legacy-pipeline" / "benchmark" / "frozen"
        if frozen.is_dir():
            protected = sorted(identity.load_protected(frozen)["keys"])
    except Exception:  # noqa: BLE001 - not shipped to Kaggle: the held-out list exists only in the repository
        protected = []
    sig = (str(store), id(capture["pidx"]), len(protected))
    if _POOL.get("sig") != sig:
        _POOL.clear()
        _POOL.update(sig=sig, pool=ParentPool(store, capture["pidx"], capture["ref"], protected_ik14=protected, log=log))
    return _POOL["pool"]


def generate(gcfg: Mapping[str, Any], *, molecules: Sequence[str], frames: Mapping[str, Any], pre, capture, opts,
             spectra_path: Path, processes: int | None, device=None, log=print,
             shared_ctx: dict[str, Any] | None = None):
    """{molecule_id: [row, ...] best first} and telemetry (see the module docstring)."""
    from pipeline.c3_placer.live_stage import resolve_file
    from pipeline.c3_placer.parent_pool import ik14, retrieve
    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

    g = {**DEFAULTS, **{k: v for k, v in gcfg.items() if not k.startswith("_")}}
    base = Path(gcfg.get("_base", "."))
    tm: dict[str, float] = {}
    emulate: dict[str, dict[str, list[str]]] = {}
    if g.get("emulate_file"):
        emulate = json.loads(resolve_file(g["emulate_file"], base).read_text())
    h2_ckpt = resolve_file(g["h2_checkpoint_file"], base)
    lib_path = opts.get("deep_reach_mmp_lib")
    if not lib_path or not Path(lib_path).is_file():
        raise FileNotFoundError(f"two-hop needs deep_reach_mmp_lib (coconut_mmp_lib.json): {lib_path}")
    t = time.time()
    pool = _pool(opts, capture, log)
    tm["pool"] = round(time.time() - t, 2)
    mids = [m for m in molecules if m in frames and len(frames[m])]
    spectra = _spectra_records(Path(spectra_path), mids)
    excl_parent = {m: {ik14(k) for k in capture.get("excluded_parent_keys_by_mol", {}).get(m, ())}
                   | {ik14(k) for k in emulate.get(m, {}).get("exclude_parent", ())} for m in mids}
    short_ik = {m: {ik14(k) for k in frames[m].loc[frames[m]["in_shortlist"].astype(bool), "key"].astype(str)}
                for m in mids}
    t = time.time()
    pool_info = pool.info
    top_out = max(50, int((shared_ctx or {}).get("min_parent_top_out", 50)))
    try:
        top = retrieve(pool, {m: spectra.get(m, []) for m in mids}, {m: short_ik[m] | excl_parent[m] for m in mids},
                       top_out=top_out)
        if shared_ctx is not None:
            shared_ctx["parent_top_by_mol"] = top
    finally:
        if not bool(g.get("keep_pool", False)):  # one call per run: free the ~2-4 GB pool, also on an error
            del pool
            _POOL.clear()
    tm["retrieval"] = round(time.time() - t, 2)
    # Blind formulas, the known set and the H1 logits per (molecule, formula).
    idx = capture["idx"]
    t = time.time()
    w13 = SubformulaRankerScorer(Path(opts["subformula_ranker_file"]), device="cpu", use_amp=False, spec_batch_size=16)
    known_cache: dict[int, frozenset[str]] = {}
    tasks, parents_by_mol, n_deleted = [], {}, 0
    skipped: dict[str, str] = {}  # molecule -> reason (that molecule gets no two-hop rows; the run goes on)
    for m in mids:
        forms = blind_top3(frames[m])
        parents = condition_parents(top.get(m, []), short_ik[m], int(g["n_parents"]))
        parents_by_mol[m] = parents
        if not forms or not parents or not spectra.get(m):
            continue
        logits = {}
        for fk, _ in forms:
            try:
                en = w13.encode_molecule_spectra({0: spectra[m]}, {0: fstr(fk)}, infer_missing_adduct=True).get(0)
            except Exception as e:  # noqa: BLE001 - one molecule's spectra never stop the run
                skipped[m] = f"h1_encode: {type(e).__name__}: {e}"
                break
            if en is not None:
                logits[fk] = np.asarray(en["mean_fp_logits"])
        if m in skipped:
            continue
        forms = [(fk, llr) for fk, llr in forms if fk in logits]
        deleted = set(emulate.get(m, {}).get("delete_known", ()))
        eff = {}
        for fk, _ in forms:
            if fk not in known_cache:
                known_cache[fk] = frozenset(idx.entries(fk)["key"].to_pylist())
            eff[fk] = (known_cache[fk] - deleted) if deleted & known_cache[fk] else known_cache[fk]
            n_deleted += len(deleted & known_cache[fk])
        if forms:
            tasks.append((m, parents, forms, logits, eff))
    del w13
    tm["h1_encode"] = round(time.time() - t, 2)
    t = time.time()
    workers = max(1, min(int(g["workers"]), int(processes or 1), len(tasks) or 1))
    raw_by_mol: dict[str, list[dict[str, Any]]] = {}
    gen_counts: dict[str, int] = defaultdict(int)
    if tasks:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=init_worker,
                                 initargs=(str(lib_path),)) as ex:
            futs = [(task[0], ex.submit(generate_task, task)) for task in tasks]
            for m, fut in futs:
                try:
                    tid, rows, counts, _ = fut.result()
                except Exception as e:  # noqa: BLE001 - a failed beam skips its molecule only
                    skipped[m] = f"beam: {type(e).__name__}: {e}"
                    continue
                raw_by_mol[tid] = rows
                for k, v in counts.items():
                    gen_counts[k] += int(v)
    n_tasks = len(tasks)
    del tasks, known_cache  # the per-formula index key sets are not needed after the beam
    tm["beam"] = round(time.time() - t, 2)
    # Pre-ranking: H1 z within formula + LLR -> Top-100; MA-1A Head-2 -> combined -> Top-k.
    t = time.time()
    h2 = SubformulaRankerScorer(h2_ckpt, device="cpu", use_amp=False, spec_batch_size=16, mol_batch_size=64)
    fw = float(g["formula_weight"])
    out: dict[str, list[dict[str, Any]]] = {}
    for m, raw in raw_by_mol.items():
        for fk in {r["formula_key"] for r in raw}:
            rs = [r for r in raw if r["formula_key"] == fk]
            for r, v in zip(rs, zscore([r["h1"] for r in rs])):
                r["h1_z"] = float(v)
                r["rank_score_h1"] = float(v + fw * r["formula_llr"])
        rs = sorted(raw, key=lambda r: (-r["rank_score_h1"], r["key"]))
        sel = [dict(r) for r in rs[: int(g["top_keep"])]]
        if sel:
            try:
                sc = h2.score_shortlist(mol_short=np.zeros(len(sel), dtype=np.int64), smiles_short=[r["smiles"] for r in sel],
                                        mol_spectra={0: spectra[m]}, n_mol=1, per_candidate_formula=True,
                                        infer_missing_adduct=True)
            except Exception as e:  # noqa: BLE001 - one molecule's pre-rank never stops the run
                skipped[m] = f"h2_rank: {type(e).__name__}: {e}"
                continue
            for r, v, rawh in zip(sel, zscore(sc["h2"]), sc["h2"]):
                r["h2"] = float(rawh)
                r["h2_z"] = float(v)
                r["rank_score_combined"] = float(.45 * r["h1_z"] + .55 * v + fw * r["formula_llr"])
            sel.sort(key=lambda r: (-r["rank_score_combined"], r["key"]))
        par = {p["parent_key"]: p for p in parents_by_mol[m]}
        rows = []
        for i, r in enumerate(sel[: int(g["top_k"])], 1):
            bp = par[r["best_parent_key"]]
            rows.append({"key": r["key"], "smiles": r["smiles"], "formula_key": int(r["formula_key"]),
                         "formula_rank": int(r["formula_rank"]), "formula_llr": float(r["formula_llr"]),
                         "gen_rank": i, "gen_h1_z": float(r["h1_z"]), "gen_h2": float(r["h2"]),
                         "gen_score": float(r["rank_score_combined"]), "parent_modcos": float(bp["parent_modcos"]),
                         "parent_n_matched": float(bp["parent_n_matched"]), "n_routes": float(r["n_routes"]),
                         "min_parent_rank": float(r["min_parent_rank"]), "edit_hops": float(r["edit_hops"]),
                         "best_parent_key": r["best_parent_key"], "route": r["source"]})
        out[m] = rows
    tm["h2_rank"] = round(time.time() - t, 2)
    info = {"pool": pool_info, "molecules": len(mids), "beam_tasks": n_tasks, "workers": workers,
            "rows": int(sum(len(v) for v in out.values())), "raw_generated": int(sum(len(v) for v in raw_by_mol.values())),
            "counts": dict(gen_counts), "emulation": bool(emulate), "known_keys_deleted_by_emulation": n_deleted,
            "molecules_skipped": skipped, "timing_s": tm}
    for m, why in list(skipped.items())[:5]:
        log(f"  c3_placer two-hop: WARNING molecule {m} skipped ({why})")
    log(f"  c3_placer two-hop: {info['rows']} rows for {len(out)} molecules from {info['raw_generated']} generated "
        f"({n_tasks} beams on {workers} workers); {tm}")
    return out, info
