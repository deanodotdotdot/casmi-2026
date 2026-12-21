"""Offline production scoring of F7-AnaCross inside the isomer stage (default OFF).

`apply_mode_anacross` is called by pipeline/isomer_rank/fusion.py:finalize_and_write_mode after library matching and
the external-library gap-fill, before the batch networking post-stage and the final ordering, only when
`anacross_checkpoints` is set, `anacross_weight > 0` and the mode has a reference. It reads nothing but the stage's
own inputs (candidates, query spectra, the mode's reference and hide file) and the three shipped files: the
checkpoints, the reference structure table (`anacross_ref_structs`) and the compact reference metadata
(`anacross_ref_meta`, pipeline/orth_anacross/build_ref_meta.py). No module of pipeline/results is imported.

Per library mode:
  1. hidden spectra: `analogue.read_hide(mode_hide, reference, molecules)` (none when mode_hide is None: live Kaggle);
  2. per molecule m, its shortlisted rows grouped by formula_key: each group with >= 2 distinct stereo-free nodes is
     one context; the exclusion set is every key and stereo-free ik14 of m's whole shortlist (cross-set exclusion:
     no shortlisted candidate of m is ever a relative of another); the context's queries are every usable query
     spectrum of m. A group with one node, a row whose SMILES RDKit cannot read and a molecule without a usable
     spectrum get potential 0 (abstention), so formula ranks and those rows are untouched;
  3. relatives, expander slates, units and jobs: contexts.Builder (the S_sel scorer's code);
  4. every checkpoint scores every job (CUDA with bf16 / fp16 autocast when available, float32 on the CPU); the
     checkpoints' z values are averaged with the AGENTS.md spread-ratio calibration (scoring.ensemble_z);
  5. the exact zero-mean least-squares potential per (context, query spectrum), averaged over m's spectra;
  6. blend into the spectral part sp_base = score[short] - prior[short] of each molecule, with an exact per-molecule
     variance lock (0% prior shrinkage; prior and non-shortlisted rows untouched):
        raw     sp_mix = sp_base + w * pot
        zscore  sp_mix = sp_base + w * zscore_m(pot) * std_m(sp_base)
        sp_new = mean(sp_base) + (sp_mix - mean(sp_mix)) * std(sp_base) / std(sp_mix)
     over each molecule's covered rows (rows a non-degenerate scored context gives a potential; prod_scorer
     .row_potentials), when there are >= 2 and std(pot), std(sp_base) and std(sp_mix) over them all exceed 1e-12;
     every abstaining row, and every row of a molecule that does not qualify, keeps sp_base exactly. The covered rows
     keep their mean and std, so the whole molecule keeps its mean and std (stdR = 1).
     score_new[short] = score[short] + (sp_new - sp_base); a new array is returned (the input is never modified).

Loaded checkpoints (on the CPU between calls), the reference structures, the reference spectra, the query spectra,
the candidates' stereo-free chemistry, relative chemistry and structural searches are cached in `cache` (the stage's
per-run `bdn_cache` dict, under CACHE_KEY), so the extra hide modes of a run reuse them.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from pipeline.orth_anacross import common as C
from pipeline.orth_anacross import retrieval as R
from pipeline.orth_anacross.contexts import Builder, potentials

CACHE_KEY = "orth_anacross"
VERSION = "orth_anacross_prod/v1"
BLEND_MODES = ("raw", "zscore")
STD_EPS = 1e-12
BATCH_UNITS = 512
QUERY_COLUMNS = ("molecule_id", "ms2_mzs", "ms2_normalized_intensities", "adduct", "precursor_mz")
QUERY_OPTIONAL = ("ionization_mode", "collision_energy_ev", "spectrum_id")


def _sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _paths(v: Any) -> list[str]:
    if v is None:
        return []
    if isinstance(v, (str, Path)):
        return [str(v)]
    return [str(x) for x in v]


# ----------------------------------------------------------------------------- cached resources


def load_checkpoints(cache: dict, paths: Sequence[str], log=print) -> list[dict[str, Any]]:
    """[{path, sha256, bytes, model (CPU, eval)}] of the checkpoints, loaded once."""
    from pipeline.orth_anacross import scoring as SC
    import torch

    if cache.get("ckpt_paths") != tuple(paths):
        out = []
        for p in paths:
            m = SC.load_model(p, torch.device("cpu"))
            out.append({"path": str(p), "name": Path(p).name, "sha256": _sha256(p), "bytes": Path(p).stat().st_size,
                        "model": m, "n_params": int(sum(x.numel() for x in m.parameters()))})
            log(f"  anacross: checkpoint {Path(p).name} ({out[-1]['n_params']:,} parameters)")
        cache["ckpt_paths"], cache["ckpts"] = tuple(paths), out
    return cache["ckpts"]


def load_reference_side(cache: dict, reference, ref_structs: str | Path, ref_meta: str | Path | Mapping | None,
                        log=print) -> dict[str, Any]:
    """RefStructs, RefSpectra (from the compact metadata file), each structure's key index in the reference and the
    allowed relative pool (readable structure, a key of the reference with a usable spectrum); cached per
    (reference object, files)."""
    sig = (id(reference), str(ref_structs), None if ref_meta is None or isinstance(ref_meta, Mapping) else str(ref_meta))
    ent = cache.get("reference_side")
    if ent is not None and ent["sig"] == sig and ent["reference"] is reference:
        return ent
    t0 = time.time()
    if ent is not None and ent["ref_structs_path"] == str(ref_structs):
        rs = ent["rs"]
    else:
        rs = R.RefStructs.from_parquet(ref_structs)
    rsp = R.RefSpectra(reference, ref_meta_npz=ref_meta, log=lambda *_: None)
    ref_kidx = np.array([rsp.key_index.get(str(k), -1) for k in rs.keys], np.int64)
    n_usable = np.diff(np.r_[0, np.cumsum(rsp.sign != 0)][rsp.key_start])
    readable = np.array([isinstance(s, str) and bool(s) for s in rs.smiles]) & np.isfinite(rs.mass) & (rs.pop > 0)
    allowed = readable & (ref_kidx >= 0) & (n_usable[np.maximum(ref_kidx, 0)] > 0)
    ent = {"sig": sig, "reference": reference, "ref_structs_path": str(ref_structs), "rs": rs, "rsp": rsp,
           "ref_kidx": ref_kidx, "allowed": allowed, "search_cache": {}, "rep_cache": {}, "rel_chem": {},
           "info": {"ref_structs": str(ref_structs), "n_ref_structs": int(len(rs)), "n_allowed": int(allowed.sum()),
                    "ref_meta": {k: v for k, v in rsp.meta_info.items()}, "n_reference_spectra": int(reference.n),
                    "n_usable_spectra": int((rsp.sign != 0).sum()), "n_enveda180_spectra": int(rsp.is_e180.sum()),
                    "seconds": round(time.time() - t0, 2)}}
    if ref_meta is None:
        ent["info"]["ref_meta"] = {"source": None, "note": "no anacross_ref_meta: every spectrum non-enveda-180, "
                                                           "collision energy unknown"}
    cache["reference_side"] = ent
    log(f"  anacross: {len(rs):,} reference structures, {int(allowed.sum()):,} allowed relatives "
        f"({ent['info']['seconds']} s)")
    return ent


def read_query_spectra(cache: dict, spectra: str | Path, molecules: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    """{molecule id: usable spectrum records (common.spectrum_record: top-64 peaks, >= 1 peak)} of the stage's query
    spectra file, in file order (by spectrum_id when present)."""
    key = (str(spectra), tuple(molecules))
    if cache.get("query_key") == key:
        return cache["query"]
    import pyarrow.parquet as pq

    names = set(pq.read_schema(spectra).names)
    cols = list(QUERY_COLUMNS) + [c for c in QUERY_OPTIONAL if c in names]
    t = pq.read_table(spectra, columns=cols, filters=[("molecule_id", "in", list(molecules))] if molecules else None)
    d = {c: t.column(c).to_pylist() for c in cols}
    n = t.num_rows
    order = list(range(n))
    if "spectrum_id" in d:
        order.sort(key=lambda i: (str(d["molecule_id"][i]), str(d["spectrum_id"][i]), i))
    want = set(str(m) for m in molecules)
    out: dict[str, list[dict[str, Any]]] = {}
    for i in order:
        mid = str(d["molecule_id"][i])
        if mid not in want:
            continue
        rec = C.spectrum_record(d["ms2_mzs"][i], d["ms2_normalized_intensities"][i], d["precursor_mz"][i],
                                d["adduct"][i], d.get("ionization_mode", [None] * n)[i],
                                d.get("collision_energy_ev", [None] * n)[i])
        if len(rec["mz"]):
            out.setdefault(mid, []).append(rec)
    cache["query_key"], cache["query"] = key, out
    return out


def read_hides(cache: dict, mode_hide, reference, molecules: Sequence[str]) -> tuple[dict[str, np.ndarray], dict]:
    """{molecule id: sorted hidden reference positions} of the mode's hide file ({} for None)."""
    if mode_hide is None:
        return {}, {"path": None, "molecules": 0, "spectra_hidden": 0}
    key = (str(mode_hide), id(reference), tuple(molecules))
    hc = cache.setdefault("hides", {})
    if key not in hc:
        from pipeline.isomer_rank import analogue as A

        h, st = A.read_hide(mode_hide, reference, molecules=set(str(m) for m in molecules))
        hc[key] = ({str(k): np.asarray(v, np.int64) for k, v in h.items()}, st)
    return hc[key]


def candidate_chemistry(cache: dict, smiles: Sequence[str], processes: int) -> dict[str, dict[str, Any] | None]:
    """{SMILES: common.chem_record (stereo-free) or None}, computed once per SMILES."""
    cc = cache.setdefault("cand_chem", {})
    todo = sorted({s for s in smiles if s not in cc})
    if todo:
        cc.update(zip(todo, C.parallel_chem(todo, processes=processes)))
    return cc


# ----------------------------------------------------------------------------- contexts and potentials


def build_contexts(*, ref_side: dict, cand_chem: Mapping[str, Any], smiles_short: np.ndarray, short: np.ndarray,
                   mol: np.ndarray, keys_short: np.ndarray, formula_short: np.ndarray, molecules: Sequence[str],
                   qspecs_of: Mapping[str, list], hides: Mapping[str, np.ndarray], n_proc: int) -> dict[str, Any]:
    """The Builder with one context per (molecule, formula group of >= 2 nodes), the row -> node map and counters.
    Arrays *_short are aligned with `short` (the shortlisted rows)."""
    strip = [cand_chem.get(s)["smiles"] if cand_chem.get(s) else None for s in smiles_short]
    rec_of: dict[str, dict] = {}
    for s in smiles_short:
        r = cand_chem.get(s)
        if r is not None:
            rec_of.setdefault(r["smiles"], r)
    node_smiles = np.array(sorted(rec_of), dtype=object)
    node_of = {s: i for i, s in enumerate(node_smiles)}
    nc = C.ChemTable([rec_of[s] for s in node_smiles])
    row_node = np.array([node_of[s] if s is not None else -1 for s in strip], np.int64)
    B = Builder(ref_side["rs"], ref_side["rsp"], ref_side["ref_kidx"], ref_side["allowed"], nc, node_smiles, n_proc)
    sig = tuple(node_smiles.tolist())
    if ref_side.get("node_sig") != sig:  # the search cache is keyed by node indices: valid for one node table only
        ref_side["node_sig"], ref_side["search_cache"] = sig, {}
    B.search_cache = ref_side["search_cache"]
    B.rep_cache = ref_side["rep_cache"]
    qspecs: list[dict[str, Any]] = []
    spec_ids: dict[str, list[int]] = {}
    mol_short = mol[short]
    empty = np.zeros(0, np.int64)
    ctx_rows: dict[int, np.ndarray] = {}
    cnt = {"molecules": 0, "molecules_with_spectra": 0, "molecules_with_context": 0, "contexts": 0,
           "singleton_groups": 0, "rows_unreadable": int((row_node < 0).sum()), "query_spectra": 0}
    order = np.argsort(mol_short, kind="stable")
    ms = mol_short[order]
    bounds = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1], True]) if len(ms) else np.zeros(1, np.int64)
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b]
        m = int(mol_short[idx[0]])
        mid = str(molecules[m])
        cnt["molecules"] += 1
        specs = qspecs_of.get(mid, [])
        if not specs:
            continue
        cnt["molecules_with_spectra"] += 1
        if mid not in spec_ids:
            spec_ids[mid] = list(range(len(qspecs), len(qspecs) + len(specs)))
            qspecs += specs
        nn = row_node[idx]
        excl = frozenset({str(k) for k in keys_short[idx] if k} | {nc.ik14[n] for n in nn[nn >= 0] if nc.ik14[n]})
        hidden = hides.get(mid, empty)
        made = False
        fk = formula_short[idx]
        for f in sorted(set(fk.tolist()), key=str):
            g = idx[fk == f]
            nodes = sorted(set(row_node[g][row_node[g] >= 0].tolist()))
            if len(nodes) < 2:
                cnt["singleton_groups"] += 1
                continue
            ci = B.add_context("prod", nodes, excl, hidden, [spec_ids[mid]], {"m": m, "formula_key": str(f)})
            ctx_rows[ci] = g
            cnt["contexts"] += 1
            made = True
        cnt["molecules_with_context"] += int(made)
    cnt["query_spectra"] = len(qspecs)
    return {"B": B, "qspecs": qspecs, "row_node": row_node, "ctx_rows": ctx_rows, "counts": cnt}


def _validate_f7_amp_end_to_end(
    model,
    st,
    uq: np.ndarray,
    entries,
    per: int,
    ds,
    ju: np.ndarray,
    dev,
    *,
    bit_exact: bool | None = None,
    max_tol: float | None = None,
    cand_fn_amp=None,
) -> bool:
    """Validate opt-in F7-AnaCross AMP end-to-end (`cand_vectors` + `slate_logits` + `comparative`)
    against strict FP32 eager (`bit_exact_context(dev)`) before enabling AMP (Round-4 Finding #1).

    Handles `n_jobs == 0` or zero valid (`>= 0`) entries by still checking `cand_vectors` on `ds[0]`.
    """
    import torch

    from pipeline.amp_utils import amp_context, is_bit_exact, resolve_amp_dtype
    from pipeline.gpu_accel import bit_exact_context, resolve_verify_tolerance, to_device_async, verify_callable_parity

    if len(ds) == 0 or is_bit_exact(bit_exact):
        return False

    tol = resolve_verify_tolerance(bit_exact=bit_exact, max_tol=max_tol)
    n_jobs = int(ju.shape[0])
    cal_rows = [r for r in range(n_jobs) if bool(np.any(ju[r] >= 0))][:4]
    if cal_rows:
        ju_cal = ju[cal_rows]
        u_needed_arr = np.unique(ju_cal[ju_cal >= 0])
        u_needed_set = set(int(x) for x in u_needed_arr)
        cal_eb_ids: list[int] = []
        for bi in range(len(ds)):
            ch = entries[bi * per : (bi + 1) * per]
            if any(any(int(x) in u_needed_set for x in u) for _, u in ch):
                cal_eb_ids.append(bi)
        if not cal_eb_ids:
            cal_eb_ids = [0]
        remap = {int(u_val): idx for idx, u_val in enumerate(u_needed_arr)}
        ju_cal_loc = np.full(ju_cal.shape, -1, dtype=np.int64)
        for r_i in range(ju_cal.shape[0]):
            for c_i in range(ju_cal.shape[1]):
                val = int(ju_cal[r_i, c_i])
                if val >= 0:
                    ju_cal_loc[r_i, c_i] = remap[val]
        pp = st.q["peak_ptr"]
        has_q = np.diff(pp) > 0
        hp_cal = torch.as_tensor(has_q[uq[u_needed_arr]], device=dev)
        ju_cal_t = torch.as_tensor(ju_cal_loc, device=dev)
    else:
        ju_cal = None
        u_needed_arr = None
        remap = {}
        cal_eb_ids = [0]
        hp_cal = None
        ju_cal_t = None

    cal_batches = {bi: to_device_async(ds[bi], dev, pin_if_cuda=True) for bi in cal_eb_ids}
    d = int(model.cfg.d)

    def _run_e2e(use_amp_flag: bool):
        dt_cal = (
            (resolve_amp_dtype(dev, use_amp=True, bit_exact=False) or torch.float32)
            if use_amp_flag
            else torch.float32
        )
        cr0 = None
        cb0 = None
        real_cal = (
            torch.zeros(len(u_needed_arr), d, device=dev, dtype=dt_cal)
            if u_needed_arr is not None
            else None
        )
        blind_cal = (
            torch.zeros(len(u_needed_arr), d, device=dev, dtype=dt_cal)
            if u_needed_arr is not None
            else None
        )
        with torch.inference_mode():
            for bi in cal_eb_ids:
                bt = cal_batches[bi]
                if use_amp_flag and cand_fn_amp is not None:
                    # `cand_fn_amp` manages its own precision context (e.g. compiled `_cand_target`)
                    cr, cb = cand_fn_amp(bt)
                elif use_amp_flag:
                    with amp_context(dev, use_amp=True, bit_exact=False):
                        cr, cb = model.cand_vectors(bt, "q")
                else:
                    with bit_exact_context(dev):
                        cr, cb = model.cand_vectors(bt, "q")
                if cr0 is None:
                    cr0, cb0 = cr.float(), cb.float()
                if real_cal is not None and blind_cal is not None:
                    ch = entries[bi * per : (bi + 1) * per]
                    pos = bt["pos"]
                    for j, (_, u) in enumerate(ch):
                        p = pos[j, : len(u)]
                        for k_i, u_val in enumerate(u):
                            loc_idx = remap.get(int(u_val))
                            if loc_idx is not None:
                                real_cal[loc_idx] = cr[j, p[k_i]].to(dt_cal)
                                blind_cal[loc_idx] = cb[j, p[k_i]].to(dt_cal)

            if ju_cal_t is not None and real_cal is not None and blind_cal is not None and hp_cal is not None:
                # Round-5 Finding #1: Stage-2 slate scoring ALWAYS runs in FP32 (`use_amp=False`) with `.float()` inputs,
                # matching production while still validating `cand_vectors` AMP + `.to(dt_cal)` quantization end-to-end.
                slate_ctx = (
                    amp_context(dev, use_amp=False, bit_exact=bit_exact) if use_amp_flag else bit_exact_context(dev)
                )
                with slate_ctx:
                    cm = ju_cal_t >= 0
                    u0 = ju_cal_t.clamp(min=0)
                    r = model.slate_logits(real_cal[u0].float(), cm)
                    bl = model.slate_logits(blind_cal[u0].float(), cm)
                    hp_b = hp_cal[u0[:, 0]]
                    z = model.comparative(r.float(), bl.float(), hp_b, cm)
                    z = torch.where(cm, z, torch.full_like(z, float("nan")))
                return (cr0, cb0, z.float())
            return (cr0, cb0)

    is_ok, _diff = verify_callable_parity(
        lambda: _run_e2e(True),
        lambda: _run_e2e(False),
        max_tol=tol,
    )
    return bool(is_ok)


def _score_bundle_accel(
    model,
    st,
    uq: np.ndarray,
    uc: np.ndarray,
    ju: np.ndarray,
    dev,
    *,
    batch_units: int = BATCH_UNITS,
    chunk: int = 16,
    bit_exact: bool | None = None,
    use_amp: bool = False,
    compile_model: bool | None = None,
    use_cuda_graph: bool | None = None,
    prefetch: int = 2,
) -> np.ndarray:
    """Bit-exact & bounded-tolerance (`<= 1e-3`) accelerated F7-AnaCross bundle scorer.

    Defaults to `use_amp=False` (FP32 storage + TF32 on Ampere/Ada/Hopper in fast mode, which achieved
    3.46x L4 speedup at 4.29e-4 <= 1e-3, avoiding the 0.0119 BF16 drift; Round-2 Finding #2).
    """
    import torch

    from pipeline.amp_utils import amp_context, enable_tf32_if_allowed, resolve_amp_dtype
    from pipeline.gpu_accel import (
        BucketedCudaGraphRunner,
        DeviceTensorAccumulator,
        PinnedPrefetchLoader,
        bit_exact_context,
        compile_requested,
        cuda_graph_requested,
        maybe_compile_bit_exact,
        resolve_verify_tolerance,
    )
    from pipeline.orth_anacross import scoring as SC

    if dev.type == "cuda":
        enable_tf32_if_allowed(bit_exact=bit_exact)

    n = len(uq)
    d = int(model.cfg.d)
    entries = SC._entries(uq, chunk)
    per = max(1, int(batch_units) // int(chunk))
    ds = SC._EntryBatches(st, entries, uc, per, False)
    batch_ids = list(range(len(ds)))

    cand_cg: BucketedCudaGraphRunner | None = None
    cand_checked = False
    eff_use_amp = bool(use_amp)
    want_compile = compile_requested(compile_model)
    want_cg = cuda_graph_requested(use_cuda_graph)
    verify_tol = resolve_verify_tolerance(bit_exact=bit_exact)

    # Round-4 Finding #1: validate opt-in use_amp=True END-TO-END (cand_vectors + slate_logits + comparative)
    # against strict FP32 eager BEFORE allocating `real`/`blind` buffers!
    if eff_use_amp and batch_ids:
        eff_use_amp = _validate_f7_amp_end_to_end(
            model, st, uq, entries, per, ds, ju, dev, bit_exact=bit_exact, max_tol=verify_tol
        )

    def _cand_fp32_eager(bt: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        with bit_exact_context(dev):
            return model.cand_vectors(bt, "q")

    def _cand_target(bt: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        with amp_context(dev, use_amp=eff_use_amp, bit_exact=bit_exact):
            return model.cand_vectors(bt, "q")

    cand_exec = _cand_target
    cand_ref = _cand_fp32_eager if eff_use_amp else _cand_target

    amp_dt = resolve_amp_dtype(dev, use_amp=eff_use_amp, bit_exact=bit_exact)
    dt = amp_dt if amp_dt is not None else torch.float32
    real = torch.zeros(n, d, device=dev, dtype=dt)
    blind = torch.zeros(n, d, device=dev, dtype=dt)

    loader = PinnedPrefetchLoader(batch_ids, lambda idx: ds[idx], dev, prefetch=prefetch, pin_memory=True)
    with torch.inference_mode():
        for i, bt in loader:
            ch = entries[i * per : (i + 1) * per]
            if not cand_checked:
                cand_checked = True
                if want_compile:
                    cand_exec, comp_info = maybe_compile_bit_exact(
                        _cand_target,
                        sample_args=(bt,),
                        compile_model=True,
                        bit_exact=bit_exact,
                        max_tol=verify_tol,
                        reference_fn=cand_ref,
                    )
                    # Round-4 Finding #1: if AMP + compile succeeded, also verify combined E2E parity vs FP32 eager
                    if eff_use_amp and comp_info.get("compiled"):
                        e2e_ok = _validate_f7_amp_end_to_end(
                            model,
                            st,
                            uq,
                            entries,
                            per,
                            ds,
                            ju,
                            dev,
                            bit_exact=bit_exact,
                            max_tol=verify_tol,
                            cand_fn_amp=cand_exec,
                        )
                        if not e2e_ok:
                            cand_exec = _cand_target
                if want_cg:
                    cand_cg = BucketedCudaGraphRunner(
                        cand_exec, dev, enabled=True, max_tol=verify_tol, reference_fn=cand_ref
                    )
            if cand_cg is not None:
                # BucketedCudaGraphRunner combines shape_key with full nested input signature (Finding #8)
                shape_key = (len(ch), int(bt["pos"].shape[1]))
                cr, cb = cand_cg(bt, shape_key=shape_key)
            else:
                cr, cb = cand_exec(bt)
            pos = bt["pos"]
            for j, (_, u) in enumerate(ch):
                p = pos[j, : len(u)]
                uu = torch.as_tensor(u, device=dev)
                real[uu] = cr[j, p].to(dt)
                blind[uu] = cb[j, p].to(dt)

    # Zero-sync on-device slate_z accumulation (one CPU transfer at end)
    pp = st.q["peak_ptr"]
    has_q = np.diff(pp) > 0
    hp = torch.as_tensor(has_q[uq], device=dev)
    n_jobs, k_slate = ju.shape
    if n_jobs == 0:
        return np.full((n_jobs, k_slate), np.nan, np.float32)

    ju_t = torch.as_tensor(ju, device=dev)

    # Round-5 Finding #1: NEVER run Stage-2 slate scoring under AMP (always FP32 with `.float()` inputs
    # for every batch size, eliminating unchecked >64-row slate AMP drift while preserving TF32 in fast mode).
    acc = DeviceTensorAccumulator()
    slate_batch = 4096
    with torch.inference_mode(), amp_context(dev, use_amp=False, bit_exact=bit_exact):
        for a in range(0, n_jobs, slate_batch):
            u = ju_t[a : a + slate_batch]
            cm = u >= 0
            u0 = u.clamp(min=0)
            r = model.slate_logits(real[u0].float(), cm)
            bl = model.slate_logits(blind[u0].float(), cm)
            hp_b = hp[u0[:, 0]]
            z = model.comparative(r.float(), bl.float(), hp_b, cm)
            z = torch.where(cm, z, torch.full_like(z, float("nan")))
            acc.append(z)
    return acc.finalize(dim=0, to_cpu=True, dtype=torch.float32).numpy()


def _score_ju_sharded(
    model_cpu,
    st,
    uq: np.ndarray,
    uc: np.ndarray,
    ju: np.ndarray,
    devices: list[str],
    *,
    batch_units: int,
    bit_exact: bool | None = None,
    use_amp: bool = False,
    chunk: int = 16,
    slate_batch: int = 4096,
) -> np.ndarray:
    """Shard whole entry batches (level 1) and whole `slate_batch` (4096-job) slate batches (level 2)
    across `devices` without regrouping (Finding #2: true `0.0` bit-exact parity vs 1-device even on
    2-candidate small slates and boundary sizes!)."""
    import copy
    import torch

    from pipeline.amp_utils import amp_context, resolve_amp_dtype
    from pipeline.gpu_accel import (
        PinnedPrefetchLoader,
        resolve_verify_tolerance,
    )
    from pipeline.multi_gpu import balanced_shards, run_parallel_on_devices
    from pipeline.orth_anacross import scoring as SC

    n_jobs, _k_slate = ju.shape
    if n_jobs == 0:
        return np.full(ju.shape, np.nan, np.float32)

    # Level 1: shard whole _EntryBatches across devices so every batch has identical k_pad (`0.0` diff!)
    entries = SC._entries(uq, chunk)
    per = max(1, int(batch_units) // int(chunk))
    ds = SC._EntryBatches(st, entries, uc, per, False)
    n_eb = len(ds)
    eb_shards = balanced_shards(n_eb, len(devices)) if n_eb > 0 else []

    eff_use_amp = bool(use_amp)
    verify_tol = resolve_verify_tolerance(bit_exact=bit_exact)
    if eff_use_amp and n_eb > 0:
        p_dev = torch.device(devices[0])
        m_val = copy.deepcopy(model_cpu).to(p_dev).eval()
        try:
            eff_use_amp = _validate_f7_amp_end_to_end(
                m_val, st, uq, entries, per, ds, ju, p_dev, bit_exact=bit_exact, max_tol=verify_tol
            )
        finally:
            del m_val

    def _run_unit_shard(dev_str: str, batch_indices: list[int]) -> list[tuple[np.ndarray, torch.Tensor, torch.Tensor]]:
        dev = torch.device(dev_str)
        amp_dt = resolve_amp_dtype(dev, use_amp=eff_use_amp, bit_exact=bit_exact)
        dt = amp_dt if amp_dt is not None else torch.float32
        model = copy.deepcopy(model_cpu).to(dev).eval()
        parts: list[tuple[np.ndarray, torch.Tensor, torch.Tensor]] = []
        try:
            loader = PinnedPrefetchLoader(batch_indices, lambda idx: ds[idx], dev, prefetch=2, pin_memory=True)
            with torch.inference_mode(), amp_context(dev, use_amp=eff_use_amp, bit_exact=bit_exact):
                for loc_i, bt in loader:
                    bi = batch_indices[loc_i]
                    ch = entries[bi * per : (bi + 1) * per]
                    cr, cb = model.cand_vectors(bt, "q")
                    pos = bt["pos"]
                    for j, (_, u) in enumerate(ch):
                        p = pos[j, : len(u)]
                        parts.append((u, cr[j, p].to(dt).detach().cpu(), cb[j, p].to(dt).detach().cpu()))
            return parts
        finally:
            del model

    n_u = len(uq)
    d = int(model_cpu.cfg.d)
    prim_dt = resolve_amp_dtype(torch.device(devices[0]), use_amp=eff_use_amp, bit_exact=bit_exact) or torch.float32
    real_cpu = torch.zeros(n_u, d, dtype=prim_dt)
    blind_cpu = torch.zeros(n_u, d, dtype=prim_dt)
    if eb_shards:
        unit_parts = run_parallel_on_devices(devices[: len(eb_shards)], _run_unit_shard, eb_shards)
        for sh_parts in unit_parts:
            for u, cr_u, cb_u in sh_parts:
                uu = torch.as_tensor(u, dtype=torch.long)
                real_cpu[uu] = cr_u.to(prim_dt)
                blind_cpu[uu] = cb_u.to(prim_dt)

    # Level 2: plan canonical `slate_batch` (4096-job) batches FIRST and dispatch WHOLE batches (Finding #2!)
    pp = st.q["peak_ptr"]
    has_q = np.diff(pp) > 0
    hp_cpu = torch.as_tensor(has_q[uq])
    sb_sz = max(1, int(slate_batch))
    canonical_slate_batches = [list(range(a, min(a + sb_sz, n_jobs))) for a in range(0, n_jobs, sb_sz)]
    sb_shards = balanced_shards(len(canonical_slate_batches), len(devices))

    # Round-5 Finding #1: NEVER run Stage-2 slate scoring under AMP (always FP32 with `.float()` inputs)
    def _run_slate_batch_shard(dev_str: str, batch_ids: list[int]) -> list[tuple[list[int], np.ndarray]]:
        dev = torch.device(dev_str)
        model = copy.deepcopy(model_cpu).to(dev).eval()
        out_parts: list[tuple[list[int], np.ndarray]] = []
        try:
            with torch.inference_mode(), amp_context(dev, use_amp=False, bit_exact=bit_exact):
                for sbi in batch_ids:
                    sh_idx = canonical_slate_batches[sbi]
                    ju_sub = ju[sh_idx]
                    used = np.unique(ju_sub[ju_sub >= 0])
                    if len(used) == 0:
                        out_parts.append((sh_idx, np.full(ju_sub.shape, np.nan, np.float32)))
                        continue
                    remap = np.full(n_u, -1, np.int64)
                    remap[used] = np.arange(len(used))
                    ju_loc = np.where(ju_sub >= 0, remap[np.maximum(ju_sub, 0)], -1)
                    used_t = torch.as_tensor(used, dtype=torch.long)
                    rv = real_cpu[used_t].to(dev, non_blocking=(dev.type == "cuda")).float()
                    bv = blind_cpu[used_t].to(dev, non_blocking=(dev.type == "cuda")).float()
                    hp = hp_cpu[used_t].to(dev, non_blocking=(dev.type == "cuda"))
                    u = torch.as_tensor(ju_loc, device=dev)
                    cm = u >= 0
                    u0 = u.clamp(min=0)
                    r = model.slate_logits(rv[u0], cm)
                    bl = model.slate_logits(bv[u0], cm)
                    hp_b = hp[u0[:, 0]]
                    z = model.comparative(r.float(), bl.float(), hp_b, cm)
                    z = torch.where(cm, z, torch.full_like(z, float("nan")))
                    out_parts.append((sh_idx, z.detach().cpu().to(torch.float32).numpy()))
            return out_parts
        finally:
            del model

    parts = run_parallel_on_devices(devices[: len(sb_shards)], _run_slate_batch_shard, sb_shards)
    out = np.full(ju.shape, np.nan, np.float32)
    for sh_parts in parts:
        for sh_idx, part in sh_parts:
            out[sh_idx] = part
    return out


def score_jobs(ckpts: list[dict[str, Any]], st, uq: np.ndarray, uc: np.ndarray, ju: np.ndarray, *,
               device: str | None = None, batch_units: int = BATCH_UNITS,
               bit_exact: bool | None = None, use_amp: bool = False,
               compile_model: bool | None = None, use_cuda_graph: bool | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Every checkpoint's job z (FP32 + TF32 on CUDA by default for <= 1e-3 parity; `use_amp=True` opt-in),
    averaged with the spread-ratio calibration. Automatically uses all available CUDA GPUs (`cuda:0`, `cuda:1`, ...)
    when `device` is None/`auto`/`cuda`:
      - Case A (`len(ckpts) >= 2`): checkpoint-parallel (1 checkpoint per GPU, exact deterministic order).
      - Case B (`len(ckpts) == 1`): whole-batch unit + slate sharding across available GPUs (`0.0` bit-exact!).
    Models stay on CPU in `ckpts` and CUDA cache is emptied afterwards."""
    import copy
    import torch

    from pipeline.amp_utils import resolve_amp_dtype
    from pipeline.multi_gpu import available_cuda_devices, run_parallel_on_devices
    from pipeline.orth_anacross import scoring as SC

    devices = available_cuda_devices(device)
    primary_dev = torch.device(devices[0])
    if len(devices) > 1 and len(ckpts) >= 2:
        def _run_ckpt(dev_str: str, ck: dict[str, Any]) -> np.ndarray:
            dev = torch.device(dev_str)
            model = copy.deepcopy(ck["model"]).to(dev).eval()
            try:
                return _score_bundle_accel(
                    model, st, uq, uc, ju, dev,
                    batch_units=batch_units, bit_exact=bit_exact, use_amp=use_amp,
                    compile_model=compile_model, use_cuda_graph=use_cuda_graph,
                )
            finally:
                del model

        zs = run_parallel_on_devices(devices, _run_ckpt, ckpts)
    elif len(devices) > 1 and len(ckpts) == 1 and len(ju) >= 2:
        zs = [_score_ju_sharded(ckpts[0]["model"], st, uq, uc, ju, devices, batch_units=batch_units, bit_exact=bit_exact, use_amp=use_amp)]
    else:
        zs = []
        try:
            for ck in ckpts:
                model = ck["model"].to(primary_dev).eval()
                zs.append(_score_bundle_accel(
                    model, st, uq, uc, ju, primary_dev,
                    batch_units=batch_units, bit_exact=bit_exact, use_amp=use_amp,
                    compile_model=compile_model, use_cuda_graph=use_cuda_graph,
                ))
                ck["model"] = model.to("cpu")
        finally:
            if primary_dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
    z, _, ens = SC.ensemble_z(zs)
    resolved_dt = resolve_amp_dtype(primary_dev, use_amp=use_amp, bit_exact=bit_exact)
    ens.update({
        "device": str(primary_dev),
        "devices": list(devices),
        "dtype": str(resolved_dt) if resolved_dt is not None else "torch.float32",
    })
    return z, ens


def row_potentials(
    ctx: dict[str, Any],
    z: np.ndarray | None,
    n_short: int,
    *,
    multispec_pool_mode: str = "linear",
) -> tuple[np.ndarray, np.ndarray]:
    """(raw potential, covered) of every shortlisted row. A row is covered when a scored context (>= 2 nodes) gives
    its node a finite potential and that context's potentials are not degenerate (std > STD_EPS). Every other row
    (singleton formula group, unreadable SMILES, molecule without a usable spectrum, no relative anywhere, a
    degenerate context) abstains: potential 0, not covered."""
    pot = np.zeros(n_short, np.float64)
    covered = np.zeros(n_short, bool)
    if z is None or not ctx["ctx_rows"]:
        return pot, covered
    B = ctx["B"]
    from pipeline.isomer_rank.contrastive import adduct_weights, lse_v1_params

    mp = lse_v1_params(multispec_pool_mode)
    if mp["active"]:
        spec_w = adduct_weights(
            [str(q.get("adduct") or "") for q in ctx["qspecs"]],
            mp["adduct_weights"],
            default=mp["unknown_adduct_weight"],
        )
        pots = potentials(B, z, list(ctx["ctx_rows"]), spec_weights=spec_w, pool_mode="lse", lse_tau=mp["anacross_tau"])
    else:
        pots = potentials(B, z, list(ctx["ctx_rows"]))
    for ci, g in ctx["ctx_rows"].items():
        ph = pots[ci][0]
        if not np.all(np.isfinite(ph)) or float(np.std(ph)) <= STD_EPS:
            continue
        pos = {n: i for i, n in enumerate(B.contexts[ci]["nodes"])}
        for r in g:
            n = int(ctx["row_node"][r])
            if n >= 0 and n in pos:
                pot[r] = float(ph[pos[n]])
                covered[r] = True
    return pot, covered


# ----------------------------------------------------------------------------- blend


def blend(sp_base: np.ndarray, pot: np.ndarray, mol_short: np.ndarray, weight: float, mode: str = "raw",
          covered: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Variance-locked blend of the raw potential into each molecule's spectral scores (module docstring, step 6),
    over each molecule's covered rows only: abstaining rows (~covered) keep sp_base exactly, and the covered rows keep
    their mean and std, so the whole molecule keeps its mean and std too (stdR = 1, 0% prior shrinkage).
    `covered` None = every row."""
    if mode not in BLEND_MODES:
        raise ValueError(f"anacross_blend_mode must be one of {BLEND_MODES}, got {mode!r}")
    w = float(weight)
    if w < 0:
        raise ValueError("anacross_weight must be >= 0")
    sb_all = np.asarray(sp_base, np.float64)
    out = sb_all.copy()
    cov_all = np.ones(len(out), bool) if covered is None else np.asarray(covered, bool)
    st = {"molecules": 0, "molecules_blended": 0, "molecules_kept": 0, "rows_covered": int(cov_all.sum()),
          "mean_std_ratio": 1.0, "max_abs_std_ratio_err": 0.0, "max_abs_mean_shift": 0.0, "rows_changed": 0}
    if w == 0.0 or not len(out):
        return out, st
    ratios, shifts = [], []
    ms = np.asarray(mol_short)
    order = np.argsort(ms, kind="stable")
    cuts = np.flatnonzero(ms[order][1:] != ms[order][:-1]) + 1
    for idx in np.split(order, cuts):
        st["molecules"] += 1
        ic = idx[cov_all[idx]]
        if len(ic) < 2:
            st["molecules_kept"] += 1
            continue
        sb, rp = sb_all[ic], np.asarray(pot[ic], np.float64)
        sd_b, sd_r = float(np.std(sb)), float(np.std(rp))
        if sd_r <= STD_EPS or sd_b <= STD_EPS:
            st["molecules_kept"] += 1
            continue
        if mode == "raw":
            mix = sb + w * rp
        else:
            mix = sb + w * ((rp - rp.mean()) / sd_r) * sd_b
        sd_m = float(np.std(mix))
        if sd_m <= STD_EPS:
            st["molecules_kept"] += 1
            continue
        out[ic] = float(np.mean(sb)) + (mix - float(np.mean(mix))) * (sd_b / sd_m)
        st["molecules_blended"] += 1
        sd_full = float(np.std(sb_all[idx]))
        ratios.append(float(np.std(out[idx])) / sd_full)
        shifts.append(abs(float(np.mean(out[idx])) - float(np.mean(sb_all[idx]))))
    if ratios:
        st["mean_std_ratio"] = float(np.mean(ratios))
        st["max_abs_std_ratio_err"] = float(np.max(np.abs(np.asarray(ratios) - 1.0)))
        st["max_abs_mean_shift"] = float(np.max(shifts))
    st["rows_changed"] = int((out != sb_all).sum())
    return out, st


# ----------------------------------------------------------------------------- entry point


def apply_mode_anacross(*, opts: Mapping[str, Any], mode_reference, mode_hide, score: np.ndarray, prior: np.ndarray,
                        mol: np.ndarray, rows: np.ndarray, keys, col: Mapping[str, np.ndarray], short: np.ndarray | None,
                        molecules: Sequence[str], n_mol: int, candidates: Path, spectra: Path,
                        smiles_loader: Callable, cache: dict | None = None, threads: int | None = None,
                        processes: int | None = None, device: str | None = None, log=print
                        ) -> tuple[np.ndarray, dict[str, Any], float]:
    """(new total score (a new array), telemetry, seconds) for one library mode. See the module docstring."""
    t0 = time.time()
    tm: dict[str, float] = {}
    score_in = np.asarray(score, np.float64)
    w = float(opts.get("anacross_weight") or 0.0)
    mode = str(opts.get("anacross_blend_mode") or "raw")
    ck_paths = _paths(opts.get("anacross_checkpoints"))
    info: dict[str, Any] = {"version": VERSION, "weight": w, "blend_mode": mode, "checkpoints": ck_paths}
    if w == 0.0 or not ck_paths or mode_reference is None:
        info["skipped"] = "weight 0, no checkpoint or no reference"
        return score_in.copy(), info, round(time.time() - t0, 3)
    if mode not in BLEND_MODES:
        raise ValueError(f"anacross_blend_mode must be one of {BLEND_MODES}, got {mode!r}")
    if not opts.get("anacross_ref_structs"):
        raise ValueError("anacross_weight > 0 requires anacross_ref_structs")
    from pipeline.isomer_rank.reference import Reference

    reference = mode_reference if hasattr(mode_reference, "spectrum_key") else Reference(mode_reference)
    c = (cache if cache is not None else {}).setdefault(CACHE_KEY, {})
    n_proc = max(1, int(processes or threads or 4))
    short_a = np.arange(len(mol), dtype=np.int64) if short is None else np.asarray(short, np.int64)

    t = time.time()
    ckpts = load_checkpoints(c, ck_paths, log=log)
    tm["checkpoints"] = round(time.time() - t, 3)
    t = time.time()
    ref_side = load_reference_side(c, reference, opts["anacross_ref_structs"], opts.get("anacross_ref_meta"), log=log)
    tm["reference"] = round(time.time() - t, 3)
    t = time.time()
    qspecs_of = read_query_spectra(c, spectra, [str(m) for m in molecules])
    hides, hide_info = read_hides(c, mode_hide, reference, [str(m) for m in molecules])
    tm["inputs"] = round(time.time() - t, 3)

    t = time.time()
    src = np.asarray(rows)[short_a]
    o = np.argsort(src, kind="stable")
    smiles_short = np.empty(len(short_a), object)
    sc = c.setdefault("smiles", {})
    need = [int(x) for x in np.unique(src) if (str(candidates), int(x)) not in sc]
    if need:
        got = smiles_loader(Path(candidates) / "candidates.parquet", np.asarray(need, np.int64))
        sc.update({(str(candidates), r): (str(s) if s is not None else "") for r, s in zip(need, got)})
    smiles_short[o] = [sc[(str(candidates), int(x))] for x in src[o]]
    cand_chem = candidate_chemistry(c, smiles_short.tolist(), n_proc)
    tm["candidate_chemistry"] = round(time.time() - t, 3)

    t = time.time()
    keys_arr = keys.to_numpy(zero_copy_only=False) if hasattr(keys, "to_numpy") else np.asarray(keys, dtype=object)
    ctx = build_contexts(ref_side=ref_side, cand_chem=cand_chem, smiles_short=smiles_short, short=short_a,
                         mol=np.asarray(mol), keys_short=np.asarray(keys_arr, dtype=object)[short_a],
                         formula_short=np.asarray(col["formula_key"])[short_a], molecules=molecules, qspecs_of=qspecs_of,
                         hides=hides, n_proc=n_proc)
    B = ctx["B"]
    tm["contexts"] = round(time.time() - t, 3)
    z = None
    ens: dict[str, Any] = {}
    n_jobs = len(B.jobs)
    if n_jobs:
        t = time.time()
        st, sinfo = B.stores(ctx["qspecs"], chem_cache=ref_side["rel_chem"])
        uq, uc, ju = B.unit_arrays()
        tm["stores"] = round(time.time() - t, 3)
        if sinfo["n_relative_entries"]:
            t = time.time()
            z, ens = score_jobs(ckpts, st, uq, uc, ju, device=device)
            tm["scoring"] = round(time.time() - t, 3)
        else:  # no candidate has a visible relative (e.g. all hidden): every row abstains, nothing to score
            ens = {"skipped": "no relative entries"}
        info["stores"] = sinfo
        info["n_units"] = int(len(uq))
        del st, uq, uc, ju
    t = time.time()
    mp_mode = str(opts.get("multispec_pool_mode") or "linear")
    pot, covered = row_potentials(ctx, z, len(short_a), multispec_pool_mode=mp_mode)
    tm["potentials"] = round(time.time() - t, 3)
    if mp_mode != "linear":
        info["multispec_pool_mode"] = mp_mode

    prior_s = np.nan_to_num(np.asarray(prior, np.float64)[short_a], nan=0.0)
    sp_base = np.nan_to_num(score_in[short_a], nan=0.0) - prior_s
    sp_new, bst = blend(sp_base, pot, np.asarray(mol)[short_a], w, mode, covered=covered)
    out = score_in.copy()
    out[short_a] = score_in[short_a] + (sp_new - sp_base)
    fin = pot[covered]
    info.update({
        "checkpoints": [{k: v for k, v in ck.items() if k != "model"} for ck in ckpts], "ensemble": ens,
        "reference_side": ref_side["info"], "hide": hide_info, "counts": {**ctx["counts"], "jobs": int(n_jobs),
                                                                             "shortlisted_rows": int(len(short_a)),
                                                                             "rows_with_potential": int(len(fin))},
        "potential": {"std": float(np.std(fin)) if len(fin) else 0.0, "max_abs": float(np.max(np.abs(fin))) if len(fin) else 0.0},
        "blend": bst, "timing_s": tm, "seconds": round(time.time() - t0, 3)})
    del B, ctx, z
    log(f"  anacross ({mode}, w={w}): {info['counts']['contexts']:,} contexts, {n_jobs:,} jobs, "
        f"{bst['molecules_blended']:,} molecules blended (stdR={bst['mean_std_ratio']:.6f}), "
        f"{info['seconds']} s")
    return out, info, info["seconds"]
