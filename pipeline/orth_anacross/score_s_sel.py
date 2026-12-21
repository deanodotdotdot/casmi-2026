"""Score every same-formula row of S_sel with an AnaCross checkpoint and run the orthogonal scorecard.

Population: `orthogonal_scorecard.load_dev04_universe(population="sel", exclude_inspected=True)` (query tier
`up_to_3_spectra`). No CASMI path, sealed_1_3 path, external-check row or confirmatory-split row is read; every file of
this scorer goes through `retrieval.Manifest` (reference, structure table, cleaned-table metadata, hide files) or the
universe's own manifest (query spectra). No rank-cutoff statistic is computed.

TIMS Bench plant standards publishes no adduct: by default (`--tims-bench-queries plain`) its spectra keep the unknown
adduct and polarity rows (deployment-faithful); `conditional_adducts` reads the cube's answer-mass-inferred view for
parity with the dev04 cube (that label cannot separate same-formula candidates).

Contexts. A context is a candidate set (nodes = distinct stereo-free canonical SMILES, sorted), an exclusion set, a
hidden-spectrum set and its query spectra:
  real    per molecule: its same-formula rows; exclusion = every member of the set (row keys and node ik14s): no
          candidate of the set is ever a relative of any candidate (strict cross-set exclusion); hidden = the
          molecule's official hide_noref spectra (strict hide_noref);
  P1      per (molecule, acquisition-compatible donor of build_compat_null_donors): the molecule's own nodes, slates
          and exclusion; hidden = own + donor hide_noref spectra; the donor's spectra as queries;
  P2      per (dataset, answer formula) with >= 2 molecules: the distinct answer structures as ONE shared context
          (exclusion = those answers, hidden = the union of the group's hide_noref spectra) scored under every member's
          spectra, so a candidate-only score gives identical potentials for every query (T = 0 exactly);
  stereo  per molecule whose rows map to different nodes after the harness's strip_stereo: the context rebuilt from
          the stripped SMILES (otherwise the stereo score equals the real score by construction, and this is counted).

Relatives of a node: the 16 reference rows of highest stereo-free Morgan r2 Tanimoto >= 0.35 within 200 Da, strictly
non-self and outside the exclusion set (retrieval.struct_topm), then those with at least one visible usable spectrum;
the model keeps the first 8. Slates: the low-diameter expander slates of the node Tanimoto matrix (slates.
structure_slates_expander, co-occurrence diameter <= 2); per spectrum the exact least-squares potential over the slates;
the row score is the mean potential over the molecule's spectra. P3 blind: every job is re-scored with every query
peak removed (z is exactly 0, so the potential is exactly 0).

`--population conf` scores the frozen S_conf confirmation instead (both splits read, restricted to conf minus the
inspected molecules; output files s_conf_*; run only with the coordinator's approval). `--extra-ckpt` (repeatable)
adds checkpoints, averaged with the AGENTS.md spread-ratio calibration (scoring.ensemble_z); `--from-z-outs` combines
saved z_out files instead of scoring (0 CU). `--ref-structs` names the reference structure table.

    .venv/bin/python -I pipeline/orth_anacross/score_s_sel.py --ckpt CKPT --out-dir OUT [--max-molecules 20]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from pipeline.evaluation import orthogonal_scorecard as OS  # noqa: E402
from pipeline.orth_anacross import common as C  # noqa: E402
from pipeline.orth_anacross import retrieval as R  # noqa: E402
from pipeline.orth_anacross import scoring as SC  # noqa: E402
from pipeline.orth_anacross import slates as SL  # noqa: E402
from pipeline.orth_anacross.contexts import Builder, potentials  # noqa: E402,F401
from pipeline.paths import INPUTS  # noqa: E402

SEED = 20261207
TIMS_BENCH_QUERY_VIEWS = ("plain", "conditional_adducts")
DID_MAX_CI_HI = 0.10
DEFAULT_PACK = ROOT / "build" / "orth_anacross" / "pack_anacross"


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ----------------------------------------------------------------------------- inputs


def query_file(dataset: str, view: str = "plain") -> str:
    if view not in TIMS_BENCH_QUERY_VIEWS:
        raise ValueError(f"unknown TIMS Bench query view {view!r}")
    if dataset == "timsbench_plant_standards" and view == "conditional_adducts":
        return f"{OS.QUERY_TIER}__conditional_adducts.parquet"
    return f"{OS.QUERY_TIER}.parquet"


def load_query_spectra(U: OS.Universe, view: str = "plain") -> dict[tuple[str, str], list[dict[str, Any]]]:
    root = Path(U.provenance["inputs_root"])
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in OS.DEV_DATASETS:
        ids = sorted(U.molecules.loc[U.molecules["dataset"] == ds, "molecule_id"].astype(str))
        if not ids:
            continue
        q = U.manifest.read_parquet(
            root / "evaluation" / ds / OS.DEV_DATASET_HASHES[ds] / "queries" / query_file(ds, view),
            columns=["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "adduct", "ionization_mode",
                     "precursor_mz", "collision_energy_ev"],
            filters=[("molecule_id", "in", ids)])
        q = q.sort_values(["molecule_id", "spectrum_id"])
        for r in q.itertuples(index=False):
            rec = C.spectrum_record(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, r.adduct,
                                    r.ionization_mode, r.collision_energy_ev)
            if len(rec["mz"]):
                out.setdefault((ds, str(r.molecule_id)), []).append(rec)
    return out


def hide_path(ds: str) -> Path:
    return INPUTS / "evaluation_runs" / ds / OS.QUERY_TIER / "hide_noref.parquet"


def load_hides(U: OS.Universe, man: R.Manifest, ref) -> tuple[dict[tuple[str, str], np.ndarray], dict[str, Any]]:
    from pipeline.isomer_rank import analogue as A

    out, info = {}, {}
    for ds in OS.DEV_DATASETS:
        ids = set(U.molecules.loc[U.molecules["dataset"] == ds, "molecule_id"].astype(str))
        if not ids:
            continue
        p = man.record(hide_path(ds), "parquet_hide")
        h, st = A.read_hide(p, ref, molecules=ids)
        info[OS.DATASET_SHORT[ds]] = st
        for m, v in h.items():
            out[(ds, str(m))] = np.asarray(v, np.int64)
    return out, info


POPULATIONS = ("sel", "conf")


def out_name(population: str, stem: str) -> str:
    """Output file name: s_sel_<stem> for S_sel, s_conf_<stem> for S_conf."""
    if population not in POPULATIONS:
        raise ValueError(f"unknown population {population!r}")
    return f"s_{population}_{stem}"


def load_universe(max_molecules: int | None, max_per_dataset: int | None, population: str = "sel") -> OS.Universe:
    """S_sel (read-time filtered: no S_conf row is loaded) or S_conf (the frozen confirmation: both splits are read and
    restricted to conf minus the inspected molecules, orthogonal_scorecard.Universe.restrict)."""
    if population not in POPULATIONS:
        raise ValueError(f"unknown population {population!r}")
    per = max_per_dataset
    if max_molecules is not None and per is None:
        per = math.ceil(max_molecules / len(OS.DEV_DATASETS))
    load_pop = "sel" if population == "sel" else "all"
    U = OS.load_dev04_universe(population=load_pop, exclude_inspected=True, max_molecules_per_dataset=per)
    if population == "conf":
        U = U.restrict("conf")
    if max_molecules is not None and U.n_molecules > max_molecules:
        keep = np.zeros(U.n_molecules, bool)
        order = np.lexsort((U.molecules["molecule_id"].astype(str).to_numpy(), U.mol_dataset))
        keep[order[:max_molecules]] = True
        U = U.subset(keep, U.population)
    return U


def eval_manifest(ref_structs: Path = R.ANADIFF_REF_TABLE) -> R.Manifest:
    from pipeline.isomer_rank import REFERENCE_DIR

    roots = [REFERENCE_DIR, Path(ref_structs), INPUTS / R.COMBINED_TABLE_NAME] + [hide_path(ds) for ds in OS.DEV_DATASETS]
    return R.Manifest(allowed_roots=roots)


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    """Everything but the model: the universe, the contexts, the stores, the units and the slate jobs."""
    from pipeline.isomer_rank import REFERENCE_DIR

    t0 = time.time()
    pop = getattr(args, "population", "sel")
    U = load_universe(args.max_molecules, args.max_molecules_per_dataset, pop)
    assert U.population == pop and U.provenance["n_external_check_rows_loaded"] == 0
    log(f"S_{pop} universe: {U.n_molecules} molecules, {len(U.rows)} same-formula rows")
    rows = U.rows
    smi = rows["smiles"].astype(str).to_numpy()
    harn = np.array([OS.strip_stereo(s) for s in smi], dtype=object)
    uniq_in = sorted(set(smi) | set(harn))
    recs = C.parallel_chem(uniq_in, processes=args.n_proc)
    strip_of = {u: (r["smiles"] if r else None) for u, r in zip(uniq_in, recs)}
    rec_of: dict[str, dict] = {}
    for r in recs:
        if r is not None:
            rec_of.setdefault(r["smiles"], r)
    node_smiles = np.array(sorted(rec_of), dtype=object)
    node_of = {s: i for i, s in enumerate(node_smiles)}
    nc = C.ChemTable([rec_of[s] for s in node_smiles])
    row_node = np.array([node_of.get(strip_of[s], -1) if strip_of[s] else -1 for s in smi], np.int64)
    row_node_h = np.array([node_of.get(strip_of[s], -1) if strip_of[s] else -1 for s in harn], np.int64)
    log(f"{len(uniq_in)} SMILES -> {len(node_smiles)} stereo-free nodes; unreadable rows {(row_node < 0).sum()}; "
        f"rows whose harness-stripped SMILES maps to another node {(row_node != row_node_h).sum()}")

    ref_structs = Path(getattr(args, "ref_structs", None) or R.ANADIFF_REF_TABLE)
    man = eval_manifest(ref_structs)
    rs = R.RefStructs.load(man, ref_structs)
    ref = R.open_reference(man, REFERENCE_DIR)
    meta = R.read_reference_meta(man, INPUTS / R.COMBINED_TABLE_NAME)
    rsp = R.RefSpectra(ref, meta, log=log)
    del meta
    ref_kidx = np.array([rsp.key_index.get(str(k), -1) for k in rs.keys], np.int64)
    n_usable = np.diff(np.r_[0, np.cumsum(rsp.sign != 0)][rsp.key_start])
    readable = np.array([isinstance(s, str) and bool(s) for s in rs.smiles]) & np.isfinite(rs.mass) & (rs.pop > 0)
    allowed = readable & (ref_kidx >= 0) & (n_usable[np.maximum(ref_kidx, 0)] > 0)
    hides, hide_info = load_hides(U, man, ref)
    qs = load_query_spectra(U, args.tims_bench_queries)
    qspecs: list[dict[str, Any]] = []
    spec_ids: dict[tuple[str, str], list[int]] = {}
    for k in sorted(qs):
        spec_ids[k] = list(range(len(qspecs), len(qspecs) + len(qs[k])))
        qspecs += qs[k]
    mol_keys = list(zip(U.mol_dataset, U.molecules["molecule_id"].astype(str)))
    gidx = {k: i for i, k in enumerate(mol_keys)}
    empty = np.zeros(0, np.int64)
    B = Builder(rs, rsp, ref_kidx, allowed, nc, node_smiles, args.n_proc)
    keys_all = rows["key"].astype(str).to_numpy()

    def excl_of(g: int, node_rows: np.ndarray) -> frozenset:
        a, z = int(U.group_ptr[g]), int(U.group_ptr[g + 1])
        nn = node_rows[a:z]
        return frozenset(set(keys_all[a:z].tolist()) | {nc.ik14[n] for n in nn[nn >= 0] if nc.ik14[n]})

    real_ctx = []
    t = time.time()
    for g in range(U.n_molecules):
        a, z = int(U.group_ptr[g]), int(U.group_ptr[g + 1])
        nodes = row_node[a:z][row_node[a:z] >= 0]
        k = mol_keys[g]
        real_ctx.append(B.add_context("real", nodes, excl_of(g, row_node), hides.get(k, empty), [spec_ids.get(k, [])],
                                      {"g": g}))
        if (g + 1) % 250 == 0:
            log(f"  real contexts {g + 1}/{U.n_molecules} ({time.time() - t:.0f} s; search {B.search_seconds:.0f} s)")
    n_real_jobs = len(B.jobs)
    donors = OS.build_compat_null_donors(U)
    donor_ctx = []
    for r in donors.dropna(subset=["donor_molecule_id"]).itertuples(index=False):
        g = gidx[(r.dataset, str(r.molecule_id))]
        dk = (r.dataset, str(r.donor_molecule_id))
        if not spec_ids.get(dk):
            continue
        c0 = B.contexts[real_ctx[g]]
        hid = np.union1d(hides.get(mol_keys[g], empty), hides.get(dk, empty))
        ci = B.add_context("donor", c0["nodes"], excl_of(g, row_node), hid, [spec_ids[dk]],
                           {"g": g, "donor": str(r.donor_molecule_id)}, slates=c0["slates"])
        donor_ctx.append(ci)
    log(f"P1 donor contexts: {len(donor_ctx)} ({time.time() - t:.0f} s)")
    twin_ctx = []
    ans = U.answer_idx
    tm = pd.DataFrame({"dataset": U.mol_dataset, "molecule_id": U.molecules["molecule_id"].astype(str).to_numpy(),
                       "formula_key": rows["formula_key"].to_numpy()[ans], "answer_key": keys_all[ans],
                       "answer_node": row_node[ans]})
    for (ds, _), grp in tm.groupby(["dataset", "formula_key"], sort=True):
        if len(grp) < 2:
            continue
        grp = grp.sort_values("molecule_id")
        first = grp.drop_duplicates("answer_key")
        first = first[first["answer_node"] >= 0]
        if len(first) < 2:
            continue
        queries = [(mid, spec_ids.get((ds, mid), [])) for mid in grp["molecule_id"]]
        queries = [q for q in queries if q[1]]
        if not queries:
            continue
        hid = np.unique(np.concatenate([hides.get((ds, m), empty) for m in grp["molecule_id"]] + [empty]))
        excl = frozenset(set(first["answer_key"]) | {nc.ik14[n] for n in first["answer_node"] if nc.ik14[n]})
        ci = B.add_context("twin", first["answer_node"].tolist(), excl, hid, [s for _, s in queries],
                           {"dataset": ds, "cand_keys": first["answer_key"].tolist(),
                            "cand_node": first["answer_node"].astype(int).tolist(), "query_mols": [m for m, _ in queries]})
        twin_ctx.append(ci)
    log(f"P2 twin contexts: {len(twin_ctx)}")
    stereo_ctx = {}
    for g in range(U.n_molecules):
        a, z = int(U.group_ptr[g]), int(U.group_ptr[g + 1])
        if np.array_equal(row_node[a:z], row_node_h[a:z]):
            continue
        k = mol_keys[g]
        nodes = row_node_h[a:z][row_node_h[a:z] >= 0]
        stereo_ctx[g] = B.add_context("stereo", nodes, excl_of(g, row_node_h), hides.get(k, empty), [spec_ids.get(k, [])],
                                      {"g": g})
    log(f"stereo contexts: {len(stereo_ctx)}; building stores")
    st, sinfo = B.stores(qspecs)
    uq, uc, ju = B.unit_arrays()
    infos = [B.contexts[c]["info"] for c in real_ctx]
    diam = []
    for c in real_ctx[: min(len(real_ctx), 400)]:
        cx = B.contexts[c]
        if len(cx["nodes"]) > 8:
            diam.append(SL.graph_diagnostics(cx["slates"], len(cx["nodes"]))["diameter"])
    slate_stats = {"n_real_contexts": len(real_ctx), "n_real_slates": int(sum(len(B.contexts[c]["slates"]) for c in real_ctx)),
                   "max_nodes": int(max((i["n_nodes"] for i in infos), default=0)),
                   "all_connected": bool(all(i.get("connected", True) for i in infos)),
                   "max_cooccurrence_diameter_first400": max(diam) if diam else None}
    om = man.to_json()
    prep = {"U": U, "B": B, "stores": st, "units_q": uq, "units_c": uc, "job_units": ju, "n_real_jobs": n_real_jobs,
            "real_ctx": real_ctx, "donor_ctx": donor_ctx, "twin_ctx": twin_ctx, "stereo_ctx": stereo_ctx,
            "row_node": row_node, "row_node_h": row_node_h, "smi": smi, "harn": harn, "spec_ids": spec_ids,
            "mol_keys": mol_keys, "manifest": man,
            "info": {"population": pop, "n_molecules": int(U.n_molecules), "n_rows": int(len(rows)), "n_nodes": int(len(node_smiles)),
                     "n_query_spectra": len(qspecs), "molecules_without_spectra": int(sum(1 for k in mol_keys if k not in spec_ids)),
                     "unreadable_rows": int((row_node < 0).sum()),
                     "rows_whose_harness_strip_maps_to_another_node": int((row_node != row_node_h).sum()),
                     "stereo_contexts": len(stereo_ctx), "n_units": int(len(uq)), "n_jobs": int(len(ju)),
                     "n_real_jobs": n_real_jobs, "n_donor_contexts": len(donor_ctx), "n_twin_contexts": len(twin_ctx),
                     "struct_search_seconds": round(B.search_seconds, 1), "hide": hide_info, "stores": sinfo,
                     "slates": slate_stats, "tims_bench_query_view": args.tims_bench_queries,
                     "reference_pool_allowed": int(allowed.sum()), "prepare_seconds": round(time.time() - t0, 1),
                     "n_locked_paths_opened_reference_side": om["n_locked_paths_opened"]}}
    assert slate_stats["all_connected"]
    log(f"prepared: {json.dumps({k: v for k, v in prep['info'].items() if not isinstance(v, dict)})}")
    return prep


# ----------------------------------------------------------------------------- potentials and the scorecard


def row_scores(prep: dict[str, Any], pots: dict[int, np.ndarray], ctx_of_g: dict[int, int] | Sequence[int],
               node_rows: np.ndarray) -> np.ndarray:
    U, B = prep["U"], prep["B"]
    out = np.full(len(U.rows), np.nan)
    items = ctx_of_g.items() if isinstance(ctx_of_g, dict) else enumerate(ctx_of_g)
    for g, ci in items:
        a, z = int(U.group_ptr[g]), int(U.group_ptr[g + 1])
        pos = {n: i for i, n in enumerate(B.contexts[ci]["nodes"])}
        nr = node_rows[a:z]
        out[a:z] = [pots[ci][0][pos[n]] if n >= 0 else np.nan for n in nr]
    return out


def _wboot(per: pd.DataFrame, col: str, w: str, cl: str, n_boot: int = 2000, seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    per = per.dropna(subset=[col])
    if not len(per):
        return {"n_strata": 0, "mean_dz": None, "ci95": [None, None]}
    sw = (per[col] * per[w]).groupby(per[cl]).sum().to_numpy()
    ww = per.groupby(cl)[w].sum().to_numpy()
    k = len(sw)
    ix = rng.integers(0, k, (n_boot, k))
    bs = sw[ix].sum(1) / ww[ix].sum(1)
    return {"n_strata": int(len(per)), "clusters": int(k), "mean_dz": float(sw.sum() / ww.sum()),
            "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]}


def exposure_did(rows: pd.DataFrame, score_col: str, control_col: str, *, n_boot: int = 2000) -> dict[str, Any]:
    """Seen-minus-unseen rival z-score shift of `score_col` minus that of `control_col` (the F2-DiffCross-v2 exposure
    difference-in-differences): strata molecule x Tanimoto-to-answer bin, weights min(n_seen, n_unseen), scaffold
    cluster bootstrap."""
    d = rows[np.isfinite(rows[score_col]) & np.isfinite(rows[control_col])].copy()
    for c in (score_col, control_col):
        g = d.groupby("molecule_id")[c]
        d[f"z_{c}"] = (d[c] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    d = d.dropna(subset=[f"z_{score_col}", f"z_{control_col}"])
    d = d[~d["is_answer"].astype(bool)]
    out: dict[str, Any] = {}
    for lvl in ("train_pos", "train_neg_only"):
        dd = d[d["exposure"].isin([lvl, "unseen"])].copy()
        dd["x"] = (dd["exposure"] == lvl).astype(float)
        dd["stratum"] = dd["molecule_id"].astype(str) + "|" + dd["tbin"].astype(str)
        stt = dd.groupby("stratum").filter(lambda s: s["x"].nunique() == 2)
        if not len(stt):
            out[lvl] = {"n_strata": 0, "n_seen_rivals": int((dd["x"] == 1).sum())}
            continue
        rec = []
        for _, s in stt.groupby("stratum"):
            m1, m0 = s["x"] == 1, s["x"] == 0
            ds_ = s.loc[m1, f"z_{score_col}"].mean() - s.loc[m0, f"z_{score_col}"].mean()
            dc = s.loc[m1, f"z_{control_col}"].mean() - s.loc[m0, f"z_{control_col}"].mean()
            rec.append({"did": ds_ - dc, "shift_signal": ds_, "shift_control": dc, "w": float(min(m1.sum(), m0.sum())),
                        "scaf": str(s["scaffold_group_id"].iloc[0])})
        per = pd.DataFrame(rec)
        out[lvl] = {"did_signal_minus_control": _wboot(per, "did", "w", "scaf", n_boot),
                    "shift_signal": _wboot(per, "shift_signal", "w", "scaf", n_boot),
                    "shift_control": _wboot(per, "shift_control", "w", "scaf", n_boot),
                    "n_seen_rivals": int((dd["x"] == 1).sum()), "n_unseen_rivals": int((dd["x"] == 0).sum())}
    tp = out.get("train_pos", {}).get("did_signal_minus_control", {})
    hi = (tp.get("ci95") or [None, None])[1]
    out["gate"] = {"rule_strict": f"PASS iff the training-positive DiD 95% CI upper bound <= +{DID_MAX_CI_HI} z",
                   "status_strict": "NOT_COMPUTED" if hi is None else ("PASS" if hi <= DID_MAX_CI_HI else "FAIL")}
    return out


def exposure_categories(pack_dir: Path, keys: Sequence[str]) -> np.ndarray:
    """unseen / train_pos (a training slate answer or pair molecule) / train_neg_only (training rival only)."""
    mt = pd.read_parquet(Path(pack_dir) / "molecules.parquet",
                         columns=["ik14", "split", "role_slate_answer", "role_slate_rival", "role_pair"])
    mt = mt[mt["split"] == 0].set_index("ik14")
    pos = set(mt.index[mt["role_slate_answer"] | mt["role_pair"]])
    neg = set(mt.index[mt["role_slate_rival"]]) - pos
    return np.array(["train_pos" if k[:14] in pos else ("train_neg_only" if k[:14] in neg else "unseen") for k in keys],
                    dtype=object)


def finish(prep: dict[str, Any], z_out: np.ndarray, z_blind: np.ndarray, args: argparse.Namespace,
           extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Row scores, P1 / P2 / P3 controls, exposure DiD and the orthogonal scorecard from the job z values."""
    t0 = time.time()
    U, B = prep["U"], prep["B"]
    rows = U.rows
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pop = getattr(args, "population", "sel")
    nm = lambda stem: out_dir / out_name(pop, stem)  # noqa: E731
    real_ctx = prep["real_ctx"]
    pots = potentials(B, z_out, real_ctx)
    real = row_scores(prep, pots, real_ctx, prep["row_node"])
    nr = prep["n_real_jobs"]
    zb = np.full_like(z_out, np.nan)
    zb[:nr] = z_blind
    blind = row_scores(prep, potentials(B, zb, real_ctx), real_ctx, prep["row_node"])
    stereo = real.copy()
    if prep["stereo_ctx"]:
        sp = potentials(B, z_out, list(prep["stereo_ctx"].values()))
        st_rows = row_scores(prep, sp, prep["stereo_ctx"], prep["row_node_h"])
        for g in prep["stereo_ctx"]:
            a, z = int(U.group_ptr[g]), int(U.group_ptr[g + 1])
            stereo[a:z] = st_rows[a:z]
    fin = np.isfinite(real)
    vb = blind[np.isfinite(blind)]
    zbf = z_blind[np.isfinite(z_blind)]
    res: dict[str, Any] = {"schema": f"orth_anacross_s_{pop}/v1", "checkpoint": str(args.ckpt),
                           "extra_checkpoints": [str(x) for x in (getattr(args, "extra_ckpt", None) or [])], **prep["info"],
                           "frac_rows_scored": float(fin.mean()), "aggregation": "mean over up to 3 spectra of the LS potential",
                           "p3_blind_job_z_max_abs": float(np.max(np.abs(zbf))) if len(zbf) else 0.0,
                           "p3_blind_max_abs": float(np.max(np.abs(vb))) if len(vb) else 0.0,
                           "p3_stereo_max_abs_diff": float(np.nanmax(np.abs(stereo[fin] - real[fin]))) if fin.any() else None,
                           "stereo_rows_changed_by_strip": int((prep["smi"] != prep["harn"]).sum()),
                           **(extra or {})}
    log(f"real: finite {res['frac_rows_scored']:.4f}; blind max|S| {res['p3_blind_max_abs']}; "
        f"stereo max|dS| {res['p3_stereo_max_abs_diff']}")
    null_frames = []
    dp = potentials(B, z_out, prep["donor_ctx"])
    for ci in prep["donor_ctx"]:
        c = B.contexts[ci]
        g = c["g"]
        a, z = int(U.group_ptr[g]), int(U.group_ptr[g + 1])
        pos = {n: i for i, n in enumerate(c["nodes"])}
        f = pd.DataFrame({k: rows[k].iloc[a:z].to_numpy() for k in OS.KEY_COLS})
        f["donor_molecule_id"] = c["donor"]
        f["score"] = [dp[ci][0][pos[n]] if n >= 0 else np.nan for n in prep["row_node"][a:z]]
        null_frames.append(f)
    null_scores = pd.concat(null_frames, ignore_index=True) if null_frames else None
    tp = potentials(B, z_out, prep["twin_ctx"])
    rec: dict[str, list[Any]] = {"dataset": [], "spectrum_molecule_id": [], "candidate_key": [], "score": []}
    for ci in prep["twin_ctx"]:
        c = B.contexts[ci]
        pos = {n: i for i, n in enumerate(c["nodes"])}
        for qi, mid in enumerate(c["query_mols"]):
            for key, node in zip(c["cand_keys"], c["cand_node"]):
                rec["dataset"].append(str(c["dataset"]))
                rec["spectrum_molecule_id"].append(str(mid))
                rec["candidate_key"].append(str(key))
                rec["score"].append(float(tp[ci][qi][pos[node]]))
    twin = pd.DataFrame(rec)
    twin.to_parquet(nm("twin_scores.parquet"), index=False)
    res["p2_twin_score_rows"] = int(len(twin))
    res["p2_twin_context"] = ("shared per (dataset, answer formula): one candidate context (answers only, exclusion = the "
                              "answers, hidden = the union of the group's hide_noref spectra) for every query spectrum")
    if len(twin):
        res["p2_twin_swap_direct"] = OS.twin_swap_statistic(OS.build_twin_swap_pairs(U), twin, n_boot=args.n_boot)
    frame = pd.DataFrame({c: rows[c] for c in OS.KEY_COLS})
    frame["score"] = real
    to_frame = lambda v: frame.drop(columns=["score"]).assign(score=v)  # noqa: E731
    pd.concat([frame.rename(columns={"score": "real"}), pd.DataFrame({"blind": blind, "stereo": stereo})], axis=1) \
        .to_parquet(nm("scores.parquet"), index=False)
    if null_scores is not None:
        null_scores.to_parquet(nm("null_scores.parquet"), index=False)
    res["p1_null_rows"] = 0 if null_scores is None else int(len(null_scores))
    if getattr(args, "pack", None) and Path(args.pack).is_dir():
        ex = rows[["dataset", "molecule_id", "is_answer", "scaffold_group_id"]].copy()
        ex["exposure"] = exposure_categories(args.pack, rows["key"].astype(str).tolist())
        tan = np.full(len(rows), np.nan)
        bits = B.node_bits.astype(np.float64)
        rn = prep["row_node"]
        for g in range(U.n_molecules):
            a, z = int(U.group_ptr[g]), int(U.group_ptr[g + 1])
            an = rn[U.answer_idx[g]]
            if an < 0:
                continue
            fa = bits[an]
            fb = bits[np.maximum(rn[a:z], 0)]
            inter = fb @ fa
            uni = fb.sum(1) + fa.sum() - inter
            tan[a:z] = np.where(uni > 0, inter / np.maximum(uni, 1), 1.0)
        ex["tbin"] = np.digitize(np.nan_to_num(tan, nan=-1.0), [0.2, 0.35, 0.5, 0.65, 0.8])
        ex["f7"] = real
        ex["flare_v2"] = rows["flare_v2"].to_numpy(np.float64) if "flare_v2" in rows.columns else np.nan
        ex["molecule_id"] = ex["dataset"].astype(str) + "|" + ex["molecule_id"].astype(str)
        res["exposure_counts"] = {k: int(v) for k, v in ex.loc[~ex["is_answer"].astype(bool), "exposure"].value_counts().items()}
        res["exposure_did_vs_flare_v2"] = exposure_did(ex, "f7", "flare_v2", n_boot=args.n_boot)
    if not args.skip_evaluate:
        res["scorecard"] = OS.evaluate_signal(U, frame, name="f7_anacross", null_scores=null_scores,
                                              blind_scores=to_frame(blind), stereo_scores=to_frame(stereo),
                                              twin_scores=twin if len(twin) else None, n_knockoffs=args.n_knockoffs,
                                              n_boot=args.n_boot, seed=0, log=log)
    om_u = U.manifest.to_json()
    om_r = prep["manifest"].to_json()
    res["opened_path_manifest"] = {"universe": om_u, "reference_side": om_r}
    res["locked_paths_opened"] = int(om_u["n_locked_paths_opened"] + om_r["n_locked_paths_opened"])
    assert res["locked_paths_opened"] == 0
    res["finish_seconds"] = round(time.time() - t0, 1)
    nm("scorecard.json").write_text(json.dumps(OS._round(res), indent=1, sort_keys=True, default=float))
    log(f"wrote {nm('scorecard.json')}")
    return res


def checkpoints(args: argparse.Namespace) -> list[Path]:
    """--ckpt then every --extra-ckpt, in order."""
    return [Path(args.ckpt)] + [Path(x) for x in (getattr(args, "extra_ckpt", None) or [])]


def reconstruction_digest(prep: dict[str, Any]) -> str:
    """SHA-256 of the score-reconstruction identities and order: universe rows (dataset, molecule_id, key, orig_row),
    group boundaries, node mappings, job-to-context refs and per-context node/slate/meta order."""
    import hashlib

    if "U" not in prep or "B" not in prep:
        return ""
    h = hashlib.sha256()
    h.update(b"orth_anacross_recon/v1")
    U, B = prep["U"], prep["B"]
    rows = U.rows
    for col in ("dataset", "molecule_id", "key", "orig_row"):
        if col in rows.columns:
            vals = rows[col].astype(str).tolist()
            h.update(f"|col:{col}:{len(vals)}|".encode())
            h.update("\x1f".join(vals).encode())
    for tag, arr in (("group_ptr", U.group_ptr), ("row_node", prep["row_node"]), ("row_node_h", prep["row_node_h"])):
        a = np.ascontiguousarray(np.asarray(arr, np.int64))
        h.update(f"|{tag}:{a.shape!r}|".encode())
        h.update(a.tobytes())
    refs_arr = np.ascontiguousarray(np.asarray(B.refs, np.int64))
    h.update(f"|refs:{refs_arr.shape!r}|".encode())
    h.update(refs_arr.tobytes())
    ctx_map = {
        "real_ctx": [int(ci) for ci in prep["real_ctx"]],
        "donor_ctx": [int(ci) for ci in prep["donor_ctx"]],
        "twin_ctx": [int(ci) for ci in prep["twin_ctx"]],
        "stereo_ctx": sorted((int(g), int(ci)) for g, ci in prep["stereo_ctx"].items()),
        "contexts": [
            {
                "kind": cx["kind"],
                "nodes": [int(n) for n in cx["nodes"]],
                "cand_rows": [int(c) for c in cx["cand_rows"]],
                "slates": [[int(x) for x in sl] for sl in cx["slates"]],
                "queries": [[int(s) for s in q] for q in cx["queries"]],
                "meta": {k: cx[k] for k in ("g", "donor", "dataset", "cand_keys", "cand_node", "query_mols") if k in cx},
            }
            for cx in B.contexts
        ],
    }
    h.update(json.dumps(ctx_map, sort_keys=True, separators=(",", ":")).encode())
    return h.hexdigest()


def load_z_outs(paths: Sequence[str | Path], *, job_units: np.ndarray, n_real_jobs: int, bundle_digest: str,
                population: str, allow_legacy: bool = False) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Combine saved z_out files (one per checkpoint: z_out, z_blind, population, bundle_digest) with the
    spread-ratio calibration of scoring.ensemble_z (0 CU). Every file must belong to this bundle: the same
    bundle_digest (scoring.bundle_digest: population, real-job count, unit and job arrays) and population, z_out of
    the job array's shape with finite values exactly at its valid slots (job_units >= 0) and NaN at the padding, and
    z_blind of shape (n_real_jobs, K) with the same mask over the real jobs. A file without a digest (written before
    the digest existed) is refused unless `allow_legacy`; its shapes and masks are still checked. ValueError on any
    mismatch."""
    ju = np.asarray(job_units)
    nr = int(n_real_jobs)
    valid = ju >= 0
    zs, zbs, legacy = [], [], []
    for p in paths:
        with open(p, "rb") as fh:
            z = np.load(fh, allow_pickle=False)
            files = set(z.files)
            if not {"z_out", "z_blind"} <= files:
                raise ValueError(f"{p}: not a z_out file (needs z_out and z_blind)")
            zo, zb = z["z_out"], z["z_blind"]
            dig = str(z["bundle_digest"][0]) if "bundle_digest" in files else None
            pop = str(z["population"][0]) if "population" in files else None
        if dig is None:
            if not allow_legacy:
                raise ValueError(f"{p}: no bundle_digest (a file written before the digest); pass --allow-legacy-z-out "
                                 "only when you know it was scored on this bundle")
            legacy.append(str(p))
        elif dig != bundle_digest:
            raise ValueError(f"{p}: bundle_digest {dig[:12]}... is not this bundle's ({bundle_digest[:12]}...)")
        if pop is not None and pop != population:
            raise ValueError(f"{p}: population {pop!r}, this run scores {population!r}")
        if zo.shape != ju.shape:
            raise ValueError(f"{p}: z_out shape {zo.shape}, the bundle's jobs {ju.shape}")
        if zb.shape != (nr, ju.shape[1]):
            raise ValueError(f"{p}: z_blind shape {zb.shape}, expected {(nr, ju.shape[1])}")
        if not np.array_equal(np.isfinite(zo), valid):
            raise ValueError(f"{p}: z_out is not finite exactly at the bundle's valid job slots")
        if not np.array_equal(np.isfinite(zb), valid[:nr]):
            raise ValueError(f"{p}: z_blind is not finite exactly at the bundle's valid real-job slots")
        zs.append(zo)
        zbs.append(zb)
    if not zs:
        raise ValueError("no z_out file")
    z_out, z_blind, info = SC.ensemble_z(zs, nr, zbs)
    info.update({"z_out_files": [str(p) for p in paths], "bundle_digest": bundle_digest, "legacy_files": legacy})
    return z_out, z_blind, info


def score_checkpoint(ckpt: Path, st, uq: np.ndarray, uc: np.ndarray, ju: np.ndarray, nr: int, device: torch.device,
                     batch_units: int, workers: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(z of every job, blind z of every real job) of one checkpoint."""
    model = SC.load_model(ckpt, device)
    z_out = SC.score_bundle(model, st, uq, uc, ju, device, batch_units=batch_units, workers=workers, log=log)
    used = np.unique(ju[:nr][ju[:nr] >= 0])
    remap = np.full(len(uq), -1, np.int64)
    remap[used] = np.arange(len(used))
    z_blind = SC.score_bundle(model, st, uq[used], uc[used], np.where(ju[:nr] >= 0, remap[np.maximum(ju[:nr], 0)], -1),
                              device, no_peaks=True, batch_units=batch_units, workers=workers, log=log)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return z_out, z_blind


def run_local(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    prep = prepare(args)
    st, uq, uc, ju = prep["stores"], prep["units_q"], prep["units_c"], prep["job_units"]
    nr = prep["n_real_jobs"]
    t = time.time()
    if getattr(args, "from_z_outs", None):
        pop = getattr(args, "population", "sel")
        recon = reconstruction_digest(prep)
        z_out, z_blind, ens = load_z_outs(args.from_z_outs, job_units=ju, n_real_jobs=nr, population=pop,
                                          bundle_digest=SC.bundle_digest(pop, nr, uq, uc, ju, st, recon_digest=recon),
                                          allow_legacy=bool(getattr(args, "allow_legacy_z_out", False)))
        return finish(prep, z_out, z_blind, args, {"z_source": "from_z_outs", "ensemble": ens,
                                                   "total_seconds": round(time.time() - t0, 1)})
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    zs, zbs = [], []
    for ck in checkpoints(args):
        z, zb = score_checkpoint(ck, st, uq, uc, ju, nr, device, args.batch_units)
        zs.append(z)
        zbs.append(zb)
    z_out, z_blind, ens = SC.ensemble_z(zs, nr, zbs)
    log(f"scored {len(ju)} jobs ({len(uq)} units) + {nr} blind jobs x {len(zs)} checkpoint(s) in {time.time() - t:.0f} s")
    return finish(prep, z_out, z_blind, args, {"scoring_seconds": round(time.time() - t, 1), "device": str(device),
                                               "ensemble": ens, "total_seconds": round(time.time() - t0, 1)})


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--extra-ckpt", type=Path, action="append", default=None,
                    help="a further checkpoint (repeatable): z averaged with the 1.25x spread-ratio calibration")
    ap.add_argument("--from-z-outs", type=Path, nargs="+", default=None,
                    help="combine saved z_out.npz files (one per checkpoint) instead of scoring (0 CU)")
    ap.add_argument("--allow-legacy-z-out", action="store_true",
                    help="accept --from-z-outs files without a bundle_digest (shapes and masks still checked)")
    ap.add_argument("--population", choices=POPULATIONS, default="sel",
                    help="sel: S_sel (default); conf: the frozen S_conf confirmation (coordinator approval only)")
    ap.add_argument("--ref-structs", type=Path, default=R.ANADIFF_REF_TABLE, help="reference structure table")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK, help="pack directory (exposure categories)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-units", type=int, default=512)
    ap.add_argument("--n-proc", type=int, default=8)
    ap.add_argument("--n-knockoffs", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--tims-bench-queries", choices=TIMS_BENCH_QUERY_VIEWS, default="plain")
    ap.add_argument("--max-molecules", type=int, default=None, help="smoke runs only")
    ap.add_argument("--max-molecules-per-dataset", type=int, default=None, help="smoke runs only")
    ap.add_argument("--skip-evaluate", action="store_true", help="score and audit only (smoke runs)")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    run_local(build_argparser().parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
