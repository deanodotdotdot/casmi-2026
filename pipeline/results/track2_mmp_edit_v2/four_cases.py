"""Phase 1, step 5: the `mmp_edit` v2 Stage-2 pools of all four cases (Condition A and B, `noref` and `twins`).

The pre-run review found that the one-session table held only Condition B `noref` pools, while Phase 2
reads both conditions in both modes. This script builds the other three cases with the SAME generator
settings (`stage1_benchmark.BENCH`: v1 and v2, Mode A seeds and Mode B grounded parents) and the SAME
Stage-1 pre-filter (`FLARE v2 + ens4`, `deep_reach_wide.score_and_select_pool_for_mol`, top `k = 8`).

The four cases, on folds 0-4 of the four dev04 datasets (the molecules of `stage1_benchmark.py`):

  B (answer deleted)  the answer's keys are deleted from the index and excluded as parents; seeds are the
                      top 5 of the mode's `wave_d_s4_t1a` ranking without the answer, top formulas come
                      from that ranking without the answer. Same as `stage1_benchmark.py`.
  A (answer present)  as in production: seeds are the top 5 of the mode's ranking (the answer may be a seed),
                      top formulas come from the full ranking, no parent is excluded and nothing is deleted.

`noref` and `twins` differ only by the mode's ranking (seeds, top formulas) and the mode's hide file. The
labels never enter generation, the pre-filter or the choice of `k`: the truth keys serve only to delete the
answer in Condition B, as the Phase 2 harness does, and to count answers in the records. A Condition B pool is
never reused for Condition A.

Two subtractions, both pre-filtered to the top 8 (the cut sees only the two Stage-1 scores):

  live      (Phase 2) the v2 rows whose key is not in the installed Reach v2 `live` pool of the same dataset,
            mode and condition (`INPUTS/track2_reach_v2/score_cache/pools/<DS>_<mode>_live.parquet`).
            Phase 2 is judged against that pool, and production holds it, so production subtracts the same.
  bench_v1  (record) the v2 rows whose key is not in the benchmark v1 pool (`stage1_prefilter._added_pool`),
            the rule of the reviewed Condition B `noref` table, which must come back row for row.

Sub-commands (CPU only; ZERO reads of CASMI 2022 transfer or CASMI 2017; writes only to this checkout's `build/`):

  generate --dataset DS [--check-noref-b]
      v1 + v2 generation of the cases not yet cached, in `build/track2_mmp_edit_v2/four_cases/stage1/`.
      `noref/B` is the cached `stage1/<DS>_stage1.json` of `stage1_benchmark.py`; `--check-noref-b`
      generates it again and fails unless the result is identical.
  select --dataset DS
      Pre-filter scores of the pairs not yet scored (the cache starts from the `noref/B` scores), the top 8
      per molecule, case and subtraction, and these outputs:
        * `build/track2_mmp_edit_v2/score_cache/pools/<DS>_<mode>_mmp_v2.parquet` (live subtraction) and
          `..._mmp_v2_benchsub.parquet` (benchmark subtraction): the harness's flat pool layout (one row per
          molecule_id, condition, key; condition "A" or "B"), rows merged with
          `deep_reach_stage.merge_reach_v2_sources` as the live stage merges an `mmp_edit` source;
        * `build/track2_mmp_edit_v2/score_cache/<DS>_<mode>_mmp_v2_gen_v1.json`: the live-subtraction rows as a
          gen file (`{"mA": {mol: rows}, "mB": {mol: rows}}`), the harness's other pool layout;
        * `build/track2_mmp_edit_v2/stage2_candidates_all/<DS>_union.parquet`: the union of the four cases'
          `(molecule_id, key)` pairs (live subtraction), with a flag for the pairs that the installed Stage-2
          score table already holds, and `<DS>.parquet`: the pairs still to score, the input of
          `stage2_merge_plan.py build`.
      It fails unless its benchmark-subtraction `noref/B` selection equals the reviewed
      `stage2_candidates/<DS>.parquet` row for row.
  report
      Gathers the datasets into `four_cases_k8.json` here.

Run: `nice -n 10 .venv/bin/python -I pipeline/results/track2_mmp_edit_v2/four_cases.py generate --dataset DS --processes 4`
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.paths import INPUTS, OUT

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage1_benchmark import BENCH, DEV04, FOLDS, V1_LIB, V2_LIB, _slim  # noqa: E402
from stage1_prefilter import SOURCE, _added_pool  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
BASE = OUT / "track2_mmp_edit_v2"
OLD_STAGE1 = BASE / "stage1"                       # noref/B generation and pre-filter scores (reviewed)
OLD_TABLES = BASE / "stage2_candidates"            # noref/B k=8 tables (reviewed, 25,455 rows)
FOUR = BASE / "four_cases"
STAGE1 = FOUR / "stage1"
CACHE_DIR = BASE / "score_cache"                   # same layout as the harness's `track2_reach_v2/score_cache/`
TABLE_DIR = CACHE_DIR / "pools"
UNION_DIR = BASE / "stage2_candidates_all"
INSTALLED = INPUTS / "track2_reach_v2" / "score_cache"   # the installed Reach v2 baseline (read-only)
SUBTRACTIONS: tuple[str, ...] = ("live", "bench_v1")

MODES: tuple[str, ...] = ("noref", "twins")
CONDS: tuple[str, ...] = ("B", "A")                # B first: the reviewed SMILES win a key's first sight
CASES: tuple[tuple[str, str], ...] = tuple((m, c) for m in MODES for c in CONDS)
K = 8
POOL_NAME = "mmp_v2"
POOL_NAME_BENCH = "mmp_v2_benchsub"
GEN_FILE = "mmp_v2_gen_v1"
# The harness's flat pool columns (`build_reach_pool.TABLE_COLS`), then this source's own columns.
TABLE_COLS: tuple[str, ...] = (
    "molecule_id", "condition", "key", "smiles", "formula_key", "sources",
    "has_vnp1", "has_vnp2", "has_regio", "has_glyco_parent", "has_glyco_core", "has_mmp_parent", "has_mmp_seed",
    "parent_modcos", "parent_n_matched", "n_routes", "min_seed_rank", "mmp_count", "ms2_support",
    "regio_subfamily", "best_parent_key", "best_reaction",
)
EXTRA_COLS: tuple[str, ...] = ("mmp_type", "gen_mode", "pf_rank", "stage1_pf_score", "stage1_ens4_z", "stage1_flare_v2")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def case_path(ds: str, mode: str, cond: str) -> Path:
    if (mode, cond) == ("noref", "B"):
        return OLD_STAGE1 / f"{ds}_stage1.json"
    return STAGE1 / f"{ds}_{mode}_{cond}.json"


# --------------------------------------------------------------------------- pure functions (unit-tested)

def seeds_and_formulas(g: pd.DataFrame | None, dels: set[str]) -> tuple[list[int], list[dict[str, Any]]]:
    """Top 2 formula keys and top 5 seeds of one molecule's ranking (`rank` order) without the keys in `dels`.

    Exactly the rule of `stage1_benchmark.py` for Condition B; Condition A passes an empty `dels`."""
    if g is None or g.empty:
        return [], []
    gb = g[~g["key"].astype(str).isin(dels)]
    seen_f: list[int] = []
    for fk in gb.sort_values("formula_rank", kind="mergesort")["formula_key"].to_numpy(np.uint64):
        if int(fk) not in seen_f:
            seen_f.append(int(fk))
            if len(seen_f) >= 2:
                break
    seeds = [
        {"smiles": str(r["smiles"]), "formula_key": int(r["formula_key"]), "rank": i, "score": float(r["score"]), "key": str(r["key"])}
        for i, (_, r) in enumerate(gb.head(5).iterrows(), start=1)
    ]
    return seen_f, seeds


def v2_pool_minus(rec: Mapping[str, Any], m: str, exclude: set[str]) -> list[dict[str, Any]]:
    """v2 rows of one molecule (Mode B first, then Mode A; first sight of a key) whose key is not in `exclude`.

    The order and the deduplication of `stage1_prefilter._added_pool`, with another set of keys removed:
    `v2_pool_minus(rec, m, <the molecule's benchmark v1 keys>) == _added_pool(rec, m, None)`."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for mode in ("v2_b", "v2_a"):
        for r in rec[mode][m]:
            k = r["key"]
            if k in exclude or k in seen:
                continue
            seen.add(k)
            out.append(dict(r, mode=mode))
    return out


def added_pools(rec: Mapping[str, Any], mids: Sequence[str], sub: str,
                live_keys: Mapping[str, set[str]] | None = None) -> dict[str, list[dict[str, Any]]]:
    """Each molecule's v2 added pool under one subtraction: `bench_v1` (the reviewed rule) or `live`."""
    if sub == "bench_v1":
        return {m: _added_pool(rec, m, None) for m in mids}
    if sub == "live":
        if live_keys is None:
            raise ValueError("the live subtraction needs the live pool's keys")
        return {m: v2_pool_minus(rec, m, set(live_keys.get(m, ()))) for m in mids}
    raise ValueError(f"unknown subtraction {sub!r}")


def select_case(
    pools: Mapping[str, Sequence[Mapping[str, Any]]],
    mids: Sequence[str],
    ens4: Mapping[tuple[str, str], float],
    fl2: Mapping[tuple[str, str], float],
    k: int,
    cfg: Any,
) -> dict[str, list[dict[str, Any]]]:
    """Top `k` of each molecule's v2 added pool by the Stage-1 pre-filter.

    Same call as `stage2_candidates.py`; the pre-filter sees only the two Stage-1 scores, never a label."""
    from pipeline.isomer_rank import deep_reach_wide as DRW

    out: dict[str, list[dict[str, Any]]] = {}
    for m in mids:
        pool = list(pools.get(m, ()))
        if not pool:
            continue
        e_map = {str(r["smiles"]): ens4.get((m, str(r["smiles"])), float("nan")) for r in pool}
        f_map = {str(r["smiles"]): fl2.get((m, str(r["smiles"])), float("nan")) for r in pool}
        sel = DRW.score_and_select_pool_for_mol(
            pool, source=SOURCE, cap=k, ens4_scores=e_map, flare2_scores=f_map, cfg=cfg, buffer_extra=0,
        )
        if sel:
            out[m] = [dict(r, pf_rank=i) for i, r in enumerate(sel, start=1)]
    return out


def union_pairs(case_sel: Mapping[tuple[str, str], Mapping[str, Sequence[Mapping[str, Any]]]]) -> tuple[pd.DataFrame, int]:
    """Union of `(molecule_id, key)` over the cases, in `CASES` order; a pair keeps the SMILES of its first case.

    Returns the table (molecule_id, key, smiles, in_<mode>_<cond> flags) and the number of pairs whose SMILES
    differs between two cases."""
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    n_conflict = 0
    conflicted: set[tuple[str, str]] = set()
    for case in CASES:
        flag = f"in_{case[0]}_{case[1]}"
        for m, sel in case_sel.get(case, {}).items():
            for r in sel:
                pk = (str(m), str(r["key"]))
                cur = rows.get(pk)
                if cur is None:
                    cur = {"molecule_id": pk[0], "key": pk[1], "smiles": str(r["smiles"]), **{f"in_{a}_{b}": False for a, b in CASES}}
                    rows[pk] = cur
                elif cur["smiles"] != str(r["smiles"]) and pk not in conflicted:
                    conflicted.add(pk)
                    n_conflict += 1
                cur[flag] = True
    cols = ["molecule_id", "key", "smiles", *[f"in_{a}_{b}" for a, b in CASES]]
    df = pd.DataFrame(list(rows.values()), columns=cols).sort_values(["molecule_id", "key"], kind="mergesort").reset_index(drop=True)
    return df, n_conflict


def pool_table(sel_by_cond: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]]) -> pd.DataFrame:
    """The harness's flat pool layout for one dataset and mode: one row per (molecule_id, condition, key)."""
    from pipeline.isomer_rank import deep_reach_stage as DRS

    recs: list[dict[str, Any]] = []
    for cond in ("A", "B"):
        sel = sel_by_cond.get(cond, {})
        mids = sorted(sel)
        merged = DRS.merge_reach_v2_sources(mids, {}, mmp_by_mol=sel)
        for m in mids:
            extra = {str(r["key"]): r for r in sel[m]}
            for r in merged.get(m, ()):
                x = extra[str(r["key"])]
                recs.append({
                    "molecule_id": str(m), "condition": cond, "key": str(r["key"]), "smiles": str(r["smiles"]),
                    "formula_key": int(r["formula_key"]), "sources": ",".join(str(s) for s in (r.get("sources") or ())),
                    **{f: bool(r.get(f, False)) for f in TABLE_COLS[6:13]},
                    "parent_modcos": float(r.get("parent_modcos", 0.0) or 0.0),
                    "parent_n_matched": int(r.get("parent_n_matched", 0) or 0),
                    "n_routes": int(r.get("n_routes", 1) or 1),
                    "min_seed_rank": int(r.get("min_seed_rank", 99) or 99),
                    "mmp_count": int(x.get("mmp_count", 0) or 0),
                    "ms2_support": 0.0,
                    "regio_subfamily": "",
                    "best_parent_key": str(r.get("best_parent_key", "") or ""),
                    "best_reaction": str(r.get("best_reaction", "") or ""),
                    "mmp_type": str(x.get("mmp_type", "") or ""),
                    "gen_mode": str(x.get("mode", "") or ""),
                    "pf_rank": int(x["pf_rank"]),
                    "stage1_pf_score": float(x.get("stage1_pf_score", float("nan"))),
                    "stage1_ens4_z": float(x.get("stage1_ens4_z", float("nan"))),
                    "stage1_flare_v2": float(x.get("stage1_flare_v2", float("nan"))),
                })
    df = pd.DataFrame(recs, columns=[*TABLE_COLS, *EXTRA_COLS])
    df["formula_key"] = df["formula_key"].astype("uint64")
    if df.duplicated(["molecule_id", "condition", "key"]).any():
        raise RuntimeError("duplicate (molecule_id, condition, key) rows")
    return df


# --------------------------------------------------------------------------- generate

def _dataset_mids(ds: str, molecules: pd.DataFrame, truth: Mapping[str, set[str]]) -> list[str]:
    sub = molecules[(molecules["dataset"].astype(str) == ds) & (molecules["fold"].astype(str).isin(FOLDS))]
    return sorted(m for m in sub["molecule_id"].astype(str).tolist() if truth.get(m))


def run_generate(ds: str, processes: int, check_noref_b: bool) -> dict[str, Any]:
    from pipeline.evaluation import frozen_baselines as FB
    from pipeline.evaluation import judge as J
    from pipeline.formula_to_isomer import mmp_edit_gen as MEG
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG
    from pipeline.formula_to_isomer.lookup import Index
    from pipeline.isomer_rank import colab_batch_score as CBS
    from pipeline.isomer_rank import virtual_np_stage as VNS
    from pipeline.isomer_rank.library_match import read_hide
    from pipeline.isomer_rank.reference import Reference
    from stage1_benchmark import run_mmp_parallel

    CBS.enforce_casmi_lock(dataset=ds)
    STAGE1.mkdir(parents=True, exist_ok=True)
    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    truth = J._load_truth_keys([ds], base=base)
    mids = _dataset_mids(ds, molecules, truth)
    del_b = {m: set(truth[m]) for m in mids}
    todo = [c for c in CASES if not case_path(ds, *c).is_file()]
    if check_noref_b:
        todo.append(("noref", "B*"))
    if not todo:
        _log(f"[{ds}] all four cases cached")
        return {}
    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", [ds], MODES)
    lib = {"v1": MEG.MMPLibrary.from_json(V1_LIB), "v2": MEG.MMPLibrary.from_json(V2_LIB)}
    cfg_v2 = asdict(MEG.MMPApplyConfig.from_library(lib["v2"]))
    spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
    CBS.enforce_casmi_lock(dataset=ds, spectra_path=spectra_path)
    fs = VNS.load_flat_spectra(spectra_path, mids)
    stats: dict[str, Any] = {}
    for mode, cond in todo:
        t0 = time.time()
        is_b = cond.startswith("B")
        dels = del_b if is_b else {m: set() for m in mids}
        rk_df = pq.read_table(base_dirs[(ds, mode)] / "ranked.parquet").to_pandas()
        by_mid = {str(m): g.sort_values("rank", kind="mergesort") for m, g in rk_df.groupby("molecule_id", sort=False)}
        top_formulas: dict[str, list[int]] = {}
        seeds: dict[str, list[dict]] = {}
        for m in mids:
            top_formulas[m], seeds[m] = seeds_and_formulas(by_mid.get(m), dels[m])
        hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
        hd, _ = read_hide(hide_p, mids, ref)
        par: dict[str, dict] = {}
        for tag, ndel in (("v1", BENCH["v1_top_n_deltas"]), ("v2", BENCH["v2_top_n_deltas"])):
            par[tag], _ = MEG.find_mmp_grounded_parents(
                mids, top_formulas, fs, ref, pidx, lib[tag], hidden=hd,
                excluded_parent_keys_by_mol=(del_b if is_b else None),
                top_n_deltas=ndel, max_parents_per_mol=BENCH["mode_b_max_parents"], min_modcos=BENCH["mode_b_min_modcos"],
            )
        a1, b1, s1 = run_mmp_parallel(V1_LIB, None, seeds, par["v1"], dels, processes)
        a2, b2, s2 = run_mmp_parallel(V2_LIB, cfg_v2, seeds, par["v2"], dels, processes)
        rec = {
            "dataset": ds, "mode": mode, "condition": cond[0], "mids": mids,
            "v1_a": {m: _slim(a1.get(m, [])) for m in mids},
            "v1_b": {m: _slim(b1.get(m, [])) for m in mids},
            "v2_a": {m: _slim(a2.get(m, [])) for m in mids},
            "v2_b": {m: _slim(b2.get(m, [])) for m in mids},
            "n_parents_v1": int(sum(len(v) for v in par["v1"].values())),
            "n_parents_v2": int(sum(len(v) for v in par["v2"].values())),
            "n_seeds": int(sum(len(v) for v in seeds.values())),
            "seconds": {"mmp_v1": s1, "mmp_v2": s2, "total": round(time.time() - t0, 1)},
        }
        if cond == "B*":
            old = json.loads(case_path(ds, "noref", "B").read_text(encoding="utf-8"))
            diffs = [t for t in ("mids", "v1_a", "v1_b", "v2_a", "v2_b") if old[t] != rec[t]]
            stats["noref_B_regenerated_identical"] = not diffs
            if diffs:
                raise RuntimeError(f"[{ds}] noref/B regenerated differs from the reviewed cache in {diffs}")
            _log(f"[{ds}] noref/B regenerated: identical to the reviewed cache")
            continue
        DC._atomic_write_json(case_path(ds, mode, cond), rec)
        stats[f"{mode}_{cond}"] = {k: rec[k] for k in ("n_parents_v1", "n_parents_v2", "n_seeds", "seconds")}
        _log(f"[{ds}/{mode}/{cond}] {json.dumps(stats[f'{mode}_{cond}'])}")
    return stats


# --------------------------------------------------------------------------- select

def run_select(ds: str, processes: int) -> dict[str, Any]:
    from pipeline.evaluation import judge as J
    from pipeline.isomer_rank import colab_batch_score as CBS
    from pipeline.isomer_rank import deep_reach_wide as DRW
    from pipeline.isomer_rank import virtual_np_stage as VNS
    from pipeline.isomer_rank.stage import read_spectra

    t0 = time.time()
    CBS.enforce_casmi_lock(dataset=ds)
    for d in (STAGE1, TABLE_DIR, UNION_DIR):
        d.mkdir(parents=True, exist_ok=True)
    recs = {c: json.loads(case_path(ds, *c).read_text(encoding="utf-8")) for c in CASES}
    mids_all = recs[("noref", "B")]["mids"]
    for c, r in recs.items():
        if r["mids"] != mids_all:
            raise RuntimeError(f"[{ds}] case {c} holds other molecules than noref/B")

    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
    kmols = list(known["mols"])
    kset = set(kmols)
    mids = [m for m in mids_all if m in kset]          # same rule as stage1_prefilter.py: no known z-scale, no pairs

    # The installed Reach v2 baseline: its live pool per mode and condition, and the pairs it has scored.
    live_keys: dict[tuple[str, str], dict[str, set[str]]] = {}
    live_files: dict[str, Any] = {}
    for mode in MODES:
        lp = INSTALLED / "pools" / f"{ds}_{mode}_live.parquet"
        lt = pq.read_table(lp, columns=["molecule_id", "condition", "key"]).to_pandas().astype(str)
        live_files[lp.name] = {"path": str(lp), "bytes": lp.stat().st_size, "sha256": _sha256(lp)}
        for cond in ("A", "B"):
            sub = lt[lt["condition"] == cond]
            live_keys[(mode, cond)] = {str(m): set(g["key"]) for m, g in sub.groupby("molecule_id")}
    inst_p = INSTALLED / f"{ds}_stage2_scores.parquet"
    inst = pq.read_table(inst_p, columns=["molecule_id", "key", "smiles"]).to_pandas().astype(str)
    live_files[inst_p.name] = {"path": str(inst_p), "bytes": inst_p.stat().st_size, "sha256": _sha256(inst_p)}
    inst_smiles = dict(zip(zip(inst["molecule_id"], inst["key"]), inst["smiles"]))

    pools = {(sub, c): added_pools(recs[c], mids, sub, live_keys[c]) for sub in SUBTRACTIONS for c in CASES}

    # Pre-filter scores: start from the reviewed noref/B scores, score only the pairs not seen yet.
    score_p = STAGE1 / f"{ds}_prefilter_scores.parquet"
    src_p = score_p if score_p.is_file() else OLD_STAGE1 / f"{ds}_prefilter_scores.parquet"
    t = pq.read_table(src_p).to_pydict()
    ens4 = {(m, s): e for m, s, e in zip(t["molecule_id"], t["smiles"], t["ens4_z"])}
    fl2 = {(m, s): f for m, s, f in zip(t["molecule_id"], t["smiles"], t["flare_v2"])}
    n_cached = len(ens4)
    pairs = list(dict.fromkeys((m, str(r["smiles"])) for pl in pools.values() for m in mids for r in pl[m]))
    miss = [p for p in pairs if p not in ens4 or p not in fl2]
    st_e: dict[str, Any] = {}
    st_f: dict[str, Any] = {}
    if miss:
        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        CBS.enforce_casmi_lock(dataset=ds, spectra_path=spectra_path)
        spec_rk = read_spectra(spectra_path, kmols, ranker_columns=True)
        # fingerprint workers run beside torch inference: keep workers + threads <= --processes
        st_e = DRW.score_pairs_ens4(kmols, miss, spectra_path, known["rk_stats"], ens4,
                                    processes=max(1, processes - 2), threads=2, spec_rk=spec_rk)
        _log(f"[{ds}] ens4: {st_e}")
        st_f = DRW.score_pairs_flare2(kmols, miss, spectra_path, fl2, processes=max(1, processes // 2), spec_rk=spec_rk)
        _log(f"[{ds}] flare2: {st_f}")
        allp = list(dict.fromkeys([*zip(t["molecule_id"], t["smiles"]), *miss]))
        DC._atomic_write_parquet(score_p, pd.DataFrame({
            "molecule_id": [m for m, _ in allp],
            "smiles": [s for _, s in allp],
            "ens4_z": [float(ens4.get(p, float("nan"))) for p in allp],
            "flare_v2": [float(fl2.get(p, float("nan"))) for p in allp],
        }))
    elif not score_p.is_file():
        DC._atomic_write_parquet(score_p, pq.read_table(src_p).to_pandas())

    cfg = DRW.WideStage1Config()
    sel = {key: select_case(pl, mids, ens4, fl2, K, cfg) for key, pl in pools.items()}

    # The reviewed noref/B table must come back row for row under its own (benchmark) subtraction.
    old = pq.read_table(OLD_TABLES / f"{ds}.parquet").to_pandas()[["molecule_id", "key", "smiles"]].astype(str)
    new_b = pd.DataFrame(
        [(m, str(r["key"]), str(r["smiles"])) for m, rows in sel[("bench_v1", ("noref", "B"))].items() for r in rows],
        columns=["molecule_id", "key", "smiles"],
    ).drop_duplicates(subset=["molecule_id", "key"])
    same_b = set(map(tuple, old.to_numpy().tolist())) == set(map(tuple, new_b.to_numpy().tolist())) and len(old) == len(new_b)
    if not same_b:
        raise RuntimeError(f"[{ds}] the noref/B selection differs from the reviewed table ({len(new_b)} vs {len(old)} rows)")

    # Answers (Condition B only; for the record, never for a choice): molecules whose answer the added pool
    # holds and the live pool does not, before the cut and in the top 8, under each subtraction.
    cdir_truth = J._load_truth_keys([ds], base=base)
    answers: dict[str, Any] = {}
    for mode in MODES:
        lk = live_keys[(mode, "B")]
        row: dict[str, Any] = {"molecules": len(mids),
                               "answer_in_live_pool": sum(1 for m in mids if lk.get(m, set()) & cdir_truth.get(m, set()))}
        for sub in SUBTRACTIONS:
            pl, sl = pools[(sub, (mode, "B"))], sel[(sub, (mode, "B"))]
            new_pre = [m for m in mids if ({r["key"] for r in pl.get(m, ())} - lk.get(m, set())) & cdir_truth.get(m, set())]
            new_k8 = [m for m in mids if ({r["key"] for r in sl.get(m, ())} - lk.get(m, set())) & cdir_truth.get(m, set())]
            row[sub] = {"new_answers_before_cut": len(new_pre), "new_answers_k8": len(new_k8),
                        "added_pool_pairs": sum(len(pl.get(m, ())) for m in mids),
                        "pairs_k8": sum(len(sl.get(m, ())) for m in mids), "new_answer_molecules_k8": sorted(new_k8)}
        answers[mode] = row

    out: dict[str, Any] = {"dataset": ds, "n_mols": len(mids_all), "n_mols_scored": len(mids),
                           "mols_not_in_known_set": sorted(set(mids_all) - set(mids)),
                           "noref_B_bench_v1_equals_reviewed_table": True, "installed_inputs": live_files,
                           "condition_B_answers": answers, "cases": {}, "files": {}}
    for sub, name in (("live", POOL_NAME), ("bench_v1", POOL_NAME_BENCH)):
        for mode in MODES:
            tbl = pool_table({"A": sel[(sub, (mode, "A"))], "B": sel[(sub, (mode, "B"))]})
            tp = TABLE_DIR / f"{ds}_{mode}_{name}.parquet"
            pq.write_table(pa.Table.from_pandas(tbl, preserve_index=False), tp, compression="zstd")
            out["files"][tp.name] = {"path": str(tp), "bytes": tp.stat().st_size, "sha256": _sha256(tp), "rows": int(len(tbl))}
            if sub == "live":
                gp = CACHE_DIR / f"{ds}_{mode}_{GEN_FILE}.json"
                DC._atomic_write_json(gp, {
                    f"m{cond}": {m: [{k: v for k, v in r.items() if k != "mode"} | {"gen_mode": r.get("mode", "")} for r in rows]
                                 for m, rows in sel[(sub, (mode, cond))].items()}
                    for cond in ("A", "B")
                })
                out["files"][gp.name] = {"path": str(gp), "bytes": gp.stat().st_size, "sha256": _sha256(gp)}
            for cond in ("A", "B"):
                c = tbl[tbl["condition"] == cond]
                out["cases"].setdefault(sub, {})[f"{mode}_{cond}"] = {
                    "added_pool_pairs": sum(len(pools[(sub, (mode, cond))].get(m, ())) for m in mids),
                    "pairs_k8": int(len(c)),
                    "molecules_with_pairs": int(c["molecule_id"].nunique()),
                    "by_type": c["mmp_type"].value_counts().to_dict(),
                }

    # The Stage-2 table: the union of the four cases (live subtraction) minus the pairs already scored.
    uni, n_conf = union_pairs({c: sel[("live", c)] for c in CASES})
    pk = list(zip(uni["molecule_id"], uni["key"]))
    uni["installed_scored"] = [p in inst_smiles for p in pk]
    uni["installed_smiles_differs"] = [p in inst_smiles and inst_smiles[p] != s for p, s in zip(pk, uni["smiles"])]
    up_all = UNION_DIR / f"{ds}_union.parquet"
    up = UNION_DIR / f"{ds}.parquet"
    DC._atomic_write_parquet(up_all, uni)
    DC._atomic_write_parquet(up, uni.loc[~uni["installed_scored"], ["molecule_id", "key", "smiles"]].reset_index(drop=True))
    for f in (up_all, up):
        out["files"][f"union/{f.name}"] = {"path": str(f), "bytes": f.stat().st_size, "sha256": _sha256(f)}
    out["union_pairs"] = int(len(uni))
    out["union_pairs_installed_scored"] = int(uni["installed_scored"].sum())
    out["union_pairs_installed_smiles_differs"] = int(uni["installed_smiles_differs"].sum())
    out["union_pairs_to_score"] = int((~uni["installed_scored"]).sum())
    out["union_molecules"] = int(uni["molecule_id"].nunique())
    out["union_pairs_smiles_differs_between_cases"] = n_conf
    out["pairs_only_in_one_case"] = {f"{a}_{b}": int((uni[f"in_{a}_{b}"] & (uni[[f"in_{x}_{y}" for x, y in CASES]].sum(axis=1) == 1)).sum()) for a, b in CASES}

    # Where the reviewed rows went: in the new table, already scored, or not selected under the live subtraction.
    live_nb = {(m, str(r["key"])) for m, rows in sel[("live", ("noref", "B"))].items() for r in rows}
    to_score = set(zip(uni.loc[~uni["installed_scored"], "molecule_id"], uni.loc[~uni["installed_scored"], "key"]))
    old_pairs = list(zip(old["molecule_id"], old["key"]))
    out["reviewed_rows"] = {
        "rows": len(old_pairs),
        "in_table_to_score": sum(1 for p in old_pairs if p in to_score),
        "already_scored_in_installed_table": sum(1 for p in old_pairs if p in inst_smiles),
        "in_live_noref_B_selection": sum(1 for p in old_pairs if p in live_nb),
        "not_selected_under_live_subtraction": sum(1 for p in old_pairs if p not in live_nb and p not in to_score and p not in inst_smiles),
        "lost": sum(1 for p in old_pairs if p in live_nb and p not in to_score and p not in inst_smiles),
    }
    if out["reviewed_rows"]["lost"]:
        raise RuntimeError(f"[{ds}] {out['reviewed_rows']['lost']} reviewed rows are selected but neither scored nor in the table")
    out["prefilter_scores"] = {"cached_pairs_at_start": n_cached, "new_pairs_scored": len(miss), "ens4": st_e, "flare2": st_f}
    out["seconds"] = round(time.time() - t0, 1)
    DC._atomic_write_json(FOUR / f"{ds}_select.json", out)
    _log(f"[{ds}] {json.dumps({k: v for k, v in out.items() if k not in ('files', 'mols_not_in_known_set', 'installed_inputs', 'condition_B_answers')})}")
    _log(f"[{ds}] answers: {json.dumps({m: {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != 'new_answer_molecules_k8'}) for k, v in r.items()} for m, r in answers.items()})}")
    return out


def run_report() -> dict[str, Any]:
    """Gather the per-dataset selections into `four_cases_k8.json` (here)."""
    per = {ds: json.loads((FOUR / f"{ds}_select.json").read_text(encoding="utf-8")) for ds in DEV04}
    gen = {}
    for ds in DEV04:
        gp = FOUR / f"{ds}_generate.json"
        if gp.is_file():
            gen[ds] = json.loads(gp.read_text(encoding="utf-8"))
    # Ring edits supported by only 2 or 3 COCONUT pairs: how many there are, and whether a rescue used one.
    lib = json.loads(V2_LIB.read_text(encoding="utf-8"))
    ring_cnt = [int(t["count"]) for t in lib["transforms"] if t["type"] == "ring_edit"]
    disjoint = json.loads((RES_DIR / "stage1_disjoint_dev04.json").read_text(encoding="utf-8"))
    ring_resc = [{k: r[k] for k in ("dataset", "molecule_id", "mmp_count", "mmp_tx")} for r in disjoint["rescues"] if r["mmp_type"] == "ring_edit"]
    low_pairs: dict[str, dict[str, int]] = {}
    for ds in DEV04:
        for mode in MODES:
            tbl = pq.read_table(TABLE_DIR / f"{ds}_{mode}_{POOL_NAME}.parquet", columns=["condition", "mmp_type", "mmp_count"]).to_pandas()
            ring = tbl[tbl["mmp_type"] == "ring_edit"]
            for cond in ("A", "B"):
                rc = ring[ring["condition"] == cond]
                low_pairs.setdefault(f"{mode}_{cond}", {})[ds] = int(rc["mmp_count"].isin([2, 3]).sum())
                low_pairs.setdefault(f"{mode}_{cond}_all_ring_edit", {})[ds] = int(len(rc))
    ring_low = {
        "ring_edit_transforms": len(ring_cnt),
        "with_pair_count_2": sum(1 for c in ring_cnt if c == 2),
        "with_pair_count_3": sum(1 for c in ring_cnt if c == 3),
        "with_pair_count_4_or_more": sum(1 for c in ring_cnt if c >= 4),
        "noref_B_ring_edit_rescues": ring_resc,
        "np_0_4_rescues_using_pair_count_2_or_3": sum(1 for r in ring_resc if r["dataset"] != "gnps_timstof_stress" and r["mmp_count"] in (2, 3)),
        "gnps_rescues_using_pair_count_2_or_3": sum(1 for r in ring_resc if r["dataset"] == "gnps_timstof_stress" and r["mmp_count"] in (2, 3)),
        "k8_pairs_from_ring_edits_with_pair_count_2_or_3": low_pairs,
    }
    np_ds = [d for d in DEV04 if d != "gnps_timstof_stress"]
    answers_np04: dict[str, Any] = {}
    for mode in MODES:
        r: dict[str, Any] = {
            "molecules": sum(per[d]["condition_B_answers"][mode]["molecules"] for d in np_ds),
            "answer_in_live_pool": sum(per[d]["condition_B_answers"][mode]["answer_in_live_pool"] for d in np_ds),
        }
        for sub in SUBTRACTIONS:
            r[sub] = {k: sum(per[d]["condition_B_answers"][mode][sub][k] for d in np_ds)
                      for k in ("new_answers_before_cut", "new_answers_k8", "added_pool_pairs", "pairs_k8")}
        answers_np04[mode] = r
    report = {
        "stage": "mmp_edit v2 Stage-2 pools of the four cases (Condition A/B x noref/twins), k = 8",
        "phase2_subtraction": "live: v2 rows whose key is not in the installed Reach v2 live pool of the same dataset, mode and condition",
        "record_subtraction": "bench_v1: v2 rows whose key is not in the benchmark v1 pool (stage1_benchmark.BENCH: Mode A 64/mol, Mode B 16 parents at modcos 0.45, 64/mol, top 200 deltas); the reviewed noref/B table",
        "installed_baseline": str(INSTALLED),
        "ring_edits_with_2_or_3_pairs": ring_low,
        "folds": sorted(FOLDS),
        "k": K,
        "bench_caps": BENCH,
        "prefilter": "deep_reach_wide.score_and_select_pool_for_mol (FLARE v2 0.55 + ens4 0.45, z within the molecule), no label",
        "casmi_files_read": 0,
        "pairs_k8_by_case_and_dataset": {sub: {f"{m}_{c}": {ds: per[ds]["cases"][sub][f"{m}_{c}"]["pairs_k8"] for ds in DEV04} for m, c in CASES}
                                         for sub in SUBTRACTIONS},
        "condition_B_new_answers_np_0_4": answers_np04,
        "condition_B_new_answers_by_dataset": {ds: {m: {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "new_answer_molecules_k8"})
                                                        for k, v in per[ds]["condition_B_answers"][m].items()} for m in MODES} for ds in DEV04},
        "union_pairs_by_dataset": {ds: per[ds]["union_pairs"] for ds in DEV04},
        "union_pairs_installed_scored_by_dataset": {ds: per[ds]["union_pairs_installed_scored"] for ds in DEV04},
        "union_pairs_to_score_by_dataset": {ds: per[ds]["union_pairs_to_score"] for ds in DEV04},
        "union_pairs_total": int(sum(per[ds]["union_pairs"] for ds in DEV04)),
        "union_pairs_installed_scored_total": int(sum(per[ds]["union_pairs_installed_scored"] for ds in DEV04)),
        "union_pairs_to_score_total": int(sum(per[ds]["union_pairs_to_score"] for ds in DEV04)),
        "union_pairs_installed_smiles_differs": {ds: per[ds]["union_pairs_installed_smiles_differs"] for ds in DEV04},
        "union_pairs_smiles_differs_between_cases": {ds: per[ds]["union_pairs_smiles_differs_between_cases"] for ds in DEV04},
        "noref_B_bench_v1_equals_reviewed_table": {ds: per[ds]["noref_B_bench_v1_equals_reviewed_table"] for ds in DEV04},
        "reviewed_rows": {ds: per[ds]["reviewed_rows"] for ds in DEV04},
        "generation": gen,
        "datasets": per,
    }
    DC._atomic_write_json(RES_DIR / "four_cases_k8.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("datasets", "generation", "condition_B_new_answers_by_dataset")}, indent=2))
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--dataset", required=True, choices=list(DEV04))
    g.add_argument("--processes", type=int, default=4)
    g.add_argument("--check-noref-b", action="store_true")
    s = sub.add_parser("select")
    s.add_argument("--dataset", required=True, choices=list(DEV04))
    s.add_argument("--processes", type=int, default=4)
    sub.add_parser("report")
    args = ap.parse_args(argv)
    if args.cmd == "generate":
        st = run_generate(args.dataset, int(args.processes), bool(args.check_noref_b))
        if st:
            gp = FOUR / f"{args.dataset}_generate.json"
            prev = json.loads(gp.read_text(encoding="utf-8")) if gp.is_file() else {}
            DC._atomic_write_json(gp, prev | st)
    elif args.cmd == "select":
        run_select(args.dataset, int(args.processes))
    else:
        run_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
