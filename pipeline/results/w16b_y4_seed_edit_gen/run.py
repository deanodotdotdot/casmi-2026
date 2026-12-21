"""Track Y4: condition-symmetric seed-edit pools (Method C of Track Y3) for the Big 1C placer. CPU only, 0 CU.

For each canonical `boardsim_ac dev_2_3` primary query (1,175) and each placer condition (`A_twins`, `A_noref`,
`A_unannot`, `B_tier3a`, `B_tier3b`) this builds the seed-edit pool from that condition's own inputs:
  * seeds: the condition's surviving known rows in the replayed pipeline order (`replay_molecule` -> `perm`), minus
    protected and Enveda-180-only keys (the same rule in every condition), Top-25 kept with their rank;
  * blind Top-3 formulas: the condition's surviving known rows grouped by formula, ranked by formula LLR (the rule of
    Big 1B-SYM and of Big 1C's `episodes.blind_top3`);
  * known-key filter: the formula index at each blind formula minus the condition's deletion set (nothing for A, the
    answer keys for `B_tier3a`, the T >= 0.72 congener set over the index plus the context's Tier 3B set for
    `B_tier3b`), plus the condition's surviving known rows.
The answer and the condition never reach the generator (`pipeline/seed_edit_gen`): it receives seeds, formulas and the
effective known-key sets only.

Stages (python -I, single-thread math, nice -n 10, at most 4 worker processes):
  prepare  cohort, BoardSimContext, replay of the 5 conditions          -> build/.../prep.json.gz
  edits    C1/C2/C4 edits of every distinct seed (4 workers)            -> build/.../edits.jsonl.gz
  score    ens4 cosines of every distinct (molecule, product) pair      -> build/.../ens4_<dataset>.parquet
  emit     per (molecule, condition, config): Top-25 after lazy keys    -> build/.../pools_<config>.parquet (+ eval)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.paths import INPUTS, OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK = OUT / "w16b_y4_seed_edit_gen"
PROFILE = "w15_0492_anacross"
FOLDS = ["0", "1", "2", "3", "4"]
CONDITIONS = ("A_twins", "A_noref", "A_unannot", "B_tier3a", "B_tier3b")
COND_TO_STRATUM = {"A_twins": "Class1_twins", "A_noref": "Class2A_coconut", "A_unannot": "Class2B_unannot",
                   "B_tier3a": "Class3A_1hop", "B_tier3b": "Class3B_cluster"}
N_SEEDS = 25
TOP_N = 25
MAX_WORKERS = 4
T07 = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"


def log(s):
    print(time.strftime("%H:%M:%S"), s, flush=True)


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False, sort_keys=False) + "\n")


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def guard_for(name):
    from pipeline.results.w15_ma1a_lite.read_guard import ReadGuard
    return ReadGuard(HERE / name, extra_protected=[INPUTS / "evaluation_runs", INPUTS / "track2_reach_v2", T07])


def read_cohort():
    """Canonical dev_2_3 primary pool (the Big 1B-SYM and Big 1C rule): the manifest is split over its dev04 rows;
    no candidate, spectrum or score payload is opened before `guard.dev_ids` is set to the 1,175 ids."""
    from pipeline.evaluation import boardsim_ac_data as BAD
    from pipeline.evaluation import identity
    pq.read_table(INPUTS / "dev04_cube/molecules.parquet", filters=[("is_dev04", "==", True), ("fold", "in", FOLDS)],
                  columns=["molecule_id"])
    raw = pq.read_table(INPUTS / "eval_boardsim_ac/timstof_np_expanded.parquet",
                        filters=[("is_dev04", "==", True), ("fold", "in", FOLDS)]).to_pandas()
    assigned = BAD.assign_congener_clusters(raw, tau_cluster=0.72)
    dev = BAD.filter_manifest_by_split(assigned, split="dev_2_3")
    q = dev[dev.in_primary_pool].copy().sort_values(["dataset", "molecule_id"]).reset_index(drop=True)
    assert q.is_dev04.all() and q.fold.astype(str).isin(FOLDS).all() and q.board_split.eq("dev_2_3").all()
    assert not q.molecule_id.duplicated().any()
    assert not q.cluster_id.astype(str).map(BAD.cluster_is_sealed).any(), "a dev_2_3 row hashes to a sealed cluster"
    for ds in q.dataset.unique():
        BAD.assert_no_casmi([ds])
    protected = set(identity.load_protected(ROOT / "legacy-pipeline/benchmark/frozen")["keys"])
    acc = {k for s in q.accepted_keys_csv.fillna("").astype(str) for k in s.split(",") if k}
    assert not set(q.primary_key) & protected and not acc & protected
    return q, protected


def blind_top3(df):
    """Top-3 formulas of the condition's surviving known rows by formula LLR (label-free; Big 1C `blind_top3`)."""
    if df is None or df.empty:
        return []
    fg = df.groupby("formula_key", sort=False)["formula_llr"].max().sort_values(ascending=False, kind="stable")
    return [(int(k), float(v)) for k, v in fg.iloc[:3].items()]


# ------------------------------------------------------------------------------------------------------- prepare
def prepare(limit=0):
    from pipeline.evaluation import boardsim_ac as BAC
    from pipeline.evaluation import boardsim_ac_data as BAD
    from pipeline.formula_to_isomer.lookup import Index
    from pipeline.results.w16_big1b_sym_pools import replay_vendored as RP
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with guard_for("read_guard_prepare.json") as guard:
        q, protected = read_cohort()
        if limit:
            q = pd.concat([g.head(max(1, limit // 3)) for _, g in q.groupby("dataset")]).reset_index(drop=True)
        ids = sorted(set(q.molecule_id.astype(str)))
        guard.dev_ids = set(ids)
        log(f"cohort {len(q)} {q.dataset.value_counts().to_dict()}")
        with guard.delegated_phase():
            ctx = BAC.BoardSimContext(q, cache_dir=WORK / "board", load_bdn=False, load_reach=True, log=log)
        assert set(m for _, m in ctx.mol_cands) <= set(ids)
        assert set(ctx.cube_base.molecule_id.astype(str)) <= set(ids)
        spec = replace(BAC.profile_spec_from_json(PROFILE), batch_delta_net=False)
        e180 = set(ctx.e180_keys)
        idx = Index(INPUTS / "formula_to_isomer/index")
        idx_smi: dict[int, dict[str, str]] = {}
        fps: dict = {}
        recs = {}
        n_seed_dropped = {"protected": 0, "e180": 0}
        for i, r in enumerate(q.itertuples(index=False)):
            ds, mid = str(r.dataset), str(r.molecule_id)
            info = ctx.mol_info[(ds, mid)]
            truth = set(info["truth_keys"])
            kn = ctx.known_by_ds[ds]
            st = kn["rk_stats"][kn["mp"][mid]]
            gen, ev = {}, {}
            for cond in CONDITIONS:
                rep = RP.replay_molecule(ctx, spec, ds, mid, COND_TO_STRATUM[cond])
                df = rep["df"]
                forms = blind_top3(df)
                seeds = []
                if len(df):
                    perm = np.asarray(rep["perm"], np.int64)
                    keys = df["key"].astype(str).to_numpy()[perm]
                    smis = df["smiles"].astype(str).to_numpy()[perm]
                    fks = df["formula_key"].to_numpy(np.uint64)[perm]
                    for k, s, fk in zip(keys, smis, fks):
                        if k in protected:
                            n_seed_dropped["protected"] += 1
                            continue
                        if k in e180:
                            n_seed_dropped["e180"] += 1
                            continue
                        seeds.append([len(seeds) + 1, str(k), str(s), int(fk)])
                        if len(seeds) >= N_SEEDS:
                            break
                for fk, _ in forms:
                    if fk not in idx_smi:
                        e = idx.entries(fk)
                        idx_smi[fk] = dict(zip(e["key"].to_pylist(), e["smiles"].to_pylist()))
                if cond == "B_tier3a":
                    deleted = set(truth)
                elif cond == "B_tier3b":
                    k2s = {k: s for fk, _ in forms for k, s in idx_smi[fk].items()}
                    deleted = BAD.compute_congener_exclusions(truth, info["primary_smiles"], k2s, regime="tier3b",
                                                              tau_cluster=0.72, fp_cache=fps)
                    deleted |= set(rep["excluded_keys"])
                else:
                    deleted = set()
                df_keys = set(df["key"].astype(str)) if len(df) else set()
                if cond in ("B_tier3a", "B_tier3b"):
                    assert not df_keys & set(rep["excluded_keys"]) and not df_keys & truth
                    assert not {s[1] for s in seeds} & (deleted | truth)
                # Generator inputs (label-free once `deleted` is subtracted from the index in `known_sets`).
                gen[cond] = {"formulas": forms, "seeds": seeds, "deleted": sorted(deleted & {k for fk, _ in forms
                                                                                              for k in idx_smi[fk]}),
                             "df_keys": sorted(df_keys)}
                # Evaluation-only fields.
                ev[cond] = {"reach_keys": sorted({str(n["key"]) for n in rep["novels"]}),
                            "excluded": sorted(rep["excluded_keys"]),
                            "truth_in_known": bool(truth & df_keys)}
            recs[mid] = {"dataset": ds, "molecule_id": mid, "fold": str(r.fold), "rk_stats": st, "gen": gen,
                         "eval": {"truth_keys": sorted(truth), "primary_smiles": str(info["primary_smiles"]),
                                  "cluster_id": str(r.cluster_id), "conditions": ev,
                                  "neutral_mass": float(r.neutral_mass) if pd.notna(r.neutral_mass) else None}}
            if (i + 1) % 100 == 0:
                log(f"replay {i + 1}/{len(q)} peak {peak_gb():.1f} GB")
        out = WORK / ("prep_smoke.json.gz" if limit else "prep.json.gz")
        with gzip.open(out, "wt") as fh:
            json.dump({"profile": PROFILE, "batch_delta_net": False, "n": len(recs), "n_protected_keys": len(protected),
                       "seed_rows_dropped": n_seed_dropped, "protected_keys": sorted(protected), "queries": recs}, fh)
        log(f"prepare done {time.time() - t0:.0f}s, peak RSS {peak_gb():.1f} GB, seeds dropped {n_seed_dropped}")


def load_prep(smoke=False):
    with gzip.open(WORK / ("prep_smoke.json.gz" if smoke else "prep.json.gz"), "rt") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------------------------------------- edits
_LIB = None


def _init_edits():
    global _LIB
    from rdkit import RDLogger
    from pipeline.seed_edit_gen import edits as E
    RDLogger.DisableLog("rdApp.*")
    _LIB = E.load_mmp_library()


def _edit_one(task):
    from pipeline.seed_edit_gen import edits as E
    smi, fk, with_c4 = task
    t = time.perf_counter()
    se = E.seed_edits(smi, fk, _LIB, with_c4=with_c4)
    return {"smiles": smi, "formula_key": fk, "with_c4": with_c4, "ok": se.ok, "products": se.products,
            "seconds": time.perf_counter() - t}


def distinct_seeds(prep, max_k=N_SEEDS, c4_top=10):
    """(smiles, formula_key) -> needs C4, over every condition's edited seeds (rank <= max_k at a blind formula)."""
    need: dict[tuple[str, int], bool] = {}
    for Q in prep["queries"].values():
        for cond in CONDITIONS:
            G = Q["gen"][cond]
            fks = {int(fk) for fk, _ in G["formulas"]}
            for rank, _k, smi, fk in G["seeds"]:
                if rank <= max_k and int(fk) in fks:
                    key = (smi, int(fk))
                    need[key] = need.get(key, False) or rank <= c4_top
    return need


def run_edits(smoke=False, workers=MAX_WORKERS):
    prep = load_prep(smoke)
    need = distinct_seeds(prep)
    path = WORK / ("edits_smoke.jsonl.gz" if smoke else "edits.jsonl.gz")
    done = set()
    if path.exists():
        with gzip.open(path, "rt") as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                except (json.JSONDecodeError, EOFError):
                    break
                done.add((d["smiles"], int(d["formula_key"]), bool(d["with_c4"])))
    todo = [(s, fk, c4) for (s, fk), c4 in sorted(need.items()) if (s, fk, c4) not in done]
    log(f"{len(need)} distinct seeds ({sum(need.values())} with C4); {len(todo)} to edit with {workers} workers")
    t0 = time.time()
    n = 0
    with gzip.open(path, "at") as out, ProcessPoolExecutor(max_workers=min(workers, MAX_WORKERS),
                                                           initializer=_init_edits) as ex:
        for d in ex.map(_edit_one, todo, chunksize=8):
            out.write(json.dumps(d) + "\n")
            n += 1
            if n % 2000 == 0:
                log(f"edits {n}/{len(todo)} ({time.time() - t0:.0f}s)")
    log(f"edits done {time.time() - t0:.0f}s")


def load_edits(smoke=False):
    from pipeline.seed_edit_gen import edits as E
    out = {}
    with gzip.open(WORK / ("edits_smoke.jsonl.gz" if smoke else "edits.jsonl.gz"), "rt") as fh:
        for line in fh:
            d = json.loads(line)
            out[(d["smiles"], int(d["formula_key"]))] = (E.SeedEdits(d["smiles"], int(d["formula_key"]), d["with_c4"],
                                                                    d["ok"], d["products"]), d["seconds"])
    return out


# ---------------------------------------------------------------------------------------------------------- pools
def pool_for(Q, cond, cfg, edits, blocal=None):
    """(pool, seeds) of one condition under one config. `blocal`: (rows by task id, plan) for B_local configs."""
    from pipeline.seed_edit_gen import generator as GEN
    G = Q["gen"][cond]
    seeds = [GEN.Seed(int(r), str(k), str(s), int(fk)) for r, k, s, fk in G["seeds"]]
    fks = [int(fk) for fk, _ in G["formulas"]]

    def edits_of(seed, with_c4):
        se, _ = edits[(seed.smiles, int(seed.formula_key))]
        if with_c4 and not se.with_c4:
            raise AssertionError("C4 edits missing for a top seed")
        return se

    pool = GEN.assemble_pool(seeds, fks, edits_of, cfg)
    if cfg.blocal_parents:
        rows_by, plan = blocal
        brows = [r for r in rows_by[plan[Q["molecule_id"]][cond]] if r["min_parent_rank"] <= cfg.blocal_parents]
        pool = GEN.merge_blocal(pool, brows)
    return GEN.cap_pool(pool, cfg.ens4_cap), seeds


# --------------------------------------------------------------------------------------------------------- blocal
PARENT_REGIME = {"A_twins": "tier3a", "A_noref": "tier3a", "A_unannot": "tier3a", "B_tier3a": "tier3a",
                 "B_tier3b": "tier3b"}
_POOL: dict = {}


def packed_fp(smiles):
    """(256,) uint8 packed Morgan-2048 bits of `boardsim_ac_data.morgan2048_fp` (None when RDKit cannot read it)."""
    from pipeline.evaluation.boardsim_ac_data import morgan2048_fp
    fp = morgan2048_fp(smiles)
    if fp is None:
        return None
    bits = np.zeros(2048, np.uint8)
    on = list(fp.GetOnBits())
    if on:
        bits[on] = 1
    return np.packbits(bits)


_POPCNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def tanimoto_packed(rows, q, chunk=65536):
    qc = int(_POPCNT[q].sum())
    out = np.empty(len(rows), np.float64)
    for a in range(0, len(rows), chunk):
        r = rows[a:a + chunk]
        inter = _POPCNT[np.bitwise_and(r, q[None, :])].sum(axis=1, dtype=np.int64)
        rc = _POPCNT[r].sum(axis=1, dtype=np.int64)
        union = rc + qc - inter
        out[a:a + chunk] = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    return out


def _blocal_one(task):
    from rdkit import RDLogger
    from pipeline.seed_edit_gen import parents as PA
    RDLogger.DisableLog("rdApp.*")
    pool = _POOL["pool"]
    tid, fks, qspec, excluded = task
    t = time.perf_counter()
    allowed = np.ones(pool.n, bool)
    allowed[np.asarray(excluded, np.int64)] = False
    prods, st = PA.blocal_products(pool, qspec, fks, allowed)
    rows = [{"smiles": k, "formula_key": int(v.formula_key), "min_parent_rank": int(v.min_parent_rank),
             "n_routes": int(v.n_routes), "parent_keys": sorted(str(pool.key[x]) for x in v.parent_pids),
             "best_modcos": float(v.best_modcos), "best_n_matched": int(v.best_n_matched)} for k, v in prods.items()]
    return {"task_id": tid, "rows": rows, "stats": st, "seconds": time.perf_counter() - t}


def run_blocal(smoke=False, workers=MAX_WORKERS):
    """B_local products per distinct (molecule, parent regime, blind formulas). The parent deletion: the answer keys
    for the A conditions and B_tier3a (Big 1B-SYM's tier3a parent list rule), plus every parent with Morgan-2048
    T >= 0.72 to the answer for B_tier3b. Computed here (evaluation side); the worker gets only the excluded ids."""
    from multiprocessing import get_context
    from pipeline.evaluation import dev04_cube as DC
    from pipeline.seed_edit_gen import parents as PA
    prep = load_prep(smoke)
    t0 = time.time()
    with guard_for("read_guard_blocal.json") as guard:
        guard.dev_ids = set(prep["queries"])
        spec = {}
        by_ds: dict[str, list[str]] = {}
        for mid, Q in prep["queries"].items():
            by_ds.setdefault(Q["dataset"], []).append(mid)
        for ds, mids in by_ds.items():
            t = pq.read_table(DC._spectra_parquet_for(ds), filters=[("molecule_id", "in", sorted(mids))],
                              columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct",
                                       "ionization_mode"]).to_pandas()
            for mid, g in t.groupby("molecule_id"):
                spec[str(mid)] = PA.query_spectra(g)
    log(f"query spectra for {len(spec)} molecules; loading the parent pool ...")
    pool = PA.Pool(PA.POOL_DIR)
    _POOL["pool"] = pool
    log(f"pool {pool.n:,} parents, peak {peak_gb():.1f} GB")
    tasks, plan = {}, {}
    for n, (mid, Q) in enumerate(sorted(prep["queries"].items())):
        truth = set(Q["eval"]["truth_keys"])
        q = packed_fp(Q["eval"]["primary_smiles"])
        ex3a = np.flatnonzero(np.isin(pool.key, sorted(truth)))
        tan = tanimoto_packed(pool.fp, q) if q is not None else np.zeros(pool.n)
        ex3b = np.flatnonzero((tan >= 0.72) | np.isin(pool.key, sorted(truth)))
        plan[mid] = {}
        for cond in CONDITIONS:
            fks = [int(fk) for fk, _ in Q["gen"][cond]["formulas"]]
            reg = PARENT_REGIME[cond]
            tid = f"{mid}:{reg}:{','.join(map(str, fks))}"
            plan[mid][cond] = tid
            if tid not in tasks:
                tasks[tid] = (tid, fks, spec.get(mid, []), (ex3b if reg == "tier3b" else ex3a).tolist())
        if (n + 1) % 200 == 0:
            log(f"blocal tasks {n + 1}/{len(prep['queries'])}: {len(tasks)} distinct")
    path = WORK / ("blocal_smoke.jsonl.gz" if smoke else "blocal.jsonl.gz")
    with gzip.open(WORK / ("blocal_plan_smoke.json.gz" if smoke else "blocal_plan.json.gz"), "wt") as fh:
        json.dump({"plan": plan, "max_allowed_parent_t_tier3b": None}, fh)
    done = set()
    if path.exists():
        with gzip.open(path, "rt") as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["task_id"])
                except (json.JSONDecodeError, EOFError):
                    break
    todo = [t for k, t in sorted(tasks.items()) if k not in done]
    log(f"{len(tasks)} distinct B_local runs; {len(todo)} to run with {workers} workers")
    n = 0
    with gzip.open(path, "at") as out, ProcessPoolExecutor(max_workers=min(workers, MAX_WORKERS),
                                                           mp_context=get_context("fork")) as ex:
        for d in ex.map(_blocal_one, todo, chunksize=2):
            out.write(json.dumps(d) + "\n")
            n += 1
            if n % 200 == 0:
                log(f"blocal {n}/{len(todo)} ({time.time() - t0:.0f}s)")
    log(f"blocal done {time.time() - t0:.0f}s, peak {peak_gb():.1f} GB")


def load_blocal(smoke=False):
    p = WORK / ("blocal_smoke.jsonl.gz" if smoke else "blocal.jsonl.gz")
    if not p.exists():
        return None, None
    rows = {}
    with gzip.open(p, "rt") as fh:
        for line in fh:
            d = json.loads(line)
            rows[d["task_id"]] = d["rows"]
    with gzip.open(WORK / ("blocal_plan_smoke.json.gz" if smoke else "blocal_plan.json.gz"), "rt") as fh:
        plan = json.load(fh)["plan"]
    return rows, plan


# ---------------------------------------------------------------------------------------------------------- score
def run_score(smoke=False, processes=3):
    """ens4 cosines of every distinct (molecule, product) pair of the largest config (C_K25 includes C_K10)."""
    from pipeline.evaluation import dev04_cube as DC
    from pipeline.isomer_rank.stage import read_spectra
    from pipeline.seed_edit_gen import ens4 as ENS
    from pipeline.seed_edit_gen import generator as GEN
    prep = load_prep(smoke)
    edits = load_edits(smoke)
    blocal = load_blocal(smoke)
    cfgs = [GEN.CONFIGS["C_K25"]] + ([GEN.CONFIGS["D_Blocal25_or_C10"]] if blocal[0] is not None else [])
    tag = "_smoke" if smoke else ""
    have: dict[str, set] = {}
    for p in sorted(WORK.glob("ens4_*.parquet")):
        if p.stem.endswith("_smoke") != smoke:
            continue
        d = pd.read_parquet(p, columns=["molecule_id", "smiles"])
        for mid, g in d.groupby("molecule_id"):
            have.setdefault(str(mid), set()).update(g.smiles)
    t0 = time.time()
    with guard_for("read_guard_score.json") as guard:
        guard.dev_ids = set(prep["queries"])
        scorer = ENS.Ens4(PROFILE, threads=1, device="cpu", log=log)
        by_ds: dict[str, list[str]] = {}
        for mid, Q in prep["queries"].items():
            by_ds.setdefault(Q["dataset"], []).append(mid)
        for ds, mids in sorted(by_ds.items()):
            part = 0
            while (WORK / f"ens4_{ds}_p{part}{tag}.parquet").exists():
                part += 1
            outp = WORK / f"ens4_{ds}_p{part}{tag}.parquet"
            mids = sorted(mids)
            rows_m, rows_s = [], []
            for mi, mid in enumerate(mids):
                Q = prep["queries"][mid]
                u = set()
                for cond in CONDITIONS:
                    for cfg in cfgs:
                        pool, _ = pool_for(Q, cond, cfg, edits, blocal)
                        u |= set(pool)
                u -= have.get(mid, set())
                rows_m += [mi] * len(u)
                rows_s += sorted(u)
            if not rows_s:
                log(f"{ds}: every product already scored")
                continue
            path = DC._spectra_parquet_for(ds)
            spectra = read_spectra(path, mids, ranker_columns=True)
            log(f"{ds}: {len(mids)} molecules, {len(rows_s):,} (molecule, product) rows, {len(set(rows_s)):,} distinct")
            t1 = time.time()
            cos = scorer.cosines(np.asarray(rows_m), rows_s, spectra, len(mids), processes=processes)
            stats = [prep["queries"][m]["rk_stats"] for m in mids]
            rz = ENS.ranker_z(cos, np.asarray(rows_m), stats)
            df = pd.DataFrame({"molecule_id": [mids[m] for m in rows_m], "smiles": rows_s,
                               **{t: cos[i] for i, t in enumerate(ENS.CKPT_TAGS)}, "ranker_z": rz})
            df.to_parquet(outp, index=False)
            log(f"{ds}: scored in {time.time() - t1:.0f}s ({(time.time() - t1) / max(1, len(set(rows_s))) * 1e3:.2f} "
                f"ms per distinct structure), peak {peak_gb():.1f} GB")
    log(f"score done {time.time() - t0:.0f}s")


# --------------------------------------------------------------------------------------------------------- parity
def run_parity(n_mols=24, n_rows=25):
    """ens4 parity: re-score known cube rows of a fixed sample of cohort molecules with `seed_edit_gen.ens4` and compare
    the 4 raw cosines with the cube's stored `ranker_ens4` channel, and `ranker_z` with the cube's
    `cos_ens4_zscore_mean` (the known rows' own scale)."""
    from pipeline.evaluation import dev04_cube as DC
    from pipeline.isomer_rank.stage import read_spectra
    from pipeline.seed_edit_gen import ens4 as ENS
    prep = load_prep()
    rng = np.random.default_rng(7)
    mids_all = sorted(prep["queries"])
    pick = sorted(rng.choice(len(mids_all), size=n_mols, replace=False).tolist())
    mids = [mids_all[i] for i in pick]
    rec = {"molecules": len(mids), "rows": 0, "max_abs_diff": {}, "ranker_z_vs_cube_zscore_mean_max_abs_diff": None}
    with guard_for("read_guard_parity.json") as guard:
        guard.dev_ids = set(mids)
        base = pq.read_table(INPUTS / "dev04_cube/base_candidates.parquet", columns=["molecule_id", "key", "smiles"],
                             filters=[("molecule_id", "in", mids)]).to_pandas()
        ch = pq.read_table(INPUTS / "dev04_cube/channels/ranker_ens4.parquet",
                           columns=["molecule_id", "key", *ENS.CKPT_TAGS, "cos_ens4_zscore_mean"],
                           filters=[("molecule_id", "in", mids)]).to_pandas()
        df = base.merge(ch, on=["molecule_id", "key"], how="inner")
        scorer = ENS.Ens4(PROFILE, threads=1, device="cpu", log=lambda *_: None)
        diffs = {t: [] for t in ENS.CKPT_TAGS}
        zd = []
        by_ds: dict[str, list[str]] = {}
        for m in mids:
            by_ds.setdefault(prep["queries"][m]["dataset"], []).append(m)
        for ds, ms in by_ds.items():
            ms = sorted(ms)
            spectra = read_spectra(DC._spectra_parquet_for(ds), ms, ranker_columns=True)
            sub = df[df.molecule_id.isin(ms)].sort_values(["molecule_id", "key"]).groupby("molecule_id").head(n_rows)
            mi = {m: i for i, m in enumerate(ms)}
            vm = sub.molecule_id.map(mi).to_numpy(np.int64)
            cos = scorer.cosines(vm, sub.smiles.tolist(), spectra, len(ms), processes=3)
            for i, t in enumerate(ENS.CKPT_TAGS):
                ref = sub[t].to_numpy(np.float64)
                ok = np.isfinite(ref) & np.isfinite(cos[i])
                diffs[t] += np.abs(cos[i][ok] - ref[ok]).tolist()
                rec.setdefault("nan_mismatch", 0)
                rec["nan_mismatch"] += int((np.isfinite(ref) != np.isfinite(cos[i])).sum())
            rz = ENS.ranker_z(cos, vm, [prep["queries"][m]["rk_stats"] for m in ms])
            ref = sub["cos_ens4_zscore_mean"].to_numpy(np.float64)
            ok = np.isfinite(ref) & np.isfinite(rz)
            zd += np.abs(rz[ok] - ref[ok]).tolist()
            rec["rows"] += int(len(sub))
    rec["max_abs_diff"] = {t: float(max(v)) if v else None for t, v in diffs.items()}
    rec["ranker_z_vs_cube_zscore_mean_max_abs_diff"] = float(max(zd)) if zd else None
    rec["note"] = ("ranker_z of a known row maps it with the statistics of ALL its molecule's cube rows, which is the "
                   "same quantity as the cube's per-molecule zscore_mean, so the two agree up to float rounding")
    dump(HERE / "ens4_parity.json", rec)
    log(json.dumps(rec))


# ----------------------------------------------------------------------------------------------------------- emit
_KEYS: dict = {}


def _key(smi):
    from pipeline.formula_to_isomer import structures
    k = _KEYS.get(smi)
    if k is None and smi not in _KEYS:
        k = _KEYS[smi] = structures.competition_key(smi)
    return k


_EMIT: dict = {}


def _init_emit(smoke):
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    _EMIT["smoke"] = smoke


def known_sets(G, idx_keys):
    """Per blind formula: the index keys minus the condition's deletion set, plus its surviving known rows."""
    deleted = set(G["deleted"])
    df_keys = set(G["df_keys"])
    return {int(fk): (idx_keys[int(fk)] - deleted) | df_keys for fk, _ in G["formulas"]}


def _emit_chunk(task):
    """Pools of a chunk of molecules (all conditions, all configs). Runs in a worker; keys cached per worker."""
    from pipeline.isomer_rank import combiner
    from pipeline.evaluation import boardsim_ac_data as BAD
    from pipeline.seed_edit_gen import generator as GEN
    from pipeline.formula_to_isomer.lookup import Index
    mids, configs = task
    smoke = _EMIT["smoke"]
    prep = _EMIT.get("prep")
    if prep is None:
        prep = _EMIT["prep"] = load_prep(smoke)
        _EMIT["edits"] = load_edits(smoke)
        _EMIT["blocal"] = load_blocal(smoke)
        _EMIT["idx"] = Index(INPUTS / "formula_to_isomer/index")
        _EMIT["idx_keys"] = {}
        _EMIT["protected"] = set(prep["protected_keys"])
        w = combiner.resolve(BAD.DEFAULT_WEIGHT_SET)
        _EMIT["ab"] = (float(w["a"]), float(w["b"]))
    edits, idx, idx_keys = _EMIT["edits"], _EMIT["idx"], _EMIT["idx_keys"]
    a_w, b_w = _EMIT["ab"]
    out = []
    for mid, rz in mids:
        Q = prep["queries"][mid]
        for cond in CONDITIONS:
            G = Q["gen"][cond]
            for fk, _ in G["formulas"]:
                if int(fk) not in idx_keys:
                    idx_keys[int(fk)] = frozenset(idx.entries(int(fk))["key"].to_pylist())
            known = known_sets(G, idx_keys)
            llr = {int(fk): float(v) for fk, v in G["formulas"]}
            for cname in configs:
                cfg = GEN.CONFIGS[cname]
                t = time.perf_counter()
                pool, seeds = pool_for(Q, cond, cfg, edits, _EMIT["blocal"])
                used = GEN.seeds_used(seeds, llr, cfg)
                rows, st = GEN.rank_and_filter(pool, rz, llr, known, {s.key for s in seeds}, _key, a_w, b_w,
                                               top_n=TOP_N, banned=_EMIT["protected"])
                st.update(n_seeds_used=len(used), seconds=time.perf_counter() - t)
                out.append({"dataset": Q["dataset"], "molecule_id": mid, "condition": cond, "config": cname,
                            "rows": rows, "stats": st})
    return out


def run_emit(smoke=False, workers=MAX_WORKERS, configs=None, add=False):
    """add=True: emit only `configs` and merge them into the existing emit file (other configs' pools kept as they are)."""
    prep = load_prep(smoke)
    if configs is None:
        configs = ("C_K10", "C_K25") + (("D_Blocal25_or_C10",) if load_blocal(smoke)[0] is not None else ())
    log(f"configs {configs}")
    t0 = time.time()
    rz_by: dict[str, dict[str, float]] = {}
    for p in sorted(WORK.glob("ens4_*.parquet")):
        if p.stem.endswith("_smoke") != smoke:
            continue
        d = pd.read_parquet(p, columns=["molecule_id", "smiles", "ranker_z"])
        for mid, g in d.groupby("molecule_id"):
            rz_by.setdefault(str(mid), {}).update(zip(g.smiles, g.ranker_z.astype(float)))
    mids = sorted(prep["queries"])
    log(f"ens4 scores for {len(set(mids) & set(rz_by))}/{len(mids)} molecules (the others have empty pools)")
    chunks = [[(m, rz_by.get(m, {})) for m in mids[i:i + 10]] for i in range(0, len(mids), 10)]
    res = []
    with ProcessPoolExecutor(max_workers=min(workers, MAX_WORKERS), initializer=_init_emit, initargs=(smoke,)) as ex:
        for i, r in enumerate(ex.map(_emit_chunk, [(c, tuple(configs)) for c in chunks], chunksize=1)):
            res += r
            if (i + 1) % 10 == 0:
                log(f"emit {(i + 1) * 10}/{len(mids)} ({time.time() - t0:.0f}s)")
    path = WORK / ("emit_smoke.json.gz" if smoke else "emit.json.gz")
    if add and path.exists():
        with gzip.open(path, "rt") as fh:
            old = [e for e in json.load(fh) if e["config"] not in set(configs)]
        res = old + res
    with gzip.open(path, "wt") as fh:
        json.dump(res, fh)
    log(f"emit done {time.time() - t0:.0f}s, {len(res)} pools")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "edits", "blocal", "score", "emit", "parity"])
    ap.add_argument("--limit", type=int, default=0, help="prepare only: a small smoke cohort")
    ap.add_argument("--smoke", action="store_true", help="edits/score/emit on the smoke prep")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS, choices=[1, 2, 3, 4])
    ap.add_argument("--add-configs", default="", help="emit only: these configs, merged into the existing emit file")
    a = ap.parse_args()
    if a.stage == "prepare":
        prepare(a.limit)
    elif a.stage == "edits":
        run_edits(a.smoke, a.workers)
    elif a.stage == "parity":
        run_parity()
    elif a.stage == "blocal":
        run_blocal(a.smoke, a.workers)
    elif a.stage == "score":
        run_score(a.smoke, processes=min(3, a.workers))
    else:
        if a.add_configs:
            run_emit(a.smoke, a.workers, configs=tuple(a.add_configs.split(",")), add=True)
        else:
            run_emit(a.smoke, a.workers)
