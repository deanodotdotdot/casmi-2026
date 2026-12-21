"""Track Y4 report: plug-in parquet, coverage, net-new over the Big 1C Phase 2 union, symmetry audit. CPU, 0 CU.

Reads this run's build outputs (`prep.json.gz`, `emit.json.gz`, `edits.jsonl.gz`, `blocal*.json.gz`) and, read-only
and pinned by SHA-256, three peer inputs for the union:
  * Big 1C Phase 2 episodes (`cands_p2_full.parquet`, `queries_p2_full.parquet`): the rows the placer sees per episode
    (Top-5 known, one-hop Reach Top-12 by `sp_neural` plus base-list rows, Big 1B-SYM two-hop Top-12, Big 1D v1 de novo
    Top-12, each deduplicated);
  * Big 1B-SYM two-hop pools (Top-100 per condition);
  * Big 1D v1 de novo candidates (normal mode; tier3a regime for A and B_tier3a, tier3b for B_tier3b; kept on the
    condition's blind formulas).

Two unions:
  episode union: what Big 1C Phase 2 already holds. The seed-edit rows enter as Big 1C would add them: walk the pool
  best first, skip keys already in the episode or in the condition's known rows, keep the first 12 (`m_other`);
  wide union: every one-hop Reach row of the condition, the two-hop Top-100 and every de novo row.
Net-new: the seed-edit rows hold an answer key and the union does not. Intervals: 95% cluster bootstrap (2,000
resamples of the congener cluster).

  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16b_y4_seed_edit_gen/report.py [--config NAME]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import run as RUN  # noqa: E402
from pipeline.seed_edit_gen import plugin as PL  # noqa: E402

HERE = RUN.HERE
WORK = RUN.WORK
CONDITIONS = RUN.CONDITIONS
B_CONDS = ("B_tier3a", "B_tier3b")
A_CONDS = ("A_twins", "A_noref", "A_unannot")
BIG1C = Path("/home/dean/mass-spec-4-045659-w16-big1c-c3-placer/build/w16_big1c_c3_placer")
BIG1C_CANDS = BIG1C / "cands_p2_full.parquet"
BIG1C_QUERIES = BIG1C / "queries_p2_full.parquet"
TWOHOP = Path("/home/dean/mass-spec-4-045659-w16-big1b-sym-pools/build/w16_big1b_sym_pools/twohop_sym_pools_dev23.parquet")
TWOHOP_SHA = "ff5466d2d76fcf745735a9c552e46bc22e62ca6d2dcc819cb95bed95bebf251a"
DENOVO = Path("/home/dean/mass-spec-4-045659-w16-big1d-denovo-gen/build/w16_big1d_denovo_gen/colab/candidates.parquet")
DENOVO_SHA = "e15d0766b0f4dfb668c69fd407a4ba68554bfe9858bad55db2043541943b0dcc"
DENOVO_QUERIES = DENOVO.parent.parent / "eval_pack/queries.parquet"
DATASETS = {"all": None, "enveda_0_4": "enveda_natural_products", "timsbench": "timsbench_plant_standards",
            "gnps": "gnps_timstof_stress"}
M_OTHER = 12
N_BOOT = 2000
SEED = 20261208
FEATURES = ("ranker_z", "rank_score", "formula_llr", "min_parent_rank", "n_routes", "edit_hops", "editor_n_parents",
            "editor_beam_rank", "kind_C1", "kind_C2", "kind_C4", "kind_A")


def log(s):
    print(time.strftime("%H:%M:%S"), s, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def boot_ci(clusters, values, n=N_BOOT, seed=SEED):
    """95% cluster-bootstrap interval of mean(values) (percentage points when values are 0/1 * 100)."""
    clusters = np.asarray(clusters)
    v = np.asarray(values, np.float64)
    uc, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=v, minlength=len(uc))
    cnt = np.bincount(inv, minlength=len(uc)).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uc), size=(n, len(uc)))
    est = sums[idx].sum(1) / np.maximum(cnt[idx].sum(1), 1)
    return [round(float(np.percentile(est, 2.5)), 2), round(float(np.percentile(est, 97.5)), 2)]


def auc(a_vals, b_vals):
    """P(B > A) + 0.5 P(B == A) (Mann-Whitney)."""
    a = np.asarray([x for x in a_vals if np.isfinite(x)], np.float64)
    b = np.asarray([x for x in b_vals if np.isfinite(x)], np.float64)
    if not len(a) or not len(b):
        return float("nan")
    allv = np.concatenate([a, b])
    from scipy.stats import rankdata
    r = rankdata(allv)
    rb = r[len(a):].sum()
    return float((rb - len(b) * (len(b) + 1) / 2) / (len(a) * len(b)))


# ------------------------------------------------------------------------------------------------ peer unions
def episode_union(ids):
    """(dataset, molecule_id, condition) -> (keys in the episode, union hit) from the Big 1C Phase 2 tables."""
    q = pq.read_table(BIG1C_QUERIES, columns=["episode_id", "dataset", "molecule_id", "condition", "anchor_sealed"],
                      filters=[("molecule_id", "in", sorted(ids))]).to_pandas()
    assert not q.anchor_sealed.any()
    c = pq.read_table(BIG1C_CANDS, columns=["episode_id", "key", "source", "is_novel", "is_truth", "molecule_id"],
                      filters=[("molecule_id", "in", sorted(ids))]).to_pandas()
    ep = q.set_index("episode_id")[["dataset", "molecule_id", "condition"]]
    out = {}
    for eid, g in c.groupby("episode_id"):
        d, m, cond = ep.loc[eid]
        nov = g[g.is_novel.astype(bool)]
        out[(str(d), str(m), str(cond))] = {
            "keys": set(g.key.astype(str)), "hit": bool(nov.is_truth.astype(bool).any()),
            "hit_by": {s: bool(x.is_truth.astype(bool).any()) for s, x in nov.groupby("source")}}
    return out


def twohop_keys(ids):
    sha = sha256(TWOHOP)
    assert sha == TWOHOP_SHA, sha
    t = pq.read_table(TWOHOP, columns=["dataset", "molecule_id", "condition", "key"],
                      filters=[("molecule_id", "in", sorted(ids))]).to_pandas()
    out = {}
    for (d, m, c), g in t.groupby(["dataset", "molecule_id", "condition"]):
        out[(str(d), str(m), str(c))] = set(g.key.astype(str))
    return out, sha


def _ckeys(smis):
    from pipeline.formula_to_isomer import structures
    return [structures.competition_key(s) for s in smis]


def denovo_hits(prep, workers=4):
    """(dataset, molecule_id, condition) -> answer among the condition's de novo rows (blind formulas). Competition keys
    are computed only for rows at the answer's own formula (a key fixes its formula, so no other row can match)."""
    from pipeline.formula import rules as R
    sha = sha256(DENOVO)
    assert sha == DENOVO_SHA, sha
    ids = sorted(prep["queries"])
    qq = pq.read_table(DENOVO_QUERIES, filters=[("in_dev_2_3", "==", True)],
                       columns=["query_id", "dataset", "molecule_id", "in_dev_2_3"]).to_pandas()
    qq = qq[qq.molecule_id.astype(str).isin(ids)]
    qmap = {int(i): (str(d), str(m)) for i, d, m in zip(qq.query_id, qq.dataset, qq.molecule_id)}
    c = pq.read_table(DENOVO, filters=[("mode", "==", "normal"), ("query_id", "in", sorted(qmap))],
                      columns=["query_id", "regime", "smiles", "formula"]).to_pandas()
    fk_of = {f: int(R.pack_keys(R.parse_formula(f)[None, :])[0]) for f in c.formula.unique()}
    c["fk"] = c.formula.map(fk_of)
    true_fk = {}
    for mid, Q in prep["queries"].items():
        from rdkit import Chem
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        m = Chem.MolFromSmiles(Q["eval"]["primary_smiles"])
        true_fk[mid] = int(R.pack_keys(R.parse_formula(CalcMolFormula(m))[None, :])[0]) if m is not None else -1
    c["mid"] = [qmap[int(q)][1] for q in c.query_id]
    c = c[[fk == true_fk[m] for fk, m in zip(c.fk, c.mid)]].reset_index(drop=True)
    smis = sorted(set(c.smiles))
    chunks = [smis[i:i + 2000] for i in range(0, len(smis), 2000)]
    keys = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for ch, ks in zip(chunks, ex.map(_ckeys, chunks)):
            keys.update(zip(ch, ks))
    c["key"] = c.smiles.map(keys)
    out = {}
    for mid, Q in prep["queries"].items():
        truth = set(Q["eval"]["truth_keys"])
        g = c[c.mid == mid]
        for cond in CONDITIONS:
            reg = "tier3b" if cond == "B_tier3b" else "tier3a"
            fks = {int(fk) for fk, _ in Q["gen"][cond]["formulas"]}
            gg = g[(g.regime == reg) & g.fk.isin(fks)]
            out[(Q["dataset"], mid, cond)] = bool(truth & set(gg.key.dropna()))
    return out, {"path": str(DENOVO), "sha256": sha, "rows_at_answer_formula": int(len(c)), "keys_computed": len(smis)}


# ------------------------------------------------------------------------------------------------------ tables
def pools_frame(emit, configs):
    rows = []
    for e in emit:
        if e["config"] not in configs:
            continue
        for r in e["rows"]:
            rows.append({"dataset": e["dataset"], "molecule_id": e["molecule_id"], "condition": e["condition"],
                         "config": e["config"], **r})
    df = pd.DataFrame(rows)
    df["in_top12"] = df.gen_rank <= 12
    df["source"] = PL.SOURCE
    df["editor_beam_rank"] = df.gen_rank.astype(float)
    return df


def placer_rows(g, seen, df_keys, m=M_OTHER):
    """The rows Big 1C's `build_episode` would take from this pool: best first, minus seen and known keys, up to m."""
    out = []
    for k in g:
        if len(out) >= m:
            break
        if k in seen or k in df_keys:
            continue
        out.append(k)
    return out


def coverage(prep, emit, ep_union, th_keys, dn_hits, configs):
    """Per (config, condition, dataset): hit@12 / hit@25 of the pool, episode-union and wide-union hits, net-new."""
    by = {(e["config"], e["dataset"], e["molecule_id"], e["condition"]): e for e in emit}
    recs = []
    for mid, Q in sorted(prep["queries"].items()):
        ds = Q["dataset"]
        truth = set(Q["eval"]["truth_keys"])
        cid = Q["eval"]["cluster_id"]
        for cond in CONDITIONS:
            G = Q["gen"][cond]
            ev = Q["eval"]["conditions"][cond]
            epu = ep_union.get((ds, mid, cond), {"keys": set(), "hit": False, "hit_by": {}})
            reach_hit = bool(truth & set(ev["reach_keys"]))
            th_hit = bool(truth & th_keys.get((ds, mid, cond), set()))
            dn_hit = bool(dn_hits.get((ds, mid, cond), False))
            wide = reach_hit or th_hit or dn_hit
            for cfg in configs:
                e = by.get((cfg, ds, mid, cond))
                keys = [r["key"] for r in e["rows"]] if e else []
                placed = placer_rows(keys, epu["keys"], set(G["df_keys"]))
                h12 = bool(truth & set(keys[:12]))
                h25 = bool(truth & set(keys[:25]))
                hp = bool(truth & set(placed))
                recs.append({"config": cfg, "condition": cond, "dataset": ds, "molecule_id": mid, "cluster_id": cid,
                             "hit12": h12, "hit25": h25, "hit_placed12": hp, "episode_union": epu["hit"],
                             "reach_full": reach_hit, "twohop_top100": th_hit, "denovo_all": dn_hit, "wide_union": wide,
                             "netnew_episode12": hp and not epu["hit"], "netnew_wide12": h12 and not wide,
                             "netnew_wide25": h25 and not wide, "n_rows": len(keys), "n_placed": len(placed)})
    return pd.DataFrame(recs)


def hit_tables(cov):
    out = {}
    for (cfg, cond), g in cov.groupby(["config", "condition"]):
        for name, ds in DATASETS.items():
            x = g if ds is None else g[g.dataset == ds]
            if not len(x):
                continue
            rec = {"n": int(len(x))}
            for col in ("hit12", "hit25", "hit_placed12", "episode_union", "wide_union", "reach_full",
                        "twohop_top100", "denovo_all", "netnew_episode12", "netnew_wide12", "netnew_wide25"):
                rec[col] = int(x[col].sum())
            for col in ("hit12", "hit25", "netnew_episode12", "netnew_wide12", "netnew_wide25"):
                v = x[col].astype(float).to_numpy() * 100
                rec[f"{col}_pct"] = round(float(v.mean()), 2)
                rec[f"{col}_ci95_pp"] = boot_ci(x.cluster_id, v)
            rec["union_plus_y4_episode12"] = int((x.episode_union | x.hit_placed12).sum())
            rec["union_plus_y4_wide25"] = int((x.wide_union | x.hit25).sum())
            out.setdefault(cfg, {}).setdefault(cond, {})[name] = rec
    return out


def paired_configs(cov, a, b, col):
    """Paired difference (pp) of config a minus config b on `col`, per (condition, dataset)."""
    out = {}
    for cond in B_CONDS:
        for name, ds in DATASETS.items():
            x = cov[(cov.condition == cond) & ((cov.dataset == ds) if ds else True)]
            xa = x[x.config == a].set_index("molecule_id")
            xb = x[x.config == b].set_index("molecule_id")
            j = xa.join(xb[[col]], rsuffix="_b", how="inner")
            if not len(j):
                continue
            d = (j[col].astype(float) - j[f"{col}_b"].astype(float)).to_numpy() * 100
            out[f"{cond}:{name}"] = {"diff_pp": round(float(d.mean()), 2), "ci95_pp": boot_ci(j.cluster_id, d),
                                     "n": int(len(j))}
    return out


# ------------------------------------------------------------------------------------------------- symmetry
def episode_features(df, truth_by, top=M_OTHER, drop_answer=None):
    """Per-episode means of the placer-visible fields on the Top-`top` rows (and the row count).

    drop_answer None: the pool as emitted. "backfill": the answer rows are removed from the Top-25 pool, the rows below
    move up and are renumbered, then the Top-`top` is taken. This is the pool the generator would emit if it had not
    made the answer, i.e. what a Cond A pool is (there the known-key filter removes the answer before ranking).
    "raw": the answer rows are removed from the Top-`top` without moving rows up (one row fewer and a rank gap
    wherever the answer was; the row count and mean rank then differ by construction)."""
    x = df.copy()
    for k, b in (("kind_C1", 1), ("kind_C2", 2), ("kind_C4", 4), ("kind_A", 8)):
        x[k] = ((x.edit_kinds.astype(int) & b) > 0).astype(float)
    if drop_answer == "backfill":
        x = x[[k not in truth_by[m] for k, m in zip(x.key, x.molecule_id)]].copy()
        x = x.sort_values(["molecule_id", "condition", "gen_rank"], kind="stable")
        x["editor_beam_rank"] = (x.groupby(["molecule_id", "condition"]).cumcount() + 1).astype(float)
        x = x[x.editor_beam_rank <= top]
    else:
        x = x[x.gen_rank <= top]
        if drop_answer == "raw":
            x = x[[k not in truth_by[m] for k, m in zip(x.key, x.molecule_id)]]
    g = x.groupby(["molecule_id", "condition"])
    f = g[list(FEATURES)].mean()
    f["n_rows"] = g.size()
    return f.reset_index()


# The feature families the assignment names: candidate counts, ens4 rank / score, seed rank, edit type.
LISTED = {"candidate_counts": ("n_rows", "log_pool"), "ens4_rank_score": ("ranker_z", "rank_score", "editor_beam_rank"),
          "seed_rank": ("min_parent_rank",), "edit_type": ("edit_hops", "kind_C1", "kind_C2", "kind_C4", "kind_A")}
N_BOOT_AUC = 500


def wauc(a, wa, b, wb):
    """Weighted P(B > A) + 0.5 P(B == A); with unit weights equal to `auc`."""
    o = np.argsort(a, kind="stable")
    a_s = a[o]
    cw = np.concatenate([[0.0], np.cumsum(wa[o])])
    lo = np.searchsorted(a_s, b, "left")
    hi = np.searchsorted(a_s, b, "right")
    return float(((cw[lo] + 0.5 * (cw[hi] - cw[lo])) * wb).sum() / max(wa.sum() * wb.sum(), 1e-300))


def auc_ci(a, ca, b, cb, n=N_BOOT_AUC, seed=SEED):
    """95% cluster-bootstrap interval of P(B > A): resample congener clusters, a cluster's A and B episodes together."""
    fa, fb = np.isfinite(a), np.isfinite(b)
    a, ca, b, cb = a[fa], np.asarray(ca)[fa], b[fb], np.asarray(cb)[fb]
    if not len(a) or not len(b):
        return [float("nan"), float("nan")]
    uc, inv = np.unique(np.concatenate([ca, cb]), return_inverse=True)
    ia, ib = inv[:len(a)], inv[len(a):]
    rng = np.random.default_rng(seed)
    est = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(uc), len(uc)), minlength=len(uc)).astype(np.float64)
        est.append(wauc(a, w[ia], b, w[ib]))
    return [round(float(np.percentile(est, 2.5)), 4), round(float(np.percentile(est, 97.5)), 4)]


def symmetry(df, stats_df, truth_by, cluster_of):
    """AUC of Cond A vs Class 3 for every per-episode feature, with and without answer rows, with 95% cluster-bootstrap
    intervals of P(B > A)."""
    out = {}
    names = {None: "with_answer_rows", "backfill": "without_answer_rows", "raw": "without_answer_rows_no_backfill"}
    for drop in (None, "backfill", "raw"):
        f = episode_features(df, truth_by, drop_answer=drop)
        # every episode counts, empty pools too (n_rows 0, row-feature means undefined and left out of those AUCs)
        f = stats_df.merge(f, on=["molecule_id", "condition"], how="left")
        f["n_rows"] = f["n_rows"].fillna(0.0)
        cols = list(FEATURES) + ["n_rows", "log_pool", "n_seeds_used"]
        res, ci = {}, {}
        a = f[f.condition.isin(A_CONDS)]
        for bname, bset in (("B_tier3a", ("B_tier3a",)), ("B_tier3b", ("B_tier3b",)), ("B_any", B_CONDS)):
            b = f[f.condition.isin(bset)]
            res[bname] = {c: round(auc(a[c].to_numpy(np.float64), b[c].to_numpy(np.float64)), 4) for c in cols}
            if bname != "B_any":
                ci[bname] = {c: auc_ci(a[c].to_numpy(np.float64), a.molecule_id.map(cluster_of).to_numpy(),
                                       b[c].to_numpy(np.float64), b.molecule_id.map(cluster_of).to_numpy())
                             for c in cols}
        sym = {k: {c: round(max(v, 1 - v), 4) for c, v in d.items() if np.isfinite(v)} for k, d in res.items()}
        worst = max((v, k, c) for k, d in sym.items() for c, v in d.items())
        listed = {}
        for fam, fcols in LISTED.items():
            w = max((sym[k][c], k, c) for k in ("B_tier3a", "B_tier3b", "B_any") for c in fcols if c in sym[k])
            listed[fam] = {"max_symmetric_auc": w[0], "at": f"{w[1]}:{w[2]}"}
        out[names[drop]] = {
            "auc_p_b_gt_a": res, "ci95_p_b_gt_a": ci, "max_symmetric_auc": worst[0], "worst": f"{worst[1]}:{worst[2]}",
            "worst_ci95": ci.get(worst[1], {}).get(worst[2]), "listed_families": listed,
            "listed_max_symmetric_auc": max(v["max_symmetric_auc"] for v in listed.values()),
            "means": {cond: {c: round(float(f[f.condition == cond][c].mean()), 4) for c in cols} for cond in CONDITIONS}}
    # row-level AUCs of the two scores (every Top-12 row, not per-episode means)
    x = df[df.gen_rank <= M_OTHER]
    rl = {}
    for c in ("ranker_z", "rank_score"):
        a = x[x.condition.isin(A_CONDS)][c].to_numpy(np.float64)
        for bname, bset in (("B_tier3a", ("B_tier3a",)), ("B_tier3b", ("B_tier3b",))):
            b = x[x.condition.isin(bset)]
            bn = b[[k not in truth_by[m] for k, m in zip(b.key, b.molecule_id)]]
            v1 = auc(a, b[c].to_numpy(np.float64))
            v2 = auc(a, bn[c].to_numpy(np.float64))
            rl[f"{bname}:{c}"] = {"with_answer_rows": round(max(v1, 1 - v1), 4),
                                  "without_answer_rows": round(max(v2, 1 - v2), 4)}
    out["row_level"] = rl
    return out


# ----------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="", help="config to emit as the plug-in parquet (default: the pre-registered rule)")
    ap.add_argument("--workers", type=int, default=4, choices=[1, 2, 3, 4])
    a = ap.parse_args()
    t0 = time.time()
    prep = RUN.load_prep()
    with gzip.open(WORK / "emit.json.gz", "rt") as fh:
        emit = json.load(fh)
    configs = sorted({e["config"] for e in emit})
    ids = set(prep["queries"])
    truth_by = {m: set(Q["eval"]["truth_keys"]) for m, Q in prep["queries"].items()}
    with RUN.guard_for("read_guard_report.json") as guard:
        guard.dev_ids = ids
        ep_union = episode_union(ids)
        th_keys, th_sha = twohop_keys(ids)
        dn_hits, dn_rec = denovo_hits(prep, a.workers)
    log(f"unions: {len(ep_union)} episodes, {len(th_keys)} two-hop pools, de novo {dn_rec}")
    cov = coverage(prep, emit, ep_union, th_keys, dn_hits, configs)
    tables = hit_tables(cov)
    paired = {}
    for c1 in configs:
        for c2 in configs:
            if c1 < c2:
                for col in ("netnew_episode12", "hit12", "netnew_wide25"):
                    paired[f"{c1}_minus_{c2}:{col}"] = paired_configs(cov, c1, c2, col)
    # pre-registered choice: most B_tier3b episode-union net-new@12 on all dev_2_3; ties (within 1 query) -> the smaller
    # median pool, then fewer seeds.
    pool_med = {}
    for cfg in configs:
        pool_med[cfg] = float(np.median([e["stats"]["pool"] for e in emit if e["config"] == cfg]))
    score = {cfg: tables[cfg]["B_tier3b"]["all"]["netnew_episode12"] for cfg in configs}
    # Choice rule (revised after the first runtime reading showed the uncapped configs over the 15-minute target):
    # among the configs whose projected Kaggle time fits 15 min at the central 2x slowdown, the most B_tier3b
    # episode-union net-new@12; if none fits at 2x, the same among those fitting at 1x; if none fits at all, the most
    # net-new (flagged). Within 1 query of the best -> the smaller median pool.
    rt_path = HERE / "runtime.json"
    fits = {}
    if rt_path.is_file():
        rt = json.loads(rt_path.read_text())["configs"]
        fits = {c: rt[c]["fits_15_min"] for c in configs if c in rt}
    eligible, basis = configs, "no runtime record: all configs"
    for s in ("slowdown_2x_min", "slowdown_1x_min"):
        e = [c for c in configs if fits.get(c, {}).get(s)]
        if e:
            eligible, basis = e, f"fits 15 min at {s.split('_')[1]}"
            break
    else:
        if fits:
            basis = "no config fits 15 min: most net-new"
    best = max(score[c] for c in eligible)
    near = [c for c in eligible if score[c] >= best - 1]
    chosen = a.config or min(near, key=lambda c: (pool_med[c], c))
    log(f"net-new@12 (B_tier3b, episode union) {score}; median pools {pool_med}; eligible {eligible} ({basis}); "
        f"chosen {chosen}")
    # parquets
    allf = pools_frame(emit, configs)
    bad = set(allf.columns) & PL.FORBIDDEN_COLUMNS
    assert not bad, bad
    main_df = allf[allf.config == chosen].drop(columns=["config"]).reset_index(drop=True)
    main_df = main_df[list(PL.POOL_COLUMNS) + ["seed_keys"]].sort_values(
        ["dataset", "molecule_id", "condition", "gen_rank"], kind="stable").reset_index(drop=True)
    p_main = WORK / "seed_edit_pools_dev23.parquet"
    main_df.to_parquet(p_main, index=False)
    p_all = WORK / "seed_edit_pools_dev23_all_configs.parquet"
    allf[["config"] + list(PL.POOL_COLUMNS) + ["seed_keys"]].to_parquet(p_all, index=False)
    ev = allf[["config", "dataset", "molecule_id", "condition", "gen_rank", "key"]].copy()
    ev["is_answer"] = [k in truth_by[m] for k, m in zip(ev.key, ev.molecule_id)]
    ev["cluster_id"] = ev.molecule_id.map({m: Q["eval"]["cluster_id"] for m, Q in prep["queries"].items()})
    p_ev = WORK / "seed_edit_eval_dev23.parquet"
    ev.to_parquet(p_ev, index=False)
    p_cov = WORK / "seed_edit_coverage_dev23.parquet"
    cov.to_parquet(p_cov, index=False)
    # symmetry on every config
    st = pd.DataFrame([{"molecule_id": e["molecule_id"], "condition": e["condition"], "config": e["config"],
                        "log_pool": float(np.log1p(e["stats"]["pool"])), "n_seeds_used": e["stats"]["n_seeds_used"]}
                       for e in emit])
    cluster_of = {m: Q["eval"]["cluster_id"] for m, Q in prep["queries"].items()}
    sym = {cfg: symmetry(allf[allf.config == cfg], st[st.config == cfg].drop(columns=["config"]), truth_by, cluster_of)
           for cfg in configs}
    # answer in Cond A pools
    a_answers = {cfg: int(sum(any(r["key"] in truth_by[e["molecule_id"]] for r in e["rows"]) for e in emit
                              if e["config"] == cfg and e["condition"] in A_CONDS)) for cfg in configs}
    stats = {}
    for cfg in configs:
        es = [e["stats"] for e in emit if e["config"] == cfg]
        stats[cfg] = {"pools": len(es), "median_pool": float(np.median([s["pool"] for s in es])),
                      "p90_pool": float(np.percentile([s["pool"] for s in es], 90)),
                      "empty_pools": int(sum(s["kept"] == 0 for s in es)),
                      "pools_with_25": int(sum(s["kept"] >= 25 for s in es)),
                      "median_keys_computed": float(np.median([s["keys_computed"] for s in es])),
                      "dropped": {k: int(sum(s[k] for s in es)) for k in ("no_score", "no_key", "seed_key", "known_key",
                                                                         "banned_key", "dup_key")},
                      "median_seeds_used": float(np.median([s["n_seeds_used"] for s in es]))}
    files = {p.name: {"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256(p)}
             for p in (p_main, p_all, p_ev, p_cov)}
    res = {"chosen_config": chosen, "choice_rule": "among configs whose projected Kaggle time fits 15 min at the "
           "central 2x slowdown (else 1x), the most B_tier3b episode-union net-new@12 (all dev_2_3); within 1 query -> "
           "smaller median pool. Revised after the first runtime reading (the uncapped configs did not fit).",
           "choice_basis": basis, "eligible_configs": eligible, "netnew_episode12_b_tier3b": score, "median_pool": pool_med,
           "pool_stats": stats, "answer_in_cond_a_pools": a_answers, "files": files,
           "rows_main": int(len(main_df)), "pools_main": int(main_df.groupby(["molecule_id", "condition"]).ngroups),
           "peer_inputs": {"big1c_cands": {"path": str(BIG1C_CANDS), "sha256": sha256(BIG1C_CANDS)},
                           "big1c_queries": {"path": str(BIG1C_QUERIES), "sha256": sha256(BIG1C_QUERIES)},
                           "twohop": {"path": str(TWOHOP), "sha256": th_sha}, "denovo": dn_rec},
           "seconds": round(time.time() - t0, 1)}
    RUN.dump(HERE / "results.json", res)
    RUN.dump(HERE / "hit_tables.json", {"tables": tables, "paired": paired})
    RUN.dump(HERE / "sym_audit.json", sym)
    log(json.dumps({"chosen": chosen, "files": files, "a_answers": a_answers}))
    for cfg in configs:
        for cond in B_CONDS:
            r = tables[cfg][cond]
            log(f"{cfg} {cond}: " + "; ".join(f"{k} hit12 {v['hit12']}/{v['n']} nn_ep12 {v['netnew_episode12']} "
                                                f"nn_wide25 {v['netnew_wide25']}" for k, v in r.items()))
        for mode in ("with_answer_rows", "without_answer_rows"):
            y = sym[cfg][mode]
            log(f"{cfg} symmetry {mode}: max {y['max_symmetric_auc']} ({y['worst']}, P(B>A) CI {y['worst_ci95']}); "
                f"listed families max {y['listed_max_symmetric_auc']} {y['listed_families']}")


if __name__ == "__main__":
    main()
