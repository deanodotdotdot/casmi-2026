"""Build the placer's episode tables (CPU, 0 CU). Run with python -I; writes build/w16_big1c_c3_placer/.

Cohort: the `boardsim_ac` primary pool of the `dev_2_3` split (folds 0-4, `is_dev04`). Molecules of `sealed_1_3`
clusters are never selected, so no candidate, spectrum or score row of a sealed cluster is read
(`--include-sealed-anchors` would add the Enveda / TIMS Bench anchors of sealed clusters; it is OFF and needs the
coordinator's authorization). Every payload read runs under `ReadGuard` with a molecule-id predicate restricted to
the cohort. The board manifest (an unsplit dev04 structure manifest) is read with the fold predicate to assign the
congener clusters, as in every `boardsim_ac` run.

For every molecule and each condition in schema.CONDITIONS: `replay.replay_molecule` (profile `w15_0492_anacross`,
stage 4 off) -> `episodes.build_episode` with
  * known rows: channel scores of the dev04 cube, W13-C1 (T07 cache, the same flags as every generated row's score),
  * one-hop Reach rows: the live pool's Stage-2 scores, ordered by the live specialist probability (Phase 1) or by the
    raw spectral sum `sp_neural` (Phase 2, `--reach-order sp_neural`),
  * Phase 2 (`--sources`): `twohop` from the audited condition-symmetric Big 1B-SYM pools (all five conditions,
    Top-25 rows) and `denovo` from the Big 1D v1 pilot (normal mode; regime tier3a for the in-database conditions and
    B_tier3a, tier3b for B_tier3b; kept only on the condition's own blind Top-3 formulas). Both files are read in
    place with a pinned SHA-256 and a cohort predicate.

Phase 1 (`queries_full` / `cands_full`) read its two-hop rows from the mixed Big 1B archive
`w16_big1_unfilt_2hop/generation_spectral.jsonl.gz`: that reader decompressed and parsed every record, sealed-cluster
anchors included, before filtering to the cohort. Those rows were then dropped by the source-symmetry guard (no Cond A
pools), so they fed no training row, but the read happened. The reader is removed; Phase 2 reads no mixed archive.

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big1c_c3_placer/build_episodes.py [--limit N]
    ... build_episodes.py --tag p2_full --reach-order sp_neural --sources reach1hop,twohop,denovo
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.c3_placer import episodes as EP  # noqa: E402
from pipeline.c3_placer import replay as RP  # noqa: E402
from pipeline.c3_placer import schema as S  # noqa: E402
from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import identity  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w15_ma1a_lite.read_guard import ReadGuard  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = OUT / "w16_big1c_c3_placer"
FOLDS = ["0", "1", "2", "3", "4"]
ANCHORS = ("enveda_natural_products", "timsbench_plant_standards")
PROFILE = "w15_0492_anacross"
T07 = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
TWOHOP_SYM = Path("/home/dean/mass-spec-4-045659-w16-big1b-sym-pools/build/w16_big1b_sym_pools/twohop_sym_pools_dev23.parquet")
TWOHOP_SYM_SHA = "ff5466d2d76fcf745735a9c552e46bc22e62ca6d2dcc819cb95bed95bebf251a"
DENOVO_DIR = Path("/home/dean/mass-spec-4-045659-w16-big1d-denovo-gen/build/w16_big1d_denovo_gen")
DENOVO_CANDS = DENOVO_DIR / "colab/candidates.parquet"
DENOVO_CANDS_SHA = "e15d0766b0f4dfb6"  # prefix; the full value is recorded in the receipt
DENOVO_QUERIES = DENOVO_DIR / "eval_pack/queries.parquet"
TWOHOP_FIELDS = ("key", "smiles", "formula_key", "formula_llr", "gen_h1_z", "gen_h2", "parent_modcos",
                 "parent_n_matched", "n_routes", "min_parent_rank", "edit_hops")


def log(s: str) -> None:
    print(time.strftime("%H:%M:%S"), s, flush=True)


def read_cohort(guard: ReadGuard, include_sealed_anchors: bool) -> pd.DataFrame:
    pq.read_table(INPUTS / "dev04_cube/molecules.parquet", filters=[("is_dev04", "==", True), ("fold", "in", FOLDS)],
                  columns=["molecule_id"])
    raw = pq.read_table(INPUTS / "eval_boardsim_ac/timstof_np_expanded.parquet",
                        filters=[("is_dev04", "==", True), ("fold", "in", FOLDS)]).to_pandas()
    assigned = BAD.assign_congener_clusters(raw, tau_cluster=0.72)
    dev = BAD.filter_manifest_by_split(assigned, split="dev_2_3")
    q = dev[dev.in_primary_pool].copy()
    q["anchor_sealed"] = False
    if include_sealed_anchors:
        extra = assigned[assigned.dataset.isin(ANCHORS) & assigned.in_primary_pool
                         & ~assigned.molecule_id.isin(set(q.molecule_id))].copy()
        extra["anchor_sealed"] = True
        q = pd.concat([q, extra], ignore_index=True)
    q = q.sort_values(["dataset", "molecule_id"]).reset_index(drop=True)
    assert q.is_dev04.all() and q.fold.astype(str).isin(FOLDS).all()
    protected = set(identity.load_protected(ROOT / "legacy-pipeline/benchmark/frozen")["keys"])
    assert not set(q.primary_key) & protected
    return q


def _sha(path: Path) -> str:
    from pipeline.c3_placer.gpu_score import sha256_file

    return sha256_file(path)


def twohop_sym_pools(ids: set[str], path: Path = TWOHOP_SYM) -> tuple[dict[tuple[str, str, str], list[dict]], dict]:
    """(dataset, molecule_id, condition) -> Big 1B-SYM Top-25 rows, best first (`gen_rank`), `PluginCandidate` fields
    only (the same selection as `sym_pools.placer_pools(top=25)`)."""
    sha = _sha(path)
    if sha != TWOHOP_SYM_SHA:
        raise SystemExit(f"two-hop pool SHA-256 {sha} != pinned {TWOHOP_SYM_SHA}")
    df = pq.read_table(path, columns=["dataset", "molecule_id", "condition", "gen_rank", "in_top25", *TWOHOP_FIELDS],
                       filters=[("molecule_id", "in", sorted(ids)), ("in_top25", "==", True)]).to_pandas()
    df = df.sort_values(["dataset", "molecule_id", "condition", "gen_rank"], kind="stable")
    out = {}
    for (ds, mid, cond), g in df.groupby(["dataset", "molecule_id", "condition"], sort=False):
        rows = g[list(TWOHOP_FIELDS)].to_dict("records")
        for r in rows:
            r["formula_key"] = int(r["formula_key"])
        out[(str(ds), str(mid), str(cond))] = rows
    return out, {"path": str(path), "sha256": sha, "rows": int(len(df))}


def denovo_pools(ids: set[str], cands: Path = DENOVO_CANDS, queries: Path = DENOVO_QUERIES
                 ) -> tuple[dict[tuple[str, str, str], list[dict]], dict]:
    """(dataset, molecule_id, regime) -> Big 1D v1 normal-mode rows, best first (`rank`), with the competition key and
    the formula key. Only dev_2_3 query ids are read (predicate on `in_dev_2_3`, then on `query_id`)."""
    from pipeline.formula import rules as R
    from pipeline.formula_to_isomer.structures import competition_key

    sha = _sha(cands)
    if not sha.startswith(DENOVO_CANDS_SHA):
        raise SystemExit(f"de novo candidates SHA-256 {sha} does not start with {DENOVO_CANDS_SHA}")
    qq = pq.read_table(queries, filters=[("in_dev_2_3", "==", True)],
                       columns=["query_id", "dataset", "molecule_id", "in_dev_2_3"]).to_pandas()
    qq = qq[qq.molecule_id.astype(str).isin(ids)]
    qmap = {int(i): (str(d), str(m)) for i, d, m in zip(qq.query_id, qq.dataset, qq.molecule_id)}
    c = pq.read_table(cands, filters=[("mode", "==", "normal"), ("query_id", "in", sorted(qmap))],
                      columns=["query_id", "regime", "mode", "rank", "smiles", "logp", "formula"]).to_pandas()
    keys: dict[str, str | None] = {}
    fks: dict[str, int] = {}
    out: dict[tuple[str, str, str], list[dict]] = {}
    n_bad = 0
    for r in c.sort_values(["query_id", "regime", "rank"], kind="stable").itertuples(index=False):
        smi = str(r.smiles)
        if smi not in keys:
            keys[smi] = competition_key(smi)
        if r.formula not in fks:
            fks[r.formula] = int(R.pack_keys(R.parse_formula(r.formula))[0])
        k = keys[smi]
        if not k:
            n_bad += 1
            continue
        ds, mid = qmap[int(r.query_id)]
        out.setdefault((ds, mid, str(r.regime)), []).append(
            {"key": k, "smiles": smi, "formula_key": fks[r.formula], "log_p_editor": float(r.logp),
             "editor_beam_rank": float(r.rank)})
    return out, {"path": str(cands), "sha256": sha, "queries_sha256": _sha(queries), "dev23_queries": len(qmap),
                 "rows": int(len(c)), "rows_without_key": n_bad}


def denovo_for_condition(rows: list[dict], rep_df: pd.DataFrame) -> list[dict]:
    """The condition's de novo rows on its own blind Top-3 formulas (label-free, `episodes.blind_top3`)."""
    keep = {k for k, _ in EP.blind_top3(rep_df)}
    return [r for r in rows if r["formula_key"] in keep]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--include-sealed-anchors", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--reach-order", choices=EP.REACH_ORDERS, default="specialist")
    ap.add_argument("--sources", default="reach1hop", help="generated sources: reach1hop[,twohop][,denovo]")
    ap.add_argument("--m-reach", type=int, default=12)
    ap.add_argument("--m-other", type=int, default=12)
    a = ap.parse_args(argv)
    sources = [x for x in a.sources.split(",") if x]
    if "reach1hop" not in sources or set(sources) - {"reach1hop", "twohop", "denovo"}:
        raise SystemExit(f"--sources must hold reach1hop and only twohop/denovo besides: {sources}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = a.tag or ("smoke" if a.limit else "full")
    t0 = time.time()
    with ReadGuard(HERE / f"build_{tag}_read_guard.json",
                   extra_protected=[INPUTS / "evaluation_runs", INPUTS / "track2_reach_v2", T07]) as guard:
        q = read_cohort(guard, a.include_sealed_anchors)
        if a.limit:
            # Smoke: a deterministic slice that keeps both anchors.
            q = pd.concat([q[q.dataset == d].head(max(1, a.limit // 4)) for d in sorted(q.dataset.unique())])
            q = q.reset_index(drop=True)
        ids = sorted(set(q.molecule_id.astype(str)))
        guard.dev_ids = set(ids)
        log(f"cohort: {len(q)} molecules ({q.dataset.value_counts().to_dict()})")
        with guard.delegated_phase():
            ctx = BAC.BoardSimContext(q, cache_dir=OUT_DIR / "board", load_bdn=False, load_reach=True, log=log)
        spec = replace(BAC.profile_spec_from_json(PROFILE), batch_delta_net=False)
        t07 = pq.read_table(T07, columns=["dataset", "molecule_id", "key", "h2", "h1_bce"],
                            filters=[("molecule_id", "in", ids)]).to_pandas()
        w13 = {(d, m): {} for d, m in zip(q.dataset, q.molecule_id)}
        for d, m, k, h2, h1 in t07.itertuples(index=False):
            if (d, m) in w13:
                w13[(d, m)][str(k)] = (float(h2), float(h1))
        meta: dict[tuple[str, str], dict] = {}
        mols = ctx.cube_mols.set_index(ctx.cube_mols["molecule_id"].astype(str))
        for ds, g in q.groupby("dataset"):
            sp = pq.read_table(DC._spectra_parquet_for(ds), filters=[("molecule_id", "in", g.molecule_id.tolist())],
                               columns=["molecule_id", "adduct", "instrument_type", "collision_energy_ev"]).to_pandas()
            first = sp.groupby("molecule_id").first()
            for mid in g.molecule_id:
                mr = mols.loc[mid] if mid in mols.index else None
                fr = first.loc[mid] if mid in first.index else None
                meta[(ds, mid)] = {
                    "neutral_mass": float(mr["neutral_mass"]) if mr is not None else float("nan"),
                    "n_spectra": float(mr["n_spectra"]) if mr is not None else float("nan"),
                    "has_pos": bool(mr["has_pos"]) if mr is not None else False,
                    "has_neg": bool(mr["has_neg"]) if mr is not None else False,
                    "adduct": None if fr is None else fr["adduct"],
                    "instrument": None if fr is None else fr["instrument_type"],
                    "collision_energy_ev": None if fr is None else fr["collision_energy_ev"]}
        inputs_rec: dict = {}
        twohop, denovo = {}, {}
        if "twohop" in sources:
            twohop, inputs_rec["twohop"] = twohop_sym_pools(set(ids))
            log(f"two-hop pools: {len(twohop)} (molecule, condition) pools")
        if "denovo" in sources:
            denovo, inputs_rec["denovo"] = denovo_pools(set(ids))
            log(f"de novo pools: {len(denovo)} (molecule, regime) pools")
        qrows, crows = [], []
        stats = {c: {"episodes": 0, "truth_in_known": 0, "truth_in_novel": 0,
                     **{f"truth_in_{x}": 0 for x in sources}} for c in S.CONDITIONS}
        for i, r in enumerate(q.itertuples(index=False)):
            ds, mid = str(r.dataset), str(r.molecule_id)
            raw = ctx.mol_cands.get((ds, mid))
            if raw is None:
                continue
            raw_sp = dict(zip(raw["key"].astype(str), raw["sp_all"].astype(float)))
            for cond in S.CONDITIONS:
                rep = RP.replay_molecule(ctx, spec, ds, mid, S.COND_TO_STRATUM[cond])
                if not rep["base"]:
                    continue
                pools = {}
                if "twohop" in sources:
                    pools["twohop"] = twohop.get((ds, mid, cond), [])
                if "denovo" in sources:
                    regime = "tier3b" if cond == "B_tier3b" else "tier3a"
                    pools["denovo"] = denovo_for_condition(denovo.get((ds, mid, regime), []), rep["df"])
                qr, cr = EP.build_episode(rep, condition=cond, episode_id=f"{ds}:{mid}:{cond}",
                                          cluster_id=str(r.cluster_id), fold=str(r.fold), raw_sp=raw_sp,
                                          w13c1=w13[(ds, mid)], other_pools=pools, query_meta=meta[(ds, mid)],
                                          m_reach=a.m_reach, m_other=a.m_other, reach_order=a.reach_order)
                qr["anchor_sealed"] = bool(r.anchor_sealed)
                qr["base_mrr"] = RP.replay_mrr(rep)
                for c in cr:
                    c.update(dataset=ds, molecule_id=mid)
                qrows.append(qr)
                crows += cr
                st = stats[cond]
                st["episodes"] += 1
                st["truth_in_known"] += int(qr["truth_in_known"])
                st["truth_in_novel"] += int(qr["truth_in_novel"])
                for x in sources:
                    st[f"truth_in_{x}"] += int(any(c["is_truth"] and c["source"] == x for c in cr))
            if (i + 1) % 100 == 0:
                log(f"  {i + 1}/{len(q)} molecules, {len(qrows)} episodes, {len(crows)} candidate rows")
        queries = pd.DataFrame(qrows)
        cands = pd.DataFrame(crows)
        audit = EP.leakage_audit(queries, cands)
        queries.to_parquet(OUT_DIR / f"queries_{tag}.parquet", index=False)
        cands.to_parquet(OUT_DIR / f"cands_{tag}.parquet", index=False)
        receipt = {"tag": tag, "profile": PROFILE, "batch_delta_net": False, "n_molecules": int(len(q)),
                   "by_dataset": {k: int(v) for k, v in q.dataset.value_counts().items()},
                   "sealed_anchor_molecules": int(q.anchor_sealed.sum()), "include_sealed_anchors": a.include_sealed_anchors,
                   "episodes": int(len(queries)), "candidate_rows": int(len(cands)),
                   "rows_by_source": {k: int(v) for k, v in cands.source.value_counts().items()},
                   "by_condition": stats, "leakage_audit": audit, "w13c1_cache": str(T07.relative_to(INPUTS)),
                   "reach_order": a.reach_order, "sources": sources, "m_reach": a.m_reach, "m_other": a.m_other,
                   "generator_inputs": inputs_rec, "seconds": round(time.time() - t0, 1),
                   "outputs": {p.name: {"bytes": p.stat().st_size} for p in
                               (OUT_DIR / f"queries_{tag}.parquet", OUT_DIR / f"cands_{tag}.parquet")}}
        (HERE / f"build_{tag}_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        log(json.dumps({k: receipt[k] for k in ("episodes", "candidate_rows", "rows_by_source", "seconds")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
