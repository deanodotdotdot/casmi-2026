"""W16-1A Part B: strictly nested 5-fold cluster-disjoint OOF of the Stage-2 Reach specialist with MA-1A and
F7-AnaCross pool features, on the clean `w15_ma1a_cv2_0492` base.

Base (`cv2_0492`): profile `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1` (#59v2 + #22 ON) with
`subformula_ranker_weight = 0` (no external W13-C1, no T08, no T35), shortlist `sp_all` replaced by the OOF
`sp_sweep_4ch_w30_h0` (MA-1A inside combiner_v2; `tot_base += delta`, prior/formula untouched), `flare_v1` set to NaN,
and Reach novel `sp_neural` recomputed with the same combiner (missing-channel renormalisation + shortlist mean
anchor), exactly as `w15_ma1a_combiner_v2/eval_boardsim_dev23.py`.

Arms (one T15 multicond specialist each; they differ only in the feature schema):
  - `base`: `v3_multicond` (60 features);
  - `ma1a`: + 5 MA-1A pool features (raw h2, raw h1_bce, pool-z h2, h2 minus the known rank-1 h2, has-flag);
  - `ana`: + 5 F7-AnaCross pool features (raw potential, pool-z, potential minus the best same-formula known
    potential of its context, covered-flag, log1p relatives);
  - `both`: + both blocks.
  The shipped `cv2_0492` reference uses the shipped Reach specialists (`p_shipped`) and the shipped policy.
  `--base clean_0492` (coordinator #77): the same profile with no combiner_v2 patch (original `sp_all`, `flare_v1`
  kept, cube novel `sp_neural`); every arm and the shipped reference are then built on that base.

Protocol, per outer fold f in 0..4 and arm a:
  1. `M[a, f]` is fit on the 5-condition episodes of folds != f (non-sealed clusters only);
  2. `M[a, f, g]` (g != f) is fit on folds not in {f, g}; it scores fold-g `boardsim_ac dev_2_3` records;
  3. the admission policy of (a, f) is chosen among 5 never-open-Place-1 policies (`shipped_v4_base` with Tier 1
     off and the 4 `mc_safe_not1_*`) by `m6_sub1_calibrated` on the dev_2_3 records of folds != f scored in step 2;
  4. fold-f records (dev_2_3 boards and dev04 molecules) are ranked with `M[a, f]` and that policy.
Rank-1 guard: every arm's place 1 is the shipped `cv2_0492` arm's place 1 (the rest of the list is the arm's order
with that item removed; at most 2 generated candidates in the top 25). Rank-1 flips against the shipped arm are
therefore 0 by construction, and they are counted to prove it.

AnaCross context per record: dev04 `<mode>_<cond>`; boardsim Class1 `twins_A`, Class2A/2B `noref_A`, Class3A
`noref_B`, Class3B `noref_B_co072` (answer congeners at Morgan r2 Tanimoto >= 0.72 removed from the relatives);
episodes `lao` and `lao_nearest_parent_out` `noref_B`, `cluster_out_072` `noref_B_co072`, `cluster_out_065`
`noref_B_co065`, `class2b_masked_indb` `noref_A`.

Reads go through the MA-0C `strict_io` guard v2 (dev04 rows only, 0 CASMI, 0 `sealed_1_3` scoring, 0
`external_check`); the dev04 cube is the dev-only cube the combiner was fit on.

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_reach_ana_ma1a/run_reach_oof.py [--smoke]
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.results.w15_ma0c_reach_w13c1 import strict_io  # noqa: E402

strict_io.install_read_guards()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import local_isomer_reranker as LIR  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.isomer_rank import specialist_multicond as SM  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w14_t35_bayes_rank1_placer import run_t35_bayes_rank1_placer as R35  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_boardsim_dev23 import _virtual_sp_missing_aware  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "w16_reach_ana_ma1a"
DEV_CUBE = Path("/home/dean/mass-spec-6-513da9-ma1a-joint-rxn/build/w15_ma1a_lite/eval/dev04_cube_dev")
CV2_DIR = Path("/home/dean/mass-spec-w15-ma1a-combiner-v2/build/w15_ma1a_combiner_v2")
CV2_ARM = "sweep_4ch_w30_h0"
MA1A_POOL_PQ = WORK_DIR / "reach_ma1a_scores.parquet"
MA1A_SHORTLIST_PQ = Path("/home/dean/mass-spec-6-513da9-ma1a-joint-rxn/build/w15_ma1a_lite/eval/ma1a_dev04_scores.parquet")
ANA_PQ = WORK_DIR / "reach_anacross_scores_main.parquet"
JUDGE_DEV_ONLY = ROOT / "pipeline" / "results" / "w15_ma0c_reach_w13c1" / "judge_dev_only.py"
BRANCH = "rex-swarm/4-045659/w16-reach-ana-ma1a"
SHIPPED_PROFILE = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1"
FOLDS = (0, 1, 2, 3, 4)
CUT = R35.CUT
N_BOOT = 10_000
MAX_GEN = 2

# ---------------------------------------------------------------------------- schemas (registered at runtime)

MA_FEATS = ("ma1a_h2", "ma1a_h1_bce", "ma1a_h2_poolz", "ma1a_h2_minus_known_top1", "has_ma1a")
ANA_FEATS = ("ana_pot", "ana_pot_poolz", "ana_pot_minus_known_max", "ana_covered", "ana_log1p_n_rel")
MA_MONO = frozenset(MA_FEATS[:4])
ANA_MONO = frozenset(ANA_FEATS[:3])
V3 = SM.FEATURE_SCHEMA_V3
ARMS: dict[str, tuple[str, tuple[str, ...]]] = {
    "base": (V3, ()),
    "ma1a": ("w16_v3_ma1a", MA_FEATS),
    "ana": ("w16_v3_ana", ANA_FEATS),
    "both": ("w16_v3_ma1a_ana", MA_FEATS + ANA_FEATS),
}


def register_schemas() -> None:
    for _arm, (schema, extra) in ARMS.items():
        if schema == V3:
            continue
        SM.FEATURES_BY_SCHEMA[schema] = tuple(SM.FEATURES_BY_SCHEMA[V3]) + tuple(extra)
        SM.MONOTONE_BY_SCHEMA[schema] = frozenset(SM.MONOTONE_BY_SCHEMA[V3]) | (MA_MONO & set(extra)) | (ANA_MONO & set(extra))


EP_VARIANT = {"lao": "noref_B", "lao_nearest_parent_out": "noref_B", "cluster_out_072": "noref_B_co072",
              "cluster_out_065": "noref_B_co065", "class2b_masked_indb": "noref_A"}
BS_VARIANT = {"Class1_twins": "twins_A", "Class2A_coconut": "noref_A", "Class2B_unannot": "noref_A",
              "Class3A_1hop": "noref_B", "Class3B_cluster": "noref_B_co072"}


def policy_grid() -> dict[str, LIR.SpecialistAdmissionPolicy]:
    g = SM.default_tier_policy_grid()
    out = {"shipped_v4_base_not1": replace(g["shipped_v4_base"], tier1_prob=None)}
    for k, v in g.items():
        if k.startswith("mc_safe_not1_"):
            out[k] = v
    for v in out.values():
        assert v.tier1_prob is None
        v.validate()
    return out


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------- pool score caches


class PoolScores:
    """MA-1A h2/h1 per (dataset, molecule_id, key) of pool rows and known shortlist rows; AnaCross per
    (dataset, molecule_id, key, variant)."""

    def __init__(self, ana_pq: Path) -> None:
        pairs = strict_io.dev04_pairs()
        m = pq.read_table(MA1A_POOL_PQ, columns=["dataset", "molecule_id", "key", "h2", "h1_bce", "scored"]).to_pandas()
        m = m[m["scored"].astype(bool)]
        self.ma_pool = {(d, str(mi), str(k)): (float(a), float(b))
                        for d, mi, k, a, b in zip(m["dataset"], m["molecule_id"], m["key"], m["h2"], m["h1_bce"])
                        if (d, str(mi)) in pairs}
        pred, _ = strict_io.dev04_predicate(pq.read_schema(MA1A_SHORTLIST_PQ))
        k = pq.read_table(MA1A_SHORTLIST_PQ, columns=["dataset", "molecule_id", "key", "h2"], filters=pred).to_pandas()
        self.ma_known = {(d, str(mi), str(kk)): float(h) for d, mi, kk, h in zip(k["dataset"], k["molecule_id"], k["key"], k["h2"])
                         if (d, str(mi)) in pairs and math.isfinite(float(h))}
        self.ana: dict[tuple[str, str, str, str], tuple[float, bool, float, int]] = {}
        self.ana_path = str(ana_pq)
        if ana_pq.is_file():
            a = pq.read_table(ana_pq, columns=["dataset", "molecule_id", "key", "variant", "pot", "covered",
                                               "ctx_known_max_pot", "n_relatives"]).to_pandas()
            a = a.drop_duplicates(["dataset", "molecule_id", "key", "variant"])
            a["n_relatives"] = a["n_relatives"].fillna(0)  # rows with no allowed relative (covered False, pot NaN)
            self.ana = {(d, str(mi), str(kk), v): (float(p), bool(c), float(km), int(nr))
                        for d, mi, kk, v, p, c, km, nr in zip(a["dataset"], a["molecule_id"], a["key"], a["variant"], a["pot"],
                                                             a["covered"], a["ctx_known_max_pot"], a["n_relatives"])
                        if (d, str(mi)) in pairs}

    def coverage(self) -> dict[str, int]:
        return {"ma1a_pool_rows": len(self.ma_pool), "ma1a_known_rows": len(self.ma_known), "anacross_rows": len(self.ana)}


def _poolz(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    out = np.zeros(len(x))
    if ok.sum() >= 2:
        v = x[ok]
        sd = float(np.std(v))
        if sd > 1e-9:
            out[ok] = (v - float(np.mean(v))) / sd
    return out


def extra_features(rows: Sequence[Mapping[str, Any]], known_rows: Sequence[Mapping[str, Any]], ds: str, mid: str,
                   variant: str, feats: Sequence[str], ps: PoolScores) -> np.ndarray:
    n = len(rows)
    cols: dict[str, np.ndarray] = {}
    if any(f in MA_FEATS for f in feats):
        h = np.array([ps.ma_pool.get((ds, mid, str(r["key"])), (np.nan, np.nan)) for r in rows], dtype=np.float64).reshape(n, 2)
        ok = np.isfinite(h[:, 0]) & np.isfinite(h[:, 1])
        k1 = ps.ma_known.get((ds, mid, str(known_rows[0]["key"])), np.nan) if known_rows else np.nan
        cols["ma1a_h2"] = np.where(ok, h[:, 0], 0.0)
        cols["ma1a_h1_bce"] = np.where(ok, h[:, 1], 0.0)
        cols["ma1a_h2_poolz"] = _poolz(np.nan_to_num(h[:, 0]), ok)
        cols["ma1a_h2_minus_known_top1"] = np.where(ok & math.isfinite(k1), h[:, 0] - (k1 if math.isfinite(k1) else 0.0), 0.0)
        cols["has_ma1a"] = ok.astype(np.float64)
    if any(f in ANA_FEATS for f in feats):
        a = [ps.ana.get((ds, mid, str(r["key"]), variant)) for r in rows]
        pot = np.array([x[0] if x is not None else np.nan for x in a], dtype=np.float64)
        cov = np.array([bool(x[1]) if x is not None else False for x in a]) & np.isfinite(pot)
        km = np.array([x[2] if x is not None else np.nan for x in a], dtype=np.float64)
        nr = np.array([x[3] if x is not None else 0 for x in a], dtype=np.float64)
        cols["ana_pot"] = np.where(cov, pot, 0.0)
        cols["ana_pot_poolz"] = _poolz(np.nan_to_num(pot), cov)
        cols["ana_pot_minus_known_max"] = np.where(cov & np.isfinite(km), pot - np.nan_to_num(km), 0.0)
        cols["ana_covered"] = cov.astype(np.float64)
        cols["ana_log1p_n_rel"] = np.log1p(nr)
    if n == 0:
        return np.zeros((0, len(feats)))
    return np.column_stack([cols[f] for f in feats]) if feats else np.zeros((n, 0))


def arm_X(xv3: np.ndarray, rows, known_rows, ds, mid, variant, arm: str, ps: PoolScores) -> np.ndarray:
    extra = ARMS[arm][1]
    if not extra:
        return xv3
    return np.hstack([xv3, extra_features(rows, known_rows, ds, mid, variant, extra, ps)])


# ---------------------------------------------------------------------------- cv2_0492 base patch


class CV2:
    def __init__(self) -> None:
        sp = pq.read_table(CV2_DIR / "oof_neural_scores.parquet", columns=["dataset", "molecule_id", "key", f"sp_{CV2_ARM}"]).to_pandas()
        pairs = strict_io.dev04_pairs()
        sp["molecule_id"] = sp["molecule_id"].astype(str)
        sp = sp[[p in pairs for p in zip(sp["dataset"], sp["molecule_id"])]]
        self.lk: dict[tuple[str, str], dict[str, float]] = {}
        for (d, m), g in sp.groupby(["dataset", "molecule_id"], sort=False):
            self.lk[(str(d), str(m))] = dict(zip(g["key"].astype(str), g[f"sp_{CV2_ARM}"].to_numpy(np.float64)))
        self.cfg = json.loads((CV2_DIR / "combiner_v2_arms_configs.json").read_text())[CV2_ARM]
        assert "flare_v1" not in self.cfg["full_cfg"]["channels"]
        mols = strict_io.load_dev04_molecules(["dataset", "molecule_id", "fold"])
        self.fold = {(str(d), str(m)): str(f) for d, m, f in zip(mols["dataset"], mols["molecule_id"], mols["fold"])}

    def cfg_for(self, ds: str, mid: str) -> Mapping[str, Any]:
        if ds == "timsbench_plant_standards":
            return self.cfg["full_cfg"]
        return self.cfg["fold_cfgs"][self.fold.get((ds, mid), "0")]

    def patch_df(self, df: pd.DataFrame, ds: str, mid: str) -> tuple[pd.DataFrame, int]:
        df = df.copy()
        if "flare_v1" in df.columns:
            df["flare_v1"] = np.nan
        mm = self.lk.get((ds, mid))
        if df.empty or not mm:
            return df, 0
        sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(dtype=bool))
        ks = df["key"].astype(str).to_numpy()[sl_idx]
        sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
        tot = df["tot_base"].to_numpy(dtype=np.float64).copy()
        new = sp_all[sl_idx].copy()
        hit = 0
        for j, k in enumerate(ks):
            v = mm.get(k)
            if v is not None:
                new[j] = v
                hit += 1
        if hit:
            tot[sl_idx] += new - sp_all[sl_idx]
            sp_all[sl_idx] = new
            df["sp_all"] = sp_all
            df["tot_base"] = tot
            df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
        return df, hit

    def comb_offset(self, cdf: pd.DataFrame | None, ds: str, mid: str, cfg) -> float:
        mm = self.lk.get((ds, mid))
        if cdf is None or not mm:
            return 0.0
        sl = cdf[cdf["in_shortlist"].to_numpy(dtype=bool)]
        sp_vals, raw = [], []
        for _, row in sl.iterrows():
            k = str(row["key"])
            if k not in mm:
                continue
            sp_vals.append(mm[k])
            v = _virtual_sp_missing_aware({"ranker_z": row["cos_ens4"], "glacier_v2": row["glacier_v2"], "flare_v1": float("nan"),
                                           "flare_v2": row["flare_v2"], "iceberg_bf": row["iceberg_bf"]}, cfg, 0.0)
            if math.isfinite(v):
                raw.append(v)
        return (float(np.mean(sp_vals)) - float(np.mean(raw))) if (sp_vals and raw) else 0.0

    def recalibrate_novels(self, reach_novels, mol_cands) -> dict[str, int]:
        """`eval_boardsim_dev23` arm loop, applied in place (the offset is computed on the UNPATCHED mol_cands)."""
        n = n_fin = 0
        for (ds, _mc, mid), recs in reach_novels.items():
            if not recs:
                continue
            cfg = self.cfg_for(ds, mid)
            off = self.comb_offset(mol_cands.get((ds, mid)), ds, mid, cfg)
            for r in recs:
                r["flare_v1"] = float("nan")
                v = _virtual_sp_missing_aware(r, cfg, off)
                n += 1
                if math.isfinite(v):
                    r["sp_neural"] = v
                    n_fin += 1
        return {"novel_rows": n, "novel_rows_recalibrated": n_fin}


# ---------------------------------------------------------------------------- records


def _known_rows(df_m, mid, tot_m, frank_m, lib_m, perm, prom) -> tuple[list[dict[str, Any]], dict[int, tuple[float, int]], tuple[float, int]]:
    sp_f = df_m["sp_plus_f"].to_numpy(dtype=np.float64)
    f_m = df_m["formula"].to_numpy(dtype=np.float64)
    fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
    prior = df_m["prior"].to_numpy(dtype=np.float64)
    keys = df_m["key"].astype(str).to_numpy()
    gl = df_m["glacier_v2"].to_numpy(dtype=np.float64)
    rk = df_m["cos_ens4"].to_numpy(dtype=np.float64)
    f1 = df_m["flare_v1"].to_numpy(dtype=np.float64)
    f2 = df_m["flare_v2"].to_numpy(dtype=np.float64)
    rows, fk_to_f = [], {}
    top = perm[:CUT]
    for rnk, idx in enumerate(top, start=1):
        ii = int(idx)
        fki = int(fk_m[ii])
        fk_to_f.setdefault(fki, (float(f_m[ii]), int(frank_m[ii])))
        rows.append({"molecule_id": mid, "key": str(keys[ii]), "rank": rnk, "score": float(tot_m[ii]),
                     "sp_plus_f": float(sp_f[ii]), "prior": float(prior[ii]), "formula_key": fki,
                     "formula_rank": int(frank_m[ii]), "promoted": bool(prom[ii]), "is_generated": False,
                     "source": "index", "glacier_v2": float(gl[ii]), "cos_ens4": float(rk[ii]),
                     "flare_v1": float(f1[ii]), "flare_v2": float(f2[ii])})
    default_f = fk_to_f[int(fk_m[int(top[0])])] if len(top) else (0.0, 1)
    return rows, fk_to_f, default_f


def _ctx_v1(known_rows, df_m, top) -> dict[str, float]:
    """`boardsim_ac.evaluate_board` known context for the shipped (v1 / shift) specialists."""
    k_sp = [float(r["sp_plus_f"]) for r in known_rows if math.isfinite(float(r["sp_plus_f"]))]
    f2 = [float(df_m["flare_v2"].iat[int(i)]) for i in top if math.isfinite(float(df_m["flare_v2"].iat[int(i)]))]
    g2 = [float(df_m["glacier_v2"].iat[int(i)]) for i in top if math.isfinite(float(df_m["glacier_v2"].iat[int(i)]))]
    return {"max_known_sp": max(k_sp) if k_sp else 0.0, "top1_known_sp": float(known_rows[0]["sp_plus_f"]) if known_rows else 0.0,
            "max_known_flare_v2": max(f2) if f2 else 0.0, "max_known_glacier_v2": max(g2) if g2 else 0.0,
            **LIR.known_rank_context(k_sp)}


class Shipped:
    def __init__(self, bctx: BAC.BoardSimContext, spec: BAC.ProfileSpec) -> None:
        self.v1 = bctx.get_specialist(spec.deep_reach_specialist_dir)
        self.sh = bctx.get_specialist(spec.deep_reach_shift_specialist_dir) if spec.deep_reach_shift_specialist_dir else None
        self.w = float(spec.deep_reach_shift_blend_weight)
        self.policy = spec.build_admission_policy()

    def proba(self, novels, kctx) -> np.ndarray:
        if not novels:
            return np.zeros(0)
        p = self.v1.predict_proba(LIR.extract_pool_features(novels, kctx, schema=self.v1.feature_schema))
        if self.sh is not None and self.w > 0.0:
            p = (1.0 - self.w) * p + self.w * self.sh.predict_proba(LIR.extract_pool_features(novels, kctx, schema=self.sh.feature_schema))
        return p


def _attach_novels(filt, fk_to_f, default_f, *, finite_only: bool) -> list[dict[str, Any]]:
    out = []
    for g in filt:
        sv = float(g.get("sp_neural", float("nan")))
        if finite_only and not math.isfinite(sv):
            continue
        f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
        out.append({**g, "formula": float(f_val), "formula_rank": int(f_rnk), "sp_plus_f": sv + float(f_val)})
    return out


def _finish_record(base: dict[str, Any], known_rows, novels, df_m, top, ship: Shipped, psmap, mcache, variant) -> dict[str, Any]:
    kv1 = _ctx_v1(known_rows, df_m, top)
    kv3 = SM.build_known_context(known_rows, shortlist_df=df_m, include_w13c1=False)
    xv3 = SM.extract_multicond_features(novels, kv3, schema=V3, parent_smiles_map=psmap, murcko_cache=mcache)
    return {**base, "known_rows": known_rows, "novels": novels, "p_shipped": ship.proba(novels, kv1), "xv3": xv3,
            "variant": variant}


def precompute_boardsim(bctx, boards, spec, cv2: CV2, ship: Shipped, cluster_folds, psmap) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """`boardsim_ac.evaluate_board` Stages 1-5 inputs on the patched cv2 base (same order as `_mrr_flat`)."""
    t0 = time.time()
    mcache: dict[str, str] = {}
    bdn: dict[str, Any] = {}
    out: list[dict[str, Any]] = []
    st_ = {"missing_fold": 0, "records": 0}
    for b_idx, board_df in enumerate(boards):
        pairs = [(str(d), str(m)) for d, m in zip(board_df["dataset"], board_df["molecule_id"])]
        strata = board_df["stratum"].astype(str).tolist()
        n_mol = len(pairs)
        dfs, excls, libs, cuts = [], [], [], []
        for (ds, mid), stratum in zip(pairs, strata):
            df_m, excl = BAC._prepare_molecule_stage1_stage2(bctx, ds, mid, stratum, spec)
            df_m, _ = cv2.patch_df(df_m, ds, mid)
            dfs.append(df_m)
            excls.append(excl)
            lib_m, cut_m = BAC._library_scores_and_cutoff(df_m, spec, is_twins=(stratum == "Class1_twins"),
                                                          is_light_le348=bctx.mol_info[(ds, mid)]["is_light_le348"])
            libs.append(lib_m)
            cuts.append(cut_m)
        lens = [len(d) for d in dfs]
        off = np.cumsum([0] + lens)
        tot_arr = np.concatenate([d["tot_base"].to_numpy(dtype=np.float64) for d in dfs if len(d)])
        frank_arr = np.concatenate([d["formula_rank"].to_numpy(dtype=np.int32) for d in dfs if len(d)])
        lib_arr = np.concatenate([x for x in libs if len(x)])
        cut_arr = np.concatenate([x for x in cuts if len(x)])
        if spec.batch_delta_net and int(off[-1]) > 0 and n_mol >= 2:
            cfg_bdn = BDN.RECOMMENDED_CONFIG
            spectra = [bctx.spectra_by_mol.get(mp, []) for mp in pairs]
            bkey = f"board_{int(board_df['board_id'].iat[0]) if 'board_id' in board_df.columns else 0}"
            if bkey not in bdn:
                bdn[bkey] = BDN.compute_batch_pairs(spectra, sim_mode=cfg_bdn.sim_mode, min_matched=cfg_bdn.min_matched,
                                                    window_da=cfg_bdn.window_da)
            tot_arr, _ = BDN.apply_batch_delta_network(
                mol_arr=np.repeat(np.arange(n_mol, dtype=np.int64), lens), n_mol=n_mol, mol_ids=[f"{d}:{m}" for d, m in pairs],
                tot=tot_arr, frank=frank_arr, keys=np.concatenate([d["key"].to_numpy(dtype=object) for d in dfs if len(d)]),
                smiles=np.concatenate([d["smiles"].to_numpy(dtype=object) for d in dfs if len(d)]),
                formula_key=np.concatenate([d["formula_key"].to_numpy(dtype=np.uint64) for d in dfs if len(d)]),
                spectra=spectra, lib_sim=lib_arr, lib_cut=cut_arr, batch_ids=None, config=cfg_bdn,
                precomputed_batch_pairs={"__all__": bdn[bkey]},
            )
        for i, ((ds, mid), stratum) in enumerate(zip(pairs, strata)):
            s, e = int(off[i]), int(off[i + 1])
            df_m = dfs[i]
            tkeys = bctx.mol_info[(ds, mid)]["truth_keys"]
            if (ds, mid) not in cluster_folds:
                st_["missing_fold"] += 1
            cid, fold = cluster_folds.get((ds, mid), (f"{ds}:{mid}", 0))
            base = {"ds": ds, "mid": mid, "stratum": stratum, "tkeys": tkeys, "cluster_id": str(cid), "fold": int(fold)}
            st_["records"] += 1
            if e <= s:
                out.append({**base, "known_rows": [], "novels": [], "p_shipped": np.zeros(0), "xv3": np.zeros((0, 60)),
                            "variant": BS_VARIANT[stratum], "is_promoted": False})
                continue
            tot_m, frank_m, lib_m, cut_m = tot_arr[s:e], frank_arr[s:e], lib_arr[s:e], cut_arr[s:e]
            perm, prom = rank_score.order(np.zeros(e - s, dtype=np.int64), np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
            known_rows, fk_to_f, default_f = _known_rows(df_m, mid, tot_m, frank_m, lib_m, perm, prom)
            is_c3 = stratum in BAC.CLASS3_STRATA
            excl = excls[i]
            parent_excl = set(excl) | (set(bctx.e180_keys) if spec.reach_exclude_e180_parents else set())
            del_ranks: set[int] = set()
            surv: list[str] = []
            if stratum == "Class3B_cluster":
                o = bctx.mol_cands[(ds, mid)]
                ob = o[~o["key"].astype(str).isin(tkeys)]
                if not ob.empty:
                    oi = np.argsort(-np.nan_to_num(ob["tot_base"].to_numpy(dtype=np.float64), nan=-1e9), kind="mergesort")
                    for r1, ok in enumerate(ob["key"].astype(str).to_numpy()[oi][:15], start=1):
                        if ok in excl:
                            del_ranks.add(r1)
                surv = [str(df_m["smiles"].iat[int(ix)]) for ix in perm[:CUT][:10]]
            raw = bctx.reach_novels.get((ds, f"{'twins' if stratum == 'Class1_twins' else 'noref'}_{'B' if is_c3 else 'A'}", mid), ())
            if not raw:
                filt = []
            elif stratum == "Class3B_cluster":
                filt = BAD.filter_generated_by_parent_exclusion(raw, parent_excl, strict_tier3b=True, deleted_seed_ranks=del_ranks,
                                                                surviving_top_seed_smiles=surv, fp_cache=bctx._fp_cache)
            else:
                filt = BAD.filter_generated_by_parent_exclusion(raw, parent_excl)
            novels = _attach_novels(filt, fk_to_f, default_f, finite_only=False)
            rec = _finish_record(base, known_rows, novels, df_m, perm[:CUT], ship, psmap, mcache, BS_VARIANT[stratum])
            rec["is_promoted"] = bool(prom.any())
            out.append(rec)
        if (b_idx + 1) % 5 == 0:
            _log(f"  boardsim board {b_idx + 1}/{len(boards)} ({time.time() - t0:.0f} s)")
    _log(f"Precomputed {len(out):,} boardsim dev_2_3 records in {time.time() - t0:.1f} s.")
    return out, st_


def precompute_dev04(univ, *, mode: str, ship: Shipped, only_pairs=None) -> dict[str, list[dict[str, Any]]]:
    """dev04 Cond A / Cond B records on the patched cv2 base (no T08, no T27 external library)."""
    t0 = time.time()
    mcache: dict[str, str] = {}
    out: dict[str, list[dict[str, Any]]] = {}
    for ds in R35.DEV04_DATASETS:
        lst = []
        for ds_k, mid in sorted(p for p in univ["mol_meta"] if p[0] == ds):
            if only_pairs is not None and (ds_k, mid) not in only_pairs:
                continue
            cdf = univ["mol_cands"].get((ds_k, mid))
            if cdf is None or cdf.empty:
                continue
            tkeys = univ["mol_meta"][(ds_k, mid)]["truth_keys"]
            cid, fold = univ["cluster_folds"][(ds_k, mid)]
            conds = {}
            for cond in ("A", "B"):
                df_m = cdf[~cdf["key"].astype(str).isin(tkeys)].reset_index(drop=True) if cond == "B" else cdf
                if df_m.empty:
                    continue
                tot_m = df_m["tot_base"].to_numpy(dtype=np.float64)
                frank_m = df_m["formula_rank"].to_numpy(dtype=np.int32)
                lib_m = df_m[f"lib_{mode}_t1a"].to_numpy(dtype=np.float64)
                cut_m = np.where(df_m["e180_mask"].to_numpy(dtype=bool), 0.90, 0.75)
                perm, prom = rank_score.order(np.zeros(len(df_m), dtype=np.int64), np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
                known_rows, fk_to_f, default_f = _known_rows(df_m, mid, tot_m, frank_m, lib_m, perm, prom)
                parent_excl = (set(tkeys) | set(univ["e180_keys"])) if cond == "B" else set(univ["e180_keys"])
                raw = univ["reach_novels"].get((ds_k, f"{mode}_{cond}", mid), ())
                filt = BAD.filter_generated_by_parent_exclusion(raw, parent_excl) if raw else []
                novels = _attach_novels(filt, fk_to_f, default_f, finite_only=True)
                base = {"ds": ds_k, "mid": mid, "fold": int(fold), "cluster_id": str(cid), "tkeys": tkeys, "cond_tag": cond}
                rec = _finish_record(base, known_rows, novels, df_m, perm[:CUT], ship, univ["parent_smiles_map"], mcache, f"{mode}_{cond}")
                rec["is_promoted"] = bool(prom.any())
                conds[cond] = rec
            lst.append({"ds": ds_k, "mid": mid, "tkeys": tkeys, "fold": int(fold), "cond": conds})
        out[ds] = lst
    _log(f"Precomputed dev04 [{mode}] in {time.time() - t0:.1f} s.")
    return out


# ---------------------------------------------------------------------------- episodes & nested fits


def build_episodes(univ) -> tuple[list[SM.EpisodeRecord], np.ndarray]:
    t0 = time.time()
    fpc: dict[str, Any] = {}
    eps, folds = [], []
    for pair in sorted(univ["mol_meta"]):
        ds, mid = pair
        cid, fold = univ["cluster_folds"][pair]
        if cid in univ["sealed_clusters"]:
            continue
        cdf = univ["mol_cands"].get(pair)
        if cdf is None or cdf.empty:
            continue
        nb = univ["reach_novels"].get((ds, "noref_B", mid), ())
        na = univ["reach_novels"].get((ds, "noref_A", mid), ())
        if not nb and not na:
            continue
        meta = univ["mol_meta"][pair]
        for ep in SM.build_five_condition_episodes_for_molecule(
            dataset=ds, molecule_id=mid, cluster_id=cid, truth_keys=meta["truth_keys"], truth_smiles=meta["smiles"],
            cand_df=cdf, cond_b_novels=nb, cond_a_novels=na, flags_by_key=univ["flags_by_key"], weight_cfg=univ["weight_cfg"],
            parent_smiles_map=univ["parent_smiles_map"], e180_keys=univ["e180_keys"], include_w13c1=False, fp_cache=fpc,
        ):
            eps.append(ep)
            folds.append(int(fold))
    _log(f"Built {len(eps):,} non-sealed episodes in {time.time() - t0:.1f} s.")
    return eps, np.asarray(folds, dtype=np.int64)


def fit_nested(eps, ep_folds, psmap, ps: PoolScores, arms: Sequence[str]) -> tuple[dict, dict[str, Any]]:
    from threadpoolctl import threadpool_limits

    mcache: dict[str, str] = {}
    t0 = time.time()
    xv3 = [SM.extract_multicond_features(ep.novel_rows, ep.known_ctx, schema=V3, parent_smiles_map=psmap, murcko_cache=mcache) for ep in eps]
    y_all = np.concatenate([ep.y_gen for ep in eps])
    row_f = np.concatenate([np.full(len(ep.y_gen), f, dtype=np.int64) for ep, f in zip(eps, ep_folds)])
    row_cond = np.concatenate([np.full(len(ep.y_gen), ep.condition, dtype=object) for ep in eps])
    _log(f"Episode v3 features: {len(y_all):,} rows in {time.time() - t0:.1f} s.")
    models: dict[tuple[str, int, int | None], SM.MultiCondSpecialist] = {}
    stats: dict[str, Any] = {"episode_rows": int(len(y_all)), "episode_positives": int(y_all.sum()),
                             "episodes": int(len(eps)), "rows_by_condition": pd.Series(row_cond).value_counts().to_dict()}
    jobs = [(f, None) for f in FOLDS] + [(f, g) for f in FOLDS for g in FOLDS if g != f]
    for arm in arms:
        ta = time.time()
        schema, extra = ARMS[arm]
        X = np.vstack([arm_X(x, ep.novel_rows, ep.known_rows, ep.dataset, ep.molecule_id, EP_VARIANT[ep.condition], arm, ps)
                       for x, ep in zip(xv3, eps)])
        if extra:
            j0 = 60
            names = list(extra)
            stats[f"{arm}_episode_feature_means"] = {n: round(float(np.mean(X[:, j0 + i])), 5) for i, n in enumerate(names)}
            if "has_ma1a" in names:
                stats[f"{arm}_episode_rows_has_ma1a"] = round(float(np.mean(X[:, j0 + names.index("has_ma1a")])), 6)
            if "ana_covered" in names:
                stats[f"{arm}_episode_rows_ana_covered"] = round(float(np.mean(X[:, j0 + names.index("ana_covered")])), 6)
        with threadpool_limits(limits=int(os.environ.get("W16_FIT_THREADS", "6"))):
            for f, g in jobs:
                held = {f} if g is None else {f, g}
                tr = ~np.isin(row_f, list(held))
                seed = 42 + f if g is None else 42 + 10 * (f + 1) + g
                models[(arm, f, g)] = SM.MultiCondSpecialist(l2=5.0, hgbr_max_iter=180, feature_schema=schema,
                                                             random_state=seed).fit(X[tr], y_all[tr])
        m0 = models[(arm, 0, None)]
        if extra and getattr(m0, "logit_", None) is not None:
            w = m0.logit_.w_
            stats[f"{arm}_outer0_logit_weights_extra"] = {n: round(float(w[60 + i]), 5) for i, n in enumerate(extra)}
        _log(f"Fit {len(jobs)} nested models for arm={arm} ({schema}, {X.shape[1]} features) in {time.time() - ta:.1f} s.")
        del X
    return models, stats


def attach_probabilities(recs, models, ps: PoolScores, arms, *, inner: bool) -> None:
    """`p_out[arm]` from the outer model of the record's fold; with `inner`, `p_in[arm][f]` from model (arm, f, fold)
    for every f != fold. One batched predict per (model, record fold): per-record HGBR calls are far too slow."""
    lens = np.array([len(r["novels"]) for r in recs], dtype=np.int64)
    rfold = np.array([int(r["fold"]) for r in recs], dtype=np.int64)
    for r in recs:
        r["p_out"], r["p_in"] = {}, {}
    for arm in arms:
        X_list = [arm_X(r["xv3"], r["novels"], r["known_rows"], r["ds"], r["mid"], r["variant"], arm, ps) if len(r["novels"])
                  else None for r in recs]
        nf = len(SM.FEATURES_BY_SCHEMA[ARMS[arm][0]])
        for g in FOLDS:
            idx = np.flatnonzero((rfold == g) & (lens > 0))
            for r in (recs[i] for i in np.flatnonzero(rfold == g)):
                r["p_out"][arm] = np.zeros(0)
                if inner:
                    r["p_in"].setdefault(arm, {f: np.zeros(0) for f in FOLDS if f != g})
            if not len(idx):
                continue
            X = np.vstack([X_list[i] for i in idx])
            assert X.shape[1] == nf
            cuts = np.cumsum(lens[idx])[:-1]
            for i, p in zip(idx, np.split(models[(arm, g, None)].predict_proba(X), cuts)):
                recs[i]["p_out"][arm] = p
            if inner:
                for f in FOLDS:
                    if f == g:
                        continue
                    for i, p in zip(idx, np.split(models[(arm, f, g)].predict_proba(X), cuts)):
                        recs[i]["p_in"][arm][f] = p


class CleanBase:
    """Clean `0.492` base (`--base clean_0492`): the same profile with NO combiner_v2 patch: original `sp_all`,
    `flare_v1` kept, cube novel `sp_neural` untouched. Same interface as `CV2`, all no-ops."""

    def patch_df(self, df: pd.DataFrame, ds: str, mid: str) -> tuple[pd.DataFrame, int]:
        return df.copy(), 0

    def recalibrate_novels(self, reach_novels, mol_cands) -> dict[str, int]:
        return {"novel_rows": 0, "novel_rows_recalibrated": 0}


BASES = {"cv2_0492": "w15_ma1a_cv2_0492", "clean_0492": "clean_0492_w13c1_p59v2"}


# ---------------------------------------------------------------------------- ranking with the rank-1 guard


def rank_shipped(r, ship: Shipped) -> list[dict[str, Any]]:
    if not r["known_rows"]:
        return []
    if not r["novels"]:
        return list(r["known_rows"][:CUT])
    return LIR.admit_specialist_candidates(r["known_rows"], r["novels"], r["p_shipped"], ship.policy, top_k=CUT)


def rank_guarded(r, probs: np.ndarray, policy, ship_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Arm order with place 1 frozen to the shipped arm's place 1; <= MAX_GEN generated rows in the top 25."""
    if not r["known_rows"]:
        return []
    arm = LIR.admit_specialist_candidates(r["known_rows"], r["novels"], probs, policy, top_k=CUT) if r["novels"] else list(r["known_rows"][:CUT])
    if not ship_list:
        return arm
    top = ship_list[0]
    rest = [x for x in arm if str(x["key"]) != str(top["key"])]
    out = [top] + rest
    n_gen = sum(1 for x in out if x.get("is_generated", False))
    while n_gen > MAX_GEN:
        j = max(i for i, x in enumerate(out) if i > 0 and x.get("is_generated", False))
        out.pop(j)
        n_gen -= 1
    return out[:CUT]


def boards_from_records(recs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"board_idx": 0, "recs": list(recs)}]


def m6_sub1(res: Mapping[str, Any]) -> float:
    return float(sum(float(BAC.BOARD_WEIGHT_PRESETS["m6_sub1_calibrated"][s]) * float(res["per_stratum"][s]) for s in BAC.STRATA))


def choose_policies(bs_recs, ship: Shipped, arms, grid) -> dict[tuple[str, int], dict[str, Any]]:
    """Per (arm, outer fold f): argmax of m6_sub1 over the never-Place-1 grid on folds != f with inner-model probs."""
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for arm in arms:
        for f in FOLDS:
            tr = [r for r in bs_recs if int(r["fold"]) != f]
            scores = {}
            for name, pol in grid.items():
                res = R35._eval_ranker_on_boards(
                    boards_from_records(tr), lambda r, _p=pol, _f=f: rank_guarded(r, r["p_in"][arm][_f], _p, r["_ship_list"]),
                    label=f"{arm}_{f}_{name}")
                scores[name] = round(m6_sub1(res), 6)
            best = max(grid, key=lambda n: (scores[n], -list(grid).index(n)))
            out[(arm, f)] = {"policy": best, "inner_m6_sub1": scores}
    return out


# ---------------------------------------------------------------------------- statistics (from MA-0C run_nested_oof)


def paired_bootstrap_presets(cand, base, *, n_boot: int = N_BOOT, seed: int = 20261206) -> dict[str, Any]:
    strata = list(BAC.STRATA)
    c = np.asarray(cand["mrr_arr"], dtype=np.float64)
    b = np.asarray(base["mrr_arr"], dtype=np.float64)
    if not (np.array_equal(cand["clusters_arr"], base["clusters_arr"]) and np.array_equal(cand["strata_arr"], base["strata_arr"])):
        raise RuntimeError("paired bootstrap: arms are not aligned record by record")
    st, cl = cand["strata_arr"], cand["clusters_arr"]
    _, inv = np.unique(cl, return_inverse=True)
    n_cl = int(inv.max()) + 1
    cs, bs, cnt = np.zeros((n_cl, len(strata))), np.zeros((n_cl, len(strata))), np.zeros((n_cl, len(strata)))
    for si, s in enumerate(strata):
        m = st == s
        np.add.at(cs[:, si], inv[m], c[m])
        np.add.at(bs[:, si], inv[m], b[m])
        np.add.at(cnt[:, si], inv[m], 1.0)
    tot = np.maximum(cnt.sum(axis=0), 1.0)
    cm, bm = cs.sum(axis=0) / tot, bs.sum(axis=0) / tot
    rng = np.random.default_rng(seed)
    bd = np.empty((n_boot, len(strata)))
    bo = np.empty(n_boot)
    for lo in range(0, n_boot, 1000):
        idx = rng.integers(0, n_cl, size=(min(1000, n_boot - lo), n_cl))
        bd[lo:lo + len(idx)] = (cs[idx].sum(axis=1) - bs[idx].sum(axis=1)) / np.maximum(cnt[idx].sum(axis=1), 1.0)
        bo[lo:lo + len(idx)] = (cs[idx].sum(axis=(1, 2)) - bs[idx].sum(axis=(1, 2))) / np.maximum(cnt[idx].sum(axis=(1, 2)), 1.0)
    out: dict[str, Any] = {"n_clusters": n_cl, "n_records": int(len(c)), "n_boot": n_boot, "expected_board_mrr": {}, "per_stratum": {}}
    for pname, wmap in BAC.BOARD_WEIGHT_PRESETS.items():
        w = np.array([float(wmap[s]) for s in strata])
        lo_, hi_ = np.quantile(bd @ w, [0.025, 0.975])
        out["expected_board_mrr"][pname] = {"cand": float(cm @ w), "base": float(bm @ w), "delta": float((cm - bm) @ w),
                                            "ci95": [float(lo_), float(hi_)]}
    lo_, hi_ = np.quantile(bo, [0.025, 0.975])
    out["overall"] = {"cand": float(c.mean()), "base": float(b.mean()), "delta": float(c.mean() - b.mean()), "ci95": [float(lo_), float(hi_)]}
    for si, s in enumerate(strata):
        lo_, hi_ = np.quantile(bd[:, si], [0.025, 0.975])
        out["per_stratum"][s] = {"cand": float(cm[si]), "base": float(bm[si]), "delta": float(cm[si] - bm[si]), "ci95": [float(lo_), float(hi_)]}
    out["h_top1_indb"] = {"cand": float(cand["h_top1_indb"]), "base": float(base["h_top1_indb"]),
                          "delta": float(cand["h_top1_indb"] - base["h_top1_indb"])}
    out["t1_harm_all"] = {"cand": int(cand["t1_harm_all"]), "base": int(base["t1_harm_all"])}
    out["mean_gen_in_top25"] = {"cand": float(cand["mean_gen_in_top25"]), "base": float(base["mean_gen_in_top25"])}
    return out


def mean_ci(d, *, n_boot: int = N_BOOT, seed: int = 20261207) -> dict[str, Any]:
    d = np.asarray(d, dtype=np.float64)
    if len(d) == 0:
        return {"n": 0, "delta": 0.0, "ci95": [0.0, 0.0], "n_better": 0, "n_worse": 0}
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for lo in range(0, n_boot, 1000):
        idx = rng.integers(0, len(d), size=(min(1000, n_boot - lo), len(d)))
        boots[lo:lo + len(idx)] = d[idx].mean(axis=1)
    lo_, hi_ = np.quantile(boots, [0.025, 0.975])
    return {"n": int(len(d)), "delta": float(d.mean()), "ci95": [float(lo_), float(hi_)],
            "n_better": int((d > 1e-12).sum()), "n_worse": int((d < -1e-12).sum())}


def dev04_compare(cand, base, univ) -> dict[str, Any]:
    ca, cb, ba, bb = cand["mrr_a"], cand["mrr_b"], base["mrr_a"], base["mrr_b"]
    ann = {p: any(BAC._is_key_annotated(str(tk), univ["flags_by_key"], masked_keys=None) for tk in meta["truth_keys"])
           for p, meta in univ["mol_meta"].items()}
    slices: dict[str, Callable[[tuple[str, str]], bool]] = {
        "enveda_0_4": lambda p: p[0] == "enveda_natural_products",
        "timsbench": lambda p: p[0] == "timsbench_plant_standards",
        "enveda_0_4+timsbench": lambda p: p[0] in ("enveda_natural_products", "timsbench_plant_standards"),
        "public_np_0_4": lambda p: p[0] == "public_natural_products",
        "gnps_timstof_stress_0_4": lambda p: p[0] == "gnps_timstof_stress",
        "np_annotated": lambda p: bool(ann.get(p, False)),
        "dev_pubchem_only": lambda p: not bool(ann.get(p, False)),
        "dev04_all": lambda p: True,
    }
    out: dict[str, Any] = {}
    for name, fn in slices.items():
        pa_ = sorted(p for p in ca if p in ba and fn(p))
        pb_ = sorted(p for p in cb if p in bb and fn(p))
        rec = {"cond_a": mean_ci([ca[p] - ba[p] for p in pa_]), "cond_b": mean_ci([cb[p] - bb[p] for p in pb_])}
        both = sorted(set(pa_) & set(pb_))
        if both:
            rec["joint_6_1"] = mean_ci([0.635 * (ca[p] - ba[p]) + 0.365 * (cb[p] - bb[p]) for p in both])
        out[name] = rec
    per_mol = []
    for p in sorted(ca):
        if p[0] not in ("enveda_natural_products", "timsbench_plant_standards") or p not in ba:
            continue
        da = ca[p] - ba[p]
        db = (cb[p] - bb[p]) if (p in cb and p in bb) else None
        if da != 0.0 or (db is not None and db != 0.0):
            per_mol.append({"dataset": p[0], "molecule_id": p[1], "cond_a_diff": da, "cond_b_diff": db})
    out["enveda_timsbench_nonzero_per_molecule"] = per_mol
    out["enveda_timsbench_cond_a_regressions"] = sum(1 for x in per_mol if x["cond_a_diff"] < 0.0)
    return out


def run_judge(res, base, *, mode: str, run_tag: str) -> dict[str, Any]:
    out_json = RES_DIR / f"judge_lao_{run_tag}_{mode}_dev04.json"
    cmd = [sys.executable, "-I", str(JUDGE_DEV_ONLY), "lao", "--tier", "dev04", "--mode", mode,
           "--cond-a-dir", str(res["dir_a"]), "--cond-b-dir", str(res["dir_b"]), "--branch", BRANCH, "--track", "track2",
           "--out-json", str(out_json), "--no-log",
           "--base-a-dir", str(base["dir_a"]), "--base-b-dir", str(base["dir_b"]), "--verdict-mode", "incremental"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        _log(f"judge.py lao stderr:\n{proc.stderr[-3000:]}")
        raise RuntimeError(f"judge.py lao failed ({proc.returncode})")
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    return {"verdict": rep.get("verdict"), "reasons": rep.get("reasons", []), "json": str(out_json.relative_to(ROOT))}


# ---------------------------------------------------------------------------- within-pool discrimination


def pool_metrics(recs, arms, ps: PoolScores, label: str) -> dict[str, Any]:
    """Pools (records) with >= 1 answer row among the novels: pooled AUROC / AP and per-pool Top-1 of each score."""
    cols: dict[str, list[float]] = {}
    ys: list[int] = []
    top1: dict[str, list[float]] = {}
    n_pools = n_rows = 0
    for r in recs:
        nov = r["novels"]
        if not nov:
            continue
        y = np.array([1 if str(x["key"]) in r["tkeys"] else 0 for x in nov])
        if y.sum() == 0:
            continue
        n_pools += 1
        n_rows += len(y)
        ex = extra_features(nov, r["known_rows"], r["ds"], r["mid"], r["variant"], MA_FEATS + ANA_FEATS, ps)
        sc = {"sp_plus_f": np.nan_to_num(np.array([float(x["sp_plus_f"]) for x in nov]), nan=-1e9),
              "p_shipped": np.asarray(r["p_shipped"])}
        for j, n in enumerate(MA_FEATS + ANA_FEATS):
            if n in ("has_ma1a", "ana_covered", "ana_log1p_n_rel", "ma1a_h1_bce"):
                continue
            sc[n] = ex[:, j]
        for a in arms:
            sc[f"p_{a}"] = np.asarray(r["p_out"][a])
        for k, v in sc.items():
            cols.setdefault(k, []).extend(v.tolist())
            best = np.flatnonzero(v >= np.max(v) - 1e-12)  # tie-aware: expected hit over the tied best rows
            top1.setdefault(k, []).append(float(np.mean(y[best])))
        ys.extend(y.tolist())
    y_all = np.asarray(ys)
    out: dict[str, Any] = {"label": label, "pools_with_answer": n_pools, "rows": n_rows, "positives": int(y_all.sum()) if len(y_all) else 0,
                           "scores": {}}
    for k, v in cols.items():
        v = np.asarray(v)
        ok = len(set(y_all.tolist())) == 2
        out["scores"][k] = {"auroc": round(float(roc_auc_score(y_all, v)), 5) if ok else None,
                            "ap": round(float(average_precision_score(y_all, v)), 5) if ok else None,
                            "top1": round(float(np.mean(top1[k])), 5) if top1[k] else None}
    return out


# ---------------------------------------------------------------------------- main


def _jd(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="2 boards, 1 in 5 episodes, 120 dev04 molecules, no judge")
    ap.add_argument("--n-boards", type=int, default=20)
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--ana-pq", type=Path, default=ANA_PQ)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--no-parity", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--base", choices=list(BASES), default="cv2_0492",
                    help="cv2_0492: MA-1A combiner_v2 patch, flare_v1 NaN; clean_0492: unpatched profile, flare_v1 kept")
    args = ap.parse_args(argv)
    t0 = time.time()
    tag = f"_{args.tag}" if args.tag else ("_smoke" if args.smoke else "")
    arms = list(args.arms)
    if "base" not in arms:
        arms = ["base", *arms]
    from threadpoolctl import threadpool_limits

    _tp = threadpool_limits(limits=int(os.environ.get("W16_FIT_THREADS", "6")))  # noqa: F841 (kept for the whole run)
    register_schemas()
    grid = policy_grid()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    R35.WORK_DIR = WORK_DIR / f"r35_work{tag}"
    R35.RES_DIR = RES_DIR
    DC.DEFAULT_OUT_CUBE = DEV_CUBE  # the dev-only cube the combiner was fit on (no external_check rows)

    ps = PoolScores(args.ana_pq)
    _log(f"Pool scores: {ps.coverage()} (AnaCross file {ps.ana_path})")
    if not ps.ana and any(a in ("ana", "both") for a in arms):
        raise FileNotFoundError(f"AnaCross features missing: {args.ana_pq}")
    cv2 = CV2() if args.base == "cv2_0492" else CleanBase()
    bname = BASES[args.base]
    _log(f"Base: {args.base} ({bname})")

    univ = R35.load_dev04_universe({})
    bad = [p for p in univ["mol_meta"] if p not in strict_io.dev04_pairs()]
    if bad:
        raise RuntimeError(f"{len(bad)} non-dev04 molecules in the universe")
    n_patch = 0
    rc_univ = cv2.recalibrate_novels(univ["reach_novels"], univ["mol_cands"])
    for p in list(univ["mol_cands"]):
        univ["mol_cands"][p], h = cv2.patch_df(univ["mol_cands"][p], *p)
        n_patch += h
    _log(f"cv2 patch on the dev04 universe: {n_patch:,} shortlist rows replaced; novels {rc_univ}")

    eps, ep_folds = build_episodes(univ)
    if args.smoke:
        keep = np.arange(len(eps)) % 5 == 0
        eps, ep_folds = [e for e, k in zip(eps, keep) if k], ep_folds[keep]
    models, fit_stats = fit_nested(eps, ep_folds, univ["parent_smiles_map"], ps, arms)
    del eps

    # ---- boardsim dev_2_3
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    del manifest_full
    bctx = BAC.BoardSimContext(manifest, cube_dir=DEV_CUBE, log=_log)
    assert bctx.casmi_files_read == 0
    n_boards = 2 if args.smoke else int(args.n_boards)
    boards = BAC.sample_virtual_boards(bctx.manifest_df, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)[:n_boards]
    spec = replace(BAC.profile_spec_from_json(SHIPPED_PROFILE), name=bname, subformula_ranker_weight=0.0)
    ship = Shipped(bctx, spec)
    rc_bs = cv2.recalibrate_novels(bctx.reach_novels, bctx.mol_cands)
    bs_recs, bs_stats = precompute_boardsim(bctx, boards, spec, cv2, ship, univ["cluster_folds"], univ["parent_smiles_map"])
    for r in bs_recs:
        r["_ship_list"] = rank_shipped(r, ship)
    res_ship = R35._eval_ranker_on_boards(boards_from_records(bs_recs), lambda r: r["_ship_list"], label=f"shipped_{args.base}")
    parity: dict[str, Any] = {}
    if not args.no_parity:
        orig_prep = BAC._prepare_molecule_stage1_stage2

        def _wrapped(c, ds, mid, stratum, sp, **kw):
            df, ex = orig_prep(c, ds, mid, stratum, sp, **kw)
            return cv2.patch_df(df, str(ds), str(mid))[0], ex

        BAC._prepare_molecule_stage1_stage2 = _wrapped
        try:
            bctx._prob_cache.clear()
            ref = BAC.evaluate_profile_across_boards(bctx, boards, spec, precomputed_bdn_pairs={})
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep
        d = np.abs(np.asarray(ref["_mrr_flat"]) - np.asarray(res_ship["mrr_arr"]))
        parity = {"records": int(len(d)), "max_abs_mrr_diff": float(d.max()) if len(d) else 0.0, "n_diff": int((d > 1e-12).sum()),
                  "boardsim_per_stratum": ref["per_stratum"], "records_per_stratum": res_ship["per_stratum"],
                  "boardsim_m6_sub1": float(ref["expected_board_mrr_by_preset"].get("m6_sub1_calibrated", float("nan")))
                  if isinstance(ref["expected_board_mrr_by_preset"], dict) else None}
        _log(f"Shipped {args.base} record replay vs boardsim_ac: {parity['n_diff']} of {parity['records']} records differ "
             f"(max |dMRR| {parity['max_abs_mrr_diff']:.2e})")
    attach_probabilities(bs_recs, models, ps, arms, inner=True)
    _log("Attached outer + inner probabilities to the boardsim records.")
    t_c = time.time()
    chosen = choose_policies(bs_recs, ship, arms, grid)
    _log(f"Policy selection in {time.time() - t_c:.1f} s.")
    _log("Chosen policies: " + json.dumps({f"{a}_{f}": v["policy"] for (a, f), v in chosen.items()}))

    def rank_arm(r, arm):
        return rank_guarded(r, r["p_out"][arm], grid[chosen[(arm, int(r["fold"]))]["policy"]], r["_ship_list"])

    res_bs = {a: R35._eval_ranker_on_boards(boards_from_records(bs_recs), lambda r, _a=a: rank_arm(r, _a), label=a) for a in arms}
    flips_bs = {a: sum(1 for r in bs_recs if r["_ship_list"] and str(rank_arm(r, a)[0]["key"]) != str(r["_ship_list"][0]["key"])) for a in arms}
    dev23 = {f"shipped_{args.base}": {"per_stratum": res_ship["per_stratum"], "m6_sub1": m6_sub1(res_ship),
                                  "h_top1_indb": res_ship["h_top1_indb"], "overall": float(np.mean(res_ship["mrr_arr"]))},
             "rank1_flips_vs_shipped": flips_bs}
    for a in arms:
        dev23[f"{a}_vs_shipped"] = paired_bootstrap_presets(res_bs[a], res_ship)
        if a != "base":
            dev23[f"{a}_vs_base"] = paired_bootstrap_presets(res_bs[a], res_bs["base"])
    dev23["pool_metrics_class3b_tier3b"] = pool_metrics([r for r in bs_recs if r["stratum"] == "Class3B_cluster"], arms, ps, "boardsim Class3B (Tier 3B, co072)")
    dev23["pool_metrics_class3a"] = pool_metrics([r for r in bs_recs if r["stratum"] == "Class3A_1hop"], arms, ps, "boardsim Class3A (Cond B)")
    for a in arms:
        e = dev23[f"{a}_vs_shipped"]["expected_board_mrr"]["m6_sub1_calibrated"]
        _log(f"dev_2_3 {a} vs shipped: m6_sub1 {e['delta']:+.5f} {e['ci95']}  flips={flips_bs[a]}")
    del bs_recs, bctx

    # ---- dev04
    only = None
    if args.smoke:
        only = set(sorted(univ["mol_meta"])[:80]) | {p for p in univ["mol_meta"] if p[0] in ("enveda_natural_products", "timsbench_plant_standards")}
    dev04: dict[str, Any] = {}
    for mode in ("noref", "twins"):
        pre = precompute_dev04(univ, mode=mode, ship=ship, only_pairs=only)
        allr = [c for lst in pre.values() for e in lst for c in e["cond"].values()]
        attach_probabilities(allr, models, ps, arms, inner=False)
        for r in allr:
            r["_ship_list"] = rank_shipped(r, ship)
        res_s = R35.write_dev04_and_judge(pre, mode=mode, run_tag=f"w16_shipped_{args.base}{tag}", rank_fn=lambda r: r["_ship_list"], run_judge=False)
        res_a = {a: R35.write_dev04_and_judge(pre, mode=mode, run_tag=f"w16_{a}{tag}", rank_fn=lambda r, _a=a: rank_arm(r, _a), run_judge=False)
                 for a in arms}
        flips = {a: {"cond_a_all": 0, "cond_a_enveda_tims": 0, "cond_b_all": 0} for a in arms}
        for r in allr:
            if not r["_ship_list"]:
                continue
            k0 = str(r["_ship_list"][0]["key"])
            for a in arms:
                if str(rank_arm(r, a)[0]["key"]) != k0:
                    if r["cond_tag"] == "A":
                        flips[a]["cond_a_all"] += 1
                        if r["ds"] in ("enveda_natural_products", "timsbench_plant_standards"):
                            flips[a]["cond_a_enveda_tims"] += 1
                    else:
                        flips[a]["cond_b_all"] += 1
        do_judge = not (args.no_judge or args.smoke)
        md: dict[str, Any] = {"rank1_flips_vs_shipped": flips}
        for a in arms:
            md[f"{a}_vs_shipped"] = dev04_compare(res_a[a], res_s, univ)
            md[f"judge_{a}_vs_shipped"] = run_judge(res_a[a], res_s, mode=mode, run_tag=f"w16_{a}_vs_shipped{tag}") if do_judge else None
            if a != "base":
                md[f"{a}_vs_base"] = dev04_compare(res_a[a], res_a["base"], univ)
                md[f"judge_{a}_vs_base"] = run_judge(res_a[a], res_a["base"], mode=mode, run_tag=f"w16_{a}_vs_base{tag}") if do_judge else None
        if mode == "noref":
            md["pool_metrics_cond_b"] = pool_metrics([r for r in allr if r["cond_tag"] == "B"], arms, ps, "dev04 noref Cond B")
            md["pool_metrics_cond_b_enveda_tims"] = pool_metrics(
                [r for r in allr if r["cond_tag"] == "B" and r["ds"] in ("enveda_natural_products", "timsbench_plant_standards")],
                arms, ps, "dev04 noref Cond B, Enveda + TIMS Bench")
        md["ranked_dirs"] = {"shipped": [str(res_s["dir_a"]), str(res_s["dir_b"])],
                             **{a: [str(res_a[a]["dir_a"]), str(res_a[a]["dir_b"])] for a in arms}}
        dev04[mode] = md
        for a in arms:
            j = md[f"{a}_vs_shipped"]["enveda_0_4+timsbench"].get("joint_6_1", {})
            _log(f"dev04 [{mode}] {a} vs shipped: enveda+tims joint {j.get('delta', 0):+.5f} {j.get('ci95')} | "
                 f"judge={(md[f'judge_{a}_vs_shipped'] or {}).get('verdict')} | flips={flips[a]}")
        del pre, allr

    report = {
        "schema_version": "w16_reach_ana_ma1a_nested_oof/v1",
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 1), "smoke": bool(args.smoke),
        "protocol": {"outer_folds": list(FOLDS), "inner": "4-fold on the outer-training folds, cluster-disjoint (tau 0.72)",
                     "arms": {a: {"schema": ARMS[a][0], "extra_features": list(ARMS[a][1])} for a in arms},
                     "policy_grid": list(grid), "policy_selection": "m6_sub1_calibrated on dev_2_3 folds != f, inner-model probabilities",
                     "rank1_guard": f"place 1 = shipped {args.base} place 1", "max_generated_top25": MAX_GEN,
                     "n_boards": n_boards, "n_boot": N_BOOT, "base": {"name": args.base, "profile": SHIPPED_PROFILE, "subformula_ranker_weight": 0.0,
                                                                     "combiner_v2_arm": CV2_ARM if args.base == "cv2_0492" else None,
                                                                     "flare_v1": "NaN" if args.base == "cv2_0492" else "kept",
                                                                     "t08": False, "t35": False},
                     "dev_cube": str(DEV_CUBE), "truth_absent_queries_in_denominator": True},
        "pool_scores": ps.coverage(), "cv2_patch": {"dev04_shortlist_rows": n_patch, "dev04_novels": rc_univ, "boardsim_novels": rc_bs},
        "boardsim_stats": bs_stats, "shipped_replay_parity": parity, "fit_stats": fit_stats,
        "chosen_policies": {f"{a}_fold{f}": v for (a, f), v in chosen.items()},
        "dev_2_3": dev23, "dev04": dev04, **strict_io.lock_receipt(),
    }
    out = RES_DIR / f"nested_oof_report{tag}.json"
    out.write_text(json.dumps(report, indent=2, default=_jd) + "\n", encoding="utf-8")
    _log(f"Wrote {out} in {time.time() - t0:.1f} s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
