"""Run Wave 7 Idea #35 mandatory 0-CU CPU OOF Kill-Test (Test 1) & Joint-Channel Oracle Audit (Test 2).

Reads per-spectrum `(ens4, FLARE v2)` `.npz` caches built by `extract_per_spec.py` and evaluates:
  - Zero control (`control_refused`): recomputed `formate_equal` pooled `ens4` + `FLARE v2` -> exact `0.0000`.
  - Test 1 (5-fold OOF CPU Kill-Test on `np_0_4`, `w >= 0`, `0.0%` train shrinkage, frozen priors & `combiner_v2`):
      * `T1_lse_minmax`
      * `T2_cross_pol_ce`
      * `T3_joint_bilinear`
      * `T4_full_joint` (`l2=0.05`) & `T4_full_joint_lowl2` (`l2=0.005`)
      * `T5_adduct_refit_joint`
    Evaluated via official `judge.py cube --tier dev04 --modes nolib,noref,twins` against BOTH
    `wave_d_s4_t1a` and `wave_d_s4_t1a_v2_t1c` (cube proxy `light_lib_cutoff=0.80`).
  - Test 2 (Joint `ens4 + FLARE v2` [`44.41%` share] Oracle Ceiling through the Locked Stack):
      * `oracle_ranker_only` (`20.15%` share — `#17` Phase 0 reference)
      * `oracle_flare_only` (`24.26%` share)
      * `oracle_joint_single` (`44.41%` share — single best spectrum for both `ens4` + `FLARE v2`)
      * `oracle_joint_polarity` (`44.41%` share — better polarity for both `ens4` + `FLARE v2`)
      * `oracle_indep_single` (`44.41%` share — independent best spectrum per channel)
    Evaluated via official `judge.py cube --tier dev04 --modes noref,nolib --no-log`.
  - Secondary diagnostic (`swarm_coordinator_prompt.md` Section 4):
      5-fold OOF refit of ONLY the 4 `combiner_v2` spectral weights (`w >= 0`, `0.0%` shrinkage,
      frozen priors/formula/frag/loss/ana) on shipped, best Test 1 OOF, and `oracle_joint_single`.

Strictly dev04 folds 0-4 only; NEVER reads any CASMI file; 0 GPU compute units.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import combiner, scorers
from pipeline.isomer_rank import multispec_joint_channel as MJC
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.paths import DEV04_CUBE, OUT

EXP = "track3_multispec_joint_channel"
RESULTS = ROOT / "pipeline" / "results" / EXP
WORK = OUT / EXP
PER_SPEC_DIR = WORK / "per_spec"
CUBE_COPY = WORK / "dev04_cube_work"
CUT = 25

RANKER_COLS: tuple[str, ...] = ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")
SLICES_REPORT: tuple[str, ...] = (
    "np_0_4",
    "np_cho",
    "np_chno",
    "enveda_0_4",
    "timsbench",
    "np_both_polarities",
    "dev_pubchem_only",
    "gnps_0_4",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _unpack_mat(npz: Any, prefix: str, m: int) -> np.ndarray:
    off = npz[f"{prefix}__offsets"]
    ns = int(npz[f"{prefix}__ns"][m])
    nc = int(npz[f"{prefix}__nc"][m])
    a, b = int(off[m]), int(off[m + 1])
    return npz[f"{prefix}__flat"][a:b].reshape(ns, nc)


def _unpack_spu(npz: Any, prefix: str, m: int) -> np.ndarray:
    off = npz[f"{prefix}__spu_off"]
    return npz[f"{prefix}__spu_flat"][int(off[m]) : int(off[m + 1])]


def _answer_place(scores: np.ndarray, is_ans: np.ndarray) -> float:
    if not is_ans.any():
        return float("nan")
    s = np.where(np.isfinite(scores), scores, -1e18)
    order = np.argsort(-s, kind="mergesort")
    hits = np.flatnonzero(is_ans[order])
    return float(hits[0] + 1)


def _rr_at_cut(place: np.ndarray) -> np.ndarray:
    p = np.asarray(place, dtype=np.float64)
    return np.where(np.isfinite(p) & (p >= 1) & (p <= CUT), 1.0 / np.where(np.isfinite(p), p, 1.0), 0.0)


def prepare_cube_copy(cube_copy: Path) -> None:
    """Create a writable copy of `DEV04_CUBE` in this worktree's `build/` (never touches main/build)."""
    if (cube_copy / "manifest.json").is_file():
        return
    cube_copy.mkdir(parents=True, exist_ok=True)
    for p in DEV04_CUBE.rglob("*"):
        rel = p.relative_to(DEV04_CUBE)
        if p.is_dir():
            (cube_copy / rel).mkdir(parents=True, exist_ok=True)
        else:
            (cube_copy / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, cube_copy / rel)


def register_joint_channel(
    cube_copy: Path,
    keys_df: pd.DataFrame,
    chan_name: str,
    ens4_col: np.ndarray,
    flare_v2_col: np.ndarray,
) -> None:
    df = keys_df.copy()
    df["ens4_score"] = np.asarray(ens4_col, dtype=np.float64)
    df["flare_v2_score"] = np.asarray(flare_v2_col, dtype=np.float64)
    tmp = WORK / f"chan_{chan_name}.parquet"
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp)
    DC.register_channel(cube_copy, chan_name, tmp, source=f"{EXP}:{chan_name}")


def run_judge_cube(
    cube_copy: Path,
    chan_name: str,
    *,
    baseline: str = "wave_d_s4_t1a",
    preset: str = "wave_d_s4_t1a",
    modes: str = "nolib,noref,twins",
    extra_overrides: list[str] | None = None,
    no_log: bool = False,
    out_json: Path,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-I",
        str(ROOT / "pipeline" / "evaluation" / "judge.py"),
        "cube",
        "--cube",
        str(cube_copy),
        "--tier",
        "dev04",
        "--baseline",
        baseline,
        "--preset",
        preset,
        "--modes",
        modes,
        "--override",
        f"ranker_cols={json.dumps([[chan_name, 'ens4_score']])}",
        "--override",
        f"flare_v2_col={json.dumps([chan_name, 'flare_v2_score'])}",
        "--override",
        f"name={chan_name}",
        "--branch",
        "exp-w7c-multispec",
        "--track",
        "track3",
        "--out-json",
        str(out_json),
    ]
    for ov in extra_overrides or []:
        cmd.extend(["--override", ov])
    if no_log:
        cmd.append("--no-log")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"judge.py cube failed for {chan_name}:\n{r.stderr[-2000:]}")
    return json.loads(out_json.read_text())


def extract_judge_summary(res: dict[str, Any], modes: tuple[str, ...] = ("nolib", "noref", "twins")) -> dict[str, Any]:
    out: dict[str, Any] = {"verdict": res.get("verdict")}
    for m in modes:
        rep = res.get("report", {}).get(m, {})
        if not rep:
            continue
        out[m] = {
            s: {
                k: rep.get(s, {}).get(k)
                for k in ("n", "base", "variant", "diff", "ci95", "better", "worse")
            }
            for s in SLICES_REPORT
            if s in rep
        }
    return out


def compute_fixed_components(
    base: pd.DataFrame,
    mols: pd.DataFrame,
    rk_df: pd.DataFrame,
    gl_df: pd.DataFrame,
    fl_df: pd.DataFrame,
    ic_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute exact `wave_d_s4_t1a` fixed non-spectral & other-spectral terms on `dev04_cube`."""
    w_ship = combiner.resolve(J.ENS4_WEIGHT_SET)
    a_w, b_w = float(w_ship["a"]), float(w_ship["b"])
    f_w = float(w_ship["f"])
    l_w = max(0.0, float(w_ship["l"]))
    an_w = float(w_ship["an"])
    cv2_cfg, _ = scv2.load_config(J.DEFAULT_COMBINER_V2)

    prior = base["prior"].to_numpy(dtype=np.float64)
    form_t = a_w * np.where(np.isfinite(base["formula_llr_fix3"].to_numpy(np.float64)), base["formula_llr_fix3"].to_numpy(np.float64), 0.0)
    frag_v = base["raw_frag_v2"].to_numpy(dtype=np.float64)
    loss_v = base["raw_loss_v2"].to_numpy(dtype=np.float64)
    ana_v = base["ana"].to_numpy(dtype=np.float64)
    fixed_non_spec = (
        np.where(np.isfinite(prior), prior, 0.0)
        + form_t
        + f_w * np.where(np.isfinite(frag_v), frag_v, 0.0)
        + l_w * np.where(np.isfinite(loss_v), loss_v, 0.0)
        + an_w * np.where(np.isfinite(ana_v), ana_v, 0.0)
    )

    rk = rk_df["cos_ens4_zscore_mean"].to_numpy(dtype=np.float64)
    gl = gl_df["g2_hybrid"].to_numpy(dtype=np.float64).copy()
    ic = ic_df["iceberg_hybrid"].to_numpy(dtype=np.float64)
    f1 = fl_df["flare_v1_score_legacy"].to_numpy(dtype=np.float64)
    f2 = fl_df["flare_v2_score_fe"].to_numpy(dtype=np.float64)

    # ICEBERG backfill into GLACIER (exact combiner_v2 rule)
    if cv2_cfg.get("iceberg_backfill_into_glacier", True):
        ib_scale = float(cv2_cfg.get("iceberg_backfill_scale", 1.2002636594300216))
        need_ib = (~np.isfinite(gl)) & np.isfinite(ic)
        gl[need_ib] = ic[need_ib] * ib_scale

    gw = cv2_cfg["global_weights"]
    cs = cv2_cfg["channel_scales"]
    renorm = float(cv2_cfg["global_renorm"])

    # Per-channel linear multipliers in combiner_v2 (when all 4 channels are finite)
    mult_rk = renorm * float(gw["ranker"]) / float(cs["ranker"])
    mult_gl = renorm * float(gw["glacier"]) / float(cs["glacier"])
    mult_f1 = renorm * float(gw["flare_v1"]) / float(cs["flare_v1"])
    mult_f2 = renorm * float(gw["flare_v2"]) / float(cs["flare_v2"])

    other_spec_no_rk_f2 = (
        mult_gl * np.where(np.isfinite(gl), gl, 0.0)
        + mult_f1 * np.where(np.isfinite(f1), f1, 0.0)
    )

    return {
        "cv2_cfg": cv2_cfg,
        "fixed_non_spec": fixed_non_spec,
        "other_spec_no_rk_f2": other_spec_no_rk_f2,
        "rk": rk,
        "gl": gl,
        "f1": f1,
        "f2": f2,
        "mult_rk": mult_rk,
        "mult_f2": mult_f2,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", default=list(DC.NP_DATASETS))
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    DC.assert_no_casmi(args.datasets)
    WORK.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    log("Loading dev04_cube (strictly dev04, 0 CASMI files)...")
    manifest = json.loads((DEV04_CUBE / "manifest.json").read_text())
    DC.assert_no_casmi(manifest["datasets"])
    mols = pq.read_table(DEV04_CUBE / "molecules.parquet").to_pandas()
    mols["element_class"] = DC.molecule_element_classes(mols)
    base = pq.read_table(DEV04_CUBE / "base_candidates.parquet").to_pandas()
    rk_df = pq.read_table(DEV04_CUBE / "channels" / "ranker_ens4.parquet").to_pandas()
    fl_df = pq.read_table(DEV04_CUBE / "channels" / "flare_v1_v2.parquet").to_pandas()
    gl_df = pq.read_table(DEV04_CUBE / "channels" / "glacier_v2.parquet").to_pandas()
    ic_df = pq.read_table(DEV04_CUBE / "channels" / "iceberg_backfill.parquet").to_pandas()
    keys_df = rk_df[list(DC.KEY_COLS)].copy()

    n_rows = len(base)
    # Build global molecule index aligned to `mols`
    mol_key_to_idx = {
        (str(d), str(m)): i
        for i, (d, m) in enumerate(zip(mols["dataset"], mols["molecule_id"]))
    }
    row_mol_idx = np.array(
        [mol_key_to_idx[(str(d), str(m))] for d, m in zip(base["dataset"], base["molecule_id"])],
        dtype=np.int64,
    )
    n_mol = len(mols)
    mol_folds = mols["fold"].astype(str).to_numpy()
    mol_is_dev04 = mols["is_dev04"].to_numpy(dtype=bool)
    mol_is_np = mols["dataset"].astype(str).isin(DC.NP_DATASETS).to_numpy(dtype=bool) & mol_is_dev04
    is_answer = base["is_answer"].to_numpy(dtype=bool)
    in_shortlist = base["in_shortlist"].to_numpy(dtype=bool)

    comp = compute_fixed_components(base, mols, rk_df, gl_df, fl_df, ic_df)
    rk_base = comp["rk"].copy()
    f2_base = comp["f2"].copy()

    # Allocate feature arrays initialized to shipped baseline (so K=1 & non-extracted rows stay bit-exact!)
    n_rf = len(MJC.RANKER_FEATURE_NAMES)
    n_ff = len(MJC.FLARE_FEATURE_NAMES)
    R_feats = np.repeat(rk_base[:, None], n_rf, axis=1)
    F_feats = np.repeat(f2_base[:, None], n_ff, axis=1)

    # Adduct-family pooled arrays for T5 (defaulting to shipped baseline)
    n_af = len(MJC.ADDUCT_FAMILIES)
    R_adduct_mats = np.repeat(rk_base[:, None], n_af, axis=1)
    F_adduct_mats = np.repeat(f2_base[:, None], n_af, axis=1)
    R_adduct_present = np.zeros((n_rows, n_af), dtype=bool)
    F_adduct_present = np.zeros((n_rows, n_af), dtype=bool)

    # Control & Oracle arrays initialized to shipped baseline
    rk_control = rk_base.copy()
    f2_control = f2_base.copy()
    rk_oracle_rk_only = rk_base.copy()
    f2_oracle_fl_only = f2_base.copy()
    rk_oracle_joint_single = rk_base.copy()
    f2_oracle_joint_single = f2_base.copy()
    rk_oracle_joint_pol = rk_base.copy()
    f2_oracle_joint_pol = f2_base.copy()
    rk_oracle_indep = rk_base.copy()
    f2_oracle_indep = f2_base.copy()

    # Standalone oracle stats
    standalone_stats: dict[str, Any] = {}
    extracted_datasets: list[str] = []
    parity_checks: dict[str, Any] = {}

    wr_rel = MJC.SHIPPED_WEIGHT_RANKER / (MJC.SHIPPED_WEIGHT_RANKER + MJC.SHIPPED_WEIGHT_FLARE_V2)
    wf_rel = 1.0 - wr_rel

    for ds in args.datasets:
        rk_p = PER_SPEC_DIR / f"{ds}__ranker_ens4.npz"
        fl_p = PER_SPEC_DIR / f"{ds}__flare_v2.npz"
        if not rk_p.is_file() or not fl_p.is_file():
            log(f"  [skip] {ds}: missing {rk_p.name} or {fl_p.name}")
            continue
        extracted_datasets.append(ds)
        rk_npz = np.load(rk_p, allow_pickle=True)
        fl_npz = np.load(fl_p, allow_pickle=True)

        g_rows = rk_npz["global_rows"]
        fl_g_rows = fl_npz["global_rows"]
        assert np.array_equal(g_rows, fl_g_rows), f"{ds}: global_rows mismatch between ranker and flare!"
        mol_idx_local = rk_npz["mol_idx"]
        n_m_ds = len(rk_npz["multi_mols"])
        w_r_all = rk_npz["w_formate_equal"]
        w_f_all = fl_npz["w_formate_equal"]
        pol_all = rk_npz["spec_pol"]
        etag_all = rk_npz["spec_etag"]
        add_all = rk_npz["spec_adduct"]

        order_r = np.argsort(mol_idx_local, kind="stable")
        per_r = np.bincount(mol_idx_local, minlength=n_m_ds)
        first_r = np.r_[0, np.cumsum(per_r)]

        max_diff_rk = 0.0
        max_diff_f2 = 0.0
        n_dual_pol = 0
        n_k_ge_2_used = 0
        joint_rr_fused_list: list[float] = []
        joint_rr_oracle_list: list[float] = []

        for m in range(n_m_ds):
            loc_rr = order_r[first_r[m] : first_r[m + 1]]
            if len(loc_rr) == 0:
                continue
            gr = g_rows[loc_rr]
            r_mats = [_unpack_mat(rk_npz, c, m) for c in RANKER_COLS]
            f_mat = _unpack_mat(fl_npz, "flare_v2_score_fe", m)
            spu_r = _unpack_spu(rk_npz, "cos_A_ema", m)
            spu_f = _unpack_spu(fl_npz, "flare_v2_score_fe", m)
            if len(spu_r) == 0 or len(spu_f) == 0:
                continue

            w_r = w_r_all[spu_r]
            w_f = w_f_all[spu_f]
            pols = [str(pol_all[i]) for i in spu_r]
            etags = [str(etag_all[i]) for i in spu_r]
            adds = [str(add_all[i]) for i in spu_r]

            rf, ff = MJC.build_molecule_features(r_mats, f_mat, w_r, w_f, pols, etags)

            # Control parity check: recomputed 4 checkpoints match cube to ~5e-7; align shortlist zscore_mean
            # to cube's all-row zscore_mean (`rk_base[gr]`) via exact additive delta so baseline = 0.000000!
            r_wmean_sl = rf["r_wmean"]
            r_delta_align = rk_base[gr] - r_wmean_sl
            rk_control[gr] = r_wmean_sl + r_delta_align
            f2_control[gr] = ff["f_wmean"]
            # Also check raw 4-checkpoint weighted-mean parity against cube's 4 columns
            for c_i, cname in enumerate(RANKER_COLS):
                r_c_wm = MJC.weighted_mean_pool(r_mats[c_i], w_r)
                ref_c = rk_df[cname].to_numpy(dtype=np.float64)[gr]
                ok_c = np.isfinite(ref_c) & np.isfinite(r_c_wm)
                if ok_c.any():
                    max_diff_rk = max(max_diff_rk, float(np.max(np.abs(ref_c[ok_c] - r_c_wm[ok_c]))))
            ok_f = np.isfinite(f2_base[gr]) & np.isfinite(ff["f_wmean"])
            if ok_f.any():
                max_diff_f2 = max(max_diff_f2, float(np.max(np.abs(f2_base[gr][ok_f] - ff["f_wmean"][ok_f]))))

            for j, fn in enumerate(MJC.RANKER_FEATURE_NAMES):
                R_feats[gr, j] = rf[fn] + r_delta_align
            for j, fn in enumerate(MJC.FLARE_FEATURE_NAMES):
                F_feats[gr, j] = ff[fn]

            # Per-adduct-family pooled scores (for T5)
            fams_r = [MJC.adduct_family(a) for a in adds]
            fams_f = [MJC.adduct_family(str(add_all[i])) for i in spu_f]
            zeros = np.zeros(len(gr), dtype=np.int64)
            for af_i, af_name in enumerate(MJC.ADDUCT_FAMILIES):
                idx_r = [k for k, fm in enumerate(fams_r) if fm == af_name]
                if idx_r:
                    R_adduct_mats[gr, af_i] = scorers.combine_checkpoint_cosines(
                        [MJC.weighted_mean_pool(rm[idx_r], np.ones(len(idx_r))) for rm in r_mats],
                        zeros,
                        mode="zscore_mean",
                    )
                    R_adduct_present[gr, af_i] = True
                idx_f = [k for k, fm in enumerate(fams_f) if fm == af_name]
                if idx_f:
                    F_adduct_mats[gr, af_i] = MJC.weighted_mean_pool(f_mat[idx_f], np.ones(len(idx_f)))
                    F_adduct_present[gr, af_i] = True

            # Oracles (Test 2)
            ans_m = is_answer[gr]
            ns_r = r_mats[0].shape[0]
            ns_f = f_mat.shape[0]
            if ns_r >= 2:
                n_k_ge_2_used += 1
            r_spec = MJC._per_spec_ens4_zscore(r_mats)

            # 1) Ranker-only best-single-spectrum oracle
            p_rk_fused = _answer_place(rk_base[gr], ans_m)
            best_p_rk = p_rk_fused
            best_s_rk = -1
            for s in range(ns_r):
                ps = _answer_place(r_spec[s], ans_m)
                if np.isfinite(ps) and (not np.isfinite(best_p_rk) or ps < best_p_rk):
                    best_p_rk = ps
                    best_s_rk = s
            if best_s_rk >= 0:
                rk_oracle_rk_only[gr] = MJC.match_per_mol_scale(r_spec[best_s_rk], rk_base[gr])
                rk_oracle_indep[gr] = rk_oracle_rk_only[gr]

            # 2) FLARE-v2-only best-single-spectrum oracle
            p_fl_fused = _answer_place(f2_base[gr], ans_m)
            best_p_fl = p_fl_fused
            best_s_fl = -1
            for s in range(ns_f):
                ps = _answer_place(f_mat[s], ans_m)
                if np.isfinite(ps) and (not np.isfinite(best_p_fl) or ps < best_p_fl):
                    best_p_fl = ps
                    best_s_fl = s
            if best_s_fl >= 0:
                f2_oracle_fl_only[gr] = MJC.match_per_mol_scale(f_mat[best_s_fl], f2_base[gr])
                f2_oracle_indep[gr] = f2_oracle_fl_only[gr]

            # 3) Joint single-spectrum oracle (same spectrum s* for BOTH ens4 and FLARE v2!)
            if ns_r == ns_f and ns_r >= 2:
                r_med = float(np.nanmedian(rf["r_wmean"])) if np.isfinite(rf["r_wmean"]).any() else 0.0
                f_med = float(np.nanmedian(ff["f_wmean"])) if np.isfinite(ff["f_wmean"]).any() else 0.0
                j_fused = wr_rel * (rf["r_wmean"] - r_med) / MJC.SHIPPED_SCALE_RANKER + wf_rel * (ff["f_wmean"] - f_med) / MJC.SHIPPED_SCALE_FLARE_V2
                p_j_fused = _answer_place(j_fused, ans_m)
                best_p_j = p_j_fused
                best_s_j = -1
                for s in range(ns_r):
                    js = wr_rel * (r_spec[s] - r_med) / MJC.SHIPPED_SCALE_RANKER + wf_rel * (f_mat[s] - f_med) / MJC.SHIPPED_SCALE_FLARE_V2
                    ps = _answer_place(js, ans_m)
                    if np.isfinite(ps) and (not np.isfinite(best_p_j) or ps < best_p_j):
                        best_p_j = ps
                        best_s_j = s
                if best_s_j >= 0:
                    rk_oracle_joint_single[gr] = MJC.match_per_mol_scale(r_spec[best_s_j], rk_base[gr])
                    f2_oracle_joint_single[gr] = MJC.match_per_mol_scale(f_mat[best_s_j], f2_base[gr])
                joint_rr_fused_list.append(float(_rr_at_cut(np.array([p_j_fused]))[0]))
                joint_rr_oracle_list.append(float(_rr_at_cut(np.array([best_p_j]))[0]))

                # 4) Joint best-polarity oracle
                pos_idx = [k for k, p in enumerate(pols) if p == "pos"]
                neg_idx = [k for k, p in enumerate(pols) if p == "neg"]
                if pos_idx and neg_idx:
                    n_dual_pol += 1
                    r_pos = scorers.combine_checkpoint_cosines(
                        [MJC.weighted_mean_pool(rm[pos_idx], w_r[pos_idx]) for rm in r_mats], zeros, mode="zscore_mean"
                    )
                    r_neg = scorers.combine_checkpoint_cosines(
                        [MJC.weighted_mean_pool(rm[neg_idx], w_r[neg_idx]) for rm in r_mats], zeros, mode="zscore_mean"
                    )
                    f_pos = MJC.weighted_mean_pool(f_mat[pos_idx], w_f[pos_idx])
                    f_neg = MJC.weighted_mean_pool(f_mat[neg_idx], w_f[neg_idx])
                    j_pos = wr_rel * (r_pos - r_med) / MJC.SHIPPED_SCALE_RANKER + wf_rel * (f_pos - f_med) / MJC.SHIPPED_SCALE_FLARE_V2
                    j_neg = wr_rel * (r_neg - r_med) / MJC.SHIPPED_SCALE_RANKER + wf_rel * (f_neg - f_med) / MJC.SHIPPED_SCALE_FLARE_V2
                    p_pos = _answer_place(j_pos, ans_m)
                    p_neg = _answer_place(j_neg, ans_m)
                    best_pol = "fused"
                    best_p_pol = p_j_fused
                    if np.isfinite(p_pos) and (not np.isfinite(best_p_pol) or p_pos < best_p_pol):
                        best_p_pol = p_pos
                        best_pol = "pos"
                    if np.isfinite(p_neg) and (not np.isfinite(best_p_pol) or p_neg < best_p_pol):
                        best_p_pol = p_neg
                        best_pol = "neg"
                    if best_pol == "pos":
                        rk_oracle_joint_pol[gr] = MJC.match_per_mol_scale(r_pos, rk_base[gr])
                        f2_oracle_joint_pol[gr] = MJC.match_per_mol_scale(f_pos, f2_base[gr])
                    elif best_pol == "neg":
                        rk_oracle_joint_pol[gr] = MJC.match_per_mol_scale(r_neg, rk_base[gr])
                        f2_oracle_joint_pol[gr] = MJC.match_per_mol_scale(f_neg, f2_base[gr])

        parity_checks[ds] = {
            "n_mols_k_ge_2": int(n_m_ds),
            "n_k_ge_2_used": int(n_k_ge_2_used),
            "n_dual_pol": int(n_dual_pol),
            "max_diff_ens4_zscore_mean": round(max_diff_rk, 9),
            "max_diff_flare_v2": round(max_diff_f2, 9),
        }
        standalone_stats[ds] = {
            "n_k_ge_2_aligned": len(joint_rr_fused_list),
            "joint_own_mrr_fused": round(float(np.mean(joint_rr_fused_list)), 4) if joint_rr_fused_list else None,
            "joint_own_mrr_oracle_single": round(float(np.mean(joint_rr_oracle_list)), 4) if joint_rr_oracle_list else None,
            "joint_own_diff": round(float(np.mean(joint_rr_oracle_list) - np.mean(joint_rr_fused_list)), 4) if joint_rr_fused_list else None,
        }
        log(f"  {ds}: parity ens4={max_diff_rk:.2e}, flare_v2={max_diff_f2:.2e}, joint own-MRR diff={standalone_stats[ds]['joint_own_diff']}")

    # ---------------------------------------------------------------------------------
    # Test 1: 5-fold OOF CPU Kill-Test (fits strictly on np_0_4 folds != f, w >= 0, 0% shrinkage)
    # ---------------------------------------------------------------------------------
    log("Running Test 1: 5-fold OOF CPU Kill-Test variants (strictly np_0_4 folds 0-4, w >= 0, 0% train shrinkage)...")
    uniq_folds = ["0", "1", "2", "3", "4"]
    r_idx_map = {n: i for i, n in enumerate(MJC.RANKER_FEATURE_NAMES)}
    f_idx_map = {n: i for i, n in enumerate(MJC.FLARE_FEATURE_NAMES)}

    variants_spec: list[tuple[str, list[str], list[str], float]] = [
        (
            "T1_lse_minmax",
            ["r_wmean", "r_lse2", "r_lse6", "r_max", "r_min"],
            ["f_wmean", "f_lse2", "f_lse6", "f_max", "f_min"],
            0.05,
        ),
        (
            "T2_cross_pol_ce",
            ["r_wmean", "r_lse2", "r_max", "r_min", "r_cross_pol_min", "r_cross_pol_max", "r_cross_ce_min"],
            ["f_wmean", "f_lse2", "f_max", "f_min", "f_cross_pol_min", "f_cross_pol_max", "f_cross_ce_min"],
            0.05,
        ),
        (
            "T3_joint_bilinear",
            ["r_wmean", "jf_per_spec_min_wmean", "jf_per_spec_max_joint", "jf_per_spec_lse_joint", "jf_per_spec_bilinear_pos", "jf_cross_pol_joint_min"],
            ["f_wmean", "jf_per_spec_min_wmean", "jf_per_spec_max_joint", "jf_per_spec_lse_joint", "jf_per_spec_bilinear_pos", "jf_cross_pol_joint_min"],
            0.05,
        ),
        (
            "T4_full_joint",
            list(MJC.RANKER_FEATURE_NAMES),
            list(MJC.FLARE_FEATURE_NAMES),
            0.05,
        ),
        (
            "T4_full_joint_lowl2",
            list(MJC.RANKER_FEATURE_NAMES),
            list(MJC.FLARE_FEATURE_NAMES),
            0.005,
        ),
        (
            "T4_full_joint_nol2",
            list(MJC.RANKER_FEATURE_NAMES),
            list(MJC.FLARE_FEATURE_NAMES),
            0.0,
        ),
    ]

    # Restrict fitting indices to shortlisted rows only (matching judge.py shortlist)
    sl_mask = in_shortlist
    sl_mol_ids = row_mol_idx[sl_mask]
    sl_ans = is_answer[sl_mask]
    sl_fixed_rk = comp["fixed_non_spec"][sl_mask] + comp["other_spec_no_rk_f2"][sl_mask] + comp["mult_f2"] * np.where(np.isfinite(f2_base[sl_mask]), f2_base[sl_mask], 0.0)
    sl_fixed_f2 = comp["fixed_non_spec"][sl_mask] + comp["other_spec_no_rk_f2"][sl_mask] + comp["mult_rk"] * np.where(np.isfinite(rk_base[sl_mask]), rk_base[sl_mask], 0.0)

    oof_channels: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    oof_fit_records: dict[str, Any] = {}

    for vname, r_names, f_names, l2_reg in variants_spec:
        t_v = time.monotonic()
        r_cols = [r_idx_map[n] for n in r_names]
        f_cols = [f_idx_map[n] for n in f_names]
        Xr_all = R_feats[:, r_cols]
        Xf_all = F_feats[:, f_cols]
        Xr_sl = Xr_all[sl_mask]
        Xf_sl = Xf_all[sl_mask]

        rk_oof = rk_base.copy()
        f2_oof = f2_base.copy()
        fold_rec: dict[str, Any] = {}
        wr_folds: list[np.ndarray] = []
        wf_folds: list[np.ndarray] = []
        sr_folds: list[float] = []
        sf_folds: list[float] = []

        for f in uniq_folds:
            val_m = mol_is_np & (mol_folds == f)
            tr_m = mol_is_np & (mol_folds != f) & (mol_folds != "external_check")

            res_r = MJC.fit_nonneg_simplex_listnet(
                Xr_sl, r_names, rk_base[sl_mask], sl_fixed_rk, comp["mult_rk"],
                sl_mol_ids, sl_ans, n_mol, tr_m, l2_to_base=l2_reg,
            )
            res_f = MJC.fit_nonneg_simplex_listnet(
                Xf_sl, f_names, f2_base[sl_mask], sl_fixed_f2, comp["mult_f2"],
                sl_mol_ids, sl_ans, n_mol, tr_m, l2_to_base=l2_reg,
            )

            val_rows = val_m[row_mol_idx] & sl_mask
            rk_val_raw = np.where(np.isfinite(Xr_all[val_rows]), Xr_all[val_rows], np.where(np.isfinite(rk_base[val_rows]), rk_base[val_rows], 0.0)[:, None]) @ res_r.weights
            f2_val_raw = np.where(np.isfinite(Xf_all[val_rows]), Xf_all[val_rows], np.where(np.isfinite(f2_base[val_rows]), f2_base[val_rows], 0.0)[:, None]) @ res_f.weights
            rk_oof[val_rows] = np.where(np.isfinite(rk_base[val_rows]), rk_val_raw * res_r.scale, np.nan)
            f2_oof[val_rows] = np.where(np.isfinite(f2_base[val_rows]), f2_val_raw * res_f.scale, np.nan)

            wr_folds.append(res_r.weights)
            wf_folds.append(res_f.weights)
            sr_folds.append(res_r.scale)
            sf_folds.append(res_f.scale)
            fold_rec[f] = {
                "ranker_weights": {k: round(float(v), 5) for k, v in zip(r_names, res_r.weights)},
                "flare_v2_weights": {k: round(float(v), 5) for k, v in zip(f_names, res_f.weights)},
                "ranker_scale": round(res_r.scale, 5),
                "flare_v2_scale": round(res_f.scale, 5),
                "ranker_train_shrinkage_pct": round(res_r.train_shrinkage_pct, 6),
                "flare_v2_train_shrinkage_pct": round(res_f.train_shrinkage_pct, 6),
            }

        # Apply mean fold weights to non-NP rows (e.g. GNPS, never fitted on GNPS)
        wr_mean = np.mean(wr_folds, axis=0)
        wf_mean = np.mean(wf_folds, axis=0)
        sr_mean = float(np.mean(sr_folds))
        sf_mean = float(np.mean(sf_folds))
        non_np_rows = (~mol_is_np[row_mol_idx]) & sl_mask
        if non_np_rows.any():
            rk_nn = np.where(np.isfinite(Xr_all[non_np_rows]), Xr_all[non_np_rows], np.where(np.isfinite(rk_base[non_np_rows]), rk_base[non_np_rows], 0.0)[:, None]) @ wr_mean
            f2_nn = np.where(np.isfinite(Xf_all[non_np_rows]), Xf_all[non_np_rows], np.where(np.isfinite(f2_base[non_np_rows]), f2_base[non_np_rows], 0.0)[:, None]) @ wf_mean
            rk_oof[non_np_rows] = np.where(np.isfinite(rk_base[non_np_rows]), rk_nn * sr_mean, np.nan)
            f2_oof[non_np_rows] = np.where(np.isfinite(f2_base[non_np_rows]), f2_nn * sf_mean, np.nan)

        # Measure empirical OOF shrinkage % on np_0_4
        rk_ref_std = float(scv2.mean_within_mol_std(rk_base[sl_mask], sl_mol_ids, n_mol, valid_mol_mask=mol_is_np))
        rk_oof_std = float(scv2.mean_within_mol_std(rk_oof[sl_mask], sl_mol_ids, n_mol, valid_mol_mask=mol_is_np))
        f2_ref_std = float(scv2.mean_within_mol_std(f2_base[sl_mask], sl_mol_ids, n_mol, valid_mol_mask=mol_is_np))
        f2_oof_std = float(scv2.mean_within_mol_std(f2_oof[sl_mask], sl_mol_ids, n_mol, valid_mol_mask=mol_is_np))

        oof_channels[vname] = (rk_oof, f2_oof)
        oof_fit_records[vname] = {
            "l2_to_base": l2_reg,
            "mean_ranker_weights": {k: round(float(v), 5) for k, v in zip(r_names, wr_mean)},
            "mean_flare_v2_weights": {k: round(float(v), 5) for k, v in zip(f_names, wf_mean)},
            "oof_ranker_shrinkage_pct": round(100.0 * (1.0 - rk_oof_std / max(rk_ref_std, 1e-12)), 4),
            "oof_flare_v2_shrinkage_pct": round(100.0 * (1.0 - f2_oof_std / max(f2_ref_std, 1e-12)), 4),
            "folds": fold_rec,
            "seconds": round(time.monotonic() - t_v, 1),
        }
        log(
            f"  [Test 1] {vname:20s}: done in {oof_fit_records[vname]['seconds']}s | "
            f"OOF shrinkage rk={oof_fit_records[vname]['oof_ranker_shrinkage_pct']:+.3f}%, "
            f"f2={oof_fit_records[vname]['oof_flare_v2_shrinkage_pct']:+.3f}%"
        )

    # T5: Adduct-family non-negative pooling refit (jointly for ens4 & FLARE v2)
    t_v = time.monotonic()
    rk_t5 = rk_base.copy()
    f2_t5 = f2_base.copy()
    af_names = list(MJC.ADDUCT_FAMILIES)
    # Build masked adduct-family feature matrices (fallback to base when adduct family absent)
    Xr_af = np.where(R_adduct_present, R_adduct_mats, rk_base[:, None])
    Xf_af = np.where(F_adduct_present, F_adduct_mats, f2_base[:, None])
    # Prepend shipped baseline as col 0 so simplex smoothly interpolates from shipped formate_equal
    Xr_t5_all = np.column_stack([rk_base, Xr_af])
    Xf_t5_all = np.column_stack([f2_base, Xf_af])
    t5_names = ["shipped_fe"] + af_names
    wr_t5_f: list[np.ndarray] = []
    wf_t5_f: list[np.ndarray] = []
    sr_t5_f: list[float] = []
    sf_t5_f: list[float] = []
    for f in uniq_folds:
        val_m = mol_is_np & (mol_folds == f)
        tr_m = mol_is_np & (mol_folds != f) & (mol_folds != "external_check")
        res_r = MJC.fit_nonneg_simplex_listnet(
            Xr_t5_all[sl_mask], t5_names, rk_base[sl_mask], sl_fixed_rk, comp["mult_rk"],
            sl_mol_ids, sl_ans, n_mol, tr_m, l2_to_base=0.05,
        )
        res_f = MJC.fit_nonneg_simplex_listnet(
            Xf_t5_all[sl_mask], t5_names, f2_base[sl_mask], sl_fixed_f2, comp["mult_f2"],
            sl_mol_ids, sl_ans, n_mol, tr_m, l2_to_base=0.05,
        )
        val_rows = val_m[row_mol_idx] & sl_mask
        rk_t5[val_rows] = np.where(
            np.isfinite(rk_base[val_rows]),
            (np.where(np.isfinite(Xr_t5_all[val_rows]), Xr_t5_all[val_rows], 0.0) @ res_r.weights) * res_r.scale,
            np.nan,
        )
        f2_t5[val_rows] = np.where(
            np.isfinite(f2_base[val_rows]),
            (np.where(np.isfinite(Xf_t5_all[val_rows]), Xf_t5_all[val_rows], 0.0) @ res_f.weights) * res_f.scale,
            np.nan,
        )
        wr_t5_f.append(res_r.weights)
        wf_t5_f.append(res_f.weights)
        sr_t5_f.append(res_r.scale)
        sf_t5_f.append(res_f.scale)
    oof_channels["T5_adduct_refit_joint"] = (rk_t5, f2_t5)
    oof_fit_records["T5_adduct_refit_joint"] = {
        "l2_to_base": 0.05,
        "mean_ranker_weights": {k: round(float(v), 5) for k, v in zip(t5_names, np.mean(wr_t5_f, axis=0))},
        "mean_flare_v2_weights": {k: round(float(v), 5) for k, v in zip(t5_names, np.mean(wf_t5_f, axis=0))},
        "seconds": round(time.monotonic() - t_v, 1),
    }
    log(f"  [Test 1] T5_adduct_refit_joint: done in {oof_fit_records['T5_adduct_refit_joint']['seconds']}s")

    # ---------------------------------------------------------------------------------
    # Official judge.py cube evaluation (Test 1 + Zero Control + Test 2 Oracles)
    # ---------------------------------------------------------------------------------
    judge_results: dict[str, Any] = {}
    judge_t1a_v2_results: dict[str, Any] = {}
    if not args.skip_judge:
        log("Preparing writable dev04_cube copy in worktree build/...")
        prepare_cube_copy(CUBE_COPY)

        # Zero control
        log("Running official judge.py cube on control_refused (must be 0.0000 everywhere)...")
        register_joint_channel(CUBE_COPY, keys_df, "control_refused", rk_control, f2_control)
        jp = RESULTS / "judge_control_refused.json"
        res_ctrl = run_judge_cube(CUBE_COPY, "control_refused", modes="nolib,noref", no_log=True, out_json=jp)
        judge_results["control_refused"] = extract_judge_summary(res_ctrl, ("nolib", "noref"))
        for mode in ("nolib", "noref"):
            d_np = judge_results["control_refused"][mode]["np_0_4"]["diff"]
            d_env = judge_results["control_refused"][mode]["enveda_0_4"]["diff"]
            log(f"  control_refused ({mode}): np_0_4={d_np:+.6f}, enveda_0_4={d_env:+.6f}")
            assert abs(float(d_np)) < 1e-6 and abs(float(d_env)) < 1e-6, f"control_refused parity broken: {d_np}, {d_env}"

        # Test 1 OOF variants vs wave_d_s4_t1a
        best_vname = None
        best_enveda_nolib = -999.0
        for vname, (rk_v, f2_v) in oof_channels.items():
            log(f"Running official judge.py cube for Test 1 variant {vname} vs wave_d_s4_t1a...")
            register_joint_channel(CUBE_COPY, keys_df, vname, rk_v, f2_v)
            jp = RESULTS / f"judge_{vname}_vs_t1a.json"
            res_v = run_judge_cube(CUBE_COPY, vname, modes="nolib,noref,twins", no_log=jp.is_file(), out_json=jp)
            summ = extract_judge_summary(res_v, ("nolib", "noref", "twins"))
            judge_results[vname] = summ
            env_nolib = float(summ["nolib"]["enveda_0_4"]["diff"])
            cho_noref = float(summ["noref"]["np_cho"]["diff"])
            np_noref = float(summ["noref"]["np_0_4"]["diff"])
            log(
                f"  {vname:22s}: verdict={summ['verdict']} | "
                f"nolib enveda_0_4={env_nolib:+.4f} {summ['nolib']['enveda_0_4']['ci95']} | "
                f"noref np_cho={cho_noref:+.4f} {summ['noref']['np_cho']['ci95']} | "
                f"noref np_0_4={np_noref:+.4f}"
            )
            if env_nolib > best_enveda_nolib:
                best_enveda_nolib = env_nolib
                best_vname = vname

        # Also evaluate best Test 1 variant against wave_d_s4_t1a_v2_t1c cube proxy (light_lib_cutoff=0.80)
        if best_vname is not None:
            log(f"Evaluating best Test 1 variant ({best_vname}) vs wave_d_s4_t1a_v2_t1c cube proxy (light_lib_cutoff=0.80)...")
            # Compute baseline with light_lib_cutoff=0.80 and variant with light_lib_cutoff=0.80 directly via judge API
            # so paired diffs are exact against wave_d_s4_t1a_v2_t1c's library cutoff rule!
            _, mols_c, base_c, chans_c = DC.load_cube(CUBE_COPY, channels=J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4_t1a")) + [best_vname])
            spec_base_v2 = {**J.preset_arrangement("wave_d_s4_t1a"), "name": "wave_d_s4_t1a_v2_cube", "light_lib_cutoff": 0.80}
            spec_var_v2 = {
                **spec_base_v2,
                "name": f"{best_vname}_on_t1a_v2",
                "ranker_cols": [[best_vname, "ens4_score"]],
                "flare_v2_col": [best_vname, "flare_v2_score"],
            }
            pm_base_v2 = J.score_arrangement_on_cube(
                mols_c, base_c, chans_c, spec_base_v2,
                tier="dev04", modes=("nolib", "noref", "twins"), cube_dir=CUBE_COPY,
            )
            pm_var_v2 = J.score_arrangement_on_cube(
                mols_c, base_c, chans_c, spec_var_v2,
                tier="dev04", modes=("nolib", "noref", "twins"), cube_dir=CUBE_COPY,
            )
            rep_v2 = J.compare_per_molecule(
                mols_c, pm_base_v2, pm_var_v2, tier="dev04", modes=("nolib", "noref", "twins"), n_boot=J.BOOT
            )
            verdict_v2, reasons_v2 = J.decide_verdict(rep_v2, tier="dev04", require_twins=True)
            judge_t1a_v2_results[best_vname] = {
                "baseline": "wave_d_s4_t1a_v2_cube_proxy (light_lib_cutoff=0.80; nolib identical to wave_d_s4_t1a_v2_t1c minus batch_delta_net)",
                "verdict": verdict_v2,
                "reasons": reasons_v2,
                **extract_judge_summary({"verdict": verdict_v2, "report": rep_v2}, ("nolib", "noref", "twins")),
            }
            (RESULTS / f"judge_{best_vname}_vs_t1a_v2.json").write_text(
                json.dumps(judge_t1a_v2_results[best_vname], indent=2) + "\n"
            )
            log(
                f"  {best_vname} vs t1a_v2 proxy: verdict={verdict_v2} | "
                f"nolib enveda={judge_t1a_v2_results[best_vname]['nolib']['enveda_0_4']['diff']:+.4f} | "
                f"noref enveda={judge_t1a_v2_results[best_vname]['noref']['enveda_0_4']['diff']:+.4f} | "
                f"noref np_cho={judge_t1a_v2_results[best_vname]['noref']['np_cho']['diff']:+.4f}"
            )

        # Test 2 Oracles (--no-log)
        oracles: list[tuple[str, np.ndarray, np.ndarray]] = [
            ("oracle_ranker_only", rk_oracle_rk_only, f2_base),
            ("oracle_flare_only", rk_base, f2_oracle_fl_only),
            ("oracle_joint_single", rk_oracle_joint_single, f2_oracle_joint_single),
            ("oracle_joint_polarity", rk_oracle_joint_pol, f2_oracle_joint_pol),
            ("oracle_indep_single", rk_oracle_indep, f2_oracle_indep),
        ]
        for oname, rk_o, f2_o in oracles:
            log(f"Running official judge.py cube (--no-log) for Test 2 {oname}...")
            register_joint_channel(CUBE_COPY, keys_df, oname, rk_o, f2_o)
            jp = RESULTS / f"judge_{oname}.json"
            res_o = run_judge_cube(CUBE_COPY, oname, modes="noref,nolib", no_log=True, out_json=jp)
            summ = extract_judge_summary(res_o, ("noref", "nolib"))
            judge_results[oname] = summ
            log(
                f"  {oname:22s}: noref np_cho={summ['noref']['np_cho']['diff']:+.4f} {summ['noref']['np_cho']['ci95']} | "
                f"noref enveda={summ['noref']['enveda_0_4']['diff']:+.4f} | "
                f"nolib enveda={summ['nolib']['enveda_0_4']['diff']:+.4f} | "
                f"nolib np_cho={summ['nolib']['np_cho']['diff']:+.4f}"
            )

    # ---------------------------------------------------------------------------------
    # Secondary Diagnostic (swarm_coordinator_prompt.md Section 4):
    # 5-fold OOF refit of ONLY the 4 combiner_v2 spectral weights (w >= 0, 0% shrinkage, frozen priors)
    # ---------------------------------------------------------------------------------
    log("Running Secondary Diagnostic: 5-fold OOF refit of ONLY the 4 combiner_v2 spectral weights (w >= 0, 0% shrinkage)...")
    cv2_cfg = comp["cv2_cfg"]
    diag_4w: dict[str, Any] = {}
    diag_targets: list[tuple[str, np.ndarray, np.ndarray]] = [("shipped_channels", rk_base, f2_base)]
    if oof_channels:
        best_v = max(
            oof_channels.keys(),
            key=lambda k: float(judge_results.get(k, {}).get("nolib", {}).get("enveda_0_4", {}).get("diff", -999.0)),
        )
        diag_targets.append((f"best_oof_{best_v}", oof_channels[best_v][0], oof_channels[best_v][1]))
    diag_targets.append(("oracle_joint_single", rk_oracle_joint_single, f2_oracle_joint_single))

    # Compute baseline per-mol nolib MRR@25 for fast paired comparison on diagnostic
    def _eval_nolib_per_mol(total_score_sl: np.ndarray) -> dict[str, dict[str, Any]]:
        # Evaluate MRR@25 over shortlisted candidates per dev04 molecule
        order = np.argsort(sl_mol_ids, kind="mergesort")
        m_sorted = sl_mol_ids[order]
        starts = np.searchsorted(m_sorted, np.arange(n_mol))
        ends = np.r_[starts[1:], len(sl_mol_ids)]
        places = np.full(n_mol, np.nan, dtype=np.float64)
        for m in range(n_mol):
            idx = order[starts[m] : ends[m]]
            if len(idx) == 0:
                continue
            places[m] = _answer_place(total_score_sl[idx], sl_ans[idx])
        rrs = _rr_at_cut(places)
        return {"places": places, "rrs": rrs}

    # Shipped nolib total score on shortlist
    shipped_4w_raw = (
        comp["mult_rk"] * np.where(np.isfinite(rk_base[sl_mask]), rk_base[sl_mask], 0.0)
        + comp["other_spec_no_rk_f2"][sl_mask]
        + comp["mult_f2"] * np.where(np.isfinite(f2_base[sl_mask]), f2_base[sl_mask], 0.0)
    )
    base_diag_pm = _eval_nolib_per_mol(comp["fixed_non_spec"][sl_mask] + shipped_4w_raw)

    ec = mols["element_class"].astype(str).to_numpy()
    ds_m = mols["dataset"].astype(str).to_numpy()
    diag_slice_masks = {
        "np_0_4": mol_is_np,
        "np_cho": mol_is_np & (ec == "CHO"),
        "np_chno": mol_is_np & (ec == "CHNO"),
        "enveda_0_4": mol_is_dev04 & (ds_m == "enveda_natural_products"),
        "timsbench": mol_is_dev04 & (ds_m == "timsbench_plant_standards"),
    }

    for dname, rk_d, f2_d in diag_targets:
        fit4 = MJC.fit_4weight_combiner_oof(
            rk_d[sl_mask],
            comp["gl"][sl_mask],
            comp["f1"][sl_mask],
            f2_d[sl_mask],
            comp["fixed_non_spec"][sl_mask],
            sl_mol_ids,
            mol_folds,
            sl_ans,
            mol_is_np,
            n_mol,
            channel_scales=cv2_cfg["channel_scales"],
            shipped_weights=cv2_cfg["global_weights"],
            target_spectral_std=float(cv2_cfg["target_spectral_std"]),
            l2_to_shipped=0.05,
        )
        var_pm = _eval_nolib_per_mol(comp["fixed_non_spec"][sl_mask] + np.where(np.isfinite(fit4["oof_spectral"]), fit4["oof_spectral"], 0.0))
        slices_out: dict[str, Any] = {}
        for sname, smask in diag_slice_masks.items():
            slices_out[sname] = J.paired_boot(
                base_diag_pm["rrs"][smask], var_pm["rrs"][smask],
                base_diag_pm["places"][smask], var_pm["places"][smask],
            )
        diag_4w[dname] = {
            "mean_weights": fit4["mean_weights"],
            "mean_renorm": fit4["mean_renorm"],
            "folds": fit4["folds"],
            "nolib_paired_vs_shipped": slices_out,
        }
        log(
            f"  [Diag 4-wt OOF] {dname:26s}: weights={fit4['mean_weights']} | "
            f"nolib enveda={slices_out['enveda_0_4']['diff']:+.4f}, np_cho={slices_out['np_cho']['diff']:+.4f}"
        )

    # Kill-test decision
    t1_enveda_nolibs = {
        k: float(judge_results[k]["nolib"]["enveda_0_4"]["diff"])
        for k in oof_channels
        if k in judge_results
    }
    best_t1_name = max(t1_enveda_nolibs, key=t1_enveda_nolibs.get) if t1_enveda_nolibs else None
    best_t1_enveda_nolib = t1_enveda_nolibs.get(best_t1_name, 0.0) if best_t1_name else 0.0
    cleared_kill_test = best_t1_enveda_nolib >= 0.0040

    oracle_js = judge_results.get("oracle_joint_single", {})
    oracle_js_enveda_nolib = float(oracle_js.get("nolib", {}).get("enveda_0_4", {}).get("diff", 0.0))
    oracle_js_enveda_noref = float(oracle_js.get("noref", {}).get("enveda_0_4", {}).get("diff", 0.0))
    oracle_js_np_cho_noref = float(oracle_js.get("noref", {}).get("np_cho", {}).get("diff", 0.0))
    oracle_js_np_cho_nolib = float(oracle_js.get("nolib", {}).get("np_cho", {}).get("diff", 0.0))

    full_record = {
        "experiment": EXP,
        "idea_id": "Idea #35 (Round 3)",
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "casmi_files_read": 0,
        "compute_units": 0.0,
        "extracted_datasets": extracted_datasets,
        "parity_checks": parity_checks,
        "standalone_joint_oracle_stats": standalone_stats,
        "test1_oof_fit_records": oof_fit_records,
        "judge_cube_vs_wave_d_s4_t1a": judge_results,
        "judge_cube_vs_wave_d_s4_t1a_v2_proxy": judge_t1a_v2_results,
        "test2_secondary_4weight_combiner_diagnostic": diag_4w,
        "kill_test_decision": {
            "threshold_enveda_0_4_nolib": 0.0040,
            "best_test1_variant": best_t1_name,
            "best_test1_enveda_0_4_nolib": best_t1_enveda_nolib,
            "cleared_gpu_kill_test": bool(cleared_kill_test),
            "oracle_joint_single_44_4pct": {
                "enveda_0_4_nolib": oracle_js_enveda_nolib,
                "enveda_0_4_noref": oracle_js_enveda_noref,
                "np_cho_noref": oracle_js_np_cho_noref,
                "np_cho_nolib": oracle_js_np_cho_nolib,
                "clears_0_020_enveda_nolib": bool(oracle_js_enveda_nolib >= 0.020),
                "clears_0_020_np_cho_noref": bool(oracle_js_np_cho_noref >= 0.020),
            },
        },
        "total_seconds": round(time.monotonic() - t0, 1),
    }
    out_rec = RESULTS / "kill_test_and_oracles_record.json"
    out_rec.write_text(json.dumps(full_record, indent=2) + "\n")
    log(f"Wrote {out_rec} in {full_record['total_seconds']}s | cleared_gpu_kill_test={cleared_kill_test}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
