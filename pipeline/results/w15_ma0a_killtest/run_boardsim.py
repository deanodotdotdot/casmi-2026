"""MA-0A boardsim_ac `dev_2_3` readings (0 CU; 0 sealed_1_3 rows scored; 0 CASMI).

Board context: `BAD.build_timstof_np_expanded_manifest()` followed immediately by
`BAD.filter_manifest_by_split(..., split="dev_2_3")` (the sanctioned boardsim_ac v2 pattern), 20 x 400 boards.

Stack per variant (identical code path for every variant, only the W13-C1 score cache or the A1 route changes):
  Stages 1-4 of boardsim_ac with T07-schema W13-C1 scores attached, T08 conditional blend
  (`mol_top1_pubchem`, `w_base=0.02`, `w_pub=0.35`, `h1_frac=0.25`, `stdR == 1.0`), T27 extlib gap-fill, Track 1C;
  Stage 5 Reach with the shipped tiered specialist + parent-shift specialist (`T33E._eval_stage5_boards`).
  T15 v3 / T35 allocator are not refit here (their OOF fit needs the dev04 Reach universe loader); every variant
  shares the identical Reach code path, so the paired difference isolates the in-database W13-C1 change.

Reads: `board_guard.install` pushes predicates into every read of the board context (cube: folds 0..4; W13-C1
scores, Reach scores and pools, spectra: the dev_2_3 manifest molecules) and installs the process-wide `read_guard`
(the cube's fold 0..4 molecule ids pushed into every pyarrow / pandas parquet read keyed by `molecule_id` or `case_id`,
including file-handle sources). The measured trace is saved under `read_guard`.
Per-observation results of every run are saved to `build/w15_ma0a_killtest/board_obs/<tag>.json` for
`board_oracle.py`.

A1 route: molecules whose shortlist has no finite GLACIER v2 score are scored with one uniform weight `w_ng`
(`subformula_ranker_conditional_mode=None`); every other molecule keeps the T08 spec. The weights read here are only
those the dev04 nested out-of-fold selection chose (`cube_readings.json`); the board is not searched.

Reports all three `BAC.BOARD_WEIGHT_PRESETS` (`default`, `m6_joint`, `m6_sub1_calibrated`), per stratum C1..C3B,
in-DB place-1 harm (`H_top1`), with a 10,000-resample congener-cluster paired bootstrap.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.isomer_rank import local_isomer_reranker as LIR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.results.w14_t33_fast_bundle import eval_t33_dev_selection as T33E  # noqa: E402
from pipeline.results.w15_ma0a_killtest import board_guard  # noqa: E402

RES = Path(__file__).resolve().parent
VAR = OUT / "w15_ma0a_killtest" / "variants"
T07_PQ = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
EXTLIB_PQ = INPUTS / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet"
OBS_DIR = OUT / "w15_ma0a_killtest" / "board_obs"


def _log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def paired_board_stats(cand: Sequence[Mapping[str, Any]], base: Sequence[Mapping[str, Any]], *, n_boot: int = 10_000,
                       seed: int = 20261206) -> dict[str, Any]:
    assert len(cand) == len(base)
    for c, b in zip(cand, base):
        assert c["mol_key"] == b["mol_key"] and c["board_id"] == b["board_id"]
    strata = list(BAC.STRATA)
    cl = np.array([str(o["cluster_id"]) for o in cand])
    st = np.array([str(o["stratum"]) for o in cand])
    mc = np.array([float(o["mrr"]) for o in cand])
    mb = np.array([float(o["mrr"]) for o in base])
    uniq, inv = np.unique(cl, return_inverse=True)
    n_c, n_s = len(uniq), len(strata)
    d_sum = np.zeros((n_c, n_s))
    cnt = np.zeros((n_c, n_s))
    for si, s in enumerate(strata):
        m = st == s
        np.add.at(d_sum[:, si], inv[m], (mc - mb)[m])
        np.add.at(cnt[:, si], inv[m], 1.0)
    tot = np.maximum(cnt.sum(0), 1.0)
    d_pt = d_sum.sum(0) / tot
    c_pt = np.array([mc[st == s].mean() if (st == s).any() else 0.0 for s in strata])
    b_pt = np.array([mb[st == s].mean() if (st == s).any() else 0.0 for s in strata])
    rng = np.random.default_rng(seed)
    bd = np.zeros((n_boot, n_s))
    for i in range(0, n_boot, 500):
        idx = rng.integers(0, n_c, size=(min(500, n_boot - i), n_c))
        bd[i : i + len(idx)] = d_sum[idx].sum(1) / np.maximum(cnt[idx].sum(1), 1.0)
    presets = {}
    for pname, wmap in BAC.BOARD_WEIGHT_PRESETS.items():
        w = np.array([float(wmap[s]) for s in strata])
        lo, hi = np.quantile(bd @ w, [0.025, 0.975])
        presets[pname] = {"base": float(b_pt @ w), "cand": float(c_pt @ w), "delta": float(d_pt @ w), "ci95": [float(lo), float(hi)]}
    per = {}
    for si, s in enumerate(strata):
        lo, hi = np.quantile(bd[:, si], [0.025, 0.975])
        per[s] = {"base": float(b_pt[si]), "cand": float(c_pt[si]), "delta": float(d_pt[si]), "ci95": [float(lo), float(hi)]}
    in_db = set(BAC.IN_DB_STRATA)
    # In-DB place-1 harm vs the paired baseline: answer at place 1 in the baseline, not in the candidate
    lost = sum(1 for c, b in zip(cand, base) if c["stratum"] in in_db and b["top1_final_hit"] and not c["top1_final_hit"])
    gained = sum(1 for c, b in zip(cand, base) if c["stratum"] in in_db and c["top1_final_hit"] and not b["top1_final_hit"])
    n_in = sum(1 for c in cand if c["stratum"] in in_db)
    return {
        "n_obs": len(cand), "n_clusters": int(n_c), "expected_board_mrr": presets, "per_stratum": per,
        "H_top1_indb": {"lost_place1": int(lost), "gained_place1": int(gained), "n_indb_obs": int(n_in),
                        "net_rate": float((gained - lost) / max(n_in, 1))},
        "n_changed_obs": int(np.sum(mc != mb)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="T07,a_flat,b_formate_equal,c_rel_h1,c_rel_both,d_oracle,d_oracle_single,d_maxv,v3,v6,v9",
                    help="comma list; 'views' expands to every view_NN cache")
    ap.add_argument("--a1-weights", default="from-cube",
                    help="'from-cube': only the distinct weights the dev04 nested-OOF selection chose (cube_readings.json); no new search")
    ap.add_argument("--out", default=str(RES / "boardsim_dev_2_3.json"))
    args = ap.parse_args()
    t0 = time.monotonic()

    # Sanctioned pattern (board post #14): build the manifest, filter to dev_2_3 at once; sealed_1_3 rows are never
    # scored, printed or inspected. Then guard every read the board context makes (predicates inside the reads).
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_dev = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    del manifest_full
    guard_info = board_guard.install(manifest_dev)
    board_mids = sorted(set(manifest_dev["molecule_id"].astype(str)))
    ctx = BAC.BoardSimContext(manifest_dev, log=_log)
    assert ctx.casmi_files_read == 0
    boards = BAC.sample_virtual_boards(ctx.manifest_df, n_boards=BAC.DEFAULT_N_BOARDS, board_size=BAC.DEFAULT_BOARD_SIZE)
    ext_ref = Reference.from_parquet(EXTLIB_PQ)
    extlib = T33E._compute_extlib_map_for_molecules(ext_ref, ctx.mol_cands, cutoff=0.82, min_matched=4)
    shipped_sp, _, _ = LIR.load_production_specialist(T33E.SHIPPED_SP_DIR)
    shift_sp, _, _ = LIR.load_production_specialist(T33E.SHIFT_SP_DIR)
    shipped_pol = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12, min_sp_minus_maxk=-3.0, sp_slot_margin=1.0,
        regio_slot_margin=2.5, tier3_prob=0.70, tier2_prob=0.90, tier2_margin=1.5, tier1_prob=0.96, tier1_margin=2.5,
        tier1_require_multi_parent=True, tail_kmax=5, tail_prob_threshold=0.04, tail_min_place=8, tail_slot_margin=0.0,
    )
    spec = replace(
        BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1"),
        name="w14_full_indb_t07_t08_t27", subformula_ranker_weight=0.02, subformula_ranker_h1_frac=0.25,
        subformula_ranker_conditional_mode="mol_top1_pubchem", subformula_ranker_conditional_weight=0.35,
    )
    shared_bdn: dict[str, Any] = {}
    orig_prepare = BAC._prepare_molecule_stage1_stage2

    no_glacier: set[tuple[str, str]] = set()
    for pair, cdf in ctx.mol_cands.items():
        if cdf.empty:
            continue
        sl = cdf["in_shortlist"].to_numpy(bool)
        if not np.isfinite(cdf["glacier_v2"].to_numpy(np.float64)[sl]).any():
            no_glacier.add(pair)
    n_ng_obs = sum(1 for b in boards for d, m in zip(b["dataset"], b["molecule_id"]) if (str(d), str(m)) in no_glacier)

    def load_map(path: Path) -> dict[tuple[str, str, str], tuple[float, float]]:
        df = pq.read_table(path, columns=["dataset", "molecule_id", "key", "h2", "h1_bce"],
                           filters=[("molecule_id", "in", board_mids)]).to_pandas()
        board_guard.READS.append({"via": "run_boardsim.load_map", "path": str(path), "guarded": True, "rows": int(len(df))})
        return {(d, m, k): (float(a), float(b)) for d, m, k, a, b in zip(
            df["dataset"].astype(str), df["molecule_id"].astype(str), df["key"].astype(str),
            df["h2"].to_numpy(np.float64), df["h1_bce"].to_numpy(np.float64))}

    def run(scores: Path, w_ng: float | None, tag: str) -> list[dict[str, Any]]:
        T33E._attach_w13c1_to_ctx(ctx, load_map(scores))
        if w_ng is not None:
            ng_spec = replace(spec, subformula_ranker_weight=float(w_ng), subformula_ranker_conditional_mode=None,
                              subformula_ranker_conditional_weight=None)

            def routed(c, ds, mid, stratum, sp, **kw):
                return orig_prepare(c, ds, mid, stratum, ng_spec if (str(ds), str(mid)) in no_glacier else sp, **kw)

            BAC._prepare_molecule_stage1_stage2 = routed
        try:
            pre = T33E._precompute_boardsim_with_t27(ctx, boards, spec, extlib_map=extlib, precomputed_bdn=shared_bdn)
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prepare
        obs = T33E._eval_stage5_boards(pre, shipped_sp=shipped_sp, shift_sp=shift_sp, shipped_pol=shipped_pol)
        OBS_DIR.mkdir(parents=True, exist_ok=True)
        (OBS_DIR / f"{tag}.json").write_text(json.dumps(obs), encoding="utf-8")
        return obs

    out: dict[str, Any] = {
        "schema": "w15_ma0a_boardsim/v1", "split": "dev_2_3", "sealed_1_3_rows_scored": 0,
        "casmi_files_read": 0, "sealed_1_3_read": False, "external_check_read": False,
        "n_boards": BAC.DEFAULT_N_BOARDS, "board_size": BAC.DEFAULT_BOARD_SIZE,
        "n_no_glacier_molecules": len(no_glacier), "n_no_glacier_board_obs": int(n_ng_obs),
        "stack": spec.name, "variants": {}, "a1_route": {},
    }
    obs_base = run(T07_PQ, None, "T07")
    out["baseline_expected_board_mrr"] = {p: float(sum(BAC.BOARD_WEIGHT_PRESETS[p][s] * np.mean([o["mrr"] for o in obs_base if o["stratum"] == s]) for s in BAC.STRATA)) for p in BAC.BOARD_WEIGHT_PRESETS}
    _log(f"baseline expected board MRR {out['baseline_expected_board_mrr']}")
    names = []
    for v in [v.strip() for v in args.variants.split(",") if v.strip()]:
        names += sorted(p.stem for p in VAR.glob("view_*.parquet")) if v == "views" else [v]
    for name in names:
        if name == "T07":
            continue
        obs = run(VAR / f"{name}.parquet", None, name)
        out["variants"][name] = paired_board_stats(obs, obs_base)
        e = out["variants"][name]["expected_board_mrr"]["m6_sub1_calibrated"]
        _log(f"{name:16s} m6_sub1 {e['delta']:+.6f} {e['ci95']} changed_obs={out['variants'][name]['n_changed_obs']}")
    if args.a1_weights == "from-cube":
        chosen = json.loads((RES / "cube_readings.json").read_text(encoding="utf-8"))["A1"]["chosen_w_by_outer_fold"]
        a1_ws = sorted({float(w) for w in chosen.values() if w is not None})
        out["a1_weights_source"] = {"cube_chosen_w_by_outer_fold": chosen}
    else:
        a1_ws = [float(x) for x in args.a1_weights.split(",") if x.strip()]
    for w in a1_ws:
        obs = run(T07_PQ, w, f"A1_w{w:.2f}")
        out["a1_route"][repr(w)] = paired_board_stats(obs, obs_base)
        e = out["a1_route"][repr(w)]["expected_board_mrr"]["m6_sub1_calibrated"]
        _log(f"A1 w_ng={w:.2f} m6_sub1 {e['delta']:+.6f} {e['ci95']}")
    rs = board_guard.read_guard.summary()  # process-wide trace: every pyarrow / pandas parquet read of this process
    out["read_guard"] = {**guard_info, "board_module_reads": board_guard.READS,
                         "process_reads": [list(p) for p in rs["paths"]], "n_process_reads": rs["n_reads"],
                         "n_cube_fold_0_4_molecules_allowed": rs["n_allowed_molecules"],
                         "all_molecule_reads_guarded": rs["all_molecule_reads_guarded"] and all(
                             r["guarded"] for r in board_guard.READS if r.get("has_molecule_id", True))}
    out["wall_seconds"] = round(time.monotonic() - t0, 1)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    _log(f"done {out['wall_seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
