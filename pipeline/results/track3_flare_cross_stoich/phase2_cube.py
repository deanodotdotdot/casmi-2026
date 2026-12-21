"""Phase 2, steps 2 to 4: the cube copy with the `fcs` channel, the identity check, the judged reads, the stereo split
and the standalone tables (0 CU, CPU). The mechanics were fixed in README.md ("How the judged read is made") before
this script first read the cube.

1. `build-cube`: copy the main checkout's `build/dev04_cube/` into this worktree's `build/` (a real copy, no link),
   align the Colab run's dev04 scores (`dev04_fcs_scores.parquet`, `dev04_fcs_scores_head_nostereo.parquet`) to the
   cube's 396,292 rows, register them as the channel `fcs`, and verify the copy (`dev04_cube.verify_cube`).
2. `analyse`, after the judge's command-line reads (README gives the commands):
   - the identity read and the two drop-in reads again in process (`judge.score_arrangement_on_cube`), checked
     against the judge's own records;
   - the stereo split: each molecule's best wrong candidate in the baseline's `noref` ranking, its stereo marks, and
     the paired difference of the primary read on `np_cho` without stereo marks;
   - the standalone MRR@25 tables of FLARE v1, FLARE v2, the head's score and the stereo-free score, each channel
     alone, `fold != external_check`;
   - the correlation of the head's correction with the GLACIER v2 channel.
   Writes `phase2_cube.json` beside this script.

  nice -n 10 .venv/bin/python -I pipeline/results/track3_flare_cross_stoich/phase2_cube.py build-cube
  nice -n 10 .venv/bin/python -I pipeline/results/track3_flare_cross_stoich/phase2_cube.py analyse
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = OUT / "track3_flare_cross_stoich"
RUN = EXP / "colab_run"
CUBE = EXP / "dev04_cube_fcs"
SRC_CUBE = INPUTS / "dev04_cube"
SLICES = ("np_cho", "np_chno", "np_0_4", "enveda_0_4", "timsbench", "dev_pubchem_only")
STEREO_CHARS = ("@", "/", "\\")


def build_cube(args: argparse.Namespace) -> dict[str, Any]:
    if CUBE.exists():
        raise FileExistsError(f"{CUBE} exists: remove it first (it is this script's own output)")
    if SRC_CUBE.resolve() == CUBE.resolve():
        raise RuntimeError("source and copy are the same directory")
    shutil.copytree(SRC_CUBE, CUBE, symlinks=False)
    for p in [CUBE, *CUBE.rglob("*")]:  # the main checkout's cube is read-only; this copy is this worktree's own
        p.chmod(p.stat().st_mode | 0o200)
    keys = pd.read_parquet(CUBE / "base_candidates.parquet", columns=list(DC.KEY_COLS))
    main = pd.read_parquet(RUN / "dev04_fcs_scores.parquet")
    nost = pd.read_parquet(RUN / "dev04_fcs_scores_head_nostereo.parquet")
    k4 = list(DC.KEY_COLS)
    for d in (main, nost):
        if d.duplicated(k4).any():
            raise ValueError("duplicate keys in a score table")
    nost = nost[k4 + ["fcs_score", "fcs_delta", "fcs_anchor"]].rename(
        columns={"fcs_score": "fcs_score_nostereo", "fcs_delta": "fcs_delta_nostereo", "fcs_anchor": "fcs_anchor_nostereo"})
    ch = keys.merge(main[k4 + ["fcs_score", "fcs_delta", "fcs_anchor"]], on=k4, how="left", validate="one_to_one")
    ch = ch.merge(nost, on=k4, how="left", validate="one_to_one")
    if len(ch) != len(keys) or not (ch[k4].to_numpy() == keys[k4].to_numpy()).all():
        raise RuntimeError("the channel is not aligned to the cube's rows")
    if not np.array_equal(ch["fcs_anchor"].fillna(-9).to_numpy(), ch["fcs_anchor_nostereo"].fillna(-9).to_numpy()):
        raise RuntimeError("the stereo-free scoring changed the anchor")
    ch = ch.drop(columns=["fcs_anchor_nostereo"])
    out_p = EXP / "fcs_channel.parquet"
    ch.to_parquet(out_p, index=False)
    info = DC.register_channel(CUBE, "fcs", out_p, source=f"{RUN / 'dev04_fcs_scores.parquet'} + head_nostereo")
    ver = DC.verify_cube(CUBE)
    # the shortlisted rows: every row where the cube has FLARE v2 must have the head's score
    f = pd.read_parquet(CUBE / "channels" / "flare_v1_v2.parquet", columns=["flare_v2_score_fe"])
    has_f2 = np.isfinite(f["flare_v2_score_fe"].to_numpy(np.float64))
    has_fcs = np.isfinite(ch["fcs_score"].to_numpy(np.float64))
    res = {"cube": str(CUBE), "channel": info, "verify": ver, "rows": int(len(ch)),
           "rows_with_fcs": int(has_fcs.sum()), "rows_with_flare_v2": int(has_f2.sum()),
           "rows_flare_v2_without_fcs": int((has_f2 & ~has_fcs).sum()),
           "rows_fcs_without_flare_v2": int((has_fcs & ~has_f2).sum())}
    if res["rows_flare_v2_without_fcs"]:
        raise RuntimeError(f"{res['rows_flare_v2_without_fcs']} rows have FLARE v2 but no head score")
    (EXP / "phase2_build_cube.json").write_text(json.dumps(res, indent=2, default=str) + "\n")
    print(json.dumps(res, indent=1, default=str))
    return res


def _stereo(s: str | None) -> bool:
    return s is not None and any(c in s for c in STEREO_CHARS)


def analyse(args: argparse.Namespace) -> dict[str, Any]:
    manifest, molecules, base, channels = DC.load_cube(CUBE)
    base_spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=CUBE)
    specs = {
        "baseline_recomputed": base_spec,
        "identity_fcs_anchor": {**base_spec, "flare_v2_col": ["fcs", "fcs_anchor"]},
        "primary_fcs_score": {**base_spec, "flare_v2_col": ["fcs", "fcs_score"]},
        "nostereo_fcs_score": {**base_spec, "flare_v2_col": ["fcs", "fcs_score_nostereo"]},
    }
    pm = {n: J.score_arrangement_on_cube(molecules, base, channels, s, tier="dev04", modes=J.LIB_MODES, cube_dir=CUBE)
          for n, s in specs.items()}
    frozen = pd.read_parquet(CUBE / "baselines" / "wave_d_s4_t1a_per_mol.parquet")
    res: dict[str, Any] = {"cube": str(CUBE), "boot": int(args.boot)}
    # the judge compares with the frozen baseline: the recomputed baseline must equal it
    rep_b = J.compare_per_molecule(molecules, frozen, pm["baseline_recomputed"], n_boot=0)
    res["recomputed_baseline_vs_frozen"] = {m: {sl: rep_b[m][sl]["diff"] for sl in SLICES} for m in J.LIB_MODES}
    reports = {n: J.compare_per_molecule(molecules, frozen, pm[n], n_boot=int(args.boot))
               for n in ("identity_fcs_anchor", "primary_fcs_score", "nostereo_fcs_score")}
    res["reads_in_process"] = {n: {m: {sl: r[m][sl] for sl in (*J.SLICE_ORDER, *J.REPORT_ONLY_SLICES)} for m in r}
                               for n, r in reports.items()}
    res["verdict_in_process"] = {n: J.decide_verdict(r, tier="dev04") for n, r in reports.items()}

    # the stereo split: each molecule's best wrong candidate in the baseline's noref ranking
    _, ranked = J._evaluate_arrangement_on_cube(  # noqa: SLF001
        molecules, base, channels, base_spec, tier="dev04", modes=("noref",), cube_dir=CUBE, collect_ranked=True, keep=100)
    ans = base.loc[base["is_answer"].astype(bool), ["molecule_id", "key"]].astype(str)
    ans_set = set(zip(ans["molecule_id"], ans["key"]))
    best_wrong: dict[str, str | None] = {}
    for (ds, mode), (rdf, _mdf) in ranked.items():
        rdf = rdf.sort_values(["molecule_id", "rank"])
        for mid, g in rdf.groupby(rdf["molecule_id"].astype(str), sort=False):
            wrong = [s for k, s in zip(g["key"].astype(str), g["smiles"].astype(str)) if (mid, k) not in ans_set]
            best_wrong[mid] = wrong[0] if wrong else None
    mids = molecules["molecule_id"].astype(str).tolist()
    masks = J.build_slice_masks(molecules, tier="dev04")
    fz = frozen.set_index(frozen["molecule_id"].astype(str)).reindex(mids)
    pr = pm["primary_fcs_score"].set_index(pm["primary_fcs_score"]["molecule_id"].astype(str)).reindex(mids)
    ns = pm["nostereo_fcs_score"].set_index(pm["nostereo_fcs_score"]["molecule_id"].astype(str)).reindex(mids)
    has_bw = np.array([best_wrong.get(m) is not None for m in mids])
    marks = np.array([_stereo(best_wrong.get(m)) for m in mids])
    ra = np.nan_to_num(fz["rr_noref"].to_numpy(np.float64), nan=0.0)
    pa_ = fz["place_noref"].to_numpy(np.float64)
    split: dict[str, Any] = {}
    for sl in ("np_cho", "enveda_0_4", "np_0_4", "timsbench"):
        for lab, mk_extra in (("best_wrong_without_stereo_marks", has_bw & ~marks),
                              ("best_wrong_with_stereo_marks", has_bw & marks),
                              ("no_wrong_candidate_ranked", ~has_bw)):
            mk = masks[sl] & mk_extra
            split.setdefault(sl, {})[lab] = {
                "primary": J.paired_boot(ra[mk], np.nan_to_num(pr["rr_noref"].to_numpy(np.float64), nan=0.0)[mk],
                                         pa_[mk], pr["place_noref"].to_numpy(np.float64)[mk], n_boot=int(args.boot)),
                "nostereo": J.paired_boot(ra[mk], np.nan_to_num(ns["rr_noref"].to_numpy(np.float64), nan=0.0)[mk],
                                          pa_[mk], ns["place_noref"].to_numpy(np.float64)[mk], n_boot=int(args.boot)),
            }
    res["stereo_split_noref"] = split
    sh = base[base["in_shortlist"].astype(bool)]
    mk_s = sh["smiles"].astype(str).map(_stereo)
    res["stereo_marks_share_shortlist"] = {
        ds: {"answers": float(mk_s[(sh["dataset"] == ds) & sh["is_answer"].astype(bool)].mean()),
             "other_candidates": float(mk_s[(sh["dataset"] == ds) & ~sh["is_answer"].astype(bool)].mean())}
        for ds in DC.DEV_DATASETS}
    res["stereo_marks_share_best_wrong"] = {sl: float(marks[masks[sl] & has_bw].mean()) for sl in ("np_cho", "enveda_0_4", "np_0_4")}

    # each channel alone: MRR@25 over the shortlist, fold != external_check
    fl, fc, gl = channels["flare_v1_v2"], channels["fcs"], channels["glacier_v2"]
    alone = {"flare_v1": fl["flare_v1_score_legacy"], "flare_v2": fl["flare_v2_score_fe"], "fcs_anchor": fc["fcs_anchor"],
             "fcs_score": fc["fcs_score"], "fcs_score_nostereo": fc["fcs_score_nostereo"]}
    shm = base["in_shortlist"].astype(bool).to_numpy()
    mol_of = base["molecule_id"].astype(str).to_numpy()
    is_ans = base["is_answer"].astype(bool).to_numpy()
    rr_alone: dict[str, np.ndarray] = {}
    pl_alone: dict[str, np.ndarray] = {}
    for cname, col in alone.items():
        v = col.to_numpy(np.float64)
        df = pd.DataFrame({"m": mol_of[shm], "v": np.nan_to_num(v[shm], nan=-1e9), "a": is_ans[shm]})
        df["r"] = df.groupby("m")["v"].rank(ascending=False, method="first")
        ar = df[df["a"]].groupby("m")["r"].min().reindex(mids)
        pl = ar.to_numpy(np.float64)
        pl_alone[cname] = pl
        rr_alone[cname] = np.where(np.isfinite(pl) & (pl <= J.CUT), 1.0 / np.where(np.isfinite(pl), pl, 1.0), 0.0)
    stand: dict[str, Any] = {}
    for sl in SLICES:
        mk = masks[sl]
        stand[sl] = {"n": int(mk.sum()), **{c: round(float(rr_alone[c][mk].mean()), 4) for c in alone}}
        stand[sl]["fcs_score_minus_flare_v2"] = J.paired_boot(rr_alone["flare_v2"][mk], rr_alone["fcs_score"][mk],
                                                              pl_alone["flare_v2"][mk], pl_alone["fcs_score"][mk],
                                                              n_boot=int(args.boot))
        stand[sl]["fcs_anchor_minus_flare_v2"] = round(float((rr_alone["fcs_anchor"][mk] - rr_alone["flare_v2"][mk]).mean()), 6)
    res["standalone_mrr25"] = stand

    # the head's correction against the GLACIER v2 channel, centred within each molecule
    dlt = fc["fcs_delta"].to_numpy(np.float64)
    g2 = gl["g2_hybrid"].to_numpy(np.float64)
    f2 = fl["flare_v2_score_fe"].to_numpy(np.float64)
    ok = shm & np.isfinite(dlt) & np.isfinite(g2) & np.isfinite(f2)
    d = pd.DataFrame({"m": mol_of[ok], "d": dlt[ok], "g": g2[ok], "f": f2[ok]})
    for c in ("d", "g", "f"):
        d[c + "c"] = d[c] - d.groupby("m")[c].transform("mean")
    res["correlation_within_molecule"] = {
        "rows": int(len(d)),
        "fcs_delta_vs_glacier_v2": float(np.corrcoef(d["dc"], d["gc"])[0, 1]),
        "fcs_delta_vs_flare_v2": float(np.corrcoef(d["dc"], d["fc"])[0, 1]),
        "flare_v2_vs_glacier_v2": float(np.corrcoef(d["fc"], d["gc"])[0, 1]),
        "fcs_delta_sd_within_molecule": float(d["dc"].std()),
        "flare_v2_sd_within_molecule": float(d["fc"].std()),
    }
    (HERE / "phase2_cube.json").write_text(json.dumps(res, indent=2, default=float) + "\n")
    show = {"recomputed_baseline_vs_frozen": res["recomputed_baseline_vs_frozen"], "verdict_in_process": res["verdict_in_process"],
            "stereo_marks_share_best_wrong": res["stereo_marks_share_best_wrong"],
            "correlation_within_molecule": res["correlation_within_molecule"]}
    print(json.dumps(show, indent=1, default=float))
    return res


def posthoc_vm(args: argparse.Namespace) -> dict[str, Any]:
    """The read added after the primary read (README): the head's score matched, molecule by molecule, to FLARE v2's
    mean and spread with the earlier Track 3 drop-in's own function, registered as the channel `fcs_vm`."""
    import importlib.util

    src = ROOT / "pipeline" / "results" / "track3_cho_flare" / "eval_cho_flare_cube.py"
    spec = importlib.util.spec_from_file_location("track3_cho_flare_eval", src)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    base = pd.read_parquet(CUBE / "base_candidates.parquet", columns=list(DC.KEY_COLS) + ["in_shortlist"])
    mol = pd.read_parquet(CUBE / "molecules.parquet", columns=["molecule_id", "fold"])
    fl = pd.read_parquet(CUBE / "channels" / "flare_v1_v2.parquet", columns=["flare_v2_score_fe"])
    fc = pd.read_parquet(CUBE / "channels" / "fcs.parquet")
    if not all((fc[c].astype(str).to_numpy() == base[c].astype(str).to_numpy()).all() for c in DC.KEY_COLS):
        raise RuntimeError("fcs channel not aligned")
    _, mol_idx = np.unique(base["molecule_id"].astype(str).to_numpy(), return_inverse=True)
    f2 = fl["flare_v2_score_fe"].to_numpy(np.float64)
    out = base[list(DC.KEY_COLS)].copy()
    out["fcs_vm"] = mod.variance_matched_blend(f2, fc["fcs_score"].to_numpy(np.float64), mol_idx, w_new=1.0)
    out["fcs_nostereo_vm"] = mod.variance_matched_blend(f2, fc["fcs_score_nostereo"].to_numpy(np.float64), mol_idx, w_new=1.0)
    p = EXP / "fcs_vm_channel.parquet"
    out.to_parquet(p, index=False)
    info = DC.register_channel(CUBE, "fcs_vm", p, source=f"variance_matched_blend({src.name}) of fcs.fcs_score[_nostereo]")
    ver = DC.verify_cube(CUBE)
    dev = set(mol.loc[mol["fold"].astype(str) != "external_check", "molecule_id"].astype(str))
    sh = base["in_shortlist"].astype(bool).to_numpy() & base["molecule_id"].astype(str).isin(dev).to_numpy()
    mi = mol_idx[sh]
    spread = {c: mod.mean_within_mol_std(v[sh], mi) for c, v in (
        ("flare_v2_score_fe", f2), ("fcs_score", fc["fcs_score"].to_numpy(np.float64)),
        ("fcs_score_nostereo", fc["fcs_score_nostereo"].to_numpy(np.float64)), ("fcs_delta", fc["fcs_delta"].to_numpy(np.float64)),
        ("fcs_vm", out["fcs_vm"].to_numpy(np.float64)), ("fcs_nostereo_vm", out["fcs_nostereo_vm"].to_numpy(np.float64)))}
    spread["ratio_fcs_score_to_flare_v2"] = spread["fcs_score"] / spread["flare_v2_score_fe"]
    spread["combiner_v2_flare_v2_channel_scale"] = 0.039132817915241765
    # the matched score must keep the head's order inside each molecule
    order_kept = 0
    order_total = 0
    d = pd.DataFrame({"m": mol_idx[sh], "a": fc["fcs_score"].to_numpy(np.float64)[sh], "b": out["fcs_vm"].to_numpy(np.float64)[sh]})
    d = d[np.isfinite(d["a"]) & np.isfinite(d["b"])]
    ra = d.groupby("m")["a"].rank(method="first")
    rb = d.groupby("m")["b"].rank(method="first")
    order_kept = int((ra == rb).sum())
    order_total = int(len(d))
    res = {"channel": info, "verify_ok": bool(ver.get("ok")), "within_molecule_spread_dev_shortlist": spread,
           "rows_with_same_place_inside_molecule": [order_kept, order_total]}
    (HERE / "phase2_posthoc_vm.json").write_text(json.dumps(res, indent=2, default=str) + "\n")
    print(json.dumps(res, indent=1, default=str))
    return res


C_GRID = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0)


def oof_channel(args: argparse.Namespace) -> dict[str, Any]:
    """The reviewed plan's read (README): `fcs_delta` added through FLARE v2's slot with a weight `c >= 0` chosen
    out-of-fold over the five folds by mean noref reciprocal rank; registered as the channel `fcs_oof`."""
    manifest, molecules, base, channels = DC.load_cube(CUBE)
    base_spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=CUBE)
    f2 = channels["flare_v1_v2"]["flare_v2_score_fe"].to_numpy(np.float64)
    fc = channels["fcs"]
    fold = molecules["fold"].astype(str).to_numpy()
    mids = molecules["molecule_id"].astype(str).to_numpy()
    dev = fold != "external_check"
    res: dict[str, Any] = {"grid": list(C_GRID), "objective": "mean rr_noref, other four folds, all dev datasets"}
    cols: dict[str, np.ndarray] = {}
    for tag, dcol in (("fcs_oof", "fcs_delta"), ("fcs_oof_nostereo", "fcs_delta_nostereo")):
        delta = fc[dcol].to_numpy(np.float64)
        rr = {}
        for c in C_GRID:
            ch = dict(channels)
            ch["_grid"] = pd.DataFrame({"v": f2 + c * delta})
            pm = J.score_arrangement_on_cube(molecules, base, ch, {**base_spec, "flare_v2_col": ["_grid", "v"]},
                                             tier="dev04", modes=("noref",), cube_dir=CUBE)
            rr[c] = np.nan_to_num(pm.set_index(pm["molecule_id"].astype(str)).reindex(mids)["rr_noref"].to_numpy(np.float64), nan=0.0)
        table = {str(c): {k: float(rr[c][dev & (fold == k)].mean()) for k in ("0", "1", "2", "3", "4")} for c in C_GRID}
        chosen = {}
        for k in ("0", "1", "2", "3", "4"):
            train = dev & (fold != k)
            scores = [(float(rr[c][train].mean()), -c, c) for c in C_GRID]
            best = max(scores)
            chosen[k] = best[2]
        mol_c = pd.Series([chosen.get(f, 0.0) for f in fold], index=mids)
        row_c = mol_c.reindex(base["molecule_id"].astype(str).to_numpy()).to_numpy(np.float64)
        cols[tag] = f2 + row_c * delta
        res[tag] = {"delta_column": dcol, "mean_rr_noref_by_fold_and_c": table, "c_by_fold": chosen}
    out = base[list(DC.KEY_COLS)].copy()
    for tag, v in cols.items():
        out[tag] = v
    p = EXP / "fcs_oof_channel.parquet"
    out.to_parquet(p, index=False)
    res["channel"] = DC.register_channel(CUBE, "fcs_oof", p, source="flare_v2_score_fe + c_fold * fcs.fcs_delta[_nostereo]")
    res["verify_ok"] = bool(DC.verify_cube(CUBE).get("ok"))
    (HERE / "phase2_oof.json").write_text(json.dumps(res, indent=2, default=str) + "\n")
    print(json.dumps({k: res[k] for k in ("fcs_oof", "fcs_oof_nostereo")}, indent=1, default=str))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("build-cube", "analyse", "posthoc-vm", "oof-channel"))
    ap.add_argument("--boot", type=int, default=J.BOOT)
    args = ap.parse_args(argv)
    if args.cmd == "build-cube":
        build_cube(args)
    elif args.cmd == "posthoc-vm":
        posthoc_vm(args)
    elif args.cmd == "oof-channel":
        oof_channel(args)
    else:
        analyse(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
