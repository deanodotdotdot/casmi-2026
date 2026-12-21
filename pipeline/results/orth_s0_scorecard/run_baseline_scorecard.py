"""Baseline calibration of the zero-MRR orthogonal scorecard on the existing basis channels (task S0-0).

Population: S_sel only (70% component-hash selection split, the 8 inspected Enveda molecules excluded). S_conf is never
loaded. Every number is out of fold over dev04 folds 0-4.

Each signal runs in its own process (`part`) and writes one JSON part; `merge` assembles baseline_scorecard_v1.json.

  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 \
    .venv/bin/python -I pipeline/results/orth_s0_scorecard/run_baseline_scorecard.py list \
    | xargs -P 4 -I{} env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 \
      .venv/bin/python -I pipeline/results/orth_s0_scorecard/run_baseline_scorecard.py part --signal {}
  .venv/bin/python -I pipeline/results/orth_s0_scorecard/run_baseline_scorecard.py merge

Signals: loco:<channel> for the 9 non-prior B_full channels (leave-one-channel-out: the channel is removed from every
basis and tested as S, so testing H1 keeps H2), dup_h2 (exact duplicate of a basis channel), clone_cos_B_ema (one of
the four checkpoints averaged into ranker_ens4, tested against the full basis), prior (Axis A and purity controls
only; it is a frozen offset and is never refitted), and universe (population, close-isomer pairs, tautomer and
edit-type audit, cross-formula diagnostics).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.evaluation import orthogonal_scorecard as OS  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

PARTS = OUT / "orth_s0_scorecard" / "parts"
RESULT = Path(__file__).resolve().with_name("baseline_scorecard_v1.json")
LOCO = ["ranker_ens4", "glacier_v2_bf", "flare_v1", "flare_v2", "w13_t07_h1", "w13_t07_h2", "raw_frag_v2", "raw_ana",
        "lib_noref_t1a"]
SIGNALS = ["universe", "prior", "dup_h2", "clone_cos_B_ema"] + [f"loco:{c}" for c in LOCO]
FORBIDDEN_TOKENS = ("mrr", "top1", "top-1", "top_1", "hit@", "hits@", "hit_at", "leaderboard")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _git(*args: str) -> str:
    return subprocess.run(["git", "--no-optional-locks", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def _cross_formula_diagnostics(sc: OS.Scorecard) -> dict:
    """Ungated: standalone OOF conditional log-loss gain of each channel over the full (cross-formula) shortlist."""
    U = sc.U
    cr = U.cross_rows
    key = (cr["dataset"].astype(str) + "|" + cr["molecule_id"].astype(str)).to_numpy()
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    gp = np.r_[starts, len(cr)].astype(np.int64)
    ans = np.flatnonzero(cr["is_answer"].to_numpy(dtype=bool))
    mf = cr["fold"].astype(str).to_numpy()[starts]
    mds = cr["dataset"].astype(str).to_numpy()[starts]
    logk = np.log(np.diff(gp).astype(np.float64))
    out = {"n_rows": int(len(cr)), "n_molecules": int(len(starts))}
    for c in [c for c in U.channels if c in cr.columns]:
        v = OS.within_set_fill_center(cr[c].to_numpy(dtype=np.float64), gp, sc.fills.get(c, "set_mean"))
        d = OS.standalone_dnll(sc, v, group_ptr=gp, answer_idx=ans, mol_fold=mf)
        out[c] = {OS.DATASET_SHORT[ds]: {"dnll": float(np.nanmean(d[mds == ds])),
                                         "pct_log_k": float(np.nanmean(d[mds == ds]) / np.mean(logk[mds == ds]))}
                  for ds in OS.DEV_DATASETS if (mds == ds).any()}
    return out


def run_part(signal: str, n_boot: int, n_knockoffs: int, max_mols: int | None) -> dict:
    t0 = time.time()
    M = OS.OpenedPathManifest()
    U = OS.load_dev04_universe(population="sel", exclude_inspected=True, manifest=M,
                               include_cross_formula=(signal == "universe"), max_molecules_per_dataset=max_mols)
    sc = OS.Scorecard(U, log=_log)
    out: dict = {"signal": signal}
    if signal == "universe":
        pairs = sc.close_pairs()
        rep = OS.universe_report(U, pairs)
        clean = ~pairs["is_tautomer"].to_numpy(dtype=bool)
        insp = OS.INSPECTED_ENVEDA_MOLS
        rep["inspected_molecules_note"] = (
            "the 8 inspected Enveda molecules are excluded from this S_sel population; their tautomer pairs are checked "
            "in pipeline/tests/test_orthogonal_scorecard.py")
        rep["n_inspected_in_pairs"] = int(pairs["molecule_id"].isin(insp).sum())
        rep["close_isomer_pairs"]["n_tautomer_clean"] = int(clean.sum())
        by_ds = {}
        for ds in OS.DEV_DATASETS:
            m = (pairs["dataset"] == ds).to_numpy()
            by_ds[OS.DATASET_SHORT[ds]] = {"edit_types_tautomer_clean": pairs[m & clean]["edit_type"].value_counts().to_dict(),
                                           "n_tautomer_flagged": int(pairs[m]["is_tautomer"].sum())}
        rep["close_isomer_pairs"]["per_dataset_detail"] = by_ds
        donors = OS.build_compat_null_donors(U)
        per_mol = donors.groupby(["dataset", "molecule_id"])["n_donors"].first()
        rep["p1_null_donors"] = {
            "n_query_molecules": int(len(per_mol)),
            "n_unmatched": int((per_mol == 0).sum()),
            "n_fewer_than_r": int(((per_mol > 0) & (per_mol < OS.NULL_DONOR_R)).sum()),
            "n_full_r": int((per_mol >= OS.NULL_DONOR_R).sum()),
            "unmatched_by_dataset": {OS.DATASET_SHORT[d]: int((per_mol[per_mol.index.get_level_values(0) == d] == 0).sum())
                                     for d in OS.DEV_DATASETS},
            "max_abs_dmass": float(np.nanmax(donors["abs_dmass"])) if donors["abs_dmass"].notna().any() else None,
            "rule": "same (dataset, fold, polarity, primary_adduct_class, ce_kind), |dmass| <= 15 Da, different answer, R = 5",
        }
        tw = OS.build_twin_swap_pairs(U)
        rep["p2_twin_pairs_total"] = {OS.DATASET_SHORT[d]: int((tw["dataset"] == d).sum()) for d in OS.DEV_DATASETS}
        rep["p2_twin_molecules"] = {OS.DATASET_SHORT[d]: int(pd.unique(tw.loc[tw["dataset"] == d, ["mol_a", "mol_b"]].to_numpy().ravel()).size)
                                    for d in OS.DEV_DATASETS}
        neural = OS.basis_members(U.registry, "B_neural")
        rep["effective_rank_B_neural"] = OS._effective_rank({c: sc.feat(c, "rank_normal") for c in neural})
        rep["cross_formula_standalone_diagnostics_ungated"] = _cross_formula_diagnostics(sc)
        out["universe"] = rep
    elif signal == "prior":
        v = U.rows["prior"].to_numpy(dtype=np.float64)
        donors = OS.build_compat_null_donors(U).dropna(subset=["donor_molecule_id"])
        # A spectrum-blind score gives S(c|s') = S(c|s): the null table repeats the value for each donor.
        rows = U.rows[list(OS.KEY_COLS)].copy()
        rows["score"] = v
        null = rows.merge(donors[["dataset", "molecule_id", "donor_molecule_id"]], on=["dataset", "molecule_id"], how="inner")
        blind = rows.copy()
        out["result"] = OS.evaluate_signal(sc, v, name="prior", null_scores=null, blind_scores=blind,
                                           n_knockoffs=0, n_boot=n_boot, axis_b=False, axis_c=False)
        out["note"] = ("prior is the frozen offset in B_full and is never refitted, so it gets Axis A and the purity "
                       "controls only. Expected: P1 S* identically 0, P2 T identically 0, P3 spectrum-blind FAIL.")
    else:
        if signal == "dup_h2":
            v, excl = U.rows["w13_t07_h2"].to_numpy(dtype=np.float64).copy(), ()
        elif signal == "clone_cos_B_ema":
            v, excl = U.rows["cos_B_ema"].to_numpy(dtype=np.float64), ()
        elif signal.startswith("loco:"):
            c = signal.split(":", 1)[1]
            v, excl = U.rows[c].to_numpy(dtype=np.float64), (c,)
        else:
            raise SystemExit(f"unknown signal {signal}")
        out["result"] = OS.evaluate_signal(sc, v, name=signal, exclude_from_basis=excl, n_knockoffs=n_knockoffs,
                                           n_boot=n_boot)
    out["opened_paths"] = M.to_json()
    out["seconds"] = round(time.time() - t0, 1)
    return OS._round(out)


def _np_eq(res: dict, key: str, kind: str = "union") -> dict:
    return res["axis_c"][key][kind]["population"]["np_eq"]


def merge(parts_dir: Path, out_path: Path, parts_commits: dict[str, str]) -> dict:
    parts = {}
    for s in SIGNALS:
        p = parts_dir / (s.replace(":", "__") + ".json")
        if not p.is_file():
            raise SystemExit(f"missing part {p}")
        parts[s] = json.loads(p.read_text(encoding="utf-8"))
    # gates are recomputed here with the current (fail-closed) gate code from the stored per-signal results
    for s in SIGNALS:
        if s not in ("universe", "prior"):
            parts[s]["result"]["gate_stage0"] = OS.stage0_gate(parts[s]["result"])
    clone_err = parts["clone_cos_B_ema"]["result"]["axis_b"]["error_rescue"]["err_net_rate"]
    table = {}
    for s in SIGNALS:
        if s in ("universe", "prior"):
            continue
        r = parts[s]["result"]
        eb = r["axis_b"]["error_rescue"]
        eb["clone_err"] = clone_err
        eb["err_minus_clone"] = None if eb["err_net_rate"] is None else eb["err_net_rate"] - clone_err
        fn, fr, sn = _np_eq(r, "B_full|native|S"), _np_eq(r, "B_full|rank_normal|S"), _np_eq(r, "B_spec|native|S")
        a = r["axis_a"]["standalone_oof_same_formula"]["native"]
        table[s] = {
            "dnll_perp_B_full_native_np_eq": [fn["point"], fn["lo"], fn["hi"]],
            "dnll_perp_B_full_rank_normal_np_eq": [fr["point"], fr["lo"], fr["hi"]],
            "dnll_perp_B_spec_native_np_eq": [sn["point"], sn["lo"], sn["hi"]],
            "dnll_perp_B_full_native_enveda": r["axis_c"]["B_full|native|S"]["union"]["population"]["enveda_0_4"]["point"],
            "dnll_perp_B_full_native_public_np": r["axis_c"]["B_full|native|S"]["union"]["population"]["public_np_0_4"]["point"],
            "dnll_perp_B_full_native_gnps": r["axis_c"]["B_full|native|S"]["union"]["population"]["gnps_0_4"]["point"],
            "dnll_perp_B_full_stronger_of_linear_nonlinear_np_eq": r["axis_c"]["B_full|native|S"]["stronger_of_linear_nonlinear_np_eq"],
            "scaffold_se_B_full_native_np_eq": fn["se"],
            "knockoff_q95": r["axis_c"]["knockoff"].get("q95"),
            "knockoff_pass": r["axis_c"]["knockoff"].get("pass"),
            "standalone_dnll_samef_np_eq_native": a["np_eq_dnll_samef"],
            "standalone_pct_log_k_public_np": a.get("public_np_0_4", {}).get("pct_log_k"),
            "standalone_pct_log_k_enveda": a.get("enveda_0_4", {}).get("pct_log_k"),
            "close_isomer_auc_macro_tautomer_clean": r["axis_a"]["close_isomer_auc"]["tautomer_clean"].get("auc_molecule_macro"),
            "one_minus_r2_nl_B_full": r["axis_b"]["one_minus_r2_nl_B_full"]["one_minus_r2_nl"],
            "one_minus_r2_nl_B_neural": r["axis_b"]["one_minus_r2_nl_B_neural"]["one_minus_r2_nl"],
            "p2_twin_swap_public_np": r["axis_a"]["p2_twin_swap"]["per_dataset"]["public_np_0_4"],
            "err_minus_clone": eb["err_minus_clone"],
            "axis_c_go": r["gate_stage0"]["axis_c_go"],
            "purity": r["gate_stage0"]["purity"],
            "stage0_go": r["gate_stage0"]["go"],
        }
    holm = OS.apply_holm_gate({s: parts[s]["result"] for s in SIGNALS if s.startswith("loco:")})
    for s, h in holm.items():
        table[s]["p_holm"] = h["p_holm"]
        table[s]["go_after_holm"] = h["go_after_holm"]
    files: dict[str, dict] = {}
    refused = []
    for s, p in parts.items():
        for f in p["opened_paths"]["files"]:
            files[f["path"]] = f
        refused += p["opened_paths"]["refused_attempts"]
    paths = sorted(files)
    opened = {
        "n_files_opened": len(paths),
        "n_locked_paths_opened": sum(1 for x in paths if OS.path_is_locked(x)),
        "n_casmi_paths_opened": sum(1 for x in paths if "casmi" in x.lower()),
        "n_sealed_1_3_paths_opened": sum(1 for x in paths if "sealed_1_3" in x.lower()),
        "refused_attempts": refused,
        "files": [files[x] for x in paths],
    }
    if opened["n_locked_paths_opened"]:
        raise SystemExit("a locked path was opened")
    doc = {
        "schema_version": "orth_baseline_scorecard/v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "code_commit_merge": _git("rev-parse", "HEAD"),
        "code_commit_parts": parts_commits,
        "module": "pipeline/evaluation/orthogonal_scorecard.py",
        "population": "S_sel (70% sha256(orth_split_v1|component_id) < 0.70), 8 inspected Enveda molecules excluded; S_conf never loaded",
        "query_tiers": {
            "dev04_cube_channels_and_acquisition_metadata": "up_to_3_spectra",
            "w13_t07_h1": "up_to_16_spectra",
            "w13_t07_h2": "up_to_16_spectra",
            "note": "board posts #19, #20, #22: the saved T07 W13-C1 channels were scored on up to 16 spectra, the cube channels on up to 3",
        },
        "method": {
            "choice_sets": "same-formula shortlist rows (K_sameF >= 2, answer in shortlist)",
            "cross_fitting": "outer folds 0-4; every supervised transform fit on the other 4 folds; nonlinear basis-only scorer (HGB + 2-layer MLP) stacked from inner 4-fold OOF predictions",
            "reference_B_full": "union of linear conditional logit over B_full channels and the nonlinear scorer, prior as fixed offset (coefficient 1, never refitted), all weights >= 0",
            "reference_B_spec": "same over the 8 spectral channels, no prior",
            "scales": "native (within-set centered, no clipping) and within-set rank-normal",
            "primary_population": "NP_eq = 0.5 * enveda_0_4 + 0.5 * public_np_0_4",
            "intervals": "scaffold_group_id-clustered bootstrap, 2,000 replicates, conditional on fixed upstream backbones; component_id interval secondary",
            "knockoffs": "20 x (OOF g_hat(B_full) + matched-variance Gaussian residual), B_full union, rank-normal scale",
            "gate_thresholds": OS.GATE_STAGE0,
        },
        "summary_table": table,
        "holm_bonferroni_loco_families": holm,
        "gate_note": ("stage0 go is fail-closed: every purity control P1, P2, P3 must be PASS. The existing cube channels "
                      "cannot be rescored with foreign or empty spectra or stereo-stripped structures from the cube, so "
                      "P1 and P3 are INCONCLUSIVE_UNCHECKED for them and none can reach go; axis_c_go reports the "
                      "Axis C part alone."),
        "universe": parts["universe"]["universe"],
        "prior": parts["prior"],
        "signals": {s: parts[s]["result"] for s in SIGNALS if s not in ("universe", "prior")},
        "opened_paths": opened,
        "seconds_per_part": {s: parts[s]["seconds"] for s in SIGNALS},
    }
    doc = OS._round(doc)
    text = json.dumps(doc, indent=1, sort_keys=False)
    low = text.lower()
    bad = [t for t in FORBIDDEN_TOKENS if t in low]
    if bad:
        raise SystemExit(f"forbidden metric tokens in the output: {bad}")
    out_path.write_text(text + "\n", encoding="utf-8")
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    pp = sub.add_parser("part")
    pp.add_argument("--signal", required=True, choices=SIGNALS)
    pp.add_argument("--n-boot", type=int, default=2000)
    pp.add_argument("--n-knockoffs", type=int, default=20)
    pp.add_argument("--max-molecules-per-dataset", type=int, default=None)
    pp.add_argument("--parts-dir", default=str(PARTS))
    pm = sub.add_parser("merge")
    pm.add_argument("--parts-dir", default=str(PARTS))
    pm.add_argument("--out", default=str(RESULT))
    pm.add_argument("--parts-commit", action="append", default=[],
                    help="SIGNAL=COMMIT (or *=COMMIT for all) recording which commit computed each part")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        print("\n".join(SIGNALS))
        return 0
    if a.cmd == "part":
        d = Path(a.parts_dir)
        d.mkdir(parents=True, exist_ok=True)
        res = run_part(a.signal, a.n_boot, a.n_knockoffs, a.max_molecules_per_dataset)
        p = d / (a.signal.replace(":", "__") + ".json")
        p.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        _log(f"wrote {p} ({res['seconds']}s)")
        return 0
    pc = {}
    for item in a.parts_commit:
        k, v = item.split("=", 1)
        for sig in (SIGNALS if k == "*" else [k]):
            pc[sig] = v
    merge(Path(a.parts_dir), Path(a.out), pc)
    _log(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
