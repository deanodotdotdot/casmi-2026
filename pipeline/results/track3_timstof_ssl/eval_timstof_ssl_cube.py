"""Read the #14a checkpoints (exp-w5-timstof-ssl) on the dev04 cube (CPU), after the GPU runs. Two pre-registered
readings, fixed before any read (DECISION, REFIT and ATTRIBUTION below; README, "Decision rule").

How the new encoder enters the stack. Stage B's checkpoint is ranker B fine-tuned (its structure tower is ranker B's,
tensor for tensor), so it takes ranker B's place in the shipped four-checkpoint ranker term: the cube's column
`cos_B_ema` is replaced by the new checkpoint's cosine, computed with the shipped function (contrastive.cosines_of_several:
the cube's own spectra view, up to 3 spectra per molecule; the shipped adduct weights `formate_equal`; the weighted mean)
on every development molecule (folds 0 to 4; `external_check` rows keep the cube's value). The other three columns and
the shipped `zscore_mean` stay as they are. zscore_mean puts every column on its per-molecule z-score before the mean,
which is the scale calibration AGENTS.md's gate 4 asks for; `scale_record` writes the per-molecule spread of each column
so that a reviewer can see it.

Channels written into a writable copy of the cube in this worktree's build/:
  * `tssl_ssl`     PRIMARY: cos_B_ema from Stage B's ssl arm (stage_b_ssl_best_ema.pt);
  * `tssl_b0`      ATTRIBUTION: cos_B_ema from Stage B's b0 arm (the same Stage B on ranker B without Stage A);
  * `tssl_control` CONTROL: ranker B itself through the same path. It must read exactly 0 against the baseline.
Each channel's column is the cube's value plus (the checkpoint's cosine - ranker B's cosine), both through this path:
ranker B through this path matches the cube's column within float32 rounding (`parity`: at most 4.8e-7 on Enveda
natural products and TIMS Bench plant standards; the run stops when a difference passes PARITY_TOL), and the difference
cancels that rounding, so the control equals the cube bit for bit and a reading measures only the checkpoint's change.

Every checkpoint is refused unless its `.record.json` passes the health gates (`ok`, the SHA-256 of the file, the key mask,
the structure tower equal to ranker B's); the ssl arm's record must name a Stage A start whose own record passed too.

`main` (CPU only, at most 4 threads and 4 processes): parity on real rows; the scoring; the three judge runs (tier
dev04, baseline and preset wave_d_s4_t1a, modes noref twins nolib; the control with --no-log); DECISION on the primary;
ATTRIBUTION (ssl against b0 by the judge's paired comparison); REFIT (the spectral weights refit out of fold, #17's
protocol); eval_dev04.json beside this script.

`--smoke`: a few molecules per dataset, checkpoints from the CPU smoke runs (their failed health is recorded, not
refused), every judge run with --no-log, every record under build/ (nothing is written beside this script).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS, OUT  # noqa: E402

EXP = "track3_timstof_ssl"
BRANCH = "exp-w5-timstof-ssl"
RESULTS = ROOT / "pipeline" / "results" / EXP
WORK = OUT / EXP / "eval"
B_CKPT = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt"
B_SHA256 = "6aa0d7ef2b46"
ADDUCT_TABLE = "formate_equal"
ENS4_COLS = ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")
REPLACED = "cos_B_ema"
CHANNELS = {"tssl_ssl": "ssl", "tssl_b0": "b0", "tssl_control": "b"}
SLICES_READ = ("np_0_4", "np_cho", "np_chno", "enveda_0_4", "timsbench", "np_both_polarities", "dev_pubchem_only")
MODES = ("noref", "twins", "nolib")
PARITY_TOL = 1e-5  # ranker B through this path against the cube's cos_B_ema: float32 rounding only (README, "Evaluation")
DEFAULT_CKPTS = {"ssl": OUT / EXP / "colab_b_ssl" / "stage_b_ssl_best_ema.pt", "b0": OUT / EXP / "colab_b_b0" / "stage_b_b0_best_ema.pt"}

# The decision rule, fixed before any read (README, "Decision rule"); the Track 3 gate of the roadmap and the brief
DECISION = {
    "primary_checkpoint": "stage_b_ssl_best_ema.pt (the best EMA on the internal panel among the validations that passed the health gates; no other checkpoint of the ssl arm is read on the cube)",
    "enters_stack": "PRIMARY tssl_ssl: cos_B_ema replaced by the new checkpoint's cosine; the other three ens4 columns, zscore_mean, the combiner and the priors frozen (preset wave_d_s4_t1a)",
    "channel_for_decision": "tssl_ssl",
    "comparison": "judge.py cube against the frozen wave_d_s4_t1a baseline (the control tssl_control must read exactly 0 there)",
    "mode_for_gate": "noref",
    "np_cho_min_gain": 0.020, "np_cho_ci_low_above": 0.0,
    "np_chno_min": -0.005,
    "enveda_0_4_fall": "a paired difference (point estimate) below 0.000 in noref mode, or the slice missing",
    "timsbench_fall": "a paired difference (point estimate) below 0.000 in noref mode, or the slice missing",
    "judge_verdict_required": "KEEP",
    "control_must_read_zero": True,
    "health_required": "the primary checkpoint's .record.json passes the gates (ok), and so does its Stage A start's; the b0 arm's health is recorded and decides only whether the attribution can be read",
    "missing_slice": "a slice that the gate reads and the report lacks fails its check",
    "judge_modes": "noref, twins, nolib (the judge's default; its verdict needs twins)",
}
# Who gets the credit, fixed before any read: Stage A is credited only if the ssl arm beats the b0 arm
ATTRIBUTION = {
    "comparison": "tssl_ssl against tssl_b0, the judge's compare_per_molecule and decide_verdict (tier dev04, modes noref twins nolib)",
    "stage_a_credited_when": "the primary passes DECISION and ssl - b0 on np_cho (noref) is above 0 with its 95% interval above 0",
    "otherwise": ("when the primary passes but ssl - b0 on np_cho has an interval that includes 0, the record says the gain "
                  "comes from Stage B alone (the key mask, the condition dropout, the re-alignment) and the coordinator "
                  "decides; the b0 arm is then the simpler candidate and needs its own review"),
}
# The second pre-registered reading: #17's protocol (track3_prepool_multispec/eval_prepool_cube.py), unchanged
REFIT_FOLDS = ("0", "1", "2", "3", "4")
REFIT_CHANNELS = ("ranker", "glacier", "flare_v1", "flare_v2")
REFIT_NP_SHARE = 0.65
REFIT = {
    "name": "oof_spectral_refit",
    "role": "second pre-registered reading, beside the primary; not the roadmap's gate",
    "checkpoint": "the primary checkpoint; the ranker channel of the WITH arm is tssl_ssl",
    "method": ("5 folds out of fold on folds 0-4, every weight >= 0, 0.0% spectral shrinkage, priors frozen; the fitter is "
               "spectral_combiner_v2.fit_combiner_v2, family linear_vp, called as combiner_v2 was fitted (NP-balanced "
               "molecule weights 0.65 NP / 0.35 GNPS timsTOF stress)"),
    "folds": ("for fold f in 0-4: fit on the folds-0-4 molecules of the other four folds (external_check and any molecule "
              "whose answer is on the held-out list left out), apply to fold f; external_check molecules take the fit on "
              "all of folds 0-4"),
    "free": ["global_weights of the four channels ranker, glacier, flare_v1, flare_v2 (softmax: each >= 0, sum 1)",
             "global_renorm, set by the variance lock and not by the loss",
             "channel_scales and channel_corr, statistics of the training molecules (as in every combiner_v2 fit)"],
    "fixed": ["prior and the formula term", "the fragment, loss and analogue term (f, l, an)", "b and c in the shortlist anchor",
              "the library rule and every mode of the judge", "ICEBERG's backfill into GLACIER at the shipped scale",
              "aprior_weight 0; family and channel set", "the ranker channel: the shipped zscore_mean of four columns"],
    "variance_lock": ("each fold's target spectral std is the mean within-molecule std of the frozen stack's spectral term on "
                      "that fold's training molecules, the same target in both arms (0.0% shrinkage)"),
    "comparison": ("WITH (ranker channel tssl_ssl) against WITHOUT (the cube's ranker_ens4), both refit as above: a gain that the "
                   "refit gives the baseline too is not counted; compare_per_molecule and decide_verdict (tier dev04, modes noref "
                   "twins nolib)"),
    "thresholds": "those of DECISION, read in noref on WITH against WITHOUT",
    "also_reported": ["WITH against the frozen wave_d_s4_t1a", "WITHOUT against the frozen wave_d_s4_t1a"],
    "control": "the refit with the control channel tssl_control must equal WITHOUT for every molecule, bit for bit",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float) + "\n")


# --------------------------------------------------------------------------------------------- the checkpoints' health


def check_checkpoint(path: Path, arm: str, *, allow_unhealthy: bool = False) -> dict[str, Any]:
    """The gates read from the checkpoint's `.record.json` and from the file itself. Raises unless they pass (or
    `allow_unhealthy`, the smoke run only, which records the failure)."""
    import torch
    from pipeline.isomer_rank import timstof_ssl as T
    from pipeline.isomer_rank.model import PairModel
    path = Path(path)
    rec_p = path.with_suffix(".record.json")
    problems: list[str] = []
    rec = json.loads(rec_p.read_text()) if rec_p.is_file() else {}
    if not rec:
        problems.append(f"no record {rec_p.name}")
    sha = T.sha256_file(path)
    if rec and rec.get("sha256") != sha:
        problems.append("the file's SHA-256 is not the record's")
    if rec and not rec.get("ok"):
        problems.append(f"health gates failed: below 1% {rec.get('modules_below_1pct')}, dead {rec.get('dead_tables')}, clamped {rec.get('clamped_scalars')}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    ex = ck.get("extra") or {}
    if not (ex.get("health") or {}).get("ok"):
        problems.append("the checkpoint's own health record is not ok")
    model, _ = PairModel.load(path, "cpu")
    if model.attention_mask_mode != "key":
        problems.append(f"attention mask {model.attention_mask_mode}, not key")
    b, _ = PairModel.load(B_CKPT, "cpu")
    sb, sm = b.structure_encoder.state_dict(), model.structure_encoder.state_dict()
    if set(sb) != set(sm) or any(not torch.equal(sb[k], sm[k]) for k in sb):
        problems.append("the structure tower is not ranker B's")
    expect_stage = f"stage_b_{arm}"
    if ex.get("stage") != expect_stage:
        problems.append(f"stage {ex.get('stage')}, not {expect_stage}")
    prov = ex.get("provenance") or {}
    start = {}
    if arm == "ssl":
        a_p = Path(path).parent.parent / "colab_a" / "stage_a_best_ema.pt"
        start = {"start_sha256": prov.get("start_sha256"), "stage_a_checked": False}
        if a_p.is_file():
            a_rec = json.loads(a_p.with_suffix(".record.json").read_text())
            start.update({"stage_a_path": str(a_p), "stage_a_sha256": a_rec.get("sha256"), "stage_a_ok": a_rec.get("ok"), "stage_a_checked": True})
            if a_rec.get("sha256") != prov.get("start_sha256") or not a_rec.get("ok"):
                problems.append("the Stage A start is not the healthy stage_a_best_ema.pt")
        else:
            problems.append(f"the Stage A checkpoint {a_p} is not on the box")
    out = {"path": str(path), "sha256": sha, "bytes": path.stat().st_size, "arm": arm, "step": rec.get("step"), "ok": rec.get("ok"),
           "validation": rec.get("validation"), "modules_below_1pct": rec.get("modules_below_1pct"),
           "relative_l2_movement_from_ranker_b": rec.get("relative_l2_movement_from_ranker_b"),
           "condition_table_norms": rec.get("condition_table_norms"), "start": start, "problems": problems}
    if problems and not allow_unhealthy:
        raise SystemExit(f"refusing {path}: {problems}")
    return out


# ------------------------------------------------------------------------------------------------------------ scoring


def load_cube_parts():
    man = json.loads((DEV04_CUBE / "manifest.json").read_text())
    DC.assert_no_casmi(man["datasets"])
    mols_t = pq.read_table(DEV04_CUBE / "molecules.parquet").to_pandas()
    base = pq.read_table(DEV04_CUBE / "base_candidates.parquet", columns=["dataset", "molecule_id", "key", "orig_row", "smiles"]).to_pandas()
    ens4 = pq.read_table(DEV04_CUBE / "channels" / "ranker_ens4.parquet").to_pandas()
    if not (ens4[list(DC.KEY_COLS)].astype(str).to_numpy() == base[list(DC.KEY_COLS)].astype(str).to_numpy()).all():
        raise RuntimeError("the cube's ranker_ens4 channel is not aligned with base_candidates")
    return man, mols_t, base, ens4


def score_cube(ckpts: dict[str, Path], threads: int, processes: int, *, max_molecules: int = 0,
               datasets: list[str] | None = None) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    """{name: (rows,) cosine} for ranker B ('b') and each checkpoint, on every development molecule's rows (NaN
    elsewhere); the scored-row mask; statistics. One fingerprint pass per chunk for all checkpoints."""
    import torch
    from pipeline.isomer_rank import contrastive, stage
    torch.set_num_threads(threads)
    man, mols_t, base, _ = load_cube_parts()
    names = ["b", *ckpts]
    rankers = [contrastive.Ranker(B_CKPT, threads=threads, device="cpu", log=lambda *a: None)]
    if not rankers[0].sha256.startswith(B_SHA256):
        raise RuntimeError(f"{B_CKPT}: not ranker B")
    rankers += [contrastive.Ranker(p, threads=threads, device="cpu", log=lambda *a: None) for p in ckpts.values()]
    out = {n: np.full(len(base), np.nan) for n in names}
    scored = np.zeros(len(base), bool)
    stats: dict[str, Any] = {"rankers": {n: {"path": str(r.path) if hasattr(r, "path") else None, "sha256": r.sha256,
                                              "attention_mask_mode": r.model.attention_mask_mode} for n, r in zip(names, rankers)},
                             "datasets": {}}
    for ds in (datasets or man["datasets"]):
        ids = sorted(mols_t.loc[(mols_t.dataset == ds) & (mols_t.fold.astype(str) != "external_check"), "molecule_id"].astype(str))
        sel = ((base.dataset == ds) & base.molecule_id.astype(str).isin(ids)).to_numpy()
        rows = np.flatnonzero(sel)
        if not len(rows):
            continue
        sub = base.iloc[rows]
        with_rows = sorted(set(sub.molecule_id.astype(str)))
        if max_molecules:
            with_rows = with_rows[:max_molecules]
            keep = sub.molecule_id.astype(str).isin(with_rows).to_numpy()
            rows, sub = rows[keep], sub[keep]
        pos = {m: i for i, m in enumerate(with_rows)}
        mol = sub.molecule_id.astype(str).map(pos).to_numpy(np.int64)
        spath = DC._spectra_parquet_for(ds)
        spec = stage.read_spectra(spath, with_rows, ranker_columns=True)
        uniq, kc = np.unique(sub.smiles.astype(str).to_numpy(), return_inverse=True)
        t0 = time.time()
        res = contrastive.cosines_of_several(rankers, mol, kc.astype(np.int64), lambda c: [uniq[int(i)] for i in c], spec, len(with_rows),
                                             ADDUCT_TABLE, processes=processes, log=lambda *a: None, pooling="weighted-mean")
        for n, r in zip(names, res):
            out[n][rows] = r["cosine"]
        scored[rows] = True
        stats["datasets"][ds] = {"molecules": len(with_rows), "rows": int(len(rows)), "spectra_file": str(spath),
                                 "spectra_sha256": contrastive.sha256(spath), "seconds": round(time.time() - t0, 1)}
        log(f"  {ds}: {len(with_rows):,} molecules, {len(rows):,} rows, {stats['datasets'][ds]['seconds']} s")
    return out, scored, stats


def parity(cos_b: np.ndarray, ens4: pd.DataFrame, scored: np.ndarray, base: pd.DataFrame) -> dict[str, Any]:
    """Ranker B through this path against the cube's cos_B_ema on the scored rows, per dataset."""
    ref = ens4[REPLACED].to_numpy(np.float64)
    out: dict[str, Any] = {}
    for ds in sorted(base.dataset.astype(str).unique()):
        m = scored & (base.dataset.astype(str).to_numpy() == ds)
        if not m.any():
            continue
        a, r = cos_b[m], ref[m]
        fin = np.isfinite(a) & np.isfinite(r)
        out[ds] = {"rows": int(m.sum()), "nan_mismatch": int((np.isfinite(a) != np.isfinite(r)).sum()),
                   "max_abs_diff": float(np.max(np.abs(a[fin] - r[fin]))) if fin.any() else 0.0,
                   "bit_exact": bool(np.array_equal(a, r, equal_nan=True))}
    per = [v for v in out.values() if isinstance(v, dict)]
    out["all_bit_exact"] = all(v["bit_exact"] for v in per)
    out["tolerance"] = PARITY_TOL
    out["all_within_tolerance"] = bool(per) and all(v["nan_mismatch"] == 0 and v["max_abs_diff"] <= PARITY_TOL for v in per)
    return out


def make_channels(ens4: pd.DataFrame, cos: dict[str, np.ndarray], scored: np.ndarray) -> dict[str, pd.DataFrame]:
    """Each channel's cos_B_ema = the cube's value + (the checkpoint's cosine - ranker B's cosine), both cosines computed
    by this path on the scored rows. Ranker B through this path matches the cube's column within float32 rounding
    (about 5e-7: `parity`), not bit for bit; tied candidates (stereoisomers with one fingerprint) can swap on that noise.
    The difference cancels the path's own rounding, so the control (the checkpoint is ranker B) is the cube's column bit
    for bit and every reading measures only what the checkpoint changes. A row whose two cosines are not both finite
    keeps the cube's value (scoring fails on a candidate the same way for every checkpoint: checked)."""
    if "b" not in cos:
        raise ValueError("ranker B's cosine through this path is needed")
    old = ens4[REPLACED].to_numpy(np.float64)
    chans = {}
    for name, src in CHANNELS.items():
        if src not in cos:
            continue
        x, b = np.asarray(cos[src], np.float64), np.asarray(cos["b"], np.float64)
        bad = scored & (np.isfinite(x) != np.isfinite(b))
        if bad.any():
            raise RuntimeError(f"{name}: {int(bad.sum())} scored rows where the checkpoint and ranker B disagree on a missing cosine")
        delta = np.where(np.isfinite(x) & np.isfinite(b), x - b, 0.0)
        ch = ens4[list(DC.KEY_COLS) + list(ENS4_COLS)].copy()
        ch[REPLACED] = np.where(scored & np.isfinite(old), old + delta, old)
        chans[name] = ch
    return chans


def scale_record(ens4: pd.DataFrame, cos: dict[str, np.ndarray], scored: np.ndarray, base: pd.DataFrame) -> dict[str, Any]:
    """Gate 4: the mean per-molecule standard deviation of each column on the scored rows, and each new column's ratio to
    cos_B_ema's (zscore_mean divides each column by its per-molecule standard deviation before the mean)."""
    g = (base.dataset.astype(str) + "::" + base.molecule_id.astype(str)).to_numpy()[scored]
    def mean_sd(x):
        return float(pd.Series(np.asarray(x, np.float64)[scored]).groupby(g).std(ddof=1).mean())
    out = {c: round(mean_sd(ens4[c].to_numpy(np.float64)), 6) for c in ENS4_COLS}
    for n, x in cos.items():
        out[f"new:{n}"] = round(mean_sd(x), 6)
    ref = out[REPLACED]
    out["ratio_to_cos_B_ema"] = {n: round(out[f"new:{n}"] / ref, 4) for n in cos}
    out["over_1_25x"] = {n: bool(not (0.8 <= r <= 1.25)) for n, r in out["ratio_to_cos_B_ema"].items()}
    out["calibration"] = "zscore_mean: per-molecule z-score of each column before the unweighted mean (the shipped combine)"
    return out


def own_mrr(cos: dict[str, np.ndarray], scored: np.ndarray, base: pd.DataFrame) -> dict[str, Any]:
    """Reported, not a gate: each checkpoint's own MRR@25 over the cube's candidate rows (its cosine alone; ties
    counted against the answer; a missing cosine or a place past 25 reads 0), per slice, for ranker B, ssl and b0
    through the same path, with the paired difference to ranker B. It tells "the encoder did not improve" apart from "the
    stack did not keep the improvement" (phase1_headroom.json: the stack keeps 0.026 to 0.07 of a gain of B alone)."""
    from pipeline.evaluation.judge import build_slice_masks
    mols_t = pq.read_table(DEV04_CUBE / "molecules.parquet").to_pandas()
    is_ans = pq.read_table(DEV04_CUBE / "base_candidates.parquet", columns=["is_answer"]).column(0).to_numpy().astype(bool)
    group = (base.dataset.astype(str) + "::" + base.molecule_id.astype(str)).to_numpy()
    mkey = (mols_t.dataset.astype(str) + "::" + mols_t.molecule_id.astype(str)).to_numpy()
    scored_mol = pd.Series(scored).groupby(group).all().reindex(mkey).fillna(False).to_numpy(bool)
    masks = build_slice_masks(mols_t, tier="dev04")
    rr = {}
    for n, x in cos.items():
        v = np.where(np.isfinite(x), x, -np.inf)
        df = pd.DataFrame({"g": group, "v": v, "a": is_ans})
        av = df[df.a].groupby("g").v.max()
        df["av"] = df.g.map(av)
        place = df[~df.a & (df.v >= df.av)].groupby("g").size().reindex(av.index, fill_value=0) + 1
        r = pd.Series(np.where(np.isfinite(av.to_numpy()) & (place.to_numpy() <= 25), 1.0 / place.to_numpy(), 0.0), index=av.index)
        rr[n] = r.reindex(mkey).to_numpy()
    out: dict[str, Any] = {}
    for sl in SLICES_READ:
        m = masks[sl] & scored_mol
        if not m.any():
            continue
        row = {"molecules": int(m.sum()), **{n: round(float(np.nanmean(rr[n][m])), 4) for n in rr}}
        for n in rr:
            if n == "b":
                continue
            d = rr[n][m] - rr["b"][m]
            d = d[np.isfinite(d)]
            bs = np.random.default_rng(0).choice(d, size=(2000, len(d)), replace=True).mean(1) if len(d) else np.zeros(1)
            row[f"{n}_minus_b"] = {"diff": round(float(d.mean()), 4) if len(d) else None,
                                   "ci95": [round(float(np.quantile(bs, 0.025)), 4), round(float(np.quantile(bs, 0.975)), 4)],
                                   "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
        out[sl] = row
    return out


def copy_cube(dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    for p in DEV04_CUBE.rglob("*"):
        rel = p.relative_to(DEV04_CUBE)
        if p.is_dir():
            (dst / rel).mkdir(parents=True, exist_ok=True)
        else:
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dst / rel)


def run_judge(cube: Path, channel: str, out_json: Path, *, no_log: bool) -> dict[str, Any]:
    rc = [[channel, c] for c in ENS4_COLS]
    cmd = [sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "cube", "--cube", str(cube), "--tier", "dev04",
           "--baseline", "wave_d_s4_t1a", "--preset", "wave_d_s4_t1a", "--modes", ",".join(MODES), "--track", "track3",
           "--override", f"ranker_cols={json.dumps(rc)}", "--override", f"name={EXP}_{channel}", "--out-json", str(out_json)]
    if no_log:
        cmd.append("--no-log")
    log("  judge: " + " ".join(cmd[2:]))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        raise RuntimeError(f"judge failed for {channel}: {r.stderr[-3000:]}")
    return json.loads(out_json.read_text())


# ------------------------------------------------------------------------------------------------------- the decision


def _diff(r: dict[str, Any] | None) -> float | None:
    if not r or r.get("diff") is None:
        return None
    return float(r["diff"])


def gate_checks(report: dict[str, Any], verdict: str | None) -> dict[str, bool]:
    """DECISION's thresholds on one judge report (noref). A missing slice fails its check."""
    rep = report.get(DECISION["mode_for_gate"]) or {}
    cho, chno, env, tims = (rep.get(s) for s in ("np_cho", "np_chno", "enveda_0_4", "timsbench"))
    d_cho, d_chno, d_env, d_tims = (_diff(x) for x in (cho, chno, env, tims))
    return {
        "judge_keep": verdict == DECISION["judge_verdict_required"],
        "np_cho_gain": d_cho is not None and d_cho >= DECISION["np_cho_min_gain"] and float(cho["ci95"][0]) > DECISION["np_cho_ci_low_above"],
        "np_chno_no_fall": d_chno is not None and d_chno >= DECISION["np_chno_min"],
        "enveda_no_fall": d_env is not None and d_env >= 0.0,
        "timsbench_no_fall": d_tims is not None and d_tims >= 0.0,
    }


def control_reads_zero(report: dict[str, Any]) -> bool:
    rep = report.get(DECISION["mode_for_gate"]) or {}
    present = [s for s in SLICES_READ if s in rep]
    return bool(present) and all(_diff(rep[s]) == 0.0 for s in present)


def apply_decision(res: dict[str, Any], control: dict[str, Any], health: dict[str, Any]) -> dict[str, Any]:
    checks = {"control_reads_zero": control_reads_zero(control["report"]),
              "health_ok": not health["ssl"]["problems"],
              **gate_checks(res["report"], res.get("verdict"))}
    return {"checks": checks, "track3_gate": all(checks.values()), "verdict_judge": res.get("verdict")}


def attribution(cube: Path, primary_pass: bool, b0_health: dict[str, Any]) -> dict[str, Any]:
    from pipeline.evaluation import judge as J
    spec0 = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube)
    need = set(J.needed_channels_for_spec(spec0)) | {"tssl_ssl", "tssl_b0"}
    _, molecules, base, channels = DC.load_cube(cube, channels=sorted(need))
    pm = {a: J.score_arrangement_on_cube(molecules, base, channels, dict(spec0, ranker_cols=[[a, c] for c in ENS4_COLS]),
                                         tier="dev04", modes=MODES, cube_dir=cube) for a in ("tssl_b0", "tssl_ssl")}
    rep = J.compare_per_molecule(molecules, pm["tssl_b0"], pm["tssl_ssl"], tier="dev04", modes=MODES)
    verdict, reasons = J.decide_verdict(rep, tier="dev04")
    cho = (rep.get("noref") or {}).get("np_cho")
    readable = not b0_health["problems"]
    credited = bool(readable and primary_pass and _diff(cho) is not None and _diff(cho) > 0 and float(cho["ci95"][0]) > 0)
    return {"rule": ATTRIBUTION, "readable": readable, "b0_problems": b0_health["problems"], "verdict_ssl_vs_b0": verdict,
            "reasons": reasons, "stage_a_credited": credited,
            "slices": {m: {s: (rep.get(m) or {}).get(s) for s in SLICES_READ} for m in MODES}}


# ------------------------------------------------------------------------- the second reading: spectral weights refit
# The functions below are #17's (pipeline/results/track3_prepool_multispec/eval_prepool_cube.py on main), with the
# experiment's names and work folder changed and the missing-slice rule of gate_checks above; the protocol is the same.


def refit_inputs(molecules: pd.DataFrame, base: pd.DataFrame, channels: dict[str, pd.DataFrame], spec: dict[str, Any],
                 cube_dir: Path) -> dict[str, Any]:
    from pipeline.evaluation import judge as J
    from pipeline.isomer_rank import combiner as CMB
    from pipeline.isomer_rank import spectral_combiner_v2 as scv2
    if str(spec.get("ranker_combine", "zscore_mean")) != "zscore_mean" or spec.get("aprior_col") or float(spec.get("aprior_weight") or 0.0) != 0.0:
        raise ValueError("the refit reading supports the wave_d_s4_t1a arrangement only (zscore_mean ranker, no aprior)")
    w_ship = CMB.resolve(spec.get("weight_set", J.ENS4_WEIGHT_SET))
    a_w, b_w, c_w, f_w = (float(w_ship[k]) for k in ("a", "b", "c", "f"))
    floor = spec.get("loss_weight_floor", 0.0)
    l_w = max(float(floor), float(w_ship["l"])) if floor is not None else float(w_ship["l"])
    an_w = float(w_ship["an"])
    cfg, _ = scv2.load_config(J._resolve_combiner_path(spec.get("combiner_json", str(J.DEFAULT_COMBINER_V2)), cube_dir=cube_dir))
    if "frag_loss_ana" in cfg["channels"] or tuple(cfg["channels"]) != REFIT_CHANNELS or cfg["family"] != "linear_vp":
        raise ValueError(f"unexpected combiner: {cfg['family']} {cfg['channels']}")
    rk_parts = [J._resolve_col(channels, base, r) for r in spec["ranker_cols"]]
    gl_full, f1_full, f2_full, ic_full = (J._resolve_col(channels, base, spec.get(k)) for k in ("glacier_col", "flare_v1_col", "flare_v2_col", "iceberg_col"))
    use_f3, use_fv2 = bool(spec.get("use_fix3_formula", True)), bool(spec.get("use_frag_v2", True))
    mids = molecules["molecule_id"].astype(str)
    if mids.duplicated().any():
        raise ValueError("molecule_id is not unique across the cube's datasets")
    pos = {m: i for i, m in enumerate(mids)}
    fold_of = dict(zip(mids, molecules["fold"].astype(str)))
    regime_of = dict(zip(mids, molecules["regime"].astype(str)))
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("mol", "ranker", "glacier", "flare_v1", "flare_v2", "iceberg", "anchor", "spectral", "offset", "answer")}
    total = np.full(len(base), np.nan)
    ds_col = base["dataset"].astype(str).to_numpy()
    nz = lambda x: np.nan_to_num(np.asarray(x, np.float64), nan=0.0)  # noqa: E731
    for ds in DC.DEV_DATASETS:
        idx = np.flatnonzero(ds_col == ds)
        if not len(idx):
            continue
        sub = base.iloc[idx]
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        short = np.flatnonzero(sub["in_shortlist"].to_numpy(dtype=bool))
        prior = nz(sub["prior"])
        fllr = nz(sub["formula_llr_fix3" if use_f3 else "formula_llr_legacy"])
        frag = nz(sub["raw_frag_v2" if use_fv2 else "raw_frag_water"])
        loss = nz(sub["raw_loss_v2" if use_fv2 else "raw_loss"])
        ana = nz(sub["raw_ana"])
        valid = np.array([fold_of[m] != "external_check" for m in mols], dtype=bool)
        rk = J._combine_ranker_parts([p[idx] for p in rk_parts], mol_arr, len(mols), "zscore_mean", valid_mol_mask=valid)
        gl, f1, f2, ic = gl_full[idx], f1_full[idx], f2_full[idx], ic_full[idx]
        regimes = [regime_of[m] for m in mols]
        fla = f_w * frag + l_w * loss + an_w * ana
        anchor = b_w * np.nan_to_num(rk[short], nan=0.0) + np.where(np.isfinite(gl[short]), c_w * gl[short], 0.0)
        chan = {"ranker": rk[short], "glacier": gl[short], "flare_v1": f1[short], "flare_v2": f2[short], "iceberg": ic[short]}
        sp, _ = scv2.apply_combiner(cfg, mol_arr, short, len(mols), chan, anchor, regimes)
        tot = prior + a_w * fllr + b_w * np.nan_to_num(rk, nan=0.0)
        tot[short] = prior[short] + a_w * fllr[short] + (fla[short] + sp)
        total[idx] = tot
        gmol = np.array([pos[m] for m in mols], np.int64)
        parts["mol"].append(gmol[mol_arr[short]])
        for k, v in chan.items():
            parts[k].append(v)
        parts["anchor"].append(anchor)
        parts["spectral"].append(sp)
        parts["offset"].append(prior[short] + a_w * fllr[short] + fla[short])
        parts["answer"].append(sub["is_answer"].to_numpy(dtype=bool)[short])
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out.update({"n_mol": len(molecules), "regimes": [regime_of[m] for m in mids], "total": total, "cfg": cfg})
    return out


def refit_masks(molecules: pd.DataFrame, base: pd.DataFrame, held_out14: set[str]) -> dict[str, Any]:
    fold = molecules["fold"].astype(str).to_numpy()
    dev = np.isin(fold, REFIT_FOLDS)
    ans = base.loc[base["is_answer"].to_numpy(dtype=bool), ["molecule_id", "key"]]
    hit = set(ans.loc[ans["key"].astype(str).str[:14].isin(held_out14), "molecule_id"].astype(str))
    held = molecules["molecule_id"].astype(str).isin(hit).to_numpy()
    is_np = molecules["dataset"].astype(str).isin(DC.NP_DATASETS).to_numpy()
    train_ok = dev & ~held
    n_np, n_other = max(int((train_ok & is_np).sum()), 1), max(int((train_ok & ~is_np).sum()), 1)
    weight = np.where(train_ok, np.where(is_np, REFIT_NP_SHARE / n_np, (1.0 - REFIT_NP_SHARE) / n_other), 0.0)
    return {"fold": fold, "dev": dev, "held_out": held, "train_ok": train_ok, "weight": weight, "held_out_molecules": int(held.sum())}


def refit_fold(inp: dict[str, Any], target: np.ndarray, masks: dict[str, Any], train: np.ndarray) -> dict[str, Any]:
    from pipeline.isomer_rank import spectral_combiner_v2 as scv2
    shipped = inp["cfg"]
    train = np.asarray(train, bool) & masks["train_ok"]
    ch = {k: inp[k] for k in (*REFIT_CHANNELS, "iceberg")}
    cfg = scv2.fit_combiner_v2(
        inp["mol"], inp["n_mol"], list(REFIT_CHANNELS), ch, target, inp["offset"], inp["answer"], inp["regimes"], train,
        family="linear_vp", mol_sample_weights=masks["weight"],
        iceberg_backfill_into_glacier=bool(shipped["iceberg_backfill_into_glacier"]), iceberg_backfill_scale=float(shipped["iceberg_backfill_scale"]),
        flare_mode=shipped["flare_mode"], flare_v1_adduct_weights=shipped["flare_v1_adduct_weights"], flare_v2_adduct_weights=shipped["flare_v2_adduct_weights"],
        provenance=dict(shipped.get("provenance") or {}, refit=f"{EXP} {REFIT['name']}", train_molecules=int(train.sum())))
    if any(float(v) < 0.0 for v in cfg["global_weights"].values()) or float(cfg["aprior_weight"]) != 0.0:
        raise RuntimeError(f"refit broke a bound: {cfg['global_weights']} aprior {cfg['aprior_weight']}")
    return cfg


def refit_spread(cfg: dict[str, Any], inp: dict[str, Any], target: np.ndarray, mol_mask: np.ndarray) -> dict[str, float]:
    from pipeline.isomer_rank import spectral_combiner_v2 as scv2
    n_short = len(inp["mol"])
    ch = {k: inp[k] for k in (*REFIT_CHANNELS, "iceberg")}
    sp, _ = scv2.apply_combiner(cfg, inp["mol"], np.arange(n_short, dtype=np.int64), inp["n_mol"], ch, inp["anchor"], inp["regimes"])
    s_new = scv2.mean_within_mol_std(sp, inp["mol"], inp["n_mol"], valid_mol_mask=mol_mask)
    s_ref = scv2.mean_within_mol_std(target, inp["mol"], inp["n_mol"], valid_mol_mask=mol_mask)
    return {"std_refit": round(float(s_new), 6), "std_frozen": round(float(s_ref), 6), "shrinkage_pct": round(100.0 * (1.0 - s_new / s_ref), 6)}


def refit_arm(molecules, base, channels, spec, cube_dir: Path, target, masks, out_dir: Path, *, inp=None, score=None):
    from pipeline.evaluation import judge as J
    from pipeline.isomer_rank import spectral_combiner_v2 as scv2
    if score is None:
        score = lambda sp_: J.score_arrangement_on_cube(molecules, base, channels, sp_, tier="dev04", modes=MODES, cube_dir=cube_dir)  # noqa: E731
    inp = refit_inputs(molecules, base, channels, spec, cube_dir) if inp is None else inp
    out_dir.mkdir(parents=True, exist_ok=True)
    mids = molecules["molecule_id"].astype(str).to_numpy()
    cols = [f"{k}_{m}" for m in MODES for k in ("place", "rr")]
    oof = pd.DataFrame({"molecule_id": mids})
    for c in cols:
        oof[c] = np.nan
    info: dict[str, Any] = {"folds": {}}
    for f in (*REFIT_FOLDS, "all"):
        train = masks["dev"] & (masks["fold"] != f)
        cfg = refit_fold(inp, target, masks, train)
        path = out_dir / f"combiner_fold_{f}.json"
        sha = scv2.save_config(cfg, path)
        pm = score(dict(spec, combiner_json=str(path))).set_index("molecule_id").reindex(mids)
        take = (masks["fold"] == f) if f != "all" else ~masks["dev"]
        for c in cols:
            oof.loc[take, c] = pm[c].to_numpy()[take]
        held = (masks["fold"] == f) if f != "all" else masks["dev"]
        info["folds"][f] = {"weights": {k: round(float(v), 6) for k, v in cfg["global_weights"].items()},
                            "global_renorm": round(float(cfg["global_renorm"]), 6), "train_molecules": int((train & masks["train_ok"]).sum()),
                            "scored_molecules": int(take.sum()), "config": str(path), "config_sha256": sha,
                            "spread_train": refit_spread(cfg, inp, target, train & masks["train_ok"]),
                            "spread_held_out": refit_spread(cfg, inp, target, held)}
    info["mean_oof_weights"] = {k: round(float(np.mean([info["folds"][f]["weights"][k] for f in REFIT_FOLDS])), 6) for k in REFIT_CHANNELS}
    info["shipped_weights"] = {k: round(float(v), 6) for k, v in inp["cfg"]["global_weights"].items()}
    return oof, info


def refit_reading(cube: Path, work: Path, health: dict[str, Any], *, no_log: bool, record_path: Path) -> dict[str, Any]:
    """REFIT: WITH (tssl_ssl) against WITHOUT (ranker_ens4), both refit out of fold; the control (tssl_control) must
    equal WITHOUT."""
    from pipeline.evaluation import judge as J
    from pipeline.evaluation.identity import load_protected
    man = json.loads((cube / "manifest.json").read_text())
    spec0 = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube)
    arms = {"without": "ranker_ens4", "with": "tssl_ssl", "control": "tssl_control"}
    need = set(J.needed_channels_for_spec(spec0)) | set(arms.values())
    _, molecules, base, channels = DC.load_cube(cube, channels=sorted(need))
    frozen = J._load_frozen_baseline(cube, man, "wave_d_s4_t1a")
    if frozen is None:
        raise RuntimeError("the cube has no frozen wave_d_s4_t1a baseline")
    held14 = {str(k)[:14] for k in load_protected(ROOT / "legacy-pipeline" / "benchmark" / "frozen")["keys"]}
    masks = refit_masks(molecules, base, held14)
    specs = {a: dict(spec0, ranker_cols=[[ch, c] for c in ENS4_COLS]) for a, ch in arms.items()}
    inputs = {a: refit_inputs(molecules, base, channels, specs[a], cube) for a in arms}
    target = inputs["without"]["spectral"]
    pms: dict[str, pd.DataFrame] = {}
    infos: dict[str, Any] = {}
    for a in arms:
        log(f"  refit reading: arm {a} ({arms[a]})")
        pms[a], infos[a] = refit_arm(molecules, base, channels, specs[a], cube, target, masks, work / "refit" / a, inp=inputs[a])
    cols = [c for c in pms["without"].columns if c != "molecule_id"]
    control_equal = all(np.array_equal(pms["control"][c].to_numpy(), pms["without"][c].to_numpy(), equal_nan=True) for c in cols)
    rep = J.compare_per_molecule(molecules, pms["without"], pms["with"], tier="dev04", modes=MODES)
    verdict, reasons = J.decide_verdict(rep, tier="dev04")
    rep_with_frozen = J.compare_per_molecule(molecules, frozen, pms["with"], tier="dev04", modes=MODES)
    rep_without_frozen = J.compare_per_molecule(molecules, frozen, pms["without"], tier="dev04", modes=MODES)
    env_s, tims_s = (_diff((rep_with_frozen.get("noref") or {}).get(s)) for s in ("enveda_0_4", "timsbench"))
    checks = {"control_equals_without": control_equal, "health_ok": not health["ssl"]["problems"],
              **gate_checks(rep, verdict),
              "enveda_no_fall_vs_shipped": env_s is not None and env_s >= 0.0,
              "timsbench_no_fall_vs_shipped": tims_s is not None and tims_s >= 0.0}
    for a, pm in pms.items():
        pq.write_table(pa.Table.from_pandas(pm, preserve_index=False), work / "refit" / f"per_molecule_{a}.parquet")
    rec = {"mode": "cube_oof_refit", "tier": "dev04", "baseline": "refit without the new ranker term", "candidate": f"{EXP}_tssl_ssl_refit",
           "refit_rule": REFIT, "verdict": verdict, "reasons": reasons, "checks": checks,
           "held_out_list_molecules_in_cube": masks["held_out_molecules"],
           "report": rep, "report_with_vs_shipped": rep_with_frozen, "report_without_vs_shipped": rep_without_frozen,
           "arms": {a: {"channel": arms[a], **infos[a]} for a in arms}, "casmi_files_read": 0,
           "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if not no_log:
        nr = rep.get("noref", {})
        J._log_to_swarm(branch=BRANCH, track="track3", profile=f"{EXP}_tssl_ssl_refit_oof", verdict=verdict,
                        summary=(f"[dev04 refit OOF] with vs without: NP04={nr.get('np_0_4', {}).get('diff', 0):+.4f}, "
                                 f"Env={nr.get('enveda_0_4', {}).get('diff', 0):+.4f}, CHO={nr.get('np_cho', {}).get('diff', 0):+.4f}"),
                        metrics={"tier": "dev04", "np04_noref_diff": nr.get("np_0_4", {}).get("diff"), "enveda_noref_diff": nr.get("enveda_0_4", {}).get("diff")},
                        artifact=str(record_path))
    return rec


# -------------------------------------------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("parity", "run"))
    ap.add_argument("--ssl", type=Path, default=DEFAULT_CKPTS["ssl"])
    ap.add_argument("--b0", type=Path, default=DEFAULT_CKPTS["b0"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--max-molecules", type=int, default=0, help="parity and smoke: at most this many molecules per dataset")
    ap.add_argument("--datasets", default="", help="parity: a comma-separated subset of the cube's datasets")
    ap.add_argument("--no-log", action="store_true", help="do not log the variants' judge runs in the swarm's ledger")
    ap.add_argument("--smoke", action="store_true", help="CPU smoke run: few molecules, unhealthy checkpoints recorded, no ledger, records under build/")
    a = ap.parse_args(argv)
    if a.threads > 4 or a.processes > 4:
        raise SystemExit("at most 4 threads and 4 processes")
    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
    work = WORK / ("smoke" if a.smoke else "full")
    rec_dir = work / "records" if a.smoke else RESULTS
    no_log = a.no_log or a.smoke
    work.mkdir(parents=True, exist_ok=True)
    _, _, base, ens4 = load_cube_parts()
    if a.cmd == "parity":
        cos, scored, st = score_cube({}, a.threads, a.processes, max_molecules=a.max_molecules,
                                     datasets=[d for d in a.datasets.split(",") if d] or None)
        rec = {"parity": parity(cos["b"], ens4, scored, base), "scoring": st, "max_molecules": a.max_molecules,
               "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        write_json((work if a.max_molecules or a.datasets else RESULTS) / "parity_ranker_b.json", rec)
        print(json.dumps(rec["parity"], indent=1))
        return 0 if rec["parity"]["all_within_tolerance"] else 1
    health = {"ssl": check_checkpoint(a.ssl, "ssl", allow_unhealthy=a.smoke), "b0": check_checkpoint(a.b0, "b0", allow_unhealthy=True)}
    log(f"checkpoints: { {k: (v['sha256'][:12], v['ok'], v['problems']) for k, v in health.items()} }")
    cos, scored, st = score_cube({"ssl": a.ssl, "b0": a.b0}, a.threads, a.processes, max_molecules=a.max_molecules if a.smoke else 0)
    par = parity(cos["b"], ens4, scored, base)
    log(f"parity of ranker B through this path: within {PARITY_TOL:g}: {par['all_within_tolerance']} (bit-exact: {par['all_bit_exact']})")
    if not par["all_within_tolerance"]:
        raise SystemExit(f"ranker B through this path does not reproduce the cube's cos_B_ema: {par}")
    scales = scale_record(ens4, cos, scored, base)
    own = own_mrr(cos, scored, base)
    log(f"each checkpoint's own MRR@25 (reported, not a gate) on np_cho: {own.get('np_cho')}")
    cube = work / "dev04_cube_tssl"
    copy_cube(cube)
    for name, ch in make_channels(ens4, cos, scored).items():
        p_ch = work / f"chan_{name}.parquet"
        pq.write_table(pa.Table.from_pandas(ch, preserve_index=False), p_ch)
        DC.register_channel(cube, name, p_ch, source=f"{EXP} ({name})")
    control = run_judge(cube, "tssl_control", work / "judge_control.json", no_log=True)
    res = run_judge(cube, "tssl_ssl", work / "judge_primary.json", no_log=no_log)
    b0 = run_judge(cube, "tssl_b0", work / "judge_b0.json", no_log=no_log)
    for src, dst in (("judge_control.json", "judge_cube_dev04_control.json"), ("judge_primary.json", "judge_cube_dev04.json"),
                     ("judge_b0.json", "judge_cube_dev04_b0.json")):
        rec_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / src, rec_dir / dst)
    dec = apply_decision(res, control, health)
    log(f"primary (locked weights): verdict {res.get('verdict')}; Track 3 gate {'PASS' if dec['track3_gate'] else 'FAIL'}: {dec['checks']}")
    att = attribution(cube, dec["track3_gate"], health["b0"])
    log(f"attribution (ssl against b0): {att['verdict_ssl_vs_b0']}; Stage A credited: {att['stage_a_credited']}")
    log("second reading: the spectral weights refit out of fold")
    refit = refit_reading(cube, work, health, no_log=no_log, record_path=rec_dir / "judge_cube_dev04_refit.json")
    write_json(rec_dir / "judge_cube_dev04_refit.json", refit)
    pick = lambda rep: {m: {s: (rep.get(m) or {}).get(s) for s in SLICES_READ} for m in MODES}  # noqa: E731
    rec = {"experiment": EXP, "smoke": a.smoke, "decision_rule": DECISION, "attribution_rule": ATTRIBUTION, "refit_rule": REFIT,
           "checkpoints": health, "parity_ranker_b": par, "scoring": st, "score_scales": scales, "own_mrr25_reported": own, "decision": dec,
           "side_by_side": {
               "primary_locked_weights": {"comparison": "tssl_ssl against the frozen wave_d_s4_t1a (combiner and priors frozen)",
                                          "verdict": res.get("verdict"), "checks": dec["checks"], "track3_gate": dec["track3_gate"], "slices": pick(res["report"])},
               "second_refit_out_of_fold": {"comparison": "tssl_ssl refit against ranker_ens4 refit, both out of fold the same way",
                                            "verdict": refit["verdict"], "checks": refit["checks"], "slices": pick(refit["report"]),
                                            "with_vs_shipped": pick(refit["report_with_vs_shipped"]),
                                            "without_vs_shipped": pick(refit["report_without_vs_shipped"]),
                                            "mean_oof_weights": {x: refit["arms"][x]["mean_oof_weights"] for x in ("with", "without")},
                                            "shipped_weights": refit["arms"]["without"]["shipped_weights"]}},
           "b0_locked_weights": {"verdict": b0.get("verdict"), "slices": pick(b0["report"])},
           "attribution": att, "casmi_files_read": 0, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json(rec_dir / "eval_dev04.json", rec)
    log(f"second reading (refit): verdict {refit['verdict']}; checks {refit['checks']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
