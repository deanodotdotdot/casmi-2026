"""Phase 2 of Deep Research Idea #19: Reach v2 `live` pool against `live` + `mmp_edit` v2 rows, on the frozen harness.

The harness is `pipeline/results/track2_reach_v3_placement/run_phase2_eval.py` at commit 6cf292aa of branch
`exp-w5-reach-v3-placement`, in a detached read-only checkout. This driver puts that checkout's root first on
`sys.path` (the harness needs that commit's `local_isomer_reranker.py` and `deep_reach_stage.py`), loads the
harness by path, and points `EVAL_DIR` and `RECORD_DIR` at this worktree. It copies no harness code and writes
nothing there. Run it with `-B` (no bytecode files in the harness checkout).

  run   1. check the harness checkout (commit, clean tree, no build/); load the installed cache and ours
           (`score_inputs(..., require_manifest=True)`); check that every installed pair maps to the same
           combiner-scale values from our cache as from the installed one
        2. baseline `live_v1_reachv2`: installed cache, pool `live`, schema v1, 5-fold OOF specialist,
           `REACH_V2_POLICY`
        3. variants on our cache, each with the v2 rows added to the MMP slot (`phase2_cache.py`), the same
           schema, OOF refit and policy:
             `live_mmpv2_v1_reachv2`    k = 8 (the decision)
             `live_mmpv2x_v1_reachv2`   k = 8 without the two-SMILES pairs (sensitivity reading (b))
             `live_mmpv2k4_v1_reachv2`  k = 4 (reported for information, not gated)
           and sensitivity reading (a): the k = 8 per-molecule results with no credit for the v2 rows of the
           answer molecules among the two-SMILES pairs (each reciprocal rank capped at the baseline's)
        4. checks: molecules without a v2 row give the baseline's exact features; no v2 row is lost for want
           of a finite Stage-2 score (the harness skips such a pair without a message; the count must be 0)
        5. per-molecule frames, paired tables (variant - baseline, 95% bootstrap intervals) on every slice and
           on the molecules the ranker never saw, place-1 losses, answers entering and leaving the first 25
           places, v2 admissions and rescues
        6. ranked dirs and `judge.py lao --tier dev04` (noref, twins; logged to the swarm ledger) for the
           baseline and the k = 8 variant, and `judge.py dirs` (Condition A; not logged) for the k = 8 variant
        7. the verdict by the rule written in README.md before the scores existed (`decide`)
Writes `phase2_report.json` and the judge records into this folder, and the ranked dirs and per-molecule tables
into `build/track2_mmp_edit_v2/phase2/`. 0 CU; no CASMI file is read (the harness enforces the lock).

`--dry-run --cache DIR --out DIR` runs steps 1 to 5 and 7 on a cache of made-up scores (`phase2_cache.py build
--dry-run`) to test the plumbing: no judge, nothing written into this folder or the Phase 2 folders.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

THREADS = "4"
if __name__ == "__main__":       # cap BLAS and OpenMP threads before numpy loads (at most 4 processes' worth)
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_k, THREADS)

import numpy as np
import pandas as pd

HARNESS_ROOT = Path("/home/dean/mass-spec-harness-reach-v3-6cf292aa")
HARNESS_COMMIT = "6cf292aa29ba2a6a801eb2a25729e44644c0a61b"
HARNESS_FILE = HARNESS_ROOT / "pipeline" / "results" / "track2_reach_v3_placement" / "run_phase2_eval.py"
RES = Path(__file__).resolve().parent
WT = RES.parents[2]
P2 = WT / "build" / "track2_mmp_edit_v2" / "phase2"
CACHE = WT / "build" / "track2_mmp_edit_v2" / "phase2_cache"
SCHEMA = "v1"
BASELINE = "live_v1_reachv2"
# name -> (pool name, MMP slot pool key, MMP slot file); the files come from `phase2_cache.VARIANT_FILES`.
VARIANTS: dict[str, tuple[str, str, str]] = {
    "live_mmpv2_v1_reachv2": ("live_mmpv2", "mmp_live_v2", "mmp_live_v2_gen_v1"),
    "live_mmpv2x_v1_reachv2": ("live_mmpv2x", "mmp_live_v2x", "mmp_live_v2x_gen_v1"),
    "live_mmpv2k4_v1_reachv2": ("live_mmpv2k4", "mmp_live_v2k4", "mmp_live_v2k4_gen_v1"),
}
MAIN = "live_mmpv2_v1_reachv2"
SENS_B = "live_mmpv2x_v1_reachv2"
SMALL_K = "live_mmpv2k4_v1_reachv2"
SENS_A = "live_mmpv2_v1_reachv2_no_credit_two_smiles_answers"
REPORT_SLICES = ("np_annotated", "np_0_4", "enveda_0_4", "timsbench", "np_cho", "dev_pubchem_only", "dev_0_4")
CUT = 25


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str, cwd: Path) -> str:
    return subprocess.check_output(["git", "--no-optional-locks", "-C", str(cwd), *args], text=True).strip()


# --------------------------------------------------------------------------- pure functions (unit-tested)

def in_top(pl: np.ndarray, cut: int = CUT) -> np.ndarray:
    pl = np.asarray(pl, dtype=np.float64)
    return np.isfinite(pl) & (pl <= cut)


def enter_leave(fb: pd.DataFrame, fv: pd.DataFrame, masks: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Per slice and condition: answers that enter the first 25 places (variant yes, baseline no) and leave them."""
    out: dict[str, Any] = {}
    for s in REPORT_SLICES:
        m = np.asarray(masks[s], dtype=bool)
        row: dict[str, int] = {}
        for cond, col in (("A", "plA"), ("B", "plB")):
            b = in_top(fb[col].to_numpy())[m]
            v = in_top(fv[col].to_numpy())[m]
            row[f"{cond}_enter"] = int((v & ~b).sum())
            row[f"{cond}_leave"] = int((b & ~v).sum())
        out[s] = row
    return out


def no_credit(fb: pd.DataFrame, fv: pd.DataFrame, mids: Sequence[str]) -> pd.DataFrame:
    """The variant's frame with no credit for `mids`: each reciprocal rank capped at the baseline's (a harm stays).

    H and Net@25% are recomputed as the harness does (`H = rrA - rr_base`, `net25 = 0.75 H + 0.25 rrB`)."""
    out = fv.copy()
    sel = out["molecule_id"].astype(str).isin(set(map(str, mids))).to_numpy()
    if not sel.any():
        return out
    if not (fb["molecule_id"].astype(str).to_numpy() == out["molecule_id"].astype(str).to_numpy()).all():
        raise ValueError("baseline and variant frames are not aligned")
    for rr, pl in (("rrA", "plA"), ("rrB", "plB")):
        better = sel & (out[rr].to_numpy() > fb[rr].to_numpy())
        out.loc[better, rr] = fb.loc[better, rr].to_numpy()
        out.loc[better, pl] = fb.loc[better, pl].to_numpy()
    out.loc[sel, "H"] = out.loc[sel, "rrA"].to_numpy() - out.loc[sel, "rr_base"].to_numpy()
    out.loc[sel, "net25"] = 0.75 * out.loc[sel, "H"].to_numpy() + 0.25 * out.loc[sel, "rrB"].to_numpy()
    return out


def place1(fb: pd.DataFrame, fv: pd.DataFrame, masks: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Molecules whose answer leaves place 1 in Condition A: against the Reach v2 baseline and the frozen cube."""
    out = {}
    for s in REPORT_SLICES:
        m = np.asarray(masks[s], dtype=bool)
        pv = fv["plA"].to_numpy()[m]
        pb = fb["plA"].to_numpy()[m]
        pf = fv["pl_base"].to_numpy()[m]
        out[s] = {"n": int(m.sum()),
                  "lost_vs_reach_v2": int(((pb == 1) & (pv != 1)).sum()),
                  "gained_vs_reach_v2": int(((pb != 1) & (pv == 1)).sum()),
                  "lost_vs_frozen_base": int(((pf == 1) & (pv != 1)).sum())}
    return out


def _pt(paired: Mapping[str, Any], s: str) -> tuple[float, list[float]]:
    r = paired[s]
    return float(r["delta_net25"]), [float(x) for x in r["delta_net25_ci95"]]


def keep_conditions(paired: Mapping[str, Mapping[str, Any]]) -> dict[str, bool]:
    """KEEP conditions 5 to 7 of the README's rule on one reading ({mode: paired table})."""
    d_n, ci_n = _pt(paired["noref"], "np_annotated")
    d_t, _ = _pt(paired["twins"], "np_annotated")
    return {
        "5_np_annotated_noref_above_zero_with_interval_and_twins_not_below": d_n > 0 and ci_n[0] > 0 and d_t >= 0,
        "6_enveda_and_timsbench_not_below_zero_both_modes": all(
            _pt(paired[m], s)[0] >= 0 for m in ("noref", "twins") for s in ("enveda_0_4", "timsbench")),
        "7_dev_pubchem_only_noref_not_below_zero": _pt(paired["noref"], "dev_pubchem_only")[0] >= 0,
    }


def decide(rep: Mapping[str, Any]) -> dict[str, Any]:
    """The verdict by the rule of README.md, section "Phase 2: the decision rule" (written before the scores).

    `rep` holds, for the k = 8 variant: `valid` (the checks of step 4 and the score parity), `paired` ({mode:
    table}), `place1` ({mode: table}), `judge` ({"lao_noref", "lao_twins": {"verdict", "H_top1_dev_0_4"}} or
    None when skipped), the sensitivity readings `paired_sens_a` and `paired_sens_b`, and `paired_unseen`."""
    if not rep.get("valid", False):
        return {"verdict": "NO VERDICT", "why": "a check of the run failed", "drop": {}, "keep": {}}
    p = rep["paired"]
    j = rep.get("judge")
    drop = {
        "1_place1_loss": any(rep["place1"][m]["dev_0_4"]["lost_vs_reach_v2"] > 0 for m in ("noref", "twins"))
        or (j is not None and any(abs(float(j[f"lao_{m}"]["H_top1_dev_0_4"])) > 0 for m in ("noref", "twins"))),
        "2_judge_lao_not_keep": None if j is None else any(j[f"lao_{m}"]["verdict"] != "KEEP" for m in ("noref", "twins")),
        "3_condition_a_harm": (
            (p["noref"]["np_0_4"]["delta_H"] < -0.0005 and p["noref"]["np_0_4"]["delta_H_ci95"][1] < 0)
            or any(p["noref"][s]["delta_H"] < -0.005 and p["noref"][s]["delta_H_ci95"][1] < 0
                   for s in ("enveda_0_4", "dev_pubchem_only"))),
        "4_np_annotated_noref_not_above_zero": _pt(p["noref"], "np_annotated")[0] <= 0,
    }
    keep = dict(keep_conditions(p))
    for tag, key in (("a", "paired_sens_a"), ("b", "paired_sens_b")):
        keep[f"8{tag}_conditions_5_to_7_hold_in_sensitivity_reading_{tag}"] = all(keep_conditions(rep[key]).values())
    # condition 9 does not apply when no np_0_4 molecule is a never-seen one (the slice is then empty)
    pu = rep["paired_unseen"]["noref"]
    keep["9_np_0_4_never_seen_noref_not_below_zero"] = ("np_0_4" not in pu) or _pt(pu, "np_0_4")[0] >= 0
    if j is None:
        return {"verdict": "NO VERDICT", "why": "the judge was skipped", "drop": drop, "keep": keep}
    if any(bool(v) for v in drop.values()):
        verdict = "DROP"
    elif all(keep.values()):
        verdict = "KEEP"
    else:
        verdict = "INCONCLUSIVE"
    return {"verdict": verdict, "drop": drop, "keep": keep}


# --------------------------------------------------------------------------- harness plumbing

def check_harness() -> dict[str, Any]:
    head = _git("rev-parse", "HEAD", cwd=HARNESS_ROOT)
    if head != HARNESS_COMMIT:
        raise SystemExit(f"harness checkout is at {head}, not {HARNESS_COMMIT}")
    dirty = _git("status", "--porcelain", "--untracked-files=all", cwd=HARNESS_ROOT)
    if dirty:
        raise SystemExit(f"harness checkout is not clean:\n{dirty}")
    if (HARNESS_ROOT / "build").exists():
        raise SystemExit(f"{HARNESS_ROOT / 'build'} exists: the harness checkout must stay read-only")
    return {"root": str(HARNESS_ROOT), "commit": head, "file": str(HARNESS_FILE.relative_to(HARNESS_ROOT)),
            "file_sha256": _sha256(HARNESS_FILE), "clean": True}


def load_harness():
    if "pipeline" in sys.modules:
        raise SystemExit("a `pipeline` package is already imported: the harness's must come first")
    sys.path.insert(0, str(HARNESS_ROOT))
    spec = importlib.util.spec_from_file_location("reach_v3_phase2_harness", HARNESS_FILE)
    R = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = R
    spec.loader.exec_module(R)
    for mod in (R.LIR, R.DRS, R.J, R.VNS, R.DC, R.CBS):
        if not Path(mod.__file__).resolve().is_relative_to(HARNESS_ROOT):
            raise SystemExit(f"{mod.__name__} was imported from {mod.__file__}, not the harness")
    return R


def v2_keys(cache: Path, datasets: Sequence[str], mode: str, fname: str) -> dict[str, dict[str, set[str]]]:
    """{cond: {molecule_id: keys}} of the v2 rows (those with `v2_pf_rank`) in one MMP slot file set."""
    out: dict[str, dict[str, set[str]]] = {"mA": {}, "mB": {}}
    for ds in datasets:
        g = json.loads((cache / f"{ds}_{mode}_{fname}.json").read_text(encoding="utf-8"))
        for cond in ("mA", "mB"):
            for mid, rows in g[cond].items():
                ks = {str(r["key"]) for r in rows if "v2_pf_rank" in r}
                if ks:
                    out[cond][str(mid)] = ks
    return out


def check_score_parity(st_inst: Mapping[str, Any], st_mine: Mapping[str, Any], datasets: Sequence[str]) -> dict[str, Any]:
    """Every installed pair must map to exactly the same combiner-scale values from our cache."""
    out = {}
    for ds in datasets:
        a = st_inst["per_ds"][ds]["smap"]
        b = st_mine["per_ds"][ds]["smap"]
        n_diff = 0
        for k, va in a.items():
            vb = b.get(k)
            if vb is None or any(not ((math.isnan(x) and math.isnan(vb[c])) or x == vb[c]) for c, x in va.items()):
                n_diff += 1
        if n_diff:
            raise SystemExit(f"[{ds}] {n_diff} installed pairs map to other values in our cache")
        out[ds] = {"installed_pairs": len(a), "our_pairs": len(b), "added_pairs": len(b) - len(a), "identical": True}
    return out


def check_items(items_b, items_v, keys: Mapping[str, Mapping[str, set[str]]]) -> dict[str, int]:
    """Molecules without a v2 row must give the baseline's exact features, and no v2 row may be lost for want of a
    finite Stage-2 score (the harness skips such a pair without a message)."""
    n_same = n_changed = n_lost = 0
    seen = set()
    for ib, iv in zip(items_b, items_v):
        if ib["molecule_id"] != iv["molecule_id"]:
            raise SystemExit("baseline and variant items are not aligned")
        mid = iv["molecule_id"]
        seen.add(mid)
        ka = keys["mA"].get(mid, set())
        kb = keys["mB"].get(mid, set())
        n_lost += len(ka - {str(g["key"]) for g in iv["novA"]}) + len(kb - {str(g["key"]) for g in iv["novB"]})
        if not ka and not kb:
            if not (np.array_equal(ib["XA"], iv["XA"]) and np.array_equal(ib["XB"], iv["XB"])):
                raise SystemExit(f"{mid}: no v2 row, but its features differ from the baseline's")
            n_same += 1
        else:
            n_changed += 1
    n_orphan = sum(len(v) for c in ("mA", "mB") for m, v in keys[c].items() if m not in seen)
    if n_lost or n_orphan:
        raise SystemExit(f"{n_lost} v2 rows have no finite Stage-2 score and {n_orphan} belong to molecules without a ranking")
    return {"molecules_unchanged": n_same, "molecules_with_v2_rows": n_changed, "v2_rows_lost": n_lost,
            "v2_rows_without_ranking": n_orphan}


def v2_effect(R, items_v, res_v, res_b, keys, mids_by_slice: Mapping[str, set[str]]) -> dict[str, Any]:
    """v2 rows admitted to the first 25 places, and the Condition B rescues they make."""
    adm_a = adm_b = 0
    mols_a: set[str] = set()
    rescues = []
    for i, it in enumerate(items_v):
        mid = it["molecule_id"]
        ka = keys["mA"].get(mid, set())
        kb = keys["mB"].get(mid, set())
        for r in res_v["admA"][i]:
            if r.get("is_generated") and int(r["rank"]) <= CUT and str(r["key"]) in ka:
                adm_a += 1
                mols_a.add(mid)
        for r in res_v["admB"][i]:
            if r.get("is_generated") and int(r["rank"]) <= CUT and str(r["key"]) in kb:
                adm_b += 1
                if str(r["key"]) in it["tkeys"]:
                    pb = res_b["plB"][i]
                    rescues.append({"molecule_id": mid, "dataset": it["dataset"], "fold": it["fold"], "place": int(r["rank"]),
                                    "key": str(r["key"]), "smiles": str(r.get("smiles", "")),
                                    "specialist_prob": round(float(r.get("specialist_prob", float("nan"))), 4),
                                    "reach_v2_place_B": None if not (math.isfinite(pb) and pb <= CUT) else int(pb)})
    by_slice = {s: {"rescues": sum(1 for r in rescues if r["molecule_id"] in sel),
                    "rescues_new_vs_reach_v2": sum(1 for r in rescues if r["molecule_id"] in sel and r["reach_v2_place_B"] is None),
                    "molecules_with_v2_admitted_A": len(mols_a & sel)}
                for s, sel in mids_by_slice.items()}
    return {"admitted_rows_A": adm_a, "admitted_rows_B": adm_b, "molecules_admitted_A": len(mols_a),
            "by_slice": by_slice, "rescues": sorted(rescues, key=lambda r: (r["dataset"], r["molecule_id"]))}


def unseen_mask(R, st) -> tuple[np.ndarray, dict[str, Any]]:
    """Molecules the ranker never saw: the judge's and the readings' rule (`trained_on` false = not in the cleaned
    table, or in a legacy dev tier), from `catalog.population` of each dev dataset."""
    from pipeline.evaluation import catalog

    mids = st["molecules"]["molecule_id"].astype(str).tolist()
    trained: dict[str, bool] = {}
    for ds in R.DC.DEV_DATASETS:
        pop = catalog.population(ds)
        t = (pop["in_cleaned_reference"].fillna(False).astype(bool) & ~pop["in_legacy_tier1"].fillna(False).astype(bool)
             & ~pop["in_legacy_tier2"].fillna(False).astype(bool))
        trained.update(dict(zip(pop["case_id"].astype(str), t.to_numpy())))
    tr = np.array([bool(trained.get(m, False)) for m in mids])
    masks = st["masks"]
    counts = {s: {"n": int(np.asarray(masks[s]).sum()), "trained_on": int((np.asarray(masks[s]) & tr).sum()),
                  "never_seen": int((np.asarray(masks[s]) & ~tr).sum())} for s in REPORT_SLICES}
    return ~tr, {"rule": "trained_on = in_cleaned_reference & ~in_legacy_tier1 & ~in_legacy_tier2", "by_slice": counts}


def judge_lao_logged(R, name: str, mode: str, record_dir: Path) -> dict[str, Any]:
    """`judge.py lao` from this worktree, logged to the swarm ledger."""
    root = R.EVAL_DIR / "variants" / name
    out_json = record_dir / f"judge_lao_{name}_{mode}_dev04.json"
    cmd = [sys.executable, "-B", "-I", str(WT / "pipeline" / "evaluation" / "judge.py"), "lao",
           "--base-a-dir", str(R.EVAL_DIR / "base_a" / mode), "--cond-a-dir", str(root / "cond_a" / mode),
           "--cond-b-dir", str(root / "cond_b" / mode), "--mode", mode, "--tier", "dev04", "--track", "track2",
           "--out-json", str(out_json)]
    subprocess.run(cmd, check=True, cwd=WT, stdout=subprocess.DEVNULL)
    rec = json.loads(out_json.read_text(encoding="utf-8"))
    return {"verdict": rec["verdict"], "reasons": rec.get("reasons"), "record": out_json.name,
            "H_top1_dev_0_4": rec["slices"]["dev_0_4"].get("H_top1"),
            **{s: rec["slices"].get(s) for s in ("np_annotated", "enveda_0_4", "dev_pubchem_only", "dev_0_4")}}


def judge_dirs_condA(R, name: str, record_dir: Path) -> dict[str, Any]:
    root = R.EVAL_DIR / "variants" / name
    out_json = record_dir / f"judge_dirs_{name}_condA_dev04.json"
    cmd = [sys.executable, "-B", "-I", str(WT / "pipeline" / "evaluation" / "judge.py"), "dirs",
           "--base-noref-dir", str(R.EVAL_DIR / "base_a" / "noref"), "--noref-dir", str(root / "cond_a" / "noref"),
           "--base-twins-dir", str(R.EVAL_DIR / "base_a" / "twins"), "--twins-dir", str(root / "cond_a" / "twins"),
           "--tier", "dev04", "--out-json", str(out_json), "--no-log"]
    subprocess.run(cmd, check=True, cwd=WT, stdout=subprocess.DEVNULL)
    rec = json.loads(out_json.read_text(encoding="utf-8"))
    return {"verdict": rec.get("verdict"), "reasons": rec.get("reasons"), "record": out_json.name}


def run(*, cache: Path, eval_dir: Path, record_dir: Path, per_mol_dir: Path, skip_judge: bool, dry_run: bool) -> dict[str, Any]:
    t0 = time.time()
    harness = check_harness()
    R = load_harness()
    inst_cache = (R.INPUTS / "track2_reach_v2" / "score_cache").resolve()
    cache = Path(cache).resolve()
    R.EVAL_DIR = Path(eval_dir)
    R.RECORD_DIR = Path(record_dir)
    for name, (pool, slot, fname) in VARIANTS.items():
        R.POOL_FILES[slot] = fname
        R.POOLS[pool] = {"base": "wide", "glyco": "glyco_live", "mmp": slot}
    if R.EVAL_DIR.exists():
        raise SystemExit(f"{R.EVAL_DIR} exists: one writer per output directory; remove it or choose another")
    R.EVAL_DIR.mkdir(parents=True)
    two = json.loads((cache / "two_smiles_pairs.json").read_text(encoding="utf-8"))
    rep: dict[str, Any] = {
        "experiment": "track2_mmp_edit_v2", "idea": 19, "dry_run": dry_run, "harness": harness, "baseline": BASELINE,
        "variants": {n: {"pool": v[0], "composition": R.POOLS[v[0]], "mmp_slot_file": v[2]} for n, v in VARIANTS.items()},
        "main_variant": MAIN, "schema": SCHEMA, "policy": R.asdict(R.REACH_V2_POLICY), "cut": CUT,
        "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "cache": str(cache), "cache_record_sha256": _sha256(cache / "phase2_cache.record.json"),
        "two_smiles": {"pairs": two["pairs"], "answer_molecules": two["answer_molecules"]},
    }
    rep["score_inputs"] = {"installed": R.score_inputs(inst_cache, require_manifest=True),
                           "ours": R.score_inputs(cache, require_manifest=True)}
    st_i = R.load_static(inst_cache)
    st_m = R.load_static(cache)
    datasets = list(R.DC.DEV_DATASETS)
    rep["score_parity"] = check_score_parity(st_i, st_m, datasets)
    masks = st_i["masks"]
    unseen, rep["never_seen"] = unseen_mask(R, st_i)
    masks_unseen = {s: np.asarray(m, dtype=bool) & unseen for s, m in masks.items()}
    mids = st_i["molecules"]["molecule_id"].astype(str).tolist()
    mids_by_slice = {s: {mids[j] for j in np.flatnonzero(np.asarray(masks[s], dtype=bool))} for s in REPORT_SLICES}
    # the answer molecules among the two-SMILES pairs, checked against the harness's own truth keys
    ans_two = sorted({str(r["molecule_id"]) for r in two["rows"] if str(r["key"]) in st_i["truth"].get(str(r["molecule_id"]), set())})
    if ans_two != sorted(two["answer_molecules"]):
        raise SystemExit(f"two-SMILES answer molecules {ans_two} differ from the cache record {two['answer_molecules']}")
    for k in ("checks", "oof", "slices", "paired", "paired_unseen", "place1", "enter_leave", "v2"):
        rep[k] = {}
    kept: dict[str, dict[str, Any]] = {}
    frames: dict[str, dict[str, pd.DataFrame]] = {}
    for mode in R.MODES:
        items_b = R.build_items(st_i, "live", mode, SCHEMA)
        pA_b, pB_b, diag_b = R.run_oof(items_b, SCHEMA)
        res_b = R.apply_policy(items_b, pA_b, pB_b, R.REACH_V2_POLICY)
        fb = R.per_molecule_frame(st_i, res_b, mode)
        frames.setdefault(BASELINE, {})[mode] = fb
        kept.setdefault(BASELINE, {})[mode] = (st_i, items_b, res_b)
        rep["oof"].setdefault(mode, {})[BASELINE] = diag_b
        rep["slices"].setdefault(mode, {})[BASELINE] = R.slice_summary(fb, masks)
        for name, (pool, slot, fname) in VARIANTS.items():
            keys = v2_keys(cache, datasets, mode, fname)
            items_v = R.build_items(st_m, pool, mode, SCHEMA)
            rep["checks"].setdefault(name, {})[mode] = check_items(items_b, items_v, keys)
            pA_v, pB_v, diag_v = R.run_oof(items_v, SCHEMA)
            res_v = R.apply_policy(items_v, pA_v, pB_v, R.REACH_V2_POLICY)
            fv = R.per_molecule_frame(st_m, res_v, mode)
            frames.setdefault(name, {})[mode] = fv
            if name == MAIN:
                kept.setdefault(name, {})[mode] = (st_m, items_v, res_v)
            rep["oof"][mode][name] = diag_v
            rep["slices"][mode][name] = R.slice_summary(fv, masks)
            rep["paired"].setdefault(name, {})[mode] = R.paired_table(fv, fb, masks)
            rep["paired_unseen"].setdefault(name, {})[mode] = R.paired_table(fv, fb, masks_unseen)
            rep["place1"].setdefault(name, {})[mode] = place1(fb, fv, masks)
            rep["enter_leave"].setdefault(name, {})[mode] = enter_leave(fb, fv, masks)
            rep["v2"].setdefault(name, {})[mode] = v2_effect(R, items_v, res_v, res_b, keys, mids_by_slice)
            pt = rep["paired"][name][mode]
            _log(f"{name} {mode}: " + ", ".join(f"{s} {pt[s]['delta_net25']:+.4f} {pt[s]['delta_net25_ci95']}" for s in REPORT_SLICES if s in pt))
            if name == MAIN and not dry_run:
                per_mol = fv[["molecule_id", "plA", "plB", "ngA"]].rename(columns={"plA": "plA_variant", "plB": "plB_variant", "ngA": "ngA_variant"})
                per_mol = per_mol.assign(plA_base=fb["plA"].to_numpy(), plB_base=fb["plB"].to_numpy(),
                                         pl_frozen=fb["pl_base"].to_numpy(), d_net25=fv["net25"].to_numpy() - fb["net25"].to_numpy())
                Path(per_mol_dir).mkdir(parents=True, exist_ok=True)
                per_mol.to_csv(Path(per_mol_dir) / f"per_molecule_k8_{mode}.csv", index=False)
        # sensitivity reading (a): no credit for the v2 rows of the two-SMILES answer molecules
        fa = no_credit(fb, frames[MAIN][mode], two["answer_molecules"])
        rep["paired"].setdefault(SENS_A, {})[mode] = R.paired_table(fa, fb, masks)
        rep["enter_leave"].setdefault(SENS_A, {})[mode] = enter_leave(fb, fa, masks)
    if not skip_judge and not dry_run:
        for name in (BASELINE, MAIN):
            for mode in R.MODES:
                st, items, res = kept[name][mode]
                R.write_variant_dirs(st, name, mode, items, res)
                rep.setdefault("judge", {}).setdefault(name, {})[f"lao_{mode}"] = judge_lao_logged(R, name, mode, R.RECORD_DIR)
        rep["judge"][MAIN]["dirs_condA"] = judge_dirs_condA(R, MAIN, R.RECORD_DIR)
        _log("judge: " + json.dumps({n: {k: v.get("verdict") for k, v in d.items()} for n, d in rep["judge"].items()}))
    rep["valid"] = all(c["v2_rows_lost"] == 0 for d in rep["checks"].values() for c in d.values()) and all(
        v["identical"] for v in rep["score_parity"].values())
    rep["decision"] = decide({
        "valid": rep["valid"], "paired": rep["paired"][MAIN], "place1": rep["place1"][MAIN],
        "judge": (rep.get("judge") or {}).get(MAIN), "paired_sens_a": rep["paired"][SENS_A],
        "paired_sens_b": rep["paired"][SENS_B], "paired_unseen": rep["paired_unseen"][MAIN],
    })
    _log(f"decision: {rep['decision']}")
    rep["harness_after"] = check_harness()
    rep["elapsed_seconds"] = round(time.time() - t0, 1)
    out = Path(record_dir) / "phase2_report.json"
    out.write_text(json.dumps(rep, indent=1, default=str) + "\n", encoding="utf-8")
    _log(f"wrote {out} in {rep['elapsed_seconds']} s")
    return rep


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--skip-judge", action="store_true")
    r.add_argument("--dry-run", action="store_true", help="made-up scores: no judge, nothing written into the record")
    r.add_argument("--cache", type=Path, default=CACHE)
    r.add_argument("--out", type=Path, default=None, help="dry run only: the folder for the eval dirs and the report")
    a = ap.parse_args(argv)
    if not sys.flags.dont_write_bytecode:
        raise SystemExit("run this driver with python -B")
    if a.dry_run:
        if a.out is None or Path(a.cache).resolve() == CACHE.resolve():
            raise SystemExit("a dry run needs --out and a --cache other than the Phase 2 cache")
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        run(cache=a.cache, eval_dir=out / "eval", record_dir=out, per_mol_dir=out, skip_judge=True, dry_run=True)
    else:
        if a.out is not None:
            raise SystemExit("--out is for a dry run only")
        run(cache=a.cache, eval_dir=P2 / "eval", record_dir=RES, per_mol_dir=P2, skip_judge=a.skip_judge, dry_run=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
