"""Phase 2 of Deep Research Idea #29: Reach v2 `live` pool against `live` + dual-parent rows, on the frozen harness.

The harness is `pipeline/results/track2_reach_v3_placement/run_phase2_eval.py` at commit 6cf292aa of branch
`exp-w5-reach-v3-placement`, in a detached read-only checkout. This driver puts that checkout's root first on
`sys.path` (the harness needs that commit's `local_isomer_reranker.py` and `deep_reach_stage.py`), loads the harness
by path, and points `EVAL_DIR` and `RECORD_DIR` at this worktree. It copies no harness code and writes nothing there.
Run it with `-B` (no bytecode files in the harness checkout).

  run --cut K   1. check the harness checkout (commit, clean tree, no build/), load both caches
                   (`score_inputs(..., require_manifest=True)`) and check that every installed pair maps to the same
                   combiner-scale values in our cache as in the installed one
                2. baseline `live_v1_reachv2`: installed cache, pool `live`, schema v1, 5-fold OOF specialist,
                   `REACH_V2_POLICY` (the coordinator's recipe)
                3. variant `live_dpr_v1_reachv2`: our cache, pool `live` with the dual-parent rows in the glyco slot,
                   the same schema, OOF refit and policy
                4. per-molecule frames, paired tables (variant - baseline) with 95% bootstrap intervals, place-1
                   losses, dual-parent admissions and rescues
                5. ranked dirs and `judge.py lao --tier dev04` (noref, twins; logged to the swarm ledger) for both, and
                   `judge.py dirs` (Condition A) for the variant
Writes `phase2_report.json` and the judge records into this folder, and the ranked dirs into
`build/track2_dual_parent_recomb/phase2/eval_k{K}/`. 0 CU; no CASMI file is read (the harness enforces the lock).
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

HARNESS_ROOT = Path("/home/dean/mass-spec-harness-reach-v3-6cf292aa")
HARNESS_COMMIT = "6cf292aa29ba2a6a801eb2a25729e44644c0a61b"
HARNESS_FILE = HARNESS_ROOT / "pipeline" / "results" / "track2_reach_v3_placement" / "run_phase2_eval.py"
RES = Path(__file__).resolve().parent
WT = RES.parents[2]
P2 = WT / "build" / "track2_dual_parent_recomb" / "phase2"
BASELINE = "live_v1_reachv2"
VARIANT = "live_dpr_v1_reachv2"
VARIANT_POOL = "live_dpr"
DPR_POOL_FILE = "glyco_dpr_gen_v1"
SOURCE_DUAL_PARENT = "dual_parent"
SCHEMA = "v1"
REPORT_SLICES = ("np_annotated", "np_0_4", "enveda_0_4", "timsbench", "np_cho", "dev_pubchem_only", "dev_0_4")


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


def dual_parent_keys(cache: Path, datasets: Sequence[str], mode: str) -> dict[str, dict[str, set[str]]]:
    """{cond: {molecule_id: keys}} of the dual-parent rows in our glyco slot."""
    out: dict[str, dict[str, set[str]]] = {"mA": {}, "mB": {}}
    for ds in datasets:
        g = json.loads((cache / f"{ds}_{mode}_{DPR_POOL_FILE}.json").read_text(encoding="utf-8"))
        for cond in ("mA", "mB"):
            for mid, rows in g[cond].items():
                ks = {str(r["key"]) for r in rows if list(r.get("sources") or ()) == [SOURCE_DUAL_PARENT]}
                if ks:
                    out[cond][str(mid)] = ks
    return out


def check_score_parity(st_inst: Mapping[str, Any], st_mine: Mapping[str, Any], datasets: Sequence[str]) -> dict[str, Any]:
    """Every installed pair must map to exactly the same values from our cache."""
    out = {}
    for ds in datasets:
        a = st_inst["per_ds"][ds]["smap"]
        b = st_mine["per_ds"][ds]["smap"]
        n_diff = 0
        for k, va in a.items():
            vb = b.get(k)
            if vb is None:
                n_diff += 1
                continue
            for c, x in va.items():
                y = vb[c]
                if not ((math.isnan(x) and math.isnan(y)) or x == y):
                    n_diff += 1
                    break
        if n_diff:
            raise SystemExit(f"[{ds}] {n_diff} installed pairs map to other values in our cache")
        out[ds] = {"installed_pairs": len(a), "our_pairs": len(b), "added_pairs": len(b) - len(a), "identical": True}
    return out


def check_unchanged_items(items_b, items_v, dpk: Mapping[str, Mapping[str, set[str]]]) -> dict[str, int]:
    """Molecules with no dual-parent row must give the baseline's exact features; count the dual-parent rows lost
    for want of a finite Stage-2 score (must be zero)."""
    import numpy as np
    n_same = n_changed = n_lost = 0
    for ib, iv in zip(items_b, items_v):
        if ib["molecule_id"] != iv["molecule_id"]:
            raise SystemExit("baseline and variant items are not aligned")
        mid = iv["molecule_id"]
        ka = dpk["mA"].get(mid, set())
        kb = dpk["mB"].get(mid, set())
        nov_a = {str(g["key"]) for g in iv["novA"]}
        nov_b = {str(g["key"]) for g in iv["novB"]}
        n_lost += len(ka - nov_a) + len(kb - nov_b)
        if not ka and not kb:
            if not (np.array_equal(ib["XA"], iv["XA"]) and np.array_equal(ib["XB"], iv["XB"])):
                raise SystemExit(f"{mid}: no dual-parent row, but its features differ from the baseline's")
            n_same += 1
        else:
            n_changed += 1
    if n_lost:
        raise SystemExit(f"{n_lost} dual-parent rows have no finite Stage-2 score")
    return {"molecules_unchanged": n_same, "molecules_with_dual_parent_rows": n_changed, "dual_parent_rows_lost": n_lost}


def place1_losses(R, st, fb, fv, masks) -> dict[str, Any]:
    """Molecules whose answer leaves place 1 in Condition A: against the frozen cube baseline and against the
    Reach v2 baseline."""
    import numpy as np
    out = {}
    for s in REPORT_SLICES:
        m = masks[s]
        pl_v = fv["plA"].to_numpy()[m]
        out[s] = {
            "n": int(m.sum()),
            "lost_vs_frozen_base": int(((fv["pl_base"].to_numpy()[m] == 1) & (pl_v != 1)).sum()),
            "lost_vs_reach_v2": int(((fb["plA"].to_numpy()[m] == 1) & (pl_v != 1)).sum()),
            "gained_vs_reach_v2": int(((fb["plA"].to_numpy()[m] != 1) & (pl_v == 1)).sum()),
            "variant_top1_rate": round(float(np.mean(pl_v == 1)), 6),
            "reach_v2_top1_rate": round(float(np.mean(fb["plA"].to_numpy()[m] == 1)), 6),
        }
    return out


def dual_parent_effect(R, st, items_v, res_v, res_b, dpk, masks) -> dict[str, Any]:
    """Admissions of dual-parent rows in the first 25 places, and the Condition-B rescues they make."""
    mids = st["molecules"]["molecule_id"].astype(str).tolist()
    pos = {m: i for i, m in enumerate(mids)}
    adm_a = adm_b = 0
    mols_a = set()
    rescues = []
    for i, it in enumerate(items_v):
        mid = it["molecule_id"]
        ka = dpk["mA"].get(mid, set())
        kb = dpk["mB"].get(mid, set())
        for r in res_v["admA"][i]:
            if r.get("is_generated") and int(r["rank"]) <= R.CUT and str(r["key"]) in ka:
                adm_a += 1
                mols_a.add(mid)
        for r in res_v["admB"][i]:
            if r.get("is_generated") and int(r["rank"]) <= R.CUT and str(r["key"]) in kb:
                adm_b += 1
                if str(r["key"]) in it["tkeys"]:
                    pl_b_base = res_b["plB"][i]
                    rescues.append({"molecule_id": mid, "dataset": it["dataset"], "fold": it["fold"],
                                    "place": int(r["rank"]), "key": str(r["key"]), "smiles": str(r.get("smiles", "")),
                                    "specialist_prob": round(float(r.get("specialist_prob", float("nan"))), 4),
                                    "reach_v2_place_B": None if not math.isfinite(pl_b_base) else int(pl_b_base)})
    by_slice = {}
    for s in REPORT_SLICES:
        m = masks[s]
        sel = {mids[j] for j in range(len(mids)) if m[j]}
        by_slice[s] = {"rescues": sum(1 for r in rescues if r["molecule_id"] in sel),
                       "rescues_new_vs_reach_v2": sum(1 for r in rescues if r["molecule_id"] in sel and r["reach_v2_place_B"] is None),
                       "molecules_with_dual_parent_admitted_A": len(mols_a & sel)}
    return {"admitted_rows_A": adm_a, "admitted_rows_B": adm_b, "molecules_admitted_A": len(mols_a),
            "by_slice": by_slice, "rescues": sorted(rescues, key=lambda r: (r["dataset"], r["molecule_id"]))}


def judge_lao_logged(R, name: str, mode: str) -> dict[str, Any]:
    """`judge.py lao` from this worktree (byte-identical to the harness's), logged to the swarm ledger."""
    root = R.EVAL_DIR / "variants" / name
    out_json = RES / f"judge_lao_{name}_{mode}_dev04.json"
    cmd = [sys.executable, "-B", "-I", str(WT / "pipeline" / "evaluation" / "judge.py"), "lao",
           "--base-a-dir", str(R.EVAL_DIR / "base_a" / mode), "--cond-a-dir", str(root / "cond_a" / mode),
           "--cond-b-dir", str(root / "cond_b" / mode), "--mode", mode, "--tier", "dev04", "--track", "track2",
           "--out-json", str(out_json)]
    subprocess.run(cmd, check=True, cwd=WT, stdout=subprocess.DEVNULL)
    rec = json.loads(out_json.read_text(encoding="utf-8"))
    return {"verdict": rec["verdict"], "reasons": rec.get("reasons"), "record": out_json.name,
            "live_vs_cube_baseline": rec.get("live_vs_cube_baseline"),
            **{s: rec["slices"].get(s) for s in ("np_annotated", "enveda_0_4", "dev_pubchem_only", "dev_0_4")}}


def judge_dirs_condA(R, name: str) -> dict[str, Any]:
    root = R.EVAL_DIR / "variants" / name
    out_json = RES / f"judge_dirs_{name}_condA_dev04.json"
    cmd = [sys.executable, "-B", "-I", str(WT / "pipeline" / "evaluation" / "judge.py"), "dirs",
           "--base-noref-dir", str(R.EVAL_DIR / "base_a" / "noref"), "--noref-dir", str(root / "cond_a" / "noref"),
           "--base-twins-dir", str(R.EVAL_DIR / "base_a" / "twins"), "--twins-dir", str(root / "cond_a" / "twins"),
           "--tier", "dev04", "--out-json", str(out_json), "--no-log"]
    subprocess.run(cmd, check=True, cwd=WT, stdout=subprocess.DEVNULL)
    rec = json.loads(out_json.read_text(encoding="utf-8"))
    return {"verdict": rec.get("verdict"), "reasons": rec.get("reasons"), "record": out_json.name}


def run(cut: int, skip_judge: bool) -> dict[str, Any]:
    t0 = time.time()
    harness = check_harness()
    R = load_harness()
    inst_cache = (R.INPUTS / "track2_reach_v2" / "score_cache").resolve()
    my_cache = (P2 / f"cache_k{cut}").resolve()
    R.EVAL_DIR = P2 / f"eval_k{cut}"
    R.RECORD_DIR = RES
    R.POOL_FILES["glyco_dpr"] = DPR_POOL_FILE
    R.POOLS[VARIANT_POOL] = {"base": "wide", "glyco": "glyco_dpr", "mmp": "mmp_live"}
    if R.EVAL_DIR.exists():
        raise SystemExit(f"{R.EVAL_DIR} exists: one writer per output directory; remove it or choose another cut")
    R.EVAL_DIR.mkdir(parents=True)
    report: dict[str, Any] = {
        "experiment": "track2_dual_parent_recomb", "idea": 29, "cut": cut, "harness": harness,
        "baseline": BASELINE, "variant": VARIANT, "schema": SCHEMA, "policy": R.asdict(R.REACH_V2_POLICY),
        "pools": {BASELINE: R.POOLS["live"], VARIANT: R.POOLS[VARIANT_POOL]},
        "formula_window": "10 ppm, no timsTOF offset (the evaluation runs and the installed pools)",
        "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    }
    report["score_inputs"] = {"installed": R.score_inputs(inst_cache, require_manifest=True),
                              "ours": R.score_inputs(my_cache, require_manifest=True)}
    st_i = R.load_static(inst_cache)
    st_m = R.load_static(my_cache)
    datasets = list(R.DC.DEV_DATASETS)
    report["score_parity"] = check_score_parity(st_i, st_m, datasets)
    masks = st_i["masks"]
    report["oof"], report["checks"], report["slices"], report["paired"] = {}, {}, {}, {}
    report["place1"], report["dual_parent"], report["judge"] = {}, {}, {}
    frames: dict[str, dict[str, Any]] = {BASELINE: {}, VARIANT: {}}
    kept: dict[str, dict[str, Any]] = {BASELINE: {}, VARIANT: {}}
    for mode in R.MODES:
        dpk = dual_parent_keys(my_cache, datasets, mode)
        items_b = R.build_items(st_i, "live", mode, SCHEMA)
        items_v = R.build_items(st_m, VARIANT_POOL, mode, SCHEMA)
        report["checks"][mode] = check_unchanged_items(items_b, items_v, dpk)
        pA_b, pB_b, diag_b = R.run_oof(items_b, SCHEMA)
        pA_v, pB_v, diag_v = R.run_oof(items_v, SCHEMA)
        report["oof"][mode] = {BASELINE: diag_b, VARIANT: diag_v}
        res_b = R.apply_policy(items_b, pA_b, pB_b, R.REACH_V2_POLICY)
        res_v = R.apply_policy(items_v, pA_v, pB_v, R.REACH_V2_POLICY)
        fb = R.per_molecule_frame(st_i, res_b, mode)
        fv = R.per_molecule_frame(st_m, res_v, mode)
        frames[BASELINE][mode], frames[VARIANT][mode] = fb, fv
        kept[BASELINE][mode], kept[VARIANT][mode] = (items_b, res_b), (items_v, res_v)
        report["slices"][mode] = {BASELINE: R.slice_summary(fb, masks), VARIANT: R.slice_summary(fv, masks)}
        report["paired"][mode] = R.paired_table(fv, fb, masks)
        report["place1"][mode] = place1_losses(R, st_i, fb, fv, masks)
        report["dual_parent"][mode] = dual_parent_effect(R, st_m, items_v, res_v, res_b, dpk, masks)
        pt = report["paired"][mode]
        _log(f"{mode}: " + ", ".join(f"{s} {pt[s]['delta_net25']:+.4f} {pt[s]['delta_net25_ci95']}" for s in REPORT_SLICES if s in pt))
        per_mol = fv[["molecule_id", "plA", "plB", "ngA"]].rename(columns={"plA": "plA_variant", "plB": "plB_variant", "ngA": "ngA_variant"})
        per_mol = per_mol.assign(plA_base=fb["plA"].to_numpy(), plB_base=fb["plB"].to_numpy(), pl_frozen=fb["pl_base"].to_numpy(),
                                 d_net25=fv["net25"].to_numpy() - fb["net25"].to_numpy())
        P2.mkdir(parents=True, exist_ok=True)
        per_mol.to_csv(P2 / f"per_molecule_k{cut}_{mode}.csv", index=False)
    if not skip_judge:
        for name in (BASELINE, VARIANT):
            st = st_i if name == BASELINE else st_m
            for mode in R.MODES:
                items, res = kept[name][mode]
                R.write_variant_dirs(st, name, mode, items, res)
                report["judge"].setdefault(name, {})[f"lao_{mode}"] = judge_lao_logged(R, name, mode)
        report["judge"][VARIANT]["dirs_condA"] = judge_dirs_condA(R, VARIANT)
        _log("judge: " + json.dumps({n: {k: v.get("verdict") for k, v in d.items()} for n, d in report["judge"].items()}))
    report["harness_after"] = check_harness()
    report["elapsed_seconds"] = round(time.time() - t0, 1)
    out = RES / "phase2_report.json"
    out.write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    _log(f"wrote {out} in {report['elapsed_seconds']} s")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cut", type=int, required=True)
    r.add_argument("--skip-judge", action="store_true")
    a = ap.parse_args(argv)
    if not sys.flags.dont_write_bytecode:
        raise SystemExit("run this driver with python -B")
    run(a.cut, a.skip_judge)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
