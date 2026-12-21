"""Phase 2 of Idea #22: judge the formula rescue on top of the installed Reach v2 `live` pool.

Runs the frozen Phase 2 harness of Reach v3 (`run_phase2_eval.py` at commit 6cf292aa, in its own read-only
checkout), loaded by path with the harness root first on `sys.path`. Nothing is written into the harness checkout:
run this script with `-I -B`, and its outputs go to this checkout only (`R.EVAL_DIR` = this checkout's
`build/track2_formula_rescue/phase2/eval`, `R.RECORD_DIR` = `phase2_judge/` beside this script).

  baseline  `live_v1_reachv2`: the installed `live` pool (wide + glyco_live + mmp_live), schema v1, specialist
            refit 5-fold out of fold, the shipped Reach v2 placement (`R.REACH_V2_POLICY`); read from the INSTALLED
            score cache, whose SHA-256 values `R.score_inputs(..., require_manifest=True)` checks.
  variant   `live_rescue_v1_reachv2`: the same, with the base slot replaced by `wide_rescue_gen_v1` (the installed
            `wide` rows + the pre-filtered rescue rows, `phase2_pools.py ingest`), read from this experiment's own
            score cache (copies of the installed files + the new pairs' scores).

Before fitting, it checks that the baseline's features are identical whether built from the installed cache or
from this experiment's cache (the added Stage-2 rows change nothing else). Then: OOF fits, the Reach v2 placement,
paired tables (`R.paired_table`, 10,000 bootstrap draws), ranked dirs and `judge.py lao --tier dev04` (noref,
twins; logged to the swarm ledger) and `judge.py dirs` (Condition A) for both. Reads no CASMI file; 0 CU.

  nice -n 10 env OMP_NUM_THREADS=1 .venv/bin/python -I -B pipeline/results/track2_formula_rescue/phase2_judge.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]                     # this worktree
HARNESS = Path("/home/dean/mass-spec-harness-reach-v3-6cf292aa")
HARNESS_COMMIT = "6cf292aa"
HARNESS_FILE = HARNESS / "pipeline" / "results" / "track2_reach_v3_placement" / "run_phase2_eval.py"
sys.path.insert(0, str(HARNESS))

import numpy as np  # noqa: E402

BRANCH = "exp-w5-formula-rescue"
EVAL = WT / "build" / "track2_formula_rescue" / "phase2" / "eval"
RECORDS = HERE / "phase2_judge"
MY_CACHE = WT / "build" / "track2_formula_rescue" / "phase2" / "score_cache"
BASE_NAME = "live_v1_reachv2"
VAR_NAME = "live_rescue_v1_reachv2"
SLICES = ("np_annotated", "np_0_4", "enveda_0_4", "timsbench", "np_cho", "dev_pubchem_only", "public_np_0_4", "gnps_0_4", "dev_0_4")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_harness():
    head = subprocess.run(["git", "--no-optional-locks", "-C", str(HARNESS), "rev-parse", "HEAD"],
                          check=True, capture_output=True, text=True).stdout.strip()
    if not head.startswith(HARNESS_COMMIT):
        raise RuntimeError(f"harness checkout is at {head}, not {HARNESS_COMMIT}")
    dirty = subprocess.run(["git", "--no-optional-locks", "-C", str(HARNESS), "status", "--porcelain"],
                           check=True, capture_output=True, text=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"harness checkout is not clean:\n{dirty}")
    spec = importlib.util.spec_from_file_location("reach_v3_phase2_harness", HARNESS_FILE)
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    for mod in (R.LIR, R.DRS, R.J, R.DC, R.VNS):
        if not str(Path(mod.__file__).resolve()).startswith(str(HARNESS)):
            raise RuntimeError(f"{mod.__name__} was imported from {mod.__file__}, not from the harness")
    R.EVAL_DIR = EVAL
    R.RECORD_DIR = RECORDS
    R.POOL_FILES["wide_rescue"] = "wide_rescue_gen_v1"
    R.POOLS["live_rescue"] = {"base": "wide_rescue", "glyco": "glyco_live", "mmp": "mmp_live"}
    return R, head


def _judge(args: list[str], out_json: Path) -> dict:
    """This worktree's judge.py (byte-identical to the harness's; checked), logged to the swarm ledger."""
    subprocess.run([sys.executable, "-I", "-B", str(WT / "pipeline" / "evaluation" / "judge.py"), *args,
                    "--branch", BRANCH, "--track", "track2", "--out-json", str(out_json)],
                   check=True, cwd=str(WT), stdout=subprocess.DEVNULL)
    return json.loads(out_json.read_text(encoding="utf-8"))


def judge_lao(R, name: str, root: Path, mode: str) -> dict:
    return _judge(["lao", "--base-a-dir", str(EVAL / "base_a" / mode), "--cond-a-dir", str(root / "cond_a" / mode),
                   "--cond-b-dir", str(root / "cond_b" / mode), "--mode", mode, "--tier", "dev04"],
                  RECORDS / f"judge_lao_{name}_{mode}_dev04.json")


def judge_dirs(R, name: str, root: Path) -> dict:
    return _judge(["dirs", "--base-noref-dir", str(EVAL / "base_a" / "noref"), "--noref-dir", str(root / "cond_a" / "noref"),
                   "--base-twins-dir", str(EVAL / "base_a" / "twins"), "--twins-dir", str(root / "cond_a" / "twins"),
                   "--tier", "dev04"], RECORDS / f"judge_dirs_{name}_condA_dev04.json")


def _same_items(a, b) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x["molecule_id"] != y["molecule_id"]:
            return False
        for k in ("XA", "XB", "yB"):
            if x[k].shape != y[k].shape or not np.array_equal(x[k], y[k]):
                return False
        if [str(r["key"]) for r in x["novA"]] != [str(r["key"]) for r in y["novA"]]:
            return False
        if [str(r["key"]) for r in x["novB"]] != [str(r["key"]) for r in y["novB"]]:
            return False
    return True


def _rescue_counts(items, res, rescue_keys) -> dict:
    """Rescue candidates in the pool and among the admitted rows of the top 25, per condition."""
    out = {"pool_A": 0, "pool_B": 0, "admitted_A": 0, "admitted_B": 0, "answers_admitted_B": 0,
           "molecules_with_rescue_admitted_A": 0, "max_generated_in_top25_A": 0}
    for it, a, b in zip(items, res["admA"], res["admB"]):
        mid = it["molecule_id"]
        rk = rescue_keys.get(mid, set())
        out["pool_A"] += sum(1 for r in it["novA"] if str(r["key"]) in rk)
        out["pool_B"] += sum(1 for r in it["novB"] if str(r["key"]) in rk)
        ra = [r for r in a if r.get("is_generated") and int(r["rank"]) <= R_CUT and str(r["key"]) in rk]
        rb = [r for r in b if r.get("is_generated") and int(r["rank"]) <= R_CUT and str(r["key"]) in rk]
        out["admitted_A"] += len(ra)
        out["admitted_B"] += len(rb)
        out["answers_admitted_B"] += sum(1 for r in rb if str(r["key"]) in it["tkeys"])
        out["molecules_with_rescue_admitted_A"] += int(bool(ra))
        out["max_generated_in_top25_A"] = max(out["max_generated_in_top25_A"],
                                              sum(1 for r in a if r.get("is_generated") and int(r["rank"]) <= R_CUT))
    return out


R_CUT = 25


def main() -> int:
    t0 = time.time()
    R, head = load_harness()
    if _sha256(WT / "pipeline" / "evaluation" / "judge.py") != _sha256(HARNESS / "pipeline" / "evaluation" / "judge.py"):
        raise RuntimeError("this worktree's judge.py differs from the harness's")
    RECORDS.mkdir(parents=True, exist_ok=True)
    EVAL.mkdir(parents=True, exist_ok=True)
    installed = R.INPUTS / "track2_reach_v2" / "score_cache"
    report: dict = {"harness": {"path": str(HARNESS), "commit": head, "file": str(HARNESS_FILE.relative_to(HARNESS)),
                                "file_sha256": _sha256(HARNESS_FILE)},
                    "installed_cache": str(installed), "my_cache": str(MY_CACHE), "baseline": BASE_NAME, "variant": VAR_NAME,
                    "policy": {k: v for k, v in R.asdict(R.REACH_V2_POLICY).items()}, "schema": "v1", "casmi_files_read": 0,
                    "compute_units": 0}
    report["inputs_installed"] = R.score_inputs(installed, require_manifest=True)
    report["inputs_mine"] = R.score_inputs(MY_CACHE, require_manifest=True)
    _log("score inputs verified (installed + own cache)")

    st_inst = R.load_static(installed)
    st_mine = R.load_static(MY_CACHE)
    masks = st_inst["masks"]
    rescue_keys: dict[str, set[str]] = {}
    for p in sorted(MY_CACHE.glob("*_wide_rescue_gen_v1.json")):
        g = json.loads(p.read_text(encoding="utf-8"))
        for cond in ("mA", "mB"):
            for mid, rows in g[cond].items():
                for r in rows:
                    if r.get("is_formula_rescue"):
                        rescue_keys.setdefault(str(mid), set()).add(str(r["key"]))

    frames = {BASE_NAME: {}, VAR_NAME: {}}
    results = {BASE_NAME: {}, VAR_NAME: {}}
    report["oof"], report["checks"], report["rescue_counts"] = {}, {}, {}
    for mode in R.MODES:
        items_b = R.build_items(st_inst, "live", mode, "v1")
        items_b2 = R.build_items(st_mine, "live", mode, "v1")
        same = _same_items(items_b, items_b2)
        report["checks"][f"baseline_features_identical_from_both_caches_{mode}"] = same
        if not same:
            raise RuntimeError(f"{mode}: the baseline's features differ between the installed cache and this cache")
        del items_b2
        items_v = R.build_items(st_mine, "live_rescue", mode, "v1")
        n_base = sum(len(it["novA"]) + len(it["novB"]) for it in items_b)
        n_var = sum(len(it["novA"]) + len(it["novB"]) for it in items_v)
        report["checks"][f"novel_rows_{mode}"] = {"baseline": n_base, "variant": n_var, "added": n_var - n_base}
        for name, items in ((BASE_NAME, items_b), (VAR_NAME, items_v)):
            pA, pB, diag = R.run_oof(items, "v1")
            res = R.apply_policy(items, pA, pB, R.REACH_V2_POLICY)
            frames[name][mode] = R.per_molecule_frame(st_inst, res, mode)
            results[name][mode] = (items, res)
            report["oof"][f"{name}_{mode}"] = diag
            _log(f"OOF {name}/{mode}: AUROC {diag['mean_np_auroc']}, AP {diag['mean_np_ap']}, "
                 f"monotone weights >= 0: {diag['all_monotone_logit_weights_ge_0']}")
        report["rescue_counts"][mode] = _rescue_counts(items_v, results[VAR_NAME][mode][1], rescue_keys)

    report["slices"] = {name: {mode: R.slice_summary(frames[name][mode], masks) for mode in R.MODES} for name in frames}
    report["paired"] = {mode: R.paired_table(frames[VAR_NAME][mode], frames[BASE_NAME][mode], masks) for mode in R.MODES}
    for mode in R.MODES:
        for s in ("public_np_0_4", "gnps_0_4"):
            m = masks[s]
            fr_v, fr_b = frames[VAR_NAME][mode], frames[BASE_NAME][mode]
            d = fr_v["net25"].to_numpy()[m] - fr_b["net25"].to_numpy()[m]
            report["paired"][mode][s] = {"n": int(m.sum()), "delta_net25": round(float(d.mean()), 4),
                                         "delta_net25_ci95": R._boot_ci(d), "n_better": int((d > 1e-12).sum()),
                                         "n_worse": int((d < -1e-12).sum())}
    # Per-molecule changes on the natural-product sets (for the README).
    changes = []
    mids = st_inst["molecules"]["molecule_id"].astype(str).to_numpy()
    ds_arr = st_inst["molecules"]["dataset"].astype(str).to_numpy()
    for mode in R.MODES:
        fv, fb = frames[VAR_NAME][mode], frames[BASE_NAME][mode]
        d = fv["net25"].to_numpy() - fb["net25"].to_numpy()
        for i in np.flatnonzero(np.abs(d) > 1e-12):
            if not masks["dev_0_4"][i]:
                continue
            changes.append({"mode": mode, "molecule_id": mids[i], "dataset": ds_arr[i], "delta_net25": round(float(d[i]), 4),
                            "plA_base": None if not np.isfinite(fb["plA"].iat[i]) else float(fb["plA"].iat[i]),
                            "plA_var": None if not np.isfinite(fv["plA"].iat[i]) else float(fv["plA"].iat[i]),
                            "plB_base": None if not np.isfinite(fb["plB"].iat[i]) else float(fb["plB"].iat[i]),
                            "plB_var": None if not np.isfinite(fv["plB"].iat[i]) else float(fv["plB"].iat[i])})
    report["changed_molecules_dev_0_4"] = changes
    _log("paired tables done; writing ranked dirs and running the judge")

    report["judge"] = {}
    for name in (BASE_NAME, VAR_NAME):
        report["judge"][name] = {}
        for mode in R.MODES:
            items, res = results[name][mode]
            root = R.write_variant_dirs(st_inst, name, mode, items, res)
            rec = judge_lao(R, name, root, mode)
            report["judge"][name][f"lao_{mode}"] = {
                "verdict": rec["verdict"], "reasons": rec.get("reasons"), "live_vs_cube_baseline": rec.get("live_vs_cube_baseline"),
                **{s: rec["slices"].get(s) for s in ("np_annotated", "enveda_0_4", "timsbench", "dev_pubchem_only", "np_0_4", "dev_0_4")},
            }
        rec_d = judge_dirs(R, name, EVAL / "variants" / name)
        report["judge"][name]["dirs_condA"] = {"verdict": rec_d.get("verdict"), "reasons": rec_d.get("reasons")}
        _log(f"judge {name}: " + ", ".join(f"{k}={v.get('verdict')}" for k, v in report["judge"][name].items()))

    # The placement experiment's own baseline records, when they exist on its branch (read through git only).
    cmp = {}
    for mode in R.MODES:
        path = f"pipeline/results/track2_reach_v3_placement/judge_lao_{BASE_NAME}_{mode}_dev04.json"
        r = subprocess.run(["git", "--no-optional-locks", "-C", str(WT), "show", f"exp-w5-reach-v3-placement:{path}"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            cmp[mode] = {"available": False, "path": path}
            continue
        theirs = json.loads(r.stdout)
        mine = json.loads((RECORDS / f"judge_lao_{BASE_NAME}_{mode}_dev04.json").read_text())
        cmp[mode] = {"available": True, "path": path, "identical_slices": theirs.get("slices") == mine.get("slices"),
                     "identical_verdict": theirs.get("verdict") == mine.get("verdict")}
    report["baseline_vs_placement_record"] = cmp
    for p in sorted(HARNESS.rglob("*")):
        if ".git" in p.relative_to(HARNESS).parts:
            continue
        if p.is_file() and p.stat().st_mtime > t0:
            raise RuntimeError(f"a file in the harness checkout changed during the run: {p}")
    if (HARNESS / "build").exists():
        raise RuntimeError("the harness checkout has a build/ folder after the run")
    report["harness_files_written"] = 0
    report["elapsed_seconds"] = round(time.time() - t0, 1)
    (RECORDS / "phase2_report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    _log(f"Phase 2 done in {report['elapsed_seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
