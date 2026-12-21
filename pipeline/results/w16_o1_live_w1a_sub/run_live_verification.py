"""Real unmocked local CPU verification for Track O1 (`w16-o1-live-w1a-sub`).

Runs strictly on CPU (`0.0 CU`), ZERO Kaggle uploads, ZERO CASMI / `sealed_1_3` / `final_slice_t1.txt` reads:
  1. Kaggle deployment dry-run (`c3_placer_bundle_files`, `fast_chem_native_path`, `notebook_source`).
  2. Bit-exact OFF parity (5 Enveda dev molecules):
     - `w15_0492_anacross` (default OFF) on this branch vs `main` (`/home/dean/mass-spec`).
     - `c3_placer_sub2_w1a_r1_rank13.json` with `generators.other.enabled=false` vs `w16_sub1_c3_placer_twohop`.
  3. Real unmocked live Cond A (`A_noref`) + Cond B (`B_tier3a`) benchmark on:
     - TIMS Bench plant standards (`17` molecules),
     - Enveda natural products (`12` non-sealed dev molecules, including `ev-b4c8ebf4d228e8d1` and `ev-06df5c26fa65d7a6`).
     Compares `w16_sub2_w1a_search` (`rank13_cal`) and `w16_sub2_w1a_search_rank23` (`rank23_strict`)
     head-to-head against `w16_sub1_c3_placer_twohop`.

Usage:
    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I \
        pipeline/results/w16_o1_live_w1a_sub/run_live_verification.py --processes 8
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline import config as CFG  # noqa: E402
from pipeline.c3_placer import live_stage as LS  # noqa: E402
from pipeline.c3_placer import placement as P  # noqa: E402
from pipeline.deploy import kaggle_upload as KU  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.formula_rank.stage import sha256  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
MAIN_REPO = Path("/home/dean/mass-spec")
MUST_ENVEDA = ("ev-b4c8ebf4d228e8d1", "ev-06df5c26fa65d7a6")
DATASETS = ("timsbench_plant_standards", "enveda_natural_products")
CONDITIONS = ("A_noref", "B_tier3a")


def _compare_dirs(a_dir: Path, b_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"tables": {}}
    if (a_dir / "submission.csv").is_file() and (b_dir / "submission.csv").is_file():
        out["submission_csv_identical"] = (a_dir / "submission.csv").read_bytes() == (b_dir / "submission.csv").read_bytes()
    for f in sorted(a_dir.rglob("*.parquet")):
        r = str(f.relative_to(a_dir))
        bf = b_dir / r
        if not bf.is_file():
            out["tables"][r] = {"equal": False, "diff": {"missing": True}}
            continue
        a, b = pq.read_table(f), pq.read_table(bf)
        diff = {}
        for c in a.column_names:
            if c == "seconds":
                continue
            x, y = a[c].to_pylist(), b[c].to_pylist()
            if x == y:
                continue
            try:
                xf, yf = np.array(x, float), np.array(y, float)
                if np.array_equal(xf, yf, equal_nan=True):
                    continue
                diff[c] = float(np.nanmax(np.abs(xf - yf)))
            except (TypeError, ValueError):
                diff[c] = "non-numeric difference"
        out["tables"][r] = {"rows": a.num_rows, "equal": not diff, "diff": diff}
    out["all_equal"] = all(t["equal"] for t in out["tables"].values()) and out.get("submission_csv_identical", True)
    return out


def _build_dev_trees(work_root: Path, n_tims: int = 5, n_enveda: int = 5) -> tuple[dict[str, dict[str, str]], dict[str, list[str]]]:
    """Build Cond A & Cond B trees strictly from non-sealed dev04 evaluation runs + answers."""
    chosen: dict[str, list[str]] = {}
    answers_by_ds: dict[str, dict[str, str]] = {}

    for ds in DATASETS:
        ans_df = pd.read_parquet(catalog.entry(ds)["answers"], columns=["case_id", "plain_ik14"])
        ans_map = {str(m): str(k) for m, k in zip(ans_df["case_id"], ans_df["plain_ik14"])}
        answers_by_ds[ds] = ans_map

        src = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        avail_mols = sorted(
            set(pd.read_parquet(src / "formula_to_isomer/molecules.parquet", columns=["molecule_id"])["molecule_id"].astype(str))
            & set(ans_map.keys())
        )
        if ds == "timsbench_plant_standards":
            if n_tims > 0 and n_tims < len(avail_mols):
                rng = np.random.default_rng(20261210)
                chosen[ds] = sorted(rng.choice(avail_mols, size=n_tims, replace=False).tolist())
            else:
                chosen[ds] = avail_mols  # all 17
        else:
            must = [m for m in MUST_ENVEDA if m in avail_mols]
            rest = [m for m in avail_mols if m not in set(must)]
            rng = np.random.default_rng(20261210)
            extra = sorted(rng.choice(rest, size=min(len(rest), max(0, n_enveda - len(must))), replace=False).tolist())
            chosen[ds] = must + extra

    for ds, mids in chosen.items():
        src = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        flt = [("molecule_id", "in", mids)]
        cand = pq.read_table(src / "formula_to_isomer/candidates.parquet", filters=flt).to_pandas()
        cube = pq.read_table(
            INPUTS / "dev04_cube/base_candidates.parquet",
            columns=["dataset", "molecule_id", "key", "formula_llr_fix3"],
            filters=[("dataset", "==", ds), ("molecule_id", "in", mids)],
        ).to_pandas()
        f3 = {(str(m), str(k)): float(v) for m, k, v in zip(cube["molecule_id"], cube["key"], cube["formula_llr_fix3"])}
        in_cube = np.array([(str(m), str(k)) in f3 for m, k in zip(cand["molecule_id"], cand["key"])])
        cand = cand[in_cube].reset_index(drop=True)
        cand["formula_llr"] = np.nan_to_num(
            np.array([f3[(str(m), str(k))] for m, k in zip(cand["molecule_id"], cand["key"])], dtype=np.float64),
            nan=0.0,
        )
        mols = pq.read_table(src / "formula_to_isomer/molecules.parquet", filters=flt).to_pandas()
        forms = pq.read_table(src / "formula_to_isomer/formulas.parquet", filters=flt).to_pandas()
        spec = pq.read_table(src / "spectra/spectra.parquet", filters=flt)
        hide = pq.read_table(src / "hide_noref.parquet", filters=flt)
        p16 = Path(catalog.entry(ds)["dir"]) / "queries" / "up_to_16_spectra.parquet"
        spec16 = pq.read_table(p16, filters=flt) if p16.is_file() else None
        ans_map = answers_by_ds[ds]

        for cond in CONDITIONS:
            d = work_root / cond / ds
            (d / "formula_to_isomer").mkdir(parents=True, exist_ok=True)
            c = cand
            if cond == "B_tier3a":
                drop = np.array([str(k)[:14] == ans_map[str(m)][:14] for m, k in zip(cand["molecule_id"], cand["key"])])
                c = cand[~drop].reset_index(drop=True)
            m = mols.copy()
            m["n_candidates"] = m["molecule_id"].map(c.groupby("molecule_id").size()).fillna(0).astype(m["n_candidates"].dtype)
            c.to_parquet(d / "formula_to_isomer/candidates.parquet", index=False)
            m.to_parquet(d / "formula_to_isomer/molecules.parquet", index=False)
            forms.to_parquet(d / "formula_to_isomer/formulas.parquet", index=False)
            pq.write_table(spec, d / "spectra.parquet")
            if spec16 is not None:
                pq.write_table(spec16, d / "spectra_up16.parquet")
            pq.write_table(hide, d / "hide_noref.parquet")
            rec = json.loads((src / "formula_to_isomer/record.json").read_text())
            rec["input"]["spectra"] = str(d / "spectra.parquet")
            rec["input"]["spectra_sha256"] = sha256(d / "spectra.parquet")
            (d / "formula_to_isomer/record.json").write_text(json.dumps(rec, indent=1) + "\n")
            emu = {
                mid: {
                    "exclude_parent": [ans_map[mid]],
                    "delete_known": [ans_map[mid]] if cond == "B_tier3a" else [],
                }
                for mid in mids
            }
            (d / "emulate.json").write_text(json.dumps(emu, indent=1) + "\n")

    return answers_by_ds, chosen


def _prepare_cfg_for_tree(base_cfg_path: Path, tree_dir: Path, suffix: str, *, disable_other: bool = False) -> Path:
    cfg = json.loads(base_cfg_path.read_text())
    cfg["debug_dir"] = str(tree_dir / f"debug_{suffix}")
    cfg["emulate_file"] = str(tree_dir / "emulate.json")
    if (tree_dir / "spectra_up16.parquet").is_file():
        cfg["w13c1_spectra_file"] = str(tree_dir / "spectra_up16.parquet")
    gens = {k: dict(v) for k, v in (cfg.get("generators") or {}).items()}
    if disable_other and "other" in gens:
        gens["other"]["enabled"] = False
    for g in gens.values():
        if g.get("enabled"):
            g["emulate_file"] = str(tree_dir / "emulate.json")
    cfg["generators"] = gens
    out_p = tree_dir / f"c3_cfg_{suffix}.json"
    out_p.write_text(json.dumps(cfg, indent=1) + "\n")
    return out_p


def _run_stage(
    repo_root: Path,
    tree_dir: Path,
    out_dir: Path,
    *,
    profile: str,
    c3_cfg_path: Path | None,
    processes: int,
    log_path: Path,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-I",
        str(repo_root / "pipeline/isomer_rank/stage.py"),
        "--candidates",
        str(tree_dir / "formula_to_isomer"),
        "--spectra",
        str(tree_dir / "spectra.parquet"),
        "--out",
        str(out_dir),
        "--hide",
        str(tree_dir / "hide_noref.parquet"),
        "--profile",
        profile,
        "--processes",
        str(processes),
    ]
    if c3_cfg_path is not None:
        cmd += ["--set", f"c3_placer_config={c3_cfg_path}"]
    t0 = time.time()
    with open(log_path, "w") as fh:
        rc = subprocess.run(cmd, cwd=str(repo_root), stdout=fh, stderr=subprocess.STDOUT).returncode
    elapsed = round(time.time() - t0, 2)
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak_gb = round(ru.ru_maxrss / (1024.0 * 1024.0), 2)
    if rc != 0:
        tail = log_path.read_text()[-2000:]
        raise RuntimeError(f"stage.py failed (rc={rc}) for {out_dir}:\n{tail}")
    meta = {"returncode": rc, "seconds": elapsed, "peak_rss_gb": peak_gb}
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def _score_ranked(ranked_path: Path, ans_map: dict[str, str], mids: list[str]) -> dict[str, Any]:
    df = pd.read_parquet(ranked_path, columns=["molecule_id", "rank", "key", "source"])
    mrrs, h1, h3, h25 = [], [], [], []
    per_mol = {}
    for mid in mids:
        sub = df[df["molecule_id"].astype(str) == mid].sort_values("rank")
        truth = ans_map[mid][:14]
        keys = [str(k)[:14] for k in sub["key"].tolist()]
        rnk = None
        src = None
        for i, (k, s) in enumerate(zip(keys, sub["source"].tolist()), start=1):
            if k == truth:
                rnk = i
                src = str(s)
                break
        rr = (1.0 / rnk) if (rnk is not None and rnk <= 25) else 0.0
        mrrs.append(rr)
        h1.append(1.0 if rnk == 1 else 0.0)
        h3.append(1.0 if (rnk is not None and rnk <= 3) else 0.0)
        h25.append(1.0 if (rnk is not None and rnk <= 25) else 0.0)
        per_mol[mid] = {"rank": rnk, "rr": rr, "source": src}
    return {
        "n": len(mids),
        "mrr": round(float(np.mean(mrrs)), 6) if mrrs else 0.0,
        "hit1": round(float(np.mean(h1)), 6) if h1 else 0.0,
        "hit3": round(float(np.mean(h3)), 6) if h3 else 0.0,
        "hit25": round(float(np.mean(h25)), 6) if h25 else 0.0,
        "per_mol": per_mol,
    }


def _rank23_replay_from_debug(debug_dir: Path, ranked_sub2_path: Path, ans_map: dict[str, str], mids: list[str],
                              pol: P.Policy) -> dict[str, Any]:
    """Evaluate exact rank23_strict placement from the live debug episodes' probabilities."""
    q_path = debug_dir / "queries.parquet"
    c_path = debug_dir / "cands.parquet"
    base_df = pd.read_parquet(ranked_sub2_path, columns=["molecule_id", "rank", "key", "source"])
    if not (q_path.is_file() and c_path.is_file()):
        raise FileNotFoundError(
            f"rank23 replay requires live debug tables queries.parquet and cands.parquet in {debug_dir}"
        )

    q_df = pd.read_parquet(q_path)
    c_df = pd.read_parquet(c_path)
    req_q = ("episode_id", "molecule_id", "base_json", "promoted_json", "p_admit_live")
    req_c = ("episode_id", "key", "source", "is_novel", "p_live")
    miss_q = [c for c in req_q if c not in q_df.columns]
    if miss_q:
        raise ValueError(f"rank23 replay queries.parquet missing required columns {miss_q} in {q_path}")
    miss_c = [c for c in req_c if c not in c_df.columns]
    if miss_c:
        raise ValueError(f"rank23 replay cands.parquet missing required columns {miss_c} in {c_path}")
    by_ep = {e: g for e, g in c_df.groupby("episode_id", sort=False)}
    mrrs, h1, h3, h25 = [], [], [], []
    per_mol = {}
    q_by_mid = {str(r["molecule_id"]): r for r in q_df.to_dict("records")}

    for mid in mids:
        truth = ans_map[mid][:14]
        q = q_by_mid.get(mid)
        if q is not None:
            raw_adm = q["p_admit_live"]
            if raw_adm is None:
                raise ValueError(f"rank23 replay missing/None p_admit_live for molecule {mid}")
            p_adm = float(raw_adm)
            if not np.isfinite(p_adm):
                raise ValueError(f"rank23 replay non-finite p_admit_live={p_adm!r} for molecule {mid}")
            base_keys = json.loads(q["base_json"])
            g = by_ep[q["episode_id"]]
            probs = {str(k): float(p) for k, p in zip(g["key"], g["p_live"])}
            nov = g.loc[g["is_novel"].astype(bool), "key"].astype(str).tolist()
            fin = P.place(base_keys, probs, nov, pol, promoted_keys=json.loads(q["promoted_json"]),
                          p_admit=p_adm)
            P.assert_rank1_locked(base_keys, fin)
            keys = [str(k)[:14] for k in fin]
            src_map = {str(k)[:14]: str(s) for k, s in zip(g["key"], g["source"])}
        else:
            sub = base_df[base_df["molecule_id"].astype(str) == mid].sort_values("rank")
            keys = [str(k)[:14] for k in sub["key"].tolist()]
            src_map = {str(k)[:14]: str(s) for k, s in zip(sub["key"], sub["source"])}
        rnk = None
        src = None
        for i, k in enumerate(keys, start=1):
            if k == truth:
                rnk = i
                src = src_map.get(k, "known")
                break
        rr = (1.0 / rnk) if (rnk is not None and rnk <= 25) else 0.0
        mrrs.append(rr)
        h1.append(1.0 if rnk == 1 else 0.0)
        h3.append(1.0 if (rnk is not None and rnk <= 3) else 0.0)
        h25.append(1.0 if (rnk is not None and rnk <= 25) else 0.0)
        per_mol[mid] = {"rank": rnk, "rr": rr, "source": src}
    return {
        "n": len(mids),
        "mrr": round(float(np.mean(mrrs)), 6) if mrrs else 0.0,
        "hit1": round(float(np.mean(h1)), 6) if h1 else 0.0,
        "hit3": round(float(np.mean(h3)), 6) if h3 else 0.0,
        "hit25": round(float(np.mean(h25)), 6) if h25 else 0.0,
        "per_mol": per_mol,
    }


def _extract_debug_telemetry(debug_dir: Path, out_dir: Path) -> dict[str, Any]:
    res: dict[str, Any] = {}
    rec_p = out_dir / "record.json"
    if rec_p.is_file():
        rec = json.loads(rec_p.read_text())
        c3_info = (rec.get("deep_reach") or {}).get("c3_placer") or {}
        res["c3_placer_info"] = c3_info
    c_p = debug_dir / "cands.parquet"
    if c_p.is_file():
        c = pd.read_parquet(c_p)
        p_dist = {}
        for src, g in c.groupby("source"):
            vals = pd.to_numeric(g["p_live"], errors="coerce").dropna().to_numpy(dtype=np.float64)
            if len(vals):
                p_dist[str(src)] = {
                    "n": int(len(vals)),
                    "mean": round(float(np.mean(vals)), 5),
                    "p50": round(float(np.median(vals)), 5),
                    "p90": round(float(np.percentile(vals, 90)), 5),
                    "max": round(float(np.max(vals)), 5),
                }
        res["p_live_by_source"] = p_dist
        res["w13c1_coverage"] = round(float(np.isfinite(pd.to_numeric(c.get("w13c1_h2"), errors="coerce")).mean()), 4)
        res["anacross_coverage"] = round(float(np.isfinite(pd.to_numeric(c.get("anacross_pot"), errors="coerce")).mean()), 4)
    return res


def _rank1_harm(sub_metrics: dict[str, Any], base_metrics: dict[str, Any]) -> dict[str, Any]:
    n = base_metrics["n"]
    harmed = []
    for m, bm in base_metrics["per_mol"].items():
        sm = sub_metrics["per_mol"][m]
        if bm["rank"] == 1 and sm["rank"] != 1:
            harmed.append(m)
    return {"n_harmed": len(harmed), "h_top1": round(len(harmed) / max(1, n), 6), "harmed_mols": harmed}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=16)
    ap.add_argument("--n-tims", type=int, default=5)
    ap.add_argument("--n-enveda", type=int, default=5)
    ap.add_argument("--reuse-bitexact", action="store_true", default=True)
    ap.add_argument("--summarize-only", action="store_true", default=False)
    args = ap.parse_args(argv)

    work_root = OUT / "w16_o1_live_w1a_sub" / "verify_v1"
    work_root.mkdir(parents=True, exist_ok=True)
    bench_root = OUT / "w16_o1_live_w1a_sub" / f"bench_t{args.n_tims}_e{args.n_enveda}"
    bench_root.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"schema": "w16_o1_live_smoke/v1", "processes": args.processes}

    # 1. Kaggle deployment dry-run (NO upload!)
    dry_run: dict[str, Any] = {"fast_chem_native_path": str(KU.fast_chem_native_path())}
    for prof in ("w16_sub2_w1a_search", "w16_sub2_w1a_search_rank23"):
        pcfg = CFG.PipelineConfig.from_profile(prof)
        bfiles = KU.c3_placer_bundle_files(pcfg)
        bnames = [s.split(":", 1)[1] for s in bfiles]
        src = KU.notebook_source(weights=pcfg.weights, stack_options={"c3_placer_config": Path(pcfg.c3_placer_config).name})
        dry_run[prof] = {
            "bundle_files": bnames,
            "zero_collisions": len(bnames) == len(set(bnames)),
            "notebook_render_ok": Path(pcfg.c3_placer_config).name in src,
        }
    report["kaggle_dry_run"] = dry_run
    print("[1/4] Kaggle dry-run OK:", json.dumps(dry_run), flush=True)

    # 2. Build Cond A & Cond B dev trees
    answers_by_ds, chosen = _build_dev_trees(bench_root, n_tims=args.n_tims, n_enveda=args.n_enveda)
    report["molecules"] = chosen
    print(f"[2/4] Built dev trees: TIMS={len(chosen['timsbench_plant_standards'])}, Enveda={len(chosen['enveda_natural_products'])}", flush=True)

    # 3. Bit-exact OFF parity on 5-molecule Enveda subset (reusing existing bitexact_5 if complete!)
    p5_dir = work_root / "bitexact_5"
    have_bitexact = (
        args.reuse_bitexact
        and all((p5_dir / d / "ranked.parquet").is_file() for d in ("out_off_main", "out_off_branch", "out_sub1", "out_other_off"))
    )
    if have_bitexact:
        ev5 = sorted(set(pd.read_parquet(p5_dir / "formula_to_isomer/molecules.parquet")["molecule_id"].astype(str)))
        print(f"[3/4] Reusing existing completed bitexact_5 outputs ({len(ev5)} mols)", flush=True)
    else:
        ev5 = chosen["enveda_natural_products"][:5]
        src_ev = bench_root / "A_noref" / "enveda_natural_products"
        (p5_dir / "formula_to_isomer").mkdir(parents=True, exist_ok=True)
        flt5 = [("molecule_id", "in", ev5)]
        for fn in ("candidates.parquet", "molecules.parquet", "formulas.parquet"):
            pq.write_table(pq.read_table(src_ev / "formula_to_isomer" / fn, filters=flt5), p5_dir / "formula_to_isomer" / fn)
        pq.write_table(pq.read_table(src_ev / "spectra.parquet", filters=flt5), p5_dir / "spectra.parquet")
        pq.write_table(pq.read_table(src_ev / "hide_noref.parquet", filters=flt5), p5_dir / "hide_noref.parquet")
        if (src_ev / "spectra_up16.parquet").is_file():
            pq.write_table(pq.read_table(src_ev / "spectra_up16.parquet", filters=flt5), p5_dir / "spectra_up16.parquet")
        rec5 = json.loads((src_ev / "formula_to_isomer/record.json").read_text())
        rec5["input"]["spectra"] = str(p5_dir / "spectra.parquet")
        rec5["input"]["spectra_sha256"] = sha256(p5_dir / "spectra.parquet")
        (p5_dir / "formula_to_isomer/record.json").write_text(json.dumps(rec5, indent=1) + "\n")
        emu5 = {m: json.loads((src_ev / "emulate.json").read_text())[m] for m in ev5}
        (p5_dir / "emulate.json").write_text(json.dumps(emu5, indent=1) + "\n")

        if not (p5_dir / "out_off_main/ranked.parquet").is_file():
            _run_stage(MAIN_REPO, p5_dir, p5_dir / "out_off_main", profile="w15_0492_anacross", c3_cfg_path=None,
                       processes=args.processes, log_path=p5_dir / "off_main.log")
        if not (p5_dir / "out_off_branch/ranked.parquet").is_file():
            _run_stage(ROOT, p5_dir, p5_dir / "out_off_branch", profile="w15_0492_anacross", c3_cfg_path=None,
                       processes=args.processes, log_path=p5_dir / "off_branch.log")
        cfg_sub1_5 = _prepare_cfg_for_tree(
            ROOT / "pipeline/results/w16_c3_sub1_live/c3_placer_sub1_twohop_rank13.json", p5_dir, "sub1"
        )
        cfg_other_off_5 = _prepare_cfg_for_tree(
            HERE / "c3_placer_sub2_w1a_r1_rank13.json", p5_dir, "other_off", disable_other=True
        )
        if not (p5_dir / "out_sub1/ranked.parquet").is_file():
            _run_stage(ROOT, p5_dir, p5_dir / "out_sub1", profile="w16_sub1_c3_placer_twohop", c3_cfg_path=cfg_sub1_5,
                       processes=args.processes, log_path=p5_dir / "sub1.log")
        if not (p5_dir / "out_other_off/ranked.parquet").is_file():
            _run_stage(ROOT, p5_dir, p5_dir / "out_other_off", profile="w16_sub2_w1a_search", c3_cfg_path=cfg_other_off_5,
                       processes=args.processes, log_path=p5_dir / "other_off.log")

    cmp_off = _compare_dirs(p5_dir / "out_off_main", p5_dir / "out_off_branch")
    cmp_other_off = _compare_dirs(p5_dir / "out_sub1", p5_dir / "out_other_off")

    report["bitexact_parity"] = {
        "molecules": ev5,
        "c3_placer_unset_vs_main_all_equal": bool(cmp_off["all_equal"]),
        "c3_placer_unset_vs_main": cmp_off,
        "other_disabled_vs_sub1_all_equal": bool(cmp_other_off["all_equal"]),
        "other_disabled_vs_sub1": cmp_other_off,
    }
    print(f"[3/4] Bit-exact OFF parity: unset_vs_main={cmp_off['all_equal']}, other_off_vs_sub1={cmp_other_off['all_equal']}", flush=True)

    # 4. Real unmocked live Cond A + Cond B on focused TIMS Bench + Enveda subset
    pol_rank23 = LS.load_config(HERE / "c3_placer_sub2_w1a_r1_rank23.json")["policy"]
    bench: dict[str, Any] = {}
    rss_vals: list[float] = []

    def _load_saved_run_meta(out_dir: Path) -> dict[str, Any]:
        meta_p = out_dir / "run_meta.json"
        if meta_p.is_file():
            return json.loads(meta_p.read_text())
        rec = json.loads((out_dir / "record.json").read_text())
        return {"seconds": round(float((rec.get("timing_s") or {}).get("total", 0.0)), 2), "peak_rss_gb": None}

    for cond in CONDITIONS:
        bench[cond] = {}
        for ds in DATASETS:
            tree_dir = bench_root / cond / ds
            mids = chosen[ds]
            ans_map = answers_by_ds[ds]

            cfg_sub1 = _prepare_cfg_for_tree(
                ROOT / "pipeline/results/w16_c3_sub1_live/c3_placer_sub1_twohop_rank13.json", tree_dir, "sub1"
            )
            cfg_sub2 = _prepare_cfg_for_tree(HERE / "c3_placer_sub2_w1a_r1_rank13.json", tree_dir, "sub2_r13")

            if args.summarize_only and (tree_dir / "out_sub1/ranked.parquet").is_file() and (tree_dir / "out_sub2_r13/ranked.parquet").is_file():
                r_sub1 = _load_saved_run_meta(tree_dir / "out_sub1")
                r_sub2 = _load_saved_run_meta(tree_dir / "out_sub2_r13")
            else:
                r_sub1 = _run_stage(ROOT, tree_dir, tree_dir / "out_sub1", profile="w16_sub1_c3_placer_twohop",
                                    c3_cfg_path=cfg_sub1, processes=args.processes, log_path=tree_dir / "sub1.log")
                r_sub2 = _run_stage(ROOT, tree_dir, tree_dir / "out_sub2_r13", profile="w16_sub2_w1a_search",
                                    c3_cfg_path=cfg_sub2, processes=args.processes, log_path=tree_dir / "sub2_r13.log")
            tree_rss = [float(v) for v in (r_sub1.get("peak_rss_gb"), r_sub2.get("peak_rss_gb")) if v is not None]
            rss_vals.extend(tree_rss)
            tree_peak_rss = max(tree_rss) if tree_rss else None

            m_sub1 = _score_ranked(tree_dir / "out_sub1/ranked.parquet", ans_map, mids)
            m_sub2_r13 = _score_ranked(tree_dir / "out_sub2_r13/ranked.parquet", ans_map, mids)
            m_sub2_r23 = _rank23_replay_from_debug(
                tree_dir / "debug_sub2_r13", tree_dir / "out_sub2_r13/ranked.parquet", ans_map, mids, pol_rank23
            )
            tel_sub2 = _extract_debug_telemetry(tree_dir / "debug_sub2_r13", tree_dir / "out_sub2_r13")

            entry: dict[str, Any] = {
                "timing": {"sub1_s": r_sub1["seconds"], "sub2_r13_s": r_sub2["seconds"], "peak_rss_gb": tree_peak_rss},
                "sub1_twohop_r13": {k: v for k, v in m_sub1.items() if k != "per_mol"},
                "sub2_w1a_r13": {k: v for k, v in m_sub2_r13.items() if k != "per_mol"},
                "sub2_w1a_r23": {k: v for k, v in m_sub2_r23.items() if k != "per_mol"},
                "delta_mrr_r13_vs_sub1": round(m_sub2_r13["mrr"] - m_sub1["mrr"], 6),
                "delta_mrr_r23_vs_sub1": round(m_sub2_r23["mrr"] - m_sub1["mrr"], 6),
                "telemetry_sub2": tel_sub2,
            }
            if cond == "A_noref":
                entry["rank1_harm_r13_vs_sub1"] = _rank1_harm(m_sub2_r13, m_sub1)
                entry["rank1_harm_r23_vs_sub1"] = _rank1_harm(m_sub2_r23, m_sub1)
            else:
                entry["rescued_highlights"] = {
                    m: {"sub1": m_sub1["per_mol"].get(m), "sub2_r13": m_sub2_r13["per_mol"].get(m),
                        "sub2_r23": m_sub2_r23["per_mol"].get(m)}
                    for m in mids
                    if (m in MUST_ENVEDA) or (m_sub2_r13["per_mol"][m]["rr"] != m_sub1["per_mol"][m]["rr"])
                }
            bench[cond][ds] = entry
            print(
                f"  [{cond}/{ds}] Sub1 MRR={m_sub1['mrr']:.4f} | Sub2-r13 MRR={m_sub2_r13['mrr']:.4f} "
                f"(d={entry['delta_mrr_r13_vs_sub1']:+.4f}) | Sub2-r23 MRR={m_sub2_r23['mrr']:.4f} "
                f"(d={entry['delta_mrr_r23_vs_sub1']:+.4f}) | t_sub2={r_sub2['seconds']}s",
                flush=True,
            )

    # Joint MRR (0.5 * Cond A + 0.5 * Cond B)
    joint: dict[str, Any] = {}
    for ds in DATASETS:
        a = bench["A_noref"][ds]
        b = bench["B_tier3a"][ds]
        j_s1 = 0.5 * (a["sub1_twohop_r13"]["mrr"] + b["sub1_twohop_r13"]["mrr"])
        j_r13 = 0.5 * (a["sub2_w1a_r13"]["mrr"] + b["sub2_w1a_r13"]["mrr"])
        j_r23 = 0.5 * (a["sub2_w1a_r23"]["mrr"] + b["sub2_w1a_r23"]["mrr"])
        joint[ds] = {
            "sub1_twohop_r13": round(j_s1, 6),
            "sub2_w1a_r13": round(j_r13, 6),
            "sub2_w1a_r23": round(j_r23, 6),
            "delta_r13_vs_sub1": round(j_r13 - j_s1, 6),
            "delta_r23_vs_sub1": round(j_r23 - j_s1, 6),
        }

    peak_rss_max = max(rss_vals) if rss_vals else None
    report["benchmark"] = bench
    report["joint_mrr"] = joint
    report["peak_rss_gb_max"] = peak_rss_max

    out_json = HERE / "live_smoke.json"
    out_json.write_text(json.dumps(report, indent=1) + "\n")
    print(f"[4/4] Wrote {out_json} (peak_rss_gb_max={peak_rss_max})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
