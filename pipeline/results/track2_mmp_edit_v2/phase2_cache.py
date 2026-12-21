"""Phase 2 inputs of Deep Research Idea #19: the evaluation cache that the frozen Reach v3 harness reads.

`build` runs after `stage2_merge_plan.py verify-split` has passed. It completes this worktree's
`build/track2_mmp_edit_v2/phase2_cache/` (never the main checkout's `build/`, never a link), next to the
Stage-2 tables that `verify-split` wrote there (`<DS>_stage2_scores.parquet`: a copy of the installed rows
plus this run's rows):

- byte-identical COPIES of the installed Reach v2 generator files that the `live` pool reads
  (`<DS>_<mode>_{wide,glyco_live,mmp_live}_gen_v1.json`), each checked against the SHA-256 in `INSTALLED.json`;
- `<DS>_<mode>_mmp_live_v2_gen_v1.json`: per condition and molecule, the installed `mmp_live` rows, then the
  v2 rows of the `live` subtraction at `k = 8` (`four_cases.py`), in the row format of the live generator
  (`mmp_edit_gen.merge_mmp_sources`): `sources`, `mmp_parent_modcos`, `mmp_count`, `mmp_type`, `n_routes`,
  `mmp_seed_ens4` for seed edits. A v2 key that both Mode B (a grounded parent) and Mode A (a seed) made
  carries both sources and two routes, as in the live generator. The rows carry no `seed_rank`,
  `parent_modcos` or `parent_n_matched`, which the live rows do not carry either, so the specialist reads the
  same fields for a v2 row as for a live row. `ms2_support` is 0 for every MMP row (only glyco rows carry
  MS/MS support). Provenance fields start with `v2_` (the merge does not read them);
- `<DS>_<mode>_mmp_live_v2k4_gen_v1.json`: the same with the v2 rows of pre-filter rank 1 to 4 only (a
  reading reported for information, not gated);
- `<DS>_<mode>_mmp_live_v2x_gen_v1.json`: the `k = 8` file without the v2 rows of the two-SMILES pairs
  (the reviewer's sensitivity reading (b));
- `two_smiles_pairs.json`: the `(molecule_id, key)` pairs whose v2 row carries another SMILES than the
  Stage-2 score row of the pair (the score was computed on another tautomer, stereoisomer or protonation
  state of the same key), and the Condition B answers among them (sensitivity reading (a));
- `score_cache_manifest.json`: the installed manifest with each Stage-2 table's path, rows, bytes and
  SHA-256 replaced, and the provenance of this run.

Labels: the truth keys only mark which two-SMILES pairs are answers, for the sensitivity reading; they never
choose a row. Folds 0-4 only; ZERO reads of CASMI 2022 transfer or CASMI 2017; no GPU.

Run: `.venv/bin/python -I pipeline/results/track2_mmp_edit_v2/phase2_cache.py build`
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import pyarrow.parquet as pq

from pipeline.paths import INPUTS, OUT

RES_DIR = Path(__file__).resolve().parent
BASE = OUT / "track2_mmp_edit_v2"
CACHE_DIR = BASE / "phase2_cache"
SEL_DIR = BASE / "score_cache"                   # `four_cases.py` outputs (v2 rows of the live subtraction)
INSTALLED_ROOT = INPUTS / "track2_reach_v2"
INSTALLED_CACHE = INSTALLED_ROOT / "score_cache"
DEV04 = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
MODES = ("noref", "twins")
COPY_POOLS = ("wide_gen_v1", "glyco_live_gen_v1", "mmp_live_gen_v1")
SEL_FILE = "mmp_v2_gen_v1"
# The three MMP slot files of Phase 2 (`run_phase2_eval.POOL_FILES` names, registered by `phase2_driver.py`).
VARIANT_FILES = {"k8": "mmp_live_v2_gen_v1", "k4": "mmp_live_v2k4_gen_v1", "x": "mmp_live_v2x_gen_v1"}
K_MAIN, K_SMALL = 8, 4
SOURCE_PARENT, SOURCE_SEED = "mmp_ref_parent", "mmp_seed_df0"
STAGE2_COLS = ("molecule_id", "key", "smiles", "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B",
               "flare_v1", "flare_v2", "glacier_v2", "iceberg_bf")
# Fields the Reach v2 merge reads from an MMP row besides the live generator's own: a v2 row must not carry them.
FORBIDDEN_IN_ROW = ("seed_rank", "min_seed_rank", "parent_modcos", "parent_n_matched", "matched_peaks", "source",
                    "has_mmp_parent", "has_mmp_seed", "best_parent_key", "best_reaction", "mmp_tx", "parent_key")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(p: Path, obj: Any) -> None:
    tmp = p.with_name(f".{p.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=None if p.name.endswith("_gen_v1.json") else 1, default=str) + "\n", encoding="utf-8")
    tmp.replace(p)


# --------------------------------------------------------------------------- pure functions (unit-tested)

def to_live_rows(mid: str, sel: Sequence[Mapping[str, Any]], raw_seed_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One molecule's selected v2 rows in the live generator's format (`mmp_edit_gen.merge_mmp_sources`).

    `sel` are the pre-filter's top rows (`source` `mmp_ref_parent` or `mmp_seed_df0`, each key once, `pf_rank`
    1..k). `raw_seed_rows` are all Mode A (seed) rows that the v2 generator made for this molecule and case: a
    selected Mode B key that Mode A also made gets the seed source and a second route, as in the live merge."""
    from pipeline.formula_to_isomer import mmp_edit_gen as MEG

    keys = [str(r["key"]) for r in sel]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{mid}: a v2 key is selected twice")
    parents = [r for r in sel if r["source"] == SOURCE_PARENT]
    seeds = [r for r in sel if r["source"] == SOURCE_SEED]
    if len(parents) + len(seeds) != len(sel):
        raise ValueError(f"{mid}: a selected row has another source than {SOURCE_PARENT!r} or {SOURCE_SEED!r}")
    seed_by_key: dict[str, Mapping[str, Any]] = {}
    for r in raw_seed_rows:
        seed_by_key.setdefault(str(r["key"]), r)
    also_seed = [seed_by_key[str(r["key"])] for r in parents if str(r["key"]) in seed_by_key]
    merged = MEG.merge_mmp_sources([mid], {mid: parents}, {mid: [*seeds, *also_seed]})[mid]
    prov = {str(r["key"]): r for r in sel}
    out: list[dict[str, Any]] = []
    for row in merged:
        r = prov[row["key"]]
        row = dict(row)
        row["ms2_support"] = 0.0
        row["v2_pf_rank"] = int(r["pf_rank"])
        row["v2_gen_mode"] = str(r.get("gen_mode", r.get("mode", "")))
        row["v2_mmp_tx"] = str(r.get("mmp_tx", ""))
        row["v2_parent_key"] = str(r.get("parent_key", ""))
        row["v2_seed_rank"] = int(r["seed_rank"]) if r.get("seed_rank") is not None else None
        bad = [f for f in FORBIDDEN_IN_ROW if f in row]
        if bad:
            raise ValueError(f"{mid}: v2 row {row['key']} carries {bad}, which live rows do not")
        out.append(row)
    return out


def combine_slot(live: Mapping[str, Sequence[Mapping[str, Any]]], v2: Mapping[str, Sequence[Mapping[str, Any]]],
                 *, max_rank: int | None = None, drop_pairs: set[tuple[str, str]] | None = None) -> tuple[dict[str, list[dict[str, Any]]], int]:
    """The installed `mmp_live` rows of one condition, then the v2 rows (pre-filter rank <= `max_rank`, without
    `drop_pairs`). Fails if a v2 key is already in the molecule's `mmp_live` rows. Returns (slot, v2 rows added)."""
    out = {str(m): [dict(r) for r in rows] for m, rows in live.items()}
    n = 0
    for m, rows in v2.items():
        m = str(m)
        have = {str(r["key"]) for r in out.get(m, ())}
        for r in rows:
            k = str(r["key"])
            if max_rank is not None and int(r["v2_pf_rank"]) > max_rank:
                continue
            if drop_pairs and (m, k) in drop_pairs:
                continue
            if k in have:
                raise ValueError(f"{m}: v2 key {k} is already in the installed mmp_live rows")
            out.setdefault(m, []).append(dict(r))
            n += 1
    return out, n


def two_smiles_pairs(v2_rows: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
                     score_smiles: Mapping[tuple[str, str], str]) -> dict[tuple[str, str], dict[str, Any]]:
    """Pairs whose v2 row (in any case) carries another SMILES than the Stage-2 score row of the pair.

    `v2_rows` is {case: {molecule_id: rows}}. Returns {(molecule_id, key): {"score_smiles", "row_smiles", "cases"}}.
    A pair without a score row is an error (verify-split guarantees one)."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for case, by_mol in v2_rows.items():
        for m, rows in by_mol.items():
            for r in rows:
                pk = (str(m), str(r["key"]))
                if pk not in score_smiles:
                    raise ValueError(f"{pk} has no Stage-2 score row")
                if str(r["smiles"]) != score_smiles[pk]:
                    rec = out.setdefault(pk, {"score_smiles": score_smiles[pk], "row_smiles": [], "cases": []})
                    if str(r["smiles"]) not in rec["row_smiles"]:
                        rec["row_smiles"].append(str(r["smiles"]))
                    rec["cases"].append(case)
    return out


# --------------------------------------------------------------------------- build

def _case_raw_seeds(ds: str, mode: str, cond: str) -> dict[str, list[dict[str, Any]]]:
    sys.path.insert(0, str(RES_DIR))
    from four_cases import case_path  # noqa: E402

    rec = json.loads(case_path(ds, mode, cond).read_text(encoding="utf-8"))
    return {str(m): rows for m, rows in rec["v2_a"].items()}


def _check_verify(verify_json: Path, stage2_dir: Path) -> dict[str, Any]:
    v = json.loads(verify_json.read_text(encoding="utf-8"))
    if not v.get("ok"):
        raise SystemExit(f"{verify_json} is not ok: run `stage2_merge_plan.py verify-split` first")
    for ds in DEV04:
        f = v["phase2_cache_files"][ds]
        p = stage2_dir / f"{ds}_stage2_scores.parquet"
        if _sha256(p) != f["sha256"]:
            raise SystemExit(f"{p}: SHA-256 differs from {verify_json.name}")
    return v


def run_build(*, stage2_dir: Path, out_dir: Path, verify_json: Path | None, dry_run: bool) -> dict[str, Any]:
    from pipeline.evaluation import dev04_cube as DC
    from pipeline.evaluation import judge as J
    from pipeline.isomer_rank import colab_batch_score as CBS

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    verify = None if dry_run else _check_verify(verify_json or RES_DIR / "stage2_scores_verify.json", stage2_dir)
    inst = json.loads((INSTALLED_ROOT / "INSTALLED.json").read_text(encoding="utf-8"))
    inst_sha = {Path(f["path"]).name: f["sha256"] for f in inst["files"]}
    _, _, base, _ = DC.load_cube(DC.resolve_cube_dir(), channels=[])
    truth = J._load_truth_keys(list(DEV04), base=base)
    rec: dict[str, Any] = {"dry_run": dry_run, "installed_root": str(INSTALLED_ROOT), "copies": {}, "stage2": {},
                           "slots": {}, "two_smiles": {}, "k_main": K_MAIN, "k_small": K_SMALL,
                           "variant_files": VARIANT_FILES, "casmi_files_read": 0}
    all_two: list[dict[str, Any]] = []
    for ds in DEV04:
        CBS.enforce_casmi_lock(dataset=ds)
        # 1. the Stage-2 table (installed rows + this run's rows), checked by verify-split
        src = stage2_dir / f"{ds}_stage2_scores.parquet"
        dst = out_dir / src.name
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        sc = pq.read_table(dst).to_pandas()
        if list(sc.columns)[:len(STAGE2_COLS)] != list(STAGE2_COLS):
            raise SystemExit(f"{dst}: columns {list(sc.columns)} are not the harness's")
        if sc.duplicated(["molecule_id", "key"]).any():
            raise SystemExit(f"{dst}: a pair is scored twice")
        score_smiles = dict(zip(zip(sc["molecule_id"].astype(str), sc["key"].astype(str)), sc["smiles"].astype(str)))
        rec["stage2"][ds] = {"path": str(dst), "rows": int(len(sc)), "bytes": dst.stat().st_size, "sha256": _sha256(dst),
                             "glacier_finite": int(sc["glacier_v2"].notna().sum()), "iceberg_finite": int(sc["iceberg_bf"].notna().sum())}
        # 2. copies of the installed live-pool generator files
        for mode in MODES:
            for pool in COPY_POOLS:
                name = f"{ds}_{mode}_{pool}.json"
                shutil.copyfile(INSTALLED_CACHE / name, out_dir / name)
                sha = _sha256(out_dir / name)
                if sha != inst_sha[name]:
                    raise SystemExit(f"{out_dir / name}: SHA-256 {sha} differs from INSTALLED.json")
                rec["copies"][name] = {"bytes": (out_dir / name).stat().st_size, "sha256": sha}
        # 3. the v2 rows in the live format, per mode and condition
        v2_live: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {}
        for mode in MODES:
            sel = json.loads((SEL_DIR / f"{ds}_{mode}_{SEL_FILE}.json").read_text(encoding="utf-8"))
            v2_live[mode] = {}
            for cond, slot in (("A", "mA"), ("B", "mB")):
                raw = _case_raw_seeds(ds, mode, cond)
                v2_live[mode][slot] = {str(m): to_live_rows(str(m), rows, raw.get(str(m), ())) for m, rows in sel[slot].items() if rows}
        cases = {f"{mode}_{slot}": v2_live[mode][slot] for mode in MODES for slot in ("mA", "mB")}
        two = two_smiles_pairs(cases, score_smiles)
        drop = set(two)
        rows_two = []
        for (m, k), info in sorted(two.items()):
            is_ans = k in truth.get(m, set())
            rows_two.append({"dataset": ds, "molecule_id": m, "key": k, "answer": is_ans, **info})
        all_two += rows_two
        rec["two_smiles"][ds] = {"pairs": len(two), "answers": sum(r["answer"] for r in rows_two),
                                 "v2_rows": sum(len(v["cases"]) for v in two.values())}
        # 4. the three MMP slot files
        for mode in MODES:
            live = json.loads((out_dir / f"{ds}_{mode}_mmp_live_gen_v1.json").read_text(encoding="utf-8"))
            for var, fname in VARIANT_FILES.items():
                doc: dict[str, Any] = {}
                st: dict[str, Any] = {}
                for slot in ("mA", "mB"):
                    doc[slot], n = combine_slot(live[slot], v2_live[mode][slot],
                                                max_rank=K_SMALL if var == "k4" else None,
                                                drop_pairs=drop if var == "x" else None)
                    st[slot] = {"v2_rows": n, "mmp_live_rows": sum(len(v) for v in live[slot].values())}
                p = out_dir / f"{ds}_{mode}_{fname}.json"
                _write_json(p, doc)
                rec["slots"][p.name] = {**st, "bytes": p.stat().st_size, "sha256": _sha256(p)}
        _log(f"[{ds}] stage2 {rec['stage2'][ds]['rows']:,} rows; two-SMILES {rec['two_smiles'][ds]}; "
             + ", ".join(f"{n}: A {v['mA']['v2_rows']} B {v['mB']['v2_rows']}" for n, v in rec["slots"].items() if n.startswith(f"{ds}_noref")))
    _write_json(out_dir / "two_smiles_pairs.json", {
        "what": "v2 rows whose SMILES differs from the Stage-2 score row of their (molecule_id, key) pair",
        "pairs": len(all_two), "answer_pairs": [r for r in all_two if r["answer"]],
        "answer_molecules": sorted({r["molecule_id"] for r in all_two if r["answer"]}), "rows": all_two,
    })
    rec["two_smiles"]["total_pairs"] = len(all_two)
    rec["two_smiles"]["answer_molecules"] = sorted({r["molecule_id"] for r in all_two if r["answer"]})
    rec["two_smiles"]["sha256"] = _sha256(out_dir / "two_smiles_pairs.json")
    # 5. the manifest the harness checks (`score_inputs(require_manifest=True)`)
    man = json.loads((INSTALLED_CACHE / "score_cache_manifest.json").read_text(encoding="utf-8"))
    man["installed_datasets"] = man["datasets"]
    man["datasets"] = {ds: {k: v for k, v in rec["stage2"][ds].items()} for ds in DEV04}
    man["total_rows"] = int(sum(v["rows"] for v in rec["stage2"].values()))
    man["mmp_edit_v2"] = {
        "dry_run": dry_run,
        "note": "installed Reach v2 tables + the Idea #19 pairs of session mmp-v2-all (same profile and checkpoints; "
                "checked by stage2_merge_plan.py verify-split)",
        "verify": None if verify is None else {"sessions": verify.get("sessions"),
                                               "installed_checkpoints": verify.get("installed_checkpoints")},
    }
    _write_json(out_dir / "score_cache_manifest.json", man)
    rec["manifest_sha256"] = _sha256(out_dir / "score_cache_manifest.json")
    _write_json(out_dir / "phase2_cache.record.json", rec)
    _log(f"cache written: {out_dir} (two-SMILES pairs {len(all_two)}, answer molecules {rec['two_smiles']['answer_molecules']})")
    return rec


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("build",))
    ap.add_argument("--stage2-dir", type=Path, default=CACHE_DIR, help="folder of verify-split's <DS>_stage2_scores.parquet")
    ap.add_argument("--out", type=Path, default=CACHE_DIR)
    ap.add_argument("--verify-json", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="skip the verify-split check (made-up scores; never for Phase 2)")
    a = ap.parse_args(argv)
    if a.dry_run and Path(a.out).resolve() == CACHE_DIR.resolve():
        raise SystemExit("a dry run must not write the Phase 2 cache folder")
    run_build(stage2_dir=a.stage2_dir, out_dir=a.out, verify_json=a.verify_json, dry_run=a.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
