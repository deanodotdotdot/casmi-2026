"""Phase 2 inputs of Deep Research Idea #29: the evaluation cache that the frozen Reach v3 harness reads.

`build --cut K` writes `build/track2_dual_parent_recomb/phase2/cache_k{K}/` in this worktree (never the main
checkout's `build/`, never a link):

- byte-identical COPIES of the installed Reach v2 files that the `live` pool reads
  (`{ds}_{mode}_{wide,mmp_live,glyco_live}_gen_v1.json`), each checked against the SHA-256 in `INSTALLED.json`;
- `{ds}_{mode}_glyco_dpr_gen_v1.json`: the installed `glyco_live` rows, then the dual-parent rows that the FLARE v2 +
  ens4 pre-filter keeps at cut size K. `mA` comes from the Condition-A generation and `mB` from the Condition-B
  generation of the same mode: a Condition-B pool never stands in for Condition A;
- `{ds}_stage2_scores.parquet`: the installed Stage-2 table plus the pairs we scored locally (no pair twice);
- `score_cache_manifest.json`: the installed manifest with each table's path, rows, bytes and SHA-256 replaced, and
  the provenance of the added rows.

The slot. The harness merges one base file, one glyco slot and one MMP slot (`run_phase2_eval.POOLS`). The dual-parent
rows go into the glyco slot, the existing recombination source, flagged `has_glyco_parent` (parent-grounded). Feature
schema v1 maps `glyco_parent` and `mmp_ref_parent` alike onto `has_vnp1`, and the admission rule gives parent-grounded
rows the ordinary slot margin (1.0) and pure seed edits the regio margin (2.5). A dual-parent product is grounded in two
measured reference parents (modified cosine >= 0.45), so the parent-grounded flag is the honest one; under schema v1
the glyco and MMP slots give these rows the same features. The fields the specialist reads: `parent_modcos` (the
better parent's modified cosine), `parent_n_matched` (that parent's matched peaks), `n_routes` (the covering parent
pairs that make the product), `min_seed_rank` 99 (no shortlist seed), no `regio_subfamily`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from pipeline.formula_to_isomer import dual_parent_recomb_gen as DPR
from pipeline.paths import INPUTS, OUT

P1 = OUT / "track2_dual_parent_recomb" / "phase1"
ST2 = OUT / "track2_dual_parent_recomb" / "stage2"
P2 = OUT / "track2_dual_parent_recomb" / "phase2"
INSTALLED_ROOT = INPUTS / "track2_reach_v2"
INSTALLED_CACHE = INSTALLED_ROOT / "score_cache"
DEV_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
MODES = ("noref", "twins")
COPY_POOLS = ("wide_gen_v1", "mmp_live_gen_v1", "glyco_live_gen_v1")
DPR_POOL_FILE = "glyco_dpr_gen_v1"
RAW_CAP = 64
STAGE2_COLS = ["molecule_id", "key", "smiles", "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B",
               "flare_v1", "flare_v2", "glacier_v2", "iceberg_bf"]
STAGE2_RENAME = {"glacier_v2_hybrid": "glacier_v2", "flare_v1_score": "flare_v1", "flare_v2_score": "flare_v2",
                 "iceberg_hybrid": "iceberg_bf"}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_glyco_slot(r: dict[str, Any], prefilter_rank: int) -> dict[str, Any]:
    """One kept dual-parent row in the glyco slot's fields (`deep_reach_stage.merge_reach_v2_sources`)."""
    return {
        "molecule_id": str(r["molecule_id"]), "key": str(r["key"]), "smiles": str(r["smiles"]),
        "formula_key": int(r["formula_key"]), "prior": 0.0,
        "sources": [DPR.SOURCE_DUAL_PARENT], "primary_source": DPR.SOURCE_DUAL_PARENT,
        "has_glyco_parent": True, "has_glyco_core": False,
        "parent_modcos": float(r["parent_modcos"]), "parent_n_matched": int(r["parent_n_matched"]),
        "best_parent_key": str(r["best_parent_key"]), "best_reaction": "dual_parent_recomb",
        "n_routes": int(r["n_routes"]), "min_seed_rank": 99, "ms2_support": 0.0,
        # provenance only (the merge does not read these)
        "parent_key_j": str(r["parent_key_j"]), "pair_modcos_sum": float(r["pair_modcos_sum"]),
        "mask_union": int(r["mask_union"]), "pieces": list(r["pieces"]), "dpr_prefilter_rank": int(prefilter_rank),
    }


def kept_rows(ds: str, mode: str, cond: str, cut: int, ens4: dict, fl2: dict) -> dict[str, list[dict[str, Any]]]:
    g = json.loads((P1 / "gen" / f"{ds}_{mode}_{cond}.json").read_text())
    raw = {m: rr[:RAW_CAP] for m, rr in g["rows"].items()}
    kept = DPR.prefilter_dual_parent(raw, ens4, fl2, cap=int(cut))
    DPR.assert_rows_contract(kept)
    return {m: [to_glyco_slot(r, i + 1) for i, r in enumerate(rr)] for m, rr in kept.items() if rr}


def run_build(cut: int) -> dict[str, Any]:
    inst = json.loads((INSTALLED_ROOT / "INSTALLED.json").read_text())
    inst_sha = {Path(f["path"]).name: f["sha256"] for f in inst["files"]}
    out_dir = P2 / f"cache_k{cut}"
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists: remove it first (one writer per output directory)")
    out_dir.mkdir(parents=True)
    rec: dict[str, Any] = {"cut": cut, "installed_root": str(INSTALLED_ROOT), "copies": {}, "dual_parent": {}, "stage2": {}}
    scored = json.loads((ST2 / f"scored_k{cut}.json").read_text())["datasets"]
    for ds in DEV_DATASETS:
        # 1. copies of the installed live-pool files
        for mode in MODES:
            for pool in COPY_POOLS:
                name = f"{ds}_{mode}_{pool}.json"
                src = INSTALLED_CACHE / name
                dst = out_dir / name
                shutil.copyfile(src, dst)
                sha = _sha256(dst)
                if sha != inst_sha[name]:
                    raise SystemExit(f"{dst}: SHA-256 {sha} differs from INSTALLED.json")
                rec["copies"][name] = {"bytes": dst.stat().st_size, "sha256": sha}
        # 2. glyco slot + dual-parent rows, per mode and condition
        e = pd.read_parquet(P1 / "scores" / f"{ds}_stage1_ens4.parquet")
        f = pd.read_parquet(P1 / "scores" / f"{ds}_stage1_flare2.parquet")
        ens4 = {(a, b): float(v) for a, b, v in zip(e["molecule_id"], e["smiles"], e["score"])}
        fl2 = {(a, b): float(v) for a, b, v in zip(f["molecule_id"], f["smiles"], f["score"])}
        dp_pairs: set[tuple[str, str]] = set()
        for mode in MODES:
            gly = json.loads((INSTALLED_CACHE / f"{ds}_{mode}_glyco_live_gen_v1.json").read_text())
            out = {}
            st = {}
            for cond, slot in (("A", "mA"), ("B", "mB")):
                dp = kept_rows(ds, mode, cond, cut, ens4, fl2)
                merged = {str(m): list(v) for m, v in gly[slot].items()}
                n_rows = 0
                for m, rr in dp.items():
                    merged.setdefault(str(m), []).extend(rr)
                    n_rows += len(rr)
                    dp_pairs.update((str(m), str(r["key"])) for r in rr)
                out[slot] = merged
                st[slot] = {"dual_parent_rows": n_rows, "molecules_with_rows": len(dp)}
            p = out_dir / f"{ds}_{mode}_{DPR_POOL_FILE}.json"
            p.write_text(json.dumps(out) + "\n")
            rec["dual_parent"][f"{ds}_{mode}"] = {**st, "file": p.name, "bytes": p.stat().st_size, "sha256": _sha256(p)}
        # 3. Stage-2 table: installed rows + our scored rows; every dual-parent pair must be scored exactly once
        base = pd.read_parquet(INSTALLED_CACHE / f"{ds}_stage2_scores.parquet")[STAGE2_COLS]
        parts = [base]
        if ds in scored:
            mine = pd.read_parquet(scored[ds]["scores"]).rename(columns=STAGE2_RENAME)[STAGE2_COLS]
            parts.append(mine)
        allsc = pd.concat(parts, ignore_index=True)
        allsc["molecule_id"] = allsc["molecule_id"].astype(str)
        allsc["key"] = allsc["key"].astype(str)
        if allsc.duplicated(["molecule_id", "key"]).any():
            raise SystemExit(f"[{ds}] a (molecule, key) pair is scored twice")
        have = set(zip(allsc["molecule_id"], allsc["key"]))
        miss = dp_pairs - have
        if miss:
            raise SystemExit(f"[{ds}] {len(miss)} kept dual-parent pairs have no Stage-2 score")
        allsc = allsc.sort_values(["molecule_id", "key"]).reset_index(drop=True)
        sp = out_dir / f"{ds}_stage2_scores.parquet"
        allsc.to_parquet(sp, index=False, compression="zstd")
        rec["stage2"][ds] = {"path": str(sp), "rows": int(len(allsc)), "installed_rows": int(len(base)),
                             "added_rows": int(len(allsc) - len(base)), "bytes": sp.stat().st_size, "sha256": _sha256(sp),
                             "dual_parent_pairs": len(dp_pairs),
                             "dual_parent_pairs_already_installed": len(dp_pairs & set(zip(base["molecule_id"].astype(str), base["key"].astype(str)))),
                             "glacier_finite": int(allsc["glacier_v2"].notna().sum()),
                             "iceberg_finite": int(allsc["iceberg_bf"].notna().sum())}
        _log(f"[{ds}] {rec['stage2'][ds]}")
    # 4. the manifest the harness checks (`score_inputs(require_manifest=True)`)
    man = json.loads((INSTALLED_CACHE / "score_cache_manifest.json").read_text())
    man["installed_datasets"] = man["datasets"]
    man["datasets"] = {ds: {k: v for k, v in rec["stage2"][ds].items() if k in ("path", "rows", "bytes", "sha256", "glacier_finite", "iceberg_finite")}
                       for ds in DEV_DATASETS}
    man["total_rows"] = int(sum(v["rows"] for v in rec["stage2"].values()))
    man["dual_parent_recomb"] = {"cut": cut, "local_scores": scored, "note": "installed Reach v2 tables + Idea #29 pairs scored on CPU (colab_batch_score --mode local, same checkpoints)"}
    (out_dir / "score_cache_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    rec["manifest_sha256"] = _sha256(out_dir / "score_cache_manifest.json")
    (P2 / f"cache_k{cut}.record.json").write_text(json.dumps(rec, indent=1) + "\n")
    _log(f"cache written: {out_dir}")
    return rec


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("build",))
    ap.add_argument("--cut", type=int, required=True)
    a = ap.parse_args(argv)
    run_build(a.cut)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
