"""Phase 1, step 3: the Stage-2 candidate tables of `mmp_edit` v2 after the Stage-1 pre-filter.

For each dev04 dataset (folds 0-4), takes the v2 added pool of every molecule (v2 keys that the v1
pool lacks, `stage1_prefilter._added_pool`), ranks it with the saved `FLARE v2 + ens4` Stage-1 scores
(`deep_reach_wide.score_and_select_pool_for_mol`) and keeps the top `--k`. Writes
`build/track2_mmp_edit_v2/stage2_candidates/<dataset>.parquet` with columns `(molecule_id, key, smiles)`,
the input of `pipeline/isomer_rank/colab_batch_score.py`, and `stage2_candidates_k<k>.json` here.

These pairs are net-new against the v1 pool only. The Reach v2 score cache (being rebuilt by another
worker) can only lower the count further.

Run: `.venv/bin/python -I pipeline/results/track2_mmp_edit_v2/stage2_candidates.py --k 3`
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.paths import OUT

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage1_prefilter import CACHE, DEV04, SOURCE, _added_pool  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
OUT_DIR = OUT / "track2_mmp_edit_v2" / "stage2_candidates"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--datasets", nargs="*", default=list(DEV04))
    args = ap.parse_args()
    cfg = DRW.WideStage1Config()
    per_ds: dict[str, dict] = {}
    for ds in args.datasets:
        rec = json.loads((CACHE / f"{ds}_stage1.json").read_text(encoding="utf-8"))
        t = pq.read_table(CACHE / f"{ds}_prefilter_scores.parquet").to_pydict()
        ens4 = {(m, s): e for m, s, e in zip(t["molecule_id"], t["smiles"], t["ens4_z"])}
        fl2 = {(m, s): f for m, s, f in zip(t["molecule_id"], t["smiles"], t["flare_v2"])}
        rows_out: list[dict] = []
        n_mol_with = 0
        scored = set(t["molecule_id"])
        for m in rec["mids"]:
            pool = _added_pool(rec, m, None)
            if not pool or m not in scored:  # not scored = absent from the known set (see stage1_prefilter.py)
                continue
            e_map = {str(r["smiles"]): ens4.get((m, str(r["smiles"])), float("nan")) for r in pool}
            f_map = {str(r["smiles"]): fl2.get((m, str(r["smiles"])), float("nan")) for r in pool}
            sel = DRW.score_and_select_pool_for_mol(
                pool, source=SOURCE, cap=args.k, ens4_scores=e_map, flare2_scores=f_map, cfg=cfg, buffer_extra=0,
            )
            n_mol_with += int(bool(sel))
            for r in sel:
                rows_out.append({"molecule_id": m, "key": str(r["key"]), "smiles": str(r["smiles"]),
                                 "mmp_type": r.get("mmp_type"), "mode": r.get("mode"),
                                 "stage1_pf_score": float(r.get("stage1_pf_score", float("nan")))})
        df = pd.DataFrame(rows_out).drop_duplicates(subset=["molecule_id", "key"]).reset_index(drop=True)
        p = OUT_DIR / f"{ds}.parquet"
        DC._atomic_write_parquet(p, df)
        per_ds[ds] = {
            "pairs": int(len(df)),
            "molecules_with_pairs": n_mol_with,
            "unique_smiles": int(df["smiles"].nunique()) if len(df) else 0,
            "by_type": df["mmp_type"].value_counts().to_dict() if len(df) else {},
            "path": str(p),
            "bytes": p.stat().st_size,
            "sha256": _sha256(p),
        }
        print(ds, json.dumps({k: v for k, v in per_ds[ds].items() if k != "path"}), flush=True)
    report = {
        "k": args.k,
        "net_new_against": "v1 mmp pool only (Reach v2 score cache not yet rebuilt)",
        "datasets": per_ds,
        "total_pairs": sum(v["pairs"] for v in per_ds.values()),
        "local_cpu_limit": 10_000,
        "casmi_files_read": 0,
    }
    (RES_DIR / f"stage2_candidates_k{args.k}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("total_pairs", report["total_pairs"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
