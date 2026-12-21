"""CPU top-up of the Stage-2 scores: the pooled pairs that the four Colab shards do not hold.

The Colab plan was written before the GNPS timsTOF stress twins pass had its `mmp`, `mmp_live` and `glyco_live`
pools (`plan_partial.py`). Once every pool file exists:

  audit     every (molecule_id, key) pair of every pool file, both modes and both conditions, against the pairs
            of the shards; also counts the pairs whose one 14-character key comes with two or more SMILES
            (tautomers or other spellings: the plan scores the first SMILES it sees). Writes `topup_audit.json`.
  prepare   if 10,000 pairs or fewer are missing: `colab_plan/topup/{candidates,spectra}.parquet` and
            `topup_plan.json` with the exact CPU command (`colab_batch_score.py --mode local`, profile
            `wave_d_s4_t1a`, the same checkpoint files as the Colab shards, `--no-local-stores`, 6 processes).
            If more are missing, it writes nothing and says so (one more Colab shard is needed instead).

`run_phase2_eval.py ingest` then takes the four shard outputs and `colab_plan/topup/out`, and fails closed if any
pooled pair has no score.

    .venv/bin/python -I pipeline/results/track2_reach_v3_placement/topup.py audit
    .venv/bin/python -I pipeline/results/track2_reach_v3_placement/topup.py prepare
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.isomer_rank import colab_batch_score as CBS  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

MAX_CPU_PAIRS = 10_000
CPU_PROCESSES = 6
CKPT_FLAGS = {
    "glacier_v2_pos": "--glacier-pos-ckpt", "glacier_v2_neg": "--glacier-neg-ckpt",
    "flare_v1": "--flare-v1-ckpt", "flare_v2": "--flare-v2-ckpt", "iceberg": "--iceberg-ckpt",
}


def _brp():
    spec = importlib.util.spec_from_file_location("build_reach_pool", HERE / "build_reach_pool.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def union_pairs(brp) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], set[str]]]:
    """All pooled pairs with their first-seen SMILES, in `run_plan`'s order; and every SMILES seen per pair."""
    first: dict[tuple[str, str], dict[str, Any]] = {}
    smis: dict[tuple[str, str], set[str]] = {}
    for ds in DC.DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        for mode in brp.MODES:
            for pool in brp.POOL_FILES:
                gp = brp.gen_path(ds, mode, pool)
                if not gp.is_file():
                    raise FileNotFoundError(gp)
                d = json.loads(gp.read_text(encoding="utf-8"))
                for cond in ("mA", "mB"):
                    for mid, rows in d[cond].items():
                        for r in rows:
                            pk = (str(mid), str(r["key"]))
                            smis.setdefault(pk, set()).add(str(r["smiles"]))
                            if pk not in first:
                                first[pk] = {"molecule_id": pk[0], "key": pk[1], "smiles": str(r["smiles"]), "dataset": ds}
    return first, smis


def shard_pairs(plan_dir: Path) -> set[tuple[str, str]]:
    summ = json.loads((plan_dir / "plan_summary.json").read_text(encoding="utf-8"))
    out: set[tuple[str, str]] = set()
    for pl in summ["plans"].values():
        c = pq.read_table(pl["candidates"], columns=["molecule_id", "key"]).to_pandas().astype(str)
        out |= set(zip(c["molecule_id"], c["key"]))
    return out


def run_audit() -> dict[str, Any]:
    brp = _brp()
    first, smis = union_pairs(brp)
    planned = shard_pairs(brp.PLAN_DIR)
    missing = sorted(set(first) - planned)
    extra = sorted(planned - set(first))
    multi = {pk for pk, s in smis.items() if len(s) > 1}
    rec = {
        "total_pooled_pairs": len(first),
        "pairs_in_shards": len(planned),
        "missing_from_shards": len(missing),
        "missing_by_dataset": {ds: sum(1 for pk in missing if first[pk]["dataset"] == ds) for ds in DC.DEV_DATASETS},
        "in_shards_not_pooled": len(extra),
        "pairs_with_several_smiles": len(multi),
        "pairs_with_several_smiles_by_dataset": {ds: sum(1 for pk in multi if first[pk]["dataset"] == ds) for ds in DC.DEV_DATASETS},
        "max_smiles_per_pair": max((len(s) for s in smis.values()), default=0),
        "rule": "one Stage-2 score per (molecule_id, key): the SMILES first seen in dataset, mode (noref, twins), "
                "pool (wide, unified, mmp, mmp_live, glyco_live), condition (A, B) order",
    }
    if extra:
        raise RuntimeError(f"{len(extra)} shard pairs are in no pool file")
    DC._atomic_write_json(HERE / "topup_audit.json", rec)
    print(json.dumps(rec, indent=1))
    return rec


def run_prepare() -> dict[str, Any]:
    brp = _brp()
    first, _ = union_pairs(brp)
    missing = sorted(set(first) - shard_pairs(brp.PLAN_DIR))
    if not missing:
        print("no pair is missing: no top-up needed")
        return {}
    if len(missing) > MAX_CPU_PAIRS:
        raise SystemExit(f"{len(missing):,} pairs missing (> {MAX_CPU_PAIRS:,}): plan one more Colab shard instead")
    tdir = brp.PLAN_DIR / "topup"
    tdir.mkdir(parents=True, exist_ok=True)
    cand = pd.DataFrame([first[pk] for pk in missing])
    cand_p = tdir / "candidates.parquet"
    DC._atomic_write_parquet(cand_p, cand[["molecule_id", "key", "smiles"]].sort_values(["molecule_id", "key"]).reset_index(drop=True))
    parts = []
    for ds in DC.DEV_DATASETS:
        mids = sorted(set(cand.loc[cand["dataset"] == ds, "molecule_id"]))
        if not mids:
            continue
        sp = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        CBS.enforce_casmi_lock(dataset=ds, spectra_path=sp)
        parts.append(pq.read_table(sp, filters=[("molecule_id", "in", mids)]))
    spec_p = tdir / "spectra.parquet"
    pq.write_table(pa.concat_tables(parts, promote_options="default"), spec_p, compression="zstd")
    # The same checkpoint files as the Colab shards (shard_0's upload list).
    up = json.loads((brp.PLAN_DIR / "shard_0" / "plan.json").read_text(encoding="utf-8"))["upload_files"]
    ck = {u["label"].split(":", 1)[1]: u["path"] for u in up if str(u["label"]).startswith("ckpt:")}
    ranker = ",".join(ck[f"ens4_{i}"] for i in range(4))
    flags = " ".join(f"{CKPT_FLAGS[k]} {ck[k]}" for k in CKPT_FLAGS)
    out_dir = tdir / "out"
    cmd = (
        f"OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/isomer_rank/colab_batch_score.py --mode local "
        f"--candidates {cand_p} --spectra {spec_p} --out {out_dir} --profile wave_d_s4_t1a "
        f"--scorers ens4,glacier_v2,flare_v1,flare_v2,iceberg --device cpu --processes {CPU_PROCESSES} --threads 1 "
        f"--no-local-stores --flare-mol-batch-size 256 --ranker-ckpts {ranker} {flags}"
    )
    rec = {
        "candidates": str(cand_p), "candidates_sha256": _sha(cand_p), "spectra": str(spec_p), "spectra_sha256": _sha(spec_p),
        "n_rows": len(cand), "n_molecules": int(cand["molecule_id"].nunique()),
        "by_dataset": cand["dataset"].value_counts().sort_index().to_dict(),
        "checkpoints": ck, "out_dir": str(out_dir), "command": cmd,
    }
    DC._atomic_write_json(tdir / "topup_plan.json", rec)
    print(json.dumps({k: rec[k] for k in ("n_rows", "n_molecules", "by_dataset", "candidates_sha256")}, indent=1))
    print(cmd)
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("audit", "prepare"))
    args = ap.parse_args(argv)
    run_audit() if args.cmd == "audit" else run_prepare()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
