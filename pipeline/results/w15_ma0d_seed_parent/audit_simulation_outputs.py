"""Inventory empty frozen-simulator outputs without rerunning or selecting models."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pyarrow as pa
import pyarrow.parquet as pq
from pipeline.paths import OUT


def main():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    dest = Path(__file__).resolve().parent
    execution = json.loads((dest / "fixed_arm_execution.json").read_text())
    assert all(execution["arms"][arm]["exit_code"] == 0 for arm in ("same", "cross"))
    base = OUT / "w15_ma0d_seed_parent/shift_simulations"
    latest, occurrences, rows = {}, [], 0
    shards = sorted(base.glob("part-*.parquet"))
    for path in shards:
        path.resolve().relative_to(base.resolve())
        for row in pq.read_table(path).to_pylist():
            rows += 1
            key = row["smiles"], row["polarity"]
            empty = not row["mz"] or not row["w"]
            latest[key] = empty
            if empty:
                occurrences.append(dict(smiles=key[0], polarity=key[1], shard=str(path)))
    records = {arm: json.loads((dest / f"parent_feature_record_{arm}.json").read_text())
               for arm in ("same", "cross")}
    result = dict(
        scope="experiment-owned simulation shards only; pre-existing store entries are not rescanned",
        shards=len(shards), rows=rows, unique_smiles_polarity=len(latest),
        final_empty_outputs=[dict(smiles=s, polarity=p) for (s, p), empty in sorted(latest.items()) if empty],
        empty_occurrences=occurrences,
        arm_run_counters={arm: {k: records[arm][k] for k in ("sims_computed", "sims_failed")} for arm in records},
        simulation_contract=json.loads((base / "record.json").read_text()),
        interpretation="sims_failed counts missing/empty raw simulation results; shard emptiness is after fixed preprocessing. Original exceptions were not recorded, so no cause is inferred. Empty outputs supply zero DD evidence; measured-spectrum availability is counted separately.",
        casmi_files_read=0, sealed_1_3_read=False, external_check_read=False,
    )
    (dest / "audit_simulation_outputs.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in {"empty_occurrences", "simulation_contract"}}), flush=True)


if __name__ == "__main__":
    main()
