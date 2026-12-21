"""Check selected measured parents against all permitted query identity aliases."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq
from pipeline.paths import INPUTS, OUT
from pipeline.evaluation import catalog, identity
from pipeline.results.w15_ma0d_seed_parent import strict_io as IO
from pipeline.results.w15_ma0d_seed_parent.audit_parent_coverage import ALLOWED_DATASETS

IDENTITY_FAILURES, TAUTOMER_FAILURES = set(), set()


def aliases(smiles):
    result = identity.resolve_one(smiles)
    if result is None:
        IDENTITY_FAILURES.add(smiles)
        return set()
    if result["tautomer_failed"] or result["metric_key_failed"]:
        TAUTOMER_FAILURES.add(smiles)
    return {result[k] for k in ("plain_ik14", "raw_ik14", "clean_molecule_key", "metric_key") if result[k]}


def main():
    IO.install_read_guards()
    truth = {}
    for ds in ALLOWED_DATASETS:
        mids = sorted(m for d, m in IO.dev04_pairs() if d == ds)
        rows = pq.read_table(catalog.entry(ds)["answers"], filters=[("case_id", "in", mids)],
            columns=["case_id", "metric_key", "plain_ik14", "answer_smiles"]).to_pylist()
        for r in rows:
            keys = {str(r[k]) for k in ("metric_key", "plain_ik14") if r[k]}
            keys.update(aliases(r["answer_smiles"]))
            truth.setdefault((ds, str(r["case_id"])), set()).update(keys)
    base = OUT / "w15_ma0d_seed_parent"
    files = sorted((base / "dev04").glob("*_grounded.parquet"))
    files += sorted((base / "dev_2_3").glob("*_grounded.parquet"))
    files += sorted((base / "all_adduct_availability").glob("*/*_grounded.parquet"))
    files += [p for p in (base / "parent_features_same.parquet", base / "parent_features_cross.parquet") if p.is_file()]
    selected, scans = set(), []
    for p in files:
        rows = pq.read_table(p, columns=["dataset", "molecule_id", "selected_parent_key"]).to_pylist()
        triples = {(str(r["dataset"]), str(r["molecule_id"]), str(r["selected_parent_key"])) for r in rows if r["selected_parent_key"]}
        if any((d, m) not in IO.dev04_pairs() for d, m, _ in triples):
            raise PermissionError("parent output contains a non-development query")
        selected.update(triples)
        scans.append(dict(path=str(p), rows=len(rows), unique_query_parent_pairs=len(triples)))
    smap = {}
    for p, kc, sc in ((INPUTS / "isomer_rank/analogue/structures.parquet", "molecule_key", "smiles"),
        (INPUTS / "track1_w9g_metasci_timstof/metasci_clean.parquet", "molecule_key", "normalized_smiles"),
        (INPUTS / "w14_t27_extlib_gapfill/extlib_gapfill_0iso.parquet", "molecule_key", "normalized_smiles")):
        table = pq.read_table(p, columns=[kc, sc])
        smap.update(zip(table[kc].to_pylist(), table[sc].to_pylist()))
    parent_aliases = {}
    for i, key in enumerate(sorted({k for _, _, k in selected})):
        parent_aliases[key] = {key} | aliases(smap.get(key, ""))
        if (i + 1) % 500 == 0:
            print("parent identities", i + 1, flush=True)
    hits = [dict(dataset=d, molecule_id=m, parent_key=k, shared_aliases=sorted(parent_aliases[k] & truth[(d, m)]))
        for d, m, k in sorted(selected) if parent_aliases[k] & truth.get((d, m), set())]
    e180 = {x.decode() if isinstance(x, bytes) else str(x) for x in np.load(INPUTS / "isomer_rank/e180_only_keys.npy", allow_pickle=False)}
    e180_hits = [k for k, keys in parent_aliases.items() if keys & e180]
    execution_path = Path(__file__).with_name("fixed_arm_execution.json")
    execution = json.loads(execution_path.read_text()) if execution_path.is_file() else {}
    availability_path = Path(__file__).with_name("all_adduct_availability.json")
    availability = json.loads(availability_path.read_text()) if availability_path.is_file() else {}
    all_adduct_complete = bool(availability.get("complete"))
    final = all_adduct_complete and all(execution.get("arms", {}).get(a, {}).get("exit_code") == 0 for a in ("same", "cross"))
    result = dict(final_caches_complete=final, all_adduct_audit_complete=all_adduct_complete,
        scans=scans, unique_query_parent_pairs=len(selected), unique_parent_keys=len(parent_aliases),
        query_identity_hits=hits, e180_identity_hits=e180_hits,
        identity_failures=sorted(IDENTITY_FAILURES), tautomer_failures=sorted(TAUTOMER_FAILURES), **IO.lock_receipt())
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "scans"}), flush=True)


if __name__ == "__main__":
    main()
