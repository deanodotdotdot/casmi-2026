"""Recompute every molecule's normalized and competition identity, resumably, on CPU.

Uses collect_banned_keys(include_dev04=False) and identity.load_protected(); adds
fold-filtered dev truths and all their recomputed aliases. Each representation is
compared against the UNION of banned aliases, not just its matching representation.
Run under nice -n 10, Python -I, and BLAS/OpenMP thread caps of one.
"""
from __future__ import annotations

import argparse
from multiprocessing import get_context
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pipeline.evaluation import identity
from pipeline.evaluation.organizer_identity import check_rdkit
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.results.w15_ma0b_hygiene.common import (
    DATASETS, INPUTS, RES, WORK, dev_answers, dev_molecules, dev_base, sha256, write_json,
)


def resolve_chunk(items):
    check_rdkit()
    result = []
    for idx, smi in items:
        # normalize is the exact primitive called inside identity.resolve_one.
        # Its molecule_key already performs the same RDKit canonicalization as
        # organizer_identity; do not enumerate identical tautomers twice.
        r = identity.normalize(smi)
        result.append((idx, r["inchikey14"] if r else None,
                       r["molecule_key"] if r else None,
                       bool(r is None or r["tautomer_failed"])))
    return result


def recompute(mols, path, workers):
    """Cache blocks by exact input hash; no trusting historical identity columns."""
    fingerprint = sha256(path)
    cache = WORK / ("identity_" + fingerprint[:16])
    cache.mkdir(parents=True, exist_ok=True)
    contract={"input_sha256":fingerprint,"rdkit_version":"2026.03.3",
        "normalizer_sha256":sha256(ROOT/"clean/chem.py"),
        "organizer_identity_sha256":sha256(ROOT/"pipeline/evaluation/organizer_identity.py")}
    contract_path=cache/"contract.json"
    if contract_path.exists():
        import json
        previous=json.loads(contract_path.read_text())
        if any(previous.get(k)!=v for k,v in contract.items()):
            raise ValueError("identity cache input/implementation contract changed")
    write_json(contract_path,contract)
    chunk_size = 1000
    todo = []
    smiles = mols["smiles"].tolist()
    for start in range(0, len(mols), chunk_size):
        out = cache / f"{start:08d}.parquet"
        if not out.exists():
            todo.append([(j, smiles[j]) for j in range(start, min(start + chunk_size, len(mols)))])
    print(f"identity {len(mols):,} molecules; {len(todo):,} blocks remaining", flush=True)
    if todo:
        with get_context("spawn").Pool(workers) as pool:
            for i, rows in enumerate(pool.imap_unordered(resolve_chunk, todo, chunksize=1)):
                tab = pa.table(dict(zip(["row", "rdkit_standardized", "competition_tautomer", "failed"], zip(*rows))))
                final=cache / f"{rows[0][0]:08d}.parquet"
                temporary=final.with_suffix(".tmp")
                pq.write_table(tab,temporary)
                temporary.replace(final)
                if i % 20 == 0:
                    print(f"identity blocks {i+1}/{len(todo)}", flush=True)
    tab = pa.concat_tables([pq.read_table(p) for p in sorted(cache.glob("*.parquet"))]).to_pandas().sort_values("row")
    assert np.array_equal(tab["row"], np.arange(len(mols)))
    tab=tab.reset_index(drop=True)
    save_identity_artifact(mols,tab,path)
    return tab


def save_identity_artifact(mols,computed,path):
    artifact=WORK/("recomputed_"+sha256(path)[:16]+".parquet")
    joined=pa.table({"mol_idx":mols.mol_idx.to_numpy(),"ik14":mols.ik14.tolist(),
        "rdkit_standardized":computed.rdkit_standardized.tolist(),
        "competition_tautomer":computed.competition_tautomer.tolist(),"failed":computed.failed.to_numpy()})
    pq.write_table(joined,artifact)


def key_stats(mols, ids, computed, banned):
    rows = mols.set_index("mol_idx").loc[np.unique(ids)]
    positions = dict(zip(mols.mol_idx, mols.index))
    pos = np.array([positions[int(i)] for i in rows.index], dtype=np.int64)
    keys = {"ik14": set(rows.ik14.astype(str)),
            "rdkit_standardized": set(computed.iloc[pos].rdkit_standardized.dropna()),
            "competition_tautomer": set(computed.iloc[pos].competition_tautomer.dropna())}
    return {"rows": len(ids), "unique_molecules": len(rows),
            "unique_keys": {k: len(v) for k, v in keys.items()},
            "overlap_counts": {k: len(v & banned) for k, v in keys.items()},
            "overlap_keys": {k: sorted(v & banned) for k, v in keys.items()},
            "identity_failure_count": int(computed.iloc[pos].failed.sum())}


def run(workers=6):
    t0 = time.time()
    banned, stats = collect_banned_keys(ROOT, include_dev04=False)
    protected = identity.load_protected(ROOT / "legacy-pipeline/benchmark/frozen")
    banned.update(protected["keys"])
    truth_counts = {}
    truth_smiles = set()
    for ds in DATASETS:
        ans = dev_answers(ds)
        truth_counts[ds] = len(ans)
        banned.update(ans.metric_key.dropna().astype(str))
        banned.update(ans.plain_ik14.dropna().astype(str))
        truth_smiles.update(ans.answer_smiles.dropna().astype(str))
    base=dev_base(dev_molecules(),columns=["key","smiles","is_answer"])
    base=base.loc[base.is_answer.fillna(False)]
    banned.update(base.key.dropna().astype(str))
    truth_smiles.update(base.smiles.dropna().astype(str))
    stats["dev04_base_answer_rows"]=len(base)
    stats["dev04_base_answer_keys"]=int(base.key.nunique())
    del base
    truth_items = list(enumerate(sorted(truth_smiles)))
    print(f"Recomputing {len(truth_items)} dev truth structures", flush=True)
    with get_context("spawn").Pool(workers) as pool:
        chunks = [truth_items[i:i+100] for i in range(0,len(truth_items),100)]
        for rows in pool.imap_unordered(resolve_chunk, chunks):
            for _, plain, metric, failed in rows:
                if failed:
                    raise ValueError("unresolvable dev truth identity")
                banned.update([plain,metric])
    bfile = WORK / "banned_keys.txt"
    bfile.parent.mkdir(parents=True, exist_ok=True)
    bfile.write_text("\n".join(sorted(banned)) + "\n")
    pack = INPUTS / "w13_unified_timstof_pack"
    mp = pack / "molecules.parquet"
    mols = pq.read_table(mp, use_threads=False).to_pandas()
    comp = recompute(mols, mp, workers)
    reports = {}
    for name in ["real", "sim"]:
        p = pack / f"{name}_spectra.parquet"
        sp = pq.read_table(p, columns=["mol_idx", "ik14"], use_threads=False).to_pandas()
        report = key_stats(mols, sp.mol_idx.to_numpy(), comp, banned)
        expected = mols.set_index("mol_idx").ik14
        report["sidecar_key_mismatches"] = int((expected.loc[sp.mol_idx].to_numpy() != sp.ik14.to_numpy()).sum())
        report["sha256"] = sha256(p)
        reports["real_spectra" if name == "real" else "sim_glacier_v2"] = report
    z = np.load(pack / "formula_hard_negatives_tanimoto_v2_csr.npz", allow_pickle=False)
    neg = z["mol_indices"]
    reports["negative_slate_molecules"] = key_stats(mols, neg, comp, banned)
    reports["negative_slate_queries"] = key_stats(mols, z["query_mol_indices"], comp, banned)
    by_idx=mols.set_index("mol_idx")
    expected=np.repeat(z["query_formula_keys"],np.diff(z["indptr"]))
    actual=by_idx.formula_key.loc[neg].to_numpy()
    reports["negative_slate_molecules"]["formula_mismatches"]=int(np.count_nonzero(expected!=actual))
    del expected,actual
    reports["all_w13_molecules"] = key_stats(mols, mols.mol_idx.to_numpy(), comp, banned)
    tdir = INPUTS / "w14_t25_iceberg_alkali_pack"
    tmp = tdir / "alkali_dehyd_sim_molecules.parquet"
    tm = pq.read_table(tmp, use_threads=False).to_pandas()
    wpos=mols.set_index("mol_idx").index.get_indexer(tm.mol_idx)
    identical_smiles=bool(np.all(wpos>=0) and np.array_equal(mols.iloc[wpos].smiles.to_numpy(),tm.smiles.to_numpy()))
    if identical_smiles:
        tc=comp.iloc[wpos].reset_index(drop=True).copy()
        tc["row"]=np.arange(len(tc))
        save_identity_artifact(tm,tc,tmp)
    else:
        tc = recompute(tm, tmp, workers)
    ts = pq.read_table(tdir / "alkali_dehyd_sim_spectra.parquet", filters=[("adduct", "==", "[M+Na]+")],
                        columns=["mol_idx", "ik14"], use_threads=False).to_pandas()
    reports["t25_na"] = key_stats(tm, ts.mol_idx.to_numpy(), tc, banned)
    reports["t25_sidecar"] = key_stats(tm, tm.mol_idx.to_numpy(), tc, banned)
    reports["t25_sidecar"]["stored_competition_key_mismatches"] = int((tm.competition_key.to_numpy() != tc.competition_tautomer.to_numpy()).sum())
    reports["t25_na"]["sidecar_key_mismatches"] = int((tm.set_index("mol_idx").ik14.loc[ts.mol_idx].to_numpy() != ts.ik14.to_numpy()).sum())
    report = {"schema_version": "ma0b_leakage/v1", "banned_helper": stats,
              "banned_union_keys": len(banned), "banned_keys_sha256": sha256(bfile),
              "protected_keys": protected["n_keys"], "dev_truth_rows": truth_counts,
              "comparison": "each of all three key sets against union of banned aliases",
              "identity_implementation": "pipeline.evaluation.identity.normalize (clean.chem primitive); RDKit 2026.03.3",
              "sources": reports, "elapsed_seconds": time.time()-t0,
              "molecules_sha256": sha256(mp), "t25_sidecar_sha256": sha256(tmp),
              "T25_reused_exact_W13_SMILES":len(tm) if identical_smiles else 0,
              "identity_artifacts":[{"path":str(p),"bytes":p.stat().st_size,"sha256":sha256(p)}
                  for p in (WORK/("recomputed_"+sha256(mp)[:16]+".parquet"),WORK/("recomputed_"+sha256(tmp)[:16]+".parquet"))],
              "identity_source_sha256":{"clean/chem.py":sha256(ROOT/"clean/chem.py"),
                  "pipeline/evaluation/identity.py":sha256(ROOT/"pipeline/evaluation/identity.py"),
                  "pipeline/evaluation/organizer_identity.py":sha256(ROOT/"pipeline/evaluation/organizer_identity.py")}}
    report["total_key_overlaps"] = sum(sum(x["overlap_counts"].values()) for x in reports.values())
    report["identity_failure_count"] = int(comp.failed.sum()+tc.failed.sum())
    report["join_or_stored_identity_mismatches"]=sum(v for source in reports.values() for k,v in source.items()
        if k in ("sidecar_key_mismatches","stored_competition_key_mismatches","formula_mismatches"))
    report["LEAKAGE_GATE"] = "PASS" if report["total_key_overlaps"] == report["identity_failure_count"] == report["join_or_stored_identity_mismatches"] == 0 else "FAIL"
    write_json(RES / "leakage_3key_manifest.json", report)
    print(report["LEAKAGE_GATE"], report["total_key_overlaps"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6, choices=range(1, 7))
    from pipeline.results.w15_ma0b_hygiene.read_guard import ReadGuard
    with ReadGuard("audit_leakage"):
        run(ap.parse_args().workers)
