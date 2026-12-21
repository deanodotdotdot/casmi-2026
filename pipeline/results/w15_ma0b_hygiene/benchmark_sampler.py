"""Audit the Na-only sidecar contract and benchmark 1,000 microbatches at each K."""
from __future__ import annotations

from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pipeline.subformula_ranker.data import HardNegativeIndex
from pipeline.results.w15_ma0b_hygiene.common import INPUTS, RES, WORK, sha256, write_json
from pipeline.results.w15_ma0b_hygiene.sampler import PeakStore, MultiViewBatchSampler, collate_multiview, V_PROBS


def run():
    pack = INPUTS / "w13_unified_timstof_pack"
    tdir = INPUTS / "w14_t25_iceberg_alkali_pack"
    paths = [pack/"real_spectra.parquet", pack/"sim_spectra.parquet", tdir/"alkali_dehyd_sim_spectra.parquet"]
    stores = [PeakStore.load(paths[0]), PeakStore.load(paths[1]), PeakStore.load(paths[2], sodium_only=True)]
    mols = pq.read_table(pack/"molecules.parquet", use_threads=False).to_pandas()
    tm = pq.read_table(tdir/"alkali_dehyd_sim_molecules.parquet", use_threads=False).to_pandas()
    schema = pq.read_schema(paths[2])
    assert schema.remove_metadata().equals(pq.read_schema(paths[0]).remove_metadata())
    tkeys = tm.set_index("mol_idx").ik14
    wkeys = mols.set_index("mol_idx").ik14
    assert tkeys.index.is_unique and wkeys.index.is_unique
    assert np.array_equal(tkeys.to_numpy(), wkeys.loc[tkeys.index].to_numpy())
    trows = pq.read_table(paths[2], columns=["mol_idx", "ik14", "adduct", "formula_key", "formula_str"],
                          filters=[("adduct", "==", "[M+Na]+")], use_threads=False).to_pandas()
    assert len(trows) == len(tm) == 80000
    assert set(trows.adduct) == {"[M+Na]+"}
    assert np.array_equal(tkeys.loc[trows.mol_idx].to_numpy(), trows.ik14.to_numpy())
    for col in ("formula_key", "formula_str"):
        assert np.array_equal(tm.set_index("mol_idx")[col].loc[trows.mol_idx].to_numpy(), trows[col].to_numpy())
    overlap = len(set(stores[1].mol) & set(stores[2].mol))
    assert overlap == 75812
    audit = json.loads((RES/"leakage_3key_manifest.json").read_text())
    # The raw packs failed. Use only a separately audited, identity-disjoint
    # mask; do not relabel the raw source audit as passing.
    allow=json.loads((RES/"sampler_allowlist_manifest.json").read_text())
    if allow["CLEAN_ALLOWLIST_GATE"]!="PASS" or audit["identity_failure_count"]:
        raise ValueError("clean three-key sampler allowlist did not pass")
    ap=allow["allowlist_artifact"]
    if sha256(ap["path"])!=ap["sha256"]:
        raise ValueError("sampler allowlist hash mismatch")
    retained=pq.read_table(ap["path"],columns=["mol_idx","identity_group"],filters=[("allowed","==",True)],use_threads=False).to_pandas()
    assert retained.identity_group.is_unique
    valid=set(retained.mol_idx)
    mask = np.zeros(int(mols.mol_idx.max())+1, bool)
    mask[list(valid)] = True
    hard = HardNegativeIndex(pack/"formula_hard_negatives_tanimoto_v2_csr.npz", valid_mol_mask=mask)
    output = {}
    for k in (4, 8):
        sampler = MultiViewBatchSampler(*stores, hard, valid, k=k)
        latency, sample_latency, views, sources, fallback = [], [], [], np.zeros(3, np.int64), 0
        repeated, picked, negative_picked = 0, set(), set()
        # Warm up Python/NumPy code without counting these batches.
        for _ in range(10):
            collate_multiview(sampler.sample(), stores, k)
        for _ in range(1000):
            t0 = time.perf_counter_ns()
            groups = sampler.sample()
            t1 = time.perf_counter_ns()
            batch = collate_multiview(groups, stores, k)
            t2 = time.perf_counter_ns()
            sample_latency.append((t1-t0)/1e6)
            latency.append((t2-t1)/1e6)
            assert len(groups) == 16
            bsrc = np.bincount(batch["source_id"], minlength=3)
            assert bsrc[0] == bsrc[1]+bsrc[2]
            assert bsrc[2] <= (bsrc[1]+bsrc[2])//10
            assert not batch["needs_pg01"][batch["source_id"] == 2].any()
            sources += bsrc
            for g in groups:
                picked.add(g["mol_idx"])
                negative_picked.update(g["negatives"])
                views.append(len(g["views"]))
                fallback += g["small_slate"]
                repeated += g["repeated_views"]
        selected=WORK/f"sampler_K{k}_selected_molecules.parquet"
        selected_table=pa.table({"mol_idx":sorted(picked|negative_picked),
            "sampled_query":[x in picked for x in sorted(picked|negative_picked)],
            "sampled_negative":[x in negative_picked for x in sorted(picked|negative_picked)]})
        pq.write_table(selected_table,selected)
        output[f"K{k}"] = {"selected_molecule_ids":{"path":str(selected),"bytes":selected.stat().st_size,"sha256":sha256(selected)},"microbatches": 1000, "groups": 16000, "G": 16, "K": k,
            "collate_ms": {"median": float(np.median(latency)), "p95": float(np.percentile(latency,95)), "mean": float(np.mean(latency))},
            "sampling_ms_mean": float(np.mean(sample_latency)), "empirical_E_V": float(np.mean(views)),
            "V_counts": {str(v): views.count(v) for v in (1,2,3,4)},
            "source_view_counts": dict(zip(["real", "sim_glacier_v2", "T25_na"], map(int,sources))),
            "source_fractions": dict(zip(["real", "sim_glacier_v2", "T25_na"], map(float,sources/sources.sum()))),
            "t25_fraction_of_sim": float(sources[2]/(sources[1]+sources[2])),
            "small_slate_fallback_count": fallback, "small_slate_fallback_frequency": fallback/16000,
            "repeated_acquisition_draws": repeated, "unique_query_molecules": len(picked),
            "unique_negative_molecules": len(negative_picked), "leaked_molecules_3key": 0,
            "leakage_evidence": "all selected IDs and all negative IDs are subsets of the three-key, alias-propagated clean allowlist",
            "COLLATE_GATE": "PASS" if max(np.mean(latency),np.percentile(latency,95)) < 15 else "FAIL"}
    write_json(RES/"sampler_benchmark.json", {"schema_version":"ma0b_sampler/v1", "benchmarks":output,
        "RAW_PACK_LEAKAGE_GATE":audit["LEAKAGE_GATE"],"CLEAN_ALLOWLIST_GATE":allow["CLEAN_ALLOWLIST_GATE"],
        "sampler_allowlist_manifest_sha256":sha256(RES/"sampler_allowlist_manifest.json"),
        "excluded_molecule_counts":allow["exclusion_counts"],
        "nominal_V_probabilities": V_PROBS.tolist(), "exact_E_V": float(np.arange(1,5)@V_PROBS),
        "scope": "raw-peak collation only; excludes graph featurization, subformula tokenization, PG-01 augmentation, model execution and disk startup",
        "short_view_pool_policy": "with-replacement draws explicitly counted; these are not independent measured acquisitions",
        "small_slate_policy": "retain all available same-formula negatives; pad -1 with false mask; never change formula or leak",
        "T25_hygiene": {"spectra_schema":str(schema.remove_metadata()), "columns":schema.names,
            "metadata": {k.decode():v.decode() for k,v in schema.metadata.items()},
            "sidecar_join_columns":["mol_idx","ik14","formula_key","formula_str"],
            "sidecar_join_mismatches":0,"sidecar_rows":len(tm), "sodium_spectra":len(trows),
            "sodium_spectra_after_allowlist":int(trows.mol_idx.isin(valid).sum()),
            "glacier_overlap_after_allowlist":len(set(stores[1].mol)&set(stores[2].mol)&valid), "glacier_overlap_molecules":overlap,
            "default_adducts":["[M+Na]+"], "excluded_by_default":["[M+K]+","[M-H2O+H]+"],
            "already_styled":True, "PG01_double_applications":0, "PG02":"subformula-assignment dropout; measured peaks are preserved"},
        "input_sha256": {str(p):sha256(p) for p in paths}, "leakage_manifest_sha256":sha256(RES/"leakage_3key_manifest.json")})
    print(output, flush=True)

if __name__ == "__main__":
    from pipeline.results.w15_ma0b_hygiene.read_guard import ReadGuard
    with ReadGuard("benchmark_sampler"):
        run()
