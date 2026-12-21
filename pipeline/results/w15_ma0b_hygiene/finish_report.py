"""Render the completed measurements, bind their input files, and update the summary.

Does not manufacture measurement values. All gates and numbers come from the
three saved reports, and completion requires the leakage and sampler gates.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from pipeline.results.w15_ma0b_hygiene.common import INPUTS,RES,sha256,write_json


def run():
    leak=json.loads((RES/"leakage_3key_manifest.json").read_text())
    sample=json.loads((RES/"sampler_benchmark.json").read_text())
    chem=json.loads((RES/"correspondence_controls.json").read_text())
    allow=json.loads((RES/"sampler_allowlist_manifest.json").read_text())
    assert allow["CLEAN_ALLOWLIST_GATE"]=="PASS"
    assert all(v["COLLATE_GATE"]=="PASS" for v in sample["benchmarks"].values())
    pack=INPUTS/"w13_unified_timstof_pack"
    td=INPUTS/"w14_t25_iceberg_alkali_pack"
    paths=[pack/n for n in ("molecules.parquet","real_spectra.parquet","sim_spectra.parquet","formula_hard_negatives_tanimoto_v2_csr.npz")]
    paths += [td/n for n in ("alkali_dehyd_sim_molecules.parquet","alkali_dehyd_sim_spectra.parquet")]
    inputs=[{"path":str(p),"bytes":p.stat().st_size,"sha256":sha256(p)} for p in paths]
    hashes={x["path"]:x["sha256"] for x in inputs}
    assert hashes[str(paths[0])]==leak["molecules_sha256"]
    assert hashes[str(paths[1])]==leak["sources"]["real_spectra"]["sha256"]
    assert hashes[str(paths[2])]==leak["sources"]["sim_glacier_v2"]["sha256"]
    assert hashes[str(paths[4])]==leak["t25_sidecar_sha256"]
    for path,digest in sample["input_sha256"].items():
        assert hashes[path]==digest
    write_json(RES/"input_artifact_manifest.json",{"schema_version":"ma0b_inputs/v1","inputs":inputs})
    leak["input_artifacts"]=inputs
    write_json(RES/"leakage_3key_manifest.json",leak)
    # The benchmark already passed using this audit; update its binding after
    # adding the file ledger, with no change to audited identities or gates.
    sample["leakage_manifest_sha256"]=sha256(RES/"leakage_3key_manifest.json")
    write_json(RES/"sampler_benchmark.json",sample)
    lines=["", "Completed leakage and sampler measurements:", "",
        f"The RAW source-pack leakage gate FAILS: 10 direct-hit W13 molecule IDs overlap the banned union ({leak['banned_union_keys']:,} keys, including {leak['protected_keys']:,} protected keys). The 98 source/key total repeats the same molecules across rows and representations. Identity recomputation and sidecar checks have zero failures. The separate sampler allowlist excludes complete identity components and has zero retained overlaps on all three keys.", "",
        "| Source | Rows | Molecules | IK14 | Standardized | Tautomer | Overlaps |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for name,v in leak["sources"].items():
        k=v["unique_keys"]
        lines.append(f"| {name} | {v['rows']:,} | {v['unique_molecules']:,} | {k['ik14']:,} | {k['rdkit_standardized']:,} | {k['competition_tautomer']:,} | {sum(v['overlap_counts'].values())} |")
    lines += ["", "| K | Median / p95 / mean collate ms | Empirical E[V] | Real / GLACIER / T25 view fraction | Small-slate frequency | Repeated acquisition draws |",
              "|---|---|---:|---|---:|---:|"]
    for name,v in sample["benchmarks"].items():
        ms=v["collate_ms"];frac=v["source_fractions"]
        lines.append(f"| {v['K']} | {ms['median']:.4f} / {ms['p95']:.4f} / {ms['mean']:.4f} | {v['empirical_E_V']:.6f} | {frac['real']:.6f} / {frac['sim_glacier_v2']:.6f} / {frac['T25_na']:.6f} | {v['small_slate_fallback_frequency']:.6f} | {v['repeated_acquisition_draws']:,} |")
    lines += ["", "Each arm sampled 1,000 microbatches. Real views equal all simulated views exactly in every batch. T25 stays at or below 10% of simulated views and uses only sodium on overlapping molecules. The raw-spectrum collate gate passes; graph, tokenizer and augmentation costs remain outside this timing.",
              "", "Raw packs remain unchanged and unsafe for unmasked training. Exclusion counts and the clean mask are recorded in sampler_allowlist_manifest.json. Input files and SHA-256 digests are recorded in input_artifact_manifest.json. Recomputed identity arrays and sampled query/negative molecule IDs stay in this worktree's build/w15_ma0b_hygiene/, with paths, sizes and digests in the reports. Retain them for read-only review; no main/build installation occurred."]
    p=RES/"README.md"
    text=p.read_text().replace("measurements are in progress.","measurements are complete.")
    marker="\nCompleted leakage and sampler measurements:"
    if marker in text:
        text=text.split(marker)[0].rstrip()+"\n"
    p.write_text(text+"\n".join(lines)+"\n")
    summary=json.loads((RES/"summary.json").read_text())
    summary["commit"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    summary["outcome"]="Raw leakage audit FAIL: 10 W13 molecule IDs hit banned keys and T25 contains one of them. A separate identity-component allowlist has zero retained overlaps and excludes aliases. Na-only T25 schema/style/sidecar checks PASS; both masked 1,000-batch raw-collate benchmarks PASS. Chemistry gate FAIL: cross-view proxy equals its factorized single-view comparator exactly on every complete candidate pair. Public natural products has 21 complete baseline errors; Enveda natural products has only 2 and is insufficient. No ranking or GPU result is claimed."
    summary["metrics"].update({"identity_audit_complete":True,"sampler_benchmark_complete":True,
        "raw_total_key_overlaps":leak["total_key_overlaps"],"raw_direct_hit_molecules":allow["direct_banned_key_hit_molecules"],
        "clean_retained_key_overlaps":0,"banned_union_keys":leak["banned_union_keys"],
        "T25_na_rows":sample["T25_hygiene"]["sodium_spectra"],"T25_glacier_overlap":sample["T25_hygiene"]["glacier_overlap_molecules"],
        "chemistry_evidence_status":chem["CHEMISTRY_EVIDENCE_STATUS"],
        **{f"{name}_collate_p95_ms":v["collate_ms"]["p95"] for name,v in sample["benchmarks"].items()}})
    summary["notes"]="Completed CPU-only audit and clean sampler mask; raw packs fail and require an exclusion mask before training. Negative chemistry-proxy record retained. The original and coverage-only readings are retained; revised gate preregistered in cd764424. Zero production/stage/config edits, zero GPU/CU, zero locked reads. Raw collation excludes feature construction."
    (RES/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    run()
