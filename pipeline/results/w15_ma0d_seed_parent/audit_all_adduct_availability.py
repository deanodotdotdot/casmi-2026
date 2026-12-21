"""Exhaustive measured availability, including unscored dimers/multiple charges.

This supplements the fixed monomer/singly-charged matching arms. It neither
changes their parent features nor reruns/selects a ranking model.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from clean.adducts import norm_adduct
from pipeline.paths import OUT
from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import parent_shift as PS, seed_parent_grounding as SPG
from pipeline.results.w15_ma0d_seed_parent import strict_io as IO
from pipeline.results.w15_ma0d_seed_parent.run_grounding_audit import load_grounder, truth_map

GROUNDER, AVAILABLE, KEY_INDEX = None, {}, {}


def spectrum_available(key, adduct):
    token = key, adduct
    if token not in AVAILABLE:
        ref = GROUNDER.ref
        if key not in KEY_INDEX:
            value = np.asarray(key, dtype=ref.keys.dtype).item()
            index = int(np.searchsorted(ref.keys, value))
            KEY_INDEX[key] = index if index < len(ref.keys) and ref.keys[index] == value else -1
        ki, ai = KEY_INDEX[key], ref.adduct_code.get(adduct, -1)
        found = False
        if ki >= 0 and ai >= 0:
            lo, hi = ref.groups([ki], [ai])
            for si in range(int(lo[0]), int(hi[0])):
                start, stop = map(int, ref.spectrum_peak_starts[si:si+2])
                mz, _ = PS.prep_spectrum(ref.peak_mz[start:stop], ref.peak_intensity[start:stop],
                    precursor_mz=float(ref.spectrum_precursor_mz[si]))
                if len(mz):
                    found = True
                    break
        AVAILABLE[token] = found
    return AVAILABLE[token]


def audit_query(task):
    ds, mid, mode_rows, query_adducts, truth = task
    exclusion_hash = SPG.condition_exclusion_hash(truth, GROUNDER.e180_keys)
    allowed_adds = list(dict.fromkeys(query_adducts))
    all_adds = allowed_adds + [a for a in GROUNDER.ref.adducts if a not in allowed_adds]
    reused, output = {}, {}
    for mode, rows in mode_rows.items():
        checked = []
        for r in rows:
            key, old, smi = str(r["key"]), str(r["generation_parent_key"] or ""), str(r["smiles"])
            token = key, old, smi
            if token not in reused:
                permitted = lambda k: bool(k and k != key and k not in truth and k not in GROUNDER.e180_keys)
                before = permitted(old) and any(spectrum_available(old, a) for a in allowed_adds)
                same, any_add = None, None
                if allowed_adds:
                    preferred = [old] if old else []
                    choices = preferred + [k for k in GROUNDER.analogues(smi) if k not in preferred]
                    for parent in choices:
                        if not permitted(parent):
                            continue
                        if same is None:
                            same = next(((parent, a) for a in allowed_adds if spectrum_available(parent, a)), None)
                        if any_add is None:
                            any_add = next(((parent, a) for a in all_adds if spectrum_available(parent, a)), None)
                        if same is not None and any_add is not None:
                            break
                reused[token] = before, same, any_add
            before, same, any_add = reused[token]
            assert not r["baseline_measured"] or before
            assert not r["same_adduct_measured"] or same is not None
            assert not r["has_measured_parent"] or any_add is not None
            checked.append(dict(dataset=ds, molecule_id=mid, key=key, is_answer=bool(r["is_answer"]),
                parent_exclusion_hash=exclusion_hash,
                baseline_measured=bool(before), same_adduct_measured=same is not None,
                any_adduct_measured=any_add is not None, supported_retrieval_measured=bool(r["has_measured_parent"]),
                cross_only=bool(same is None and any_add is not None),
                additional_unscored_availability=bool(not r["has_measured_parent"] and any_add is not None),
                selected_parent_key=any_add[0] if any_add else "", selected_parent_adduct=any_add[1] if any_add else "",
                same_adduct_parent_key=same[0] if same else "", same_adduct_parent_adduct=same[1] if same else ""))
        output[mode] = checked
    return output


def main():
    global GROUNDER
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = ap.parse_args()
    IO.install_read_guards()
    dest = Path(__file__).resolve().parent
    execution = json.loads((dest / "fixed_arm_execution.json").read_text())
    assert all(execution["arms"][a]["exit_code"] == 0 for a in ("same", "cross"))
    GROUNDER, _ = load_grounder()
    print("Loaded complete permitted measured libraries", flush=True)
    base = OUT / "w15_ma0d_seed_parent"
    outdir = base / "all_adduct_availability"
    outdir.mkdir(parents=True, exist_ok=True)
    result = dict(definition="all known reference adducts with a nonempty measured product spectrum after fixed parent preprocessing; excludes E180, accepted query keys and the candidate itself; structural analogue threshold remains 0.50",
        scoring_scope="availability only; dimer/multiple-charge matching and DD lift were not evaluated",
        scopes={}, sources=[], workers=args.workers, reference_adducts=GROUNDER.ref.adducts)
    columns = ["dataset", "molecule_id", "key", "smiles", "generation_parent_key", "arm", "is_answer",
               "baseline_measured", "same_adduct_measured", "has_measured_parent"]
    for scope in ("dev04", "dev_2_3"):
        scope_out = outdir / scope
        scope_out.mkdir(exist_ok=True)
        files = sorted((base / scope).glob("*_grounded.parquet"))
        datasets = sorted({p.name.split("_noref_")[0].split("_twins_")[0] for p in files})
        pools = {}
        for ds in datasets:
            grouped = {}
            for p in files:
                if not p.name.startswith(ds + "_"):
                    continue
                mode = p.stem[len(ds)+1:-len("_grounded")]
                for row in pq.read_table(p, columns=columns, filters=[("arm", "=", 2)]).to_pylist():
                    pair = ds, str(row["molecule_id"])
                    assert pair in IO.dev04_pairs() and str(row["dataset"]) == ds
                    grouped.setdefault(pair[1], {}).setdefault(mode, []).append(row)
                with p.open("rb") as stream:
                    sha = hashlib.file_digest(stream, "sha256").hexdigest()
                result["sources"].append(dict(path=str(p), bytes=p.stat().st_size, sha256=sha))
            mids = sorted(grouped)
            query_adds = {}
            for q in pq.read_table(DC._spectra_parquet_for(ds), filters=[("molecule_id", "in", mids)],
                columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]).to_pylist():
                mz, _ = PS.prep_spectrum(q["ms2_mzs"], q["ms2_normalized_intensities"], precursor_mz=float(q["precursor_mz"]))
                if len(mz):
                    query_adds.setdefault(str(q["molecule_id"]), []).append(norm_adduct(str(q["adduct"] or "")))
            truths = truth_map(ds, mids)
            tasks = [(ds, mid, grouped[mid], query_adds.get(mid, ()), truths.get(mid, set())) for mid in mids]
            assembled = {}
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as executor:
                for i, parts in enumerate(executor.map(audit_query, tasks, chunksize=1)):
                    for mode, rows in parts.items():
                        assembled.setdefault(mode, []).extend(rows)
                    if (i + 1) % 250 == 0:
                        print(scope, ds, i + 1, "/", len(tasks), flush=True)
            for mode, rows in assembled.items():
                counts = dict(pool_rows=len(rows), answer_rows=sum(r["is_answer"] for r in rows))
                for field in ("baseline_measured", "same_adduct_measured", "any_adduct_measured",
                              "supported_retrieval_measured", "cross_only", "additional_unscored_availability"):
                    counts[field] = sum(r[field] for r in rows)
                    counts[field + "_answers"] = sum(r[field] and r["is_answer"] for r in rows)
                counts["any_adduct_measured_fraction"] = counts["any_adduct_measured"] / counts["pool_rows"]
                counts["MA1B_COVERAGE_GATE"] = "PASS" if counts["any_adduct_measured_fraction"] >= .65 else "FAIL"
                pools[ds + "/" + mode] = counts
                pq.write_table(pa.Table.from_pylist(rows), scope_out / f"{ds}_{mode}_grounded.parquet")
            print(scope, ds, "complete", flush=True)
        aggregates = {}
        for mode in ("noref_live", "twins_live", "noref_v3"):
            selected = [p for k, p in pools.items() if k.endswith("/" + mode)]
            counts = {k: sum(p[k] for p in selected) for k in selected[0] if k not in {"any_adduct_measured_fraction", "MA1B_COVERAGE_GATE"}}
            counts["any_adduct_measured_fraction"] = counts["any_adduct_measured"] / counts["pool_rows"]
            aggregates[mode] = counts
        result["scopes"][scope] = dict(pools=pools, aggregate_by_mode=aggregates)
        (dest / "all_adduct_availability.json").write_text(json.dumps({**result, "complete": False, **IO.lock_receipt()}, indent=2) + "\n")
    result.update(complete=True, MA1B_COVERAGE_GATE="PASS" if all(p["MA1B_COVERAGE_GATE"] == "PASS"
        for s in result["scopes"].values() for p in s["pools"].values()) else "FAIL", **IO.lock_receipt())
    (dest / "all_adduct_availability.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Exhaustive all-adduct gate", result["MA1B_COVERAGE_GATE"], flush=True)


if __name__ == "__main__":
    main()
