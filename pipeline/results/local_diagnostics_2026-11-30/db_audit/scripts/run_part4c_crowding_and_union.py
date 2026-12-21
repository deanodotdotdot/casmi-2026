#!/usr/bin/env python3
"""Part 4C: Whole-index key cross-check, InChIKey-only audit, ChEBI rescue integration, per-DB & union crowding, and final exp4_results.json."""
from __future__ import annotations

import csv
import gzip
import json
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/home/dean/mass-spec-exp-cause1-db-audit")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "build" / "db_audit"))

import numpy as np
import pyarrow as pa
import pyarrow.csv as pcsv
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from audit_core import (
    AUDIT_DIR,
    MISSING_DIR,
    IndexChecker,
    audit_smiles_dataset,
    check_keys_in_pool_parquet,
    summarize_missing_records,
)
from pipeline.evaluation import catalog
from pipeline.formula.rules import mass_of, pack_keys, parse_formula, unpack_keys
from pipeline.formula_to_isomer import structures


def load_dev_queries() -> dict[str, dict]:
    """Load unseen dev queries (folds 0-4) from Enveda NP and Public NP ONLY. Strictly NO CASMI!"""
    out = {}
    for ds in ("enveda_natural_products", "public_natural_products"):
        pop = catalog.population(ds)
        dev = pop[pop["in_primary_denominator"] & pop["fold"].isin(["0", "1", "2", "3", "4"])].copy()
        trained_on = (
            dev["in_cleaned_reference"].astype(bool)
            & ~dev["in_legacy_tier1"].astype(bool)
            & ~dev["in_legacy_tier2"].astype(bool)
        )
        unseen = dev[~trained_on].copy()
        masses = []
        fks = []
        keys = []
        for _, r in unseen.iterrows():
            c = parse_formula(r["formula"])
            if c is not None:
                fk = int(pack_keys(c)[0])
                m = float(mass_of(c)[0])
            else:
                # Charged molecule (e.g., thiamine C12H17N4OS+): apply exact pipeline neutral_form
                nf = structures.neutral_form(str(r["primary_answer_smiles"]))
                if nf.drop is None:
                    fk = int(nf.formula_key)
                    m = float(mass_of(unpack_keys([fk]))[0])
                else:
                    fk = 0
                    m = float(r["exact_mass"])
            fks.append(fk)
            masses.append(m)
            keys.append(str(r["primary_metric_key"]))
        out[ds] = {
            "n": len(unseen),
            "masses": np.array(masses, dtype=np.float64),
            "formula_keys": np.array(fks, dtype=np.uint64),
            "keys": keys,
        }
    c_masses = np.concatenate([out["enveda_natural_products"]["masses"], out["public_natural_products"]["masses"]])
    c_fks = np.concatenate([out["enveda_natural_products"]["formula_keys"], out["public_natural_products"]["formula_keys"]])
    c_keys = out["enveda_natural_products"]["keys"] + out["public_natural_products"]["keys"]
    out["combined_unseen_dev"] = {
        "n": len(c_keys),
        "n_unique_keys": len(set(c_keys)),
        "masses": c_masses,
        "formula_keys": c_fks,
        "keys": c_keys,
    }
    return out


def crowding_stats(cand_masses: np.ndarray, cand_fks: np.ndarray, queries: dict, ppm: float = 5.0) -> dict:
    if len(cand_masses) == 0:
        zero = {"mean": 0.0, "median": 0.0, "p75": 0.0, "p90": 0.0, "p99": 0.0, "max": 0, "pct_queries_ge_1": 0.0}
        return {"ppm5_window": zero, "exact_formula": zero}

    sm = np.sort(cand_masses)
    lo = queries["masses"] * (1.0 - ppm * 1e-6)
    hi = queries["masses"] * (1.0 + ppm * 1e-6)
    win_counts = np.searchsorted(sm, hi, side="right") - np.searchsorted(sm, lo, side="left")

    fk_counter = Counter(cand_fks.tolist())
    form_counts = np.array([fk_counter.get(int(fk), 0) for fk in queries["formula_keys"]], dtype=np.int64)

    def _summ(arr: np.ndarray) -> dict:
        return {
            "mean": round(float(np.mean(arr)), 3),
            "median": round(float(np.median(arr)), 2),
            "p75": round(float(np.percentile(arr, 75)), 2),
            "p90": round(float(np.percentile(arr, 90)), 2),
            "p99": round(float(np.percentile(arr, 99)), 2),
            "max": int(np.max(arr)),
            "pct_queries_ge_1": round(100.0 * float((arr >= 1).mean()), 2),
        }

    return {"ppm5_window": _summ(win_counts), "exact_formula": _summ(form_counts)}


def baseline_index_crowding(checker: IndexChecker, dev_queries: dict) -> dict:
    t0 = time.time()
    idx = checker.idx
    fks = idx.keys
    starts = idx.starts
    row_counts = np.diff(starts)
    bio_np = idx.table.column("biological").to_numpy(zero_copy_only=False)
    bio_counts = np.add.reduceat(bio_np.astype(np.int64), starts[:-1]) if len(fks) else np.zeros(0, np.int64)

    f_masses = mass_of(unpack_keys(fks))
    order = np.argsort(f_masses)
    sm = f_masses[order]
    sc_all = row_counts[order]
    sc_bio = bio_counts[order]
    cs_all = np.concatenate([[0], np.cumsum(sc_all)])
    cs_bio = np.concatenate([[0], np.cumsum(sc_bio)])
    fk_to_pos = {int(k): i for i, k in enumerate(fks.tolist())}

    res = {}
    for qname, q in dev_queries.items():
        lo = q["masses"] * (1.0 - 5e-6)
        hi = q["masses"] * (1.0 + 5e-6)
        i0 = np.searchsorted(sm, lo, side="left")
        i1 = np.searchsorted(sm, hi, side="right")
        w_all = cs_all[i1] - cs_all[i0]
        w_bio = cs_bio[i1] - cs_bio[i0]
        f_all = np.array([int(row_counts[fk_to_pos[int(fk)]]) if int(fk) in fk_to_pos else 0 for fk in q["formula_keys"]])
        f_bio = np.array([int(bio_counts[fk_to_pos[int(fk)]]) if int(fk) in fk_to_pos else 0 for fk in q["formula_keys"]])

        def _s(a):
            return {
                "mean": round(float(np.mean(a)), 2),
                "median": round(float(np.median(a)), 2),
                "p75": round(float(np.percentile(a, 75)), 2),
                "p90": round(float(np.percentile(a, 90)), 2),
                "max": int(np.max(a)),
            }

        pairs = list(zip(q["formula_keys"].tolist(), q["keys"]))
        chk = checker.check_pairs(pairs)
        in_idx = sum(1 for p in pairs if chk[p]["in_index"])
        in_bio = sum(1 for p in pairs if chk[p]["in_index"] and chk[p]["biological"])

        res[qname] = {
            "n_queries": q["n"],
            "queries_in_93m_index": in_idx,
            "queries_in_tier_A_bio": in_bio,
            "tier_AB_ppm5": _s(w_all),
            "tier_A_ppm5": _s(w_bio),
            "tier_AB_exact_formula": _s(f_all),
            "tier_A_exact_formula": _s(f_bio),
        }
    print(f"Computed baseline 93M index crowding in {time.time() - t0:.1f}s", flush=True)
    return res


def load_missing_table(name: str) -> list[dict]:
    p = MISSING_DIR / f"{name}.parquet"
    if not p.exists():
        return []
    t = pq.read_table(p)
    fks = t.column("formula_key").to_numpy().tolist()
    keys = t.column("key").to_pylist()
    smis = t.column("smiles").to_pylist()
    masses = t.column("mass").to_numpy().tolist()
    f_in = t.column("formula_in_index").to_pylist()
    chg = t.column("charge").to_numpy().tolist()
    lab = t.column("labelled").to_pylist()
    cid = t.column("has_pubchem_cid").to_pylist()
    return [
        {
            "formula_key": int(fk),
            "key": k,
            "smiles": s,
            "mass": float(m),
            "formula_in_index": bool(fi),
            "charge": int(c),
            "labelled": bool(l),
            "has_pubchem_cid": hc,
        }
        for fk, k, s, m, fi, c, l, hc in zip(fks, keys, smis, masses, f_in, chg, lab, cid)
    ]


def plain_ik14_of_smiles(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return ""
    Chem.RemoveStereochemistry(m)
    try:
        return (Chem.MolToInchiKey(m) or "")[:14]
    except Exception:
        return ""


def main() -> None:
    t0 = time.time()
    p4a = json.loads((AUDIT_DIR / "part4a_ondisk.json").read_text())
    p4b = json.loads((AUDIT_DIR / "part4b_and_4a_dl.json").read_text())
    probe = json.loads((AUDIT_DIR / "remote_probe.json").read_text())

    checker = IndexChecker()

    # Include ChEBI Marvin-SMILES standard_inchi rescue record (already computed to missing_tables/chebi_unparsable_inchi_rescue.parquet)
    chebi_rescue_tbl = load_missing_table("chebi_unparsable_inchi_rescue")
    p4b["chebi_unparsable_inchi_rescue"] = {
        "name": "chebi_unparsable_inchi_rescue",
        "notes": "ChEBI Nov 2026 rows (13,180 raw; 12,781 with standard_inchi) whose Marvin SMILES used bare lowercase 'n' in indoles/pyrroles (RDKit kekulization fail), rescued via standard_inchi",
        "input": {"raw_rows": 12781, "with_smiles": 0, "with_inchi_only": 12781, "inchi_parse_fail": 567, "with_inchikey_only": 0, "unique_inchikey_only_blocks": 0, "no_structure": 0, "unique_smiles_evaluated": 12594},
        "dropped": {"total_raw_rows": 567, "total_unique_smiles": 567, "by_reason_raw_rows": {}, "by_reason_unique_smiles": {}, "top_outside_elements_unique_smiles": {}, "several_components_desalt_diagnostic": {}},
        "valid_unique_pairs": 10465,
        "in_index": {"count": 10132, "pct_of_valid": 96.818, "biological_tier_A": 10128, "non_biological_tier_B": 4, "has_pubchem_cid_in_index": 9725, "no_pubchem_cid_in_index": 407, "in_coconut_flag": 4394},
        "missing_valid": summarize_missing_records(chebi_rescue_tbl),
        "missing_samples_in_scope": [
            {"key": r["key"], "mass": round(r["mass"], 4), "formula_in_index": r["formula_in_index"], "smiles": r["smiles"][:120], "has_pubchem_cid": r["has_pubchem_cid"]}
            for r in chebi_rescue_tbl if 150.0 <= r["mass"] <= 1200.0
        ][:8],
        "_ik_only_blocks": [],
    }

    all_ds: dict[str, dict] = {}
    all_ds.update(p4a)
    all_ds.update(p4b)

    dev_queries = load_dev_queries()
    baseline = baseline_index_crowding(checker, dev_queries)
    missing_by_ds: dict[str, list[dict]] = {name: load_missing_table(name) for name in all_ds}

    # Load COCONUT plain standard_inchi_key[:14] to separate tautomer-overflow duplicates from genuinely new structures
    coco_plain_ik14 = {
        k[:14]
        for k in pcsv.read_csv(
            "/home/dean/mass-spec/data/coconut/coconut_csv-10-2026.csv",
            convert_options=pcsv.ConvertOptions(include_columns=["standard_inchi_key"]),
        ).column(0).to_pylist()
        if k and len(k) >= 14
    }

    # Compute plain_ik14 once for every unique missing SMILES in non-multiplex datasets
    non_mx_smis = set()
    for name, recs in missing_by_ds.items():
        if name != "gnps_multiplex":
            for r in recs:
                non_mx_smis.add(r["smiles"])
    smi_to_plain_ik14 = {s: plain_ik14_of_smiles(s) for s in non_mx_smis}

    # Whole-index key scan (index.arrow key + pool.parquet molecule_key)
    all_check_keys: set[str] = set()
    for recs in missing_by_ds.values():
        for r in recs:
            all_check_keys.add(r["key"])
    for ds in all_ds.values():
        all_check_keys.update(ds.get("_ik_only_blocks", []))
    # Also include plain_ik14 of non-multiplex missing structures to check pool.parquet plain PubChem InChIKey14!
    all_check_keys.update(v for v in smi_to_plain_ik14.values() if v)

    print(f"Scanning index.arrow and pool.parquet for {len(all_check_keys):,} distinct keys...", flush=True)
    t_scan = time.time()
    keys_in_index_anywhere = checker.check_keys_anywhere(all_check_keys)
    keys_in_pool_parquet = check_keys_in_pool_parquet(all_check_keys)
    print(f"Whole-index scan done in {time.time() - t_scan:.1f}s", flush=True)

    dev_key_set = set(dev_queries["combined_unseen_dev"]["keys"])
    plain_existing = coco_plain_ik14 | keys_in_pool_parquet | keys_in_index_anywhere

    for name, ds in all_ds.items():
        ik_blocks = ds.pop("_ik_only_blocks", [])
        if ik_blocks:
            ik_set = set(ik_blocks)
            in_idx_ik = len(ik_set & keys_in_index_anywhere)
            in_pool_ik = len(ik_set & keys_in_pool_parquet)
            in_either_ik = len(ik_set & (keys_in_index_anywhere | keys_in_pool_parquet))
            in_coco_ik = len(ik_set & coco_plain_ik14)
            in_any = len(ik_set & plain_existing)
            ds["inchikey_only_audit"] = {
                "unique_blocks": len(ik_set),
                "found_in_index_key": in_idx_ik,
                "found_in_pool_molecule_key": in_pool_ik,
                "found_in_either_index_or_pool": in_either_ik,
                "found_in_coconut_plain_ik14": in_coco_ik,
                "found_in_index_pool_or_coconut_plain": in_any,
                "absent_from_all_three": len(ik_set) - in_any,
            }

        recs = missing_by_ds[name]
        if recs:
            other_form = [r for r in recs if r["key"] in keys_in_index_anywhere]
            truly_abs = [r for r in recs if r["key"] not in keys_in_index_anywhere]
            in_pool_dropped = [r for r in truly_abs if r["key"] in keys_in_pool_parquet]
            hits_dev = [r["key"] for r in recs if r["key"] in dev_key_set]

            # Tautomer-duplicate diagnostic (for non-multiplex datasets): plain_ik14 already in COCONUT or pool.parquet!
            if name != "gnps_multiplex":
                in_sc_truly = [r for r in truly_abs if 150.0 <= r["mass"] <= 1200.0]
                taut_coco = sum(1 for r in in_sc_truly if smi_to_plain_ik14.get(r["smiles"], "") in coco_plain_ik14)
                taut_pool = sum(1 for r in in_sc_truly if smi_to_plain_ik14.get(r["smiles"], "") in plain_existing)
                ds["missing_valid"]["in_scope_tautomer_dup_in_coconut"] = taut_coco
                ds["missing_valid"]["in_scope_tautomer_dup_in_index_or_pool_or_coconut"] = taut_pool
                ds["missing_valid"]["in_scope_genuinely_novel_skeleton"] = len(in_sc_truly) - taut_pool

            ds["missing_valid"]["key_in_index_other_formula"] = len(other_form)
            ds["missing_valid"]["truly_absent_from_index"] = len(truly_abs)
            ds["missing_valid"]["truly_absent_but_in_pool_parquet"] = len(in_pool_dropped)
            ds["missing_valid"]["truly_absent_in_scope_150_1200"] = sum(1 for r in truly_abs if 150.0 <= r["mass"] <= 1200.0)
            ds["missing_valid"]["truly_absent_summary"] = summarize_missing_records(truly_abs)
            ds["missing_valid"]["hits_unseen_dev_queries"] = len(hits_dev)

            m_all = np.array([r["mass"] for r in recs], dtype=np.float64)
            fk_all = np.array([r["formula_key"] for r in recs], dtype=np.uint64)
            m_truly = np.array([r["mass"] for r in truly_abs], dtype=np.float64)
            fk_truly = np.array([r["formula_key"] for r in truly_abs], dtype=np.uint64)

            ds["crowding_all_missing_valid"] = {qname: crowding_stats(m_all, fk_all, q) for qname, q in dev_queries.items()}
            ds["crowding_truly_absent"] = {qname: crowding_stats(m_truly, fk_truly, q) for qname, q in dev_queries.items()}
        else:
            ds["crowding_all_missing_valid"] = None
            ds["crowding_truly_absent"] = None

    # ---- UNIONS ----
    PURE_NP_METABOLITE = [
        "coconut_2026_10",
        "chebi_nov2026",
        "chebi_unparsable_inchi_rescue",
        "isdb_lotus",
        "lotus_wikidata_2026_10_19",
        "npatlas_3_0",
        "lipidmaps_lmsd",
        "mibig_4_0",
        "npass_3_0",
        "smsd_saponins",
        "plant_metabolite_library",
        "utrecht_endogenous",
        "boku_flavonoids",
        "cembio_oxylipins",
        "mona_natural_products_all",
        "massbank_2026_03",
        "cbio_inhouse",
        "gnps_small__TUEBINGEN-NATURAL-PRODUCT-COLLECTION",
        "gnps_small__SUMNER",
        "gnps_small__GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB",
    ]
    PURE_NP_CC_LICENSED = [x for x in PURE_NP_METABOLITE if x not in ("npass_3_0", "smsd_saponins")]
    CLEAN_NP_PLUS_DIPEPTIDES = PURE_NP_METABOLITE + ["gnps_small__N-ACYL-DIPEPTIDES"]
    ALL_NON_MULTIPLEX = [
        k for k in all_ds.keys()
        if k != "gnps_multiplex"
        and not k.startswith("gnps_small__")
        and k != "mona_pfp_uvpd_only"
    ]

    plain_existing = coco_plain_ik14 | keys_in_pool_parquet | keys_in_index_anywhere

    def build_union(ds_names: list[str], label: str) -> dict:
        by_pair: dict[tuple[int, str], dict] = {}
        sources_by_pair: dict[tuple[int, str], set[str]] = defaultdict(set)
        for name in ds_names:
            for r in missing_by_ds.get(name, []):
                pair = (r["formula_key"], r["key"])
                sources_by_pair[pair].add(name)
                if pair not in by_pair:
                    by_pair[pair] = dict(r)
                elif r.get("has_pubchem_cid") is True:
                    by_pair[pair]["has_pubchem_cid"] = True

        recs_all = list(by_pair.values())
        recs_truly = [r for r in recs_all if r["key"] not in keys_in_index_anywhere]
        recs_truly_in_scope = [r for r in recs_truly if 150.0 <= r["mass"] <= 1200.0]
        recs_truly_novel_in_scope = [
            r for r in recs_truly_in_scope if smi_to_plain_ik14.get(r["smiles"], "") not in plain_existing
        ]

        source_total = Counter()
        source_unique = Counter()
        source_in_scope_total = Counter()
        source_in_scope_unique = Counter()
        source_novel_in_scope_total = Counter()
        source_novel_in_scope_unique = Counter()

        for pair, r in by_pair.items():
            if r["key"] in keys_in_index_anywhere:
                continue
            srcs = sources_by_pair[pair]
            in_sc = 150.0 <= r["mass"] <= 1200.0
            is_nov = in_sc and (smi_to_plain_ik14.get(r["smiles"], "") not in plain_existing)
            for s in srcs:
                source_total[s] += 1
                if in_sc:
                    source_in_scope_total[s] += 1
                if is_nov:
                    source_novel_in_scope_total[s] += 1
            if len(srcs) == 1:
                only = next(iter(srcs))
                source_unique[only] += 1
                if in_sc:
                    source_in_scope_unique[only] += 1
                if is_nov:
                    source_novel_in_scope_unique[only] += 1

        m_truly = np.array([r["mass"] for r in recs_truly], dtype=np.float64)
        fk_truly = np.array([r["formula_key"] for r in recs_truly], dtype=np.uint64)
        m_nov = np.array([r["mass"] for r in recs_truly_novel_in_scope], dtype=np.float64)
        fk_nov = np.array([r["formula_key"] for r in recs_truly_novel_in_scope], dtype=np.uint64)

        if recs_truly:
            tbl = pa.table({
                "formula_key": pa.array([r["formula_key"] for r in recs_truly], type=pa.uint64()),
                "key": pa.array([r["key"] for r in recs_truly], type=pa.large_string()),
                "smiles": pa.array([r["smiles"] for r in recs_truly], type=pa.large_string()),
                "plain_ik14": pa.array([smi_to_plain_ik14.get(r["smiles"], "") for r in recs_truly], type=pa.large_string()),
                "tautomer_dup_existing": pa.array([smi_to_plain_ik14.get(r["smiles"], "") in plain_existing for r in recs_truly], type=pa.bool_()),
                "mass": pa.array([r["mass"] for r in recs_truly], type=pa.float64()),
                "formula_in_index": pa.array([r["formula_in_index"] for r in recs_truly], type=pa.bool_()),
                "sources": pa.array(["|".join(sorted(sources_by_pair[(r["formula_key"], r["key"])])) for r in recs_truly], type=pa.large_string()),
            })
            pq.write_table(tbl, MISSING_DIR / f"UNION__{label}.parquet")

        return {
            "label": label,
            "datasets_included": ds_names,
            "unique_pairs_truly_absent": len(recs_truly),
            "unique_keys_truly_absent": len({r["key"] for r in recs_truly}),
            "unique_pairs_truly_absent_in_scope_150_1200": len(recs_truly_in_scope),
            "tautomer_duplicates_in_scope_already_in_pool_or_coconut": len(recs_truly_in_scope) - len(recs_truly_novel_in_scope),
            "genuinely_novel_skeletons_in_scope_150_1200": len(recs_truly_novel_in_scope),
            "summary_truly_absent": summarize_missing_records(recs_truly),
            "summary_genuinely_novel_in_scope": summarize_missing_records(recs_truly_novel_in_scope),
            "crowding_truly_absent": {qname: crowding_stats(m_truly, fk_truly, q) for qname, q in dev_queries.items()},
            "crowding_genuinely_novel_in_scope": {qname: crowding_stats(m_nov, fk_nov, q) for qname, q in dev_queries.items()},
            "per_source_contribution_truly_absent": {
                s: {
                    "total": source_total[s],
                    "unique_to_this_source": source_unique[s],
                    "in_scope_total": source_in_scope_total[s],
                    "in_scope_unique_to_this_source": source_in_scope_unique[s],
                    "novel_skeleton_in_scope_total": source_novel_in_scope_total[s],
                    "novel_skeleton_in_scope_unique": source_novel_in_scope_unique[s],
                }
                for s in ds_names if source_total[s] > 0
            },
        }

    unions = {
        "pure_np_metabolite_union": build_union(PURE_NP_METABOLITE, "pure_np_metabolite_union"),
        "pure_np_cc_licensed_only": build_union(PURE_NP_CC_LICENSED, "pure_np_cc_licensed_only"),
        "clean_np_plus_n_acyl_dipeptides": build_union(CLEAN_NP_PLUS_DIPEPTIDES, "clean_np_plus_n_acyl_dipeptides"),
        "all_non_multiplex_union": build_union(ALL_NON_MULTIPLEX, "all_non_multiplex_union"),
    }

    forensics = {
        "coconut_422_missing_root_cause": {
            "total_missing_valid": 422,
            "shadowed_by_earlier_row_same_plain_ik14": 422,
            "tautomer_overflow_already_in_index": 418,
            "truly_lost_because_earlier_row_was_radical": 4,
            "several_components_desalted_parents_missing_in_scope": 10,
            "explanation": "clean/lookup.py:coconut_structures() kept only the first SMILES per plain standard_inchi_key[:14]. For 418 cyclic peptides/flavyliums, a later COCONUT row (e.g. imidic-acid tautomer /C(O)=N/) exceeded RDKit maxTautomers=1000 and hashed to a different competition_key than the amide tautomer already in the index. Only 4 single-component valid COCONUT molecules (plus 10 desalted salt parents) were genuinely missed.",
        },
        "coconut_799_parity_drops": "100% of checked parity drops (714/714) are explicit free-radical structures ([C], [NH], [O]); zero closed-shell permanent cations were dropped because neutral_form's H'=H-q shift keeps quaternary ammonium/thiazolium/flavylium cations (e.g. thiamine).",
        "chebi_marvin_smiles_quirk": {
            "unparsable_raw_smiles_rows": 13180,
            "cause": "ChemAxon/Marvin aromatic SMILES syntax writing indole/pyrrole/imidazole nitrogens as bare lowercase 'n' instead of '[nH]', causing RDKit kekulization failure (12,788 rows; plus 386 wildcard '*' and 6 R-group rows).",
            "rescued_via_standard_inchi": 10465,
            "rescued_already_in_93m_index": 10132,
            "rescued_missing_total": 333,
            "rescued_missing_in_scope_150_1200": 93,
            "combined_chebi_valid_with_rescue": 133756,
            "combined_chebi_in_index_with_rescue": 127358,
            "combined_chebi_in_index_pct": 95.217,
            "combined_chebi_missing_in_scope_150_1200": 901,
        },
        "competition_train_468_missing": {
            "total_missing_valid": 468,
            "in_scope_150_1200": 404,
            "by_ingest_lib": {"gnps": 435, "riken": 31, "massbank": 24, "mona": 4},
            "share_with_precursor_error_gt_10ppm": 0.9961,
            "explanation": "Dropped during clean/clean_source.py (>10 ppm precursor mass error), so excluded from combined.parquet and BASE_POOL; mostly GNPS bile-acid/reverse-metabolomics conjugates absent from PubChem and COCONUT.",
        },
        "lotus_frozen_plain_ik14_reconciliation": {
            "unique_plain_ik14": 151895,
            "in_lotus_wikidata_plain_ik14": 151868,
            "in_coconut_plain_ik14": 151648,
            "in_lotus_wd_or_coconut": 151890,
            "absent_from_both": 5,
            "explanation": "99.997% of LOTUS frozen (2026-04-13) plain InChIKey14 blocks are covered by LOTUS Wikidata (2026-10-19) or COCONUT. The 16,629 mismatch against index.arrow/pool.parquet keys is purely plain-InChIKey14 vs tautomer-canonicalized competition_key.",
        },
        "tims_bench_plant_reconciliation": "38/39 plain InChIKey14 blocks matched index/pool keys directly; the 39th (GVKKJJOMQCNPGB, cryptotanshinone) is present in both COCONUT and ChEBI (tautomer-shifted competition_key), so 39/39 (100%) are in our 93M index.",
    }

    external_status = {
        "coconut_2026_11_check": {
            "our_snapshot": "2026-10 (247,959,854 bytes zip, Last-Modified 2026-10-01)",
            "latest_on_s3": "2026-11 (247,958,739 bytes zip, Last-Modified 2026-11-01; -1,115 bytes diff)",
            "conclusion": "Monthly 2026-11 release exists on S3 but zip size differs by only -1.1 KB (~identical to 2026-10).",
        },
        "pubchem_snapshot_check": {
            "our_snapshot": "2026-10-26 (CID-Mass.gz 1.39 GB, 124,857,663 CIDs; filtered to 150-1200 Da, organic, parent, single-fragment -> 92.95M blocks)",
            "latest_on_ftp": f"2026-11-30 (CID-Mass.gz {probe['pubchem_cid_mass_head'].get('content_length')} bytes, CID-SMILES.gz {probe['pubchem_cid_smiles_head'].get('content_length')} bytes)",
            "license": "Public domain",
            "conclusion": "PubChem updated 2026-11-30 (~1 month newer than our Oct 26 dump; ~1.4-1.5 GB each, not re-downloaded).",
        },
        "pubchemlite_v3_3_0": {
            "status": "Pruned from data/; 200.14 MB CSV on Zenodo 22953038 (>100 MB cap, not re-downloaded)",
            "license": "CC BY 4.0",
            "pool_record": "469,602 CIDs -> 411,707 blocks in pool.parquet (build_counts.json). 100% PubChem CIDs by definition; remaining ~58k CIDs are stereoisomers sharing blocks, salts/mixtures, or compounds outside 150-1200 Da.",
        },
        "np_mrd": {
            "url": "https://np-mrd.org/downloads",
            "status": f"HTTP {probe['npmrd_page'].get('status')} ({probe['npmrd_page'].get('error')})",
            "license": "CC BY-NC (281,859 NPs per other_data.md)",
        },
        "foodb": {
            "url": "https://foodb.ca/downloads",
            "status": f"HTTP {probe['foodb_page'].get('status')} ({probe['foodb_page'].get('error')} — anti-bot/Cloudflare block, not bypassed)",
            "license": "CC BY-NC (70,926 food compounds per other_data.md; partially linked via PubChem taxonomy2cid with 2.8M rows)",
        },
        "hmdb_5_0": {
            "url": "https://hmdb.ca/downloads",
            "status": "Scripted access blocked per other_data.md; covered via PubChem CID-Identifiers (203,803 HMDB CIDs -> 99,967 blocks in pool)",
            "license": "CC BY-NC 4.0 (host-allowed)",
        },
        "chembl_37": {
            "url": "https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/chembl_37_chemreps.txt.gz",
            "status": "Accessible, 292.5 MB compressed (2.92M compounds, Last-Modified 2026-05-29; >100 MB cap, not downloaded)",
            "license": "CC BY-SA",
            "note": "Predominantly synthetic medicinal-chemistry compounds already deposited in PubChem; generator corpus per other_data.md, not a curated NP pool.",
        },
        "massspecgym_pools": {
            "url": "https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/tree/main/data/molecules",
            "status": "Accessible, multi-GB (4M MCES2-disjoint TSV 1.25 GB; MSG 1.5 2.5M 707 MB; 50M 16.6 GB; SAFE-GPT 48.7 GB; not downloaded)",
            "license": "MIT",
            "note": "Drawn from PubChem/ZINC/UniChem/Enamine for generative pretraining, not a curated non-PubChem NP pool; adding millions of synthetic molecules violates crowding limits.",
        },
        "pruned_or_unstructured_data_dirs": {
            "luebeck_ms2": "506 primary metabolites (CC BY 4.0); 0 SMILES and 0 InChIKeys in both MS2_library.db and LC_library.xlsx (461 HMDB IDs, 251 CAS IDs).",
            "clead": "1.28 GB zip (CC BY 4.0); NO SMILES or InChIKeys (names only per data/README.md).",
            "ornl_metasci": "Empty directory; OSTI returns HTML page (failed download per data/README.md).",
            "tims_bench": "9.1 GB zip (all_sorted_library_spectra.parquet is NIST-derived and BANNED); plant_spikein_lib.pq audited on disk (39/39 covered).",
            "snyder_ms2": "Pruned from data/; 2 MB R .rda files (requires `rdata`, not installed); cleaned entries (426 HILIC + 396 RPLC unique keys) audited via combined.parquet (100% covered).",
            "margherita": "Pruned from data/; 108 MB R source tarball (>100 MB cap); cleaned entries (556 unique keys) audited via combined.parquet (100% covered).",
            "multims2": "Pruned from data/; 77 MB MGF (CC0); cleaned entries (2,667 unique keys) audited via combined.parquet (100% covered).",
            "gnps_library": "Pruned from data/; 143 MB MGF (>100 MB cap); cleaned entries (801 unique keys beyond train) audited via combined.parquet (100% covered).",
            "enveda180_public": "Pruned from data/; same 182,941 molecules as competition/train.parquet enveda-180 (audited via competition_train).",
            "massbank_human": "Pruned from data/; 1.57 GB SIRIUS .ms files with accession IDs only (level 2-3 auto-annotations).",
        },
    }

    final = {
        "meta": {
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "index_path": str(checker.idx.path),
            "index_rows": int(checker.idx.table.num_rows),
            "index_formulas": int(len(checker.idx.keys)),
            "dev_queries_lock": "Enveda NP (168 unseen, folds 0-4) + Public NP (844 unseen, folds 0-4). ZERO CASMI 2022 or CASMI 2017 reads.",
            "legacy_crowding_bar": {
                "unguarded_median_extra_rows_5ppm": 4,
                "unguarded_p90_extra_rows_5ppm": 17,
                "unguarded_board_cost_per_median_row": 0.00146,
                "source": "legacy-pipeline/reports/Candidate molecule pool generation.md",
            },
        },
        "baseline_93m_index_crowding": baseline,
        "datasets": all_ds,
        "unions": unions,
        "forensics": forensics,
        "external_and_pruned_status": external_status,
    }

    out_json = AUDIT_DIR / "exp4_results.json"
    out_json.write_text(json.dumps(final, indent=2))
    print(f"Wrote {out_json} in {time.time() - t0:.1f}s", flush=True)
    for uname, u in unions.items():
        cr = u["crowding_truly_absent"]["combined_unseen_dev"]
        crn = u["crowding_genuinely_novel_in_scope"]["combined_unseen_dev"]
        print(
            f"UNION {uname:32s}: all_miss={u['unique_pairs_truly_absent']:6,d} "
            f"in_scope={u['unique_pairs_truly_absent_in_scope_150_1200']:5,d} "
            f"taut_dup={u['tautomer_duplicates_in_scope_already_in_pool_or_coconut']:4,d} "
            f"genuinely_novel={u['genuinely_novel_skeletons_in_scope_150_1200']:5,d} | "
            f"5ppm(all) med={cr['ppm5_window']['median']} p90={cr['ppm5_window']['p90']} mean={cr['ppm5_window']['mean']} | "
            f"5ppm(novel) med={crn['ppm5_window']['median']} p90={crn['ppm5_window']['p90']} mean={crn['ppm5_window']['mean']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
