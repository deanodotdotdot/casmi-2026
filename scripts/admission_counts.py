"""What admitting MoNA MetaboBASE, the Snyder libraries and margheRita (28 October 2026) added to the combined table,
and where their molecules sit in the candidate pool: results/clean/admission.json.

The three sources are last in the deduplication precedence (clean.sources.YES_ORDER), so they cannot remove a row of
any earlier source: the table without their rows is the table before the admission (checked on 28 October 2026
against the earlier build/clean/combined.parquet, column by column: an exact prefix of the new one). The counts below
therefore need only the new table. "Negative mode" is the adduct's sign (`ionization_mode`); a molecule is new when
every row of it comes from the admitted sources; the pool is build/pool/pool.parquet as built before the admission.

Run: .venv/bin/python -I scripts/admission_counts.py
"""
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
COMBINED = ROOT / "build" / "clean" / "combined.parquet"
POOL = ROOT / "build" / "pool" / "pool.parquet"
OUT = ROOT / "results" / "clean" / "admission.json"
ADMITTED = {"mona_natural_products:MetaboBASE": ("mona_natural_products:MetaboBASE",),
            "snyder_ms2": ("snyder_ms2:mpsnyder_hilic_ms2", "snyder_ms2:mpsnyder_rplc_ms2"), "margherita": ("margherita",)}


def totals(t) -> dict:
    neg = t.ionization_mode == "negative"
    mols, mols_neg = t.molecule_key.nunique(), t[neg].molecule_key.nunique()
    return {"rows": len(t), "molecules": mols, "negative_rows": int(neg.sum()), "negative_row_share": round(float(neg.mean()), 4),
            "molecules_with_negative_spectra": mols_neg, "molecules_with_negative_share": round(mols_neg / mols, 4)}


def main() -> None:
    t = pq.read_table(COMBINED, columns=["molecule_key", "normalized_smiles", "ionization_mode", "ingest_lib"]).to_pandas()
    source = {lib: name for name, libs in ADMITTED.items() for lib in libs}
    t["admitted"] = t.ingest_lib.map(source)
    before = t[t.admitted.isna()]
    old_keys = set(before.molecule_key)
    out = {"what": __doc__.split("\n\n")[0], "command": ".venv/bin/python -I scripts/admission_counts.py",
           "before": totals(before), "after": totals(t), "sources": {}}
    out["net"] = {k: out["after"][k] - out["before"][k] for k in ("rows", "molecules", "negative_rows", "molecules_with_negative_spectra")}
    new_by_source = {}
    for name in ADMITTED:
        m = t[t.admitted == name]
        keys = set(m.molecule_key)
        new_by_source[name] = keys - old_keys
        out["sources"][name] = {"rows_kept": len(m), "negative_rows": int((m.ionization_mode == "negative").sum()), "molecules": len(keys),
                                "molecules_new_to_table": len(keys - old_keys), "molecules_already_in_table": len(keys & old_keys),
                                "rows_by_ingest_lib": m.ingest_lib.value_counts().to_dict()}
    names = list(ADMITTED)
    out["new_molecules_in_two_sources"] = {f"{a} & {b}": len(new_by_source[a] & new_by_source[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    new_keys = set().union(*new_by_source.values())
    assert len(new_keys) == out["net"]["molecules"]
    pool = pq.read_table(POOL, columns=["molecule_key", "tier", "in_library", "in_coconut"]).to_pandas().set_index("molecule_key")

    def against_pool(keys: set) -> dict:
        present = sorted(k for k in keys if k in pool.index)
        sub = pool.loc[present]
        return {"molecules": len(keys), "absent_from_pool": len(keys) - len(present), "in_tier_A": int((sub.tier == "A").sum()),
                "in_tier_B": int((sub.tier == "B").sum()), "flagged_in_library": int(sub.in_library.sum()), "in_coconut": int(sub.in_coconut.sum())}
    smiles = t.drop_duplicates("molecule_key").set_index("molecule_key").normalized_smiles
    absent = sorted(k for k in new_keys if k not in pool.index)
    out["pool"] = {"new_molecules": against_pool(new_keys), "all_admitted_molecules": against_pool(set(t[t.admitted.notna()].molecule_key)),
                   "new_molecules_by_source": {n: against_pool(k) for n, k in new_by_source.items()},
                   "new_molecules_absent_from_pool": [{"molecule_key": k, "smiles": smiles[k], "source": [n for n, s in new_by_source.items() if k in s]} for k in absent]}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
