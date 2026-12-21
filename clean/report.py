"""Markdown tables for results/clean/README.md from the per-source and combined reports.

Run: .venv/bin/python -I clean/report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

from clean import RESULTS  # noqa: E402
from clean.sources import FLAGGED_ORDER, SOURCES, YES_ORDER, output_name  # noqa: E402

# "admitted spectra" of docs/handoff/cleaning_handoff.md section 5 (the audit's filters, results/data_audit/observations.json)
ADMITTED = {"massbank_2026.03": 96870, "gnps_library": 10138, "gnps_reframe_orbitrap": 13298, "gnps_small_libraries:TUEBINGEN-NATURAL-PRODUCT-COLLECTION": 738,
            "multims2": 28402, "boku_flavonoids": 7121, "utrecht_endogenous": 2169, "expolib": 3665, "cbio_inhouse": 569, "cembio_oxylipins": 728,
            "mona_natural_products:BEH_C18_Natural_Products_Pos": 2504, "mona_natural_products:BEH_C18_Natural_Products_Neg": 1846,
            "mona_natural_products:HCD_natural_product_library": 1941, "mona_natural_products:Alkaloids_QE_pos": 670, "mona_natural_products:Alkaloids_QE_neg": 130,
            "mona_natural_products:TOF_alkaloids_pos": 565, "mona_natural_products:TOF_alkaloids_neg": 147, "mona_natural_products:Dipeptide_pos": 519,
            "mona_natural_products:Dipeptide_neg": 304, "mona_natural_products:Vaniya-Fiehn_Natural_Products_Library": 37840, "tims_bench:plant_spikein_lib": 123,
            "gnps_small_libraries:N-ACYL-DIPEPTIDES": 2087, "gnps_small_libraries:GNPS-SYNTHESIS-CARNITINES": 1559,
            "gnps_small_libraries:GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB": 637, "mona_natural_products:MetaboBASE": 711, "snyder_ms2": 3455, "margherita": 2097}


def load(name: str) -> dict | None:
    p = RESULTS / f"{output_name(name)}.json"
    return json.loads(p.read_text()) if p.exists() else None


def per_source_table() -> str:
    lines = ["| source | group | read | after filters | with structure | adduct mapped | precursor ≤ 20 ppm | final | audit's admitted | difference | validation |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in ["train"] + YES_ORDER + FLAGGED_ORDER:
        r = load(name)
        if r is None:
            lines.append(f"| {name} | {SOURCES[name].group} | not run |||||||||")
            continue
        c = r["counts"]
        adm = ADMITTED.get(name)
        diff = f"{(c['final'] - adm) / adm:+.0%}" if adm else ""
        lines.append(f"| {name} | {r['group']} | {c['read']:,} | {c['after_filters']:,} | {c['after_structure']:,} | {c['after_adduct']:,} | {c['after_precursor']:,} | "
                     f"{c['final']:,} | {adm:,} | {diff} | {'pass' if r['validation']['passes'] else 'FAIL'} |" if adm else
                     f"| {name} | {r['group']} | {c['read']:,} | {c['after_filters']:,} | {c['after_structure']:,} | {c['after_adduct']:,} | {c['after_precursor']:,} | "
                     f"{c['final']:,} | | | {'pass' if r['validation']['passes'] else 'FAIL'} |")
    return "\n".join(lines)


def drops_table() -> str:
    lines = ["| source | dropped at each stage (count) | adduct spellings that did not map (top 5) |", "|---|---|---|"]
    for name in ["train"] + YES_ORDER + FLAGGED_ORDER:
        r = load(name)
        if r is None:
            continue
        drops = ", ".join(f"{k} {v:,}" for k, v in sorted(r["dropped"].items(), key=lambda kv: -kv[1])) or "none"
        un = ", ".join(f"`{k}` {v}" for k, v in list(r["adducts_unmapped"].items())[:5]) or "none"
        lines.append(f"| {name} | {drops} | {un} |")
    return "\n".join(lines)


def columns_table() -> str:
    lines = ["| source | ingest_lib values (rows) | instrument classes | activation | energy units | licences | flags |", "|---|---|---|---|---|---|---|"]
    for name in ["train"] + YES_ORDER + FLAGGED_ORDER:
        r = load(name)
        if r is None:
            continue
        f = lambda d: ", ".join(f"{k} {v:,}" for k, v in sorted(d.items(), key=lambda kv: -kv[1])) or "none"  # noqa: E731
        lines.append(f"| {name} | {f(r['rows_by_ingest_lib'])} | {f(r['instrument_classes'])} | {f(r['activation'])} | {f(r['energy_units'])} | {f(r['licences'])} | {f(r['flags'])} |")
    return "\n".join(lines)


def combined_table(stem: str) -> str:
    r = load(stem)
    if r is None:
        return f"({stem}: not run)"
    lines = [f"rows in {r['rows_in']:,}, rows out {r['rows_out']:,}, dropped {r['dropped']:,}; distinct molecule keys {r['distinct_molecule_keys']:,}; "
             f"observation-key duplicates {r['observation_key_duplicates']}; precursor re-check {r['precursor_check']['within_20ppm']:,} of {r['precursor_check']['rows']:,} within 20 ppm "
             f"({r['precursor_check']['share']:.1%}, median {r['precursor_check']['median_abs_ppm']:.2f} ppm); validation {'pass' if r['validation']['passes'] else 'FAIL'}.", "",
             "| source | rows in | kept | dropped | dropped as a duplicate of (rule:source, count) |", "|---|---|---|---|---|"]
    for name, s in r["sources"].items():
        by = ", ".join(f"{k} {v:,}" for k, v in list(s["dropped_by"].items())[:6]) or ""
        lines.append(f"| {name} | {s['rows_in']:,} | {s['kept']:,} | {s['dropped']:,} | {by} |")
    lines += ["", "| train library | rows in | dropped as duplicates |", "|---|---|---|"]
    for lib, s in sorted(r["train_by_ingest_lib"].items(), key=lambda kv: -kv[1]["rows_in"]):
        lines.append(f"| {lib} | {s['rows_in']:,} | {s['dropped']:,} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print("## Per-source counts\n\n" + per_source_table())
    print("\n## Drops and unmapped adducts\n\n" + drops_table())
    print("\n## Column vocabularies\n\n" + columns_table())
    print("\n## Combined (required sources)\n\n" + combined_table("combined"))
    print("\n## Combined with the flagged sources\n\n" + combined_table("combined_flagged"))
