"""Markdown tables for benchmark/README.md: the composition of both tiers and every scored method per tier and
condition, from build/benchmark/composition.json and results/benchmark/*.scores.json.

Run: .venv/bin/python -I benchmark/report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

from benchmark import BUILD, RESULTS  # noqa: E402
from benchmark.conditions import CONDITIONS  # noqa: E402


def composition_table() -> str:
    c = json.loads((BUILD / "composition.json").read_text())
    rows = [("molecules", lambda t: f"{t['molecules']:,}"), ("query spectra", lambda t: f"{t['spectra']:,}"),
            ("spectra per molecule (median / p90 / max)", lambda t: f"{t['spectra_per_molecule']['median']:.0f} / {t['spectra_per_molecule']['p90']:.0f} / {t['spectra_per_molecule']['max']}"),
            ("molecules with several adducts", lambda t: f"{t['molecules_with_several_adducts']:,}"),
            ("energies known", lambda t: f"{t['energies_known']:.0%}"),
            ("slices", lambda t: ", ".join(f"{k} {v:,}" for k, v in t["by_slice"].items())),
            ("query libraries", lambda t: ", ".join(f"{k} {v:,}" for k, v in sorted(t["by_query_lib"].items(), key=lambda kv: -kv[1])[:6])),
            ("reference spectra per molecule (none / 1-5 / 6-50 / >50)", lambda t: " / ".join(f"{t['by_refs'].get(k, 0):,}" for k in ("0", "1-5", "6-50", ">50"))),
            ("reference spectra per molecule (p10 / median / p90)", lambda t: f"{t['reference_spectra_per_molecule']['p10']:.0f} / {t['reference_spectra_per_molecule']['median']:.0f} / {t['reference_spectra_per_molecule']['p90']:.0f}"),
            ("in COCONUT", lambda t: f"{t['in_coconut']:,}"),
            ("exact mass (min / p10 / median / p90 / max)", lambda t: " / ".join(str(t["exact_mass_quantiles"][k]) for k in ("min", "p10", "median", "p90", "max"))),
            ("mass bins (<348 / >=348)", lambda t: f"{t['by_mass_bin'].get('<348', 0):,} / {t['by_mass_bin'].get('>=348', 0):,}"),
            ("NP-likeness, median", lambda t: "" if t["np_score_median"] is None else f"{t['np_score_median']}"),
            ("query spectra by adduct", lambda t: ", ".join(f"{k} {v:,}" for k, v in t["spectra_by_adduct"].items())),
            ("query spectra by instrument class", lambda t: ", ".join(f"{k} {v:,}" for k, v in t["spectra_by_instrument_class"].items()))]
    lines = ["| | tier 1 (timsTOF) | tier 2 (off-instrument) |", "|---|---|---|"]
    for name, f in rows:
        lines.append(f"| {name} | {f(c['tier1'])} | {f(c['tier2'])} |")
    return "\n".join(lines)


def scores_table(tier: int) -> str:
    files = sorted(RESULTS.glob(f"*_t{tier}_*.scores.json"))
    by = {}
    for p in files:
        s = json.loads(p.read_text())
        by.setdefault(s["label"], {})[s["condition"]] = s
    if not by:
        return "(no scores yet)"
    lines = ["| method | " + " | ".join(CONDITIONS) + " |", "|---|" + "---|" * len(CONDITIONS)]
    for label, conds in sorted(by.items()):
        cells = []
        for c in CONDITIONS:
            s = conds.get(c)
            cells.append(f"{s['mrr']:.3f} [{s['mrr_ci95'][0]:.3f}, {s['mrr_ci95'][1]:.3f}]" if s else "")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def slices_table(tier: int, label: str, condition: str) -> str:
    p = RESULTS / f"{label}_t{tier}_{condition}.scores.json"
    if not p.exists():
        return f"({p.name} missing)"
    s = json.loads(p.read_text())
    lines = [f"`{label}`, tier {tier}, {condition}: MRR {s['mrr']:.3f}, hit@1 {s['hit@1']:.3f}, hit@25 {s['hit@25']:.3f}, formula of the top guess right {s['formula_top1']:.3f}", ""]
    for col, groups in s["slices"].items():
        lines.append(f"- by {col}: " + "; ".join(f"{v} (n={g['n']}) {g['mrr']:.3f}" for v, g in groups.items() if g.get("n")))
    return "\n".join(lines)


if __name__ == "__main__":
    print("## Composition\n\n" + composition_table())
    for tier in (1, 2):
        print(f"\n## Anchor methods, tier {tier} (MRR@25 with 95 % bootstrap interval)\n\n" + scores_table(tier))
    print("\n## Slices of the cosine anchor\n")
    for tier in (1, 2):
        print(slices_table(tier, "cosine_library", "class1") + "\n")
        print(slices_table(tier, "cosine_padded", "class2") + "\n")
