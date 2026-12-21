"""Write pipeline/results/formula_to_isomer/README.md from the records beside it (pool_formulas.json, shortlist_t*.json,
known_isomers.json, isomer_counts.json), so that every figure on the page is the records'.

  .venv/bin/python -I pipeline/results/formula_to_isomer/scripts/render_readme.py
"""
from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1]
SETS = [("tier1_test_like", "**tier 1, test-like** (Enveda NP examples, TIMS-Bench)"),
        ("tier1_gnps_in_bio_sources", "tier 1, GNPS uploads: in COCONUT or a biological source"),
        ("tier1_gnps_in_pubchem_only", "tier 1, GNPS uploads: in PubChem only"),
        ("tier1_gnps_in_no_database", "tier 1, GNPS uploads: in no database"),
        ("tier1_all", "**tier 1, all**"), ("tier2_all", "**tier 2, all**")]
BANDED = [("tier1_test_like", "tier 1, test-like"), ("tier1_all", "tier 1, all"), ("tier2_all", "tier 2, all")]


def pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f} %"


def n(x) -> str:
    return "-" if x is None else f"{x:,.0f}"


def e(x) -> str:
    return "-" if x is None else f"{x:.1f}"


def mp(d) -> str:
    return f"{n(d['median'])} / {n(d['p90'])}"


def main() -> None:
    pf = json.loads((RESULTS / "pool_formulas.json").read_text())
    sh = {t: json.loads((RESULTS / f"shortlist_t{t}.json").read_text()) for t in (1, 2)}
    ki = json.loads((RESULTS / "known_isomers.json").read_text())
    ic = json.loads((RESULTS / "isomer_counts.json").read_text())
    S = ki["sets"]
    lost = {t: S[k]["reach"]["answer_listed_but_not_under_its_formula"] for t, k in (("test-like", "tier1_test_like"), ("tier-2", "tier2_all"))}
    ANSWER_NOTE = ("- **Answer known under its formula** misses " + " and ".join(f"{sum(v.values())} {t} molecules" for t, v in lost.items())
                   + " that the table does list: it files them in a charged form or with another element ("
                   + ", ".join(f"{v.get('charged_or_other_element', 0)} {t}" for t, v in lost.items()) + ") or isotope-labelled ("
                   + ", ".join(f"{v.get('isotope_labelled', 0)} {t}" for t, v in lost.items())
                   + "), so the entry's formula is not the neutral molecule's. An index built for this stage would file each structure under its neutral form.")
    pg = ki["against_recall_page"]
    tl, t1 = pg["tier1_test_like"], pg["tier1_all"]
    moved = "; ".join(f"a {d['exact_mass']:.0f} Da {d['slice']} answer from rank {d['rank_on_the_page']:.0f} there to {d['rank_here']:.0f} here" for d in t1["disagreements"])
    PAGE_NOTE = (f"- **Against the committed recall page** ([pipeline/results](../README.md)): the answer's formula is in the 20 for {tl['in_the_20_here']} of the"
                 f" {tl['molecules']} test-like molecules here and {tl['in_the_20_on_the_page']} there; tier 1 as a whole {t1['in_the_20_here']:,} here and {t1['in_the_20_on_the_page']:,} there."
                 f" The page scales a sampled molecule's rank from its sample, and this reading scores those tables in full where it can: {moved}."
                 f" Tier 2: {pg['tier2_all']['in_the_20_here']:,} here, {pg['tier2_all']['in_the_20_on_the_page']:,} there.")
    L = ["# Isomers for the top-20 formulas: what the two sources offer", "",
         "Measurements for the stage after the formula scorer ([design note](../../docs/formula-to-isomers.md)): given a",
         "molecule's 20 best formulas, where do the candidate structures come from? Two sources are measured on the dev",
         "tiers: the **known isomers** of each formula (structures that some database already lists), and **generation**",
         "(every constitutional isomer the formula allows). This page is written by `scripts/render_readme.py` from the",
         "records beside it.", "",
         "## What was read", "",
         f"- **Known structures.** The list is the table the legacy pipeline assembled, `{pf['pool']}`: {pf['rows']:,} structures (COCONUT, the",
         "  spectral libraries' molecules, and PubChem's organic single-component compounds of 150-1,200 Da). It is used",
         "  only as a list of known structures, indexed here by molecular formula (`scripts/pool_formulas.py`, RDKit",
         f"  {pf['rdkit']}). {pf['by_status']['usable']:,} entries are usable (neutral, the ten elements, valid under the formula stage's rules),",
         f"  carrying {pf['distinct_formulas_usable']:,} distinct formulas; {pf['by_status']['charged_or_other_element']:,} are charged or hold another element,",
         f"  {pf['by_status']['isotope_labelled']:,} are isotope-labelled, {pf['by_status']['fails_physical_rules']:,} fail the rules and {pf['by_status']['unparsable']:,} do not parse.",
         f"  **bio** below is the subset with a biological annotation (COCONUT, a library molecule, or a PubChem compound with an organism or",
         f"  pathway link or a metabolite-database identifier): {pf['by_status_and_tier']['A']['usable']:,} usable entries, {pf['distinct_formulas_usable_tier_A']:,} formulas. **all** is every entry.",
         "- **The shortlists** (`scripts/shortlist.py`): each molecule's 20 formulas by the scorer's `llr` (revision 4), ties against",
         "  the answer. A molecule with more than 10,000 formulas was scored on a sample, so its top 20 is rebuilt here:"]
    for t in (1, 2):
        m, c = sh[t]["methods"], sh[t]["check"].get("estimate_against_exact", {})
        L.append(f"  - tier {t}: {m.get('scored', 0):,} molecules read from the scores; {m.get('exact', 0)} large tables below {sh[t]['exact_below_da']:g} Da scored in full here;"
                 f" {m.get('estimated', 0)} above it estimated (the answer and every formula with a known structure scored exactly, their ranks"
                 f" scaled from the sample). On the {c.get('molecules', 0)} exact ones the estimate names {c.get('known_in_estimated_top20_total')} formulas with a known"
                 f" structure in the top 20 against {c.get('known_in_exact_top20_total')} in truth ({c.get('in_both_total')} shared) and calls the answer the same way"
                 f" for {c.get('answer_calls_agree')} of {c.get('molecules')}.")
    L += ["- **The sets.** Tier 1 is read without its final held-out slice. Its GNPS uploads are split by where the legacy",
          "  benchmark found the molecule once its own library entry is set aside: in COCONUT or a biologically annotated",
          "  PubChem record, in PubChem only, or in no database (1,010 molecules, the benchmark's stand-in for the test's",
          "  third class). The answer's own entries are left out of every count of isomers: the counts are of rivals.", "",
          "## Reach: is the answer among the known isomers of the 20 formulas?", "",
          "| set | molecules | answer's formula enumerated | in the 20 | answer known under its formula | **both** | in PubChem | in COCONUT | in neither | legacy mass window holds it |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, label in SETS:
        r = S[k]["reach"]
        L.append(f"| {label} | {S[k]['molecules']:,} | {pct(r['answer_formula_enumerated'])} | {pct(r['answer_formula_in_top20'])} | {pct(r['answer_known_under_its_formula'])} | **{pct(r['both'])}** | "
                 f"{pct(r['answer_in_pubchem'])} | {pct(r['answer_in_coconut'])} | {pct(r['answer_in_neither'])} | {pct(r['answer_in_legacy_mass_window'])} |")
    L += ["",
          "- **Both** is the stage's recall at its cut for a lookup of known isomers: the formula is shortlisted and the structure is",
          "  listed under it. Every dev molecule is a library molecule, so the table lists all of them; a molecule *in neither* PubChem",
          "  nor COCONUT is listed only because a library measured it. Under the test's third class (not in PubChem) that entry does",
          "  not exist, and the lookup's reach on those molecules is **0 by definition**; their row shows the formula stage's part alone.",
          ANSWER_NOTE,
          "- **Legacy mass window**: the entries within 5 ppm of the consensus mass, bio entries out to 10 ppm (the legacy champion's",
          "  candidate set), for comparison.",
          PAGE_NOTE, "",
          "### Reach by cut", "",
          "The same reading if only the first k formulas were used, with the known isomers that k formulas bring (all sources, median / p90).", "",
          "| set | k = 1 | 3 | 5 | 10 | 20 |", "|---|---:|---:|---:|---:|---:|"]
    for k, label in SETS:
        b = S[k]["by_k"]
        L.append(f"| {label}: answer's formula in the first k | " + " | ".join(pct(b[str(x)]["answer_formula_in_top_k"]) for x in (1, 3, 5, 10, 20)) + " |")
        L.append(f"| reach | " + " | ".join(pct(b[str(x)]["reach"]) for x in (1, 3, 5, 10, 20)) + " |")
        L.append(f"| known isomers | " + " | ".join(mp(b[str(x)]["known_all"]) for x in (1, 3, 5, 10, 20)) + " |")
    L += ["", "## The field: how many known isomers the 20 formulas have", "",
          "Median / 90th percentile per molecule.", "",
          "| set | known isomers of the 20, all | bio | formulas of the 20 with a known isomer (all / bio, median) | of the answer's formula, all | bio | legacy mass window | the 20's isomers over the window's entries (median) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, label in SETS:
        s = S[k]
        a, f = s["known_isomers_of_the_20"], s["known_isomers_of_the_answer_formula"]
        w = s["legacy_mass_window"]
        L.append(f"| {label} | {mp(a['all'])} | {mp(a['bio'])} | {a['formulas_with_a_known_isomer_median']['all']:g} / {a['formulas_with_a_known_isomer_median']['bio']:g} | "
                 f"{mp(f['all'])} | {mp(f['bio'])} | {mp(w['entries'])} | {w['known_isomers_of_the_20_over_window_entries_median']:.2f} |")
    L += ["", "### Where the answer's formula sits in that field", "",
          "| set | answer's formula in the 20 | it is the first of the 20 with a known isomer (all / bio) | known isomers under formulas ranked above it, all (median / p90) | its isomers' share of the 20's (median) | share of the legacy window's entries with the answer's formula (median) | with one of the 20 | share of the bio entries within 5 ppm with the answer's formula (median) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, label in SETS:
        s = S[k]
        h, w = s["when_answer_formula_in_top20"], s["legacy_mass_window"]
        L.append(f"| {label} | {h['molecules']:,} | {pct(h['it_is_the_first_formula_with_a_known_isomer']['all'])} / {pct(h['it_is_the_first_formula_with_a_known_isomer']['bio'])} | "
                 f"{mp(h['known_isomers_of_formulas_ranked_above']['all'])} | {pct(s['known_isomers_of_the_answer_formula']['share_of_the_20s_isomers_median'])} | "
                 f"{pct(w['share_carrying_the_answer_formula_median'])} | {pct(w['share_carrying_one_of_the_20_median'])} | {pct(w['bio_within_5ppm_share_carrying_the_answer_formula_median'])} |")
    L += ["", "### By mass band (Da)", "",
          "| set | band | molecules | reach | known isomers of the 20, all | bio | of the answer's formula, all | bio | legacy mass window |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, label in BANDED:
        for b, s in S[k]["by_band"].items():
            L.append(f"| {label} | {b} | {s['molecules']:,} | {pct(s['reach']['both'])} | {mp(s['known_isomers_of_the_20']['all'])} | {mp(s['known_isomers_of_the_20']['bio'])} | "
                     f"{mp(s['known_isomers_of_the_answer_formula']['all'])} | {mp(s['known_isomers_of_the_answer_formula']['bio'])} | {mp(s['legacy_mass_window']['entries'])} |")
    f, nb = ic["fit"], ic["notebook"]
    L += ["", "## Generation: how many isomers the 20 formulas allow", "",
          f"No exact count is published above {f['heavy_atom_range'][1]} heavy atoms, so these are extrapolations (`scripts/isomer_counts.py`): {f['points']} published exact counts",
          f"({f['heavy_atom_range'][0]}-{f['heavy_atom_range'][1]} heavy atoms; Surge, MAYGEN and OMG/MOLGEN tables) fitted as log10(isomers) = {f['log10_isomers']} (R2 {f['r2']},",
          f"residual sd {f['residual_sd_log10']} in log10), then read at the shortlisted formulas. Counts grow faster than exponentially with size, so a line",
          "fitted at 10-18 atoms and read at 30 understates; read the exponents as orders of magnitude at best. A dash: the band's",
          "shortlists are the estimated ones, which list only the formulas with a known structure.", "",
          "| set | band | molecules | answer's heavy atoms (median) | log10 isomers of the answer's formula (median) | of the median shortlisted formula | of the smallest shortlisted formula | of all 20 together |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for k, label in (("tier1_test_like", "tier 1, test-like"), ("tier1_all", "tier 1, all"), ("tier2_all", "tier 2, all")):
        s = ic["sets"][k]
        rows = [("all", s)] + list(s["by_band"].items())
        for b, r in rows:
            sl = r["shortlist"]
            L.append(f"| {label} | {b} | {r['molecules']:,} | {n(r['answer']['heavy_atoms']['median'])} | {e(r['answer']['log10_isomers']['median'])} | "
                     f"{e(sl['log10_isomers_median_formula']['median'])} | {e(sl['log10_isomers_smallest_formula']['median'])} | {e(sl['log10_isomers_all_20']['median'])} |")
    L += ["",
          f"- **What a notebook can look up.** Generating is not the limit; keying is. {nb['hours']} hours on {nb['cores']} vCPUs at {nb['inchikeys_per_core_second']:,} InChIKeys a second per core",
          f"  (measured on this box by the legacy research notes) keys {nb['structures_keyed_in_all']:.1e} structures in all: {nb['structures_keyed_per_molecule']:.1e} per molecule for {nb['molecules']}",
          f"  molecules (10^{nb['log10_per_molecule']}), {nb['structures_keyed_per_formula']:.1e} per formula. The share of molecules whose 20 formulas fit that budget together:"]
    for k, label in (("tier1_test_like", "tier 1, test-like"), ("tier1_all", "tier 1, all"), ("tier2_all", "tier 2, all")):
        s = ic["sets"][k]
        L.append(f"  - {label}: {pct(s['shortlist']['share_of_molecules_whose_20_fit_the_notebook'])} of {s['shortlist']['molecules_with_a_complete_list']:,} molecules with a complete list;"
                 f" the answer's formula is within the published sizes (at most 18 heavy atoms) for {pct(s['answer']['share_within_published_sizes'])};"
                 f" known isomers are 10^{s['known_isomers_over_all_isomers_log10_median']} of the answer's formula's isomers (median).")
    L += ["", "## The records", "",
          "- `pool_formulas.json`: the formula of every known structure, counts by status.",
          "- `shortlist_t1.json`, `shortlist_t2.json`, `shortlist_check_t*.csv`: how each molecule's top 20 was obtained, and the estimate against the exact lists.",
          "- `known_isomers.json`, `known_isomers_t1.csv`, `known_isomers_t2.csv`: the reach and field readings, by set and band, and one row per molecule.",
          "- `isomer_counts.json`: the fit, the published counts' sources, and the extrapolated sizes by set and band.",
          "- The derived tables (`build/isomers/pool_formulas.parquet`, `shortlist_t*.parquet`) are rebuilt by the scripts in the order above.", "",
          "The stage's own records, read on [the recall page](../README.md) and in [the stage's README](../../formula_to_isomer/README.md):", "",
          "- `recall_top20_t1.json`, `recall_top50_t1.json`, `recall_top100_t1.json` and the same for tier 2, each with a `.csv` of one row per molecule:"
          " the stage's recall at cuts 20, 50 and 100 (`pipeline/formula_to_isomer/recall.py`, on the output of `pipeline/run.py`).",
          "- `recall_plain_top20_t1.*`, `recall_plain_top20_t2.*`: the stage's first run, on the plain top 20 of the shortlists above.",
          "- `cut_compare_t1.json`, `cut_compare_t2.json` (`scripts/cut_compare.py`): the two runs at 20, molecule by molecule.",
          "- `scoring_cost_t1.json`, `scoring_cost_t2.json` (`scripts/scoring_cost.py`): what the scorer costs on the formulas with a known structure"
          " against every formula, by mass band, and the check that the two give the same scores.", ""]
    (RESULTS / "README.md").write_text("\n".join(L))
    print(f"wrote {RESULTS / 'README.md'}")


if __name__ == "__main__":
    main()
