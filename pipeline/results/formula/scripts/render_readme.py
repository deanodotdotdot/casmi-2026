"""Writes pipeline/results/formula/README.md from the records in that directory (stage_t*.json, recall_t*.json), so that
every count and timing on the page is the file's. The prose and the measurements made with the other scripts here are
in the template below. Run: .venv/bin/python -I pipeline/results/formula/scripts/render_readme.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
S = {t: json.loads((HERE / f"stage_t{t}.json").read_text()) for t in (1, 2)}
R = {t: json.loads((HERE / f"recall_t{t}.json").read_text()) for t in (1, 2)}
SIZE = {1: "466 MB", 2: "4.5 GB"}  # du -sh of formulas/ after the runs recorded here
PLAIN = {1: 2000, 2: 3115}  # found with plain +-10 ppm windows (scripts/precision_tolerance.py, and the stage's first run)


def grp(g, name):
    c = g["by_cause"]
    return f"| {name} | {g['molecules']:,} | **{g['found']:,} ({g['recall'] * 100:.2f} %)** | {c.get('window', 0)} | {c.get('charged', 0)} | {c.get('element set', 0)} | {c.get('bug', 0)} |"


recall_rows = [grp(R[1]["by_slice"]["np"], "tier 1, Enveda NP examples (`np`)"), grp(R[1]["by_slice"]["tb"], "tier 1, TIMS-Bench spike-ins (`tb`)"),
               grp(R[1]["by_slice"]["gnps"], "tier 1, GNPS uploads (`gnps`)"), grp(R[1]["all"], "tier 1, all"), grp(R[2]["all"], "tier 2")]


def band_rows():
    out = []
    for band in R[1]["formulas_per_molecule_by_band"]:
        a, b = R[1]["formulas_per_molecule_by_band"][band], R[2]["formulas_per_molecule_by_band"][band]
        label = band.replace("[", "").replace(")", "").replace(", ", "–")
        out.append(f"| {label} | {a['molecules']:,} / {a['median']:,.0f} / {a['max']:,} | {b['molecules']:,} / {b['median']:,.0f} / {b['max']:,} |")
    return "\n".join(out)


def size_row(t, name):
    c, tm = S[t]["counts"], S[t]["timing_s"]
    f = c["formulas_per_molecule"]
    return (f"| {name} | {c['molecules']:,} | {c['formulas']:,} | {f['median']:,.0f} / {f['p90']:,.0f} / {f['max']:,} | {SIZE[t]}, {c['parts']} parts | "
            f"{tm['total']} s on {tm['processes']} processes | {tm['enumeration_cpu']:,.0f} s |")


top_share = {t: R[t]["formulas_per_molecule_by_band"]["[900, 1160)"]["total"] / R[t]["formulas_total"] * 100 for t in (1, 2)}
commit = S[1]["git_commit"]

text = f"""# The formula stage on the dev sets (9 November 2026)

The acceptance reading of the mass → formula stage ([`pipeline/formula/`](../../formula/README.md); the design and
decisions in [per-query formula enumeration](../../docs/per-query-formula-enumeration.md)): for
every dev molecule with a known answer, is the answer's formula among the formulas the stage enumerates for it? Run on
the remote box from the branch `lab/formula-stage` with the code uncommitted at the time (the records' commit is stamped
`{commit[:7]}-dirty`; the commit that follows holds the code and this page). This page is written by
`scripts/render_readme.py` from the records below, so every count and timing is the file's:

| file | contents |
|---|---|
| `stage_t1.json`, `stage_t2.json` | the stage's run records (`pipeline/formula/stage.py`): configuration, counts, timing |
| `recall_t1.json`, `recall_t2.json` | the readings (`pipeline/formula/recall.py`): recall by set and slice, misses by cause, formulas per molecule by band |
| `recall_t1.csv`, `recall_t2.csv` | one row per molecule: slice, exact mass, spectra, formulas, found, cause, the answer's ppm against the consensus mass |
| `scripts/` | the measurements quoted in the later sections (`window_recall.py`, `size_probe.py`, `anatomy.py`, `elements_cost.py`, `precision_tolerance.py`), written for the remote box's paths |
| [`../formula_rank/`](../formula_rank/README.md) | the scorer of these tables (`pipeline/formula_rank/`): where the answer's formula ranks under it, and the PI, chance-term and prior measurements, with their records and scripts |

**The configuration** (the decisions of 9 November 2026): ±10 ppm around each spectrum's neutral mass from the adduct
label as given, no calibration, each window widened by half of the label's last decimal (the precision read per
molecule as the most decimals any of its spectra shows, since a float keeps no trailing zeros; at most 0.05 Da); the
union of a molecule's windows; the elements C, H, N, O, P, S, F, Cl, Br, I; the physical validity rules
only (at least one carbon, even-electron parity, RDBE ≥ 0); no cap, no prior, no bounds, no spectrum evidence, no pool
lookup. Tier 1 is read without the final slice (`legacy-pipeline/benchmark/frozen/final_slice_t1.txt`, 488 molecules excluded before
the stage ran; their answers were never read).

## Recall

| set | molecules | answer's formula in the table | misses: window | charged | element set | enumerator |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(recall_rows)}

The causes (`recall_t*.json`, `by_cause`; `recall_t*.csv`, `cause`):

- **window**: the answer's mass lies outside every window of the molecule's spectra. Every tier-1 case is in the GNPS
  slice; the two test-like slices have none. Why they occur is measured below.
- **charged**: the answer is drawn as a permanent cation (its formula ends in `+`), which fails even-electron parity;
  six tier-2 molecules, none in tier 1. Their libraries recorded the precursor as the cation's atoms plus a proton
  under the label `[M+H]+` (a proton added to an already charged formula), which no window repairs. A real
  measurement gives the cation itself, and the window then holds the neutral formula with one hydrogen fewer and the
  same heavy atoms, so an isomer stage that matches structures by heavy-atom composition, the competition's own rule,
  keeps them reachable.
- **element set**: the answer carries an element outside the ten: one silicon compound in tier 1; in tier 2
  arsenobetaine, acetarsol, bortezomib and ebselen (two arsenic, one boron, one selenium; three of them synthetic
  drugs).
- **enumerator**: a formula that passes the rules and lies in a window but is absent from the table. None, in either
  tier: the table is complete by construction inside its windows.

Without the precision term (plain ±10 ppm windows; `scripts/precision_tolerance.py` from the answers' masses alone,
and the first run of the stage) tier 1 finds {PLAIN[1]:,} and tier 2 {PLAIN[2]:,}: the term recovers
{R[1]['all']['found'] - PLAIN[1]} and {R[2]['all']['found'] - PLAIN[2]} molecules, all with precursors written to one or two
decimals, and changes nothing on the two test-like slices. The first version read each label's decimals from its own
float, so a four-decimal value ending in zeros was taken for a coarser one and its window widened for nothing; the
previous commit's records (`stage_t1.json` and `stage_t2.json` at 14ef9c9) show that version's tables at 16,009,502
and 219,660,240 rows against the {S[1]['counts']['formulas']:,} and {S[2]['counts']['formulas']:,} here, and one
tier-1 GNPS molecule that it recovered by accident is a miss again.

## Size and cost

| set | molecules | formulas | per molecule: median / p90 / max | `formulas/` | stage wall time | enumeration and columns, CPU |
|---|---:|---:|---|---:|---:|---:|
{size_row(1, "tier 1 (dev)")}
{size_row(2, "tier 2")}

Formulas per molecule by mass band (`recall_t*.json`, `formulas_per_molecule_by_band`; molecules / median / max):

| band (Da) | tier 1 | tier 2 |
|---|---|---|
{band_rows()}

Under the physical rules alone the window count grows about a thousandfold from 300 to 900 Da: the molecules above
900 Da hold {top_share[1]:.0f} % of tier 1's rows and {top_share[2]:.0f} % of tier 2's. The stage writes the table in
parts from the workers (large windows cut into mass slices, small molecules grouped, about a million rows a part), and
the readings take {R[1]['seconds_reading']} s and {R[2]['seconds_reading']} s on the `molecule_id` and `formula_key`
columns. The first version of the stage, which sorted every molecule's rows on eleven keys, built the per-spectrum
distances as matrices and sent every row back to one parent process to write a single file, took 51 s and 181 s on the
same inputs; the enumerator itself was then about a sixth of the cost.

## Why the misses occur (`scripts/anatomy.py`, on the plain ±10 ppm reading's 145 and 47 window misses)

- **Every window miss lies between 10 and 20 ppm**, apart from two tier-2 spectra whose recorded precursor is the
  M+1 isotope peak (2,371 and 3,507 ppm). Nothing lies between 20 and 1,000 ppm because the cleaning drops library rows
  whose precursor is more than 20 ppm from the structure (`clean/convert.py`, 67,297 train rows;
  `results/clean/README.md`), so the dev set's tail is cut there by construction.
- **They are foreign libraries' uploads.** Tier 1: all 145 in the GNPS slice (86 read high, 59 low). Tier 2: RIKEN
  22 of its 339 molecules, GNPS 13 of 492, MoNA 11 of 615, MassBank 1 of 430. The competition's own files carry the
  precursor to four or more decimals (the placeholder test 1,093 of 1,213 rows at four; the enveda-180 library
  1,037,872 of 1,153,785 at four; the NP examples at seven), while 26 of tier 2's 47 misses have two-decimal labels,
  whose rounding alone is 5 mDa, about 15 ppm at 350 Da. That is the precision term's case.
- **No miss is another adduct**: no label of the whole adduct vocabulary puts any missed spectrum within 10 ppm of its
  answer.
- **The MS2 peak list does not repair them.** Of the 145 tier-1 misses, 93 have a peak within 0.05 Da of the labelled
  precursor; re-reading the precursor from it brings 15 within 10 ppm, because the uploads' whole m/z axis is
  shifted, and on the 1,276 found molecules with such a peak it would push 166 outside the window by picking a
  neighbouring peak. Tier 2: 33 of 47 have the peak, 17 are repaired, 203 of 2,857 found molecules would be lost.
- **Wider windows** (from the answers' masses; molecules whose answer is within W ppm of some spectrum): tier 1 at
  5 / 10 / 15 / 20 ppm 1,861 / 2,000 / 2,080 / 2,145 of 2,146 (the test-like slices 185 / 188 / 188 / 188 of 188);
  tier 2 3,042 / 3,115 / 3,143 / 3,160 of 3,172. The window count grows in proportion: at 348 Da 38 / 77 / 117 / 161
  formulas and at 700 Da 3,055 / 6,100 / 9,174 / 12,221. Widening to 20 ppm would double every table for recall only
  on the foreign-library populations, which the hidden test does not contain; ±10 ppm stays.

## Adding elements (`scripts/elements_cost.py`)

Formulas per ±10 ppm window under the physical rules, As and Se capped at two atoms, B and Si at one:

| mass (Da) | ten elements | +Se | +As | +As+Se | +B | +Si | all four |
|---|---:|---:|---:|---:|---:|---:|---:|
| 348.18 | 77 | 77 | 80 | 80 | 157 | 112 | 231 |
| 500.26 | 548 | 577 | 588 | 617 | 1,105 | 858 | 1,931 |
| 700.31 | 6,100 | 6,888 | 7,129 | 7,966 | 12,369 | 10,040 | 26,267 |

As and Se cost 4 to 31 % more formulas, boron doubles the table, silicon adds 45 to 65 %, all four together triple it.
The 188 test-like molecules, the 250 Enveda NP examples and 99.97 % of train's molecules stay inside the ten elements
(`legacy-pipeline/research_notes/Candidate molecule pool generation/empirical_bounds.md`), and the dev cases are the five listed
above, so the ten stay; `--elements` switches the set.

## The key instead of a formula string

On a real 280,552-formula window at 900 Da a Hill string costs 1.96 µs a row in Python and 1.58 µs with numpy's string
functions against 0.03 µs for the packed `uint64` key, and adds 8.4 bytes a row to the parquet against the key's 6.5.
The table carries the key and the ten counts; `pipeline.formula.rules.formula_strings` renders Hill strings for display.

## The enumerator (`scripts/size_probe.py` for the first measurement; the kernels in `pipeline/formula/decompose.py`)

The search-tree kernel, hydrogen solved from the residual mass, ran at about 0.4 µs per emitted formula per pass at
1,100 Da, nearly all of it in carbon-loop steps that never land in the window. The table kernel looks the C, H and O
counts up in a 1.7-million-row table sorted by mass through a milli-Dalton index and tests each outer combination for
emptiness on the index alone: identical formulas on every window checked (`pipeline/tests/test_formula_stage.py`), 8 times
faster at 900 Da (0.158 s against 1.269 s for both passes), and 0.25 s to count the 4.1 million formulas of a ±10 ppm
window at 1,100 Da. A mass slice of a wide window still pays the outer loop in full, which is why the 253 tier-2 parts
cost {S[2]['timing_s']['enumeration_cpu']:,.0f} CPU-seconds for {S[2]['counts']['formulas'] / 1e6:,.0f} million rows in {S[2]['counts']['parts']}
parts; that was left as it is.
"""
(HERE / "README.md").write_text(text)
print("README written", len(text), "chars")
