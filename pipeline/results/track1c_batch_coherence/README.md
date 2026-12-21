# Within-batch pathway and taxon coherence prior (Deep Research Idea #25, `exp-w5-batch-coherence`)

**Status: stopped at Phase 0. Not kept.** A profile of a batch's chemistry, built from its confident molecules, would
help far fewer molecules than it could harm, and it is no better than a profile built from other batches. On the
natural-product folds (`np_0_4`, answers' own references hidden), the answer stands below a candidate that it would
beat on the batch profile for 10 to 37 molecules (NPClassifier pathway, superclass or class) or 99 to 113 molecules
(genus). It stands at place 1 while a lower candidate beats it on the profile for 122 to 202 molecules. A profile
drawn from other batches gives nearly the same ceiling: within 10 molecules on `np_0_4`, and within 1.4 molecules on
Enveda natural products. The early-stop rule applies, so no method was built and no judge run was made. 0 compute units, CPU only;
no CASMI file was read; nothing was downloaded.

## 1. The idea and the hypothesis

The research report proposed a prior that adapts to each test batch. It would take the batch's confident molecules
("anchors", chosen without labels), read the NPClassifier pathway, superclass and class and the source organisms of
their predicted first candidates, and raise the candidates of the other molecules that fit this profile. The genus
part would be IDF-weighted, so that taxa found everywhere count less. The term would be bounded, non-negative, zero
on a batch without a clear profile, and it would leave the existing priors as they are. The report forecast +0.003 to
+0.008 on the board. The coordinator's forecast, written before the run: weak coherence on Enveda natural products, a
gain under +0.002 on `np_0_4`, about 15% chance of `KEEP`.

The hypothesis tested here: the development batches' answers fit their batch's leave-one-out anchor profile better
than their competitors do, often enough that a perfect use of the profile could move at least 15 more molecules up
than down on `np_0_4`, at least 10 more than a profile taken from other batches.

## 2. What was measured

`phase0_signal.py` (steps `table`, `audit`, and `context`) wrote `phase0_signal.json`. The rules below were committed
in the script (`775e7db6`) before the audit ran.

- **Molecules and ranking.** The dev04 cube's molecules of folds 0 to 4 (fold `external_check` left out everywhere,
  also as anchors). The ranking is the cube's `wave_d_s4_t1a` preset (the cube holds no preset of the newer
  `wave_d_s4_t1a_v2` stack), captured through a hook that changes nothing. The answer's place matches the frozen
  `wave_d_s4_t1a` baseline exactly in `noref`, `twins` and `nolib`.
- **Batches.** The merged Track 1C rule (`batch_delta_net._dev_batch_ids`): Enveda natural products one batch of 168,
  TIMS Bench plant standards one batch of 17, Public natural products one batch per `source_studies` (23 batches, 1 to
  307 molecules), GNPS timsTOF stress random batches of at most 400 (6 batches).
- **Labels, from what is on the box.** COCONUT 2.0's own columns, joined by the first InChIKey block:
  `np_classifier_pathway` (7 labels), `np_classifier_superclass` (76), `np_classifier_class` (679), and the genus of
  each organism in `organisms` (the first word of the name; 12,204 genera). COCONUT carries these columns, so no
  download was needed. Family could not be computed: no taxonomy lineage is on the box (section 6).
- **Anchors (no label read).** `conf`: library-off confidence `p1 >= 0.70` and margin `>= 1.0`, as the merged batch
  term; the anchor's predicted structure is its library-off first candidate, weighted by `p1`. `conf_or_lib`: in
  `noref` and `twins`, the first candidate that the mode's library promotes (the mode hides the answer's own
  references, or the query's twins), else `conf`. Anchors per batch: Enveda 91 (`conf`), 113 (`conf_or_lib`, `noref`);
  TIMS Bench 8 and 9.
- **The profile of molecule i** is built from the anchors of i's batch other than i (leave-one-out): the weighted share
  of each label among the labelled anchors, or the sum of their unit-length IDF genus vectors. No profile with fewer
  than 5 labelled anchors.
- **The match of a candidate** is the profile's share of its label, or the cosine of its IDF genus vector with the
  profile. **A candidate without a label has no match**: it neither gains nor loses, so the measurement never favours
  a candidate for being in COCONUT.
- **(c) Oracle ceiling**: molecules whose answer is at places 2 to 25 and matches the profile strictly better than the
  place-1 candidate. **Population at risk**: molecules whose answer is at place 1 while some candidate at places 2 to
  25 matches strictly better. **Net** = ceiling minus at risk. These are counts of what a perfect use of the profile
  could do, not gains.
- **(d) Shuffled control**: the same counts with each batch's profile built from as many anchors drawn from other
  batches: of the same dataset for Public natural products and GNPS timsTOF stress; for Enveda natural products and
  TIMS Bench plant standards, which are one batch each, from the other natural-product datasets. Five seeds; the
  tables give the mean.
- **(b) Coherence of the truth**: per batch with at least 10 labelled answers, the answers' entropy over labels (and,
  for genus, the mean pairwise cosine of their IDF genus vectors), against 1,000 random draws of as many labelled
  answers: from the same dataset (`same dataset`; not defined for Enveda and TIMS Bench, which are whole datasets),
  from the natural-product answers outside the batch (`NP pool`), and from the batch's own non-answer candidates at
  places 1 to 25, one per molecule (`decoy`). The p-value is the share of draws at least as concentrated.
- Labels were read only to count. They never chose an anchor or built a profile.

## 3. Results

### (a) Coverage

| Dataset | Molecules | Answers in the cube with a pathway / superclass / class / genus | Other candidates with a pathway / genus | Places 1 to 25 (noref) with a pathway / genus | PubChem-only answers (labelled) |
|---|---:|---|---|---|---|
| Enveda natural products | 168 | 95 % / 89 % / 87 % / 83 % | 21 % / 14 % | 36 % / 25 % | 1 (0 %) |
| TIMS Bench plant standards | 17 | 94 % / 94 % / 88 % / 94 % | 20 % / 13 % | 38 % / 26 % | 0 |
| Public natural products | 844 | 93 % / 89 % / 87 % / 75 % | 28 % / 20 % | 49 % / 35 % | 0 |
| GNPS timsTOF stress | 2,341 | 31 % / 22 % / 20 % / 10 % | 10 % / 6 % | 19 % / 10 % | 500 (0 %) |

**What is missing for PubChem-only candidates:** everything. A candidate outside COCONUT has no NPClassifier label and
no organism on the box. Between 51% and 81% of the candidates at places 1 to 25 are unlabelled. NPClassifier could
label them from SMILES, but its model is not on the box (a download from Zenodo 5068687, a TensorFlow model). Organism
links for PubChem structures would need `taxonomy2cid`, which is also not on the box (section 6), and a PubChem-only
structure has few organism links by definition.

### (b) Coherence of the truth

Enveda natural products and TIMS Bench plant standards (entropy in nats; genus: mean pairwise cosine; p one-sided):

| Batch | Label | Labelled answers | Observed | NP pool mean (p) | Decoy mean (p) |
|---|---|---:|---:|---:|---:|
| Enveda natural products | pathway | 160 | 1.613 | 1.636 (0.29) | 1.593 (0.77) |
| Enveda natural products | superclass | 149 | 3.152 | 3.244 (0.12) | 3.172 (0.32) |
| Enveda natural products | class | 146 | 4.187 | 4.248 (0.20) | 4.245 (0.10) |
| Enveda natural products | genus | 138 | 0.0247 | 0.0141 (0.000) | 0.0049 (0.000) |
| TIMS Bench plant standards | pathway | 16 | 1.043 | 1.477 (0.014) | 1.015 (0.74) |
| TIMS Bench plant standards | superclass | 16 | 2.166 | 2.375 (0.12) | 2.072 (0.77) |
| TIMS Bench plant standards | class | 15 | 2.523 | 2.599 (0.33) | 2.544 (0.52) |
| TIMS Bench plant standards | genus | 16 | 0.0183 | 0.0158 (0.31) | 0.0064 (0.024) |

- **Enveda natural products shows no pathway, superclass or class coherence**: its answers are no more concentrated
  than other natural-product answers, and no more than their own competitors. Its largest pathway, alkaloids, holds
  36% of its labelled answers (shikimates and phenylpropanoids 28%, terpenoids 16%): a mix like that of other
  natural-product sets.
- **Its genus vectors do cohere** (z = 5.5 against the NP pool, 21 against decoys). This meets the rule's reading of
  "coherence above random", but (c) and the fame check below show that this coherence does not separate answers from
  competitors: the answers are well-documented compounds found in many organisms, and such compounds share genera.
- **Public natural products** (9 batches with at least 10 labelled answers): single-study batches are concentrated
  (pathway: 9 of 9 beat random batches of the same dataset at p < 0.05; for example `boku_flavonoids` is 100%
  shikimates and phenylpropanoids), but only 2 of 9 beat their own competitors. Their competitors share their class.
- **GNPS timsTOF stress** (random batches): 0 of 6 beat random batches of the same dataset on pathway, superclass or
  genus, 1 of 6 on class. As expected, a random batch has no chemistry of its own.

### (c) Oracle ceiling and population at risk, with (d) the shuffled control

`noref`, anchor rule `conf` (in brackets: the shuffled control's mean over five seeds):

| Slice | Answer at 1 / at 2 to 25 | Label | Ceiling | At risk | Net | Net, places 2 to 5 only |
|---|---|---|---:|---:|---:|---:|
| `np_0_4` | 596 / 366 | pathway | 11 (5.8) | 127 (142.8) | **-116** (-137.0) | -40 (-43.6) |
| `np_0_4` | 596 / 366 | superclass | 21 (18.8) | 187 (187.6) | **-166** (-168.8) | -55 (-54.2) |
| `np_0_4` | 596 / 366 | class | 32 (22.4) | 184 (157.2) | **-152** (-134.8) | -46 (-39.2) |
| `np_0_4` | 596 / 366 | genus | 99 (96.0) | 200 (203.4) | **-101** (-107.4) | -24 (-30.0) |
| `enveda_0_4` | 124 / 40 | pathway | 0 (0.4) | 22 (21.4) | **-22** (-21.0) | -7 (-6.6) |
| `enveda_0_4` | 124 / 40 | superclass | 2 (1.2) | 31 (33.4) | **-29** (-32.2) | -12 (-11.0) |
| `enveda_0_4` | 124 / 40 | class | 2 (2.2) | 30 (35.8) | **-28** (-33.6) | -7 (-10.6) |
| `enveda_0_4` | 124 / 40 | genus | 17 (17.8) | 35 (38.6) | **-18** (-20.8) | -2 (-2.6) |
| `timsbench` | 14 / 3 | pathway | 0 (0.0) | 0 (1.0) | **0** (-1.0) | 0 (-0.6) |
| `timsbench` | 14 / 3 | superclass | 0 (0.0) | 2 (3.0) | **-2** (-3.0) | 0 (-0.6) |
| `timsbench` | 14 / 3 | class | 0 (0.0) | 2 (1.0) | **-2** (-1.0) | -1 (-0.4) |
| `timsbench` | 14 / 3 | genus | 1 (1.0) | 3 (7.0) | **-2** (-6.0) | -2 (-4.0) |
| GNPS timsTOF stress | 1235 / 680 | pathway | 9 (8.8) | 84 (85.6) | **-75** (-76.8) | -10 (-9.6) |
| GNPS timsTOF stress | 1235 / 680 | superclass | 10 (9.6) | 82 (79.0) | **-72** (-69.4) | -11 (-9.8) |
| GNPS timsTOF stress | 1235 / 680 | class | 5 (8.8) | 54 (61.6) | **-49** (-52.8) | -9 (-9.4) |
| GNPS timsTOF stress | 1235 / 680 | genus | 25 (22.8) | 48 (47.6) | **-23** (-24.8) | -3 (-2.6) |

`noref`, anchor rule `conf_or_lib` (library hits as anchors), `np_0_4`: pathway net -112 (shuffled -140.4), superclass
-156 (-168.0), class -158 (-138.0), genus -89 (-97.4); `enveda_0_4`: -25, -29, -27, -12 (genus ceiling 16 against
16.4 shuffled). In `twins` every net is lower still: `np_0_4` -130 to -210, `enveda_0_4` -26 to -42. The JSON holds
every slice, mode, anchor rule and seed, Public natural products on its own included (`np_0_4` is mostly Public
natural products: pathway ceiling 11 of which 11 on Public natural products, genus 99 of which 81).

**The population at risk counts a molecule when any of up to 24 lower candidates matches better, while the ceiling
compares the answer with one candidate.** That asymmetry is the brief's definition. Read without it, the conclusion
holds: the net within places 2 to 5 is negative for every label and rule on `np_0_4` in `noref` (-12 to -56), and the
ceiling alone exceeds the shuffled control's ceiling by at most 10 molecules on `np_0_4` (class `conf`: 32 against
22.4; pathway: 11 against 5.8; genus: 99 against 96.0) and by at most 1.4 molecules on Enveda natural products (0.8
in `noref`).

### Why the ceiling is small (context, written after the rule was read)

Same-formula competitors share the answer's biosynthetic class. On `np_0_4` (`noref`), of the 366 molecules whose
answer is at places 2 to 25, the place-1 candidate has **the same pathway as the answer in 286**, a different pathway
in 16, and no label in 39 (the answer has none in 25). For class: same 192, different 97, unlabelled 39. On Enveda
natural products: same pathway 31 of 40, different 2, unlabelled 6. A class profile cannot separate a tie. The 39
molecules with an unlabelled place-1 candidate (6 on Enveda natural products) are the most that NPClassifier labels
for PubChem-only candidates could add to the pathway ceiling, and the same labels would add to the population at
risk: 552 of the 596 place-1 answers have an unlabelled candidate below them.

### Fame check

On `np_0_4` (`noref`, `conf`), among the molecules whose answer (places 2 to 25) and place-1 candidate are both
labelled with a genus, the answer has more COCONUT organisms than the place-1 candidate in 58% (198 pairs). Among the
99 genus-ceiling molecules it does in **84%**. On Enveda natural products the 17 genus-ceiling answers have 7 to 2,690
organisms, against 1 to 691 for the candidates they would pass. The genus ceiling is mostly fame: a compound known
from many organisms shares genera with any profile. The shuffled control confirms it: a profile from other batches
gives the same genus ceiling (96.0 against 99).

## 4. Why the experiment stops

The early-stop rule, committed before the run: stop if no anchor rule and label type gives, on `np_0_4` in `noref`, a
net of at least 15 molecules that exceeds the shuffled control's mean net by at least 10; or if Enveda natural
products shows no coherence above random batches. Every net is negative (-89 to -166); none reaches 15. Enveda
natural products passes the coherence test on genus alone, and that coherence is fame (above). The forecast of the
coordinator (weak coherence on Enveda natural products) holds for pathway, superclass and class.

How this differs from the related dead ends and records, and why it fails anyway:

- **`source_prior` (18 November, `pipeline/results/isomer_rank/source_prior.md`)**: a static, graded prior from
  COCONUT's sources; it gained on the timsTOF standards and lost -0.0494 on CASMI 2022 transfer's key row by favouring
  well-documented compounds. This idea was meant to differ by being per batch and IDF-weighted. The shuffled control
  shows that its genus part is the same static documentation signal; the batch adds nothing measurable.
- **`learned_np_prior` (17 November)**: a classifier of "natural product against PubChem-only isomer". This idea gives
  unlabelled candidates no match at all, so it cannot favour annotated candidates; it then finds almost nothing to
  separate among the labelled ones.
- **`refit-collapse-18nov`**: an unconstrained refit that inflated the literature prior. Nothing was fitted here.
- **`aprior-np-ionization-02dec`**: a per-candidate prior from ionization; it failed because the remaining near-misses
  share chemistry with place 1. The same reason appears here at the level of biosynthetic class.
- **`batch-formula-net-02dec`** and the merged Track 1C term: those use spectral links between molecules of a batch.
  This idea uses no spectral link, only the batch's label distribution; Phase 0 shows that distribution does not
  separate answers from same-formula competitors.
- **`batch-ttt-frozen-struct-02dec`**: test-time training on the batch; unrelated mechanism.
- **`public-np-db-scraping-30nov`** (LOTUS, COCONUT): about reach, not order.

Proposed graveyard line (the integrator's file):

```json
{"id":"batch-coherence-prior-02dec","date":"2026-12-02","track":"track1","idea":"Within-batch NPClassifier pathway/superclass/class and IDF-weighted genus coherence prior from label-free anchors (library-off p1 >= 0.70 and margin >= 1.0, or the mode's library hit), leave-one-out, from COCONUT's own labels (Deep Research Idea #25)","verdict":"DEAD","evidence":"Phase 0 on folds 0-4 (dev04 cube, wave_d_s4_t1a, noref): on np_0_4 the oracle ceiling is 10-37 molecules (pathway/superclass/class) and 99-113 (genus) against 122-202 at risk; net -89 to -166 for every label and anchor rule; a profile from other batches' anchors gives the same ceiling within 10 (genus 99 vs 96.0; Enveda within 1.4); Enveda's answers are no more concentrated in pathway/superclass/class than other natural-product answers (p 0.29/0.12/0.20) or their own competitors; 84% of the genus ceiling's answers have more COCONUT organisms than the place-1 candidate (base rate 58%). No method built, no judge run, 0 CU","why_failed":"Same-formula competitors share the answer's biosynthetic class (same pathway as place 1 in 286 of 366 np_0_4 molecules at places 2-25), and the genus signal that does separate them is fame, not the batch","rule":"Do not build a within-batch class or taxon coherence prior from COCONUT labels: on these sets it is a static documentation prior in disguise. Test any batch-profile term against a shuffled-batch control before building it","ref":"pipeline/results/track1c_batch_coherence/README.md"}
```

## 5. What was not tested

- Candidates outside COCONUT have no label here, so this record does not test NPClassifier labels computed for every
  candidate. Section 3 bounds what they could add to the pathway ceiling on `np_0_4` at 39 molecules, while 552
  place-1 answers have an unlabelled candidate below them that such labels could turn into a risk.
- Family-level taxa were not available. Genus is finer, and the genus result is driven by organism counts.
- Phase 0 used the dev batches only. A hidden batch that is one organism's extract could be more coherent than any of
  these; none of the development sets is such a batch, so a gain there cannot be measured locally.

## 6. Where documents disagree with what is on the box

1. **`taxonomy2cid` is not on the box.** `data/README.md` and `data/pubchem_links/SOURCE.md` list
   `taxonomy2cid.tsv.gz`, `taxonomy2info.tsv.gz`, `pathway2cid.tsv.gz` and a README in `data/pubchem_links/`, but the
   main checkout's directory holds only `SOURCE.md`, and a search of the whole filesystem found no copy. So the
   LOTUS/NPASS/FooDB organism rows and the taxonomy lineage (needed for family) are not available. Genus came from
   COCONUT's `organisms` column instead.
2. **No LOTUS or NPClassifier files are on the box** (other than ISDB's LOTUS-derived simulated spectra). The brief
   expected this for later phases.
3. **The brief's nulls are not defined for one-batch datasets.** "Random batches of the same size from the same
   dataset" is the dataset itself for Enveda natural products and TIMS Bench plant standards, and "anchors drawn from
   other batches of the same dataset" does not exist for them. This record used the other natural-product datasets for
   both (section 2).
4. **The current best model is named differently in three places** (as `track1c_batch_formula_net` noted): `AGENTS.md`
   names Wave D + S4 + Track 1A (`0.486`), and `pipeline/CURRENT.md` names Unified Reach v2 on the order stack
   (`0.491`). The cube's baseline here is `wave_d_s4_t1a`.
5. **Enveda's batch is 168 here** (folds 0 to 4) and 171 in the merged Track 1C term, whose batches include the
   `external_check` molecules.

## 7. Files

| File | What it is |
|---|---|
| `phase0_signal.py` | the label table, the audit and the context step |
| `phase0_signal.json` | every count above: coverage, per-batch coherence with its nulls, the ceilings per slice, mode, anchor rule and label, the five shuffled seeds, the fame check, the early-stop decision and the context |
| `summary.json` | the registry record |

Outside git, in this worktree's `build/track1c_batch_coherence/` (`main` needs none of them; `table` and `audit` make
them again in about one minute):

| Path | Bytes | SHA-256 |
|---|---:|---|
| `coconut_labels.parquet` (per COCONUT key: pathway, superclass, class, genera, organism count) | 14,463,522 | `7962e56cd0a91a54840cbdc2165e8c7941d64b64576cf847e0ceed41c5a07621` |
| `phase0_per_molecule.parquet` (per molecule, mode, anchor rule and label: place, profile, ceiling and risk flags) | 222,498 | `447ab40d43cbde1ad9613d7cd83e648e7489831011c4ba94d8acb86c167dc5fb` |

Commands:

```bash
.venv/bin/python -I pipeline/results/track1c_batch_coherence/phase0_signal.py table
nice -n 10 .venv/bin/python -I pipeline/results/track1c_batch_coherence/phase0_signal.py audit
nice -n 10 .venv/bin/python -I pipeline/results/track1c_batch_coherence/phase0_signal.py context
```
