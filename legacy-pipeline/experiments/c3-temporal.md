# c3-temporal

State: **completed**. The tooling and the frozen panel are kept. The panel is not adopted as is: modify it before using
it as a standing class-3 evaluation.

## Hypothesis

A PubChem time split (CID order as deposition time) gives a class-3 panel whose molecules were absent from PubChem at
the cutoff, with their same-era siblings hidden too. Its analogue neighbourhood should therefore be more test-like than
the exact-identity class-3 condition's, and it should read the class-3 channel differently from the tier-1 proxies.

## Outcome

**The time split works as a mechanism, but the panel it gives is not test-like.**

- **Time proxy.** CID order is monotone in PubChem creation date: 40 sampled CIDs, no inversion. T = 169,489,322
  (2024-01-01). The deposition CID corrects the pool's most-cited CID for the 5 documented candidates that had an
  earlier same-connectivity CID.
- **The panel.** 1,294 molecules (906 dev, 388 confirmation, split by scaffold), frozen. The headline stratum
  (NP-like, not multiplex, not enveda-180) has 1,040.
- **What it is made of.** The post-2024 library cohort is mostly GNPS uploads of synthetic fatty-acyl conjugate series:
  N-acyl amino acids, FAHFA-like esters and N-acyl amines. Their chain homologues were in PubChem or the library before
  T.
  - Dev median `nn_lib` is 0.923 under asof; tier 1's would-be 3 has 0.619 and would-be A 0.645.
  - Perfect-retrieval reach is 58.1 %, against 4.4 % and 40.5 %.
  - Only 49 dev molecules have timsTOF spectra.
- **The class-3 channel** (exposure-affected) reads 0.138 [0.113, 0.164] on the dev headline under asof, with reach
  38.7 %. That is above the tier-1 span (would-be 3 +0.0051, would-be A +0.0943), so by the registered criterion the
  panel disagrees with the proxies.
  - The excess is the fatty-acyl series' (0.207).
  - The ring-containing, non-fatty-acyl headline (327, post hoc) reads 0.076 [0.048, 0.109], reach 17.4 %, inside the
    span.
- **The views.**
  - Asof equals exact: only 164 post-T library molecules lie outside the panel.
  - Loo (the exact-identity condition one molecule at a time) reads +0.09 higher (0.228), so hiding a same-era cohort
    at once is what the split adds.
- **Board consistency.** 4.6 % of dev answers are multiplex structures, an implied tier-C board effect of 0.005. That
  is consistent with the board.
- **Power.** Resolving 0.03 between two channels needs about 2,100 headline molecules; the panel has 1,040.
- **The registered recommendation rule says adopt** (asof, T 2024-01-01). **The recommendation is to modify**: exclude
  the fatty-acyl conjugate families (or require a ring system), and read the modified panel once on the unread
  confirmation part.

## Evidence

- **Branch `lab/c3-temporal`, base `3f3b285`.**
  - `5061a08`: the rule, before the build.
  - `db38c43`: amendments before the build (the CID relation lookup, the loo view) and tests.
  - `7c399f6`: the experiment-2 rule, before any reading.
  - `ebf8f50`: experiment 1's records.
  - `85b037a`: experiment 2's records.
- **Records in `results/evaluation/class3-temporal/`.**
  - `exp1/`: `cid_dates.json`, `rule.json`, `stages.json`, `panel.json` with `panel_manifest.json` (sha256
    `7b027002b8898d521049f05f976b3a8917e233a83457ba82095bc1fa45cc7837`), `novelty.json`, `oracle.json` and
    `describe.json`.
  - `exp2/`: `rule.json`, `read.json`, `posthoc.json` and `per_molecule.csv`.
- **Code.** `benchmark/class3_temporal/`; tests in `tests/test_class3_temporal.py`.
- **`lab finish` receipt** (`experiments/c3-temporal.result.json`): result commit `85b037a8d423f9c18d16635f53540a83f07027ce`,
  and the evidence hashes:
  - `results/evaluation/class3-temporal/exp1/panel_manifest.json` — SHA256 `4082452a55c2bd187e9fa10142b5716a4088a39191dd9736549b4d587be3dc4c`
  - `results/evaluation/class3-temporal/exp1/novelty.json` — SHA256 `e4c320f4bd20c6029273ca930cf62125a5b7c1dda4a19c72216943a5d129f9c0`
  - `results/evaluation/class3-temporal/exp1/oracle.json` — SHA256 `b81dc27ac8802422f0b0cc3dbc04609a21f34b14c979f7d07f28599f9c7811df`
  - `results/evaluation/class3-temporal/exp1/describe.json` — SHA256 `cbbb4dbe0987966d6ff4173b08f7ecaee1aa7b278f14a30673fba54fe44b8e94`
  - `results/evaluation/class3-temporal/exp2/read.json` — SHA256 `622e242473c04947e14ead2232eb504b9492b8a162fa8cd189b4dd259f6e7399`
  - `results/evaluation/class3-temporal/exp2/posthoc.json` — SHA256 `a04bc8aa286bc65e94448218e8cc86650a64d97dde58dcc79f88e069b3ba1cfa`
  - `results/evaluation/class3-temporal/exp1/README.md` — SHA256 `54c90eb4598e233d466793ee0916ed679b52c89f1b9770b71e961340b82ca770`
  - `results/evaluation/class3-temporal/exp2/README.md` — SHA256 `7a61c191f4709b68c5e31ad60aa3c4fa51f7b846f278ac58cd87323d68d756f6`

## Revisit when

- A PubChem creation-date table (CID-Date.gz) or a new library release adds a post-T cohort that is not dominated by
  synthetic conjugate series.
- Or the modified panel (fatty-acyl conjugates excluded, read on the confirmation part) is wanted as a third class-3
  group.
- Or the board reads the class-3 channel. The panel predicts a class-3 gain of 0.08 to 0.14 for it; tier 1 predicts
  +0.005 to +0.094.
