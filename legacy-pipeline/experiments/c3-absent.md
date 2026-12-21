# c3-absent

State: **completed** (6 November 2026); an evaluation panel, not a predictor change. Branch `lab/c3-absent`.

## Hypothesis

The cleaned library holds thousands of molecules absent from both PubChem and COCONUT; after removing multiplex and
combinatorial synthesis products and screening-library compounds, the natural-product-like remainder forms an
independent, genuinely class-3 panel whose readings differ from the multiplex proxy.

## Outcome

**Partly confirmed.** A frozen, live-checked absent cohort exists and reads very differently from the proxy, but it is
not a test-like natural-product class 3, and only a small part of it supports a naturally-absent claim.

- **Census.** 15,816 absent library molecules (the manager's count). The FILTERED multiplex partitions match only 1,205;
  most of the gnps ingest's absent molecules are other synthesis and MassQL-propagated chemistry, whose GNPS sub-library
  the library does not record. The rule therefore added C6b (nearest FILTERED multiplex structure Tanimoto < 0.7) and a
  source stratum (`gnps ingest only`, provenance unauditable, against `other sources`).
- **Absence.** Every candidate was looked up in PubChem's live compounds: 3 of 5,079 present (0.06 %); the sample's 4
  single-lookup hits are withdrawn records. The frozen cohort: 5,072 molecules (sha256 `5947e948…`), 3,551 dev and 1,521
  confirmation; 49 dev molecules on timsTOF (all tier-1 proxy molecules), 552 dev in `other sources` (mostly spectraverse
  lipids), none of those on timsTOF.
- **Not structurally novel.** Nearest visible library structure median 0.73 against 0.62 to 0.65 for tier 1's groups;
  90 % of cyclic scaffolds seen; half acyclic. Oracle reach 40.6 %, would-be A's level (the proxy's is 4.4 %).
- **The channel's read** (exposure-affected): MRR 0.1077 [0.0947, 0.1209], reach 28.5 %, against the proxy's 0.0051 and
  1.5 %; `other sources` 0.0687 [0.0525, 0.0897]; neutralised ranker features 0.0752. What separates groups is the
  instrument and the program: every timsTOF group reads like the proxy (cohort 0.0041, multiplex 0.0072), every
  non-timsTOF group like would-be A or higher (library-dense series with visible homologues).
- **Recommendation.** The `other sources` stratum can fill the judge's naturally-absent panel as a non-headline
  diagnostic only; the gnps stratum should not be enrolled as naturally absent. If it is used, exclude the cohort's keys
  from representation training first: the ranker features add +0.033 on trained molecules but +0.007 on the ranker's own
  validation molecules (not resolved with 44).

## Evidence

- Commits: the rule `df94d78`; the exp2 pre-registration `0fbbf95` (before any read); the freeze `ade69ad`; the
  characterisation `22495b9`; the read `e80d4f3`.
- `results/evaluation/class3-absent/exp1/`: `README.md`, `census.json`, `cohort.json` + `cohort.sha256` +
  `cohort_manifest.json`, `pubchem_spotcheck.json`, `pubchem_live_all.json`, `novelty.json`, `characterisation.json`.
- `results/evaluation/class3-absent/exp2/`: `README.md`, `readings.json` (with the pipeline check reproducing
  `read_c3.json` exactly: 15, 11, 0.0051), `exposure.json`.
- Code `benchmark/class3_absent/`, tests `tests/test_class3_absent.py`.

## Revisit when

- Measured timsTOF spectra of natural products absent from PubChem and COCONUT, with auditable provenance, become
  available (the cohort has none outside the proxy), or GNPS sub-library provenance can be attached to the gnps ingest.
- The ranker is retrained with the cohort excluded (then re-read the dev part without the exposure caveat).
- The class-3 channel reaches the board (then compare its board term with this cohort's and the proxy's readings).

## Receipt (`lab finish`, 6 November 2026; `experiments/c3-absent.result.json`)

The hashes below were taken before `lab finish` rewrote this file (the line for this file is the memory above, without this section).

Commit `75f3447ed8839f575617a2ac0b6a3b4813d870e7`.

- `results/evaluation/class3-absent/exp1/README.md` — SHA256 `507ba79f1d7e568f0a09bd20fa2e2bffb69e9898ccdfccef0449db1b252badd2`
- `results/evaluation/class3-absent/exp1/census.json` — SHA256 `ecc0bec33df45547d878d310e3274fbc7c6ef73f817ff2e97c2d2c619fd4f6c6`
- `results/evaluation/class3-absent/exp1/cohort.json` — SHA256 `5947e9489808f99d0a4e743127da045f0531bfaecbd87926131fd1f9638e8cfb`
- `results/evaluation/class3-absent/exp1/cohort.sha256` — SHA256 `cf8048beae85d57f5fab34238253e263bf0ff8a3194025d63701e5e4196b5416`
- `results/evaluation/class3-absent/exp1/cohort_manifest.json` — SHA256 `a53d1a0d9d0e0ccc70a42e13fb606f16b6595b8af51c1d5157d93910abd381d0`
- `results/evaluation/class3-absent/exp1/pubchem_spotcheck.json` — SHA256 `00ef14e57923661594a11a626ee65a676570f5b4f425ddffc1f605573abb1a48`
- `results/evaluation/class3-absent/exp1/pubchem_live_all.json` — SHA256 `b289c5a44a26d88bd20dd1d87ea63f14fcf66019bacbbc3b1aa6ba1ccabe6a09`
- `results/evaluation/class3-absent/exp1/novelty.json` — SHA256 `802bfa1b543c5a3c3bba589501447833797065aa50ebeb52a727b81fd2fa8561`
- `results/evaluation/class3-absent/exp1/characterisation.json` — SHA256 `55e02b79cc278097e0d7054cb359f724464a8384f757000e40f23b4732a88405`
- `results/evaluation/class3-absent/exp2/README.md` — SHA256 `ad1458388f0f7202e68f60a69aaaf197004267dd0efd9cf72273a44f48feb39c`
- `results/evaluation/class3-absent/exp2/readings.json` — SHA256 `eb54ba150392fd14a9a08d4538703a07507e89549a8c7cefe260a6e044f83b65`
- `results/evaluation/class3-absent/exp2/exposure.json` — SHA256 `5a4d0d832cc5d78937a5fee79984af27ad7bc6c36ae810d0b5afef2738dacf95`
- `experiments/c3-absent.md` — SHA256 `bcc86fabac75a00d2b6f52e90454629d888e3c842e22ad28b4baee83d730900d`

