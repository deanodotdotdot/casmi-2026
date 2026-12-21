# Proposed wording for the integrator's files (branch `exp-combined-2`, 18 November 2026)

Only the integrator edits `pipeline/deploy/SUBMISSIONS.md`, `pipeline/CURRENT.md` and `pipeline/HISTORY.md`
(AGENTS.md). This file proposes their wording for a merge of `exp-combined-2`. Every sentence below stays true whether
the default changes after the scores or not; where a fact is still open (the scores of step C and the class-weights set, the default) the text
says so, and the bracketed parts are to be filled in or dropped by the integrator. The page of the branch is
[combined_2.md](combined_2.md).

## 1. Three rows for `pipeline/deploy/SUBMISSIONS.md`

Append after the row of 17 November 2026 03:03 (the enumerate probe), in the table's format.

| date (UTC) | notebook version | commit | what it is | public score |
|---|---|---|---|---:|
| 2026-11-17 19:53 | 1 of `mass-spec-pipeline-submit-combined` | `f102baf9` (branch `exp-combined`) | **the first set**, `ranker-mean-of-three-glacier-fragments-substructure-npshare-before`: four changes of 17 November in one set ([combined.md](../results/isomer_rank/combined.md)): the ranker's cosine is the mean of three checkpoints (sim67, sim50, final30; b = 30.3994), each class's share of the prior is divided among its candidates by NP-likeness before the shortlist (0.5654 annotated, 2.47 PubChem-only), the analogue term's substructure form, and npflag (log 30 for an annotated candidate in COCONUT or the taxonomy sources), with f, l and an fitted again around them. Run under names of its own (`--variant combined`): code dataset `mass-spec-pipeline-code-combined` version 1, ranker dataset `mass-spec-ranker-combined` version 1 (sim67.pt, sim50.pt, final30.pt, glacier_msg.ckpt, the RDKit wheels); the index, reference and analogue datasets unchanged. Forecast before the submission: 0.413 to 0.418 (the repository's rule; CASMI 2022 transfer's key row +0.0165). The notebook ran in 7,910 s on Kaggle (the three checkpoints' cosines 2,969 s, NP-likeness 1,360 s, GLACIER 3,224 s for 39,213 structures); against the local run every first guess is the same and 378 of 400 molecules have the same 25 guesses. Record: `pipeline/results/isomer_rank/combined_submission.json`. Inside the forecast's range and within the board's noise of 0.03 of the default's 0.409 | **0.418** |
| 2026-11-18 09:42 | 2 of `mass-spec-pipeline-submit-combined` | `83f828c0` (branch `exp-combined`) | **the sibling**, `ranker-mean-of-three-glacier-fragments-substructure-npflag`: the first set without the class-share NP prior (f = 2.1137, l = −0.2268, an = 1.9384, npflag 3.4012); it ships the same files. Code dataset `mass-spec-pipeline-code-combined` version 2; ranker dataset `mass-spec-ranker-combined` version 1, unchanged. Forecast before the submission: 0.415 to 0.423 (the repository's rule; key row +0.0242). The notebook ran in 5,828 s on Kaggle (cosines 2,563 s, GLACIER 2,919 s for 39,276 structures); every first guess equals the local run's, 384 of 400 molecules the same 25 guesses. Submitted by the user after the session's permission system denied the agent's command. Record: `pipeline/results/isomer_rank/sibling_submission.json`. 0.008 under the forecast's range; the default (0.409), the first set (0.418) and this set are within the board's noise of each other | 0.407 |
| 2026-11-18 about 12:17 | 1 of `mass-spec-pipeline-submit-obtainable` | `bcfafee3` (branch `ship-obtainable`) | **the vendor set**, `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable`: the first set plus npobt = log 3 (an annotated candidate that COCONUT holds in two or more collections and a vendor sells gets 3 times the share; f, l and an not refitted), read from a 1 MB table of keys shipped as the new dataset `mass-spec-coconut-obtainable` version 1 ([combined.md](../results/isomer_rank/combined.md), round 5 and "The Kaggle path of the set with npobt"). Code dataset `mass-spec-pipeline-code-obtainable` version 1, ranker dataset `mass-spec-ranker-obtainable` version 1. Forecast before the submission: 0.428 to 0.450 (the repository's rule; key row +0.0716), optimistic because the column was chosen partly on that key row. The notebook ran in 8,778 s on Kaggle (NP-likeness 1,491 s, GLACIER 3,596 s), 400 molecules, no fallback guess; every first guess equals the local dry run's, 380 of 400 the same 25 guesses. Submitted by the manager session on the user's authorisation ("submit both"), id 58508813, 12:15 UTC. Record: `pipeline/results/isomer_rank/obtainable_submission.json`. 0.008 under the forecast's range and 0.002 above the first set, which is the same set without the vendor column: the column's +0.055 on the key row bought about nothing on the board | **0.420** |

## 2. `pipeline/CURRENT.md`

**In "The shipped sets and their public scores"**, three rows after "reuse" (the table's columns: set, public score,
submitted, record):

| set of weights | public score | submitted | record |
|---|---:|---|---|
| `ranker-mean-of-three-glacier-fragments-substructure-npshare-before` (the "first set": three checkpoints, the NP share, the substructure analogues, npflag) | 0.418 | 17 November 2026 | [combined.md](results/isomer_rank/combined.md), [combined_submission.json](results/isomer_rank/combined_submission.json) |
| `ranker-mean-of-three-glacier-fragments-substructure-npflag` (the first set without the NP share) | 0.407 | 18 November 2026 | [combined.md](results/isomer_rank/combined.md), [sibling_submission.json](results/isomer_rank/sibling_submission.json) |
| `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable` (the "vendor set": the first set and npobt) | 0.420 | 18 November 2026 | [combined.md](results/isomer_rank/combined.md), [obtainable_submission.json](results/isomer_rank/obtainable_submission.json) |

**The paragraph under that table**, replacing its first sentence:

> "Refit" and "reuse" are each within 0.03 of `ranker-glacier`'s 0.392, and the three sets of 17 and 18 November
> (0.418, 0.407 and 0.420) are each within 0.03 of "refit"'s 0.409, so the board shows no gain beyond its noise.
> The three moves (+0.009, −0.002, +0.011) follow the sets' PubChem-only rows on CASMI 2022 transfer (+0.058, −0.009,
> +0.052) more closely than their key rows (+0.017, +0.024, +0.072); scores within the noise do not prove it.

**In "What runs by default"**, if the default does not change: no edit but the date. If the user makes another set the
default, the first bullet names it, its date and the user's decision, as the bullet does for "refit" now; nothing else
in this file depends on it.

**A new section after "The shipped sets"**, "Candidate sets not submitted" (true in either case):

> Branch `exp-combined-2` merged the candidate sets of 17 and 18 November 2026, each a new file in
> `isomer_rank/weight_sets/` that runs only when named. The strongest on the external check is
> `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c` (the vendor set with f, l,
> an, npflag, npobt, λ, b and c fitted again on the development folds): CASMI 2022 transfer's key row +0.123 [+0.076,
> +0.171] against the default, its PubChem-only answers +0.000, a forecast by the repository's rule of 0.441 to 0.479;
> it ships what the vendor set ships, and its notebook dry run passed ([annotated_refit.md](results/isomer_rank/annotated_refit.md)).
> The library rule with the entropy similarity (cut 0.61) is a set option, off unless a set names it
> ([library_recall.md](results/isomer_rank/library_recall.md)); step C with it reads the same as step C. The class
> weights are an option, off unless a set names them, that gives PubChem-only candidates their own ranker and GLACIER
> weights and a class margin on top of step C; its two sets read CASMI 2022 transfer's key row +0.093 and +0.056 and its
> PubChem-only answers +0.057 and +0.091 against the default ([class_weights.md](results/isomer_rank/class_weights.md);
> the first set's notebook ran on Kaggle on 18 November [then: its score]). Every candidate's readings and what each ships:
> [combined_2.md](results/isomer_rank/combined_2.md).

**In "The standard page"**, add one sentence (true in either case):

> The merge of `exp-combined-2` (18 November 2026) did not move the default's output: its runs there equal main's row
> for row. The candidate sets' readings are on [combined_2.md](results/isomer_rank/combined_2.md) and the pages it names
> [and, while it is kept, in that branch's reading `results/evaluation/readings/exp-combined-2/`].

**In "Proposed next"**: replace "Nothing is registered." with what the user decides after the scores of step C and the
class-weights set (both notebooks were running on Kaggle at 16:00 on 18 November 2026, not yet submitted).

## 3. A paragraph for `pipeline/HISTORY.md`, under a heading "18 November 2026"

> **The candidate sets of 17 and 18 November 2026 and three submissions** (branch `exp-combined-2`, which merges
> `exp-annotated-refit`, `ship-obtainable`, `exp-library-recall`, `submit-sibling` and `submit-combined`; the page
> [results/isomer_rank/combined_2.md](results/isomer_rank/combined_2.md)). Four changes that gained on their own on 17
> November (the mean of three ranker checkpoints, the class share divided by NP-likeness, the substructure form of the
> analogue term, and npflag) were combined into one set and submitted: 0.418, within the board's noise of the
> default's 0.409, at the top of its forecast (0.413 to 0.418). Its sibling without the NP share scored 0.407
> against a forecast of 0.415 to 0.423. A column for annotated candidates that vendors sell (npobt) was added and its
> table of keys shipped to Kaggle as a new dataset; the vendor set was submitted on 18 November and scored 0.420,
> 0.002 above the first set: the column's +0.055 on CASMI 2022 transfer's key row bought about nothing on the board. Its
> weights were then fitted again on the development folds (step C of `annotated_refit.md`), which raised the weight of
> the literature counts and lowered those of the ranker's and GLACIER's cosines: on CASMI 2022 transfer's key row
> +0.123 against the default, with the PubChem-only answers level and a warning from the stress set's PubChem-only
> answers (on all 2,341 never-seen molecules of folds 0 to 4 of GNPS timsTOF stress it reads the default's level and
> 0.019 under the vendor set); its notebook ran on Kaggle on 18 November [then: submitted as … and scored …, or: not
> submitted]. A library rule with the entropy similarity in
> place of the cosine was added as a set option, off by default: +0.003 on the key row over the vendor set, and −0.003
> [−0.011, +0.001] over step C, so it adds nothing measurable to step C. Five
> experiments of 18 November were closed without a proposal: COCONUT's sources as a graded prior, a pseudo-rare
> development view, one answer per structure in a run, adapters on the ranker's embeddings and the adducts a molecule
> forms (combined_2.md lists them). The default set of weights did not change [or: on …, the user made … the default].
