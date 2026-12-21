# dn15-learned

## Hypothesis

Structure-only corpus priors can supply missing candidates beyond the local graph edits that added zero harder-DEV reach in novel30. Test three fixed distributions: matched-pair transfer, attachment-context completion, and scaffold-conditioned two-site composition. Fit on 97,742 COCONUT structures after excluding frozen keys/aliases/final identities and every measured-library identity; generate from evaluator-visible parents only.

## Outcome

All three preregistered experiments completed on the full 2,146-molecule DEV panel under exact class3 and radius .7, including 1,010 harder would-be-3 molecules. Every arm retains the frozen round10 mass_feasible candidates and adds up to 1,200 new metric keys. Control generation, probabilities, scores and held-out costs reproduce exactly.

| Arm | Added exact / radius reach | Added hard exact / radius | All-DEV MRR delta exact / radius | Hard MRR delta exact / radius |
|---|---:|---:|---:|---:|
| matched_pairs | 107 / 95 | 29 / 28 | +0.010857 / +0.006198 | +0.003069 / +0.001782 |
| context_completion | 304 / 281 | 129 / 121 | +0.009832 / +0.006617 | +0.003861 / +0.001683 |
| motif_grammar | 14 / 16 | 2 / 2 | -0.002610 / -0.001025 | -0.000594 / -0.000396 |

The first two mechanisms establish a missing-structure coverage gain on this adaptive DEV proxy, but coverage translates poorly through the frozen channel. All five overlapping held-out insertion-cost groups worsen for L1/L2; worst incremental MRR losses are -0.006348/-0.003006. L3 loses class3 score despite preserving baseline candidates; its five cost groups improve relative to control but remain below pool-only score, which does not establish a class3 benefit. No new hard L3 match reaches a scoring slot. No combined arm or retuning was run.

These are adaptive DEV results with descriptive 4,000-bootstrap intervals, unadjusted for the round's 15-arm selection. Frozen ranking inherits possible encoder alias exposure; the fixed 2,125-ID exposure-screened subset is reported separately. Radius references retain the depth-1000 post-filter limitation. No final, CASMI or confirmation metrics were read. This is not a public-score projection; changes below the 0.03 public noise floor do not establish superiority.

All runs used CPUs 6,7,8, default three-worker pools and the frozen torch-four numerical setting; no GPU or external compute job. Shared fitting took 2,766.2 seconds; L1/L2/L3 generation took 1,388.5/10,837.3/3,997.9 seconds. L2 includes a separately recorded 443.3-second scheduling pause. Its raw-budget bookkeeping stopped conservatively below 4,800 distinct SMILES on two rows per class3 condition, each still filling the new-key cap. No raw/attempt limit bound L1 or L3. Pre-read parser/scaffold failures and exact-hash recovery after the historical worktree disappeared are preserved separately; no baseline hash was reblessed.

Validation: 18 targeted mechanism/recovery tests passed. The first full suite had 1,067 passed, 26 skipped, seven failures and two known missing-MoNA collection errors. Six failures came from this run's in-checkout pytest temporary directory and passed a focused diagnostic. The manager then requested a complete retry with ordinary pytest temporary paths: **1,073 passed, 26 skipped, one failure and two collection errors**. Only the documented inherited-OMP=3 fixture issue remains, fixed on the manager branch in `f6413aa`, alongside absent MoNA archives. No source or numerical thread setting changed for either diagnostic; no shared test was edited. Every attempt is preserved and the suite is not called clean.

## Evidence

- [Fixed decisions](../results/dn15/learned/DECISIONS.md), [corpus audit](../results/dn15/learned/training_primary100000.json), [control parity](../results/dn15/learned/mass_feasible_selection_run.json).
- [L1 reading](../results/dn15/learned/matched_pairs_readings.json), [L2 reading](../results/dn15/learned/context_completion_readings.json), [L3 reading](../results/dn15/learned/motif_grammar_readings.json); each links paired counts, scores and bootstrap intervals with A/B/hard novelty distributions. Completion commits: `1dbeacd`, `6d98576`, `b3de0a8`.
- [Final summary](../results/dn15/learned/README.md), [budget audit](../results/dn15/learned/budget_accounting.json), [integrity checks](../results/dn15/learned/verification.json), [immutable source checks](../results/dn15/learned/source_verification.json), [full tests](../results/dn15/learned/full_tests_final.json).

## Revisit when

Revisit when a separately preregistered, leakage-clean ranker can distinguish these generated candidates and protect existing class1/class2 predictions, followed by independent evaluation. Context completion warrants that work for its hard-proxy coverage; this does not establish it as the best scoring arm. Revisit two-site grammar only with a concrete search/training hypothesis beyond this bounded implementation. Any future production integration or shared scorer change belongs to the manager; this lane changes no serving interface and makes no submission.

## Completion receipt

Recorded by `lab finish` at commit `d29ba9b18e0f5a59631ad4bf4005b5d9d10743b0` (`experiments/dn15-learned.result.json`).

- `/home/dean/mass-spec-dn15-learned/results/dn15/learned/matched_pairs_readings.json` — SHA256 `7009f446ebc4586e697e85cb60a625c41cbbf0d70dc447b1e8d00553dcc938a8`
- `/home/dean/mass-spec-dn15-learned/results/dn15/learned/context_completion_readings.json` — SHA256 `eb1df19fbc71d9ee9d7fafa096c4d2e4e55364fc2d129b6fe8a57ceebc182fd0`
- `/home/dean/mass-spec-dn15-learned/results/dn15/learned/motif_grammar_readings.json` — SHA256 `95a969e021047a3cff978f3144768d307b53c45fcffe4428961f00c007ea53a8`
- `/home/dean/mass-spec-dn15-learned/results/dn15/learned/DECISIONS.md` — SHA256 `cb39b3cc8733086d33ad846ade6ca8c71faa2caee7bcc3ac2b8dfcf85d3f44cb`
- `/home/dean/mass-spec-dn15-learned/results/dn15/learned/training_primary100000.json` — SHA256 `a64a3606937479d157e69a4e5b24bb66ba166e57eb014ac6ba369fc1b78bcdf4`
- `/home/dean/mass-spec-dn15-learned/results/dn15/learned/verification.json` — SHA256 `20365c653af6bc0425d6aefb54e3d4ec8821dd241e930f83a6fed5c6082812e5`
- `/home/dean/mass-spec-dn15-learned/results/dn15/learned/source_verification.json` — SHA256 `8595d793d151e5821a3222e96062586dea2caf836c1591789cb32eeebe6b2175`
- `/home/dean/mass-spec-dn15-learned/results/dn15/learned/budget_accounting.json` — SHA256 `ec6526e4a849fe39bea1a2f0e8fd33fd1a269c0b986a9d9b6523b98b979248be`
- `/home/dean/mass-spec-dn15-learned/results/dn15/learned/full_tests_final.json` — SHA256 `dba640fbef059dc4eb394067fde0bc34eca303a74ee2a0bd49111a66a4a2564c`
- `/home/dean/mass-spec-dn15-learned/results/dn15/learned/README.md` — SHA256 `a0a8b8ecb84d8d5e3fe539b5855d75db7a90461f0ed66f1d165509ed38388e1d`
- `/home/dean/mass-spec-dn15-learned/results/dn15/learned/summary.csv` — SHA256 `eb4c2acc9803fce8da6ff752a47f0ca4296e8c7a0493617e46e25a69a1b1d30c`
