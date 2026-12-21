# en-bondcut

## Hypothesis

Weighting each fragment by an estimate of the strength of the bonds cut to make it makes the explained-intensity
features separate a candidate from its same-formula rivals better than frag2, and adds to the champion re-ranker.

## Outcome

Stage 1 failed for both pre-registered candidates. A user-directed, exploratory stage 2 on the fitted fallback is
not worth a follow-up either. Nothing is registered.

- **Physical homolytic bond energies** (Luo's CRC Table 3, by bond environment): frag2's columns get worse.
  `fragbde_weighted − frag2_weighted` −0.0215 [−0.0273, −0.0158] on 3,017 tier-2 class-2 molecules (gate: ≥ +0.01 with
  the interval above 0). It is negative in every adduct family, protonated included (−0.0188).
- **The fallback: per-environment effective energies fitted out of fold from spectra** (fitted, not physical):
  +0.0098 [+0.0069, +0.0127]. A real gain, but just under the +0.01 gate.
- **Why, post hoc.** The fitted order puts amide and amine C–N and the C–O cuts at heteroatoms first, which
  physically are among the strongest bonds (charge-directed cleavage, not homolysis).
- **Cost.** About frag2's: 1.44 ms per candidate per process, about 136 s on Kaggle at scope 300.
- **Stage 2** (user-directed, exploratory, pre-registered at `1ff3450`): the fitted fallback's 10 columns on the
  champion's refit procedure (`stage2.json`). Expected board delta at a tier-B share of 0.2: −0.0036 [−0.0085, +0.0009]
  against the champion, −0.0010 [−0.0057, +0.0034] against the same refit without the columns.
  - Against the base, the columns gain on class 1 (+0.0118 [+0.0058, +0.0187]) and lose on the regrouped would-be-B
    lists (−0.0177 kept, −0.0197 resampled).
  - Tier 2 out of fold: −0.0099 [−0.0201, +0.0005] on class 2.
  - The columns take 2.0 % of the trees' gain.
  - The base refit reproduces en-adduct's exactly.

## Evidence

`results/rankers/fragbde/README.md` (the pre-registration at `48c6ff0`, then the readings), `stage1.json`,
`fitted_energies.json`, `stage1_fitted.json`, `energies_compared.json`, `cost_p4.json`, `cost.json`. Stage 2:
`PREREGISTRATION_STAGE2.md` (`1ff3450`), `stage2.json`, `stage2.md`, `basecheck.json`, `stage2_blocks.json`,
`cost_stage2.json`. The code is
`predict/scorers/fragbde.py` (with `fragbde_params.json`), `rankers/fragbde/`, and `tests/test_fragbde.py`.

## Revisit when

- An eligible ion-energetics model (charge-directed cleavage barriers, or proton affinities by site) with full element
  coverage becomes available.
- The fitted cut propensity has now been stacked (stage 2) and does not help the board. Revisit only with a training
  protocol that keeps tier-2 training rows out of sample for fitted tables, if that ever changes for frag2's loss
  columns too.
- Not for a homolytic BDE table or predictor (ALFABET): the physical ordering is the wrong one.

## Completion receipt

Recorded by `lab finish` at commit `48dc74c9887ba7ae1f303fa0df13b89dfe169c4c` (`experiments/en-bondcut.result.json`).

- `/home/dean/mass-spec-en-bondcut/results/rankers/fragbde/README.md` — SHA256 `8a89cb4ca605cfdca365f175ea80b20320de28ac9ddf07bab22616b032a6e967`
- `/home/dean/mass-spec-en-bondcut/results/rankers/fragbde/stage1.json` — SHA256 `8f8bfde0418f15f616764c003c5125a3218108b3a1295024fbc87cc95a4adf6a`
- `/home/dean/mass-spec-en-bondcut/results/rankers/fragbde/stage1_fitted.json` — SHA256 `da53fd815b53252ee85ecc3b3ad208c86b6019a04fea39fd9202dbd2caae6863`
- `/home/dean/mass-spec-en-bondcut/results/rankers/fragbde/fitted_energies.json` — SHA256 `1bcf5435ca5804cab9222b7b9a3ef161342cbbdbaab5567fed4b2401f94453f4`
- `/home/dean/mass-spec-en-bondcut/results/rankers/fragbde/energies_compared.json` — SHA256 `6dc94003c2a6c5e00a8ac9010d848962f3cd662ea1adcf88297e40160c7d13c1`
- `/home/dean/mass-spec-en-bondcut/results/rankers/fragbde/cost_p4.json` — SHA256 `9fd141c58eb24dbd69022cee77ff6ce4e0faa6b13846a8f44f0b3cc7785161e4`
- `/home/dean/mass-spec-en-bondcut/results/rankers/fragbde/cost.json` — SHA256 `515cd04733ed32ce6fee86dda0300b9953ce4889cf35e0efa445daefc9eb7c87`
