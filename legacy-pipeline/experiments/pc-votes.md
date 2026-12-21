# pc-votes

## Hypothesis

Per-spectrum agreement columns add to the trees on molecules with several spectra, at no cost on single-spectrum
molecules. The four columns are the share of spectra that rank the candidate first, the share that rank it in their
first five, the median per-spectrum rank, and the rank spread.

## Outcome

Null; drop. In the quick screen against the base arm (720 rounds, seed 0, 8 threads), the trees use the columns
(gain share 0.012, against 0.001 for a random column) but nothing changes:

- expected board delta (p2B 0): −0.0014 [−0.0042, +0.0016];
- test-like board delta: −0.0063 [−0.0201, +0.0061].

The random column, fitted the same way, reads +0.0021 [−0.0007, +0.0052] and +0.0029 [−0.0074, +0.0136]. Every
group lies inside the seed noise floor. No split by spectrum count shows a gain on multi-spectrum molecules:

- 4+ spectra: −0.0028 [−0.0082, +0.0021];
- 2–3 spectra: −0.0001;
- 1 spectrum: −0.0045.

## Evidence

[results/pc/votes/README.md](../results/pc/votes/README.md) and its `record.json`, `screen.md`, `subgroups.md` and
`candidate.md`. Code: `rankers/pc_votes/`. All tier-B embeddings were produced, so the fallback was not used.

## Revisit when

Revisit if the ranker gains a per-spectrum signal that separates same-formula isomers (agreement would then carry
new information), or if the training lists' spectra-per-molecule mix is brought close to the test set's. Tier 2
averages 6.2 spectra per molecule against tier 1's 2.6.

## Completion receipt

Recorded by `lab finish` at commit `8c2cddd3c461641313398a0e0707e1f5170d959d` (`experiments/pc-votes.result.json`).

- `/home/dean/mass-spec-pc-votes/results/pc/votes/README.md` — SHA256 `0162a15072b28c5a18bd39d8e89396926ca6bc5c12ef5acbb5aafa920edf2c4b`
- `/home/dean/mass-spec-pc-votes/results/pc/votes/record.json` — SHA256 `1818157e91155b5c9991f2a1695a2659763fe3532dfafab022679b3b97c6f3df`
- `/home/dean/mass-spec-pc-votes/results/pc/votes/candidate.md` — SHA256 `a32652b2f93821c47e50074d924daab80e8c0ef32d24ebe2cf9e53d162b780ad`
- `/home/dean/mass-spec-pc-votes/results/pc/votes/screen.json` — SHA256 `ee15a3f8f565cceaba9d1bcafdb4f07d0bb9ce1607c93f288b68e7e737bf7e9a`
- `/home/dean/mass-spec-pc-votes/results/pc/votes/subgroups.json` — SHA256 `4634365a8f19f1b43dc43f54a96794e936032b0c2f09aa359e65d2ef1a4e3dac`
- `/home/dean/mass-spec-pc-votes/results/pc/votes/fit.json` — SHA256 `ab6f7fadf04bcda8ffd9aad01fb3ccc566f8acede4b4986c453191676b44027c`
- `/home/dean/mass-spec-pc-votes/experiments/pc-votes.md` — SHA256 `978948f8e7b4830b9a8073992362118ed328946ac6415cec4a8bff257e89d7f8`
