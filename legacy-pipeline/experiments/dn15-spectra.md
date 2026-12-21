# dn15-spectra

## Hypothesis

Observed fragment masses can constrain new topology assembled from fragments of
query-visible reference structures. Three predeclared mechanisms test distinct
constraints: complementary masses, same-spectrum neutral-loss paths, and a
two-attachment core supported by multiple distinct spectra. Each retains the
frozen round10 mass-feasible candidates and adds up to 1,200 new metric keys.
No answer formula, hidden donor, pretrained checkpoint or learned representation
enters generation.

## Outcome

All three predeclared experiments and their triggered frozen-score/held-out-cost
follow-through are complete. Final evidence verification passed. The full suite
ran once: 1,068 passed, 26 skipped, one pre-existing OMP-environment fixture
failure and two missing-MoNA collection errors; targeted tests passed 13/13.
The shared fixture fix is manager commit f6413aa, outside this worker's changes.

S1 adds 23/22 exact/radius capped hits on the 2,146-molecule panel and 2/2 on
the 1,010-molecule hard proxy. Full MRR deltas are +0.001864/+0.001631; hard
deltas are +0.000495 in both masks. Worst incremental insertion cost relative
to mass_feasible is -0.001553 in class2_B.

S2 adds 74/67 capped hits (75/68 raw), including 21/15 hard hits. Full MRR
deltas are +0.000839/+0.000513; hard deltas are +0.000792 in both masks.
These score intervals include zero, and A scores regress. Incremental cost
deltas range from -0.000258 to +0.002895 across overlapping groups. All
pool-relative costs remain negative. Frozen weights do not imply unchanged
baseline probabilities: expanded lists change within-list rank/z/gap and
candidate-count features. Coverage gains convert weakly into score.

S3 adds 22/20 capped hits (22/21 raw), including 2/1 hard hits. The hard
reach-delta intervals are [0,0.0049505]/[0,0.0029703]. One B radius hit is
lost at the output cap. All three arms retain every baseline answer. S3 took
89.47 minutes excluding the recorded 145.33-minute scheduling pause.
Its full MRR deltas are **-0.002144/-0.001864**, with intervals
[-0.004334,-0.000186]/[-0.003961,+0.000093]. Hard deltas are +0.000198/0;
A and B regress under both masks. Incremental cost deltas are positive
(+0.000466 to +0.003572), but every pool-relative cost remains negative.
Smaller insertion penalties under changed list context do not establish a
better de novo channel. Only 195 hard molecules have two usable spectra;
122 have supported cores and 46/48 receive new candidates.

Neutral-loss assembly is the strongest hard-coverage lead within this family,
with weak score conversion and mixed costs. Preserve the evidence without
promoting any arm under the existing frozen ranking rule.

All evidence is adaptive DEV, with descriptive bootstrap intervals unadjusted
for the 15-arm round. The hard proxy includes synthetic conjugates. Radius
retrieval has the historical depth1000 post-filter limitation. Historical
encoder alias exposure qualifies frozen scoring; the predeclared 2,125-ID
screened subset retains every hard molecule. No production promotion or
public-score improvement is claimed.

## Evidence

[Pre-read decisions](../results/dn15/spectra/DECISIONS.md),
[discovery and primary sources](../results/dn15/spectra/DISCOVERY.md),
[input audit](../results/dn15/spectra/inputs.json),
[control parity](../results/dn15/spectra/control/parity.json),
[S1 coverage](../results/dn15/spectra/complement/coverage.json),
[S1 scores](../results/dn15/spectra/complement/scores.json),
[S2 coverage](../results/dn15/spectra/loss_paths/coverage.json),
[S2 scores](../results/dn15/spectra/loss_paths/scores.json),
[S3 coverage](../results/dn15/spectra/consensus_core/coverage.json),
[S3 scores](../results/dn15/spectra/consensus_core/scores.json),
[full report](../results/dn15/spectra/README.md),
[verification](../results/dn15/spectra/verification.json),
[validation](../results/dn15/spectra/validation.json), and
[progress and commits](../results/dn15/spectra/STATUS.md).
Every arm has paired molecule-condition rows and raw/capped reach; scored arms
also have paired score and held-out crossfit2 cost tables. The external round10
worktree's disappearance was handled by path-only recovery of original hash
matches. S3's original process tree was paused and resumed by the manager to
correct my concurrent-pool launch; the pause is recorded without rewriting
original runtimes. No GPU cost, source ingestion, shared-code change, push or
Kaggle submission occurred.
The legacy JSON is the assignment's staged champion recipe; the three research
arms and their executable settings are defined in DECISIONS.md and the owned
rankers/dn15_spectra runner. It does not register a new serving method.

## Revisit when

Revisit under a new preregistration with clean grouped calibration for expanded
lists and independent evidence. Any budget or grammar extension is a new
candidate. A serving trial requires a manager-owned adapter to pass cleaned
spectra/adduct hypotheses through the current generation interfaces, preserve
the independent addition budget and retain truthful multi-piece provenance.
No shared-interface change was made in this assignment.

## Completion receipt

Recorded by `lab finish` at commit `5e50b62a825b6cbff48a73076f6d65a570603653` (`experiments/dn15-spectra.result.json`).

- `/home/dean/mass-spec-dn15-spectra/results/dn15/spectra/DECISIONS.md` — SHA256 `eed86ea45c69cbffe7751521964b19ef2d2f5bdf38e91e52a880925e9b69ae1c`
- `/home/dean/mass-spec-dn15-spectra/results/dn15/spectra/complement/coverage.json` — SHA256 `1bac6c4f5cad911eeefbb21c1f2947246510ac15cb1648733bec3ff533d09905`
- `/home/dean/mass-spec-dn15-spectra/results/dn15/spectra/complement/scores.json` — SHA256 `6e592eb3bd566c4589a7a198f452aa8b7cb49a6bfe2b9c8972b30dccba0aa33f`
- `/home/dean/mass-spec-dn15-spectra/results/dn15/spectra/loss_paths/coverage.json` — SHA256 `6d4ec197a0cfeb101a75f06a0c3ebfbc312287949086113f442c37ccafdd0a6b`
- `/home/dean/mass-spec-dn15-spectra/results/dn15/spectra/loss_paths/scores.json` — SHA256 `5936a0caaacd9705b7f06520c9d1eb449e10b9076ec59cfd7a7b820c4120e271`
- `/home/dean/mass-spec-dn15-spectra/results/dn15/spectra/consensus_core/coverage.json` — SHA256 `66081b25ab52eed618b1108e5c438d037d6428b7cded9d49989cbf88dc2e4377`
- `/home/dean/mass-spec-dn15-spectra/results/dn15/spectra/consensus_core/scores.json` — SHA256 `c31127bae791d1fbaaad8113e6c74677a7427d72095d13afe0b9ffcca1ece52c`
- `/home/dean/mass-spec-dn15-spectra/results/dn15/spectra/README.md` — SHA256 `bb1add05d4c6675b99b42dc226c7ead59af14c9b6f67cd3996e79e971067ba77`
- `/home/dean/mass-spec-dn15-spectra/results/dn15/spectra/verification.json` — SHA256 `62d6788b663995c0701c59f1c94576dc3444b32d9029fceb98adfdf02dc9418e`
- `/home/dean/mass-spec-dn15-spectra/results/dn15/spectra/validation.json` — SHA256 `e3139636a576ba5d0fc8c223255375820df96dfc2ba51d6fbaa99c8de1abce33`
- `/home/dean/mass-spec-dn15-spectra/results/dn15/spectra/candidate_counts.csv` — SHA256 `42669d7416c682e1629a70701e56345e499c1b2a5b9a9025f933eb677042fcb7`
