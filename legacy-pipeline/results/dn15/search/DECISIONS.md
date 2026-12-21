# DN15 search: three fixed experiments

Selected 2026-11-07 at 15:23 UTC, before preparation or any new comparative DEV
read. Owner `dn15-search-agent`, branch `lab/dn15-search`, base
`1898952418274ae2645b4098279dc83132a6f771`. The initial discovery occupied about
15 minutes and included synthetic implementation feasibility; control/provenance
validation completes the approximately 20-minute discovery boundary. Selection
is delegated by the user's five-worker research request. No additional agents.

## Discovery and novelty

Read POLICY, independent-agent/round guides, novel30 and round11 reflections,
round10 positional-isomer/diverse-relative notes, the baseline generator and
ranking contracts, other_data, and both the scout's preliminary and final report.
The 30 local edit families had zero additional hard-proxy reach. Round10's local
positional and donor-diversity arms could lose answers at the 300-candidate cap.
Here the transition grammar is generic molecular graph rewiring used repeatedly
by three different stochastic optimizers; no new row is added to an edit table.
The original mass-feasible channel's candidates and provenance remain intact.

Primary sources verified directly on 7 November 2026:

- [MS-GPT paper v2](https://arxiv.org/abs/2607.23607v2) and
  [authors' current code](https://github.com/VIKI623/MS-GPT): motivates multiple
  fingerprint targets with varied active-bit density. This is a CPU graph-search
  adaptation, not their language model, trained calibration or known-formula task.
- [FOAM paper](https://arxiv.org/abs/2602.07709) and
  [authors' MIT code](https://github.com/coleygroup/foam): motivates iterative
  formula-constrained population search. No NIST demo, oracle seed-similarity
  cutoff, source dataset, simulator or pretrained weights are used.
- [Jensen's graph genetic algorithm](https://pubs.rsc.org/en/content/articlelanding/2019/sc/c8sc05372c):
  graph crossover/mutation is a direct algorithmic precedent, not evidence of
  spectrum identification performance.
- [FRIGID current code](https://github.com/coleygroup/FRIGID): motivates selective
  repair. Its corrected encoder release and known-formula results do not clear
  local checkpoints. Our third trial uses fingerprint disagreement and particles,
  not an atom-level spectral simulator or a reproduction of diffusion remasking.

## Common fixed inputs and budgets

Use all 2,146 DEV molecules (894 would-be A, 242 B, 1,010 harder would-be 3), under
exact class3 and radius t=.7. Reuse round10 jobs and depth1000 analogue tables with
their manifest hashes; jobs' answer/group/original-panel/cost fields are exported
to an evaluator-only file. Generator workers receive only opaque ID, condition,
measured neutral mass and the evaluator-filtered visible references with spectral
similarities. No true query formula/fingerprint/scaffold or answer-dependent seed
selection. The radius method remains depth1000 post-filtering, not a new exhaustive
search. Query twins and class3 aliases must satisfy the inherited visibility audit.

No training, negative pools, external data or new model weights. The posterior is
a **proxy**, computed from the first 32 visible spectral references' RDKit Morgan
radius2/2048-bit fingerprints, weighted by max(cosine,0)^3 + .001, clipped to
[.001,.999]. Target bit density is the median active-bit count of those references.
It is not a calibrated spectrum-to-fingerprint predictor.

Seed pool: first 16 query-mass-compatible visible reference structures (5 ppm),
then mass-feasible baseline candidates dealt round-robin across donor rank/key,
SMILES order within donor. Deduplicate SMILES; retain first 64. Each seed's formula
is a hypothesis induced by visible structures and measured mass, never an answer
formula. No independent formula enumeration. A query with no valid seed returns
an empty extension and is counted, not removed. This seed limitation is a core
interpretation boundary, especially for the harder proxy.

Every nonempty job has **4,096 proposal attempts**, including rejected proposals;
no early stop based on objective, labels, coverage or wall time. A mutation chooses
uniformly among edge relocation, equal-bond-order two-edge switching, atom-label
exchange, and single/double-bond-order exchange. Kekulization permits aromatic
scaffold changes; sanitize, require one component, no radicals, same seed formula
and charge, and 5 ppm mass. Save all unique valid proposals, including declined
optimizer moves. These repeated generic operations can traverse multiple graph
steps and are not a new one-step transformation family.

Archive ordering is descending soft fingerprint Tanimoto to the common posterior,
ties canonical SMILES. Deduplicate by competition metric key AND heavy composition;
drop invalid keys. Preserve the entire <=300 baseline list and append up to **600
new metric-unique candidates** independently of its saturation: maximum 900.
Raw reach means baseline plus the valid generated archive before the extra cap;
capped reach means the retained union. Neither is a score claim.

RNG: NumPy default_rng seeded by little-endian first 8 bytes of
SHA256(`20261107|dn15-search|<opaque molecule ID>|<arm>`). Exact and radius share
that arm seed but have different permitted references. No random Python hash.
CPU affinity 12–14, process count from affinity (3); no smaller worker/thread count.
No Modal job or GPU cost. Anticipated CPU wall time: tens of minutes to several
hours, depending on graph size and tautomer canonicalization; actual time recorded.

## Q1 — posterior_annealing

Eight independent target fingerprints: density multipliers [.6,.8,1.0,1.2] repeated
twice, weighted sampling without replacement from the proxy probabilities. Each
chain starts from a seeded uniform draw of the 64 allowed seeds and makes 512
proposals. Optimize Tanimoto to its sampled target with Metropolis acceptance and
geometric temperature .08 to .01. The archive is shared across all targets.
Hypothesis: uncertainty across possible fingerprints and multi-step trajectories
can reach structures lost by a single analogue or hard fingerprint target.

## Q2 — population_crossover

Population up to32, 64 generations x64 proposals. Two-parent tournament selection
on mean Bernoulli log-likelihood over the union of candidate/analogue active bits.
Alternate crossover and mutation attempts (2,048 each). Crossover exchanges
single-bond-cut connected halves with equal formula, preserves attachment atoms,
and requires a new valid same-formula product. Parents are current evolved states,
not a static exhaustive donor-fragment enumeration. Survival sorts by likelihood,
reserving at most four positions per Murcko scaffold before filling spare slots;
one original seed is considered each generation. Per-generation fragment caches
are cleared. Hypothesis: mating independently explored structures and retaining
different scaffolds escapes a one-parent basin.

## Q3 — disagreement_particles

32 particles, 32 epochs, four mutations each (4,096 attempts). At each epoch reset
eight particles to random allowed seeds. Weight chosen edges/atom sites by their
Morgan environments' disagreement (1-proxy probability), with .1 atom smoothing.
Accept valid repair proposals for propagation. Systematically resample particles
using exp((soft-Tanimoto + .15 mean fingerprint diversity - maximum)/.08).
Hypothesis: repeatedly redirecting computation to unsupported environments and
resampling diverse trajectories finds candidates missed by whole-graph objectives.
This changes the scout's simulator-guided suggestion because no simulator or
encoder has passed local leakage checks; it is labelled fingerprint-directed repair.

## Frozen ranking and insertion costs

All three are search experiments, so run ranking and cost follow-through even if
coverage is null. Reproduce control candidate counts/reach on all4,901 jobs, and
control score/selection/cost arithmetic from pinned probabilities before interpreting
differences. The stronger mass_feasible control has exact/radius all-DEV MRR
.05079/.03001; v20 is in-sample on these rows and pool-only class3 reach is zero.
Costs use the saved 609-molecule crossfit2 predictions; five cost groups overlap.

The old final30 encoder is not cleared: hygiene/README.md lines287–298 documents
possible benchmark-alias negatives. Therefore make **zero new encoder calls**.
Also evolutionary paths have no meaningful edit-product specificity or trained
edit prior. The preregistered compatible scoring extension uses the existing C3
frozen trees' explicit missing-value routing. Score new candidates as a separate
subchannel using only defined analogue fingerprint, deterministic frag2 (excluding
learned loss columns), candidate-count, top-similarity and spectrum-count features.
Leave all provenance/edit, ranker embedding, NP/SA and tan_rel columns NaN. Do not
invent edit counts, confidence or calibrated probabilities.

Merge these probabilities with unchanged historical baseline probabilities. If a
newly reached query was unscored historically, score its legacy candidate subchannel
with the same missing-encoder path, plus its genuinely known edit prior; record
this fallback separately. List-relative features refer to the separately scored
subchannel. Use unchanged final threshold .02, slots2/5/10, metric-key dedup and
pool hiding. Pin torch numerics four even though no new torch model is invoked.
Score all reachable jobs and all cost jobs; prove zero RR structurally on unreachable
non-cost jobs. This is frozen-tree **missing-feature scoring**, not fully featured
original-channel reproduction on evolutionary candidates. Its calibration/distribution
shift limits any claim. Historical control probabilities still inherit their encoder
exposure; report the manager's pre-read conservative 2,125-ID alias-clean subset as
well as full DEV. It is only an alias-negative screen, not a universal provenance claim.

## Failures, reporting and stop rule

No performance-driven fallback, parameter tuning, combining arms or extra candidate
read. Empty seeds are counted nulls. Restart interrupted jobs only with unchanged
source/input pins and keep completed checkpoints. If an arm exceeds eight wall
hours before coverage evaluation, preserve the unfinished attempt separately and
run its executable 1,024-proposal fallback on the full panel under a separate name;
all other settings stay fixed. A runtime/provenance failure is preserved before
fixing infrastructure; no hash is reblessed. A baseline-parity failure stops
interpretation until reconciled against the historical source.

One arm per comparative read. Before each generation check the manager update file.
Keep per-molecule raw/capped reach, baseline retention, valid counts, query coverage,
proposal acceptance/depth/crossover/particle diagnostics, extra-budget saturation,
runtime, exact/radius scores and crossfit costs. Report each A/B/3 set's full nn_lib
distribution (row-level CSV plus bins/quantiles) and the depth1000 limitation.
Bootstrap paired means: 4,000 empirical multinomial replicates, seed20261107, 95%
percentile intervals, descriptive and unadjusted for the15-arm round. No final-slice
metrics, CASMI, confirmation read, Kaggle action or board projection. The public
board's .03 noise floor still applies; these are adaptive DEV experiments.

Synthetic tests validate multi-step mechanism, actual crossover, deterministic
ordering, answer-blind schemas, posterior dependence, mass/formula constraints,
metric identity and missing-feature semantics. Finish with full tests (known absent
MoNA collection errors separately), committed source/evidence, and lab finish.
