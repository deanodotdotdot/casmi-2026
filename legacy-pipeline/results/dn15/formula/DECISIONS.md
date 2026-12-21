# DN15 formula/topology — fixed decisions

This file is timestamped at the end by the UTC clock before preparation or any
new comparative DEV read. Candidate selection is delegated by the user's round
brief. Discovery began approximately 15:08 UTC on 7 November 2026; the bounded
inspection, primary-source checks, input audits and synthetic implementation
checks are recorded in [DISCOVERY.md](DISCOVERY.md). No candidate settings will
be changed after comparative reading. These are three independent experiments.

## Shared population, baseline, budgets and integrity

Base revision `1898952418274ae2645b4098279dc83132a6f771`. Reuse all 2,146 DEV
molecules, including 894 would-be A, 242 would-be B and 1,010 harder would-be 3,
in exact class3 and radius t=.7. The 609 crossfit2 cost molecules also get class1
generation. The pinned round10 jobs contain 4,901 molecule-condition jobs in all.
Radius masking remains the documented depth1000 post-filter approximation.

Control: frozen round10 `mass_feasible`, historical model and merge parameters,
20 mass-compatible parents, old edit table, 300 capped candidates. Reproduce all
control counts and official answer reach; before interpreting score differences,
reproduce frozen probabilities, exact/radius MRR (.05079/.03001 rounded) and
crossfit insertion costs. V20 is the champion but its full fit is in-sample here;
pool-only class3 reach is structurally zero under these masks. Never rebless the
pre-existing champion parameter hash mismatch.

Input source: `/home/dean/mass-spec-c3-round10/build/c3_followups/jobs.parquet`,
its class1 deep analogues and `build/radius/analogues_deep.parquet`, as pinned in
`results/c3_followups/panel.json`. `prepare` verifies those hashes, checkpoint,
query embeddings, pool-A structure source and historical parameter/model pins.
It writes separate answer-blind generation and evaluator artifacts. The generator
API sees only observed neutral mass, visible relative structures/ranks/spectral
similarities, and cleaned query peak/adduct tuples. Query IDs/conditions are routing
metadata, never search features. Answer SMILES, formulas, fingerprints, scaffolds,
group labels and cost flags do not cross the generator boundary. Observed neutral
mass is independently checked against the median precursor/adduct mass. No query
peak cleaning is repeated. Existing visible masks remain evaluator-owned.

No new training, negative pools, external model weights or data downloads. F1/F2
use only their visible seeds; F3 uses the fixed, handwritten primitive vocabulary
in `generators.py`. Exclusion-key and alias files are hashed, query twins audited,
and final IDs used only as exclusions. No final-slice, CASMI or confirmation metrics.

Every arm retains every capped control candidate with unchanged provenance. Each
has **768 separately reserved new unique metric-key slots**, giving at most 1,068
total candidates. Invalid metric keys and new keys already present in control
are dropped before this new-only cap. New candidates are ordered by original
visible-parent rank (0 for parent-free construction), fixed BLAKE2b ordering using
seed **20261107**, then canonical SMILES. No answer-informed truncation or search.
Raw and capped answer reach both use the exact competition key AND composition;
heavy-graph equality is only a necessary rejection shortcut. Formula hit diagnosis
is evaluator-only after generation; it never selects a formula for generation.

Each trial gets its own paired molecule-condition evidence, complete population
counts, valid/canonical and unique metric-key volumes, query coverage, parent or
formula availability, baseline answer retention, search/candidate saturation,
time, exact/radius/group deltas, and full nn_lib observations plus distributions.
Intervals: 4,000 paired empirical bootstrap replicates, seed 20261107, 95%,
descriptive and unadjusted for the 15-arm round or earlier adaptive DEV selection.
No coverage gain will be called a score gain or projected to the board.

Resources: three CPU workers selected from existing affinity 3,4,5. Torch inference
retains its numerical pin of four threads within that affinity. No GPU requested.
Bounded synthetic runtime suggests CPU execution is practical; no smaller process
counts, shared build/venv symlinks, serving changes, pushes or submissions.

## F1 — edge_swap

Hypothesis: multi-bond reconnection can recover same-formula structures outside
the prior single-group relocation and ±H2 ring-edit neighbourhoods.

Take the first **12** visible spectral relatives whose exact masses are within
**5 ppm** of observed query mass and whose graphs have at most **64 heavy atoms**.
Their formula is a hypothesis derived from an allowed visible parent, never the
answer. Kekulize a private copy; select two disjoint existing edges of equal bond
order, delete both, and create either cross-pairing when both new edges were absent.
Preserve each atom's degree and accept only connected, sanitizable, non-radical
products with the parent's complete formula and net charge. Ring edges are eligible.

First pass: **2,048** attempted rewires, round-robin across eligible parents. Choose
up to **16** unique intermediates by fixed hash and apply a second coordinated swap,
again round-robin, for another **2,048** attempts. Total at most **4,096** proposals.
The second pass can break/recreate up to four edges overall. Canonical duplicates
and unchanged seeds are removed. This is bounded search, not exhaustive isomer
enumeration; no eligible seed means no new products. The wider new-only cap retains
the control and avoids the known prior cap-competition failure.

Change from prior work: degree-preserving two-edge exchanges and their two-step
composition, including ring reconnection; not one-edge branch movement, terminal
substituent relocation, or local ring opening/closure. Inspired by the general
formula-constrained graph evolution in [FOAM](https://arxiv.org/abs/2602.07709)
([author code](https://github.com/coleygroup/foam)); no reproduction or imported
simulator/checkpoint is claimed.

## F2 — atom_bond_reconstruction

Hypothesis: a jointly different heteroatom placement and unsaturation pattern
requires coordinated reconstruction that a one-site exchange cannot generate.

Use the same visible same-mass parent selection, 5 ppm, 12-parent/64-heavy bounds.
For each proposal, simultaneously exchange two different neutral, nonisotopic
C/N/O/S atom labels AND exchange the orders of two unequal single/double/triple
bonds. Keep all unlabelled heavy edges fixed; the element-labelled graph and two
bond orders change together. Reset explicit H/implicit-valence handling only at
the exchanged sites, sanitize, and enforce unchanged full formula/net charge,
connectivity and no radicals. There is no one-site or bond-only sub-arm.

At most **4,096** proposals overall, round-robin across parents. Each parent traverses
its atom-pair × bond-pair space by a deterministic coprime index permutation;
the full Cartesian product is never materialized. No second-pass beam. These four
coordinated modifications differ from both prior heteroatom exchange and local
double-bond migration. Formula preservation can reject many proposals; that is
part of the measured mechanism. The formula-restricted graph idea is motivated
by [DiffMS](https://arxiv.org/abs/2502.09571) and FOAM; no neural weights are used.

## F3 — formula_beam

Hypothesis: a query-inferred formula can bound graph construction without requiring
a visible seed to contain the answer topology.

Enumerate neutral, closed-shell formula hypotheses from observed mass within
**5 ppm**: C1–40, N0–4, O0–12, S0–1, P0–1, at most one of F/Cl/Br with 0–2 atoms,
total at most **48 heavy atoms**. Infer H by nearest mass remainder; require H>=0
and nonnegative integer DBE. Retain at most **32** by absolute precursor mass error,
then rank them by existing deterministic subformula explained-intensity support
from the cleaned query spectra, mass error and formula text. Keep the top **3**.
With no usable peak support, the same fixed mass-error ordering applies. No isotope
envelope is assumed. Formula uncertainty/element bounds remain real pipeline errors.
Peak-support motivation: [MIST-CF](https://arxiv.org/abs/2307.08240), without its weights.

Construct separately for each formula from the fixed **29** small primitives in
`BLOCKS` (single atoms, short chains/carbonyl/heteroatom groups, and 3–6-membered
rings; no primitive exceeds six heavy atoms). Join at symmetry-distinct H-bearing
sites by a single or double bond. Require heavy-atom residual feasibility and
DBE no larger than the target at each step. Keep connected, sanitizable, nonradical
graphs. Accept only completed graphs with the inferred H count and target mass.
No intact visible parent is an initial state; visible relatives are ignored.

Per formula: beam width **24**, at most **20** joining depths, **384** attempted
joins per depth, **6,000** attempted joins total. Interleave states and blocks;
prefer heavy-atom progress within a depth and use the same fixed hash for ties.
Thus at most **18,000** attempts per query. Initial primitives and all valid
completed products are recorded; new-only cap is applied after metric-key dedup.
The finite primitive grammar, beam and formula list are incomplete. It cannot
create fused-ring systems absent from the primitive vocabulary. This is a CPU
construction test, not a reproduction of DiffMS or a claim of complete formula
isomer enumeration.

## Frozen scoring, compatible alternative and costs

Coverage is read first for every arm. All three are bounded reconstruction/search
experiments, so run fixed ranking and insertion costs even if added reach is null.
Only structurally zero-MRR jobs outside the cost set may omit inference; unchanged
candidate lists reuse the reproduced frozen baseline.

F1/F2 have real parent rank, operation count, multiplicity and provenance. Use the
unchanged historical channel, default prior for unseen operation names, shared
features and within-list recomputation, **threshold .02**, **slots 2/5/10**, no gate.
These are out-of-distribution edits; frozen probabilities are not newly calibrated.

F3 has no real parent. Do not fabricate parent ranks, edit counts or edit priors,
and do not run those candidates through an invalid frozen feature representation.
The preregistered compatible alternative ranks the retained control plus new beam
products by the existing `frag2_weighted` spectral explained-intensity score,
descending with canonical-SMILES ties; missing scores are omitted. **.02** is an
uncalibrated evidence-share cutoff here, not P(answer), while slots remain **2/5/10**.
This explicitly changes ranking for F3 where new candidates exist. Report that
distinction and the resulting class1/class2 insertion cost separately. No calibration
or blend fitting on these DEV readings is allowed.

Costs use the pinned 609-molecule held-out crossfit2 predictions and unchanged
published shift rule. The five cost groups overlap. The manager's pre-read encoder
audit additionally flags 21 DEV IDs with possible historical final30 alias-negative
exposure. Pin `encoder_alias_clean_dev_ids.txt` (2,125 IDs) and report paired ranking
and cost deltas on it as well as full-panel descriptive results. This addresses
that specific provenance risk; it does not establish universal leakage freedom.
Generation does not use that encoder or any learned representation.

## Failures, fallback and completion

No alternate chemistry or tuned candidate is authorized by a null result. Missing
same-mass parents, no inferred formula, no completed beam, invalid valence, cap loss
and no added answer reach are measured outcomes, not fallback triggers. If an
infrastructure/runtime exception interrupts a stage, preserve its log and completed
checkpoints, correct only the plumbing, and retry the identical declared algorithm
and settings in a documented attempt. If provenance verification fails, stop the
dependent read and report the prerequisite; never change/rebless a hash. There is
no alternative pretrained model fallback. F3's compatible ranking above is its
planned scorer, not an outcome-selected fallback.

Completed evidence is immutable. Per-arm result objects, paired tables, audit and
decision files will be linked in lab finish; source/results/learning metadata and
receipt committed locally. Full tests once at completion with the input root set;
only the documented absent MoNA raw archives permit collection-error continuation.

Preregistered UTC: 2026-11-07T15:25:49.234092+00:00
