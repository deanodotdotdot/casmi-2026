# High-priority class-3 follow-ups

Recorded 7 November 2026 before comparative readings. User requested persistence
of the advance-first experiment and follow-ups on the high-priority candidates.
The previous round is `results/rounds/c3-round10.md`; base revision 1053220.

Three fixed candidates, evaluated independently against the unchanged class-3
channel: mass_feasible, conjugate_exchange, conjugate_core. Their settings and
chemical definitions remain those of the ten-experiment screen. No combination,
training, threshold sweep or fallback variant is planned. Implementation errors
alone trigger a correction with preserved evidence and a rerun.

Class 3: all 2,146 DEV molecules, exact and radius 0.7, with nn_lib distributions.
Separate the original 600 screened molecules from the other 1,546 in the report.
This is expanded development evidence, not an independent confirmation panel.
Use the existing depth-1000 class-3 search and radius post-filter approximation.
All answer keys and aliases stay hidden. No final-slice or CASMI reading.

Ranking: frozen channel_c3.json and its edit priors, existing ranker checkpoint
and query embeddings, threshold 0.02, slots 2/5/10, no library gate; torch threads
4. Baseline/conjugate features use the first 100 visible analogues. Mass-feasible
features additionally use generating relatives beyond rank 100 with their real
rank and spectral evidence, matching the previous follow-up.

Costs: use all 609 GLACIER-clean A/B DEV molecules in gap-crossfit2's held-out
fold predictions (the v20 champion's fitting recipe without each scoring fold).
Report class1_refs, class2_A, class2_B and the two regrouped conditions. Class 1
uses a new deep search under its own visible-library/twin mask. Class 2 uses
the class-3 library mask but leaves pool answers/aliases visible. Select generated
structures with the shared metric-key deduplication and pool-row exclusion;
shift the cross-fitted answer position by the actual number inserted. No answer
can be newly rescued by this channel when it is a visible pool row. Report costs
relative to the pool-only recipe and incremental costs relative to the old channel.
Do not use the in-sample v20 fitted model for the development cost comparison.

Persistence: add opt-in mass-compatible relative selection and depth-1000 search
to the shared serving path, preserving default behavior. Register a named
development variant extending v20, plus a fixed recipe and evidence pointers.
Check default and candidate serving on the 40-molecule placeholder subset, and
check shared candidate/features against the prior table path. Keep the champion
unchanged. The user authorized persistence, not a Kaggle submission.

For the serving check, pin 32 processes (all available cores), torch threads 4
and GLACIER workers 8x4, with a separate empty simulation cache for each run.
Compare the base variant before/after byte-for-byte. New variant must produce
valid lists. Before pushing the persisted branch, run the required test suite
(POLICY.md's missing-MoNA collection exception applies on this machine).

Input clarification before scoring: the five cross-fit files also contain five
class-1-only IDs without class-2 A/B predictions. Keep the planned 609-ID universe
defined by class2_A plus class2_B; its class1_refs subset has 480 molecules.
The initial unfiltered input table is preserved in the private build logs.
