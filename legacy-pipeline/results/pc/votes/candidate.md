# Candidate decision: pc-votes

- Recorded at (UTC): 2026-11-07T15:57:29Z, before any comparative dev read (only the column build and the
  ranker_max/ranker_min agreement check have run).
- Discovery evidence and diagnosis: the manager's brief (build/lab/task.md, "Your experiment: pc-votes"): the public
  notebook ties us on molecules with several spectra of different adducts and trails by 0.11 on the rest
  (results/public_compare/); the trees see only ranker_max, ranker_min and ranker_wmean of the per-spectrum cosines,
  never whether the spectra agree on a candidate.
- Selected candidate and why it tests the diagnosis: the brief's fixed four columns (vote_top1, vote_top5,
  vote_rank_med, vote_spread) from the per-spectrum raw cosine (no tier prior, as ranker_max/min) between each usable
  query spectrum (predict.merge.molecule_query's) and the candidate's structure embedding (tier A precomputed; tier B
  fingerprint -> structure tower -> float16, as MergeRanker.tier_b), ranks within the table's list (1 + rows with a
  strictly larger cosine; row-order independent). Code: rankers/pc_votes/votes.py. Chosen by the manager.
- Related experiments, their scope, and what is different here: gap/gap2 rounds (documentation, seed bags, routed
  experts, monotone constraints; null), window round (precursor mass; null). None added per-spectrum agreement.
- Base revision, baseline and fitting procedure: f682b18; the quick screen's base arm
  /home/dean/mass-spec/build/quickscreen/base (seed 0, 720 rounds, 8 threads); candidate fitted by
  rankers/quickscreen.py fit with the same rounds, seed and threads, the four columns appended.
- Evaluation population, exclusions and grouped folds: the quick screen's read (GLACIER-clean dev molecules, final
  slice excluded; the blocks themselves are built without final-slice molecules); tier 2 fits, tier 1 reads.
- Fixed candidate settings: seed 0, 720 rounds, 8 XGBoost threads; columns as above, no tuning.
- Evidence wanted and interpretation: the five groups and refs-0 subsets paired with intervals, the expected and
  test-like board deltas beside the random-column control (null_random_r720, the same fixed rounds; null_random is
  quoted too), the columns' gain shares, and the paired difference by number of spectra (1, 2-3, 4+) and on molecules
  with an [M+Na]+ spectrum. A null is "the board deltas inside the control's interval".
- Fallback and its triggering condition: tier-A-only columns if tier-B embeddings could not be produced in 25 minutes.
  Not triggered: all 470,196 keys without a tier-A embedding were embedded in about 2 minutes (0 failures).
- Selected by: manager (fixed in the brief).
