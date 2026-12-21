# Candidate decision: pc-anatomy (discovery)

- **Recorded at (UTC):** 2026-11-07 15:39. No comparative dev read was run, before or after this decision.
- **Discovery evidence and diagnosis:** [README.md](README.md) and [anatomy.json](anatomy.json).
  - **The 52 (notebook first, P not).** P loses a same-formula contest (40 of 47 leaders).
    - For the answer: our fragment family (0.70 against 0.26) and S4's tier-weighted score (0.66).
    - For P's leader: analogue (0.70 against 0.21), the raw per-spectrum cosines (0.70 to 0.72) and GLACIER (0.57).
    - Documentation splits: the leader is more documented in 15 lists, less in 13, and both are at pop 0 in 19.
  - **The 123 (P first, notebook not).** Against the notebook's wrong guess (98 lists), the families reverse:
    analogue 0.61, GLACIER 0.79, ranker 0.74 and documentation 0.61 favour the answer. Fragments favour the notebook's
    guess, 0.58 against 0.38.
  - **Diagnosis.** The notebook's picks track our fragment evidence, and P's track spectral similarity.
- **Conclusion: no candidate is justified.** The ways this evidence could be used, and why each fails:

  | Way to use the evidence | Why not |
  |---|---|
  | A weighting towards fragment evidence in isomer contests | Head to head, it would win about 33 of 47 lists on the 52 and lose about 57 of 98 on the 123: a trade. Fusion already reads below P alone. |
  | Down-weighting or dropping analogue or GLACIER, the families that sink the 52 | Already ablated ([results/gap/ablate](../../gap/ablate/README.md)). Without analogue, the test-like board delta is −0.024 [−0.042, −0.007] and the refs-0 regrouped lists lose about 0.10. Without GLACIER, the expected board delta is −0.023 [−0.032, −0.014]. |
  | A documentation change | Documentation is not what loses the 52. |
  | A rule protecting S4's first place | P's trees take the answer off S4's first place 28 times in 609 and put it there 127 times. |
  | A column separating the fragment from the similarity evidence | P's trees (depth 4) can already read it from the within-list ranks they hold. The within-formula fragment features of frag3 were studied before ([results/rankers/frag3](../../rankers/frag3/README.md)). |
- **What would change this:** a signal available at serving time that tells the 52 from the 123 before the answer is
  known. On these lists, the visible split between fragment and similarity evidence occurs in both sets. One
  example would be a property of the query, such as the number of peaks: under 25 peaks per spectrum, the notebook
  comes within 0.035.
- **Selected by:** manager (proposed by the anatomy agent): the proposal is "none".
