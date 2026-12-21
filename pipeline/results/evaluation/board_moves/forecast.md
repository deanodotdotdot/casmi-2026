# Forecasting the public board from the evaluation datasets

Moved verbatim from AGENTS.md on 15 November 2026, so that the rule there stays short and the evidence for it lives
beside [the record of the board moves](board_moves.md). Add new evidence here, after the board scores another pipeline.

**To judge what a change will do on the public board**, read its paired difference on CASMI 2022 transfer's
**annotated answers** among the molecules the ranker never saw that have no reference spectrum left: 172 molecules,
the standard page's row "never seen, no reference spectrum left, annotated answer". Of the eight board moves between
the nine pipelines the board scored, the six that did not bring GLACIER's simulations in each followed about 0.57 of
the gain on that row, within 0.01; but 0.57 was fitted on three of them (the moves of 13 November 2026), and of the
other three only one moved the board by 0.03 or more (version 3 → 4: board +0.076, forecast +0.082). So the factor
is weakly tested. The two moves that brought GLACIER's simulations in (the first ranker trained with them, sim50, and
GLACIER's term) moved the board 0.069 and 0.025 more than that forecast: the row does not forecast such a change
([the record](board_moves.md)). *15 November 2026, after that record:* two
more pipelines were scored, GLACIER's term with the fragment, loss and analogue terms together, on the weights of
both submitted pipelines (0.408) and with the three weights fitted again around GLACIER's term (0.409). The row
forecast 0.427 and 0.420: the board moved 0.26 and 0.35 of the row's gain, not 0.57, and both moves from 0.392 are
under 0.03 ([their record](../../isomer_rank/combined_set.md), which sets the two scores beside the two
pipelines' readings). Board differences under 0.03 are noise
(the archive's rule); three of the eight moves were that small. The other readings have misled:
- **A whole-dataset gain** comes mostly from molecules with a reference spectrum or a trained-on ranker. On 12
  November 2026 such a gain did not show on the board
  ([what that submission taught](../submission_2026-11-12.md)).
- **A gain on PubChem-only answers** is not a forecast on its own: give it beside the row's gain. It went against
  the board once: λ 0.5 and b 70 gained 0.052 on the PubChem-only answers of the same stratum and the board fell
  0.020, a fall inside the board's noise. On the five moves that moved the board by 0.03 or more, those answers
  moved the same way as the board each time (GLACIER's term gained 0.061 on them and the board rose 0.044). More
  than half of CASMI 2022 transfer's never-seen molecules with no reference left have a PubChem-only answer. So the
  whole stratum (373 molecules: the row's 172 and the 201 PubChem-only answers) read the fragment and analogue
  terms of notebook version 9 level with those of version 12, and the board put version 9 0.015 below, also inside
  the noise ([the record](board_moves.md)). The
  hidden test may hold few PubChem-only answers; a lower class share for PubChem-only candidates (`score.Q`, one
  third now) is the experiment this suggests, and it has not been run
  ([what to test next](../../isomer_rank/joint_evidence.md#what-to-test-next-a-lower-class-share-for-pubchem-only-candidates)).
- **Weights chosen on the development folds** scored 0.020 lower on the board than the weights they replaced. Most
  of the molecules behind that choice were GNPS timsTOF stress's. The weights of the fragment and analogue terms (f,
  l and an) are now fitted on the natural-product development datasets only; GNPS timsTOF stress is read as a stress
  set and not fitted on. GLACIER's weight c = 17.767 is not: it was fitted on 1,469 molecules, 1,295 of them GNPS
  timsTOF stress's, and the datasets disagree: c is 18.68 on GNPS timsTOF stress alone and 6.93 on the 159 molecules
  of Public natural products. Enveda natural products gives 8.54, but only 14 of its molecules have the term: too
  few to read alone (`pipeline/results/simulated_feature/fit.json`).
