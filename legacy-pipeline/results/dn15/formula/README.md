# DN15 formula/topology reconstruction

Three fixed trials completed on 2,146 DEV molecules under exact and radius t=.7 masks, including 1,010 harder would-be-3 molecules. All are adaptive DEV evidence.

See [decisions](DECISIONS.md), [full readings](readings.json), [summary](summary.csv), and [full nn_lib observations](novelty.csv). The round10 control is reproduced before interpretation; v20 full-fit results are not an out-of-sample baseline.

Arrows show raw answer reach → retained reach after the fixed cap.

| Arm | New exact / radius reach (raw → retained) | Hard new exact / radius reach (raw → retained) | Δ exact / radius MRR | Worst cost Δ |
|---|---:|---:|---:|---:|
| edge_swap | 17 → 9 / 15 → 9 | 1 → 0 / 0 → 0 | +0.000466 / -0.001072 | +0.000233 |
| atom_bond_reconstruction | 1 → 1 / 1 → 1 | 1 → 1 / 1 → 1 | +0.000606 / +0.000419 | +0.000956 |
| formula_beam | 1 → 1 / 1 → 1 | 0 → 0 / 0 → 0 | -0.035974 / -0.021202 | -0.022697 |

F1/F2 use the frozen channel. F3 has no parent provenance and uses the preregistered compatible `frag2_weighted` ranking: an uncalibrated explained-intensity score, not a channel probability. Threshold .02 and slots 2/5/10 remain fixed. Coverage gains and score gains are separate.

All baseline candidates are retained, with 768 separately reserved new metric-key slots. Search is incomplete: F1/F2 restrict visible same-mass seeds and proposals; F3 restricts formula elements, top-3 formulas, primitive vocabulary, beam width/depth/expansions and cannot fuse new rings. Radius uses the historical depth1000 post-filter approximation.

F3 reuses identical parent-free products across visibility masks using only observed mass and spectra. Reports distinguish logical per-view search attempts from executed cache-miss attempts; recorded generation times include actual cache reuse.

Costs use 609 held-out crossfit2 molecules across five overlapping groups; do not add their counts. The frozen final30 encoder has an inherited possible benchmark-alias negative-exposure caveat. Generation is independent of it. Full-panel ranking is descriptive; the separately pinned manager alias-clean subset has paired ranking/cost results in each result JSON. This subset addresses that specific audit, not all possible exposure.

Paired intervals use 4,000 replicates, seed 20261107, and are descriptive and unadjusted for the 15-arm round. No final-slice, CASMI or confirmation-panel metrics were read. No public-board projection is made. The public-board noise floor is .03.
