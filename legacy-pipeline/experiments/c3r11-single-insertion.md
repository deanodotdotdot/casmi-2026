# c3r11-single-insertion: Remove slots 5 and 10 from the combined method

## Hypothesis

One insertion at slot 2 retains useful combined-generator answers while reducing
the cost of displacing correct pool answers. This revisits an older slot idea on
the previously untested combined generator and cross-fit cost regime.

## Outcome

Against its identical three-slot parent, all-DEV MRR falls −0.0020 exact /
−0.0021 radius (23 / 25 molecules lost), with negative upper limits. The harder
proxy loses two / four answers. The arm retains 96.8–98.3% of the parent's cost
across the five cost groups. Do not advance this cap; target the first insertion.

## Evidence

[Parent comparison](../results/c3_round11/insertion_diagnostic.json),
[report](../results/c3_round11/README.md), [paired tables](../results/c3_round11/tables.md),
[both conditions' novelty distributions](../results/c3_round11/novelty.md), and
[fixed decisions](../results/c3_round11/DECISIONS.md). Adaptive DEV only. No board
projection; public differences below 0.03 do not establish superiority.

## Revisit condition

A fixed, cleanly fitted decision about whether the first generated candidate
should be inserted. Later-slot caps alone have little room to recover these costs.
