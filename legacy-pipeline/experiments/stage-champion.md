# Champion stage adapter

Hypothesis: explicit stage inputs and reusable artifacts can reproduce the current champion's development ordering
and evaluation while a separate legacy training adapter preserves grouped round selection and augmentation.

Outcome: confirmed. The real staged recipe matches all five authoritative dev groups, slices and paired per-molecule
values. All 1,070,657 candidate ranks checked are identical. Recomputed values from all four real scorers match across
all three variants. A 20-molecule tier-2 wiring test matches original legacy OOF margins, round choices and refit.
Candidate overrides keep a separately pinned baseline. The unchanged champion self-comparison completes and correctly
fails the positive-improvement promotion gate. No champion/suite/model bytes changed; no final-slice evaluation occurred.

Evidence: implementation commits `dbd030e`, `bfa52e0`, `37aa6c6`, `d389ee8`; concise results and exact artifact hashes in
[results/stages/champion](../results/stages/champion/README.md). A full 800-round refit was unnecessary and not run;
historical fitted-feature trust limitations remain explicit. The full training graph plans without blocked inputs.

Revisit if the champion, candidate/scorer contracts, serving configuration or evaluation suite changes.
