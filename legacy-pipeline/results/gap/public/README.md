# A public 0.482 notebook run on our own dev molecules (gap-public, 6 November 2026)

Roman Rozen's public notebook ([0.482] CASMI: From Peaks to Structures, `romanrozen/0-482-casmi-from-peaks-to-structures`)
ran privately on Kaggle on the 609 GLACIER-clean would-be A and B dev molecules of the gap round, under our class-2
condition, and its real ranked lists were scored against the champion's. Nothing was submitted to the competition,
nothing was made public, and no code of the notebook ran on our machine. Every number below is in
[run.json](run.json) (the run) or [compare.json](compare.json) and [compare.md](compare.md) (the readings).

## What ran

- **The notebook** as its author's current version (`kaggle kernels pull -m`, sha256 `5bdea66b…`, the same bytes the
  manager pulled), on a Kaggle T4 with internet off, the author's docker image, the same nine public datasets
  (each last updated before the author's last run on 5 November) and the same switches (`V8 = 'BOTH'`, CUSTOM
  0.25/0.75, fragment check on, LOTUS backfill).
- **One missing piece.** The author's run loaded a private spectrum model from a since-deleted notebook
  (`deleted/142141665`, its log says `OURS BUNDLE READY … casmi_spectrum_model_ours_v2`). A copy cannot attach it, so
  the notebook printed `OURS: private model not found …, keeping the public bundle` and its
  `0.5 z(public) + 0.5 z(ours)` neural ensemble became the public model alone. The lineage's own board table credits
  that ensemble with 0.479 → 0.480. These are therefore not exactly the author's lists.
- **Why not Heliosli's notebook,** the brief's fallback: it also needs inputs a copy cannot attach. Its metadata lists
  two dataset sources as blanks, and its two final overlays read `rr3_config.json` (an isomer reranker) and
  `heliosli/casmi26-extlib-v1` (an external-library rank-1 rule; the API answers 403). Without them it reduces to the
  0.468 notebook it extends. Rozen's copy was the closer of the two to a 0.48 method ([run.json](run.json),
  `why_this_notebook`).
- **The patch** ([outer](patch_outer.diff), [embedded pipeline](patch_frozen.diff)): the session cell finds the one
  attached folder holding `replay_manifest.json` (our private dataset), exports it as `CASMI_REPLAY_COMP` and puts it
  first among the competition-folder candidates. The embedded 0.465 pipeline changes in two lines: `locate_data_dir()`
  tries that folder first, and the preflight accepts it besides the two competition mount paths. Its sha256 pin
  changes from `d1e757c2…` to `89e44452…`. The competition was not attached.
- **The inputs** (`rankers/gap_public/build_inputs.py`): the 609 molecules' 1,785 query spectra in `test.parquet`'s
  schema, a matching `sample_submission.csv`, and Kaggle's `train.parquet` without every row whose `inchikey14` or
  scorer key is an answer's. That removed 4,432 of 2,539,608 rows (612 inchikey14 values, 609 scorer keys). All 609
  answers' structures were in train, and both rules removed the same rows. The schema is unchanged.
- **Two runs** (kernels `mass-spec-public-replay-run-smoke` and `mass-spec-public-replay-run`, version 1 each; Kaggle
  refuses a kernel slug equal to one of the owner's dataset slugs, hence `-run`). The smoke run took 23 minutes on 12
  molecules. The full run was pushed at 17:45 UTC and observed complete at 23:36 UTC, with 21,044 s in session; its
  pipeline took 327 minutes.
- **The full method ran on all 609.** The pipeline's receipts say `is_full_run: true`, 609 processed, 0 placeholder
  rows and 0 main errors, and all 46 pipeline cells finished. ICEBERG scored 599 of 599 covered molecules, using
  5,266 s of its 5,400 s budget. GLACIER scored 578 of 578 [M+H]+ molecules, and the N1 proxies 22 of 22.
- **No stage was skipped, timed out or restored.** That covers both neural passes, the tail rescue (at 5.7 h, inside
  its 7.5 h guard), the consensus (V1 rebuilt exactly), the fragment check, the final merge, the mass rank-1 rule
  (27 leader moves) and the isomer reranker (578 lists, no time-outs). The neural scorer's own preprocessing found no
  usable spectrum for 9 molecules, which keep their pipeline order, as in the author's code.

## The readings (MRR@25; theirs against ours, paired difference with 95 % bootstrap interval)

| group | n | theirs | ours | theirs − ours | hit@1 theirs / ours | hit@25 theirs / ours |
|---|---:|---:|---:|---|---|---|
| all | 609 | 0.734 | 0.813 | −0.079 [−0.108, −0.049] | 0.624 / 0.741 | 0.975 / 0.949 |
| would-be A | 379 | 0.772 | 0.847 | −0.075 [−0.111, −0.041] | 0.673 / 0.792 | 0.984 / 0.968 |
| would-be B | 230 | 0.671 | 0.757 | −0.086 [−0.143, −0.034] | 0.543 / 0.656 | 0.961 / 0.917 |
| refs "0" | 129 | 0.504 | 0.626 | −0.121 [−0.197, −0.051] | 0.357 / 0.527 | 0.891 / 0.814 |
| refs other | 480 | 0.795 | 0.863 | −0.068 [−0.099, −0.036] | 0.696 / 0.798 | 0.998 / 0.985 |

"Ours" is the champion's class-2 reading on the same molecules (the ordinary tables: the molecule's own reference
spectra hidden, the answer a library structure). By slice and by tier crossed with refs, see [compare.md](compare.md).
Both are first on 328 molecules; theirs alone on 52, ours alone on 123; neither has the answer within 25 on 13.

## Limits

1. **Their models trained on these molecules' spectra.** The public pipeline's fingerprint, neural and ranker
   models were fitted on Kaggle's `train.parquet`, which holds these 609 molecules' spectra. Stripping the rows
   removes the library lookups, not what the models learned. Their reading is optimistic, and the difference is
   not an estimate of the board gap (0.404 against 0.48 on the public board).
2. **Its bundled libraries were not stripped.** These are its external reference spectra and every other table it
   carries: documentation priors, the natural-product and LOTUS tables, PubChem.
3. **The answers are in its pool by construction.** The static 710,701-structure pool is training structures plus
   COCONUT. That matches our class-2 condition, but it explains part of their hit@25.
4. **Not exactly the author's method.** The private second neural model is missing (above).
5. **One run.** It ran on 609 molecules against the hidden test's roughly 400, and ICEBERG finished close to its
   time budget.

## What the lists are good for

- **Which molecules it gets that we do not.** On the 52 molecules where it is first and the champion is not, the
  champion ranks the answer 2–5 for 35, 6–25 for 11, and beyond 25 or not at all for 6 (`their_rank` and `our_rank` in
  [per_molecule.csv](per_molecule.csv)).
- **What it puts first.** When it misses rank 1 (229 molecules), its first guess has the answer's heavy-atom
  composition in 187, so mostly a same-formula isomer. On the 123 molecules where the champion is first and it is
  not, it ranks the answer 2–5 for 99, and its first guess shares the answer's composition in 101.
- **What the manager could look at next.** The 52 molecules where it is first and we are not, and its first guesses
  (`their_first_smiles`).

## Files

[submission_public.csv](submission_public.csv) and [submission_smoke.csv](submission_smoke.csv) (as downloaded),
[run.json](run.json), [compare.md](compare.md), [compare.json](compare.json), [per_molecule.csv](per_molecule.csv),
the two diffs. The scripts are in `rankers/gap_public/`: `build_inputs.py`, `patch_notebook.py`, `parse_log.py`,
`build_record.py` and `compare.py`.

On Kaggle (all private): datasets `deanodotdotdot/mass-spec-public-replay` and `…-replay-smoke` (4.0 GB each) and
kernels `deanodotdotdot/mass-spec-public-replay-run` and `…-run-smoke`. Deleted locally: the stripped train
(`build/gap_public/inputs/train.parquet`), once the smoke run's receipt confirmed the uploaded file's sha256.
