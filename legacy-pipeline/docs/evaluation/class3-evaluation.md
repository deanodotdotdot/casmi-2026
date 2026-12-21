# Class-3 evaluation: what the local readings mean and how to report them

Status as of 6 November 2026, after the manager's review of three parallel evaluation tracks
(`lab/c3-radius`, `lab/c3-temporal` and `lab/c3-absent`, merged into `main`). Policy is [POLICY.md](../../POLICY.md);
this page records the measurement reasoning and each tool's status. Every number cites the track's own record.

## What the three tracks established

- **No public measured set looks like the hidden test's class 3.** The host defines class 3 as absent from both
  PubChem and COCONUT. Every library-derived "novel" set is dominated by deposited homologue and synthesis series whose
  close relatives are in the library:
  - molecules first deposited in PubChem after 2024-01-01: median `nn_lib` 0.92
    ([temporal exp1](../../results/evaluation/class3-temporal/exp1/README.md));
  - molecules absent from PubChem and COCONUT: median 0.73
    ([absent exp1](../../results/evaluation/class3-absent/exp1/README.md));
  - tier-1 dev under the standard class-3 condition, for comparison: 0.62 to 0.65
    ([radius exp1](../../results/evaluation/class3-radius/exp1/README.md)).

  The only timsTOF class-3-like molecules are the GNPS multiplex proxy, which the board ruled out through tier C
  ([tierc](../../experiments/tierc.md)).
- **Class-3 readings of analogue-editing generators are mostly analogue proximity.** The class-3 channel's reading
  on tier-1 dev would-be A is 0.0943 under the exact condition. Hiding every structure at Tanimoto ≥ 0.7 to the answer
  keeps 0.60 [0.53, 0.67] of it, the scaffold variant 0.39, and Tanimoto ≥ 0.5 0.09
  ([radius exp1](../../results/evaluation/class3-radius/exp1/README.md)). The exact radius reproduces the recorded
  read ([read_c3.json](../../results/rankers/class3/read_c3.json)) molecule for molecule.
- **Power.** Resolving a class-3 difference of 0.03 (about 0.01 on the board at a class-3 share of 0.3) at 80 % power
  needs about 400 class-3 molecules. The hidden test's own class 3 (about 40 to 150 molecules) resolves only 0.05 to 0.09
  ([radius exp2](../../results/evaluation/class3-radius/exp2/README.md)). The public board cannot select class-3 methods.
- **Exposure.** Panels drawn from the library outside the benchmark tiers were not held out of the contrastive
  ranker's training: about 97 % of the absent cohort and all but 38 molecules of the temporal panel. The channel reads
  the ranker's score, so its readings there are exposure-affected. The evidence that this inflates them is suggestive:
  the ranker's features add +0.033 on trained molecules against +0.007 on held-out ones, and the difference's interval
  includes 0 ([absent exp2](../../results/evaluation/class3-absent/exp2/README.md)).

## The standing reporting rule

Any class-3 reading is reported under **both** the exact class-3 condition (`benchmark/conditions.py`) and the
radius condition at **t = 0.7** (`benchmark/class3_radius/`). Each reading comes with its evaluated set's `nn_lib`
distribution in the shared bins. A calibrated single number is quoted only as a range over molecule mixes, because
post-stratification on `nn_lib` failed its pre-registered test
([radius exp2](../../results/evaluation/class3-radius/exp2/README.md)). The rule is in
[POLICY.md](../../POLICY.md#scientific-integrity).

```sh
MASS_SPEC_INPUT_ROOT=/path/to/inputs .venv/bin/python -I benchmark/class3_radius/structures.py   # fingerprint tables, once
MASS_SPEC_INPUT_ROOT=/path/to/inputs .venv/bin/python -I benchmark/class3_radius/dump.py         # deep analogue search
MASS_SPEC_INPUT_ROOT=/path/to/inputs .venv/bin/python -I benchmark/class3_radius/read1.py --stage exact
MASS_SPEC_INPUT_ROOT=/path/to/inputs .venv/bin/python -I benchmark/class3_radius/read1.py --stage all
```

The radius tool reads the class-3 channel (`predict/class3/`). A radius condition for pool-based methods would need
per-molecule forbidden keys in the scorers' contract (`Context`). That is a shared-interface change not yet made.

## Status of each tool and panel

| track | merged | status | before wider use |
|---|---|---|---|
| radius (`benchmark/class3_radius/`) | code, tests, evidence | **standing**: the reporting rule above | none |
| absent (`benchmark/class3_absent/`, cohort sha256 `5947e948…`) | code, tests, frozen cohort, evidence | **secondary diagnostic only**, and only its "other sources" stratum (752 molecules, 552 dev; lipid-dominated, no timsTOF). The "gnps ingest only" stratum is not naturally-absent evidence: its provenance cannot be audited. | the judge's `naturally-absent-independent` panel stays unavailable until `benchmark/competition/panels.py` can enroll a frozen library cohort ([absent exp2](../../results/evaluation/class3-absent/exp2/README.md)) |
| temporal (`benchmark/class3_temporal/`, panel sha256 `7b027002…`) | code, tests, frozen panel, evidence | **record only**, not a class-3 evaluation | four changes: (1) check its reader against `read_c3.json` (not done, unlike the other two readers); (2) exclude the fatty-acyl conjugate families or require a ring system; (3) prefer timsTOF spectra; (4) read once on the unread confirmation part (about 140 molecules) |

The confirmation parts of both frozen panels are unread.

## Readings that agree, as a tentative anchor

Natural-product-like, ring-containing molecules that are not homologue series read the channel at about 0.06 to 0.08
across different sets and exposures:

| reading | value | source |
|---|---|---|
| would-be A at r0.7 | 0.056 | radius exp1 |
| absent cohort, held-out (exposure-free) molecules | 0.070 | absent exp2 |
| absent cohort, "other sources" | 0.069 | absent exp2 |
| temporal ring-containing, non-acyl subset (post hoc) | 0.076 | temporal exp2 |

The timsTOF multiplex molecules read about 0.005. The anchor is suggestive, not a selection reading.

## Simulated spectra for the class-3 channel (CPU experiments, 6 November 2026)

Two paired, pre-registered experiments, each read under the reporting rule. Both met their bars, and both effects are
far below the board's resolution. Both are merged as tooling and evidence only; nothing is registered or served.

| experiment | class-3 MRR change, exact | at r0.7 | mechanism | record |
|---|---|---|---|---|
| GLACIER simulated-spectrum features in the channel (GLACIER-clean dev, 1,619) | +0.0009 [-0.0002, +0.0023] | +0.0011 [+0.0001, +0.0022] | slightly better ranking, would-be A only | [class3_simfeat](../../results/rankers/class3_simfeat/README.md) |
| ISDB (CFM-ID 4, LOTUS) as extra analogue references (dev, 2,146) | +0.0023 [+0.0005, +0.0043] | +0.0022 [+0.0009, +0.0037] | 15 more answers reached (235 to 250; 152 to 167), would-be A only | [class3_isdbref](../../results/rankers/class3_isdbref/README.md) |

At a class-3 share of 0.3 these are about +0.0003 and +0.0007 on the board. Their combination was submitted once at
the user's request, without a dev reading (kernel v19): public 0.399 against P's 0.404, inside the floor. Its code is on
main and its variant unregistered ([class3_ab](../../results/rankers/class3_ab/README.md)). Analogue editing is close to its ceiling:
reach, not ranking, limits it, and neither change helps would-be B or the would-be-3 proxy.

## Follow-ups for the manager

1. A shared "synthetic or homologue series" flag (the multiplex ALL partitions plus acyl-conjugate SMARTS) for every
   class-3 panel and tier-C-style check.
2. A depth argument for `AnalogueScorer.find`. `benchmark/class3_radius/dump.py` sets the module constant instead.
3. Hard-coded `ROOT/build` paths in `predict/__init__.py` (checkpoint, ranker cache) and `rankers/class3/table.py`.
4. `tests/test_ranker.py::test_linked_subset_and_visible_library` fails in a worktree without `MASS_SPEC_INPUT_ROOT`.
5. Fixed on 6 November 2026: `lab finish` used to replace an experimenter's `experiments/<name>.md` with its template
   (three times in this work). It now keeps a written memory and appends a completion receipt
   (`labtools/control.py`, `tests/test_lab_queue.py`).
6. The user's decision: whether to add the absent cohort's keys to the representation-training exclusions before the
   next ranker retrain.

[Evaluation index](README.md)
