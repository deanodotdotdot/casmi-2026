# The first test of the ranking stage's evidence model

2026-11-13. Written by [`scripts/evidence_trees_test.py`](scripts/evidence_trees_test.py) from [`evidence_trees_test.json`](evidence_trees_test.json). The rows, the models and the rule are section 9 of [the design note](../../docs/ranking-evidence-model.md), committed before the run.

**The rule's verdict: the trees do not go into the stage; the linear flat score stays.** (a) Curves with context beat the weighted sum on the natural products, the interval above zero: **no** (+0.0001 [-0.0109, +0.0110] (164 up, 179 down)). (b) The larger transfer loss at most half the weighted sum's: **no** (0.0407 against 0.0076).

## The groups

| population | groups | candidate rows | by dataset |
|---|---:|---:|---|
| natural products | 977 | 41,738 | Enveda natural products 166, TIMS Bench plant standards 17, Public natural products 794 |
| GNPS timsTOF stress | 1,898 | 91,739 | GNPS timsTOF stress 1,898 |

## Out of fold

The answer's mean reciprocal rank within its group (the share placed first). Tier 1 alone is the shipped tier-1 score, not fitted on these rows.

| model | natural products | GNPS timsTOF stress | Enveda natural products | TIMS Bench plant standards | Public natural products | GNPS timsTOF stress |
|---|---|---|---|---|---|---|
| tier1 alone | 0.5425 (0.390) | 0.6008 (0.483) | 0.6669 | 0.6912 | 0.5133 | 0.6008 |
| linear | 0.6258 (0.471) | 0.7473 (0.630) | 0.7393 | 0.7451 | 0.5995 | 0.7473 |
| curves | 0.6245 (0.481) | 0.7399 (0.620) | 0.7174 | 0.7373 | 0.6026 | 0.7399 |
| curves with context | 0.6259 (0.482) | 0.7490 (0.631) | 0.7332 | 0.7451 | 0.6009 | 0.7490 |

Paired on the natural products, out of fold:

- curves with context - linear: +0.0001 [-0.0109, +0.0110] (164 up, 179 down)
- curves - linear: -0.0013 [-0.0121, +0.0097] (162 up, 190 down)
- curves with context - curves: +0.0014 [-0.0061, +0.0093] (128 up, 110 down)
- linear - tier1 alone: +0.0833 [+0.0646, +0.1019] (387 up, 170 down)

## Transfer

Each population's model on all its folds, read on the other population; the loss is the other population's out-of-fold reading with its own model minus this one.

| model | natural_products -> gnps_timstof_stress | gnps_timstof_stress -> natural_products | largest loss |
|---|---|---|---:|
| linear | 0.7473 → 0.7397 (loss +0.0076) | 0.6258 → 0.6226 (loss +0.0032) | 0.0076 |
| curves | 0.7399 → 0.6989 (loss +0.0410) | 0.6245 → 0.6186 (loss +0.0059) | 0.0410 |
| curves with context | 0.7490 → 0.7083 (loss +0.0407) | 0.6259 → 0.6176 (loss +0.0083) | 0.0407 |

## Read, not part of the rule

- **Curves with context trained on both populations**, read out of fold on the natural products: 0.6174; against training on the natural products alone -0.0085 [-0.0181, +0.0015] (163 up, 152 down).
- **The analogue curve against the closest analogue match** (tertile cuts [0.7169, 0.8593]): the mean change of E when `ana` rises by 0.5.

| population | linear model | best analogue low | middle | high |
|---|---:|---:|---:|---:|
| natural products | +1.725 | +1.865 | +1.541 | +1.459 |
| GNPS timsTOF stress | +2.800 | +3.123 | +2.359 | +2.097 |

- **Enveda natural products alone** (166 groups), the set closest to the hidden test: out of fold tier1 alone 0.6669, linear 0.7393, curves 0.7174, curves with context 0.7332; curves with context minus linear -0.0061 [-0.0313, +0.0181] (20 up, 19 down). Trained on one dataset and read on Enveda natural products: Public natural products: linear 0.7393, curves 0.7258, curves with context 0.7331; GNPS timsTOF stress: linear 0.7419, curves 0.7213, curves with context 0.7158.

- **What the curves with context use** (share of the total gain): natural products: ana 0.46, cos 0.41, frag 0.05, formula_confidence 0.03, best_fragment_fit 0.02, precursor 0.02; GNPS timsTOF stress: ana 0.42, cos 0.42, frag 0.08, precursor 0.05, spectra 0.01, best_analogue 0.01

Rounds chosen: {'natural_products': {'linear': [None, None, None, None, None], 'curves': [399, 400, 400, 400, 400], 'curves_with_context': [394, 291, 295, 349, 396]}, 'gnps_timstof_stress': {'linear': [None, None, None, None, None], 'curves': [400, 400, 400, 400, 400], 'curves_with_context': [400, 400, 400, 400, 399]}}.
