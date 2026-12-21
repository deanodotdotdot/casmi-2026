# gap2-experts

## Hypothesis

Two sets of trees, fitted on and applied to the lists with and without a library hit above the cutoff, read better than the single base model.

## Outcome

Not supported (6 November 2026; one candidate, tier 2 fitted, the GLACIER-clean dev molecules read, routed minus the
quick screen's base). Routing moves reciprocal rank between groups without a net gain: class1_refs +0.0111
[+0.0023, +0.0203] (n 485), class2_A -0.0139 [-0.0284, -0.0006] (n 379), regrouped_resampled +0.0198
[+0.0055, +0.0355] (n 230), class2_B and regrouped_kept inside the seed noise. Expected board delta at p2B 0.2:
+0.0004 [-0.0049, +0.0059] (seed noise 0.0013); test-like board delta: -0.0067 [-0.0223, +0.0077] (seed noise 0.003).
The "none" expert is worse on the refs-0 would-be A lists it reads (-0.068 [-0.127, -0.020], n 42). The column path
used for the read reproduces the base arm exactly (0 of 1,070,657 rows with another rank). Nothing adopted.

## Evidence

- [results/gap2/experts/README.md](../results/gap2/experts/README.md) with
  [experts.json](../results/gap2/experts/experts.json), [screen.md](../results/gap2/experts/screen.md) and
  [gain_share.json](../results/gap2/experts/gain_share.json).
- Code: `rankers/gap2_experts/experts.py` (`fit`, `scores`, `check`, `read`, `gains`) at base revision `e127f52`.

## Revisit when

Each expert can be fitted on at least twice the lists it had here (hit: 2,069 lists of 524 molecules, 138 of them
class 2; none: 2,108 lists of 561 molecules), for example on tier 2 plus the dev lists, cross-fitted; read the "none"
expert on refs-0 would-be A lists first.

## Completion receipt

Recorded by `lab finish` at commit `5263407733d571db8cb245d6dafbf1f375ff4310` (`experiments/gap2-experts.result.json`).

- `/home/dean/mass-spec-gap2-experts/results/gap2/experts/README.md` — SHA256 `091679ddf83d1c7b72781841fa671989ec70ac9bceb4b09199bf29636957d83a`
- `/home/dean/mass-spec-gap2-experts/results/gap2/experts/experts.json` — SHA256 `d22ef3c07598e568b13fb2487e7412fb6226366089d79eff899790dbb46906c6`
- `/home/dean/mass-spec-gap2-experts/results/gap2/experts/screen.md` — SHA256 `2dc61d2163d8efcf6d825c05927395809222517e494008b41da063a05b68e3de`
- `/home/dean/mass-spec-gap2-experts/results/gap2/experts/gain_share.json` — SHA256 `ed26ddeac341f597983ed16752c14c960de36f9e80f1e098ecd852fbbcdb45f4`
