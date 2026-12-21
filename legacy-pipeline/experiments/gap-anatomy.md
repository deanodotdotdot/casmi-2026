# gap-anatomy

## Hypothesis

On dev molecules without other public reference spectra the champion loses most of its reciprocal rank to identifiable causes (first-stage recall for tier-B answers, same-formula isomers, missing documentation evidence).

## Outcome

Supported for the first two causes; the third cannot be decided from the tables. A diagnosis only (nothing fitted),
on the GLACIER-clean dev set, class-2 condition, refs 0; the champion's recorded ranks were reproduced exactly first.

- Would-be B, refs 0 (n 78, MRR 0.404 [0.312, 0.497] with counts kept): 0.321 [0.218, 0.423] is lost because the
  answer is not among the 300 candidates. 17 of those 25 answers are outside the mass window (0.218), 8 are in the
  window but beyond S4's first 300. Same-formula isomers above the answer put 0.237 [0.165, 0.312] at stake.
- Would-be A, refs 0 (n 51, MRR 0.642 [0.529, 0.756]): same-formula isomers 0.204 [0.119, 0.298]; answers outside
  the mass window 0.098 [0.020, 0.196].
- The leader is a same-formula isomer in 16 of 18 and 28 of 30 beaten lists. The ranker, GLACIER and the analogue score prefer it in
  60 to 83% of them; our documentation counts are split (A) or equal, mostly both zero (B).
- `answer_in_window` is False for 29 of the 129 refs-0 molecules against 8 of 480 with refs ≥ 1.

## Evidence

- [results/gap/anatomy/README.md](../results/gap/anatomy/README.md), record
  [anatomy.json](../results/gap/anatomy/anatomy.json), script `rankers/gap_anatomy/anatomy.py`.

## Revisit when

The answers' mass errors on the 29 out-of-window refs-0 molecules have been measured (it decides whether the loss is
a property of these dev records or of the test), or a documentation prior with signal for PubChem-only structures
exists to test against the isomer stake.

## Completion receipt

Recorded by `lab finish` at commit `072f1e62f385baca15940438f889fb482d0a566e` (`experiments/gap-anatomy.result.json`).

- `/home/dean/mass-spec-gap-anatomy/results/gap/anatomy/anatomy.json` — SHA256 `67e2f28a9037f8e86831ca76fc85755107a14a3a0ce2cfcef9ff9b68d00cb114`
- `/home/dean/mass-spec-gap-anatomy/results/gap/anatomy/README.md` — SHA256 `dfa53b29962a16703f92aca233a46e029f912232355f0ce9dde32e721f363000`
- `/home/dean/mass-spec-gap-anatomy/rankers/gap_anatomy/anatomy.py` — SHA256 `df84c52111642d3bc404eccabd19d86d5278cd300964d61673ceb196bb603621`
