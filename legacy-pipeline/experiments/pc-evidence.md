# pc-evidence

## Hypothesis

Query-level evidence-strength columns (peaks per spectrum, top-5 intensity share, entropy, fragment share), constant
within a list, let the trees trust the documentation prior less where the spectrum carries little evidence, raising
the refs-0 readings.

## Outcome

Null. Quick screen against the shared base arm (seed 0, 720 rounds, 8 threads): the columns take 0.23 % of the gain;
expected board delta −0.0011 [−0.0053, +0.0028], test-like board delta −0.0038 [−0.0158, +0.0078], both inside the
random-column control's intervals and the seed floor. The few-peak (npeaks < 25) molecules gain no more than the rest
(every few − rest interval contains zero). Dropped.

## Evidence

[results/pc/evidence/README.md](../results/pc/evidence/README.md) (screen.json, split.json, fit.json, record.json,
candidate.md); code in rankers/pc_evidence/.

## Revisit when

A model form makes the evidence-strength × prior interaction explicit (a gated or per-evidence-bin prior weight),
or a multi-seed reading of the few-peak B-side lean (+0.013 to +0.018 few − rest, intervals containing zero) is wanted.

## Completion receipt

Recorded by `lab finish` at commit `2e23e0d56dfa932ded7b5d65dd9afb5f638aa6fd` (`experiments/pc-evidence.result.json`).

- `/home/dean/mass-spec-pc-evidence/results/pc/evidence/README.md` — SHA256 `96546158ef49a664769059e0e4f8e9933864c2e92d80641cc6e126c6d0481135`
- `/home/dean/mass-spec-pc-evidence/results/pc/evidence/screen.json` — SHA256 `f6884d2f80c1d1b33a095a9fb23fa1641c0f46dd3b4ff8d139eb8d732d8e7a0b`
- `/home/dean/mass-spec-pc-evidence/results/pc/evidence/split.json` — SHA256 `681a436761a2369d02356a45cc4716ec1d3d1e1c6dfdce05f1334e5d00aadf92`
- `/home/dean/mass-spec-pc-evidence/results/pc/evidence/record.json` — SHA256 `b0d3e9531d07d1566c94b6adb7570884a769a69fd9a3f9d620400c995b81b1de`
- `/home/dean/mass-spec-pc-evidence/results/pc/evidence/candidate.md` — SHA256 `9360ece883d1c4f49997afe94bbe684f070cb93f3a874c3f25623e1c1e456636`
