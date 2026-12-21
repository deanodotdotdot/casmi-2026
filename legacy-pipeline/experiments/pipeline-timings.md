# pipeline-timings

## Hypothesis

Measured planning, per-stage execution and reuse costs make experiment turnaround predictable.

## Outcome

Measured all 37 current champion comparison nodes cold and warm, actual scorer computation on 20 permitted development molecules, and GLACIER molecular-store reuse. Published timing documentation and reproducible evidence; exact feature parity passed. Full training was intentionally not run and remains a placeholder as requested.

## Evidence

Commit `a995b939daff131ed6a81a71fb2d6bc7c8fd9be7`.

- `/Users/dean/dev/mass-spec-pipeline-timings/docs/workflows/pipeline-timings.md` — SHA256 `a2bfdbf461bc05a5b8c986af29539cdeb0eb3a08a1b9d644fbc4592736c61642`
- `/Users/dean/dev/mass-spec-pipeline-timings/results/stages/timings/verification.json` — SHA256 `dcb86f636075c5891bce844f8ae18a5e3b2eac037cffe95fbc9a7980ec6e517d`
- `/Users/dean/dev/mass-spec-pipeline-timings/results/stages/timings/inference.json` — SHA256 `c1c1223ef411fac265e16495997751b93ba25d6a7dbbcbeb60c530d5999dec40`
- `/Users/dean/dev/mass-spec-pipeline-timings/results/stages/timings/scorers.json` — SHA256 `f55574d934e14678f76d7bb8bee4207378606f8d6c2a20b22c49f8c67d8b0dea`
- `/Users/dean/dev/mass-spec-pipeline-timings/results/stages/timings/representations.json` — SHA256 `145a8844938da34116b0ccf08e0ce3688d85cf564ceba3f5a1a403d242b755c2`
- `/Users/dean/dev/mass-spec-pipeline-timings/results/stages/timings/molecular-reuse.json` — SHA256 `35a6751399642724813937d18b13661080b2a4a098118cc55b4ecd6ad388fcac`

## Revisit when

Hardware, datasets, stage implementations or runtime settings change; measure full training only when requested.
