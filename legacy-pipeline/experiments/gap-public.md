# gap-public

## Hypothesis

A public 0.48 notebook can be run on Kaggle on our own dev molecules (class-2 condition) to obtain its real ranked
lists for a per-molecule comparison with the champion.

## Outcome

It can. Roman Rozen's public 0.482 notebook ran privately on Kaggle (T4, internet off, competition not attached) on
the 609 GLACIER-clean would-be A and B dev molecules. Train was stripped of the answers' structures (4,432 rows), and
a two-line path patch was applied to the embedded pipeline. Its full method ran on all 609 molecules with no stage
skipped, timed out or restored. The one exception is its private second neural model: it came from a deleted
notebook a copy cannot attach, so its neural ensemble is the public model alone.

On these molecules its lists read MRR@25 0.734 against the champion's class-2 0.813 (−0.079 [−0.108, −0.049]). Its
hit@25 is higher (0.975 against 0.949) and its hit@1 lower (0.624 against 0.741). On refs-0 molecules it reads 0.504
against 0.626. Its models were trained on these molecules' spectra, so its reading is optimistic and is not an
estimate of the board gap.

## Evidence

`results/gap/public/` ([README](../results/gap/public/README.md), `run.json`, `compare.md`, `compare.json`,
`per_molecule.csv`, `submission_public.csv`); scripts in `rankers/gap_public/`.

## Revisit when

A public notebook's full inputs become attachable (Rozen's private model, or Heliosli's RR3 and external-library
datasets), or the manager wants these lists for the 52 molecules they place first and we do not.

## Completion receipt

Recorded by `lab finish` at commit `f717965cceda5d8f29353811a9f85ff92ef9cf7f` (`experiments/gap-public.result.json`).

- `/home/dean/mass-spec-gap-public/results/gap/public/run.json` — SHA256 `86f68204653a3fbe3bb69c588740c68da9be1c8e21e061bbb0a9f666b718a882`
- `/home/dean/mass-spec-gap-public/results/gap/public/compare.json` — SHA256 `4fe76927dc89252f12e81dc81dc1539fdcc288077e1275ff2e0a9c93492b9c00`
- `/home/dean/mass-spec-gap-public/results/gap/public/submission_public.csv` — SHA256 `0aaeb1dc7e908500fa7517f8fbd3f6cdeea5bcabb4a3ae4211420c6f7519b75c`
- `/home/dean/mass-spec-gap-public/results/gap/public/per_molecule.csv` — SHA256 `2990a01554997d28fec917aee41bd7b4147a1ed6d1bbe5ac373a88379720b387`
- `/home/dean/mass-spec-gap-public/results/gap/public/README.md` — SHA256 `c0ab294ca2b21869b8a9b83ec1fcadffadc7b997b8e9e3f99ed5a32ec096b6ab`
