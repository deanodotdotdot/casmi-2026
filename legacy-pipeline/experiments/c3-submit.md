# c3-submit

## Hypothesis

The class-3 channel with GLACIER candidate features (A) and ISDB simulated-spectrum relatives (B), served by one implementation shared with the tables, is safe to submit: it leaves every existing variant unchanged, reproduces its tables end to end, keeps its class-1/2 costs within -0.03 of the champion, and reads no worse than the registered channel on class 3.

## Outcome

GO under the user's cut scope (6 November 2026): the serving implementation of A and B, the 41-column channel model
`predict/class3/channel_ab.json` fitted on the 699 GLACIER-clean tier-2 molecules (out of fold: answer first 108 of 235,
AUC 0.959), the variant `merge_rerank_combined3_regroup_top300_poolstruct_class3_ab`, P byte-identical on the
40-molecule placeholder subset, the new variant completing there (126 s), the ISDB dataset `mass-spec-isdbref`.
The experiment's memory: [c3-ab.md](c3-ab.md).

Board (kernel v19, submission 58047325): **0.399** against P's 0.404, inside the 0.03 floor. Not kept: merged as tooling
and evidence, the variant unregistered on main (`rankers/class3_ab/register.py` writes it in a private worktree).

## Evidence

[results/rankers/class3_ab/README.md](../results/rankers/class3_ab/README.md) (fit.json, subset.json, tables_t2.json,
dataset_manifest.json).

## Revisit when

When a timsTOF-tuned simulator replaces GLACIER, or when the channel is to be selected on evidence (a tier-1 class-3
read under the exact and r0.7 conditions at a scale that resolves 0.03).

## Completion receipt

Recorded by `lab finish` at commit `ad64fe27386083eb54f890202252b3d872148aca` (`experiments/c3-submit.result.json`).

- `/home/dean/mass-spec-c3-submit/results/rankers/class3_ab/README.md` — SHA256 `374e0dae8630ec8d207fb4e96a26a92e4bc17e1b4cc86612d018feefdd9d5845`
- `/home/dean/mass-spec-c3-submit/results/rankers/class3_ab/fit.json` — SHA256 `963f5abf01d8455c4e9f20a7b9892dc23c0f9a0e53939b4ba4aaf4e626d546c1`
- `/home/dean/mass-spec-c3-submit/results/rankers/class3_ab/subset.json` — SHA256 `2893c4cacf72156eaebfb62678fdaf76e29a6c394a11782199e8362860551bdb`
- `/home/dean/mass-spec-c3-submit/results/rankers/class3_ab/dataset_manifest.json` — SHA256 `7cc9918e1854505de0997e34d47c3b53d07712bea55df5bcf7b065a570f11786`
- `/home/dean/mass-spec-c3-submit/predict/class3/channel_ab.json` — SHA256 `0f7aa7d1aa3ddce588a49f19c0feb5c969b9e23edb18bcb2637a5d7e56a7afc4`
