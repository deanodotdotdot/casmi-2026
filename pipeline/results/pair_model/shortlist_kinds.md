# The saved shortlists by kind of candidate, and the molecules a first run could use (22 November 2026)

Written by [`scripts/shortlist_kinds.py`](scripts/shortlist_kinds.py) from [`shortlist_kinds.json`](shortlist_kinds.json); do not edit it by hand. Counts for [the pair model's design](../../docs/pair-model.md), sections 5 and 6. Nothing is fitted and no score is read. The shortlists are the vendor set's saved runs, library off: each molecule's first 100 candidates by the ranker's score, as the ranking stage drew them. Development folds 0 to 4, except the last row.

**Usable molecules.** The answer is shortlisted, GLACIER's term has a value for it, and the molecule has an [M+H]+ spectrum.

| dataset | molecules | usable | the ranker trained on them | their [M+H]+ spectra | the ranker never saw them | their [M+H]+ spectra |
|---|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 168 | 130 | 0 | 0 | 130 | 213 |
| TIMS Bench plant standards | 17 | 17 | 0 | 0 | 17 | 29 |
| Public natural products | 3,226 | 1,934 | 1,419 | 1,887 | 515 | 693 |
| GNPS timsTOF stress | 8,012 | 6,980 | 5,057 | 9,209 | 1,923 | 3,312 |
| CASMI 2022 transfer (the external check: the make-up only) | 468 | 140 | 37 | 111 | 103 | 301 |

**The kinds in a shortlist.** "Annotated" is the stage's class. The last two columns are over the shortlists of the study set's members (the answer at places 2 to 25): the share whose simulated spectrum was in the training of `sim50` and `sim67`.

| dataset | rivals annotated | answers annotated | rivals of the answer's formula, median | rivals whose simulation `sim67` trained on | answers whose simulation `sim67` trained on |
|---|---:|---:|---:|---:|---:|
| Enveda natural products | 31 % | 100 % | 99 | 33 % | 0 % of 34 |
| TIMS Bench plant standards | 33 % | 100 % | 99 | 26 % | 0 % of 3 |
| Public natural products | 38 % | 99 % | 99 | 39 % | 0 % of 1,060 |
| GNPS timsTOF stress | 14 % | 60 % | 71 | 17 % | 0 % of 1,436 |
| CASMI 2022 transfer (the external check: the make-up only) | 37 % | 65 % | 94 | 35 % | 50 % of 198 |
