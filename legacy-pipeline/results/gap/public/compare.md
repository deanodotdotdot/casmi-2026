# The public notebook's lists against the champion (gap-public)

Theirs: `submission_public.csv` (Roman Rozen's public notebook run privately on Kaggle, `run.json`), scored with `benchmark.scorer.rank_submission` against `build/benchmark/tier1_answers.parquet`. Ours: the champion's class-2 reading (evaluation record `ac5658eb...`, groups class2_A and class2_B: the molecule's own reference spectra hidden, the answer a library structure). Theirs - ours is the paired difference in rr@25 with a bootstrap over molecules (2,000 resamples, seed 0). Written by `rankers/gap_public/compare.py`; the numbers are in `compare.json`.

Their models were trained on Kaggle's train.parquet, which holds these molecules' spectra: their reading is optimistic and the difference is not an estimate of the board gap (`README.md`).

| group | n | theirs MRR@25 | ours MRR@25 | theirs - ours [95 %] | theirs hit@1 | ours hit@1 | theirs hit@25 | ours hit@25 | both 1st | theirs 1st only | ours 1st only | neither in 25 |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 609 | 0.734 | 0.813 | -0.079 [-0.108, -0.049] | 0.624 | 0.741 | 0.975 | 0.949 | 328 | 52 | 123 | 13 |
| would-be A | 379 | 0.772 | 0.847 | -0.075 [-0.111, -0.041] | 0.673 | 0.792 | 0.984 | 0.968 | 230 | 25 | 70 | 5 |
| would-be B | 230 | 0.671 | 0.757 | -0.086 [-0.143, -0.034] | 0.543 | 0.656 | 0.961 | 0.917 | 98 | 27 | 53 | 8 |
| refs == "0" | 129 | 0.504 | 0.626 | -0.121 [-0.197, -0.051] | 0.357 | 0.527 | 0.891 | 0.814 | 37 | 9 | 31 | 12 |
| refs != "0" | 480 | 0.795 | 0.863 | -0.068 [-0.099, -0.036] | 0.696 | 0.798 | 0.998 | 0.985 | 291 | 43 | 92 | 1 |
| would-be A, refs == "0" | 51 | 0.601 | 0.642 | -0.041 [-0.135, +0.063] | 0.490 | 0.549 | 0.902 | 0.863 | 20 | 5 | 8 | 4 |
| would-be A, refs != "0" | 328 | 0.798 | 0.879 | -0.080 [-0.117, -0.044] | 0.701 | 0.829 | 0.997 | 0.985 | 210 | 20 | 62 | 1 |
| would-be B, refs == "0" | 78 | 0.441 | 0.615 | -0.174 [-0.270, -0.079] | 0.269 | 0.513 | 0.885 | 0.782 | 17 | 4 | 23 | 8 |
| would-be B, refs != "0" | 152 | 0.789 | 0.830 | -0.041 [-0.103, +0.021] | 0.684 | 0.730 | 1.000 | 0.987 | 81 | 23 | 30 | 0 |
| slice gnps | 594 | 0.739 | 0.815 | -0.075 [-0.104, -0.046] | 0.631 | 0.744 | 0.975 | 0.950 | 326 | 49 | 116 | 13 |
| slice np | 14 | 0.537 | 0.729 | -0.192 [-0.446, +0.102] | 0.357 | 0.571 | 1.000 | 0.929 | 2 | 3 | 6 | 0 |
| slice tb | 1 | 0.143 | 1.000 | -0.857 [-0.857, -0.857] | 0.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 1 | 0 |

First places that differ:

- theirs first, ours not: 52 molecules; our rank there: {'1': 0, '2-5': 35, '6-25': 11, 'beyond 25 or absent': 6}
- ours first, theirs not: 123 molecules; their rank there: {'1': 0, '2-5': 99, '6-25': 23, 'beyond 25 or absent': 1}; their first guess has the answer's heavy-atom composition in 101
- all their rank-1 misses: 229; their first guess has the answer's heavy-atom composition in 187

Their list lacks the answer for 15 molecules; ours ranks it beyond 25 for 0 and lacks it for 31.
