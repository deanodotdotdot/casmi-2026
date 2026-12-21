| group, slice | n | base_ng | gnps_ng | delta [95 %] | better / worse | rank 1: base, candidate |
|---|---|---|---|---|---|---|
| class1_refs_np | 171 | 0.8775 | 0.9288 | +0.0513 [+0.0300, +0.0777] | 26 / 1 | 138, 151 |
| class1_refs_tb | 17 | 0.8529 | 0.9412 | +0.0882 [-0.0294, +0.2157] | 4 / 1 | 13, 15 |
| class2_A_np | 171 | 0.8781 | 0.8939 | +0.0158 [-0.0058, +0.0380] | 16 / 7 | 139, 142 |
| class2_A_tb | 17 | 0.8578 | 0.9314 | +0.0735 [+0.0000, +0.1716] | 3 / 0 | 13, 15 |

Without the 0 held-out molecules whose answer is also an added gnps training molecule's:

| group, slice | n | base_ng | gnps_ng | delta [95 %] | better / worse | rank 1: base, candidate |
|---|---|---|---|---|---|---|
| class1_refs_np | 171 | 0.8775 | 0.9288 | +0.0513 [+0.0300, +0.0777] | 26 / 1 | 138, 151 |
| class1_refs_tb | 17 | 0.8529 | 0.9412 | +0.0882 [-0.0294, +0.2157] | 4 / 1 | 13, 15 |
| class2_A_np | 171 | 0.8781 | 0.8939 | +0.0158 [-0.0058, +0.0380] | 16 / 7 | 139, 142 |
| class2_A_tb | 17 | 0.8578 | 0.9314 | +0.0735 [+0.0000, +0.1716] | 3 / 0 | 13, 15 |

| beside it (GLACIER-clean dev set) | n | base | candidate | delta [95 %] | better / worse |
|---|---|---|---|---|---|
| gap-crossfit class1_refs | 485 | 0.9068 | 0.9359 | +0.0291 [+0.0171, +0.0409] | 45 / 6 |
| gap-crossfit class2_A | 379 | 0.8364 | 0.8790 | +0.0426 [+0.0267, +0.0590] | 51 / 10 |
| null control class1_refs | 485 | 0.9068 | 0.9103 | +0.0035 [-0.0022, +0.0101] | 19 / 9 |
| null control class2_A | 379 | 0.8364 | 0.8414 | +0.0050 [-0.0036, +0.0151] | 23 / 15 |
