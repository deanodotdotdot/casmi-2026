# Phase 1's read (a38cc7c)

Read order: `llr|rows|0.1` (no order was chosen on tier 2; the unguarded tier-2 best, for the record (phase 2 does not run)).

| set | n | S4: 25 / 100 / 300 / 500 | read order: 25 / 100 / 300 / 500 | change at 100 / 300 | formula oracle: 100 / 300 | grid's best at 300 (order) |
|---|---|---|---|---|---|---|
| dev would-be A | 894 | 853 / 865 / 869 / 869 | 854 / 865 / 868 / 870 | +0 / -1 | 867 / 870 | 869 (`llr|rows|0.3`) |
| dev would-be B (plain rows) | 242 | 222 / 226 / 230 / 230 | 222 / 226 / 230 / 230 | +0 / +0 | 227 / 230 | 230 (`llr|rows|0.05`) |
| dev regrouped would-be B (kept) | 232 | 141 / 188 / 209 / 216 | 140 / 186 / 210 / 216 | -2 / +1 | 197 / 214 | 212 (`llr|formulas|0.3`) |
| dev regrouped would-be B (resampled) | 232 | 138 / 182 / 207 / 214 | 137 / 181 / 207 / 215 | -1 / +0 | 192 / 213 | 211 (`llr|formulas|0.5`) |
| CASMI new, would-be A | 202 | 166 / 189 / 198 / 199 | 167 / 189 / 198 / 199 | +0 / +0 | 189 / 198 | 198 (`llr|rows|0.05`) |
| CASMI new, would-be B | 182 | 58 / 100 / 133 / 144 | 58 / 100 / 134 / 144 | +0 / +1 | 107 / 137 | 135 (`precision|formulas|0.2`) |
| CASMI new | 392 | 224 / 289 / 332 / 344 | 225 / 289 / 333 / 344 | +0 / +1 | 296 / 336 | 334 (`precision|formulas|0.2`) |

Movement of the first answer position under the read order (molecules with the answer in the list):

| set | n | up | down | median change | largest drop | left first 1 / 25 / 100 / 300 | entered first 1 / 25 / 100 / 300 | below 300 under S4: rows above of the answer's formula, median |
|---|---|---|---|---|---|---|---|---|
| dev would-be A | 871 | 17 | 2 | 0.0 | 19 | 0 / 0 / 0 / 1 | 0 / 1 / 0 / 0 | 0.502 (2 below 300) |
| dev would-be B (plain rows) | 232 | 11 | 5 | 0.0 | 10 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0.846 (2 below 300) |
| dev regrouped would-be B (kept) | 226 | 45 | 45 | 0.0 | 86 | 1 / 1 / 2 / 0 | 0 / 0 / 0 / 1 | 0.901 (17 below 300) |
| dev regrouped would-be B (resampled) | 226 | 47 | 48 | 0.0 | 86 | 1 / 1 / 1 / 0 | 0 / 0 / 0 / 0 | 0.727 (19 below 300) |
| CASMI new, would-be A | 201 | 8 | 4 | 0.0 | 2 | 0 / 0 / 0 / 0 | 0 / 1 / 0 / 0 | 0.994 (3 below 300) |
| CASMI new, would-be B | 181 | 65 | 11 | 0.0 | 2118 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 1 | 0.996 (48 below 300) |
| CASMI new | 383 | 73 | 15 | 0.0 | 2118 | 0 / 0 / 0 / 0 | 0 / 1 / 0 / 1 | 0.996 (51 below 300) |
