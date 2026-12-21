# gap2-monotone

## Hypothesis

Trees refitted with monotone constraints on the columns whose direction is known read better than the unconstrained base.

## Outcome

A small gain, not clearly beyond the noise; not adopted. The manager's 49 columns were checked on tier 2 only (the
answer's mean within-list percentile, molecule bootstrap) before any dev number: 45 constraints kept, 4 dropped and
left free (`lib_best_cosine`, `lib_mean_cosine`, `lib_matching_share`, `lib_rank`). The unconstrained fit of the same
script gives the base arm's 720 trees exactly. Constrained minus base on the GLACIER-clean dev molecules: expected
board delta +0.0043 [-0.0015, +0.0101] at p2B 0.2 (seed floor 0.0013), test-like board delta +0.0039
[-0.0087, +0.0163] (floor 0.003); class2_B +0.0275 [+0.0059, +0.0481] is the only group beyond the 0.017 floor,
regrouped_resampled reads -0.0169 [-0.0362, +0.0018], and no refs-0 subset is beyond 0.032. Tier 2's inner validation
is lower (0.8009 against 0.8143 at 720 rounds).

## Evidence

- `results/gap2/monotone/README.md`, `monotone.json` (every number; the read is its `screen`), `constraints.json`
  (the list, committed in `87d5ddd` before the read), `check_free.json` (the reproduction of the base arm).
- Script: `rankers/gap2_monotone/monotone.py`; the read is `rankers/quickscreen.py read`.

## Revisit when

- A cross-fit refit (gap-crossfit2's recipe) is run again: one paired constrained arm there is the only follow-up
  worth its cost. A new champion with other columns needs the list rechecked on its own training rows.

## Completion receipt

Recorded by `lab finish` at commit `61b1201ab4f84a3e93904ac5f06cb90d607e5167` (`experiments/gap2-monotone.result.json`).

- `/home/dean/mass-spec-gap2-monotone/results/gap2/monotone/README.md` — SHA256 `1f9de9826725c3d61a2c90f554bf2d1d4c69e72475ab7ccc14ce36a40082ffb7`
- `/home/dean/mass-spec-gap2-monotone/results/gap2/monotone/monotone.json` — SHA256 `d05a2a63cce2c554a03b413e476fb9e031ecde18026b8fe496b915c884b30c5e`
- `/home/dean/mass-spec-gap2-monotone/results/gap2/monotone/constraints.json` — SHA256 `cdaeccac724dac4622b66996a836afc37654bd1a9665ae4b05e925c8c6f6ed54`
- `/home/dean/mass-spec-gap2-monotone/results/gap2/monotone/check_free.json` — SHA256 `078cb155f2691b74f7532cc9a8dba7f06ce11377076350887f4e1ff95030374d`
