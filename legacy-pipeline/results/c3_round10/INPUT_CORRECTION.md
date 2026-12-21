# Input parity correction before interpreting the screens

6 November 2026, after the first screen completed, before its comparative summary
was generated or read. The radius structure cache falls back to combined-table
SMILES for library keys absent from `pool_A.parquet`. The served class-3 channel
does not use that fallback. A parity audit found one such key among 146,279
references in the panel, XDMOKLUPESOCSR. It occurs in four molecules' exact/radius
lists, including rank 12 for b1_4ae1639f. The other occurrences are ranks 174,
251 and 325/326.

The completed first screen and its input receipts are preserved under
`results/c3_round10/input_v0/` and `build/c3_round10/input_v0/`. Its numbers are
superseded. The correction uses the serving pool-A SMILES map and preserves each
reference's rank among all visible analogues when a reference has no SMILES.
The same frozen 600 IDs, ten hypotheses, settings and evaluation are rerun.
This is an input correction, not selection of a new candidate from outcomes.
