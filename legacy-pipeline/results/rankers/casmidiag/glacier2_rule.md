# The rule of the glacier2 read on CASMI 2022 (written and committed before the read)

`merge_rerank_combined3_regroup_top300_glacier2` (results/rankers/glacier2/README.md: S1 plus the glacier2 columns,
negative mode by a proton shift and [M+K]+ direct, adopted by its dev rule at +0.0040 [+0.0001, +0.0083] and marked not
a submission candidate) has never been read on test-like data. It is read once on the CASMI 2022 new molecules through
the feature tables (rankers/casmidiag/read_casmi.py: glacier2's score table on the table, `--scorer glacier2 --external
casmi --glacier-top 100`, GLACIER's default cache read and appended), paired against S1's and poolstruct's served reads
over the same molecules and groups. The read is information for the choice of a submission, which is the user's: it
adopts nothing and registers nothing. What would make it a candidate for the user: a positive paired difference against
poolstruct on the 392 new molecules with the 95 % interval above zero.
