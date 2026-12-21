# The rule of the b75 ranker's read on CASMI 2022 (written and committed before the read)

`final30B75`, the ranker retrained with three quarters of its hard negatives drawn from tier B
(`results/ranker/README.md`, "final30B75"), was re-read through the submitted recipe on branch `ranker-b75`
(`results/rankers/b75/README.md`): S1's trees refit on its tables, `combined3_regroup_top300_b75`, not adopted
(+0.0044 [−0.0017, +0.0105] against S1 at a tier-B share of 0.2, would-be A −0.016). It has never been read on
test-like data. It is read once on the CASMI 2022 new molecules: the feature table rebuilt with that checkpoint
(`rankers/casmidiag/tables.py features --checkpoint build/ranker/checkpoints/final30B75/best.pt --pool-embeddings
build/ranker/pool_A_embeddings_final30B75 --tag b75`, the same served path with the other ranker's scores and order),
frag2, glacier (G 100) and analogue scored on it, and the b75 export (`build/rankers/b75/models/`) read through
`rankers/casmidiag/read_casmi.py --external casmi_b75`, paired against S1's and poolstruct's served reads over the same
molecules. Information for the user's choice; it adopts nothing and registers nothing. Note that this table has no
served counterpart, so there is no serving-equality check for it: the path is the one that reproduced S1's and
poolstruct's served reads exactly on final30's table.
