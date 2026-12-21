"""The pure parts of the isomer experiment's table scripts (pipeline/results/simulated_finetune/scripts/): the binned
spectra and the near-duplicate pairs within a formula. Tiny arrays only."""
import numpy as np
import pytest

from pipeline.results.simulated_finetune.scripts import near_duplicates as nd


def test_binned_unit_rows():
    x = nd.unit_rows([[100.001, 100.004, 150.0], [], [99.0]], [[1.0, 3.0, 4.0], [], [0.0]])
    assert x.shape[0] == 3
    a = x[0].toarray().ravel()
    # 100.001 and 100.004 share the 0.01 Da bin 10000: intensities summed (4), then square roots (2 and 2) and unit length
    assert a[10000] == pytest.approx(2 / np.sqrt(8)) and a[15000] == pytest.approx(2 / np.sqrt(8)) and np.count_nonzero(a) == 2
    assert x[1].nnz == 0 and np.count_nonzero(x[2].toarray()) == 0  # an empty spectrum and a zero peak stay empty


def test_near_duplicate_pairs_stay_within_a_formula():
    mz = [[100.0, 200.0], [100.0, 200.0], [100.0, 300.0], [100.0, 200.0], [100.0, 200.0]]
    it = [[1.0, 1.0], [1.0, 0.9], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]
    groups = np.array([7, 7, 7, 8, 9], np.uint64)  # rows sorted by formula; 8 and 9 have one structure each
    i, j, c, n = nd.pairs_within(groups, nd.unit_rows(mz, it))
    assert n == 3 and list(zip(i.tolist(), j.tolist())) == [(0, 1)] and c[0] > 0.99  # 0-2 and 1-2 share one of two peaks (0.5); 3 and 4 never pair
    i, j, c, n = nd.pairs_within(groups, nd.unit_rows(mz, it), threshold=0.4)
    assert sorted(zip(i.tolist(), j.tolist())) == [(0, 1), (0, 2), (1, 2)]
