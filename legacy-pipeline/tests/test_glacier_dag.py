"""GLACIER's fragment step through predict/scorers/glacier/_dag.py equals the original dense closure and
torch.unique(dim=0) (CheckpointGLACIER._breakpoints_to_patterns_reference) exactly: the same fragments in the same order
(results/rankers/perf/README.md)."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

from predict.scorers.glacier import _dag  # noqa: E402
from predict.scorers.glacier._model import CheckpointGLACIER  # noqa: E402


class _Bare:
    """The two methods without building the network (they read no parameter)."""
    compute_reachability = CheckpointGLACIER.compute_reachability
    breakpoints_to_patterns = CheckpointGLACIER.breakpoints_to_patterns
    _breakpoints_to_patterns_reference = CheckpointGLACIER._breakpoints_to_patterns_reference


def random_case(rng, B, N, M, density, pad=True):
    num_nodes = rng.integers(1, N + 1, size=B) if pad else np.full(B, N)
    num_nodes[rng.integers(B)] = N  # the widest element fills N, as in a batch
    A = np.zeros((B, N, N), np.float32)
    for b in range(B):
        n = int(num_nodes[b])
        tree = [(i, int(rng.integers(i))) for i in range(1, n)] if rng.random() < 0.7 else []  # a molecule is mostly connected
        extra = [(int(i), int(j)) for i, j in zip(rng.integers(n, size=int(density * n)), rng.integers(n, size=int(density * n))) if i != j]
        for i, j in tree + extra:
            w = rng.choice([1.0, 1.5, 2.0, 3.0])
            A[b, i, j] = A[b, j, i] = w
    mask = rng.random((B, M, N)) < rng.choice([0.0, 0.05, 0.15, 0.4])
    mask[:, 0, :] = False  # the uncut molecule
    return torch.from_numpy(A), torch.from_numpy(mask), torch.from_numpy(num_nodes.astype(np.int64))


@pytest.mark.parametrize("seed", range(40))
def test_patterns_equal_reference(seed):
    rng = np.random.default_rng(seed)
    B = int(rng.choice([1, 1, 2, 3]))
    N = int(rng.choice([1, 2, 5, 23, 31, 32, 33, 47, 64, 65, 90]))
    M = int(rng.choice([1, 7, 200]))
    A, mask, nn = random_case(rng, B, N, M, density=rng.choice([0.0, 0.2, 0.6]))
    m = _Bare()
    try:
        ref = m._breakpoints_to_patterns_reference(mask, A, nn)
    except IndexError:  # no fragment in the whole batch: the original fails, and so must the fast path
        with pytest.raises(IndexError):
            m.breakpoints_to_patterns(mask, A, nn)
        return
    new = m.breakpoints_to_patterns(mask, A, nn)
    assert ref[0].dtype == new[0].dtype and ref[1].dtype == new[1].dtype
    assert torch.equal(ref[0], new[0]) and torch.equal(ref[1], new[1])


@pytest.mark.parametrize("seed", range(10))
def test_python_kernel_equals_compiled(seed):
    rng = np.random.default_rng(100 + seed)
    A, mask, nn = random_case(rng, 2, 40, 50, density=0.3)
    a = _dag.unique_rows(A.numpy(), mask.numpy(), nn.numpy())
    b = _dag.unique_rows(A.numpy(), mask.numpy(), nn.numpy(), python=True)
    assert np.array_equal(a, b)


def test_asymmetric_adjacency_falls_back():
    A = torch.zeros((1, 3, 3))
    A[0, 0, 1] = 1.0  # one direction only: the original's directed closure runs
    mask = torch.zeros((1, 2, 3), dtype=torch.bool)
    nn = torch.tensor([3])
    assert _dag.unique_rows(A.numpy(), mask.numpy(), nn.numpy()) is None
    m = _Bare()
    ref = m._breakpoints_to_patterns_reference(mask, A, nn)
    new = m.breakpoints_to_patterns(mask, A, nn)
    assert torch.equal(ref[0], new[0]) and torch.equal(ref[1], new[1])


def test_sorted_unique_is_torch_order():
    rng = np.random.default_rng(7)
    rows = rng.integers(0, 4, size=(500, 3)).astype(np.int64)
    rows[:, 1:] = rows[:, 1:] * (2 ** 31)  # large words, as packed atoms give
    assert np.array_equal(_dag.sorted_unique(rows), torch.unique(torch.from_numpy(rows), dim=0).numpy())
