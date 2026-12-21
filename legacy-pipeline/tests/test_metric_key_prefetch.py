"""predict.merge.prefetch_metric_keys fills METRIC_KEYS with exactly the keys metric_key computes in the process, on
spawned workers too, so that the re-ranked lists' cut (dedup_by_metric_key) reads the same keys (results/rankers/perf/README.md)."""
from __future__ import annotations

import pytest

pytest.importorskip("rdkit")

import predict.merge as PM  # noqa: E402

SMILES = ["CCO", "OCC", "C1=CC=CN1", "c1cc[nH]c1", "CC(=O)O", "OC(C)=O", "not a smiles", "[Si+]", "Oc1ccccc1C=O", "O=Cc1ccccc1O",
          "C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "CC(N)C(=O)O", "OC1=CC=CC=C1", "C1CCCCC1", "c1ccc2ccccc2c1"]


@pytest.mark.parametrize("processes,minimum", [(1, 2000), (2, 1)])
def test_prefetch_equals_metric_key(monkeypatch, processes, minimum):
    expected = {}
    monkeypatch.setattr(PM, "METRIC_KEYS", {})
    for s in SMILES:
        expected[s] = PM.metric_key(s)
    monkeypatch.setattr(PM, "METRIC_KEYS", {})
    monkeypatch.setattr(PM, "PREFETCH_MIN", minimum)
    assert PM.prefetch_metric_keys(SMILES + SMILES[:3] + [None, ""], processes) == len(SMILES)
    assert PM.METRIC_KEYS == expected
    assert PM.prefetch_metric_keys(SMILES, processes) == 0  # memoised


def test_dedup_reads_the_prefetched_keys(monkeypatch):
    monkeypatch.setattr(PM, "METRIC_KEYS", {})
    keys = [f"k{i}" for i in range(len(SMILES))]
    smiles_of = dict(zip(keys, SMILES)).get
    before = PM.dedup_by_metric_key(keys, smiles_of, 25)
    monkeypatch.setattr(PM, "METRIC_KEYS", {})
    monkeypatch.setattr(PM, "PREFETCH_MIN", 1)
    PM.prefetch_metric_keys(SMILES, 2)
    assert PM.dedup_by_metric_key(keys, smiles_of, 25) == before
