"""The index of known structures opened for reading (built by pipeline/formula_to_isomer/index.py): the entries filed
under a formula key.

  Index(path)                 memory-maps index.arrow (nothing is read until a slice is touched) and loads the sorted
                              distinct formula keys and their start rows; refuses an index built with another formula
                              key layout (rules.KEY_LAYOUT) than the stages'
  Index.spans(formula_keys)   (start, stop) of each formula's rows: one binary search per key; (0, 0) for a key with no
                              entry. Exact match only
  Index.span(formula_key)     the same for one key
  Index.entries(formula_key)  those rows, a zero-copy slice of the index (index.COLUMNS)
  Index.rows(spans)           the rows of several spans, concatenated in order (zero-copy slices, then one copy)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa

from pipeline.formula.rules import KEY_LAYOUT
from pipeline.formula_to_isomer import INDEX_DIR
from pipeline.formula_to_isomer.index import INDEX_FILE, KEYS_FILE, RECORD_FILE, SCHEMA, STARTS_FILE


class Index:
    def __init__(self, path=INDEX_DIR):
        self.path = Path(path)
        if not (self.path / RECORD_FILE).exists():
            raise FileNotFoundError(f"{self.path} holds no complete index (no {RECORD_FILE}); build it with pipeline/formula_to_isomer/index.py")
        self.record = json.loads((self.path / RECORD_FILE).read_text())
        self.keys = np.load(self.path / KEYS_FILE)
        self.starts = np.load(self.path / STARTS_FILE)
        self.table = pa.ipc.open_file(pa.memory_map(str(self.path / INDEX_FILE), "r")).read_all()
        if self.table.schema != SCHEMA or len(self.starts) != len(self.keys) + 1 or int(self.starts[-1]) != self.table.num_rows:
            raise RuntimeError(f"{self.path}: the index files do not agree with each other or with index.SCHEMA")
        if self.record["versions"]["key_layout"] != KEY_LAYOUT:  # its keys would name other formulas than the stages' keys
            raise RuntimeError(f"{self.path}: built with the formula key layout {self.record['versions']['key_layout']}, not {KEY_LAYOUT}; rebuild it")

    def spans(self, formula_keys) -> np.ndarray:
        """(n, 2) int64: the (start, stop) rows of each key's entries, (0, 0) for a key with no entry."""
        k = np.asarray(formula_keys, np.uint64).ravel()
        i = np.searchsorted(self.keys, k)
        found = (i < len(self.keys)) & (self.keys[np.minimum(i, len(self.keys) - 1)] == k) if len(self.keys) else np.zeros(len(k), bool)
        out = np.zeros((len(k), 2), np.int64)
        out[found, 0] = self.starts[i[found]]
        out[found, 1] = self.starts[i[found] + 1]
        return out

    def span(self, formula_key) -> tuple[int, int]:
        a, b = self.spans([formula_key])[0]
        return int(a), int(b)

    def entries(self, formula_key) -> pa.Table:
        a, b = self.span(formula_key)
        return self.table.slice(a, b - a)

    def rows(self, spans) -> pa.Table:
        """The rows of the (start, stop) spans, in order: zero-copy slices of the mapped file, then one copy of those
        rows alone (a take on the mapped table would first load whole columns)."""
        slices = [self.table.slice(a, b - a) for a, b in np.asarray(spans, np.int64).reshape(-1, 2) if b > a]
        return pa.concat_tables(slices).combine_chunks() if slices else SCHEMA.empty_table()
