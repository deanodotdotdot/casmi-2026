"""Verified reuse of frag2's loss-independent columns for fold score tables.

Full runs record each group's prepared inputs and the output file's checksum in their existing JSON manifest.
Fold runs reuse only complete matching groups. Legacy, stale or incomplete caches fall back to the full scorer.
This module reads no labels and writes no shared caches.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from predict.scorers import frag2 as F

FORMAT = 1
KEYS = ["condition", "molecule_id", "candidate_key"]
SHARED_COLUMNS = tuple(c for c in F.COLUMNS if c not in F.LOSS_COLUMNS)
SHARED_INDEX = [F.COLUMNS.index(c) for c in SHARED_COLUMNS]
LOSS_INDEX = [F.COLUMNS.index(c) for c in F.LOSS_COLUMNS]


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def input_digest(molecule) -> str:
    """Hash complete candidate identity/SMILES pairs and every prepared spectral input; independent of row order.

    Candidate keys stay paired with their SMILES, preventing a changed key-to-structure mapping from reusing
    a previous key's values. Loss-table values are deliberately excluded: only the other 19 columns are reused.
    """
    h = hashlib.sha256()

    def add(part):
        h.update(len(part).to_bytes(8, "little"))
        h.update(part)

    pairs = sorted(zip(molecule.keys, molecule.smiles), key=lambda p: (str(p[0]), str(p[1])))
    add(json.dumps(pairs, ensure_ascii=True).encode())
    for sp in F.spectra_of(molecule.rows):
        for part in (sp.mz.tobytes(), sp.w.tobytes(), sp.rel.tobytes(), sp.refs.tobytes(),
                     np.asarray(sp.carriers, np.float64).tobytes(), np.asarray([sp.lo, sp.hi], np.float64).tobytes()):
            add(part)
    return h.hexdigest()


def manifest(path: Path, groups: dict) -> dict:
    return {"format": FORMAT, "scores_sha256": sha256(path), "groups": groups}


class FullScores:
    def __init__(self, path: Path, version: str, table: str, molecules, log=print):
        self.path = path
        self.groups = {}
        self.digests = {}
        self.reused = 0
        self.computed = 0
        self.reason = None
        try:
            doc = json.loads(path.with_suffix(".json").read_text())
            if not isinstance(doc, dict):
                raise ValueError("invalid full-score manifest")
            evidence = doc.get("frag2_reuse", {})
            if not isinstance(evidence, dict):
                raise ValueError("invalid full-score provenance")
            if (doc.get("scorer") != "frag2" or doc.get("version") != version or doc.get("table") != table
                    or "fold" in doc or evidence.get("format") != FORMAT):
                raise ValueError("no compatible full-score provenance")
            self.digests = evidence["groups"]
            if not isinstance(self.digests, dict) or any(not isinstance(v, dict) for v in self.digests.values()):
                raise ValueError("invalid full-score input fingerprints")
            # Keep the same file open for verification and reading, even if another job atomically replaces its path.
            with path.open("rb") as f:
                if evidence.get("scores_sha256") != hashlib.file_digest(f, "sha256").hexdigest():
                    raise ValueError("full-score checksum differs")
                f.seek(0)
                df = pd.read_parquet(f, columns=KEYS + list(SHARED_COLUMNS),
                                     filters=[("molecule_id", "in", sorted(set(molecules)))])
            for (cond, mid), g in df.groupby(KEYS[:2], sort=False):
                keys = g["candidate_key"].tolist()
                if len(keys) == len(set(keys)):
                    self.groups[(cond, str(mid))] = ({k: i for i, k in enumerate(keys)}, g[list(SHARED_COLUMNS)].to_numpy(np.float64))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.groups.clear()
            self.reason = str(exc)
            log(f"frag2 fold reuse unavailable ({self.reason}); computing all columns")

    def lookup(self, condition: str, molecule) -> np.ndarray | None:
        group = self.groups.get((condition, molecule.molecule_id))
        if group is not None and self.digests.get(condition, {}).get(molecule.molecule_id) == input_digest(molecule):
            rows, values = group
            if len(rows) == len(molecule.keys) and all(k in rows for k in molecule.keys) and len(set(molecule.keys)) == len(rows):
                X = np.full((len(molecule.keys), len(F.COLUMNS)), np.nan)
                X[:, SHARED_INDEX] = values[[rows[k] for k in molecule.keys]]
                self.reused += 1
                return X
        self.computed += 1
        return None

    def record(self) -> dict:
        return {"full_scores": str(self.path), "reused_groups": self.reused, "computed_groups": self.computed,
                "unavailable_reason": self.reason}
