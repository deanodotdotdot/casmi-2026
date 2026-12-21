"""SMILES tokenizer, formula parser, and per-token heavy-atom bookkeeping (clean port from Big 1D v3)."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Iterable, Sequence

import numpy as np

SMILES_RE = re.compile(
    r"(\[[^\]]+\]|Br|Cl|N|O|S|P|F|I|B|C|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])"
)
PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ("<pad>", "<bos>", "<eos>", "<unk>")
ELEMENTS: tuple[str, ...] = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")
HEAVY: tuple[str, ...] = tuple(e for e in ELEMENTS if e != "H")
_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_BRACKET_EL = re.compile(r"^\[(?:\d+)?([A-Z][a-z]?|[bcnops]|se|as)")
_AROMATIC = {"b": "B", "c": "C", "n": "N", "o": "O", "p": "P", "s": "S", "se": "Se", "as": "As"}


def tokenize(smiles: str) -> list[str]:
    toks = SMILES_RE.findall(smiles)
    if "".join(toks) != smiles:
        raise ValueError(f"untokenizable SMILES: {smiles!r}")
    return toks


def token_element(tok: str) -> str | None:
    if tok.startswith("["):
        m = _BRACKET_EL.match(tok)
        if not m:
            return None
        el = m.group(1)
        return _AROMATIC.get(el, el)
    if tok in _AROMATIC:
        return _AROMATIC[tok]
    if tok in ("B", "C", "N", "O", "S", "P", "F", "I", "Cl", "Br"):
        return tok
    return None


def parse_formula(formula: str) -> np.ndarray | None:
    if not formula or "+" in formula or "-" in formula:
        return None
    out = np.zeros(len(ELEMENTS), np.int64)
    pos = 0
    for el, n in _FORMULA_RE.findall(formula):
        if el not in ELEMENTS:
            return None
        out[ELEMENTS.index(el)] += int(n) if n else 1
        pos += 1
    return out if pos else None


def formula_string(counts: Sequence[int]) -> str:
    d = {e: int(c) for e, c in zip(ELEMENTS, counts) if int(c) > 0}
    order = (["C", "H"] if "C" in d else []) + sorted(e for e in d if e not in (("C", "H") if "C" in d else ()))
    return "".join(f"{e}{d[e] if d[e] > 1 else ''}" for e in order)


def rdbe(counts: Sequence[int]) -> float:
    c = dict(zip(ELEMENTS, [int(x) for x in counts]))
    x = c["F"] + c["Cl"] + c["Br"] + c["I"]
    return c["C"] - (c["H"] + x) / 2.0 + (c["N"] + c["P"]) / 2.0 + 1.0


class Vocab:
    def __init__(self, tokens: Sequence[str]):
        self.itos = list(SPECIALS) + [t for t in tokens if t not in SPECIALS]
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        heavy = np.zeros((len(self.itos), len(HEAVY)), np.int16)
        other = np.zeros(len(self.itos), bool)
        for i, t in enumerate(self.itos):
            el = token_element(t)
            if el is None:
                continue
            if el in HEAVY:
                heavy[i, HEAVY.index(el)] = 1
            else:
                other[i] = True
        self.heavy = heavy
        self.other_element = other
        self.open_branch = np.asarray([t == "(" for t in self.itos])
        self.close_branch = np.asarray([t == ")" for t in self.itos])
        self.ring_digit = np.asarray([bool(re.fullmatch(r"[0-9]|%[0-9]{2}", t)) for t in self.itos])

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, smiles: str, max_len: int | None = None, bos_eos: bool = True) -> list[int]:
        ids = [self.stoi.get(t, UNK) for t in tokenize(smiles)]
        if bos_eos:
            ids = [BOS] + ids + [EOS]
        if max_len is not None and len(ids) > max_len:
            raise ValueError("sequence longer than max_len")
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i == EOS:
                break
            if i in (PAD, BOS):
                continue
            out.append(self.itos[i] if 0 <= i < len(self.itos) else "")
        return "".join(out)

    def to_json(self) -> str:
        return json.dumps({"schema_version": "w16_denovo_gen_vocab/v1", "itos": self.itos})

    @classmethod
    def from_json(cls, text: str) -> "Vocab":
        d = json.loads(text)
        if d.get("schema_version") != "w16_denovo_gen_vocab/v1":
            raise ValueError("unknown vocab schema")
        return cls(d["itos"])

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
