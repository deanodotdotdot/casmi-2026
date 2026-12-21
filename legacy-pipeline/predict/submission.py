"""The submission format and its rules (README.md "Scorer rules"): `molecule_id,smiles` with the guesses joined by
';'; an empty guess list, more than MAX_GUESSES guesses, a duplicate molecule_id or a NaN makes the whole
submission an error. Used by the notebook to write and by the benchmark's scorer to read."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

MAX_GUESSES = 25
FALLBACK_GUESS = "C"  # a molecule with nothing to propose still needs one guess; a carbon atom is a certain miss


class SubmissionError(ValueError):
    """A submission the official scorer would reject."""


def split_guesses(field) -> list[str]:
    """One `smiles` field -> its guesses (split on ';', blanks dropped)."""
    return [g.strip() for g in str(field).split(";") if g.strip()]


def validate_submission(df: pd.DataFrame) -> dict[str, list[str]]:
    """The scorer's format checks; {molecule_id: guesses} or SubmissionError."""
    for col in ("molecule_id", "smiles"):
        if col not in df.columns:
            raise SubmissionError(f"missing column {col!r}")
    if len(df) == 0:
        raise SubmissionError("empty submission")
    if df["molecule_id"].isna().any() or df["smiles"].isna().any():
        raise SubmissionError("NaN in molecule_id or smiles")
    dup = df["molecule_id"].astype(str).duplicated()
    if dup.any():
        raise SubmissionError(f"duplicate molecule_id {df['molecule_id'][dup].iloc[0]!r}")
    out = {}
    for mid, field in zip(df["molecule_id"].astype(str), df["smiles"]):
        g = split_guesses(field)
        if not g:
            raise SubmissionError(f"empty guess list for {mid!r}")
        if len(g) > MAX_GUESSES:
            raise SubmissionError(f"{len(g)} guesses for {mid!r}")
        out[mid] = g
    return out


def write_submission(guesses: dict, path) -> pd.DataFrame:
    """{molecule_id: ranked SMILES} -> a submission CSV that passes the format checks."""
    df = pd.DataFrame({"molecule_id": list(guesses), "smiles": [";".join(g) for g in guesses.values()]})
    validate_submission(df)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def read_submission(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str)
