"""Unit tests for colab_batch_score.py limits (>150 CU floor as of 7 Dec 2026, 6 active sessions)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import colab_client as CC
from pipeline.isomer_rank import colab_batch_score as CBS


def test_colab_batch_score_inherits_4dec_limits() -> None:
    assert CBS.MIN_CU_BALANCE_GUARD == 150.0
    assert CBS.MIN_CU_BALANCE_GUARD == CC.MIN_CU_BALANCE_GUARD
    assert CBS.DEFAULT_MAX_ACTIVE_SESSIONS == 6
    assert CBS.DEFAULT_MAX_ACTIVE_SESSIONS == CC.DEFAULT_MAX_ACTIVE_SESSIONS


def test_colab_batch_score_cli_default_max_active_sessions(tmp_path: Path) -> None:
    args = CBS.build_parser().parse_args([
        "--mode", "plan",
        "--candidates", str(tmp_path / "c.parquet"),
        "--spectra", str(tmp_path / "s.parquet"),
        "--out", str(tmp_path / "out"),
    ])
    assert args.max_active_sessions == 6


def test_colab_batch_score_active_session_cap_boundary() -> None:
    CBS.enforce_max_active_sessions({"active_assignments": 5})
    with pytest.raises(RuntimeError, match="max-active-sessions"):
        CBS.enforce_max_active_sessions({"active_assignments": 6})
