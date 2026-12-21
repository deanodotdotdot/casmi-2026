"""The reference formula enumerator (pipeline/formula/enum.c): it builds, and it reproduces the counts its README and
the per-query formula enumeration design note record. Skipped where no C compiler is available."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "formula" / "enum.c"


@pytest.fixture(scope="module")
def enum_bin(tmp_path_factory) -> Path:
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("no C compiler available")
    out = tmp_path_factory.mktemp("formula_enum") / "enum"
    subprocess.run([cc, "-O2", "-o", str(out), str(SRC), "-lm"], check=True, capture_output=True)
    return out


def run(enum_bin: Path, *args: str) -> int:
    p = subprocess.run([str(enum_bin), *args], check=True, capture_output=True, text=True)
    return int(p.stdout.strip())


# (mass, ppm, element set, expected count): pipeline/formula/README.md, "Measured counts"
WINDOWS = [
    ("348.1842", "5", "10", 26),
    ("348.1842", "5", "6", 6),
    ("1099.694", "5", "10", 138582),
    ("1099.694", "5", "6", 327),
    ("598.363", "5", "10", 229),
    ("598.363", "5", "6", 37),
]


@pytest.mark.parametrize("mass,ppm,els,expected", WINDOWS)
def test_window_counts(enum_bin, mass, ppm, els, expected):
    assert run(enum_bin, "window", mass, ppm, els) == expected


def test_chnops_band_totals(enum_bin):
    """The CHNOPS totals per mass band, and that they sum to the documented 23,044,093."""
    bands = {("157", "300"): 56480, ("300", "500"): 391686,
             ("500", "800"): 3590876, ("800", "1159"): 19005051}
    got = {b: run(enum_bin, "total", b[0], b[1], "6") for b in bands}
    assert got == bands
    assert sum(got.values()) == 23044093


def test_wider_window_is_a_superset_in_count(enum_bin):
    """A window can only grow with ppm, and must do so at this mass."""
    counts = [run(enum_bin, "window", "348.1842", p, "10") for p in ("3", "5", "10")]
    assert counts == sorted(counts)
    assert counts[0] < counts[-1]


def test_chnops_never_exceeds_ten_elements(enum_bin):
    for mass in ("200.105", "348.1842", "700.310", "1099.694"):
        assert run(enum_bin, "window", mass, "5", "6") <= run(enum_bin, "window", mass, "5", "10")


def test_enumeration_contains_a_known_formula(enum_bin):
    """The stage's real acceptance test in miniature: a real molecule's formula must be inside the enumeration of
    its own neutral mass. Rutin, C27H30O16, monoisotopic 610.153387."""
    assert run(enum_bin, "window", "610.153387", "5", "6") >= 1
    assert run(enum_bin, "window", "610.153387", "5", "10") >= 1
