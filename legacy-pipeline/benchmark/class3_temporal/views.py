"""The views a panel molecule is read under (exp1/README.md, "Pre-registered rule").

  asof     as of T: the library hides every spectrum of the panel's molecules and of every library molecule whose
           deposition CID is above T (the siblings; COCONUT molecules included, since their spectra are of the same
           era); the pool hides every row whose CID is above T and that is not in COCONUT, plus the panel's answers and
           their aliases. Library molecules in no database (CID -1, not COCONUT) stay visible: their deposition date is
           unknown, and hiding them would also hide the old library-only molecules (MassBank, RIKEN, ...)
  exact    the exact-identity class-3 condition applied to the whole panel at once: the panel's spectra hidden, the
           answers and their aliases hidden from the pool; everything else visible
  loo      the exact-identity condition one molecule at a time (added before any diagnostic: README.md, "Amendment"):
           only the molecule's own spectra and its own pool row and aliases hidden, every other panel molecule visible.
           Its hiding is per molecule, so this View hides nothing; the readers exclude each molecule's own keys
           (its metric key and aliases) themselves, as they do under every view
  t1c3     tier 1's standard class-3 condition (benchmark.conditions): every tier-1 molecule's spectra hidden, the
           tier's molecules and their aliases hidden from the pool (the shared reference of the three tracks)

A view is (library keys hidden, a function of pool rows -> hidden, the forbidden candidate keys).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class View:
    name: str
    library_hidden: frozenset  # library metric keys whose spectra are hidden
    pool_key_hidden: frozenset  # pool keys hidden whatever their CID (the answers and their aliases)
    T: int | None = None  # asof: pool rows with cid > T and not in COCONUT are hidden too
    pool_cid_exempt: frozenset = frozenset()  # keys whose pool CID is above T but whose deposition CID is not

    @property
    def forbidden(self) -> frozenset:
        return self.pool_key_hidden

    def pool_hidden(self, keys, cid, in_coconut) -> np.ndarray:
        """(n,) bool over pool rows: hidden by this view."""
        keys = np.asarray(keys, dtype=object)
        h = np.fromiter((k in self.pool_key_hidden for k in keys), bool, len(keys))
        if self.T is not None:
            late = (np.asarray(cid, np.int64) > self.T) & ~np.asarray(in_coconut, bool)
            if self.pool_cid_exempt:
                late &= ~np.fromiter((k in self.pool_cid_exempt for k in keys), bool, len(keys))
            h |= late
        return h

    def library_visible(self, row_keys) -> np.ndarray:
        """(n,) bool over cleaned-table rows (their molecule keys): visible under this view."""
        row_keys = np.asarray(row_keys, dtype=object)
        return ~np.fromiter((k in self.library_hidden for k in row_keys), bool, len(row_keys))


def panel_views(panel: dict) -> dict[str, View]:
    """The asof and exact views of a frozen panel (panel.load_panel())."""
    keys = {m["molecule_key"] for m in panel["molecules"]}
    aliases = {a for m in panel["molecules"] for a in m["aliases"]}
    answers = frozenset(keys | aliases)
    return {"asof": View("asof", frozenset(keys | set(panel["siblings_hidden"])), answers, int(panel["T"]),
                         frozenset(panel["pre_t_by_connectivity_kept_visible"])),
            "exact": View("exact", frozenset(keys), answers),
            "loo": View("loo", frozenset(), frozenset())}


def own_keys(molecule: dict) -> frozenset:
    """A panel molecule's own keys: its metric key and its aliases (hidden for it under every view)."""
    return frozenset([molecule["molecule_key"], *molecule["aliases"]])


def tier1_class3_view() -> View:
    from benchmark.conditions import alias_keys, molecule_keys
    keys = frozenset(molecule_keys(1))
    return View("t1c3", keys, frozenset(keys | alias_keys(1)))
