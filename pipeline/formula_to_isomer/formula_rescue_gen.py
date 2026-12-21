"""Parent-grounded formula rescue for the Reach generators (Track 2, Deep Research Idea #22).

The Reach generators (`vnp_1step`, `vnp_2step`, `glyco_recomb`, `mmp_edit` parent mode) look for reference
parents only at the query's top-2 formulas. When the formula stage puts the true formula lower, or when the index
holds no other structure of that formula, they cannot reach the answer. This module finds a few more target formulas
for a query and hands ONLY high-evidence parents to the existing generators. It changes nothing for known candidates:
the formula stage, its `ppm` and its `min_share` cut stay as they are, and no database candidate is added.

Two ways to name a target formula `F_target` (`FormulaRescueConfig.mode`):

  (i)  `parent_delta`: `F_target = F_parent + dF`, where the parent is a reference-library molecule with a measured
       spectrum, `dF` is one of the exact deltas a Reach generator already uses, and the mass of `F_target` lies inside
       the formula stage's own windows for the query (each spectrum's neutral mass +- ppm, plus the precision term;
       the same windows the stage enumerates, so `F_target` is always one of the stage's enumerated formulas).
  (ii) `rank_window`: the query's formulas at ranks `rank_lo..rank_hi` of the formula ranking (llr descending, then
       formula_key ascending) among the formulas that still hold a known structure. In a leave-answer-out run the
       caller builds that ranking with the answer deleted (`condition_safe_formula_ranking`), so a formula whose only
       structure is the answer is not in it.

The formulas that Reach already targets (`covered`, its top-2) are never targeted again. A parent is used only when
its modified cosine to one of the query's spectra is `>= min_modcos` with `>= min_matched` matched peaks, its spectrum
is not on the evaluation's hide list, and its key is not an excluded key (in Condition B: the answer). The parent's
key is checked against the excluded keys a second time here, after `find_grounded_parents`.

Every candidate this module emits has `prior = 0.0` and `source = "formula_rescue"`. Placement is not decided here:
the caller admits candidates through the LocalIsomerSpecialist under `kmax <= 2`, never at place 1.

Zero imports from `pipeline.results.*`, `legacy-pipeline/` or torch: safe for offline Kaggle `code.zip`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG

VERSION = "1.0"
SOURCE = "formula_rescue"

MODE_PARENT_DELTA = "parent_delta"
MODE_RANK_WINDOW = "rank_window"
MODE_BOTH = "both"
MODES: tuple[str, ...] = (MODE_PARENT_DELTA, MODE_RANK_WINDOW, MODE_BOTH)

FAMILY_VNP1 = "vnp1"
FAMILY_VNP2 = "vnp2"
FAMILY_GLYCO = "glyco"
FAMILY_MMP = "mmp"
ALL_FAMILIES: tuple[str, ...] = (FAMILY_VNP1, FAMILY_VNP2, FAMILY_GLYCO, FAMILY_MMP)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FormulaRescueConfig:
    """Options of the formula rescue. `enabled=False` makes every entry point a no-op."""

    enabled: bool = False
    mode: str = MODE_PARENT_DELTA
    # Parent evidence (both bounds bind)
    min_modcos: float = 0.68
    min_matched: int = 3
    # The formula stage's windows: the stage's own ppm and precision term (never wider)
    ppm: float = 10.0
    precision: bool = True
    # rank_window (ii): formula ranks, 1-based, inclusive
    rank_lo: int = 3
    rank_hi: int = 8
    # Which generators receive rescued parents
    families: tuple[str, ...] = ALL_FAMILIES
    mmp_top_n_deltas: int = 120
    # Bounds on the work per molecule
    max_parents_per_mol: int = 12
    max_raw_per_family: int = 16
    # Stage-2 budget: the most rescue candidates per molecule handed on (after ordering by parent evidence)
    max_candidates_per_mol: int = 4

    def validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if not (0.0 <= float(self.min_modcos) <= 1.0):
            raise ValueError(f"min_modcos must be in [0, 1], got {self.min_modcos!r}")
        for name, val, lo in (
            ("min_matched", self.min_matched, 1),
            ("rank_lo", self.rank_lo, 1),
            ("rank_hi", self.rank_hi, 1),
            ("mmp_top_n_deltas", self.mmp_top_n_deltas, 0),
            ("max_parents_per_mol", self.max_parents_per_mol, 1),
            ("max_raw_per_family", self.max_raw_per_family, 1),
            ("max_candidates_per_mol", self.max_candidates_per_mol, 0),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < lo:
                raise ValueError(f"{name} must be an integer >= {lo}, got {val!r}")
        if int(self.rank_hi) < int(self.rank_lo):
            raise ValueError(f"rank_hi ({self.rank_hi}) must be >= rank_lo ({self.rank_lo})")
        if int(self.rank_lo) <= 2:
            raise ValueError("rank_lo must be >= 3: ranks 1 and 2 are the formulas Reach already targets")
        if not math.isfinite(float(self.ppm)) or not (0.0 < float(self.ppm) <= 1000.0):
            raise ValueError(f"ppm must be in (0, 1000], got {self.ppm!r}")
        fams = tuple(self.families)
        if not fams or any(f not in ALL_FAMILIES for f in fams) or len(set(fams)) != len(fams):
            raise ValueError(f"families must be distinct members of {ALL_FAMILIES}, got {self.families!r}")


# ---------------------------------------------------------------------------
# Delta families (the exact deltas each existing generator already uses)
# ---------------------------------------------------------------------------

def family_deltas(family: str, *, mmp_lib: Any = None, mmp_top_n_deltas: int = 120) -> tuple[tuple[int, ...], ...]:
    """The exact formula deltas `F_target - F_parent` that one generator family can realise."""
    if family == FAMILY_VNP1:
        return tuple(VNG.UNIQUE_DELTAS)
    if family == FAMILY_VNP2:
        from pipeline.formula_to_isomer import deep_reach_gen as DRG

        return tuple(DRG.TWO_STEP_DELTAS)
    if family == FAMILY_GLYCO:
        from pipeline.formula_to_isomer import glyco_recomb as GR

        return tuple(GR.CONJUGATE_DELTAS)
    if family == FAMILY_MMP:
        if mmp_lib is None:
            return ()
        return tuple(tuple(int(x) for x in d) for d in mmp_lib.nonzero_deltas[: int(mmp_top_n_deltas)])
    raise ValueError(f"unknown family {family!r}")


def delta_mass(delta: Sequence[int]) -> float:
    return float(np.asarray(delta, dtype=np.float64) @ rules.MASSES)


# ---------------------------------------------------------------------------
# (i) parent_delta: target formulas F_parent + dF inside the formula stage's windows
# ---------------------------------------------------------------------------

class ParentFormulaMassIndex:
    """The distinct formulas of the reference parents (`RefParentIndex.unique_fkeys`), sorted by exact mass."""

    def __init__(self, parent_index: Any):
        fk = np.asarray(parent_index.unique_fkeys, dtype=np.uint64)
        if len(fk):
            counts = rules.unpack_keys(fk)
            mass = counts.astype(np.float64) @ rules.MASSES
        else:
            counts = np.zeros((0, len(rules.ELEMENTS)), np.int64)
            mass = np.zeros(0, np.float64)
        order = np.argsort(mass, kind="mergesort")
        self.fkeys = fk[order]
        self.counts = np.asarray(counts, np.int64)[order]
        self.mass = mass[order]

    def __len__(self) -> int:
        return int(len(self.fkeys))

    def in_range(self, lo: float, hi: float) -> np.ndarray:
        """Positions of the parent formulas whose mass lies in [lo, hi)."""
        a = int(np.searchsorted(self.mass, lo, side="left"))
        b = int(np.searchsorted(self.mass, hi, side="left"))
        return np.arange(a, b, dtype=np.int64)


def parent_delta_targets(
    windows_by_mol: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    mass_index: ParentFormulaMassIndex,
    deltas: Sequence[tuple[int, ...]],
    *,
    covered_by_mol: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, list[int]]:
    """Target formulas `F_parent + dF` whose exact mass lies inside one of the molecule's windows `[lo, hi)`.

    `windows_by_mol` maps a molecule to its formula-stage windows (`starts`, `ends`) in neutral mass (Da). A target is
    kept when its counts are within the key layout, it passes `rules.valid`, its mass is inside a window, and it is not
    one of the molecule's covered formulas. The result per molecule is sorted by formula key.
    """
    dl = [tuple(int(x) for x in d) for d in deltas]
    dmass = np.array([delta_mass(d) for d in dl], np.float64)
    darr = np.asarray(dl, np.int64).reshape(-1, len(rules.ELEMENTS))
    out: dict[str, list[int]] = {}
    for mid, (starts, ends) in windows_by_mol.items():
        covered = {int(x) for x in (covered_by_mol.get(str(mid), ()) if covered_by_mol else ())}
        found: set[int] = set()
        st = np.asarray(starts, np.float64)
        en = np.asarray(ends, np.float64)
        for lo, hi in zip(st, en):
            if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
                continue
            for di in range(len(dl)):
                pos = mass_index.in_range(lo - dmass[di], hi - dmass[di])
                if len(pos) == 0:
                    continue
                tc = mass_index.counts[pos] + darr[di]
                ok = (tc >= 0).all(axis=1) & (tc <= rules.KEY_MAX).all(axis=1)
                if not ok.any():
                    continue
                tc = tc[ok]
                ok2 = rules.valid(tc)
                if not ok2.any():
                    continue
                tc = tc[ok2]
                tmass = tc.astype(np.float64) @ rules.MASSES
                inside = np.zeros(len(tc), bool)
                for lo2, hi2 in zip(st, en):
                    inside |= (tmass >= lo2) & (tmass < hi2)
                if not inside.any():
                    continue
                for k in rules.pack_keys(tc[inside]):
                    ki = int(k)
                    if ki not in covered:
                        found.add(ki)
        out[str(mid)] = sorted(found)
    return out


def formula_windows_from_pairs(
    pairs_by_mol: Mapping[str, Sequence[tuple[str, float]]],
    *,
    ppm: float = 10.0,
    precision: bool = True,
    decimals: int | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The formula stage's merged windows for each molecule's `(adduct, precursor m/z)` pairs (`formula.stage.windows_of`)."""
    from pipeline.formula.stage import windows_of

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mid, pairs in pairs_by_mol.items():
        if not pairs:
            out[str(mid)] = (np.zeros(0), np.zeros(0))
            continue
        w = windows_of(list(pairs), ppm, precision, decimals)
        out[str(mid)] = (np.asarray(w.starts, np.float64), np.asarray(w.ends, np.float64))
    return out


def formula_windows_from_stage(formula_out_dir: Any, mol_ids: Sequence[str] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The windows the formula stage itself wrote (`molecules.parquet`: `window_lo`, `window_hi`)."""
    from pathlib import Path

    import pyarrow.parquet as pq

    t = pq.read_table(Path(formula_out_dir) / "molecules.parquet", columns=["molecule_id", "window_lo", "window_hi"]).to_pandas()
    keep = set(str(m) for m in mol_ids) if mol_ids is not None else None
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mid, lo, hi in zip(t["molecule_id"].astype(str), t["window_lo"], t["window_hi"]):
        if keep is not None and mid not in keep:
            continue
        out[mid] = (np.asarray(lo if lo is not None else [], np.float64), np.asarray(hi if hi is not None else [], np.float64))
    return out


# ---------------------------------------------------------------------------
# (ii) rank_window: formula ranks with the deleted keys removed from the index
# ---------------------------------------------------------------------------

def condition_safe_formula_ranking(
    formula_keys: Sequence[int],
    llr: Sequence[float],
    n_entries: Sequence[int],
    n_deleted: Sequence[int] | None = None,
) -> list[int]:
    """One molecule's scored formulas in the formula stage's order (llr descending, then formula_key ascending),
    keeping only those that still hold a known structure once `n_deleted` entries are removed. A formula with a NaN
    llr is not ranked (formula_to_isomer.stage). Pure function."""
    fk = np.asarray(formula_keys, np.uint64)
    ll = np.asarray(llr, np.float64)
    n = np.asarray(n_entries, np.int64)
    nd = np.zeros(len(n), np.int64) if n_deleted is None else np.asarray(n_deleted, np.int64)
    keep = np.isfinite(ll) & ((n - nd) > 0)
    fk, ll = fk[keep], ll[keep]
    order = np.lexsort((fk, -ll))
    return [int(x) for x in fk[order]]


def rank_window_targets(
    ranking_by_mol: Mapping[str, Sequence[int]],
    *,
    rank_lo: int = 3,
    rank_hi: int = 8,
    covered_by_mol: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, list[int]]:
    """The formulas at ranks `rank_lo..rank_hi` (1-based, inclusive) of each molecule's ranking, minus covered ones."""
    out: dict[str, list[int]] = {}
    for mid, ranking in ranking_by_mol.items():
        covered = {int(x) for x in (covered_by_mol.get(str(mid), ()) if covered_by_mol else ())}
        sel = [int(f) for f in list(ranking)[int(rank_lo) - 1 : int(rank_hi)]]
        out[str(mid)] = [f for f in sel if f not in covered]
    return out


# ---------------------------------------------------------------------------
# Parent grounding with the evidence bounds and the leak guard
# ---------------------------------------------------------------------------

def find_rescue_parents(
    mol_ids: Sequence[str],
    targets_by_mol: Mapping[str, Sequence[int]],
    spectra: Mapping[str, Any],
    ref: Any,
    parent_index: Any,
    deltas: Sequence[tuple[int, ...]],
    *,
    hidden: np.ndarray | None = None,
    excluded_parent_keys_by_mol: Mapping[str, set[str]] | None = None,
    min_modcos: float = 0.68,
    min_matched: int = 3,
    max_parents_per_mol: int = 12,
    finder: Callable[..., tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Reference parents of the target formulas that pass both evidence bounds.

    Delegates to `virtual_np_grounded.find_grounded_parents` (which honours `hidden` and the excluded keys), then
    keeps a parent only when `modcos >= min_modcos`, `n_matched >= min_matched`, and its key is not excluded for the
    molecule (checked again here). Returns `(parents_by_mol, stats)`; `stats` counts every parent the second check
    removed (`n_excluded_parent_dropped`, which must stay 0 when the finder honours its own arguments).
    """
    find = VNG.find_grounded_parents if finder is None else finder
    if not deltas:
        return {str(m): [] for m in mol_ids}, {"n_parents": 0, "n_excluded_parent_dropped": 0, "n_below_bounds_dropped": 0}
    raw, st = find(
        mol_ids,
        {str(m): list(targets_by_mol.get(str(m), ())) for m in mol_ids},
        spectra,
        ref,
        parent_index,
        hidden=hidden,
        excluded_parent_keys_by_mol=excluded_parent_keys_by_mol,
        deltas=tuple(deltas),
        max_parents_per_mol=int(max_parents_per_mol),
        min_modcos=float(min_modcos),
        min_matched_peaks=int(min_matched),
    )
    out: dict[str, list[dict[str, Any]]] = {}
    n_excl = 0
    n_bounds = 0
    n_kept = 0
    for mid in mol_ids:
        m = str(mid)
        excl = set(excluded_parent_keys_by_mol.get(m, ())) if excluded_parent_keys_by_mol else set()
        tset = {int(x) for x in targets_by_mol.get(m, ())}
        kept = []
        for p in raw.get(m, ()):
            if str(p["parent_key"]) in excl:
                n_excl += 1
                continue
            if float(p["modcos"]) < float(min_modcos) or int(p["n_matched"]) < int(min_matched):
                n_bounds += 1
                continue
            if int(p["target_fkey"]) not in tset:
                n_bounds += 1
                continue
            kept.append(dict(p))
        out[m] = kept
        n_kept += len(kept)
    stats = dict(st) if isinstance(st, Mapping) else {}
    stats.update({"n_parents": int(n_kept), "n_excluded_parent_dropped": int(n_excl), "n_below_bounds_dropped": int(n_bounds)})
    return out, stats


# ---------------------------------------------------------------------------
# Generation through the existing generators
# ---------------------------------------------------------------------------

def _to_mmp_parents(parents_by_mol: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    return {
        str(m): [
            {
                "parent_key": str(p["parent_key"]),
                "parent_smiles": str(p["parent_smiles"]),
                "target_formula_key": int(p["target_fkey"]),
                "delta": tuple(int(x) for x in p["delta"]),
                "parent_modcos": round(float(p["modcos"]), 4),
                "matched_peaks": int(p["n_matched"]),
            }
            for p in plist
        ]
        for m, plist in parents_by_mol.items()
    }


def generate_family_candidates(
    family: str,
    parents_by_mol: Mapping[str, list[dict[str, Any]]],
    idx: Any,
    *,
    deleted_keys_by_mol: Mapping[str, set[str]] | None = None,
    mmp_lib: Any = None,
    ms2_evidence_by_mol: Mapping[str, Mapping[tuple[int, ...], float]] | None = None,
    max_raw_per_family: int = 16,
    processes: int = 1,
) -> dict[str, list[dict[str, Any]]]:
    """Hand one family's rescued parents to that family's own generator. Every row gets the parent's evidence."""
    if not any(parents_by_mol.values()):
        return {str(m): [] for m in parents_by_mol}
    pmod = {str(m): {str(p["parent_key"]): (float(p["modcos"]), int(p["n_matched"])) for p in plist} for m, plist in parents_by_mol.items()}
    if family == FAMILY_VNP1:
        rows, _ = VNG.generate_grounded_virtual_candidates(
            parents_by_mol, idx, deleted_keys_by_mol=deleted_keys_by_mol, max_virtual_per_mol=int(max_raw_per_family), processes=int(processes),
        )
    elif family == FAMILY_VNP2:
        from pipeline.formula_to_isomer import deep_reach_gen as DRG

        rows, _ = DRG.generate_grounded_2step_candidates(
            parents_by_mol, idx, deleted_keys_by_mol=deleted_keys_by_mol, max_virtual_per_mol=int(max_raw_per_family), processes=int(processes),
        )
    elif family == FAMILY_GLYCO:
        from pipeline.formula_to_isomer import glyco_recomb as GR

        rows, _ = GR.generate_conjugate_recomb_candidates(
            parents_by_mol, idx, ms2_evidence_by_mol=ms2_evidence_by_mol, deleted_keys_by_mol=deleted_keys_by_mol,
            max_virtual_per_mol=int(max_raw_per_family), processes=int(processes),
        )
    elif family == FAMILY_MMP:
        from pipeline.formula_to_isomer import mmp_edit_gen as MEG

        if mmp_lib is None:
            return {str(m): [] for m in parents_by_mol}
        rows, _ = MEG.generate_mmp_parent_edits(
            _to_mmp_parents(parents_by_mol), idx, mmp_lib, deleted_keys_by_mol=deleted_keys_by_mol,
            max_candidates_per_mol=int(max_raw_per_family), max_products_per_parent=8,
        )
    else:
        raise ValueError(f"unknown family {family!r}")

    out: dict[str, list[dict[str, Any]]] = {}
    for m in parents_by_mol:
        mm = str(m)
        conv = []
        for r in rows.get(mm, ()):
            pk = str(r.get("best_parent_key") or r.get("parent_key") or "")
            mc, nm = pmod.get(mm, {}).get(pk, (float(r.get("parent_modcos", 0.0) or 0.0), int(r.get("parent_n_matched", 0) or 0)))
            conv.append({
                "molecule_id": mm,
                "key": str(r["key"]),
                "smiles": str(r["smiles"]),
                "formula_key": int(r["formula_key"]),
                "family": family,
                "parent_key": pk,
                "parent_modcos": float(mc),
                "parent_n_matched": int(nm),
                "n_routes": int(r.get("n_routes", 1) or 1),
                "best_reaction": str(r.get("best_reaction") or r.get("mmp_tx") or ""),
            })
        out[mm] = conv
    return out


def merge_and_cap(
    mol_ids: Sequence[str],
    family_rows: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    *,
    max_candidates_per_mol: int | None = None,
    exclude_keys_by_mol: Mapping[str, set[str]] | None = None,
    target_mode_by_mol: Mapping[str, Mapping[int, str]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Merge the families' rows per molecule by key, order by parent evidence, and cap.

    Order: parent modcos descending, matched peaks descending, number of families descending, routes descending,
    key ascending (deterministic). `exclude_keys_by_mol` drops keys another source already holds. Every row gets
    `prior = 0.0` and `source = "formula_rescue"`.
    """
    out: dict[str, list[dict[str, Any]]] = {}
    for mid in mol_ids:
        m = str(mid)
        excl = exclude_keys_by_mol.get(m, set()) if exclude_keys_by_mol else set()
        agg: dict[str, dict[str, Any]] = {}
        for fam in ALL_FAMILIES:
            for r in family_rows.get(fam, {}).get(m, ()):
                k = str(r["key"])
                if not k or k in excl:
                    continue
                rec = agg.get(k)
                if rec is None:
                    rec = dict(r)
                    rec["families"] = [fam]
                    agg[k] = rec
                else:
                    if fam not in rec["families"]:
                        rec["families"].append(fam)
                    rec["n_routes"] = int(rec.get("n_routes", 1)) + int(r.get("n_routes", 1))
                    if (float(r["parent_modcos"]), int(r["parent_n_matched"])) > (float(rec["parent_modcos"]), int(rec["parent_n_matched"])):
                        for f in ("parent_key", "parent_modcos", "parent_n_matched", "best_reaction", "family"):
                            rec[f] = r[f]
        rows = list(agg.values())
        rows.sort(key=lambda r: (-float(r["parent_modcos"]), -int(r["parent_n_matched"]), -len(r["families"]), -int(r.get("n_routes", 1)), str(r["key"])))
        if max_candidates_per_mol is not None:
            rows = rows[: int(max_candidates_per_mol)]
        tmode = target_mode_by_mol.get(m, {}) if target_mode_by_mol else {}
        for r in rows:
            r["prior"] = 0.0
            r["source"] = SOURCE
            r["rescue_mode"] = str(tmode.get(int(r["formula_key"]), ""))
        out[m] = rows
    return out


# ---------------------------------------------------------------------------
# One call for Stage 1
# ---------------------------------------------------------------------------

def run_formula_rescue_stage1(
    mol_ids: Sequence[str],
    spectra: Mapping[str, Any],
    ref: Any,
    parent_index: Any,
    idx: Any,
    cfg: FormulaRescueConfig,
    *,
    windows_by_mol: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None = None,
    ranking_by_mol: Mapping[str, Sequence[int]] | None = None,
    covered_by_mol: Mapping[str, Sequence[int]] | None = None,
    hidden: np.ndarray | None = None,
    excluded_parent_keys_by_mol: Mapping[str, set[str]] | None = None,
    deleted_keys_by_mol: Mapping[str, set[str]] | None = None,
    mass_index: ParentFormulaMassIndex | None = None,
    mmp_lib: Any = None,
    ms2_evidence_by_mol: Mapping[str, Mapping[tuple[int, ...], float]] | None = None,
    exclude_keys_by_mol: Mapping[str, set[str]] | None = None,
    processes: int = 1,
    finder: Callable[..., Any] | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Stage-1 formula rescue: targets, grounded parents, the families' generators, merge and cap.

    Condition A (production): `deleted_keys_by_mol=None`; Condition B (leave-answer-out): `deleted_keys_by_mol` and
    `excluded_parent_keys_by_mol` hold the answer's keys, `hidden` the mode's hide list, and `ranking_by_mol` the
    ranking with the answer deleted. With `cfg.enabled=False` it returns empty pools and does no work.
    """
    t0 = time.time()
    mols = [str(m) for m in mol_ids]
    empty = {m: [] for m in mols}
    if not cfg.enabled:
        return empty, {"enabled": False, "n_candidates": 0}
    cfg.validate()

    tmode: dict[str, dict[int, str]] = {m: {} for m in mols}
    rw_targets: dict[str, list[int]] = {m: [] for m in mols}
    if cfg.mode in (MODE_RANK_WINDOW, MODE_BOTH):
        if ranking_by_mol is None:
            raise ValueError("rank_window needs ranking_by_mol")
        rw_targets = rank_window_targets({m: ranking_by_mol.get(m, ()) for m in mols}, rank_lo=cfg.rank_lo, rank_hi=cfg.rank_hi, covered_by_mol=covered_by_mol)
        for m, fl in rw_targets.items():
            for f in fl:
                tmode[m][int(f)] = MODE_RANK_WINDOW

    # Each family searches its own targets: the rank window's formulas, and the formulas its own deltas reach from a
    # parent formula (parent_delta). Searching one family's targets with another family's deltas would only cost time.
    fam_deltas = {f: family_deltas(f, mmp_lib=mmp_lib, mmp_top_n_deltas=cfg.mmp_top_n_deltas) for f in cfg.families}
    fam_targets: dict[str, dict[str, list[int]]] = {}
    if cfg.mode in (MODE_PARENT_DELTA, MODE_BOTH):
        if windows_by_mol is None:
            raise ValueError("parent_delta needs windows_by_mol")
        if mass_index is None:
            mass_index = ParentFormulaMassIndex(parent_index)
    for fam in cfg.families:
        tl: dict[str, set[int]] = {m: set(rw_targets.get(m, ())) for m in mols}
        if cfg.mode in (MODE_PARENT_DELTA, MODE_BOTH) and fam_deltas[fam]:
            pdt = parent_delta_targets({m: windows_by_mol.get(m, ((), ())) for m in mols}, mass_index, fam_deltas[fam], covered_by_mol=covered_by_mol)
            for m, fl in pdt.items():
                for f in fl:
                    fi = int(f)
                    if fi not in tl[m]:
                        tl[m].add(fi)
                    prev = tmode[m].get(fi)
                    if prev is None:
                        tmode[m][fi] = MODE_PARENT_DELTA
                    elif prev == MODE_RANK_WINDOW:
                        tmode[m][fi] = MODE_BOTH
        fam_targets[fam] = {m: sorted(tl[m]) for m in mols}

    all_targets = {m: sorted({f for fam in cfg.families for f in fam_targets[fam][m]}) for m in mols}
    stats: dict[str, Any] = {
        "enabled": True,
        "config": asdict(cfg),
        "n_molecules": len(mols),
        "n_targets": int(sum(len(v) for v in all_targets.values())),
        "molecules_with_targets": int(sum(1 for v in all_targets.values() if v)),
        "families": {},
    }
    fam_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    total_excl_dropped = 0
    for fam in cfg.families:
        dl = fam_deltas[fam]
        if not dl:
            fam_rows[fam] = {m: [] for m in mols}
            continue
        parents, pst = find_rescue_parents(
            mols, fam_targets[fam], spectra, ref, parent_index, dl,
            hidden=hidden, excluded_parent_keys_by_mol=excluded_parent_keys_by_mol,
            min_modcos=cfg.min_modcos, min_matched=cfg.min_matched, max_parents_per_mol=cfg.max_parents_per_mol, finder=finder,
        )
        total_excl_dropped += int(pst.get("n_excluded_parent_dropped", 0))
        fam_rows[fam] = generate_family_candidates(
            fam, parents, idx, deleted_keys_by_mol=deleted_keys_by_mol, mmp_lib=mmp_lib,
            ms2_evidence_by_mol=ms2_evidence_by_mol, max_raw_per_family=cfg.max_raw_per_family, processes=processes,
        )
        stats["families"][fam] = {
            "n_deltas": len(dl),
            "n_targets": int(sum(len(v) for v in fam_targets[fam].values())),
            "n_parents": int(pst.get("n_parents", 0)),
            "molecules_with_parent": int(sum(1 for v in parents.values() if v)),
            "reference_pairs_hidden": int(pst.get("reference_pairs_hidden", 0)),
            "n_excluded_parent_dropped": int(pst.get("n_excluded_parent_dropped", 0)),
            "n_raw_candidates": int(sum(len(v) for v in fam_rows[fam].values())),
        }
        if log is not None:
            log(f"    formula_rescue[{fam}]: {stats['families'][fam]}")
    merged = merge_and_cap(
        mols, fam_rows, max_candidates_per_mol=cfg.max_candidates_per_mol, exclude_keys_by_mol=exclude_keys_by_mol, target_mode_by_mol=tmode,
    )
    stats["n_excluded_parent_dropped"] = int(total_excl_dropped)
    stats["n_candidates"] = int(sum(len(v) for v in merged.values()))
    stats["molecules_with_candidates"] = int(sum(1 for v in merged.values() if v))
    stats["seconds"] = round(time.time() - t0, 2)
    return merged, stats


def merge_rescue_into_pool(
    base_pool: Mapping[str, Sequence[Mapping[str, Any]]],
    rescue_pool: Mapping[str, Sequence[Mapping[str, Any]]],
    cfg: FormulaRescueConfig,
) -> dict[str, list[dict[str, Any]]]:
    """Append rescue candidates to a Reach Stage-1 pool, skipping keys the pool already holds.

    With `cfg.enabled=False` the result equals `base_pool` exactly (same rows, same order, unchanged dicts).
    """
    out = {str(m): [dict(r) for r in rows] for m, rows in base_pool.items()}
    if not cfg.enabled:
        return out
    for m, rows in rescue_pool.items():
        mm = str(m)
        have = {str(r["key"]) for r in out.get(mm, [])}
        lst = out.setdefault(mm, [])
        for r in rows:
            k = str(r["key"])
            if k in have:
                continue
            have.add(k)
            rc = dict(r)
            rc["prior"] = 0.0
            rc["source"] = SOURCE
            lst.append(rc)
    return out
