"""Zero-MRR "explanatory power x orthogonality" scorecard for new candidate signals (task S0-0).

The scorecard asks two questions about a new per-candidate score S, on dev04 folds 0-4 only:

  1. Does S separate the true structure from its same-formula isomers? (Axis A: out-of-fold same-formula conditional
     log-loss, close-isomer pairwise AUC, and three purity controls P1-P3.)
  2. Does S add evidence beyond everything the pipeline already has? (Axis C, the only decisive gate: the paired
     per-molecule gain in out-of-fold same-formula conditional log-loss, dNLL_perp, over the frozen basis B_full, which
     is the union of a linear conditional logit over B_full and a nested-out-of-fold nonlinear basis-only scorer, with
     the database prior as a fixed offset; plus 20 matched-variance knockoffs.)

Axis B (error agreement, nonlinear unexplained variance, channel replacement, effective rank, clone-adjusted error
rescue) is descriptive only.

No rank-cutoff statistic of any kind is computed in this module, and nothing here reads a locked external-check file: every read goes through `OpenedPathManifest`, which refuses such paths and records
each file actually opened with its size and SHA-256.

Reusable API (for S0-1..S0-4 and Stage 1):

  load_dev04_universe(population="sel", exclude_inspected=True) -> Universe
  split_sel_conf(frame) / is_s_sel(component_id)
  evaluate_signal(universe_or_scorecard, signal, ...) -> JSON-able dict
  build_compat_null_donors(universe) / build_twin_swap_pairs(universe) / twin_scores_from_rows(universe, values)
  is_probable_tautomer_pair(smi_a, smi_b) / classify_edit_deterministic(smi_a, smi_b)
  conditional_logit_fit / conditional_logit_nll / within_set_rank_normal / cluster_bootstrap_ci / holm_bonferroni

A signal is either a DataFrame keyed on KEY_COLS with a float column `score` (higher = more likely the answer), or a
callable `signal(outer_fold, train_rows, test_rows) -> (train_score, test_score)` that returns inner-out-of-fold
scores for the outer-train rows; it is called once per outer fold.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import optimize, special, stats

from pipeline.paths import INPUTS, OUT

SCHEMA_VERSION = "orth_scorecard/v1"
KEY_COLS: tuple[str, ...] = ("dataset", "molecule_id", "key", "orig_row")
DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
DEV_DATASET_HASHES: dict[str, str] = {
    "enveda_natural_products": "3a087f5cd97bb869",
    "timsbench_plant_standards": "8b1bbda511116c24",
    "public_natural_products": "f242d50756e10c63",
    "gnps_timstof_stress": "39e5eb4ccb6b1cca",
}
DATASET_SHORT = {
    "enveda_natural_products": "enveda_0_4",
    "timsbench_plant_standards": "timsbench",
    "public_natural_products": "public_np_0_4",
    "gnps_timstof_stress": "gnps_0_4",
}
DEV_FOLDS: tuple[str, ...] = ("0", "1", "2", "3", "4")
SPLIT_SALT = "orth_split_v1"
SEL_FRACTION = 0.70
INSPECTED_ENVEDA_MOLS: frozenset[str] = frozenset({
    "ev-083fcd23cc8c93a5", "ev-310ea49e40a7b5f5", "ev-5ecad5c0ef007346", "ev-680e20d354e0c5c1",
    "ev-79a6d17846ae643c", "ev-3cc18bc9deb71d44", "ev-2380823eb4c738cc", "ev-36e3ca9f1118757a",
})
LOCKED_PATH_TOKENS: tuple[str, ...] = ("casmi", "sealed_1_3")
NP_EQ_DATASETS: tuple[str, str] = ("enveda_natural_products", "public_natural_products")
REGISTRY_PATH = Path(__file__).resolve().with_name("basis_registry.json")
QUERY_TIER = "up_to_3_spectra"
CLOSE_TANIMOTO = 0.50
NULL_DONOR_MAX_DMASS = 15.0
NULL_DONOR_R = 5
TWIN_MIN_SUPPORT = 20

# Stage 0 thresholds (research plan section 2.4); recorded in every output so a reader sees what was applied.
GATE_STAGE0 = {
    "b_full_np_eq_min": 0.003,
    "b_spec_np_eq_min": 0.008,
    "gnps_min": -0.002,
    "knockoff_quantile": 0.95,
}


# ----------------------------------------------------------------------------- opened-path audit


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def path_is_locked(path: str | Path) -> bool:
    """True if `path` (as given or resolved) names a CASMI or sealed_1_3 file or directory (case-insensitive)."""
    raw = str(path).lower()
    try:
        res = str(Path(path).expanduser().resolve()).lower()
    except OSError:
        res = raw
    return any(tok in raw or tok in res for tok in LOCKED_PATH_TOKENS)


class OpenedPathManifest:
    """Instrumented reader: refuses locked paths and records every file it actually opens (path, bytes, SHA-256).

    `allowed_roots`, when given, also refuses any file outside those directories. The audit counts in `to_json()` are
    computed from the recorded paths, never written as constants.
    """

    def __init__(self, allowed_roots: Iterable[str | Path] | None = None) -> None:
        self.allowed_roots = None if allowed_roots is None else [Path(r).expanduser().resolve() for r in allowed_roots]
        self.entries: dict[str, dict[str, Any]] = {}
        self.refused: list[str] = []
        self.reads: list[dict[str, Any]] = []

    def check(self, path: str | Path) -> Path:
        if path_is_locked(path):
            self.refused.append(str(path))
            raise PermissionError(f"orthogonal_scorecard lock: refused locked path {str(path)!r}")
        p = Path(path).expanduser().resolve()
        if self.allowed_roots is not None and not any(p == r or r in p.parents for r in self.allowed_roots):
            self.refused.append(str(path))
            raise PermissionError(f"orthogonal_scorecard lock: {str(p)!r} is outside the allowlisted roots")
        return p

    def _record(self, p: Path, kind: str, detail: Mapping[str, Any] | None = None) -> None:
        key = str(p)
        if key not in self.entries:
            st = p.stat()
            self.entries[key] = {"path": key, "bytes": int(st.st_size), "sha256": _sha256_file(p)}
        self.reads.append({"path": key, "kind": kind, **(dict(detail) if detail else {})})

    def read_parquet(
        self,
        path: str | Path,
        columns: Sequence[str] | None = None,
        filters: Any = None,
    ) -> pd.DataFrame:
        p = self.check(path)
        table = pq.read_table(p, columns=list(columns) if columns is not None else None, filters=filters)
        self._record(p, "parquet", {"rows_returned": int(table.num_rows), "filtered": filters is not None})
        return table.to_pandas()

    def parquet_columns(self, path: str | Path) -> list[str]:
        p = self.check(path)
        names = list(pq.ParquetFile(p).schema_arrow.names)
        self._record(p, "parquet_schema")
        return names

    def read_json(self, path: str | Path) -> Any:
        p = self.check(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        self._record(p, "json")
        return data

    def to_json(self) -> dict[str, Any]:
        paths = sorted(self.entries)
        return {
            "n_files_opened": len(paths),
            "n_reads": len(self.reads),
            "n_locked_paths_opened": sum(1 for p in paths if path_is_locked(p)),
            "n_casmi_paths_opened": sum(1 for p in paths if "casmi" in p.lower()),
            "n_sealed_1_3_paths_opened": sum(1 for p in paths if "sealed_1_3" in p.lower()),
            "refused_attempts": list(self.refused),
            "files": [self.entries[p] for p in paths],
        }


# ----------------------------------------------------------------------------- split


def split_value(component_id: str) -> float:
    digest = hashlib.sha256(f"{SPLIT_SALT}|{component_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def is_s_sel(component_id: str) -> bool:
    """The 70% selection split, hashed on the raw global component_id (no dataset prefix, `g_` kept)."""
    return split_value(str(component_id)) < SEL_FRACTION


def split_sel_conf(frame: pd.DataFrame) -> pd.DataFrame:
    """Add `split` ("sel"/"conf"), `inspected` and `confirmatory_eligible` to a frame with component_id (+ molecule_id)."""
    out = frame.copy()
    out["split"] = np.where([is_s_sel(c) for c in out["component_id"].astype(str)], "sel", "conf")
    if "molecule_id" in out.columns:
        out["inspected"] = out["molecule_id"].astype(str).isin(INSPECTED_ENVEDA_MOLS).to_numpy()
    else:
        out["inspected"] = False
    out["confirmatory_eligible"] = (out["split"] == "conf") & ~out["inspected"]
    return out


# ----------------------------------------------------------------------------- registry


def load_registry(path: str | Path | None = None, manifest: OpenedPathManifest | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else REGISTRY_PATH
    reg = manifest.read_json(p) if manifest is not None else json.loads(p.read_text(encoding="utf-8"))
    if reg.get("schema_version") != "orth_basis_registry/v1":
        raise ValueError(f"unknown basis registry schema {reg.get('schema_version')!r}")
    return reg


def registry_channels(reg: Mapping[str, Any], *, include_controls: bool = True) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for section in ("channels", "additional_channels") + (("controls",) if include_controls else ()):
        for name, spec in (reg.get(section) or {}).items():
            if name in out:
                raise ValueError(f"channel {name!r} registered twice in the basis registry")
            out[name] = {**spec, "section": section}
    return out


def basis_members(reg: Mapping[str, Any], basis: str, *, exclude: Iterable[str] = ()) -> list[str]:
    """Channels of `basis` (B_full / B_spec / B_neural), excluding the frozen-offset prior and `exclude`."""
    ex = set(exclude)
    chans = registry_channels(reg, include_controls=False)
    return [n for n, s in chans.items() if basis in s.get("bases", ()) and s.get("role") != "frozen_offset" and n not in ex]


def basis_offset(reg: Mapping[str, Any], basis: str) -> str | None:
    chans = registry_channels(reg, include_controls=False)
    offs = [n for n, s in chans.items() if basis in s.get("bases", ()) and s.get("role") == "frozen_offset"]
    if len(offs) > 1:
        raise ValueError(f"basis {basis} has more than one frozen offset: {offs}")
    return offs[0] if offs else None


# ----------------------------------------------------------------------------- universe


@dataclass
class Universe:
    """Same-formula choice sets (K_sameF >= 2, answer in shortlist) of dev04 folds 0-4.

    `rows` is sorted so that each molecule's set is contiguous; `group_ptr[i]:group_ptr[i+1]` are the rows of molecule
    `molecules.iloc[i]`, and `answer_idx[i]` is the global row index of its answer.
    """

    rows: pd.DataFrame
    molecules: pd.DataFrame
    channels: list[str]
    registry: dict[str, Any]
    population: str
    manifest: OpenedPathManifest | None = None
    cross_rows: pd.DataFrame | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._index()

    def _index(self) -> None:
        r = self.rows
        mol_key = r["dataset"].astype(str) + "|" + r["molecule_id"].astype(str)
        change = np.r_[True, mol_key.to_numpy()[1:] != mol_key.to_numpy()[:-1]]
        starts = np.flatnonzero(change)
        self.group_ptr = np.r_[starts, len(r)].astype(np.int64)
        self.row_group = np.repeat(np.arange(len(starts)), np.diff(self.group_ptr))
        uniq = mol_key.to_numpy()[starts]
        mk = (self.molecules["dataset"].astype(str) + "|" + self.molecules["molecule_id"].astype(str)).to_numpy()
        if len(uniq) != len(mk) or not (uniq == mk).all():
            raise ValueError("Universe.molecules is not aligned with the row groups")
        if len(set(uniq.tolist())) != len(uniq):
            raise ValueError("Universe.rows is not grouped contiguously by molecule")
        ans = r["is_answer"].to_numpy(dtype=bool)
        n_ans = np.add.reduceat(ans.astype(np.int64), starts) if len(r) else np.zeros(0, np.int64)
        if (n_ans != 1).any():
            raise ValueError("every same-formula set must hold exactly one answer")
        self.answer_idx = np.flatnonzero(ans)
        self.set_size = np.diff(self.group_ptr)
        self.mol_fold = self.molecules["fold"].astype(str).to_numpy()
        self.row_fold = self.mol_fold[self.row_group]
        for col in ("fold", "component_id", "scaffold_group_id"):
            if col not in self.rows.columns and col in self.molecules.columns:
                self.rows[col] = self.molecules[col].astype(str).to_numpy()[self.row_group]
        self.mol_dataset = self.molecules["dataset"].astype(str).to_numpy()

    @property
    def n_molecules(self) -> int:
        return len(self.molecules)

    def restrict(self, population: str | None) -> "Universe":
        """Sub-universe: "sel", "conf" (confirmatory: conf minus the inspected molecules), "all"/None (unchanged)."""
        if population in (None, "all", self.population):
            return self
        m = self.molecules
        if population == "sel":
            keep = (m["split"] == "sel") & ~m["inspected"]
        elif population == "conf":
            keep = (m["split"] == "conf") & ~m["inspected"]
        else:
            raise ValueError(f"unknown population {population!r}")
        return self.subset(keep.to_numpy(), population)

    def subset(self, mol_keep: np.ndarray, population: str) -> "Universe":
        mol_keep = np.asarray(mol_keep, dtype=bool)
        row_keep = mol_keep[self.row_group]
        mols = self.molecules[mol_keep].reset_index(drop=True)
        cross = None
        if self.cross_rows is not None:
            keys = set(zip(mols["dataset"], mols["molecule_id"]))
            cm = [(d, i) in keys for d, i in zip(self.cross_rows["dataset"], self.cross_rows["molecule_id"])]
            cross = self.cross_rows[np.asarray(cm, dtype=bool)].reset_index(drop=True)
        return Universe(
            rows=self.rows[row_keep].reset_index(drop=True),
            molecules=mols,
            channels=list(self.channels),
            registry=self.registry,
            population=population,
            manifest=self.manifest,
            cross_rows=cross,
            provenance=dict(self.provenance),
        )

    def align(self, frame: pd.DataFrame, column: str = "score", *, rows: pd.DataFrame | None = None) -> np.ndarray:
        """Align a KEY_COLS-keyed frame onto `rows` (default: the same-formula rows) by exact keys; missing -> NaN."""
        target = self.rows if rows is None else rows
        missing = [c for c in KEY_COLS if c not in frame.columns]
        if missing:
            raise ValueError(f"signal frame lacks key columns {missing}")
        f = frame[list(KEY_COLS) + [column]].copy()
        f["orig_row"] = f["orig_row"].astype(np.int64)
        for c in ("dataset", "molecule_id", "key"):
            f[c] = f[c].astype(str)
        if f.duplicated(list(KEY_COLS)).any():
            raise ValueError("signal frame has duplicate keys")
        t = target[list(KEY_COLS)].copy()
        t["orig_row"] = t["orig_row"].astype(np.int64)
        for c in ("dataset", "molecule_id", "key"):
            t[c] = t[c].astype(str)
        merged = t.merge(f, on=list(KEY_COLS), how="left", validate="one_to_one")
        return merged[column].to_numpy(dtype=np.float64)

    def group_of(self, dataset: str, molecule_id: str) -> int:
        if not hasattr(self, "_gmap"):
            self._gmap = {(d, i): k for k, (d, i) in enumerate(zip(self.mol_dataset, self.molecules["molecule_id"].astype(str)))}
        return self._gmap[(dataset, molecule_id)]


def _primary_adduct_class(adducts: Sequence[str]) -> str:
    vals = [str(a) for a in adducts if a is not None and str(a) not in ("", "nan", "None")]
    if not vals:
        return "unknown"
    counts = pd.Series(vals).value_counts()
    top = sorted(counts[counts == counts.max()].index.tolist())[0]
    table = {
        "[M+H]+": "protonated",
        "[M-H]-": "deprotonated",
        "[M+Na]+": "alkali",
        "[M+K]+": "alkali",
        "[M+NH4]+": "ammonium",
    }
    if top in table:
        return table[top]
    return "other_pos" if top.endswith("+") else ("other_neg" if top.endswith("-") else "unknown")


def _spectrum_ce_kind(orig: Any, ev: Any) -> str:
    n_ev = 0
    if isinstance(ev, (list, tuple, np.ndarray)):
        vals = [float(x) for x in ev if x is not None and np.isfinite(float(x))]
        n_ev = len(set(round(v, 3) for v in vals))
    elif ev is not None and not (isinstance(ev, float) and not np.isfinite(ev)):
        n_ev = 1
    s = "" if orig is None or (isinstance(orig, float) and not np.isfinite(orig)) else str(orig).strip()
    nums = []
    for tok in s.replace(";", " ").replace(",", " ").replace("/", " ").replace("-", " ").split():
        try:
            nums.append(float(tok))
        except ValueError:
            pass
    if n_ev > 1 or len(set(nums)) > 1 or "stepped" in s.lower():
        return "stepped"
    if n_ev == 1 or len(nums) == 1:
        return "single"
    return "missing"


def molecule_ce_kind(origs: Sequence[Any], evs: Sequence[Any]) -> str:
    kinds = {_spectrum_ce_kind(o, e) for o, e in zip(origs, evs)}
    if "stepped" in kinds:
        return "stepped"
    if "single" in kinds:
        return "single"
    return "missing"


def _n_outside_dev_folds(folds: pd.Series) -> int:
    """Rows whose fold is not one of the dev folds 0-4 (the external check fold included); must always be 0."""
    return int((~folds.astype(str).isin(DEV_FOLDS)).sum())


def _dnf_filters(ids_by_ds: Mapping[str, Sequence[str]], extra: Sequence[tuple] = ()) -> list[list[tuple]]:
    out = []
    for ds, ids in ids_by_ds.items():
        if ids:
            out.append([("dataset", "==", ds), ("molecule_id", "in", list(ids)), *extra])
    if not out:
        raise ValueError("no molecules to read")
    return out


def load_dev04_universe(
    *,
    population: str = "sel",
    exclude_inspected: bool = True,
    manifest: OpenedPathManifest | None = None,
    registry_path: str | Path | None = None,
    inputs_root: str | Path | None = None,
    include_cross_formula: bool = False,
    include_controls: bool = True,
    max_molecules_per_dataset: int | None = None,
) -> Universe:
    """Load the same-formula dev04 universe with read-time predicate filters.

    `population="sel"` reads the split metadata first and filters every later read to S_sel molecule ids, so no S_conf
    row is ever loaded. `population="all"` loads both splits (only for the frozen confirmation stage).
    `max_molecules_per_dataset` keeps the first N molecule ids of each dataset (sorted), for smoke runs only.
    """
    if population not in ("sel", "all"):
        raise ValueError("population must be 'sel' or 'all' at load time (use Universe.restrict('conf') later)")
    t0 = time.time()
    root = Path(inputs_root).expanduser().resolve() if inputs_root is not None else INPUTS
    cube = root / "dev04_cube"
    reg_p = Path(registry_path) if registry_path is not None else REGISTRY_PATH
    allowed = [cube, reg_p.resolve()] + [root / "evaluation" / ds / h for ds, h in DEV_DATASET_HASHES.items()]
    if manifest is None:
        manifest = OpenedPathManifest()
    reg = load_registry(reg_p, manifest)
    chans = registry_channels(reg, include_controls=include_controls)
    for name, spec in chans.items():
        if spec["source"] == "inputs_file":
            allowed.append((root / spec["path"]).resolve())
        elif spec["source"] == "worktree_file":
            allowed.append((OUT / spec["path"]).resolve())
        elif spec["source"] not in ("cube", "base"):
            raise ValueError(f"channel {name!r}: unknown source {spec['source']!r}")
    if manifest.allowed_roots is None:
        manifest.allowed_roots = [Path(a).resolve() for a in allowed]

    # 1. split metadata first (ids only), then the split, then every later read filtered to the kept ids.
    split_frames = []
    for ds in DEV_DATASETS:
        sp = manifest.read_parquet(
            root / "evaluation" / ds / DEV_DATASET_HASHES[ds] / "splits.parquet",
            columns=["case_id", "component_id", "scaffold_group_id", "fold"],
            filters=[("fold", "in", list(DEV_FOLDS))],
        )
        sp = sp.rename(columns={"case_id": "molecule_id", "fold": "split_fold"})
        sp["dataset"] = ds
        split_frames.append(sp)
    splits = split_sel_conf(pd.concat(split_frames, ignore_index=True))
    if population == "sel":
        splits = splits[splits["split"] == "sel"]
    if exclude_inspected:
        splits = splits[~splits["inspected"]]
    ids_by_ds = {ds: sorted(splits.loc[splits["dataset"] == ds, "molecule_id"].astype(str).unique().tolist()) for ds in DEV_DATASETS}

    # 2. molecules (dev04, folds 0-4, allowlisted datasets) filtered at read time.
    mols = manifest.read_parquet(
        cube / "molecules.parquet",
        filters=_dnf_filters(ids_by_ds, [("is_dev04", "==", True), ("fold", "in", list(DEV_FOLDS))]),
    )
    assert _n_outside_dev_folds(mols["fold"]) == 0, "rows outside dev folds 0-4 loaded"
    assert set(mols["dataset"].astype(str)) <= set(DEV_DATASETS)
    assert not mols["dataset"].astype(str).str.lower().str.contains("casmi").any()
    mols = mols.merge(splits, on=["dataset", "molecule_id"], how="left", validate="one_to_one")
    if mols["component_id"].isna().any():
        raise ValueError("dev04 molecule without split metadata")
    if (mols["split_fold"].astype(str) != mols["fold"].astype(str)).any():
        raise ValueError("cube fold disagrees with splits.parquet fold")
    if max_molecules_per_dataset is not None:
        mols = (mols.sort_values(["dataset", "molecule_id"]).groupby("dataset", sort=False)
                .head(int(max_molecules_per_dataset)).reset_index(drop=True))
    ids_by_ds = {ds: sorted(mols.loc[mols["dataset"] == ds, "molecule_id"].astype(str).tolist()) for ds in DEV_DATASETS}

    # 3. acquisition metadata (no peaks) from the query tier the cube was scored on.
    qframes = []
    for ds in DEV_DATASETS:
        if not ids_by_ds[ds]:
            continue
        q = manifest.read_parquet(
            root / "evaluation" / ds / DEV_DATASET_HASHES[ds] / "queries" / f"{QUERY_TIER}.parquet",
            columns=["molecule_id", "adduct", "ionization_mode", "collision_energy_orig", "collision_energy_ev"],
            filters=[("molecule_id", "in", ids_by_ds[ds])],
        )
        q["dataset"] = ds
        qframes.append(q)
    qall = pd.concat(qframes, ignore_index=True)
    acq = []
    for (ds, mid), g in qall.groupby(["dataset", "molecule_id"], sort=False):
        acq.append({
            "dataset": ds,
            "molecule_id": mid,
            "primary_adduct_class": _primary_adduct_class(g["adduct"].tolist()),
            "ce_kind": molecule_ce_kind(g["collision_energy_orig"].tolist(), g["collision_energy_ev"].tolist()),
            "n_query_spectra": int(len(g)),
        })
    mols = mols.merge(pd.DataFrame(acq), on=["dataset", "molecule_id"], how="left", validate="one_to_one")
    mols["primary_adduct_class"] = mols["primary_adduct_class"].fillna("unknown")
    mols["ce_kind"] = mols["ce_kind"].fillna("missing")

    # 4. shortlist rows (in_shortlist == True at read time), then exact-key channel joins.
    base_cols = ["dataset", "molecule_id", "key", "orig_row", "smiles", "formula_key", "in_shortlist", "is_answer", "has_ref"]
    base_need = sorted({s["column"] for s in chans.values() if s["source"] == "base"})
    base = manifest.read_parquet(
        cube / "base_candidates.parquet",
        columns=base_cols + [c for c in base_need if c not in base_cols],
        filters=_dnf_filters(ids_by_ds, [("in_shortlist", "==", True)]),
    )
    from pipeline.evaluation.cube_hooks import shortlist_mask

    if not shortlist_mask(len(base), {"candidates": base}).all():
        raise AssertionError("read-time shortlist filter leaked a non-shortlist row")
    base["orig_row"] = base["orig_row"].astype(np.int64)
    if base.duplicated(list(KEY_COLS)).any():
        raise ValueError("duplicate candidate keys in base_candidates")
    coverage: dict[str, dict[str, Any]] = {}
    file_cache: dict[tuple[str, str], pd.DataFrame] = {}

    def _read_chan_file(path: Path, cols: list[str], expect_sha: str | None) -> pd.DataFrame:
        if expect_sha is not None:
            got = _sha256_file(manifest.check(path))
            if got != expect_sha:
                raise ValueError(f"{path}: sha256 {got} != registry {expect_sha}")
        df = manifest.read_parquet(path, columns=list(KEY_COLS) + cols, filters=_dnf_filters(ids_by_ds))
        df["orig_row"] = df["orig_row"].astype(np.int64)
        if df.duplicated(list(KEY_COLS)).any():
            raise ValueError(f"{path}: duplicate keys")
        return df

    def _join(path: Path, col: str, expect_sha: str | None, cube_file: bool) -> np.ndarray:
        ck = (str(path), col)
        if ck not in file_cache:
            file_cache[ck] = _read_chan_file(path, [col], expect_sha)
        df = file_cache[ck]
        merged = base[list(KEY_COLS)].merge(df, on=list(KEY_COLS), how="left", validate="one_to_one", indicator=True)
        n_missing = int((merged["_merge"] == "left_only").sum())
        if cube_file and n_missing:
            raise ValueError(f"cube channel file {path} misses {n_missing} shortlist keys")
        return merged[col].to_numpy(dtype=np.float64), n_missing

    cube_manifest = manifest.read_json(cube / "manifest.json")
    for name, spec in chans.items():
        if spec["source"] == "base":
            vals = base[spec["column"]].to_numpy(dtype=np.float64)
            n_missing = 0
        elif spec["source"] == "cube":
            rel = cube_manifest["channels"][spec["cube_channel"]]["path"]
            vals, n_missing = _join(cube / rel, spec["column"], None, True)
            if "backfill" in spec:
                bf = spec["backfill"]
                rel_b = cube_manifest["channels"][bf["cube_channel"]]["path"]
                bvals, _ = _join(cube / rel_b, bf["column"], None, True)
                vals = np.where(np.isfinite(vals), vals, bvals)
        else:
            p = (root / spec["path"]) if spec["source"] == "inputs_file" else (OUT / spec["path"])
            vals, n_missing = _join(p, spec["column"], spec.get("sha256"), False)
        base[name] = vals
        coverage[name] = {"n_rows_missing_key": int(n_missing), "frac_finite_shortlist": float(np.isfinite(vals).mean()) if len(vals) else float("nan")}

    # 5. same-formula sets: answer present in shortlist, rows sharing the answer formula, K_sameF >= 2.
    ans = base[base["is_answer"].astype(bool)]
    if ans.duplicated(["dataset", "molecule_id"]).any():
        raise ValueError("molecule with more than one answer row")
    ans_f = ans[["dataset", "molecule_id", "formula_key"]].rename(columns={"formula_key": "answer_formula_key"})
    base = base.merge(ans_f, on=["dataset", "molecule_id"], how="inner")
    cross = base.copy() if include_cross_formula else None
    same = base[base["formula_key"] == base["answer_formula_key"]].copy()
    k = same.groupby(["dataset", "molecule_id"])["key"].transform("size")
    same = same[k >= 2]
    keep_mol = same[["dataset", "molecule_id"]].drop_duplicates()
    mols = mols.merge(keep_mol, on=["dataset", "molecule_id"], how="inner")
    mols = mols.sort_values(["dataset", "molecule_id"]).reset_index(drop=True)
    same = same.sort_values(["dataset", "molecule_id", "orig_row"]).reset_index(drop=True)
    mcols = ["fold", "component_id", "scaffold_group_id", "split", "inspected", "polarity", "neutral_mass"]
    same = same.merge(mols[["dataset", "molecule_id"] + mcols], on=["dataset", "molecule_id"], how="left", validate="many_to_one")
    if cross is not None:
        cross = cross.merge(mols[["dataset", "molecule_id", "fold", "scaffold_group_id"]], on=["dataset", "molecule_id"], how="inner")
        cross = cross.sort_values(["dataset", "molecule_id", "orig_row"]).reset_index(drop=True)
    mols["k_same_formula"] = same.groupby(["dataset", "molecule_id"], sort=True)["key"].size().to_numpy()

    prov = {
        "inputs_root": str(root),
        "query_tier": QUERY_TIER,
        "population": population,
        "exclude_inspected": bool(exclude_inspected),
        "max_molecules_per_dataset": max_molecules_per_dataset,
        "channel_coverage": coverage,
        "registry_path": str(reg_p),
        "load_seconds": round(time.time() - t0, 2),
        "n_external_check_rows_loaded": _n_outside_dev_folds(mols["fold"]),
    }
    return Universe(
        rows=same,
        molecules=mols,
        channels=list(chans),
        registry=reg,
        population=population,
        manifest=manifest,
        cross_rows=cross,
        provenance=prov,
    )


def audit_folds(U: Universe) -> dict[str, Any]:
    """Assert component_id never crosses folds; count scaffold groups that do (CIs are conditional on those backbones)."""
    m = U.molecules
    comp = m.groupby("component_id")["fold"].nunique()
    n_cross_comp = int((comp > 1).sum())
    if n_cross_comp:
        raise AssertionError(f"{n_cross_comp} component_ids cross folds 0-4")
    scaf = m.groupby("scaffold_group_id")["fold"].nunique()
    return {
        "n_component_ids": int(len(comp)),
        "n_component_ids_crossing_folds": n_cross_comp,
        "n_scaffold_groups": int(len(scaf)),
        "n_scaffold_groups_crossing_folds": int((scaf > 1).sum()),
        "ci_note": "scaffold_group_id-clustered intervals are conditional on the fixed upstream backbones; a claim about unseen scaffolds needs a scaffold-disjoint refit",
    }


# ----------------------------------------------------------------------------- per-set transforms


def _seg_starts(group_ptr: np.ndarray) -> np.ndarray:
    return np.asarray(group_ptr[:-1], dtype=np.int64)


def _row_group(group_ptr: np.ndarray) -> np.ndarray:
    return np.repeat(np.arange(len(group_ptr) - 1), np.diff(group_ptr))


def within_set_fill_center(values: np.ndarray, group_ptr: np.ndarray, fill: Any = "set_mean") -> np.ndarray:
    """Native scale: fill NaN (set mean = zero incremental evidence, or a constant), then center within each set."""
    v = np.asarray(values, dtype=np.float64).copy()
    rg = _row_group(group_ptr)
    starts = _seg_starts(group_ptr)
    fin = np.isfinite(v)
    if fill != "set_mean":
        v[~fin] = float(fill)
    else:
        s = np.add.reduceat(np.where(fin, v, 0.0), starts) if len(v) else np.zeros(0)
        c = np.add.reduceat(fin.astype(np.float64), starts) if len(v) else np.zeros(0)
        mean = np.where(c > 0, s / np.maximum(c, 1.0), 0.0)
        v[~fin] = mean[rg][~fin]
    s = np.add.reduceat(v, starts) if len(v) else np.zeros(0)
    n = np.diff(group_ptr).astype(np.float64)
    return v - (s / n)[rg]


def within_set_rank_normal(values: np.ndarray, group_ptr: np.ndarray) -> np.ndarray:
    """Within-set rank-normal scores Phi^-1((r - 0.5) / n_finite) with average ties; non-finite rows -> 0."""
    v = np.asarray(values, dtype=np.float64)
    out = np.zeros(len(v), dtype=np.float64)
    for a, b in zip(group_ptr[:-1], group_ptr[1:]):
        x = v[a:b]
        fin = np.isfinite(x)
        n = int(fin.sum())
        if n >= 2:
            r = stats.rankdata(x[fin], method="average")
            out[a:b][fin] = special.ndtri((r - 0.5) / n)
    return out


def _transform(values: np.ndarray, group_ptr: np.ndarray, scale: str, fill: Any = "set_mean") -> np.ndarray:
    if scale == "native":
        return within_set_fill_center(values, group_ptr, fill)
    if scale == "rank_normal":
        v = np.asarray(values, dtype=np.float64)
        if fill != "set_mean":
            v = np.where(np.isfinite(v), v, float(fill))
        return within_set_rank_normal(v, group_ptr)
    raise ValueError(f"unknown scale {scale!r}")


# ----------------------------------------------------------------------------- conditional logit


def _clogit_core(w: np.ndarray, X: np.ndarray, starts: np.ndarray, rg: np.ndarray, ans: np.ndarray,
                 offset: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    z = X @ w if X.shape[1] else np.zeros(X.shape[0])
    if offset is not None:
        z = z + offset
    zmax = np.maximum.reduceat(z, starts)
    ez = np.exp(z - zmax[rg])
    se = np.add.reduceat(ez, starts)
    lse = zmax + np.log(se)
    nll = lse - z[ans]
    p = ez / se[rg]
    return nll, p


def conditional_logit_nll(
    w: np.ndarray,
    X: np.ndarray,
    group_ptr: np.ndarray,
    answer_idx: np.ndarray,
    offset: np.ndarray | None = None,
) -> np.ndarray:
    """Per-set negative log-likelihood of the answer under softmax(X @ w + offset) within each set."""
    X = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
    nll, _ = _clogit_core(np.asarray(w, dtype=np.float64), X, _seg_starts(group_ptr), _row_group(group_ptr),
                          np.asarray(answer_idx), offset)
    return nll


def conditional_logit_fit(
    X: np.ndarray,
    group_ptr: np.ndarray,
    answer_idx: np.ndarray,
    *,
    offset: np.ndarray | None = None,
    nonneg: bool | Sequence[bool] = True,
    l2: float = 1e-4,
    max_iter: int = 500,
) -> np.ndarray:
    """Fit a conditional (within-set softmax) logit; weights >= 0 where `nonneg`; L2 on standardized columns.

    Columns are rescaled to unit pooled within-set standard deviation for the optimizer only; the returned weights act
    on the raw columns. A fixed offset (the frozen prior) enters with coefficient 1 and is never refitted.
    """
    X = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
    d = X.shape[1]
    if d == 0:
        return np.zeros(0)
    starts = _seg_starts(group_ptr)
    rg = _row_group(group_ptr)
    ans = np.asarray(answer_idx)
    sd = X.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Xs = X / sd
    n = len(starts)
    xa = Xs[ans].sum(axis=0)

    def obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        nll, p = _clogit_core(w, Xs, starts, rg, ans, offset)
        g = (Xs.T @ p - xa) / n + l2 * w
        return float(nll.sum() / n + 0.5 * l2 * float(w @ w)), g

    nn = [bool(nonneg)] * d if isinstance(nonneg, (bool, np.bool_)) else [bool(x) for x in nonneg]
    bounds = [(0.0, None) if b else (None, None) for b in nn]
    res = optimize.minimize(obj, x0=np.zeros(d), jac=True, method="L-BFGS-B", bounds=bounds,
                            options={"maxiter": max_iter, "gtol": 1e-8})
    return res.x / sd


def _sub_groups(group_ptr: np.ndarray, answer_idx: np.ndarray, gsel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row index, group_ptr and answer_idx of the selected groups, re-based to the selected rows."""
    gsel = np.flatnonzero(np.asarray(gsel, dtype=bool)) if np.asarray(gsel).dtype == bool else np.asarray(gsel)
    sizes = np.diff(group_ptr)[gsel]
    rows = np.concatenate([np.arange(group_ptr[g], group_ptr[g + 1]) for g in gsel]) if len(gsel) else np.zeros(0, np.int64)
    ptr = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    ans = ptr[:-1] + (answer_idx[gsel] - group_ptr[gsel])
    return rows, ptr, ans


# ----------------------------------------------------------------------------- bootstrap and multiplicity


def cluster_bootstrap_ci(
    values: np.ndarray,
    clusters: np.ndarray,
    datasets: np.ndarray | None = None,
    weights: Mapping[str, float] | None = None,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Cluster bootstrap of a (dataset-weighted) mean of per-molecule values.

    With `weights` (e.g. NP_eq = 0.5 enveda + 0.5 public NP) the statistic is sum_d w_d * mean_{m in d} v_m and clusters
    are resampled jointly across datasets. Returns the point, percentile interval, SE and one-sided p = P*(stat <= 0).
    """
    v = np.asarray(values, dtype=np.float64)
    cl = np.asarray(clusters).astype(str)
    if datasets is None:
        ds = np.zeros(len(v), dtype=object)
        ds[:] = "all"
        weights = {"all": 1.0}
    else:
        ds = np.asarray(datasets).astype(str)
        if weights is None:
            weights = {d: 1.0 for d in ["all"]}
            ds = np.full(len(v), "all", dtype=object)
    names = list(weights)
    keep = np.isin(ds, names) & np.isfinite(v)
    v, cl, ds = v[keep], cl[keep], ds[keep]
    counts = {d: int((ds == d).sum()) for d in names}
    if any(c == 0 for c in counts.values()):
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan"), "se": float("nan"),
                "p_le0": float("nan"), "n": counts, "n_clusters": 0}
    uc, ci = np.unique(cl, return_inverse=True)
    C = len(uc)
    S = np.zeros((C, len(names)))
    N = np.zeros((C, len(names)))
    for j, d in enumerate(names):
        m = ds == d
        np.add.at(S[:, j], ci[m], v[m])
        np.add.at(N[:, j], ci[m], 1.0)
    wv = np.array([weights[d] for d in names], dtype=np.float64)
    point = float(((S.sum(0) / N.sum(0)) * wv).sum())
    rng = np.random.default_rng(seed)
    stats_b = np.empty(n_boot)
    step = 250
    for a in range(0, n_boot, step):
        b = min(n_boot, a + step)
        W = rng.multinomial(C, np.full(C, 1.0 / C), size=b - a).astype(np.float64)
        sb = W @ S
        nb = W @ N
        with np.errstate(invalid="ignore", divide="ignore"):
            stats_b[a:b] = ((sb / nb) * wv).sum(1)
    stats_b = stats_b[np.isfinite(stats_b)]
    lo, hi = np.quantile(stats_b, [alpha / 2, 1 - alpha / 2]) if len(stats_b) else (float("nan"), float("nan"))
    return {
        "point": point,
        "lo": float(lo),
        "hi": float(hi),
        "se": float(np.std(stats_b, ddof=1)) if len(stats_b) > 1 else float("nan"),
        "p_le0": float((1 + np.sum(stats_b <= 0)) / (1 + len(stats_b))),
        "n": counts,
        "n_clusters": int(C),
        "n_boot": int(len(stats_b)),
    }


def holm_bonferroni(pvalues: Mapping[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Holm step-down adjustment across families. Returns adjusted p and reject flag per family."""
    items = sorted(((k, float(p)) for k, p in pvalues.items()), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict[str, Any]] = {}
    running = 0.0
    still = True
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        still = still and (p <= alpha / (m - i))
        out[k] = {"p": p, "p_holm": adj, "reject": bool(still)}
    return out


# ----------------------------------------------------------------------------- chemistry: fingerprints, tautomers, edits


def _rdkit():
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    return Chem, DataStructs, rdFingerprintGenerator


def _mol(smi: str):
    Chem, _, _ = _rdkit()
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        raise ValueError(f"unparseable SMILES {smi!r}")
    return m


def Chem_canon(smi: str) -> str:
    """Canonical SMILES (stereo kept); the input string if RDKit cannot parse it."""
    Chem, _, _ = _rdkit()
    m = Chem.MolFromSmiles(str(smi))
    return Chem.MolToSmiles(m) if m is not None else str(smi)


def strip_stereo(smi: str) -> str:
    Chem, _, _ = _rdkit()
    m = _mol(smi)
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def _h_signature(m) -> tuple:
    """Tautomer-sensitive valence signature: H per element, aromatic atoms, C=O, C=N, non-aromatic C=C, rings."""
    Chem, _, _ = _rdkit()
    h = {"C": 0, "N": 0, "O": 0, "S": 0, "other": 0}
    for a in m.GetAtoms():
        sym = a.GetSymbol()
        h[sym if sym in h else "other"] += a.GetTotalNumHs()
    co = cn = cc = 0
    for b in m.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE or b.GetIsAromatic():
            continue
        pair = {b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol()}
        if pair == {"C", "O"}:
            co += 1
        elif pair == {"C", "N"}:
            cn += 1
        elif pair == {"C"}:
            cc += 1
    arom = sum(1 for a in m.GetAtoms() if a.GetIsAromatic())
    return (h["C"], h["N"], h["O"], h["S"], h["other"], arom, co, cn, cc, m.GetRingInfo().NumRings())


def _skeleton(m) -> str:
    """Heavy-atom connectivity with every bond single, no aromaticity, charges or explicit H (bond-order-agnostic)."""
    Chem, _, _ = _rdkit()
    rw = Chem.RWMol(m)
    for b in rw.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
    for a in rw.GetAtoms():
        a.SetIsAromatic(False)
        a.SetFormalCharge(0)
        a.SetNumExplicitHs(0)
        a.SetNoImplicit(True)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    return Chem.MolToSmiles(rw.GetMol(), canonical=True)


_TAUT_CACHE: dict[str, tuple[frozenset, frozenset]] = {}


def _tautomer_set(smi: str) -> tuple[frozenset, frozenset]:
    """(canonical stereo-free SMILES of every enumerated tautomer, their valence signatures). Count-limited, no clock."""
    if smi in _TAUT_CACHE:
        return _TAUT_CACHE[smi]
    Chem, _, _ = _rdkit()
    from rdkit.Chem.MolStandardize import rdMolStandardize

    m = _mol(smi)
    Chem.RemoveStereochemistry(m)
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(1000)
    taus = list(te.Enumerate(m))
    smis = frozenset([Chem.MolToSmiles(t) for t in taus] + [Chem.MolToSmiles(m)])
    sigs = frozenset([_h_signature(t) for t in taus] + [_h_signature(m)])
    _TAUT_CACHE[smi] = (smis, sigs)
    return smis, sigs


def tautomer_pair_reason(smi_a: str, smi_b: str) -> str | None:
    """Why (A, B) is a probable tautomer pair, or None.

    "exact_tautomer": B is one of A's enumerated tautomers (RDKit TautomerEnumerator, max 1000 tautomers) or they share
      the bond-order-agnostic heavy-atom skeleton and A's tautomer set holds B's valence signature.
    "tautomer_confounded": A and B differ in valence signature (hydrogen placement / C=O / C=N / aromaticity), and one
      of A's tautomers (or B's) has the other's signature: the pair differs by a proton shift, possibly on top of a
      regio change (the keto-enol anthraquinone and lactam-lactim cases).
    """
    Chem, _, _ = _rdkit()
    ma, mb = _mol(smi_a), _mol(smi_b)
    Chem.RemoveStereochemistry(ma)
    Chem.RemoveStereochemistry(mb)
    ca, cb = Chem.MolToSmiles(ma), Chem.MolToSmiles(mb)
    if ca == cb:
        return None
    sig_a, sig_b = _h_signature(ma), _h_signature(mb)
    same_skel = _skeleton(ma) == _skeleton(mb)
    if not same_skel and sig_a == sig_b:
        return None
    smis_a, sigs_a = _tautomer_set(ca)
    if cb in smis_a:
        return "exact_tautomer"
    if same_skel and sig_b in sigs_a:
        return "exact_tautomer"
    if sig_a != sig_b:
        if sig_b in sigs_a:
            return "tautomer_confounded"
        _, sigs_b = _tautomer_set(cb)
        if sig_a in sigs_b:
            return "tautomer_confounded"
    return None


def is_probable_tautomer_pair(smi_a: str, smi_b: str) -> bool:
    return tautomer_pair_reason(smi_a, smi_b) is not None


_FG_SMARTS = {
    "methoxy": "[CH3][OX2][#6]",
    "c_methyl": "[CH3][#6]",
    "hydroxyl": "[OX2H][#6]",
    "glycoside": "[OX2;R][CX4;R]([OX2])",
    "carbonyl": "[CX3](=O)([#6])[#6,#1]",
    "carboxyl_ester": "[CX3](=O)[OX2]",
    "amine_amide_n": "[#7]",
    "halogen": "[F,Cl,Br,I]",
    "olefin": "[CX3]=[CX3]",
}
# index (in the SMARTS match) of the atom that anchors the group to the rest of the molecule
_FG_ANCHOR = {"methoxy": 2, "c_methyl": 1, "hydroxyl": 1, "glycoside": 1, "carbonyl": 0, "carboxyl_ester": 0,
              "amine_amide_n": 0, "halogen": 0, "olefin": 0}
_FG_PRIORITY = ("methoxy", "c_methyl", "hydroxyl", "glycoside", "carbonyl", "carboxyl_ester", "amine_amide_n", "halogen", "olefin")
_FG_TO_EDIT = {
    "methoxy": "methyl_methoxy_position",
    "c_methyl": "methyl_methoxy_position",
    "hydroxyl": "hydroxyl_position",
    "glycoside": "glycoside_position",
    "carbonyl": "carbonyl_position",
    "carboxyl_ester": "ester_acid_position",
    "amine_amide_n": "nitrogen_position",
    "halogen": "halogen_position",
    "olefin": "double_bond_position",
}
_FG_PATTERNS: dict[str, Any] = {}


def _wl_labels(m, radius: int = 2) -> list[str]:
    """Bond-order-agnostic Weisfeiler-Lehman atom labels (element, degree, ring flag), hashed with SHA-1."""
    labels = [f"{a.GetSymbol()}|{a.GetDegree()}|{int(a.IsInRing())}" for a in m.GetAtoms()]
    for _ in range(radius):
        nxt = []
        for a in m.GetAtoms():
            neigh = sorted(labels[n.GetIdx()] for n in a.GetNeighbors())
            nxt.append(hashlib.sha1((labels[a.GetIdx()] + "(" + ",".join(neigh) + ")").encode()).hexdigest()[:16])
        labels = nxt
    return labels


def _fg_profile(m) -> dict[str, tuple[int, tuple[str, ...]]]:
    Chem, _, _ = _rdkit()
    if not _FG_PATTERNS:
        for k, s in _FG_SMARTS.items():
            _FG_PATTERNS[k] = Chem.MolFromSmarts(s)
    wl = _wl_labels(m, 3)
    out = {}
    for k in _FG_PRIORITY:
        matches = m.GetSubstructMatches(_FG_PATTERNS[k])
        anchors = tuple(sorted(wl[t[_FG_ANCHOR[k]]] for t in matches))
        out[k] = (len(matches), anchors)
    return out


def _generic_scaffold(m) -> str:
    Chem, _, _ = _rdkit()
    from rdkit.Chem.Scaffolds import MurckoScaffold

    core = MurckoScaffold.GetScaffoldForMol(m)
    try:
        core = MurckoScaffold.MakeScaffoldGeneric(core)
    except Exception:  # noqa: BLE001 - deterministic fallback for exotic valences
        pass
    return Chem.MolToSmiles(core)


def classify_edit_deterministic(smi_a: str, smi_b: str) -> str:
    """Edit type of a same-formula pair from deterministic rules only (no MCS, no time limit).

    Order: identical after stereo removal -> stereo_only; generic Murcko scaffold or ring count differs ->
    ring_scaffold_change; equal functional-group counts -> the first group (priority order) whose attachment-atom
    Weisfeiler-Lehman environments (radius 3) differ gives "<group>_position" (else bond_order_or_other_position); differing counts
    with an O-methyl <-> C-methyl/OH exchange -> methyl_methoxy_position; otherwise functional_group_change.
    """
    Chem, _, _ = _rdkit()
    ma, mb = _mol(smi_a), _mol(smi_b)
    a0, b0 = Chem.MolToSmiles(ma), Chem.MolToSmiles(mb)
    Chem.RemoveStereochemistry(ma)
    Chem.RemoveStereochemistry(mb)
    if Chem.MolToSmiles(ma) == Chem.MolToSmiles(mb):
        return "stereo_only" if a0 != b0 else "identical"
    if ma.GetRingInfo().NumRings() != mb.GetRingInfo().NumRings() or _generic_scaffold(ma) != _generic_scaffold(mb):
        return "ring_scaffold_change"
    fa, fb = _fg_profile(ma), _fg_profile(mb)
    if all(fa[k][0] == fb[k][0] for k in _FG_PRIORITY):
        for k in _FG_PRIORITY:
            if fa[k][1] != fb[k][1]:
                return _FG_TO_EDIT[k]
        return "bond_order_or_other_position"
    d = {k: fb[k][0] - fa[k][0] for k in _FG_PRIORITY}
    if d["methoxy"] != 0 and (np.sign(d["c_methyl"] - d["methoxy"]) == -np.sign(d["methoxy"]) or d["hydroxyl"] == -d["methoxy"]):
        return "methyl_methoxy_position"
    return "functional_group_change"


def morgan_fps(smiles: Sequence[str]) -> dict[str, Any]:
    Chem, _, gen_mod = _rdkit()
    gen = gen_mod.GetMorganGenerator(radius=2, fpSize=2048)
    out = {}
    for s in smiles:
        if s in out:
            continue
        m = Chem.MolFromSmiles(str(s))
        out[s] = gen.GetFingerprint(m) if m is not None else None
    return out


def build_close_isomer_pairs(U: Universe, *, threshold: float = CLOSE_TANIMOTO, annotate: bool = True,
                             progress: Callable[[str], None] | None = None) -> pd.DataFrame:
    """(answer, rival) pairs within each same-formula set with Morgan-2 Tanimoto >= threshold.

    The answer is the set's single is_answer row (the Universe refuses sets with more than one); a rival is never an
    is_answer row and never the same structure as the answer once stereochemistry is removed (those rows are counted
    in `pairs.attrs["n_excluded_same_structure_rivals"]`). Columns: group, ans_row, riv_row, tanimoto, tautomer_reason,
    is_tautomer, edit_type, dataset, molecule_id.
    """
    Chem, DataStructs, _ = _rdkit()
    smiles = U.rows["smiles"].astype(str).to_numpy()
    is_ans = U.rows["is_answer"].to_numpy(dtype=bool)
    fps = morgan_fps(smiles.tolist())
    nostereo: dict[str, str | None] = {}

    def _flat(smi: str) -> str | None:
        if smi not in nostereo:
            try:
                nostereo[smi] = strip_stereo(smi)
            except ValueError:
                nostereo[smi] = None
        return nostereo[smi]

    recs = []
    n_same = 0
    for g in range(U.n_molecules):
        a, b = U.group_ptr[g], U.group_ptr[g + 1]
        ai = U.answer_idx[g]
        fa = fps.get(smiles[ai])
        if fa is None:
            continue
        riv = [i for i in range(a, b) if i != ai and not is_ans[i] and fps.get(smiles[i]) is not None]
        if not riv:
            continue
        sims = DataStructs.BulkTanimotoSimilarity(fa, [fps[smiles[i]] for i in riv])
        for i, s in zip(riv, sims):
            if s >= threshold:
                if _flat(smiles[i]) is not None and _flat(smiles[i]) == _flat(smiles[ai]):
                    n_same += 1
                    continue
                recs.append((g, ai, i, float(s)))
    pairs = pd.DataFrame(recs, columns=["group", "ans_row", "riv_row", "tanimoto"])
    pairs["dataset"] = U.mol_dataset[pairs["group"].to_numpy()] if len(pairs) else []
    pairs["molecule_id"] = U.molecules["molecule_id"].astype(str).to_numpy()[pairs["group"].to_numpy()] if len(pairs) else []
    if annotate and len(pairs):
        reasons, edits = [], []
        for n, (ai, ri) in enumerate(zip(pairs["ans_row"], pairs["riv_row"])):
            sa, sb = smiles[ai], smiles[ri]
            try:
                reasons.append(tautomer_pair_reason(sa, sb))
            except ValueError:
                reasons.append(None)
            try:
                edits.append(classify_edit_deterministic(sa, sb))
            except ValueError:
                edits.append("unparseable")
            if progress is not None and n % 2000 == 0:
                progress(f"close pairs annotated {n}/{len(pairs)}")
        pairs["tautomer_reason"] = reasons
        pairs["is_tautomer"] = pairs["tautomer_reason"].notna()
        pairs["edit_type"] = edits
    elif len(pairs) == 0:
        pairs["tautomer_reason"] = []
        pairs["is_tautomer"] = []
        pairs["edit_type"] = []
    if len(pairs):
        assert is_ans[pairs["ans_row"].to_numpy()].all() and not is_ans[pairs["riv_row"].to_numpy()].any()
    pairs.attrs["n_excluded_same_structure_rivals"] = int(n_same)
    return pairs


# ----------------------------------------------------------------------------- controls P1 and P2


def build_compat_null_donors(U: Universe, *, r: int = NULL_DONOR_R, max_dmass: float = NULL_DONOR_MAX_DMASS) -> pd.DataFrame:
    """Foreign-spectrum donors for the spectrum-centered score S*(c|s) (control P1).

    Donors share (dataset, fold, polarity, primary_adduct_class, ce_kind), have |neutral mass difference| <= 15 Da
    (never relaxed) and a different answer structure. Up to `r` donors per query, nearest in mass first, ties broken by
    a SHA-256 hash of the pair. Queries with no donor get one row with donor_molecule_id = None (unmatched).
    """
    m = U.molecules.copy()
    ans_key = U.rows["key"].astype(str).to_numpy()[U.answer_idx]
    m["answer_key"] = ans_key
    cols = ["dataset", "fold", "polarity", "primary_adduct_class", "ce_kind"]
    out = []
    for _, g in m.groupby(cols, sort=True):
        ids = g["molecule_id"].astype(str).to_numpy()
        mass = g["neutral_mass"].to_numpy(dtype=np.float64)
        keys = g["answer_key"].to_numpy()
        ds = g["dataset"].iloc[0]
        for i in range(len(g)):
            dm = np.abs(mass - mass[i])
            ok = (dm <= max_dmass) & (keys != keys[i]) & (np.arange(len(g)) != i) & np.isfinite(dm)
            cand = np.flatnonzero(ok)
            if len(cand) == 0:
                out.append((ds, ids[i], None, float("nan"), 0))
                continue
            tie = [hashlib.sha256(f"{SPLIT_SALT}|null|{ids[i]}|{ids[j]}".encode()).hexdigest() for j in cand]
            order = sorted(range(len(cand)), key=lambda k: (dm[cand[k]], tie[k]))[:r]
            for k in order:
                j = cand[k]
                out.append((ds, ids[i], ids[j], float(dm[j]), len(order)))
    return pd.DataFrame(out, columns=["dataset", "molecule_id", "donor_molecule_id", "abs_dmass", "n_donors"])


def spectrum_centered_scores(U: Universe, raw: np.ndarray, null_scores: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """S*(c|s) = S(c|s) - mean over donors S(c|s'). Returns (S*, S_null mean, stats). Unmatched rows -> NaN."""
    need = list(KEY_COLS) + ["donor_molecule_id", "score"]
    miss = [c for c in need if c not in null_scores.columns]
    if miss:
        raise ValueError(f"null_scores lacks {miss}")
    ns = null_scores.dropna(subset=["donor_molecule_id"])
    mean_null = ns.groupby(list(KEY_COLS), as_index=False)["score"].mean()
    nnull = U.align(mean_null, "score")
    s_star = np.asarray(raw, dtype=np.float64) - nnull
    matched_groups = np.isfinite(np.add.reduceat(np.where(np.isfinite(nnull), 1.0, np.nan), U.group_ptr[:-1]))
    return s_star, nnull, {
        "n_query_molecules": int(U.n_molecules),
        "n_unmatched_molecules": int((~matched_groups).sum()),
        "frac_rows_with_null": float(np.isfinite(nnull).mean()) if len(nnull) else float("nan"),
    }


def build_twin_swap_pairs(U: Universe) -> pd.DataFrame:
    """Distinct same-formula molecule pairs (A, B) within one dataset (control P2), with each answer's key and SMILES."""
    ans = U.answer_idx
    m = pd.DataFrame({
        "dataset": U.mol_dataset,
        "molecule_id": U.molecules["molecule_id"].astype(str).to_numpy(),
        "formula_key": U.rows["formula_key"].to_numpy()[ans],
        "answer_key": U.rows["key"].astype(str).to_numpy()[ans],
        "answer_smiles": U.rows["smiles"].astype(str).to_numpy()[ans],
        "scaffold_group_id": U.molecules["scaffold_group_id"].astype(str).to_numpy(),
    })
    out = []
    for (ds, _), g in m.groupby(["dataset", "formula_key"], sort=True):
        if len(g) < 2:
            continue
        rows = g.sort_values("molecule_id").to_dict("records")
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                a, b = rows[i], rows[j]
                if a["answer_key"] == b["answer_key"]:
                    continue
                out.append({
                    "dataset": ds, "mol_a": a["molecule_id"], "mol_b": b["molecule_id"],
                    "key_a": a["answer_key"], "key_b": b["answer_key"],
                    "smiles_a": a["answer_smiles"], "smiles_b": b["answer_smiles"],
                    "cluster": min(a["scaffold_group_id"], b["scaffold_group_id"]),
                })
    cols = ["dataset", "mol_a", "mol_b", "key_a", "key_b", "smiles_a", "smiles_b", "cluster"]
    return pd.DataFrame(out, columns=cols)


def twin_scores_from_rows(U: Universe, values: np.ndarray) -> pd.DataFrame:
    """Twin-swap score table from a cube-style signal: S(c|s_m) for every key c in molecule m's same-formula set."""
    return pd.DataFrame({
        "dataset": U.rows["dataset"].astype(str).to_numpy(),
        "spectrum_molecule_id": U.rows["molecule_id"].astype(str).to_numpy(),
        "candidate_key": U.rows["key"].astype(str).to_numpy(),
        "score": np.asarray(values, dtype=np.float64),
    })


def twin_swap_statistic(pairs: pd.DataFrame, twin_scores: pd.DataFrame, *, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    """T(A,B) = S(A|s_A) + S(B|s_B) - S(A|s_B) - S(B|s_A): any candidate-only or spectrum-only term cancels exactly.

    Gated on public_natural_products (mean T > 0 with scaffold-clustered CI_lo > 0); a dataset with fewer than 20
    supported pairs is INCONCLUSIVE_LOW_SUPPORT.
    """
    ts = twin_scores.copy()
    cand_col = "candidate_key" if "candidate_key" in ts.columns else "candidate_smiles"
    a_col, b_col = ("key_a", "key_b") if cand_col == "candidate_key" else ("smiles_a", "smiles_b")
    if "dataset" not in ts.columns:
        raise ValueError("twin_scores needs a dataset column")
    lut = {(d, s, c): v for d, s, c, v in zip(ts["dataset"].astype(str), ts["spectrum_molecule_id"].astype(str),
                                              ts[cand_col].astype(str), ts["score"].astype(float))}
    T, ds, cl = [], [], []
    for r in pairs.itertuples(index=False):
        d = r.dataset
        vals = [lut.get((d, r.mol_a, getattr(r, a_col))), lut.get((d, r.mol_b, getattr(r, b_col))),
                lut.get((d, r.mol_b, getattr(r, a_col))), lut.get((d, r.mol_a, getattr(r, b_col)))]
        if any(v is None or not np.isfinite(v) for v in vals):
            continue
        t = vals[0] + vals[1] - vals[2] - vals[3]
        # exact algebraic cancellation leaves float round-off; treat it as zero
        T.append(0.0 if abs(t) <= 1e-9 * (1.0 + max(abs(x) for x in vals)) else t)
        ds.append(d)
        cl.append(r.cluster)
    T = np.asarray(T, dtype=np.float64)
    ds = np.asarray(ds, dtype=object)
    cl = np.asarray(cl, dtype=object)
    per = {}
    for d in DEV_DATASETS:
        m = ds == d
        n = int(m.sum())
        n_pairs_total = int((pairs["dataset"] == d).sum())
        entry: dict[str, Any] = {"n_pairs_supported": n, "n_pairs_total": n_pairs_total}
        if n >= 2:
            ci = cluster_bootstrap_ci(T[m], cl[m], n_boot=n_boot, seed=seed)
            entry.update({"mean_T": ci["point"], "lo": ci["lo"], "hi": ci["hi"], "frac_T_pos": float((T[m] > 0).mean()),
                          "n_clusters": ci["n_clusters"]})
        if n < TWIN_MIN_SUPPORT:
            entry["status"] = "INCONCLUSIVE_LOW_SUPPORT"
        else:
            entry["status"] = "PASS" if entry["lo"] > 0 else "FAIL"
        per[DATASET_SHORT[d]] = entry
    gate = per["public_np_0_4"]["status"]
    return {"gate_dataset": "public_np_0_4", "status": gate, "per_dataset": per}


# ----------------------------------------------------------------------------- nonlinear basis-only reference


def _nl_features(U_rows_vals: Mapping[str, np.ndarray], channels: Sequence[str], group_ptr: np.ndarray,
                 fills: Mapping[str, Any]) -> np.ndarray:
    cols = []
    for c in channels:
        v = U_rows_vals[c]
        cols.append(within_set_fill_center(v, group_ptr, fills.get(c, "set_mean")))
        cols.append(_transform(v, group_ptr, "rank_normal", fills.get(c, "set_mean")))
        cols.append((~np.isfinite(v)).astype(np.float64))
    k = np.diff(group_ptr).astype(np.float64)
    cols.append(np.log(np.repeat(k, np.diff(group_ptr))))
    return np.column_stack(cols)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def _fit_predict_nl(F_tr: np.ndarray, y_tr: np.ndarray, F_te: np.ndarray, seed: int) -> np.ndarray:
    """HGB classifier + 2-layer MLP classifier on basis features; returns logit scores (n_te, 2)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    hgb = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=40,
                                         l2_regularization=1.0, early_stopping=False, random_state=seed)
    hgb.fit(F_tr, y_tr)
    s_h = _logit(hgb.predict_proba(F_te)[:, 1])
    sc = StandardScaler().fit(F_tr)
    mlp = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, batch_size=1024, learning_rate_init=2e-3,
                        max_iter=12, early_stopping=False, random_state=seed, shuffle=True)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mlp.fit(sc.transform(F_tr), y_tr)
    s_m = _logit(mlp.predict_proba(sc.transform(F_te))[:, 1])
    return np.column_stack([s_h, s_m])


def nested_nonlinear_reference(F: np.ndarray, y: np.ndarray, row_fold: np.ndarray, *, seed: int = 0,
                               folds: Sequence[str] = DEV_FOLDS) -> dict[str, dict[str, Any]]:
    """For each outer fold f: inner-OOF scores on outer-train (inner folds = the other official folds) and test scores
    from a model fit on all of outer-train. Nothing fit for fold f ever sees a row of fold f.
    """
    out = {}
    for f in folds:
        tr = row_fold != f
        te = row_fold == f
        if not te.any():
            continue
        tr_idx = np.flatnonzero(tr)
        inner = np.full((len(tr_idx), 2), np.nan)
        for g in folds:
            if g == f:
                continue
            itr = tr & (row_fold != g)
            iva = row_fold[tr_idx] == g
            if not iva.any():
                continue
            inner[iva] = _fit_predict_nl(F[itr], y[itr], F[tr_idx[iva]], seed)
        test = _fit_predict_nl(F[tr], y[tr], F[te], seed)
        out[f] = {"train_idx": tr_idx, "train": inner, "test_idx": np.flatnonzero(te), "test": test,
                  "trained_on_folds": sorted(set(row_fold[tr].tolist()))}
    return out


def knockoff_base(target: np.ndarray, F: np.ndarray, row_fold: np.ndarray, *, seed: int = 0,
                  folds: Sequence[str] = DEV_FOLDS) -> tuple[np.ndarray, dict[str, Any]]:
    """OOF nonlinear regression g_hat(B) of a rank-normal signal on basis features (HGB and MLP; best-of).

    Returns g_hat (OOF) and R^2 stats; the knockoff is g_hat + N(0, var(target - g_hat)).
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    import warnings

    preds = {"hgb": np.full(len(target), np.nan), "mlp": np.full(len(target), np.nan)}
    for f in folds:
        te = row_fold == f
        if not te.any():
            continue
        tr = ~te
        h = HistGradientBoostingRegressor(max_iter=120, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=40,
                                          l2_regularization=1.0, early_stopping=False, random_state=seed)
        h.fit(F[tr], target[tr])
        preds["hgb"][te] = h.predict(F[te])
        sc = StandardScaler().fit(F[tr])
        mlp = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3, batch_size=1024, learning_rate_init=2e-3,
                           max_iter=12, early_stopping=False, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mlp.fit(sc.transform(F[tr]), target[tr])
        preds["mlp"][te] = mlp.predict(sc.transform(F[te]))
    var = float(np.var(target))
    r2 = {k: (1.0 - float(np.var(target - p)) / var) if var > 0 else float("nan") for k, p in preds.items()}
    best = max(r2, key=lambda k: r2[k] if np.isfinite(r2[k]) else -np.inf)
    return preds[best], {"r2_nl_hgb": r2["hgb"], "r2_nl_mlp": r2["mlp"], "r2_nl_best": r2[best], "best_model": best,
                         "one_minus_r2_nl": 1.0 - r2[best], "n_rows": int(len(target))}


# ----------------------------------------------------------------------------- the scorecard


@dataclass
class _Arm:
    nll: np.ndarray  # per molecule, out of fold
    z: np.ndarray  # per row, out of fold linear predictor
    weights: dict[str, list[float]]


class Scorecard:
    """Caches basis features, nonlinear references and reference-arm fits for one Universe."""

    def __init__(self, U: Universe, *, seed: int = 0, l2: float = 1e-4, log: Callable[[str], None] | None = None) -> None:
        self.U = U
        self.seed = seed
        self.l2 = l2
        self.log = log or (lambda s: None)
        self.reg = U.registry
        self.specs = registry_channels(self.reg)
        self.fills = {n: s.get("fill", "set_mean") for n, s in self.specs.items()}
        self.vals = {c: U.rows[c].to_numpy(dtype=np.float64) for c in U.channels if c in U.rows.columns}
        self.y = U.rows["is_answer"].to_numpy(dtype=bool).astype(np.int64)
        self._feat: dict[tuple[str, str], np.ndarray] = {}
        self._nl: dict[tuple[str, ...], dict] = {}
        self._ref: dict[tuple, _Arm] = {}
        self._pairs: pd.DataFrame | None = None

    # -- features
    def feat(self, channel: str, scale: str) -> np.ndarray:
        k = (channel, scale)
        if k not in self._feat:
            self._feat[k] = _transform(self.vals[channel], self.U.group_ptr, scale, self.fills.get(channel, "set_mean"))
        return self._feat[k]

    def basis(self, name: str, exclude: Iterable[str] = ()) -> tuple[list[str], str | None]:
        return basis_members(self.reg, name, exclude=exclude), basis_offset(self.reg, name)

    def nl_ref(self, channels: Sequence[str]) -> dict:
        k = tuple(channels)
        if k not in self._nl:
            t = time.time()
            F = _nl_features(self.vals, channels, self.U.group_ptr, self.fills)
            self._nl[k] = nested_nonlinear_reference(F, self.y, self.U.row_fold, seed=self.seed)
            self.log(f"nonlinear reference over {len(channels)} channels fitted in {time.time() - t:.0f}s")
        return self._nl[k]

    def close_pairs(self) -> pd.DataFrame:
        if self._pairs is None:
            t = time.time()
            self._pairs = build_close_isomer_pairs(self.U, progress=self.log)
            self.log(f"close-isomer pairs: {len(self._pairs)} in {time.time() - t:.0f}s")
        return self._pairs

    # -- one arm (out of fold over 5 outer folds)
    def _arm(self, lin: Sequence[np.ndarray], lin_names: Sequence[str], nl: dict | None, offset: np.ndarray | None,
             extra: Mapping[str, tuple[np.ndarray, np.ndarray] | dict] | None = None) -> _Arm:
        """Fit on outer-train, score outer-test, for each fold. `extra` columns: name -> per-row array (fixed) or a
        per-fold dict {fold: (train_vals, test_vals)} aligned to that fold's train/test rows."""
        U = self.U
        nll = np.full(U.n_molecules, np.nan)
        z_all = np.full(len(U.rows), np.nan)
        weights = {}
        mol_fold = U.mol_fold
        for f in DEV_FOLDS:
            gte = mol_fold == f
            if not gte.any():
                continue
            gtr = ~gte
            r_tr, p_tr, a_tr = _sub_groups(U.group_ptr, U.answer_idx, gtr)
            r_te, p_te, a_te = _sub_groups(U.group_ptr, U.answer_idx, gte)
            cols_tr = [x[r_tr] for x in lin]
            cols_te = [x[r_te] for x in lin]
            names = list(lin_names)
            if nl is not None:
                nf = nl[f]
                # nl train/test idx are global row indices in ascending order == r_tr / r_te order
                if not (np.array_equal(nf["train_idx"], r_tr) and np.array_equal(nf["test_idx"], r_te)):
                    raise AssertionError("nonlinear reference rows are not aligned with the outer fold")
                cols_tr += [nf["train"][:, 0], nf["train"][:, 1]]
                cols_te += [nf["test"][:, 0], nf["test"][:, 1]]
                names += ["nl_hgb", "nl_mlp"]
            for en, ev in (extra or {}).items():
                if isinstance(ev, dict):
                    tr_v, te_v = ev[f]
                else:
                    tr_v, te_v = ev[r_tr], ev[r_te]
                cols_tr.append(np.asarray(tr_v, dtype=np.float64))
                cols_te.append(np.asarray(te_v, dtype=np.float64))
                names.append(en)
            Xtr = np.column_stack(cols_tr) if cols_tr else np.zeros((len(r_tr), 0))
            Xte = np.column_stack(cols_te) if cols_te else np.zeros((len(r_te), 0))
            off_tr = offset[r_tr] if offset is not None else None
            off_te = offset[r_te] if offset is not None else None
            w = conditional_logit_fit(Xtr, p_tr, a_tr, offset=off_tr, l2=self.l2)
            nll[np.flatnonzero(gte)] = conditional_logit_nll(w, Xte, p_te, a_te, off_te)
            z = (Xte @ w if Xte.shape[1] else np.zeros(len(r_te))) + (off_te if off_te is not None else 0.0)
            z_all[r_te] = z
            weights[f] = [float(x) for x in w]
            weights.setdefault("names", names)
        return _Arm(nll=nll, z=z_all, weights=weights)

    def ref_arm(self, basis: str, scale: str, kind: str, exclude: Sequence[str] = ()) -> _Arm:
        """Reference arm: kind in {"linear", "nonlinear", "union"}; prior offset for B_full; cached."""
        chans, off_name = self.basis(basis, exclude)
        key = (basis, scale, kind, tuple(chans))
        if key not in self._ref:
            self._ref[key] = self._arm_with(basis, scale, kind, chans, off_name, None)
        return self._ref[key]

    def _arm_with(self, basis: str, scale: str, kind: str, chans: Sequence[str], off_name: str | None, extra) -> _Arm:
        lin = [self.feat(c, scale) for c in chans] if kind in ("linear", "union") else []
        lin_names = list(chans) if kind in ("linear", "union") else []
        nl = self.nl_ref(list(chans)) if kind in ("nonlinear", "union") else None
        off = self.vals[off_name] if off_name is not None else None
        if off is not None:
            off = np.where(np.isfinite(off), off, np.nanmin(off) if np.isfinite(off).any() else 0.0)
        return self._arm(lin, lin_names, nl, off, extra)


FoldRaw = dict  # {outer_fold: (train_raw, test_raw)} in the order of that fold's train / test rows


def call_signal_folds(sc: "Scorecard", fn: Callable, rows: pd.DataFrame | None = None) -> FoldRaw:
    """Call a fold-wise callable once per outer fold: fn(outer_fold, train_rows, test_rows) -> (train, test).

    `rows` (default: the Universe rows) lets a control pass modified rows, e.g. stereo-stripped SMILES."""
    U = sc.U
    src = U.rows if rows is None else rows
    out = {}
    for f in DEV_FOLDS:
        gte = U.mol_fold == f
        if not gte.any():
            continue
        r_tr, _, _ = _sub_groups(U.group_ptr, U.answer_idx, ~gte)
        r_te, _, _ = _sub_groups(U.group_ptr, U.answer_idx, gte)
        tr_raw, te_raw = fn(f, src.iloc[r_tr].reset_index(drop=True), src.iloc[r_te].reset_index(drop=True))
        tr_raw = np.asarray(tr_raw, dtype=np.float64)
        te_raw = np.asarray(te_raw, dtype=np.float64)
        if tr_raw.shape != (len(r_tr),) or te_raw.shape != (len(r_te),):
            raise ValueError(f"fold {f}: callable returned shapes {tr_raw.shape}, {te_raw.shape}; expected "
                             f"({len(r_tr)},), ({len(r_te)},)")
        out[f] = (tr_raw, te_raw)
    return out


def _signal_arrays(sc: "Scorecard", signal: Any, scale: str, coverage_rows: np.ndarray | None) -> dict | np.ndarray:
    """Transform a signal (per-row array, or FoldRaw from call_signal_folds) to a model column; zero outside coverage."""
    U = sc.U
    if isinstance(signal, dict):
        out = {}
        for f, (tr_raw, te_raw) in signal.items():
            gte = U.mol_fold == f
            r_tr, p_tr, _ = _sub_groups(U.group_ptr, U.answer_idx, ~gte)
            r_te, p_te, _ = _sub_groups(U.group_ptr, U.answer_idx, gte)
            tr_v = _transform(np.asarray(tr_raw, dtype=np.float64), p_tr, scale)
            te_v = _transform(np.asarray(te_raw, dtype=np.float64), p_te, scale)
            if coverage_rows is not None:
                tr_v = np.where(coverage_rows[r_tr], tr_v, 0.0)
                te_v = np.where(coverage_rows[r_te], te_v, 0.0)
            out[f] = (tr_v, te_v)
        return out
    v = _transform(np.asarray(signal, dtype=np.float64), U.group_ptr, scale)
    if coverage_rows is not None:
        v = np.where(coverage_rows, v, 0.0)
    return v


def _fold_test_rows(sc: "Scorecard", folds: FoldRaw) -> np.ndarray:
    """Per-row test-fold raw values of a FoldRaw."""
    U = sc.U
    out = np.full(len(U.rows), np.nan)
    for f, (_, te) in folds.items():
        r_te, _, _ = _sub_groups(U.group_ptr, U.answer_idx, U.mol_fold == f)
        out[r_te] = te
    return out


def _oof_signal_rows(sc: Scorecard, cols: dict | np.ndarray) -> np.ndarray:
    """Per-row test-fold values of a (possibly per-fold) signal column."""
    if not isinstance(cols, dict):
        return cols
    U = sc.U
    out = np.full(len(U.rows), np.nan)
    for f, (_, te) in cols.items():
        r_te, _, _ = _sub_groups(U.group_ptr, U.answer_idx, U.mol_fold == f)
        out[r_te] = te
    return out


def _population_summary(sc: Scorecard, per_mol: np.ndarray, *, n_boot: int, seed: int,
                        mol_mask: np.ndarray | None = None, with_component: bool = True) -> dict[str, Any]:
    U = sc.U
    ds = U.mol_dataset
    scaf = U.molecules["scaffold_group_id"].astype(str).to_numpy()
    comp = U.molecules["component_id"].astype(str).to_numpy()
    m = np.isfinite(per_mol) if mol_mask is None else (np.isfinite(per_mol) & mol_mask)
    out: dict[str, Any] = {}
    w_np = {NP_EQ_DATASETS[0]: 0.5, NP_EQ_DATASETS[1]: 0.5}
    out["np_eq"] = cluster_bootstrap_ci(per_mol[m], scaf[m], ds[m], w_np, n_boot=n_boot, seed=seed)
    if with_component:
        c = cluster_bootstrap_ci(per_mol[m], comp[m], ds[m], w_np, n_boot=n_boot, seed=seed + 1)
        out["np_eq"]["component_lo"], out["np_eq"]["component_hi"] = c["lo"], c["hi"]
    for d in DEV_DATASETS:
        out[DATASET_SHORT[d]] = cluster_bootstrap_ci(per_mol[m], scaf[m], ds[m], {d: 1.0}, n_boot=n_boot, seed=seed)
    return out


def _round(x: Any, nd: int = 6) -> Any:
    if isinstance(x, dict):
        return {k: _round(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, nd) for v in x]
    if isinstance(x, (np.floating, float)):
        xf = float(x)
        return round(xf, nd) if math.isfinite(xf) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _pair_auc(values: np.ndarray, pairs: pd.DataFrame, mask: np.ndarray | None = None) -> dict[str, Any]:
    if len(pairs) == 0:
        return {"n_pairs": 0}
    p = pairs if mask is None else pairs[mask]
    if len(p) == 0:
        return {"n_pairs": 0}
    va = values[p["ans_row"].to_numpy()]
    vr = values[p["riv_row"].to_numpy()]
    win = np.where(va > vr, 1.0, np.where(va == vr, 0.5, 0.0))
    per_mol = pd.Series(win).groupby(p["group"].to_numpy()).mean()
    return {"n_pairs": int(len(p)), "n_molecules": int(per_mol.size), "auc_pair_weighted": float(win.mean()),
            "auc_molecule_macro": float(per_mol.mean())}


def _close_isomer_auc(values: np.ndarray, pairs: pd.DataFrame) -> dict[str, Any]:
    if len(pairs) == 0:
        return {"all": {"n_pairs": 0}}
    clean = ~pairs["is_tautomer"].to_numpy(dtype=bool)
    out = {"all": _pair_auc(values, pairs), "tautomer_clean": _pair_auc(values, pairs, clean)}
    for d in DEV_DATASETS:
        dm = (pairs["dataset"] == d).to_numpy()
        out[f"tautomer_clean_{DATASET_SHORT[d]}"] = _pair_auc(values, pairs, dm & clean)
    by_edit = {}
    for e in sorted(pairs["edit_type"].unique()):
        em = (pairs["edit_type"] == e).to_numpy() & clean
        if em.any():
            by_edit[e] = _pair_auc(values, pairs, em)
    out["tautomer_clean_by_edit_type"] = by_edit
    return out


def standalone_dnll(sc: Scorecard, cols: dict | np.ndarray, *, group_ptr: np.ndarray | None = None,
                    answer_idx: np.ndarray | None = None, mol_fold: np.ndarray | None = None) -> np.ndarray:
    """Per-molecule OOF dNLL = log K - NLL(beta_{-f} * S) with beta >= 0 fit on the other folds."""
    U = sc.U
    gp = U.group_ptr if group_ptr is None else group_ptr
    ai = U.answer_idx if answer_idx is None else answer_idx
    mf = U.mol_fold if mol_fold is None else mol_fold
    out = np.full(len(gp) - 1, np.nan)
    for f in DEV_FOLDS:
        gte = mf == f
        if not gte.any():
            continue
        r_tr, p_tr, a_tr = _sub_groups(gp, ai, ~gte)
        r_te, p_te, a_te = _sub_groups(gp, ai, gte)
        if isinstance(cols, dict):
            xtr, xte = cols[f]
        else:
            xtr, xte = cols[r_tr], cols[r_te]
        w = conditional_logit_fit(np.asarray(xtr)[:, None], p_tr, a_tr, l2=sc.l2)
        nll = conditional_logit_nll(w, np.asarray(xte)[:, None], p_te, a_te)
        out[np.flatnonzero(gte)] = np.log(np.diff(p_te)) - nll
    return out


def _axis_a_standalone(sc: Scorecard, raw_cols: Mapping[str, dict | np.ndarray]) -> dict[str, Any]:
    U = sc.U
    logk = np.log(U.set_size.astype(np.float64))
    out = {}
    for scale, cols in raw_cols.items():
        d = standalone_dnll(sc, cols)
        entry = {}
        for ds in DEV_DATASETS:
            m = U.mol_dataset == ds
            if m.any():
                entry[DATASET_SHORT[ds]] = {"dnll_samef": float(np.nanmean(d[m])),
                                            "pct_log_k": float(np.nanmean(d[m]) / np.mean(logk[m])),
                                            "n_molecules": int(m.sum())}
        npm = [entry[DATASET_SHORT[x]]["dnll_samef"] for x in NP_EQ_DATASETS if DATASET_SHORT[x] in entry]
        entry["np_eq_dnll_samef"] = float(np.mean(npm)) if len(npm) == 2 else float("nan")
        out[scale] = entry
    return out


def _cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(bool)
    b = b.astype(bool)
    po = float((a == b).mean())
    pa, pb = float(a.mean()), float(b.mean())
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def _effective_rank(cols: Mapping[str, np.ndarray]) -> dict[str, Any]:
    names = list(cols)
    X = np.column_stack([cols[n] for n in names])
    ok = np.isfinite(X).all(1)
    X = X[ok]
    sd = X.std(0)
    keep = sd > 1e-12
    C = np.corrcoef(X[:, keep], rowvar=False)
    ev = np.sort(np.linalg.eigvalsh(C))[::-1]
    tot = ev.sum()
    pr = float(tot ** 2 / np.sum(ev ** 2))
    pos = ev[ev > 0]
    pnorm = pos / pos.sum()
    shannon = float(np.exp(-np.sum(pnorm * np.log(pnorm))))
    return {"channels": [n for n, k in zip(names, keep) if k], "n_rows": int(ok.sum()), "eigenvalues": ev.tolist(),
            "n_negative_eigenvalues": int((ev < 0).sum()), "min_eigenvalue": float(ev[-1]),
            "d_eff_participation_ratio": pr, "shannon_effective_rank": shannon,
            "note": "eigenvalues reported unclipped; Shannon rank uses the positive part and says so here"}


def evaluate_signal(
    U_or_sc: Universe | Scorecard,
    signal: pd.DataFrame | np.ndarray | Callable,
    *,
    name: str = "S",
    population: str | None = None,
    exclude_from_basis: Sequence[str] = (),
    coverage_mask: pd.Series | None = None,
    null_scores: pd.DataFrame | None = None,
    twin_scores: pd.DataFrame | None = None,
    blind_scores: pd.DataFrame | None = None,
    stereo_scores: pd.DataFrame | None = None,
    n_knockoffs: int = 20,
    n_boot: int = 2000,
    seed: int = 0,
    axis_b: bool = True,
    axis_c: bool = True,
    clone_err: float | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Score one candidate signal on Axes A, B and C. See the module docstring for the signal contract.

    `exclude_from_basis` removes channels from B_full / B_spec / B_neural (leave-one-channel-out: testing H1 keeps H2).
    `coverage_mask` (bool per (dataset, molecule_id), from acquisition metadata only) zeroes the signal outside
    coverage in both arms and adds the covered-population estimand next to the full-population non-harm bound.

    Controls: `null_scores` is a frame (KEY_COLS + donor_molecule_id + score = S(c|s_donor)) or, for a callable signal, a
    callable with the same fold contract returning the donor-mean S(c|s') per row. `blind_scores` (S(c|empty)) and
    `stereo_scores` (S(strip_stereo(c)|s)) are frames keyed on KEY_COLS or fold-wise callables; with a callable signal,
    `stereo_scores="strip"` makes the harness call the signal again on rows whose SMILES have stereo removed (preferred:
    passing the signal itself as its own stereo control proves nothing). `twin_scores` is a frame
    (dataset, spectrum_molecule_id, candidate_key or candidate_smiles, score); for an array signal it is derived from
    the rows themselves.
    """
    t0 = time.time()
    if isinstance(U_or_sc, Scorecard):
        sc = U_or_sc
        if population not in (None, sc.U.population, "all"):
            raise ValueError("restrict the Universe before building the Scorecard")
    else:
        sc = Scorecard(U_or_sc.restrict(population), seed=seed, log=log)
    U = sc.U
    lg = log or sc.log

    # resolve the signal
    if isinstance(signal, pd.DataFrame):
        raw = U.align(signal, "score")
    elif callable(signal):
        raw = None
    else:
        raw = np.asarray(signal, dtype=np.float64)
        if len(raw) != len(U.rows):
            raise ValueError("array signal must have one value per Universe row")
    sig_obj = raw if raw is not None else call_signal_folds(sc, signal)
    raw_test = raw if raw is not None else _fold_test_rows(sc, sig_obj)

    cov_rows = None
    cov_mol = None
    if coverage_mask is not None:
        cm = coverage_mask.copy()
        cm.index = [tuple(map(str, i)) for i in cm.index]
        cov_mol = np.array([bool(cm.get((d, str(m)), False)) for d, m in zip(U.mol_dataset, U.molecules["molecule_id"])])
        cov_rows = cov_mol[U.row_group]

    res: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "signal": name,
        "population": U.population,
        "n_molecules": int(U.n_molecules),
        "n_rows_same_formula": int(len(U.rows)),
        "exclude_from_basis": list(exclude_from_basis),
        "signal_coverage": {
            "frac_rows_finite": float(np.isfinite(raw_test).mean()),
            "n_rows_nan_as_zero_evidence": int((~np.isfinite(raw_test)).sum()),
            "source": "array" if raw is not None else "callable (outer-test values)",
            "coverage_mask": None if cov_mol is None else {"n_covered_molecules": int(cov_mol.sum()),
                                                           "n_uncovered_molecules": int((~cov_mol).sum())},
        },
        "gate_thresholds": GATE_STAGE0,
    }
    cols = {s: _signal_arrays(sc, sig_obj, s, cov_rows) for s in ("native", "rank_normal")}

    # P1 spectrum-centered score
    s_star_cols = None
    p1: dict[str, Any] = {"status": "NOT_PROVIDED"}
    if null_scores is not None:
        if raw is None:
            if not callable(null_scores):
                raise ValueError("a callable signal needs a callable null_scores(outer_fold, train_rows, test_rows) "
                                 "returning the donor-mean S(c|s') for each row")
            nf = call_signal_folds(sc, null_scores)
            s_null = nf
            s_star = {f: (sig_obj[f][0] - nf[f][0], sig_obj[f][1] - nf[f][1]) for f in nf}
            nt = _fold_test_rows(sc, nf)
            grp_ok = np.isfinite(np.add.reduceat(np.where(np.isfinite(nt), 1.0, np.nan), U.group_ptr[:-1]))
            st = {"n_query_molecules": int(U.n_molecules), "n_unmatched_molecules": int((~grp_ok).sum()),
                  "frac_rows_with_null": float(np.isfinite(nt).mean())}
        else:
            if callable(null_scores):
                null_scores = pd.DataFrame({**{c: U.rows[c] for c in KEY_COLS}, "donor_molecule_id": "callable",
                                            "score": _fold_test_rows(sc, call_signal_folds(sc, null_scores))})
            s_star, s_null, st = spectrum_centered_scores(U, raw, null_scores)
        p1 = {"status": "COMPUTED", **st}
        s_star_cols = {s: _signal_arrays(sc, s_star, s, cov_rows) for s in ("native", "rank_normal")}
        s_null_cols = {s: _signal_arrays(sc, s_null, s, cov_rows) for s in ("native", "rank_normal")}

    # Axis A
    pairs = sc.close_pairs()
    oof_native = _oof_signal_rows(sc, cols["native"])
    axis_a: dict[str, Any] = {
        "standalone_oof_same_formula": _axis_a_standalone(sc, cols),
        "close_isomer_auc": _close_isomer_auc(oof_native, pairs),
    }
    if s_star_cols is not None:
        axis_a["standalone_oof_same_formula_s_star"] = _axis_a_standalone(sc, s_star_cols)
        axis_a["close_isomer_auc_s_star"] = _close_isomer_auc(_oof_signal_rows(sc, s_star_cols["native"]), pairs)
    axis_a["p1_spectrum_centered"] = p1
    if twin_scores is not None or raw is not None:
        tw_pairs = build_twin_swap_pairs(U)
        ts = twin_scores if twin_scores is not None else twin_scores_from_rows(U, raw)
        axis_a["p2_twin_swap"] = twin_swap_statistic(tw_pairs, ts, n_boot=n_boot, seed=seed)
    else:
        axis_a["p2_twin_swap"] = {"status": "NOT_PROVIDED"}
    p3: dict[str, Any] = {}
    if blind_scores is not None:
        bl = _fold_test_rows(sc, call_signal_folds(sc, blind_scores)) if callable(blind_scores) else U.align(blind_scores, "score")
        auc = _close_isomer_auc(within_set_fill_center(bl, U.group_ptr), pairs)
        clean = ~pairs["is_tautomer"].to_numpy(dtype=bool) if len(pairs) else np.zeros(0, bool)
        if len(pairs) and clean.any():
            p = pairs[clean]
            v = within_set_fill_center(bl, U.group_ptr)
            win = np.where(v[p["ans_row"]] > v[p["riv_row"]], 1.0, np.where(v[p["ans_row"]] == v[p["riv_row"]], 0.5, 0.0))
            ci = cluster_bootstrap_ci(win - 0.5, U.molecules["scaffold_group_id"].astype(str).to_numpy()[p["group"]],
                                      n_boot=n_boot, seed=seed)
            chance = bool(ci["lo"] <= 0.0 <= ci["hi"])
        else:
            ci, chance = {}, False
        p3["spectrum_blind"] = {"auc": auc.get("tautomer_clean", auc.get("all")), "auc_minus_half_ci": ci,
                                "status": "PASS" if chance else "FAIL"}
    else:
        p3["spectrum_blind"] = {"status": "NOT_PROVIDED"}
    if stereo_scores is not None:
        n_changed = None
        if isinstance(stereo_scores, str):
            if stereo_scores != "strip" or not callable(signal):
                raise ValueError('stereo_scores="strip" needs a callable signal')
            flat = U.rows.copy()
            orig = flat["smiles"].astype(str).to_numpy()
            flat["smiles"] = [strip_stereo(x) for x in orig]
            n_changed = int((flat["smiles"].to_numpy() != np.array([Chem_canon(x) for x in orig])).sum())
            st_v = _fold_test_rows(sc, call_signal_folds(sc, signal, rows=flat))
        elif callable(stereo_scores):
            st_v = _fold_test_rows(sc, call_signal_folds(sc, stereo_scores))
        else:
            st_v = U.align(stereo_scores, "score")
        ref_v = raw if raw is not None else _fold_test_rows(sc, sig_obj)
        diff = np.abs(ref_v - st_v)
        ok = np.isfinite(diff)
        mx = float(diff[ok].max()) if ok.any() else float("nan")
        p3["stereo_invariance"] = {"max_abs_diff": mx, "n_rows_over_1e-4": int((diff[ok] >= 1e-4).sum()),
                                   "n_rows_compared": int(ok.sum()), "n_rows_with_stereo_removed": n_changed,
                                   "mode": "harness_strip" if n_changed is not None else "caller_supplied",
                                   "status": "PASS" if ok.any() and mx < 1e-4 else "FAIL"}
    else:
        p3["stereo_invariance"] = {"status": "NOT_PROVIDED"}
    axis_a["p3_purity"] = p3
    res["axis_a"] = axis_a
    lg(f"[{name}] axis A done ({time.time() - t0:.0f}s)")

    if not axis_c:
        res["axis_c"] = {"status": "NOT_RUN"}
        res["gate_stage0"] = {"status": "NOT_RUN", "go": False}
        res["seconds"] = round(time.time() - t0, 1)
        return _round(res)

    # Axis C
    axis_c_res: dict[str, Any] = {}
    union_rows: dict[str, Any] = {}
    variants = {"S": cols}
    if s_star_cols is not None:
        variants["S_star"] = s_star_cols
        variants["S_null"] = s_null_cols
    for basis in ("B_full", "B_spec"):
        chans, off_name = sc.basis(basis, exclude_from_basis)
        for scale in ("native", "rank_normal"):
            for vname, vcols in variants.items():
                entry = {}
                for kind in ("union", "linear", "nonlinear"):
                    ref = sc.ref_arm(basis, scale, kind, exclude_from_basis)
                    arm = sc._arm_with(basis, scale, kind, chans, off_name, {"S": vcols[scale]})
                    d = ref.nll - arm.nll
                    e = {"population": _population_summary(sc, d, n_boot=n_boot, seed=seed, with_component=(kind == "union")),
                         "s_weight_by_fold": {f: w[-1] for f, w in arm.weights.items() if f != "names"}}
                    if cov_mol is not None:
                        e["covered_population"] = _population_summary(sc, d, n_boot=n_boot, seed=seed, mol_mask=cov_mol,
                                                                      with_component=False)
                    entry[kind] = e
                    if kind == "union" and vname == "S" and basis == "B_full" and scale == "native":
                        union_rows["ref"], union_rows["arm"], union_rows["d"] = ref, arm, d
                    if kind == "union" and vname == "S":
                        union_rows[(basis, scale)] = d
                lin = entry["linear"]["population"]["np_eq"]["point"]
                nonl = entry["nonlinear"]["population"]["np_eq"]["point"]
                entry["stronger_of_linear_nonlinear_np_eq"] = min(lin, nonl)
                axis_c_res[f"{basis}|{scale}|{vname}"] = entry
        lg(f"[{name}] axis C {basis} done ({time.time() - t0:.0f}s)")
    if s_star_cols is not None:
        dS = union_rows[("B_full", "native")]
        ref = sc.ref_arm("B_full", "native", "union", exclude_from_basis)
        chans, off_name = sc.basis("B_full", exclude_from_basis)
        arm_null = sc._arm_with("B_full", "native", "union", chans, off_name, {"S": s_null_cols["native"]})
        dN = ref.nll - arm_null.nll
        axis_c_res["p1_paired_dnll_S_minus_S_null"] = _population_summary(sc, dS - dN, n_boot=n_boot, seed=seed,
                                                                       with_component=False)["np_eq"]

    # knockoffs (B_full union, rank-normal scale)
    ko: dict[str, Any] = {"n_knockoffs": int(n_knockoffs)}
    chans_full, off_full = sc.basis("B_full", exclude_from_basis)
    kfeat_names = chans_full + ([off_full] if off_full else [])
    Fk = np.column_stack([sc.feat(c, "rank_normal") for c in kfeat_names])
    s_rn = _oof_signal_rows(sc, cols["rank_normal"])
    g_hat, r2 = knockoff_base(s_rn, Fk, U.row_fold, seed=seed)
    ko["fit"] = r2
    if n_knockoffs > 0:
        resid_sd = float(np.std(s_rn - g_hat))
        rng = np.random.default_rng(seed + 12345)
        ref = sc.ref_arm("B_full", "rank_normal", "union", exclude_from_basis)
        vals = []
        for k in range(n_knockoffs):
            s_ko = g_hat + resid_sd * rng.standard_normal(len(g_hat))
            ko_col = _transform(s_ko, U.group_ptr, "rank_normal")
            if cov_rows is not None:
                ko_col = np.where(cov_rows, ko_col, 0.0)
            arm = sc._arm_with("B_full", "rank_normal", "union", chans_full, off_full, {"S": ko_col})
            d = ref.nll - arm.nll
            ds = U.mol_dataset
            vals.append(0.5 * np.nanmean(d[ds == NP_EQ_DATASETS[0]]) + 0.5 * np.nanmean(d[ds == NP_EQ_DATASETS[1]]))
        q = float(np.quantile(vals, GATE_STAGE0["knockoff_quantile"]))
        s_val = axis_c_res["B_full|rank_normal|S"]["union"]["population"]["np_eq"]["point"]
        ko.update({"np_eq_dnll_knockoffs": vals, "q95": q, "signal_np_eq_dnll": s_val, "pass": bool(s_val > q)})
    axis_c_res["knockoff"] = ko
    res["axis_c"] = axis_c_res
    lg(f"[{name}] knockoffs done ({time.time() - t0:.0f}s)")

    # Axis B (descriptive)
    if axis_b:
        b: dict[str, Any] = {"one_minus_r2_nl_B_full": r2}
        neural = basis_members(sc.reg, "B_neural", exclude=exclude_from_basis)
        Fn = np.column_stack([sc.feat(c, "rank_normal") for c in neural])
        _, r2n = knockoff_base(s_rn, Fn, U.row_fold, seed=seed)
        b["one_minus_r2_nl_B_neural"] = r2n
        clean = ~pairs["is_tautomer"].to_numpy(dtype=bool) if len(pairs) else np.zeros(0, bool)
        if len(pairs) and clean.any():
            p = pairs[clean]
            ai, ri = p["ans_row"].to_numpy(), p["riv_row"].to_numpy()
            e_s = ~(oof_native[ai] > oof_native[ri])
            kap = {}
            for c in chans_full + ([off_full] if off_full else []):
                v = sc.feat(c, "native")
                e_c = ~(v[ai] > v[ri])
                kap[c] = {"kappa": _cohen_kappa(e_s, e_c), "p_err_c_given_err_s": float(e_c[e_s].mean()) if e_s.any() else None}
            b["close_isomer_error_agreement"] = kap
            ref, arm = union_rows["ref"], union_rows["arm"]
            ref_err = ~(ref.z[ai] > ref.z[ri])
            new_err = ~(arm.z[ai] > arm.z[ri])
            rescued = int((ref_err & ~new_err).sum())
            broken = int((~ref_err & new_err).sum())
            err = (rescued - broken) / len(p)
            b["error_rescue"] = {"n_pairs": int(len(p)), "rescued": rescued, "broken": broken, "err_net_rate": err,
                                 "clone_err": clone_err, "err_minus_clone": (err - clone_err) if clone_err is not None else None}
        # replacement test (linear, native, + prior offset): B_full \ {j} + S vs B_full
        repl = {}
        base_ref = sc.ref_arm("B_full", "native", "linear", exclude_from_basis)
        for j in chans_full:
            rest = [c for c in chans_full if c != j]
            arm = sc._arm_with("B_full", "native", "linear", rest, off_full, {"S": cols["native"]})
            d = base_ref.nll - arm.nll
            repl[j] = _population_summary(sc, d, n_boot=n_boot, seed=seed, with_component=False)["np_eq"]
        b["replacement_B_full_minus_j_plus_S"] = repl
        er_cols = {c: sc.feat(c, "rank_normal") for c in neural}
        er_cols[name] = s_rn
        b["effective_rank_B_neural_plus_S"] = _effective_rank(er_cols)
        b["effective_rank_B_neural"] = _effective_rank({c: sc.feat(c, "rank_normal") for c in neural})
        res["axis_b"] = b
        lg(f"[{name}] axis B done ({time.time() - t0:.0f}s)")

    res["gate_stage0"] = stage0_gate(res)
    res["seconds"] = round(time.time() - t0, 1)
    return _round(res)


PURITY_PASS = "PASS"
PURITY_UNCHECKED = "INCONCLUSIVE_UNCHECKED"


def _purity_status(res: Mapping[str, Any]) -> dict[str, str]:
    """P1, P2, P3 statuses. A control that was not run is INCONCLUSIVE_UNCHECKED, never PASS."""
    a = res["axis_a"]
    ac = res.get("axis_c", {})
    p1 = PURITY_UNCHECKED
    if a.get("p1_spectrum_centered", {}).get("status") == "COMPUTED" and "B_full|native|S_star" in ac:
        s_star = ac["B_full|native|S_star"]["union"]["population"]["np_eq"]
        p1 = PURITY_PASS if (s_star["lo"] is not None and s_star["lo"] > 0) else "FAIL"
    p2 = a.get("p2_twin_swap", {}).get("status", "NOT_PROVIDED")
    p2 = PURITY_UNCHECKED if p2 == "NOT_PROVIDED" else p2
    p3 = a.get("p3_purity", {})
    p3b = p3.get("spectrum_blind", {}).get("status", "NOT_PROVIDED")
    p3s = p3.get("stereo_invariance", {}).get("status", "NOT_PROVIDED")
    return {
        "p1_spectrum_centered": p1,
        "p2_twin_swap_public_np": p2,
        "p3_spectrum_blind": PURITY_UNCHECKED if p3b == "NOT_PROVIDED" else p3b,
        "p3_stereo_invariance": PURITY_UNCHECKED if p3s == "NOT_PROVIDED" else p3s,
    }


def stage0_gate(res: Mapping[str, Any]) -> dict[str, Any]:
    """Stage 0 decision from an evaluate_signal result. Fail-closed.

    `go` requires every Axis C check (B_full and B_spec thresholds with scaffold CI_lo > 0, knockoff above the 95th
    percentile, no-harm guards) AND every purity control P1, P2, P3 = PASS. A control that was not run
    (INCONCLUSIVE_UNCHECKED) or lacked support (INCONCLUSIVE_LOW_SUPPORT) blocks `go`. Multiplicity across families is
    applied afterwards by `apply_holm_gate`.
    """
    ac = res["axis_c"]
    if ac.get("status") == "NOT_RUN":
        return {"status": "NOT_RUN", "go": False}
    fn = ac["B_full|native|S"]["union"]["population"]
    fr = ac["B_full|rank_normal|S"]["union"]["population"]
    sn = ac["B_spec|native|S"]["union"]["population"]
    t = GATE_STAGE0

    def _ge(x: Any, thr: float) -> bool:
        return x is not None and math.isfinite(float(x)) and float(x) >= thr

    def _gt0(x: Any) -> bool:
        return x is not None and math.isfinite(float(x)) and float(x) > 0

    gn = fn["gnps_0_4"]["point"]
    th = fn["timsbench"]["hi"]
    axis_c_checks = {
        "b_full_native_np_eq_ge_min": _ge(fn["np_eq"]["point"], t["b_full_np_eq_min"]),
        "b_full_native_np_eq_ci_lo_gt0": _gt0(fn["np_eq"]["lo"]),
        "b_full_rank_normal_np_eq_ci_lo_gt0": _gt0(fr["np_eq"]["lo"]),
        "b_spec_native_np_eq_ge_min": _ge(sn["np_eq"]["point"], t["b_spec_np_eq_min"]),
        "knockoff_above_q95": bool(ac["knockoff"].get("pass", False)),
        "gnps_no_harm": True if gn is None else _ge(gn, t["gnps_min"]),
        "timsbench_no_ci_negative_drop": True if th is None else float(th) >= 0,
    }
    purity = _purity_status(res)
    purity_all_pass = all(v == PURITY_PASS for v in purity.values())
    if any(v == "FAIL" for v in purity.values()):
        purity_overall = "FAIL"
    elif purity_all_pass:
        purity_overall = PURITY_PASS
    else:
        purity_overall = "INCONCLUSIVE"
    axis_c_go = all(axis_c_checks.values())
    return {
        "axis_c_checks": axis_c_checks,
        "axis_c_go": bool(axis_c_go),
        "purity": purity,
        "purity_overall": purity_overall,
        "go": bool(axis_c_go and purity_all_pass),
        "p_one_sided_b_full_native_np_eq": fn["np_eq"]["p_le0"],
        "note": "go is fail-closed: unchecked purity controls block it; apply_holm_gate adds the multiplicity step",
    }


def apply_holm_gate(results: Mapping[str, Mapping[str, Any]], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Holm-Bonferroni across the families in `results` (name -> evaluate_signal output) on the primary estimand
    (B_full, native, NP_eq one-sided bootstrap p). Final `go_after_holm` = stage-0 `go` and Holm rejection."""
    pv = {k: r["gate_stage0"]["p_one_sided_b_full_native_np_eq"] for k, r in results.items()
          if r.get("gate_stage0", {}).get("p_one_sided_b_full_native_np_eq") is not None}
    holm = holm_bonferroni(pv, alpha=alpha)
    out = {}
    for k, r in results.items():
        h = holm.get(k, {"p": None, "p_holm": None, "reject": False})
        out[k] = {**h, "m_families": len(pv), "go": bool(r["gate_stage0"].get("go", False)),
                  "go_after_holm": bool(r["gate_stage0"].get("go", False) and h["reject"])}
    return out


def universe_report(U: Universe, pairs: pd.DataFrame | None = None) -> dict[str, Any]:
    m = U.molecules
    out: dict[str, Any] = {
        "population": U.population,
        "n_molecules": int(U.n_molecules),
        "n_rows_same_formula": int(len(U.rows)),
        "per_dataset_molecules": {DATASET_SHORT[d]: int((U.mol_dataset == d).sum()) for d in DEV_DATASETS},
        "per_dataset_rows": {DATASET_SHORT[d]: int((U.rows["dataset"] == d).sum()) for d in DEV_DATASETS},
        "per_fold_molecules": {f: int((U.mol_fold == f).sum()) for f in DEV_FOLDS},
        "mean_k_same_formula": float(np.mean(U.set_size)),
        "split_counts": m["split"].value_counts().to_dict(),
        "n_inspected_in_population": int(m["inspected"].sum()),
        "n_external_check_molecules": _n_outside_dev_folds(m["fold"]),
        "fold_audit": audit_folds(U),
        "acquisition": {
            "ce_kind": m["ce_kind"].value_counts().to_dict(),
            "primary_adduct_class": m["primary_adduct_class"].value_counts().to_dict(),
            "polarity": m["polarity"].value_counts().to_dict(),
        },
        "provenance": U.provenance,
    }
    if U.cross_rows is not None:
        out["n_rows_cross_formula_shortlist"] = int(len(U.cross_rows))
    if pairs is not None and len(pairs):
        out["close_isomer_pairs"] = {
            "n_pairs": int(len(pairs)),
            "definition": "the single is_answer row vs each non-answer same-formula rival with Morgan-2 (2048 bit) "
                          "Tanimoto >= 0.50; rivals identical to the answer after stereo removal are excluded",
            "n_excluded_same_structure_rivals": int(pairs.attrs.get("n_excluded_same_structure_rivals", 0)),
            "n_molecules": int(pairs["group"].nunique()),
            "per_dataset": {DATASET_SHORT[d]: int((pairs["dataset"] == d).sum()) for d in DEV_DATASETS},
            "n_tautomer_flagged": int(pairs["is_tautomer"].sum()),
            "tautomer_reasons": pairs["tautomer_reason"].value_counts().to_dict(),
            "edit_types": pairs["edit_type"].value_counts().to_dict(),
        }
    return _round(out)
