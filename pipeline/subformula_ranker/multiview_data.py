"""Leak-free molecule-grouped multi-view data for W13-C1 MA-1A-Lite (`G` molecules x `V` views per micro-batch).

What this module adds on top of the unchanged single-view `data.py`:
  - MA-0B 3-key exclusion mask: `w13_ma0b_excluded_mol_idx.json` (1,311 `mol_idx` = 11 banned identity groups +
    1,300 duplicate representatives) is applied to the unified-pack molecule mask BEFORE any index is built, so an
    excluded molecule can never be a positive, a view, a hard negative or a validation molecule. Every collated
    batch is re-checked by `assert_batch_allowed` (raises `RuntimeError`).
  - T25 `[M+Na]+`-only ingestion: `load_t25_sodium_store` keeps ONLY `[M+Na]+` rows (drops the chance-level
    `[M+K]+` and `[M-H2O+H]+`), joins through T25's molecule sidecar (IK14 must equal the unified pack's IK14 at the
    same `mol_idx`), and requires the parquet metadata `already_styled=true`. Styled rows never receive PG-01
    style transfer again; they receive only PG-02 subformula-assignment dropout.
  - `MultiViewBatchSampler`: deterministic plan for global micro-batch `b` (epoch = b // batches_per_epoch,
    cursor = b % batches_per_epoch): `G` distinct molecules, `V ~ {1,2,3,4}` with `(0.20, 0.35, 0.30, 0.15)`,
    views chosen greedily for new polarity > new adduct > new collision-energy bin, never duplicated (a molecule with
    fewer spectra than `V` gets fewer views; the rest are padded with `view_mask=False`). `state_dict()` /
    `load_state_dict()` give an exact resume.
  - Hard-negative slates go through `sample_negatives_with_fallback`: the masked CSR slate may be shorter than `K`
    (small-slate fallback: the short slate is padded with `-1` and `hn_valid=False`, never with an unchecked molecule).

Zero imports from `pipeline.results.*` or `legacy-pipeline/`. Reads only the two static training packs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, Sampler

from pipeline.flare.graph_data import CompactGraphCache, collate_compact_graphs
from pipeline.subformula_ranker.data import (
    HardNegativeIndex,
    encode_adduct_id,
    encode_energy_vec,
    encode_polarity_id,
    filter_simulable_smiles,
    flatten_arrow_list_column,
    load_banned_ik14_file,
)
from pipeline.subformula_ranker.fp_targets import combine_pack_4262_with_r3
from pipeline.subformula_ranker.sim_augment import (
    RealTemplateBank,
    SimAugmentConfig,
    augment_sim_with_real_template,
    extract_real_template,
)
from pipeline.subformula_ranker.tokenizer import (
    TokenizerConfig,
    apply_sim_subformula_dropout,
    tokenize_spectrum,
)

EXCLUSION_FILE: Path = Path(__file__).resolve().parent / "w13_ma0b_excluded_mol_idx.json"
MA0B_ALLOWLIST_SHA256: str = "e3ec47428495a5066721551370d5c78a02cd09ff1b342b48270a9a4a5e50e7b2"
MA0B_N_EXCLUDED: int = 1311
MA0B_N_MOLECULES: int = 1705248
T25_SPECTRA_FILE: str = "alkali_dehyd_sim_spectra.parquet"
T25_MOLECULES_FILE: str = "alkali_dehyd_sim_molecules.parquet"
T25_KEEP_ADDUCT: str = "[M+Na]+"
V_CHOICES: tuple[int, ...] = (1, 2, 3, 4)
V_PROBS: tuple[float, ...] = (0.20, 0.35, 0.30, 0.15)  # E[V] = 2.40
SOURCE_NAMES: tuple[str, ...] = ("real_e180", "real_other", "sim", "t25")
SPEC_KEYS: tuple[str, ...] = (
    "cand_counts", "cand_feats", "cand_valid", "cand_ppm", "assigned_flag",
    "peak_mz", "peak_nl_mz", "peak_rel_inten", "peak_log_inten", "peak_mask",
)
RXN_SPEC_KEYS: tuple[str, ...] = ("cand_tier", "parent_counts")  # == multiview.RXN_SPEC_KEYS (tested)


# --------------------------------------------------------------------------------------------- MA-0B exclusion mask
def excluded_list_sha256(ids: Sequence[int]) -> str:
    """Digest of the sorted id list (`"1,2,3"` UTF-8); embedded in the JSON and re-checked on every load."""
    return hashlib.sha256(",".join(str(int(x)) for x in sorted(ids)).encode("utf-8")).hexdigest()


def load_excluded_mol_idx(path: str | Path = EXCLUSION_FILE, *, expected_n: int | None = MA0B_N_EXCLUDED) -> np.ndarray:
    """Load and verify the MA-0B exclusion list (schema, source SHA-256, count, embedded list digest)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != "w13_ma0b_excluded_mol_idx/v1":
        raise ValueError(f"{path}: unexpected schema {data.get('schema_version')!r}")
    if data.get("source_sha256") != MA0B_ALLOWLIST_SHA256:
        raise ValueError(f"{path}: source_sha256 does not match the reviewed MA-0B allowlist")
    ids = [int(x) for x in data["mol_idx"]]
    if excluded_list_sha256(ids) != data.get("mol_idx_sha256"):
        raise ValueError(f"{path}: embedded mol_idx list does not match its mol_idx_sha256")
    if len(set(ids)) != len(ids) or len(ids) != int(data.get("n_excluded", -1)):
        raise ValueError(f"{path}: duplicate ids or n_excluded mismatch")
    if expected_n is not None and len(ids) != int(expected_n):
        raise ValueError(f"{path}: {len(ids)} excluded ids != expected {expected_n}")
    return np.asarray(sorted(ids), dtype=np.int64)


def apply_exclusions(valid_mol_mask: np.ndarray, excluded: np.ndarray) -> np.ndarray:
    """Return a copy of `valid_mol_mask` with every excluded `mol_idx` set False (ids must be in range)."""
    out = np.asarray(valid_mol_mask, dtype=np.bool_).copy()
    ex = np.asarray(excluded, dtype=np.int64)
    if ex.size and (ex.min() < 0 or ex.max() >= out.size):
        raise ValueError(f"excluded mol_idx out of range [0, {out.size})")
    out[ex] = False
    return out


def assert_batch_allowed(batch: dict[str, Any], excluded: set[int] | frozenset[int]) -> None:
    """Fail closed if any positive or candidate molecule of a collated batch is excluded."""
    ids = set(int(x) for x in batch["mol_indices"].tolist()) | set(int(x) for x in batch["cand_mol_indices"].tolist())
    hit = ids & set(excluded)
    if hit:
        raise RuntimeError(f"STRICT EXCLUSION violated: excluded molecules entered a batch: {sorted(hit)[:10]}")


# --------------------------------------------------------------------------------------------- spectra stores
@dataclass
class SpectraStore:
    """Fork-safe flat NumPy spectra of one source, restricted to allowed molecules."""

    name: str
    mol_idx: np.ndarray
    adduct: np.ndarray
    polarity: np.ndarray
    pmz: np.ndarray
    ce: np.ndarray
    stepped: np.ndarray
    mz_vals: np.ndarray
    mz_offs: np.ndarray
    inten_vals: np.ndarray
    inten_offs: np.ndarray
    is_e180: np.ndarray
    already_styled: bool = False
    is_simulated: bool = False
    subformula_dropout: float | None = None  # PG-02 rate owned by the pack (T25: per-adduct metadata); None = the mix's rate

    def __len__(self) -> int:
        return int(self.mol_idx.size)

    def peaks(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        r = int(row)
        return (self.mz_vals[self.mz_offs[r]: self.mz_offs[r + 1]], self.inten_vals[self.inten_offs[r]: self.inten_offs[r + 1]])


_SPEC_COLS = ["mol_idx", "adduct", "polarity", "precursor_mz", "ce_ev", "is_stepped_ce", "is_e180", "mz", "inten"]


def _store_from_table(name: str, tbl: Any, keep: np.ndarray, *, styled: bool, simulated: bool) -> SpectraStore:
    mz_v, mz_o = flatten_arrow_list_column(tbl["mz"], keep)
    it_v, it_o = flatten_arrow_list_column(tbl["inten"], keep)
    return SpectraStore(
        name=name,
        mol_idx=tbl["mol_idx"].to_numpy(zero_copy_only=False)[keep].astype(np.int64),
        adduct=np.asarray(tbl["adduct"].to_pylist(), dtype=object)[keep],
        polarity=np.asarray(tbl["polarity"].to_pylist(), dtype=object)[keep],
        pmz=tbl["precursor_mz"].to_numpy(zero_copy_only=False)[keep].astype(np.float32),
        ce=tbl["ce_ev"].to_numpy(zero_copy_only=False)[keep].astype(np.float32),
        stepped=tbl["is_stepped_ce"].to_numpy(zero_copy_only=False)[keep].astype(np.bool_),
        mz_vals=mz_v, mz_offs=mz_o, inten_vals=it_v, inten_offs=it_o,
        is_e180=tbl["is_e180"].to_numpy(zero_copy_only=False)[keep].astype(np.bool_),
        already_styled=styled,
        is_simulated=simulated,
    )


def load_pack_store(path: str | Path, name: str, valid_mol_mask: np.ndarray, *, simulated: bool) -> SpectraStore:
    tbl = pq.read_table(path, columns=_SPEC_COLS)
    keep = np.asarray(valid_mol_mask)[tbl["mol_idx"].to_numpy(zero_copy_only=False)]
    return _store_from_table(name, tbl, keep, styled=False, simulated=simulated)


def load_t25_sodium_store(t25_dir: str | Path, valid_mol_mask: np.ndarray, unified_ik14: Sequence[str]) -> tuple[SpectraStore, dict[str, int]]:
    """Load ONLY T25 `[M+Na]+` rows (already styled), joined via T25's molecule sidecar to the unified index."""
    t25 = Path(t25_dir)
    meta = pq.ParquetFile(t25 / T25_SPECTRA_FILE).schema_arrow.metadata or {}
    if meta.get(b"already_styled") != b"true":
        raise ValueError("T25 spectra must carry parquet metadata already_styled=true (never re-apply PG-01)")
    try:
        pg02 = json.loads(meta[b"pg02_adduct_dropout_json"].decode("utf-8"))
        na_rate = float(pg02[T25_KEEP_ADDUCT])
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("T25 spectra must carry pg02_adduct_dropout_json with a [M+Na]+ rate (the pack's PG-02 contract)") from exc
    if not 0.0 <= na_rate < 1.0:
        raise ValueError(f"T25 [M+Na]+ PG-02 rate {na_rate} outside [0, 1)")
    tbl = pq.read_table(t25 / T25_SPECTRA_FILE, columns=_SPEC_COLS, filters=[("adduct", "==", T25_KEEP_ADDUCT)])
    adducts = set(tbl["adduct"].to_pylist())
    if adducts - {T25_KEEP_ADDUCT}:
        raise ValueError(f"T25 filter leaked non-sodium adducts: {sorted(adducts - {T25_KEEP_ADDUCT})}")
    side = pq.read_table(t25 / T25_MOLECULES_FILE, columns=["mol_idx", "ik14"])
    side_mid = side["mol_idx"].to_numpy(zero_copy_only=False).astype(np.int64)
    side_ik = side["ik14"].to_pylist()
    n_mols = len(unified_ik14)
    if side_mid.size and (side_mid.min() < 0 or side_mid.max() >= n_mols):
        raise ValueError("T25 sidecar mol_idx outside the unified pack index")
    bad = [int(m) for m, k in zip(side_mid, side_ik) if str(unified_ik14[int(m)])[:14] != str(k)[:14]]
    if bad:
        raise ValueError(f"T25 sidecar IK14 disagrees with the unified pack at mol_idx {bad[:5]}")
    in_side = np.zeros(n_mols, dtype=np.bool_)
    in_side[side_mid] = True
    mid = tbl["mol_idx"].to_numpy(zero_copy_only=False).astype(np.int64)
    if mid.size and (mid.min() < 0 or mid.max() >= n_mols):
        raise ValueError("T25 spectra mol_idx outside the unified pack index")
    keep = in_side[mid] & np.asarray(valid_mol_mask)[mid]
    store = _store_from_table("t25", tbl, keep, styled=True, simulated=True)
    store.subformula_dropout = na_rate
    stats = {"t25_na_rows_raw": int(mid.size), "t25_na_rows_kept": int(keep.sum()), "t25_na_pg02_rate_x100": int(round(na_rate * 100)),
             "t25_dropped_not_allowed": int((~keep).sum()), "t25_k_and_dehydrated_rows_loaded": 0}
    return store, stats


# --------------------------------------------------------------------------------------------- grouping helpers
@dataclass
class MolRowIndex:
    """`mol_idx -> rows` lookup over one store without a Python dict (sorted unique + offsets)."""

    uniq: np.ndarray
    order: np.ndarray
    starts: np.ndarray
    ends: np.ndarray

    @classmethod
    def build(cls, mol: np.ndarray) -> "MolRowIndex":
        order = np.argsort(mol, kind="stable")
        uniq, starts = np.unique(mol[order], return_index=True)
        ends = np.r_[starts[1:], len(order)].astype(np.int64)
        return cls(uniq.astype(np.int64), order.astype(np.int64), starts.astype(np.int64), ends)

    def rows(self, mol_idx: int) -> np.ndarray:
        i = int(np.searchsorted(self.uniq, int(mol_idx)))
        if i >= self.uniq.size or int(self.uniq[i]) != int(mol_idx):
            return np.zeros(0, dtype=np.int64)
        return self.order[self.starts[i]: self.ends[i]]


def sample_negatives_with_fallback(
    hard_negs: HardNegativeIndex | None, mol_idx: int, k: int, rng: np.random.Generator, valid_mol_mask: np.ndarray
) -> list[int]:
    """Masked same-formula slate of up to `k` (small-slate fallback = shorter list; never padded with extra mols)."""
    if hard_negs is None or k <= 0:
        return []
    ids = [int(x) for x in hard_negs.sample_for_mol(int(mol_idx), int(k), rng)]
    ids = [x for x in dict.fromkeys(ids) if x != int(mol_idx)]
    if any(not bool(valid_mol_mask[x]) for x in ids):
        raise RuntimeError(f"negative slate for mol {mol_idx} contains a masked molecule")
    return ids[: int(k)]


def _ce_bin(ce: float, stepped: bool) -> int:
    if not np.isfinite(ce) or ce < 0:
        return -1
    return int(ce // 5.0) + (1000 if stepped else 0)


def select_diverse_views(
    rows: Sequence[tuple[int, int]], stores: Sequence[SpectraStore], v: int, rng: np.random.Generator,
    must_first: Sequence[tuple[int, int]] = (),
) -> list[tuple[int, int]]:
    """Pick up to `v` distinct `(store_id, row)` views: new polarity > new adduct > new CE bin; random ties."""
    cand = list(dict.fromkeys(rows))
    perm = rng.permutation(len(cand)) if cand else np.zeros(0, dtype=np.int64)
    cand = [cand[int(i)] for i in perm]
    chosen: list[tuple[int, int]] = []
    pols: set[str] = set()
    adds: set[str] = set()
    ces: set[int] = set()

    def _take(c: tuple[int, int]) -> None:
        s = stores[c[0]]
        chosen.append(c)
        pols.add(str(s.polarity[c[1]]))
        adds.add(str(s.adduct[c[1]]))
        ces.add(_ce_bin(float(s.ce[c[1]]), bool(s.stepped[c[1]])))

    for c in must_first:
        if len(chosen) < v and c in cand and c not in chosen:
            _take(c)
    while len(chosen) < v:
        best, best_score = None, -1
        for c in cand:
            if c in chosen:
                continue
            s = stores[c[0]]
            score = (4 * (str(s.polarity[c[1]]) not in pols) + 2 * (str(s.adduct[c[1]]) not in adds)
                     + (_ce_bin(float(s.ce[c[1]]), bool(s.stepped[c[1]])) not in ces))
            if score > best_score:
                best, best_score = c, score
        if best is None:
            break
        _take(best)
    return chosen


# --------------------------------------------------------------------------------------------- the sampler
@dataclass(frozen=True)
class MultiViewMixConfig:
    """Molecule-level source mix (`real_only=True` forces 50:50 real_e180:real_other, zero simulated spectra)."""

    frac_e180: float = 0.25
    frac_real_other: float = 0.25
    frac_sim: float = 0.40
    frac_t25: float = 0.10
    real_only: bool = False
    real_other_upweight: float = 2.5
    sim_subformula_dropout: float = 0.20

    def fractions(self) -> np.ndarray:
        f = np.array([0.5, 0.5, 0.0, 0.0]) if self.real_only else np.array(
            [self.frac_e180, self.frac_real_other, self.frac_sim, self.frac_t25], dtype=np.float64)
        if abs(float(f.sum()) - 1.0) > 1e-6 or (f < 0).any():
            raise ValueError(f"source fractions must be >= 0 and sum to 1, got {f.tolist()}")
        return f


@dataclass
class SamplerState:
    epoch: int = 0
    cursor: int = 0


class MultiViewBatchSampler:
    """Deterministic, resumable plans for molecule-grouped micro-batches over real / sim / T25 stores."""

    def __init__(
        self,
        stores: dict[str, SpectraStore],
        valid_mol_mask: np.ndarray,
        hard_negs: HardNegativeIndex | None,
        *,
        formulas: Sequence[str],
        mix: MultiViewMixConfig = MultiViewMixConfig(),
        g: int = 16,
        batches_per_epoch: int = 2400,
        k_initial: int = 4,
        k_final: int = 8,
        k_ramp_micro_batch: int = 1_000_000_000,
        seed: int = 20261206,
        holdout_mols: Sequence[int] = (),
        force_v: int | None = None,
        probe_top_n: int = 0,
        v_choices: Sequence[int] = V_CHOICES,
        v_probs: Sequence[float] = V_PROBS,
    ):
        self.force_v = int(force_v) if force_v else None
        self.v_choices = np.asarray([int(v) for v in v_choices], dtype=np.int64)
        self.v_probs = np.asarray([float(p) for p in v_probs], dtype=np.float64)
        if (self.v_choices.size == 0 or self.v_choices.size != self.v_probs.size or int(self.v_choices.min()) < 1
                or (self.v_probs < 0).any() or abs(float(self.v_probs.sum()) - 1.0) > 1e-6):
            raise ValueError(f"bad view schedule: choices={self.v_choices.tolist()} probs={self.v_probs.tolist()}")
        self.valid_mol_mask = np.asarray(valid_mol_mask, dtype=np.bool_)
        self.hard_negs = hard_negs
        self.mix = mix
        self.fracs = mix.fractions()
        self.g = int(g)
        self.batches_per_epoch = int(batches_per_epoch)
        self.k_initial, self.k_final, self.k_ramp_micro_batch = int(k_initial), int(k_final), int(k_ramp_micro_batch)
        self.seed = int(seed)
        self.state = SamplerState()
        names = ("real", "sim", "t25")
        self.store_list: list[SpectraStore] = [stores[n] for n in names if n in stores]
        self.store_id = {n: i for i, n in enumerate(n for n in names if n in stores)}
        self.row_index = {n: MolRowIndex.build(stores[n].mol_idx) for n in self.store_id}
        hold = np.zeros(self.valid_mol_mask.size, dtype=np.bool_)
        if len(holdout_mols):
            hold[np.asarray(list(holdout_mols), dtype=np.int64)] = True
        ok = self.valid_mol_mask & ~hold
        self.buckets: list[np.ndarray] = [np.zeros(0, np.int64)] * 4
        self.bucket_p: list[np.ndarray | None] = [None] * 4
        if "real" in stores:
            real = stores["real"]
            ri = self.row_index["real"]
            e180_mols = np.unique(real.mol_idx[real.is_e180])
            is_e180 = np.isin(ri.uniq, e180_mols)
            self.buckets[0] = ri.uniq[is_e180 & ok[ri.uniq]]
            other = ri.uniq[(~is_e180) & ok[ri.uniq]]
            _, add_code = np.unique(real.adduct.astype(str), return_inverse=True)
            pairs = np.unique(real.mol_idx * 4096 + add_code)
            pm, n_add = np.unique(pairs // 4096, return_counts=True)
            multi_add = np.isin(other, pm[n_add >= 2])
            cho = np.array([_is_cho(formulas[int(m)]) for m in other], dtype=np.bool_) if other.size else np.zeros(0, bool)
            w = np.where(multi_add | cho, float(mix.real_other_upweight), 1.0)
            self.buckets[1] = other
            self.bucket_p[1] = (w / w.sum()) if w.size else None
        if "sim" in stores:
            si = self.row_index["sim"]
            self.buckets[2] = si.uniq[ok[si.uniq]]
        if "t25" in stores:
            ti = self.row_index["t25"]
            self.buckets[3] = ti.uniq[ok[ti.uniq]]
        self.probe_stats: dict[str, Any] = {}
        if int(probe_top_n) > 0:
            self._restrict_to_probe_pool(formulas, int(probe_top_n))
        for i, f in enumerate(self.fracs):
            if f > 0 and self.buckets[i].size == 0:
                raise ValueError(f"source {SOURCE_NAMES[i]} has fraction {f} but no allowed molecules")

    def _restrict_to_probe_pool(self, formulas: Sequence[str], top_n: int) -> None:
        """Probe worst case: the `top_n` heaviest distinct allowed molecules that really have >= `force_v` views, taken
        from whichever sources have them (each molecule once, in its first qualifying source); the source fractions follow the pool (a source with no such molecule gets 0)."""
        need = int(self.force_v or 1)
        cache: dict[str, int] = {}
        cand = []
        for i in range(4):
            for m in self.buckets[i].tolist():
                f = formulas[int(m)]
                ha = cache.get(f)
                if ha is None:
                    ha = cache[f] = heavy_atoms(f)
                cand.append((-ha, i, int(m)))
        cand.sort()
        rng = np.random.default_rng(0)
        pool: list[tuple[int, int, int]] = []
        seen: set[int] = set()
        for nha, i, m in cand:
            if m not in seen and len(self._candidate_views(i, m, rng)[0]) >= need:
                seen.add(m)
                pool.append((i, m, -nha))
                if len(pool) >= top_n:
                    break
        if len(pool) < self.g:
            raise ValueError(f"probe pool has {len(pool)} molecules with >= {need} views; need at least G={self.g}")
        counts = np.zeros(4)
        for i in range(4):
            mols = [m for j, m, _ in pool if j == i]
            self.buckets[i] = np.asarray(mols, dtype=np.int64)
            self.bucket_p[i] = None
            counts[i] = len(mols)
        self.fracs = counts / counts.sum()
        ha = np.array([h for _, _, h in pool])
        self.probe_stats = {"pool_size": len(pool), "views_required": need, "heavy_atoms_min": int(ha.min()),
                            "heavy_atoms_max": int(ha.max()), "heavy_atoms_median": float(np.median(ha)),
                            "per_source": {SOURCE_NAMES[i]: int(counts[i]) for i in range(4)},
                            "fractions": {SOURCE_NAMES[i]: round(float(self.fracs[i]), 6) for i in range(4)}}

    # ---- resumable state
    def state_dict(self) -> dict[str, int]:
        return {"epoch": int(self.state.epoch), "cursor": int(self.state.cursor),
                "batches_per_epoch": self.batches_per_epoch, "seed": self.seed}

    def load_state_dict(self, sd: dict[str, int]) -> None:
        if int(sd["batches_per_epoch"]) != self.batches_per_epoch or int(sd["seed"]) != self.seed:
            raise ValueError(f"sampler state {sd} does not match this sampler (bpe={self.batches_per_epoch}, seed={self.seed})")
        self.state = SamplerState(epoch=int(sd["epoch"]), cursor=int(sd["cursor"]))

    def global_index(self) -> int:
        return self.state.epoch * self.batches_per_epoch + self.state.cursor

    def advance(self, n: int = 1) -> None:
        b = self.global_index() + int(n)
        self.state = SamplerState(epoch=b // self.batches_per_epoch, cursor=b % self.batches_per_epoch)

    def k_for(self, b: int) -> int:
        return self.k_initial if int(b) < self.k_ramp_micro_batch else self.k_final

    # ---- plans
    def plan(self, b: int) -> list[dict[str, Any]]:
        """Plan of global micro-batch `b`: `G` groups `{mol_idx, source, views, negatives, v_drawn}`."""
        epoch, cursor = divmod(int(b), self.batches_per_epoch)
        rng = np.random.default_rng([self.seed, epoch, cursor])
        k = self.k_for(b)
        sources = rng.choice(4, size=self.g, p=self.fracs)
        v_drawn = rng.choice(self.v_choices, size=self.g, p=self.v_probs)
        if self.force_v is not None:
            v_drawn = np.full(self.g, self.force_v, dtype=np.int64)
        used: set[int] = set()
        groups: list[dict[str, Any]] = []
        for src, v in zip(sources.tolist(), v_drawn.tolist()):
            mid = self._draw_mol(int(src), rng, used)
            used.add(mid)
            cand, must = self._candidate_views(int(src), mid, rng)
            views = select_diverse_views(cand, self.store_list, int(v), rng, must_first=must)
            negs = sample_negatives_with_fallback(self.hard_negs, mid, k, rng, self.valid_mol_mask)
            groups.append({"mol_idx": mid, "source": int(src), "views": views, "negatives": negs,
                           "v_drawn": int(v), "small_slate": len(negs) < k, "k": k})
        return groups

    def _draw_mol(self, src: int, rng: np.random.Generator, used: set[int]) -> int:
        bucket, p = self.buckets[src], self.bucket_p[src]
        for _ in range(1000):
            mid = int(bucket[int(rng.choice(bucket.size, p=p))]) if p is not None else int(bucket[int(rng.integers(0, bucket.size))])
            if mid not in used:
                return mid
        raise RuntimeError(f"could not draw a distinct molecule from source {SOURCE_NAMES[src]}")

    def _candidate_views(self, src: int, mid: int, rng: np.random.Generator) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        if src in (0, 1):
            sid = self.store_id["real"]
            return [(sid, int(r)) for r in self.row_index["real"].rows(mid)], []
        sim_rows = []
        if "sim" in self.store_id:
            sim_rows = [(self.store_id["sim"], int(r)) for r in self.row_index["sim"].rows(mid)]
        if src == 2:
            return sim_rows, []
        t_rows = [(self.store_id["t25"], int(r)) for r in self.row_index["t25"].rows(mid)]
        first = [t_rows[int(rng.integers(0, len(t_rows)))]] if t_rows else []
        return t_rows + sim_rows, first


def heavy_atoms(formula: str) -> int:
    """Non-hydrogen atom count of a molecular formula string (e.g. `C9H8O4` -> 13)."""
    import re

    return sum(int(n) if n else 1 for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", str(formula or "")) if el not in ("H", "D"))


def _is_cho(formula: str) -> bool:
    s = str(formula or "")
    return bool(s) and all(ch in "CHO0123456789" for ch in s) and "C" in s and "O" in s


# --------------------------------------------------------------------------------------------- dataset & collate
class MultiViewBatchDataset(Dataset):
    """Map-style dataset whose item `b` is the fully collated global micro-batch `b` (DataLoader batch_size=None)."""

    def __init__(
        self,
        sampler: MultiViewBatchSampler,
        *,
        smiles: Sequence[str],
        formulas: Sequence[str],
        fp_source: Any,
        tok_cfg: TokenizerConfig,
        template_bank: RealTemplateBank,
        aug_cfg: SimAugmentConfig = SimAugmentConfig(),
        excluded: Sequence[int] = (),
        total_micro_batches: int = 0,
    ):
        self.sampler = sampler
        self.smiles = smiles
        self.formulas = formulas
        self.fp_source = fp_source
        self.tok_cfg = tok_cfg
        self.template_bank = template_bank
        self.aug_cfg = aug_cfg
        self.excluded = frozenset(int(x) for x in excluded)
        self.total = int(total_micro_batches)
        self._graph_cache = CompactGraphCache(max_size=40000, canonicalized=False, fp16_x=True, strip_stereo=False)

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, b: int) -> dict[str, Any]:
        groups = self.sampler.plan(int(b))
        epoch, cursor = divmod(int(b), self.sampler.batches_per_epoch)
        rng = np.random.default_rng([self.sampler.seed, epoch, cursor, 1])
        batch = materialize_groups(groups, self.sampler.store_list, rng, smiles=self.smiles, formulas=self.formulas,
                                   fp_source=self.fp_source, tok_cfg=self.tok_cfg, template_bank=self.template_bank,
                                   aug_cfg=self.aug_cfg, graph_cache=self._graph_cache,
                                   sim_dropout=self.sampler.mix.sim_subformula_dropout)
        assert_batch_allowed(batch, self.excluded)
        batch["micro_batch_index"] = int(b)
        return batch


def materialize_groups(
    groups: Sequence[dict[str, Any]], stores: Sequence[SpectraStore], rng: np.random.Generator, *,
    smiles: Sequence[str], formulas: Sequence[str], fp_source: Any, tok_cfg: TokenizerConfig,
    template_bank: RealTemplateBank, aug_cfg: SimAugmentConfig, graph_cache: CompactGraphCache,
    sim_dropout: float = 0.20,
) -> dict[str, Any]:
    """Tokenize every view (PG-01 only for unstyled sim, PG-02 for all simulated), featurize graphs, collate."""
    items: list[dict[str, Any]] = []
    for g in groups:
        mid = int(g["mol_idx"])
        graph = graph_cache.get(smiles[mid])
        if graph is None:
            raise RuntimeError(f"unsimulable SMILES at allowed mol_idx={mid}")
        views = []
        for sid, row in g["views"]:
            s = stores[int(sid)]
            mz, it = s.peaks(row)
            ce, stp = float(s.ce[row]), bool(s.stepped[row])
            if s.is_simulated and not s.already_styled:
                mz, it, ce, stp = augment_sim_with_real_template(mz, it, float(s.pmz[row]), ce, stp,
                                                                 template_bank.sample(rng), rng=rng, cfg=aug_cfg)
            tok = tokenize_spectrum(mz, it, float(s.pmz[row]), formulas[mid], str(s.adduct[row]), cfg=tok_cfg)
            # PG-02: the pack's own rate when it declares one (T25 [M+Na]+ 0.46), else the mix's; sim_dropout=0 disables all
            rate = (s.subformula_dropout if s.subformula_dropout is not None else sim_dropout) if sim_dropout > 0.0 else 0.0
            if s.is_simulated and rate > 0.0:
                tok = apply_sim_subformula_dropout(tok, drop_prob=rate, rng=rng, inplace=True)
            views.append({"tok": tok, "adduct_id": encode_adduct_id(str(s.adduct[row])),
                          "polarity_id": encode_polarity_id(str(s.adduct[row]), str(s.polarity[row])),
                          "energy_vec": encode_energy_vec(ce), "is_stepped_ce": int(stp), "store": int(sid),
                          "styled": bool(s.already_styled)})
        neg_graphs, neg_ids = [], []
        for nm in g["negatives"]:
            ng = graph_cache.get(smiles[int(nm)])
            if ng is not None:
                neg_graphs.append(ng)
                neg_ids.append(int(nm))
        items.append({"mol_idx": mid, "graph": graph, "views": views, "fp_target": _fp_target(fp_source, mid, smiles),
                      "neg_graphs": neg_graphs, "neg_ids": neg_ids, "k": int(g.get("k", len(neg_ids))),
                      "source": int(g.get("source", -1)), "v_drawn": int(g.get("v_drawn", len(views)))})
    return collate_multiview(items)


def _fp_target(fp_source: Any, mid: int, smiles: Sequence[str]) -> np.ndarray:
    if callable(fp_source):
        return np.asarray(fp_source(mid), dtype=np.uint8)
    m4096, maccs, r3 = fp_source
    return combine_pack_4262_with_r3(m4096[mid], maccs[mid], r3[mid] if r3 is not None else smiles[mid])


def collate_multiview(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Collate `G` molecule groups into flat views + `(G, V_max)` view index/mask + dedup candidate graphs."""
    if not items:
        raise ValueError("collate_multiview requires at least one group")
    if len({int(x["mol_idx"]) for x in items}) != len(items):
        raise ValueError("micro-batch contains duplicate molecule groups")
    flat = [v for x in items for v in x["views"]]
    if not flat or any(len(x["views"]) == 0 for x in items):
        raise ValueError("every molecule group needs at least one view")
    g_n = len(items)
    v_max = max(len(x["views"]) for x in items)
    view_index = np.full((g_n, v_max), -1, dtype=np.int64)
    view_group = np.empty(len(flat), dtype=np.int64)
    j = 0
    for gi, x in enumerate(items):
        for vi in range(len(x["views"])):
            view_index[gi, vi] = j
            view_group[j] = gi
            j += 1
    spec: dict[str, torch.Tensor] = {k: torch.from_numpy(np.stack([v["tok"][k] for v in flat], axis=0)) for k in SPEC_KEYS}
    for k in RXN_SPEC_KEYS:  # MA-1A-Joint-Rxn inputs (extra keys: no legacy computation reads them)
        if all(k in v["tok"] for v in flat):
            spec[k] = torch.from_numpy(np.stack([v["tok"][k] for v in flat], axis=0))
    spec["precursor_mz"] = torch.tensor([float(v["tok"]["precursor_mz"]) for v in flat], dtype=torch.float32)
    spec["adduct_id"] = torch.tensor([int(v["adduct_id"]) for v in flat], dtype=torch.long)
    spec["polarity_id"] = torch.tensor([int(v["polarity_id"]) for v in flat], dtype=torch.long)
    spec["energy_vec"] = torch.from_numpy(np.stack([v["energy_vec"] for v in flat], axis=0))
    spec["is_stepped_ce"] = torch.tensor([int(v["is_stepped_ce"]) for v in flat], dtype=torch.long)

    uniq_graphs: list[dict[str, Any]] = []
    slot_of: dict[int, int] = {}
    cand_mols: list[int] = []
    pos_idx = np.empty(g_n, dtype=np.int64)
    for gi, x in enumerate(items):
        slot_of[int(x["mol_idx"])] = len(uniq_graphs)
        pos_idx[gi] = len(uniq_graphs)
        uniq_graphs.append(x["graph"])
        cand_mols.append(int(x["mol_idx"]))
    k_max = max(max((int(x.get("k", 0)) for x in items), default=0), max(len(x["neg_ids"]) for x in items))
    hn_idx = np.full((g_n, k_max), -1, dtype=np.int64)
    hn_valid = np.zeros((g_n, k_max), dtype=np.bool_)
    for gi, x in enumerate(items):
        for j2, (nid, ng) in enumerate(zip(x["neg_ids"], x["neg_graphs"])):
            slot = slot_of.get(int(nid))
            if slot is None:
                slot = len(uniq_graphs)
                slot_of[int(nid)] = slot
                uniq_graphs.append(ng)
                cand_mols.append(int(nid))
            if slot != pos_idx[gi]:
                hn_idx[gi, j2] = slot
                hn_valid[gi, j2] = True
    n_views = np.array([len(x["views"]) for x in items], dtype=np.int64)
    return {
        "spec_batch": spec,
        "view_index": torch.from_numpy(view_index),
        "view_mask": torch.from_numpy(view_index >= 0),
        "view_group": torch.from_numpy(view_group),
        "fp_targets": torch.from_numpy(np.stack([x["fp_target"] for x in items], axis=0).astype(np.float32)),
        "cand_graphs": collate_compact_graphs(uniq_graphs),
        "pos_cand_idx": torch.from_numpy(pos_idx),
        "hn_cand_idx": torch.from_numpy(hn_idx),
        "hn_valid": torch.from_numpy(hn_valid),
        "mol_indices": torch.tensor([int(x["mol_idx"]) for x in items], dtype=torch.long),
        "cand_mol_indices": torch.tensor(cand_mols, dtype=torch.long),
        "n_views": torch.from_numpy(n_views),
        "v_drawn": torch.tensor([int(x.get("v_drawn", len(x["views"]))) for x in items], dtype=torch.long),
        "view_store": torch.tensor([int(v["store"]) for v in flat], dtype=torch.long),
        "view_styled": torch.tensor([bool(v["styled"]) for v in flat], dtype=torch.bool),
        "source": torch.tensor([int(x.get("source", -1)) for x in items], dtype=torch.long),
        "small_slate": torch.tensor([int(hn_valid[gi].sum()) < int(items[gi].get("k", 0)) for gi in range(g_n)], dtype=torch.bool),
    }


class CursorSampler(Sampler[int]):
    """Yields global micro-batch indices `start, start+1, ..., end-1` (exact resume = new start)."""

    def __init__(self, start: int, end: int):
        self.start, self.end = int(start), int(end)

    def __iter__(self):
        return iter(range(self.start, self.end))

    def __len__(self) -> int:
        return max(0, self.end - self.start)


def identity_collate(x: Any) -> Any:
    return x


# --------------------------------------------------------------------------------------------- full pack loader
@dataclass
class MultiViewPack:
    sampler: MultiViewBatchSampler
    dataset_kwargs: dict[str, Any]
    excluded: np.ndarray
    stats: dict[str, Any] = field(default_factory=dict)
    val_mols: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))


def load_multiview_pack(
    pack_dir: str | Path,
    *,
    t25_dir: str | Path | None,
    exclusion_file: str | Path = EXCLUSION_FILE,
    mix: MultiViewMixConfig = MultiViewMixConfig(),
    tok_cfg: TokenizerConfig = TokenizerConfig(),
    aug_cfg: SimAugmentConfig = SimAugmentConfig(),
    simulable_mask_path: str | Path | None = None,
    banned_ik14_file: str | Path | None = None,
    g: int = 16,
    batches_per_epoch: int = 2400,
    k_initial: int = 4,
    k_final: int = 8,
    k_ramp_micro_batch: int = 1_000_000_000,
    seed: int = 20261206,
    val_size: int = 256,
    max_templates: int = 50000,
    expected_n_excluded: int | None = MA0B_N_EXCLUDED,
    filter_workers: int = 1,
    force_v: int | None = None,
    probe_top_n: int = 0,
    v_choices: Sequence[int] = V_CHOICES,
    v_probs: Sequence[float] = V_PROBS,
) -> MultiViewPack:
    """Load the unified pack (+ optional T25 sodium rows) under the MA-0B mask and build the sampler."""
    p = Path(pack_dir)
    mol = pq.read_table(p / "molecules.parquet", columns=["mol_idx", "ik14", "smiles", "formula_str"])
    if not np.array_equal(mol["mol_idx"].to_numpy(), np.arange(mol.num_rows)):
        raise ValueError("molecules.parquet mol_idx must be the dense 0..N-1 index")
    smiles, formulas, ik14 = mol["smiles"].to_pylist(), mol["formula_str"].to_pylist(), mol["ik14"].to_pylist()
    n = len(smiles)
    if simulable_mask_path is not None and not Path(simulable_mask_path).is_file():
        raise FileNotFoundError(f"simulable mask {simulable_mask_path} does not exist")
    if simulable_mask_path is not None:
        valid = np.load(simulable_mask_path, allow_pickle=False).astype(np.bool_)
        if valid.shape != (n,):
            raise ValueError(f"simulable mask shape {valid.shape} != ({n},)")
    else:
        valid = filter_simulable_smiles(smiles, max_workers=filter_workers)
    if banned_ik14_file is not None:
        banned = load_banned_ik14_file(banned_ik14_file)
        valid &= np.array([str(k)[:14] not in banned for k in ik14], dtype=np.bool_)
    excluded = load_excluded_mol_idx(exclusion_file, expected_n=expected_n_excluded)
    valid = apply_exclusions(valid, excluded)
    hn_path = p / "formula_hard_negatives_tanimoto_v2_csr.npz"
    if not hn_path.is_file():
        raise FileNotFoundError(f"{hn_path} missing: the same-formula loss needs the hard-negative slates")
    hard = HardNegativeIndex(hn_path, valid_mol_mask=valid)

    stores: dict[str, SpectraStore] = {"real": load_pack_store(p / "real_spectra.parquet", "real", valid, simulated=False)}
    if not mix.real_only:
        stores["sim"] = load_pack_store(p / "sim_spectra.parquet", "sim", valid, simulated=True)
    t25_stats: dict[str, int] = {}
    if t25_dir is not None and not mix.real_only and mix.frac_t25 > 0:
        stores["t25"], t25_stats = load_t25_sodium_store(t25_dir, valid, ik14)
    elif mix.frac_t25 > 0 and not mix.real_only:
        raise ValueError("frac_t25 > 0 requires --t25-pack-dir (or set frac_t25=0)")

    real = stores["real"]
    rng_val = np.random.default_rng(seed + 99991)
    val: list[int] = []
    if val_size > 0 and hard is not None:
        for m in rng_val.permutation(np.unique(real.mol_idx)):
            if hard.count_for_mol(int(m)) >= 2:
                val.append(int(m))
                if len(val) >= val_size:
                    break
    val_mols = np.asarray(sorted(val), dtype=np.int64)
    rng_tpl = np.random.default_rng(seed)
    train_rows = np.nonzero(~np.isin(real.mol_idx, val_mols))[0]
    n_tpl = min(int(max_templates), train_rows.size)
    tpls = [extract_real_template(*real.peaks(int(i)), float(real.pmz[i]), float(real.ce[i]), bool(real.stepped[i]), cfg=aug_cfg)
            for i in (rng_tpl.choice(train_rows, size=n_tpl, replace=False) if n_tpl else [])]
    bank = RealTemplateBank(tpls) if tpls else RealTemplateBank.default_fallback()

    sampler = MultiViewBatchSampler(stores, valid, hard, formulas=formulas, mix=mix, g=g,
                                    batches_per_epoch=batches_per_epoch, k_initial=k_initial, k_final=k_final,
                                    k_ramp_micro_batch=k_ramp_micro_batch, seed=seed, holdout_mols=val_mols,
                                    force_v=force_v, probe_top_n=probe_top_n, v_choices=v_choices, v_probs=v_probs)
    m4096 = np.load(p / "morgan4096_packed.npy", mmap_mode="r")
    maccs = np.load(p / "maccs166_packed.npy", mmap_mode="r")
    r3p = p / "morgan1024_r3_packed.npy"
    r3 = np.load(r3p, mmap_mode="r") if r3p.is_file() else None
    stats = {
        "n_mols_total": n, "n_mols_allowed": int(valid.sum()), "n_excluded_ma0b": int(excluded.size),
        "n_real_rows": len(real), "n_sim_rows": len(stores["sim"]) if "sim" in stores else 0,
        "n_t25_na_rows": len(stores["t25"]) if "t25" in stores else 0,
        "bucket_sizes": {SOURCE_NAMES[i]: int(sampler.buckets[i].size) for i in range(4)},
        "source_fractions": sampler.fracs.tolist(), "real_only": bool(mix.real_only),
        "n_val_mols": int(val_mols.size), "n_templates": len(bank), "casmi_files_read": 0, **t25_stats,
    }
    ds_kwargs = {"smiles": smiles, "formulas": formulas, "fp_source": (m4096, maccs, r3), "tok_cfg": tok_cfg,
                 "template_bank": bank, "aug_cfg": aug_cfg, "excluded": excluded.tolist()}
    return MultiViewPack(sampler=sampler, dataset_kwargs=ds_kwargs, excluded=excluded, stats=stats, val_mols=val_mols)


def build_val_groups(pack: MultiViewPack, *, max_views: int = 4, max_negs: int = 16) -> list[dict[str, Any]]:
    """Deterministic multi-view validation plans (real views only) for the held-out molecules."""
    s = pack.sampler
    rng = np.random.default_rng(s.seed + 777)
    sid = s.store_id["real"]
    out = []
    for m in pack.val_mols.tolist():
        views = select_diverse_views([(sid, int(r)) for r in s.row_index["real"].rows(m)], s.store_list, max_views, rng)
        negs = sample_negatives_with_fallback(s.hard_negs, m, max_negs, rng, s.valid_mol_mask)
        if views and negs:
            out.append({"mol_idx": int(m), "source": 0, "views": views, "negatives": negs, "v_drawn": len(views), "k": max_negs})
    return out


__all__ = [
    "CursorSampler", "EXCLUSION_FILE", "MA0B_ALLOWLIST_SHA256", "MolRowIndex", "MultiViewBatchDataset",
    "MultiViewBatchSampler", "MultiViewMixConfig", "MultiViewPack", "SpectraStore", "T25_KEEP_ADDUCT", "V_PROBS",
    "apply_exclusions", "assert_batch_allowed", "build_val_groups", "collate_multiview", "excluded_list_sha256",
    "heavy_atoms",
    "identity_collate", "load_excluded_mol_idx", "load_multiview_pack", "load_t25_sodium_store",
    "materialize_groups", "sample_negatives_with_fallback", "select_diverse_views",
]
