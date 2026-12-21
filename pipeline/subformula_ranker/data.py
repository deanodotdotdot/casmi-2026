"""Unified timsTOF pack loader, anti-leakage guard, unsimulable filter, and batch sampler for W13-C1.

Reads `build/w13_unified_timstof_pack/`:
  - `molecules.parquet`
  - `real_spectra.parquet`
  - `sim_spectra.parquet`
  - `formula_hard_negatives_tanimoto_v2_csr.npz`
  - `morgan4096_packed.npy`, `maccs166_packed.npy` (+ on-the-fly or cached `morgan1024_r3`)

Strict invariants:
  - Excludes `collect_banned_keys()` U `final_slice_t1.txt` U `dev04` unseen/aliases (`casmi_files_read == 0`).
    On Colab, reads a locally pre-exported `--banned-ik14-file` so Colab never imports
    `pipeline.evaluation.identity` or touches `legacy-pipeline/` / `build/dev04_cube/`.
  - Pre-filters unsimulable (`>100` heavy atoms, invalid degree, non-kekulizable) SMILES via
    precomputed `--simulable-mask` (`simulable_mask.npy`) or `filter_simulable_smiles`
    (`strip_stereo = False`) so multi-worker featurizers never crash or stall on Colab.
  - Flattens PyArrow `ChunkedArray` peak lists into pure NumPy `(values, offsets)` arrays before
    `DataLoader` fork so `num_workers >= 2` cannot deadlock on Arrow.
  - Mixes `~27.5%` `e180` real + `~22.5%` other real + `~50%` `GLACIER v2` sim with `PG-01`
    online `sim_augment` + shared-3 adduct ratio matching + `PG-02` `20%` (`15–25%`) stochastic
    subformula-token dropout on `sim_spectra`.

Zero imports from `pipeline.results.*` or `legacy-pipeline/`.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from pipeline.flare.graph_data import (
    CompactGraphCache,
    check_simulable_smiles,
    collate_compact_graphs,
    featurize_compact_graph,
)
from pipeline.isomer_rank.featurise import ADDUCT_VOCAB, ENERGY_BIN_EV, N_ENERGY_BINS
from pipeline.paths import INPUTS
from pipeline.subformula_ranker.fp_targets import (
    FP_TOTAL_BITS,
    combine_pack_4262_with_r3,
    compute_fp_5286,
)
from pipeline.subformula_ranker.sim_augment import (
    REAL_SHARED_ADDUCT_PROBS,
    RealTemplateBank,
    SHARED_SIM_ADDUCTS,
    SimAugmentConfig,
    augment_sim_with_real_template,
    extract_real_template,
)
from pipeline.subformula_ranker.tokenizer import (
    POSITIVE_ADDUCTS,
    TokenizerConfig,
    apply_sim_subformula_dropout,
    tokenize_spectrum,
)

DEFAULT_PACK_DIR: Path = INPUTS / "w13_unified_timstof_pack"
ADDUCT_VOCAB_MAP: dict[str, int] = {a: i for i, a in enumerate(ADDUCT_VOCAB)}
UNKNOWN_ADDUCT_ID: int = ADDUCT_VOCAB_MAP["unknown"]
ENERGY_UNKNOWN_IDX: int = N_ENERGY_BINS


def encode_adduct_id(adduct: str) -> int:
    return ADDUCT_VOCAB_MAP.get(str(adduct), UNKNOWN_ADDUCT_ID)


def encode_polarity_id(adduct: str, polarity: str | None = None) -> int:
    if polarity in ("+", "pos", "positive"):
        return 1
    if polarity in ("-", "neg", "negative"):
        return 0
    return 1 if str(adduct) in POSITIVE_ADDUCTS or str(adduct).endswith("+") else 0


def encode_energy_vec(ce_ev: float) -> np.ndarray:
    """Encode collision energy (eV) into `(N_ENERGY_BINS + 1,)` float32 one-hot vector."""
    vec = np.zeros(N_ENERGY_BINS + 1, dtype=np.float32)
    ce = float(ce_ev)
    if not np.isfinite(ce) or ce < 0.0:
        vec[ENERGY_UNKNOWN_IDX] = 1.0
    else:
        b = min(max(int(ce // ENERGY_BIN_EV), 0), N_ENERGY_BINS - 1)
        vec[b] = 1.0
    return vec


def _check_one_simulable(smiles: str) -> bool:
    return check_simulable_smiles(smiles, strip_stereo=False) is not None


def filter_simulable_smiles(
    smiles_list: Sequence[str],
    *,
    max_workers: int = 1,
    chunksize: int = 256,
) -> np.ndarray:
    """Return bool mask of SMILES that pass `check_simulable_smiles(..., strip_stereo=False)`.

    Excludes `>100` heavy-atom molecules, invalid elements, high-degree atoms, and non-kekulizable
    structures BEFORE multi-worker Graphormer featurization so DataLoader workers never crash.
    """
    n = len(smiles_list)
    if n == 0:
        return np.zeros(0, dtype=np.bool_)
    if int(max_workers) <= 1 or n < 512:
        return np.array([_check_one_simulable(s) for s in smiles_list], dtype=np.bool_)
    with ProcessPoolExecutor(max_workers=int(max_workers)) as ex:
        res = list(ex.map(_check_one_simulable, smiles_list, chunksize=int(chunksize)))
    return np.asarray(res, dtype=np.bool_)


def build_simulable_mask(
    pack_dir: str | Path,
    out_path: str | Path,
    *,
    max_workers: int = 4,
    chunksize: int = 1024,
) -> dict[str, Any]:
    """Precompute and save `simulable_mask.npy` (`bool[N_mols]`) for `molecules.parquet`."""
    t0 = time.monotonic()
    p_dir = Path(pack_dir)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mol_tbl = pq.read_table(p_dir / "molecules.parquet", columns=["smiles"])
    smiles = mol_tbl["smiles"].to_pylist()
    mask = filter_simulable_smiles(smiles, max_workers=max_workers, chunksize=chunksize)
    tmp = out.with_suffix(".tmp.npy")
    np.save(tmp, mask)
    tmp.replace(out)
    dt = time.monotonic() - t0
    return {
        "out_path": str(out),
        "n_total": int(mask.shape[0]),
        "n_simulable": int(mask.sum()),
        "n_excluded": int((~mask).sum()),
        "bytes": int(out.stat().st_size),
        "wall_seconds": round(dt, 2),
    }


def load_banned_ik14_file(path: str | Path) -> set[str]:
    """Load pre-exported banned IK14 keys (one per line) without touching `legacy-pipeline` or `build/dev04_cube`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Banned IK14 file not found: {p}")
    banned: set[str] = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        tok = line.strip()
        if len(tok) >= 14 and not tok.startswith("#"):
            banned.add(tok[:14])
    return banned


def build_w13c1_banned_ik14s(extra_ban_paths: Sequence[Path] = ()) -> tuple[set[str], dict[str, int]]:
    """Collect zero-leakage banned IK14s (`collect_banned_keys()` U `extra_ban_paths`, 0 CASMI reads).

    Lazily imports `collect_banned_keys` so remote Colab runs using `--banned-ik14-file` never
    require `pipeline.evaluation.identity` or local `legacy-pipeline/` / `build/dev04_cube/`.
    """
    from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys

    banned_full, stats = collect_banned_keys()
    if int(stats.get("casmi_files_read", 0)) != 0:
        raise RuntimeError(f"STRICT CASMI LOCK violated: casmi_files_read={stats.get('casmi_files_read')}")
    banned_ik14: set[str] = {str(k).strip()[:14] for k in banned_full if isinstance(k, str) and len(k.strip()) >= 14}
    for p in extra_ban_paths:
        path = Path(p)
        if path.is_file():
            banned_ik14.update(load_banned_ik14_file(path))
    out_stats = {k: int(v) for k, v in stats.items() if isinstance(v, (int, np.integer))}
    out_stats["casmi_files_read"] = 0
    out_stats["banned_ik14_total"] = len(banned_ik14)
    return banned_ik14, out_stats


def export_banned_ik14_file(out_path: str | Path, extra_ban_paths: Sequence[Path] = ()) -> dict[str, int]:
    """Export sorted banned IK14 keys locally to a plain text file for safe Colab upload."""
    banned_ik14, stats = build_w13c1_banned_ik14s(extra_ban_paths=extra_ban_paths)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text("\n".join(sorted(banned_ik14)) + "\n", encoding="utf-8")
    tmp.replace(p)
    return stats


def flatten_arrow_list_column(col: pa.ChunkedArray | pa.Array, keep_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Convert a PyArrow `list<float>` column into fork-safe flat NumPy `(values: float32, offsets: int64)`.

    Eliminates PyArrow `ChunkedArray` references before `DataLoader(num_workers>=2)` fork,
    preventing fork-after-Arrow deadlocks and cutting per-item indexing overhead.
    """
    arr = col.filter(pa.array(keep_mask)) if keep_mask is not None else col
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    if len(arr) == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(1, dtype=np.int64)
    offsets = arr.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=True)
    values = arr.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=True)
    if arr.offset > 0:
        base = int(offsets[0])
        offsets = offsets - base
        values = values[base : base + int(offsets[-1])].copy()
    return values, offsets


@dataclass(frozen=True)
class MixConfig:
    """Locked Wave 13 mixed-domain batch composition."""

    frac_e180: float = 0.275
    frac_real_other: float = 0.225
    frac_sim: float = 0.500
    sim_subformula_dropout: float = 0.20
    hard_negs_per_anchor: int = 4
    match_sim_adduct_ratios: bool = True

    def __post_init__(self) -> None:
        total = self.frac_e180 + self.frac_real_other + self.frac_sim
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Mix fractions must sum to 1.0, got {total:.6f}")
        if not (0.15 <= self.sim_subformula_dropout <= 0.25) and self.sim_subformula_dropout != 0.0:
            raise ValueError(
                f"PG-02 requires sim_subformula_dropout in [0.15, 0.25] (or 0.0 for ablation), "
                f"got {self.sim_subformula_dropout}"
            )


class HardNegativeIndex:
    """Fast CSR lookup over `formula_hard_negatives_tanimoto_v2_csr.npz` prioritizing `[0.45, 0.95)` close isomers."""

    # tanimoto_q8 = round(T * 255): 0.45 -> 115, 0.95 -> 242
    CLOSE_LO_Q8: int = 115
    CLOSE_HI_Q8: int = 242

    def __init__(self, npz_path: Path, valid_mol_mask: np.ndarray | None = None):
        z = np.load(npz_path, allow_pickle=False)
        q_mols = z["query_mol_indices"].astype(np.int32, copy=False)
        indptr = z["indptr"].astype(np.int64, copy=False)
        mol_idx = z["mol_indices"].astype(np.int32, copy=False)
        tq8 = z["tanimoto_q8"].astype(np.uint8, copy=False) if "tanimoto_q8" in z else None
        self.mol_to_row: dict[int, int] = {int(m): i for i, m in enumerate(q_mols)}
        self.indptr = indptr
        self.mol_indices = mol_idx
        self.tanimoto_q8 = tq8
        self.valid_mol_mask = valid_mol_mask

    def count_for_mol(self, mol_idx: int) -> int:
        row = self.mol_to_row.get(int(mol_idx))
        if row is None:
            return 0
        lo, hi = int(self.indptr[row]), int(self.indptr[row + 1])
        if hi <= lo:
            return 0
        cands = self.mol_indices[lo:hi]
        if self.valid_mol_mask is not None:
            return int(self.valid_mol_mask[cands].sum())
        return int(hi - lo)

    def sample_for_mol(self, mol_idx: int, k: int, rng: np.random.Generator) -> list[int]:
        row = self.mol_to_row.get(int(mol_idx))
        if row is None or k <= 0:
            return []
        lo = int(self.indptr[row])
        hi = int(self.indptr[row + 1])
        if hi <= lo:
            return []
        cands = self.mol_indices[lo:hi]
        tq = self.tanimoto_q8[lo:hi] if self.tanimoto_q8 is not None else None
        if self.valid_mol_mask is not None:
            m = self.valid_mol_mask[cands]
            cands = cands[m]
            if tq is not None:
                tq = tq[m]
        if cands.size == 0:
            return []
        if cands.size <= k:
            return [int(x) for x in cands]
        # Prioritize close isomers T in [0.45, 0.95), then backfill from remaining same-formula isomers
        if tq is not None:
            close_mask = (tq >= self.CLOSE_LO_Q8) & (tq <= self.CLOSE_HI_Q8)
            close_cands = cands[close_mask]
            other_cands = cands[~close_mask]
            if close_cands.size >= k:
                chosen = rng.choice(close_cands, size=k, replace=False)
                return [int(x) for x in chosen]
            picked = [int(x) for x in close_cands]
            rem = k - len(picked)
            if rem > 0 and other_cands.size > 0:
                extra = rng.choice(other_cands, size=min(rem, other_cands.size), replace=False)
                picked.extend(int(x) for x in extra)
            return picked
        chosen = rng.choice(cands, size=k, replace=False)
        return [int(x) for x in chosen]


class UnifiedPackDataset(Dataset):
    """Epoch-indexed dataset drawing mixed `e180` + `real_other` + `sim` (PG-01/02 augmented) samples."""

    def __init__(
        self,
        pack_dir: str | Path = DEFAULT_PACK_DIR,
        *,
        epoch_size: int = 131072,
        mix_cfg: MixConfig = MixConfig(),
        tok_cfg: TokenizerConfig = TokenizerConfig(),
        aug_cfg: SimAugmentConfig = SimAugmentConfig(),
        max_templates: int = 50000,
        filter_workers: int = 1,
        seed: int = 20261204,
        verify_banned: bool = True,
        banned_ik14_file: str | Path | None = None,
        simulable_mask_path: str | Path | None = None,
        val_size: int = 512,
    ):
        self.pack_dir = Path(pack_dir)
        self.epoch_size = int(epoch_size)
        self.mix_cfg = mix_cfg
        self.tok_cfg = tok_cfg
        self.aug_cfg = aug_cfg
        self.seed = int(seed)
        self._epoch = 0

        # 1. Load molecules table and filter banned IK14s + unsimulable (>100-atom) SMILES
        mol_tbl = pq.read_table(
            self.pack_dir / "molecules.parquet",
            columns=["mol_idx", "ik14", "smiles", "formula_str"],
        )
        n_mols = mol_tbl.num_rows
        self.smiles: list[str] = mol_tbl["smiles"].to_pylist()
        self.formulas: list[str] = mol_tbl["formula_str"].to_pylist()
        ik14s: list[str] = mol_tbl["ik14"].to_pylist()
        del mol_tbl

        if simulable_mask_path is not None and Path(simulable_mask_path).is_file():
            valid_mol = np.load(simulable_mask_path, allow_pickle=False).astype(np.bool_, copy=True)
            if valid_mol.shape != (n_mols,):
                raise ValueError(
                    f"simulable_mask shape {valid_mol.shape} != expected ({n_mols},) from molecules.parquet"
                )
        else:
            valid_mol = filter_simulable_smiles(self.smiles, max_workers=filter_workers)

        if banned_ik14_file is not None:
            banned_ik14 = load_banned_ik14_file(banned_ik14_file)
            self.ban_stats = {"casmi_files_read": 0, "banned_ik14_total": len(banned_ik14), "source": str(banned_ik14_file)}
            not_banned = np.array([k[:14] not in banned_ik14 for k in ik14s], dtype=np.bool_)
            valid_mol = valid_mol & not_banned
        elif verify_banned:
            banned_ik14, self.ban_stats = build_w13c1_banned_ik14s()
            not_banned = np.array([k[:14] not in banned_ik14 for k in ik14s], dtype=np.bool_)
            valid_mol = valid_mol & not_banned
        else:
            self.ban_stats = {"casmi_files_read": 0}
        self.valid_mol_mask = valid_mol

        # 2. Load packed fingerprints (mmap read-only so multi-worker RAM stays tiny)
        self.morgan4096_packed = np.load(self.pack_dir / "morgan4096_packed.npy", mmap_mode="r")
        self.maccs166_packed = np.load(self.pack_dir / "maccs166_packed.npy", mmap_mode="r")
        r3_cache = self.pack_dir / "morgan1024_r3_packed.npy"
        self.morgan1024_r3_packed = np.load(r3_cache, mmap_mode="r") if r3_cache.is_file() else None

        # 3. Load Tanimoto-stratified hard negatives v2 CSR
        hn_path = self.pack_dir / "formula_hard_negatives_tanimoto_v2_csr.npz"
        self.hard_negs = HardNegativeIndex(hn_path, valid_mol_mask=self.valid_mol_mask) if hn_path.is_file() else None

        # 4. Load real_spectra.parquet & flatten Arrow list columns to fork-safe NumPy arrays
        spec_cols = ["mol_idx", "adduct", "polarity", "precursor_mz", "ce_ev", "is_stepped_ce", "is_e180", "mz", "inten"]
        real_tbl = pq.read_table(self.pack_dir / "real_spectra.parquet", columns=spec_cols)
        real_mid = real_tbl["mol_idx"].to_numpy(zero_copy_only=False)
        real_keep = self.valid_mol_mask[real_mid]
        self.real_mol_idx = real_mid[real_keep].copy()
        self.real_adduct = np.asarray(real_tbl["adduct"].to_pylist(), dtype=object)[real_keep]
        self.real_polarity = np.asarray(real_tbl["polarity"].to_pylist(), dtype=object)[real_keep]
        self.real_pmz = real_tbl["precursor_mz"].to_numpy(zero_copy_only=False)[real_keep].astype(np.float32, copy=True)
        self.real_ce = real_tbl["ce_ev"].to_numpy(zero_copy_only=False)[real_keep].astype(np.float32, copy=True)
        self.real_stepped = real_tbl["is_stepped_ce"].to_numpy(zero_copy_only=False)[real_keep].astype(np.bool_, copy=True)
        real_e180_mask = real_tbl["is_e180"].to_numpy(zero_copy_only=False)[real_keep].astype(np.bool_, copy=True)
        self.real_mz_vals, self.real_mz_offs = flatten_arrow_list_column(real_tbl["mz"], real_keep)
        self.real_inten_vals, self.real_inten_offs = flatten_arrow_list_column(real_tbl["inten"], real_keep)
        del real_tbl

        # Deterministic IK14-disjoint held-out validation slice (real spectra with >=2 same-formula hard negs)
        val_mol_set: set[int] = set()
        self.val_real_rows: np.ndarray = np.zeros(0, dtype=np.int64)
        if int(val_size) > 0 and self.hard_negs is not None and len(self.real_mol_idx) > 0:
            rng_val = np.random.default_rng(self.seed + 99991)
            uniq_real_mols = np.unique(self.real_mol_idx)
            perm = rng_val.permutation(uniq_real_mols)
            picked_mols: list[int] = []
            for m in perm:
                if self.hard_negs.count_for_mol(int(m)) >= 2:
                    picked_mols.append(int(m))
                    if len(picked_mols) >= int(val_size):
                        break
            val_mol_set = set(picked_mols)
            # Pick 1 representative real spectrum row per held-out validation molecule
            seen_vm: set[int] = set()
            v_rows: list[int] = []
            for r_i, m_i in enumerate(self.real_mol_idx):
                mi = int(m_i)
                if mi in val_mol_set and mi not in seen_vm:
                    seen_vm.add(mi)
                    v_rows.append(r_i)
            self.val_real_rows = np.asarray(v_rows, dtype=np.int64)

        is_val_real = np.array([int(m) in val_mol_set for m in self.real_mol_idx], dtype=np.bool_)
        self.e180_indices = np.nonzero(real_e180_mask & (~is_val_real))[0]
        self.other_real_indices = np.nonzero((~real_e180_mask) & (~is_val_real))[0]

        # Build PG-01 online real template bank strictly from training real_spectra.parquet
        rng_tpl = np.random.default_rng(self.seed)
        train_real_rows = np.nonzero(~is_val_real)[0]
        n_tpl = min(int(max_templates), len(train_real_rows))
        tpl_ids = rng_tpl.choice(train_real_rows, size=n_tpl, replace=False) if n_tpl > 0 else np.zeros(0, dtype=np.int64)
        templates = [
            extract_real_template(
                self.real_mz_vals[self.real_mz_offs[int(i)] : self.real_mz_offs[int(i) + 1]],
                self.real_inten_vals[self.real_inten_offs[int(i)] : self.real_inten_offs[int(i) + 1]],
                float(self.real_pmz[int(i)]),
                float(self.real_ce[int(i)]),
                bool(self.real_stepped[int(i)]),
                cfg=self.aug_cfg,
            )
            for i in tpl_ids
        ]
        self.template_bank = RealTemplateBank(templates) if templates else RealTemplateBank.default_fallback()

        # 5. Load sim_spectra.parquet & flatten Arrow list columns to fork-safe NumPy arrays
        sim_tbl = pq.read_table(self.pack_dir / "sim_spectra.parquet", columns=spec_cols)
        sim_mid = sim_tbl["mol_idx"].to_numpy(zero_copy_only=False)
        sim_keep = self.valid_mol_mask[sim_mid]
        self.sim_mol_idx = sim_mid[sim_keep].copy()
        self.sim_adduct = np.asarray(sim_tbl["adduct"].to_pylist(), dtype=object)[sim_keep]
        self.sim_polarity = np.asarray(sim_tbl["polarity"].to_pylist(), dtype=object)[sim_keep]
        self.sim_pmz = sim_tbl["precursor_mz"].to_numpy(zero_copy_only=False)[sim_keep].astype(np.float32, copy=True)
        self.sim_ce = sim_tbl["ce_ev"].to_numpy(zero_copy_only=False)[sim_keep].astype(np.float32, copy=True)
        self.sim_stepped = sim_tbl["is_stepped_ce"].to_numpy(zero_copy_only=False)[sim_keep].astype(np.bool_, copy=True)
        self.sim_mz_vals, self.sim_mz_offs = flatten_arrow_list_column(sim_tbl["mz"], sim_keep)
        self.sim_inten_vals, self.sim_inten_offs = flatten_arrow_list_column(sim_tbl["inten"], sim_keep)
        del sim_tbl

        # Group sim indices by shared-3 adduct (excluding held-out val_mol_set for strict IK14 disjointness!)
        is_val_sim = np.array([int(m) in val_mol_set for m in self.sim_mol_idx], dtype=np.bool_)
        self.sim_by_adduct: dict[str, np.ndarray] = {}
        for add in SHARED_SIM_ADDUCTS:
            idx_a = np.nonzero((self.sim_adduct == add) & (~is_val_sim))[0]
            if idx_a.size > 0:
                self.sim_by_adduct[add] = idx_a
        self.sim_all_indices = np.nonzero(~is_val_sim)[0]

        self._graph_cache = CompactGraphCache(max_size=40000, canonicalized=False, fp16_x=True, strip_stereo=False)
        self.stats = {
            "n_mols_total": int(n_mols),
            "n_mols_simulable_unbanned": int(self.valid_mol_mask.sum()),
            "n_real_e180": int(self.e180_indices.size),
            "n_real_other": int(self.other_real_indices.size),
            "n_sim": int(self.sim_all_indices.size),
            "n_val_mols": int(self.val_real_rows.size),
            "n_templates": len(self.template_bank),
            "casmi_files_read": 0,
        }

    def build_val_samples(self, max_negs: int = 16) -> list[dict[str, Any]]:
        """Build deterministic IK14-disjoint held-out validation samples for live same-formula monitoring."""
        if self.val_real_rows.size == 0 or self.hard_negs is None:
            return []
        rng = np.random.default_rng(self.seed + 777)
        samples: list[dict[str, Any]] = []
        for row in self.val_real_rows:
            r = int(row)
            mol_idx = int(self.real_mol_idx[r])
            adduct = str(self.real_adduct[r])
            pol = str(self.real_polarity[r])
            pmz = float(self.real_pmz[r])
            ce = float(self.real_ce[r])
            stepped = bool(self.real_stepped[r])
            mz = self.real_mz_vals[self.real_mz_offs[r] : self.real_mz_offs[r + 1]]
            inten = self.real_inten_vals[self.real_inten_offs[r] : self.real_inten_offs[r + 1]]
            tok = tokenize_spectrum(mz, inten, pmz, self.formulas[mol_idx], adduct, cfg=self.tok_cfg)
            g_pos = self._graph_cache.get(self.smiles[mol_idx])
            if g_pos is None:
                continue
            hn_mids = self.hard_negs.sample_for_mol(mol_idx, int(max_negs), rng)
            hn_graphs = []
            hn_ids = []
            for hm in hn_mids:
                hg = self._graph_cache.get(self.smiles[hm])
                if hg is not None:
                    hn_graphs.append(hg)
                    hn_ids.append(int(hm))
            if not hn_graphs:
                continue
            samples.append(
                {
                    "tok": tok,
                    "adduct_id": encode_adduct_id(adduct),
                    "polarity_id": encode_polarity_id(adduct, pol),
                    "energy_vec": encode_energy_vec(ce),
                    "is_stepped_ce": int(stepped),
                    "fp_target": self._get_fp_5286(mol_idx),
                    "graph": g_pos,
                    "hard_neg_graphs": hn_graphs,
                    "hard_neg_mol_indices": hn_ids,
                    "mol_idx": mol_idx,
                    "is_sim": 0,
                }
            )
        return samples

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return self.epoch_size

    def _get_fp_5286(self, mol_idx: int) -> np.ndarray:
        r3_src = (
            self.morgan1024_r3_packed[mol_idx]
            if self.morgan1024_r3_packed is not None
            else self.smiles[mol_idx]
        )
        return combine_pack_4262_with_r3(
            self.morgan4096_packed[mol_idx],
            self.maccs166_packed[mol_idx],
            r3_src,
        )

    def _sample_sim_row(self, rng: np.random.Generator) -> int:
        if self.mix_cfg.match_sim_adduct_ratios and self.sim_by_adduct:
            adds = list(self.sim_by_adduct.keys())
            probs = np.array([REAL_SHARED_ADDUCT_PROBS.get(a, 1.0 / len(adds)) for a in adds], dtype=np.float64)
            probs /= probs.sum()
            chosen_add = adds[int(rng.choice(len(adds), p=probs))]
            arr = self.sim_by_adduct[chosen_add]
            return int(arr[int(rng.integers(0, arr.size))])
        return int(rng.integers(0, self.sim_all_indices.size))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = np.random.default_rng(self.seed + self._epoch * 10_000_003 + int(idx) * 2654435761)
        u = float(rng.random())
        is_sim = False
        if u < self.mix_cfg.frac_e180 and self.e180_indices.size > 0:
            row = int(self.e180_indices[int(rng.integers(0, self.e180_indices.size))])
            mol_idx = int(self.real_mol_idx[row])
            adduct = str(self.real_adduct[row])
            pol = str(self.real_polarity[row])
            pmz = float(self.real_pmz[row])
            ce = float(self.real_ce[row])
            stepped = bool(self.real_stepped[row])
            mz = self.real_mz_vals[self.real_mz_offs[row] : self.real_mz_offs[row + 1]]
            inten = self.real_inten_vals[self.real_inten_offs[row] : self.real_inten_offs[row + 1]]
        elif u < (self.mix_cfg.frac_e180 + self.mix_cfg.frac_real_other) and self.other_real_indices.size > 0:
            row = int(self.other_real_indices[int(rng.integers(0, self.other_real_indices.size))])
            mol_idx = int(self.real_mol_idx[row])
            adduct = str(self.real_adduct[row])
            pol = str(self.real_polarity[row])
            pmz = float(self.real_pmz[row])
            ce = float(self.real_ce[row])
            stepped = bool(self.real_stepped[row])
            mz = self.real_mz_vals[self.real_mz_offs[row] : self.real_mz_offs[row + 1]]
            inten = self.real_inten_vals[self.real_inten_offs[row] : self.real_inten_offs[row + 1]]
        else:
            is_sim = True
            row = self._sample_sim_row(rng)
            mol_idx = int(self.sim_mol_idx[row])
            adduct = str(self.sim_adduct[row])
            pol = str(self.sim_polarity[row])
            pmz = float(self.sim_pmz[row])
            ce_raw = float(self.sim_ce[row])
            stepped_raw = bool(self.sim_stepped[row])
            mz_raw = self.sim_mz_vals[self.sim_mz_offs[row] : self.sim_mz_offs[row + 1]]
            inten_raw = self.sim_inten_vals[self.sim_inten_offs[row] : self.sim_inten_offs[row + 1]]
            tpl = self.template_bank.sample(rng)
            mz, inten, ce, stepped = augment_sim_with_real_template(
                mz_raw, inten_raw, pmz, ce_raw, stepped_raw, tpl, rng=rng, cfg=self.aug_cfg
            )

        tok = tokenize_spectrum(
            mz, inten, pmz, self.formulas[mol_idx], adduct, cfg=self.tok_cfg
        )
        if is_sim and self.mix_cfg.sim_subformula_dropout > 0.0:
            tok = apply_sim_subformula_dropout(
                tok, drop_prob=self.mix_cfg.sim_subformula_dropout, rng=rng, inplace=True
            )

        graph = self._graph_cache.get(self.smiles[mol_idx])
        if graph is None:
            raise RuntimeError(f"Unexpected unsimulable SMILES at mol_idx={mol_idx}: {self.smiles[mol_idx]!r}")

        hn_graphs: list[dict[str, Any]] = []
        hn_mol_ids: list[int] = []
        if self.hard_negs is not None and self.mix_cfg.hard_negs_per_anchor > 0:
            for hn_mid in self.hard_negs.sample_for_mol(mol_idx, self.mix_cfg.hard_negs_per_anchor, rng):
                hg = self._graph_cache.get(self.smiles[hn_mid])
                if hg is not None:
                    hn_graphs.append(hg)
                    hn_mol_ids.append(int(hn_mid))

        return {
            "tok": tok,
            "adduct_id": encode_adduct_id(adduct),
            "polarity_id": encode_polarity_id(adduct, pol),
            "energy_vec": encode_energy_vec(ce),
            "is_stepped_ce": int(stepped),
            "fp_target": self._get_fp_5286(mol_idx),
            "graph": graph,
            "hard_neg_graphs": hn_graphs,
            "hard_neg_mol_indices": hn_mol_ids,
            "mol_idx": mol_idx,
            "is_sim": int(is_sim),
        }


def collate_w13c1_batch(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Collate list of sample dicts into batched spectrum tensors, FP targets, and deduplicated candidate graphs."""
    if not items:
        raise ValueError("collate_w13c1_batch requires a non-empty list")

    spec_batch: dict[str, torch.Tensor] = {
        "cand_counts": torch.from_numpy(np.stack([x["tok"]["cand_counts"] for x in items], axis=0)),
        "cand_feats": torch.from_numpy(np.stack([x["tok"]["cand_feats"] for x in items], axis=0)),
        "cand_valid": torch.from_numpy(np.stack([x["tok"]["cand_valid"] for x in items], axis=0)),
        "cand_ppm": torch.from_numpy(np.stack([x["tok"]["cand_ppm"] for x in items], axis=0)),
        "assigned_flag": torch.from_numpy(np.stack([x["tok"]["assigned_flag"] for x in items], axis=0)),
        "peak_mz": torch.from_numpy(np.stack([x["tok"]["peak_mz"] for x in items], axis=0)),
        "peak_nl_mz": torch.from_numpy(np.stack([x["tok"]["peak_nl_mz"] for x in items], axis=0)),
        "peak_rel_inten": torch.from_numpy(np.stack([x["tok"]["peak_rel_inten"] for x in items], axis=0)),
        "peak_log_inten": torch.from_numpy(np.stack([x["tok"]["peak_log_inten"] for x in items], axis=0)),
        "peak_mask": torch.from_numpy(np.stack([x["tok"]["peak_mask"] for x in items], axis=0)),
        "precursor_mz": torch.tensor([float(x["tok"]["precursor_mz"]) for x in items], dtype=torch.float32),
        "adduct_id": torch.tensor([int(x["adduct_id"]) for x in items], dtype=torch.long),
        "polarity_id": torch.tensor([int(x["polarity_id"]) for x in items], dtype=torch.long),
        "energy_vec": torch.from_numpy(np.stack([x["energy_vec"] for x in items], axis=0)),
        "is_stepped_ce": torch.tensor([int(x["is_stepped_ce"]) for x in items], dtype=torch.long),
    }
    fp_targets = torch.from_numpy(np.stack([x["fp_target"] for x in items], axis=0).astype(np.float32))
    pos_graphs = collate_compact_graphs([x["graph"] for x in items])

    # Deduplicate candidate graphs across positives + hard negatives by mol_idx (saves L4/A100 VRAM & compute)
    bsz = len(items)
    uniq_graphs: list[dict[str, Any]] = []
    mol_to_slot: dict[int, int] = {}
    pos_cand_idx = np.empty(bsz, dtype=np.int64)
    for i, x in enumerate(items):
        mid = int(x["mol_idx"])
        slot = mol_to_slot.get(mid)
        if slot is None:
            slot = len(uniq_graphs)
            mol_to_slot[mid] = slot
            uniq_graphs.append(x["graph"])
        pos_cand_idx[i] = slot

    max_k = max((len(x.get("hard_neg_graphs", ())) for x in items), default=0)
    hn_cand_idx = np.full((bsz, max_k), -1, dtype=np.int64)
    hn_valid = np.zeros((bsz, max_k), dtype=np.bool_)
    for i, x in enumerate(items):
        hgs = x.get("hard_neg_graphs", ())
        hmids = x.get("hard_neg_mol_indices")
        for j, hg in enumerate(hgs):
            hmid = int(hmids[j]) if (hmids is not None and j < len(hmids)) else -(i * 1000 + j + 1)
            slot = mol_to_slot.get(hmid)
            if slot is None:
                slot = len(uniq_graphs)
                mol_to_slot[hmid] = slot
                uniq_graphs.append(hg)
            if slot != pos_cand_idx[i]:
                hn_cand_idx[i, j] = slot
                hn_valid[i, j] = True

    cand_graphs = collate_compact_graphs(uniq_graphs)

    return {
        "spec_batch": spec_batch,
        "fp_targets": fp_targets,
        "pos_graphs": pos_graphs,
        "cand_graphs": cand_graphs,
        "pos_cand_idx": torch.from_numpy(pos_cand_idx),
        "hn_cand_idx": torch.from_numpy(hn_cand_idx),
        "hn_valid": torch.from_numpy(hn_valid),
        "hard_neg_graphs": None,
        "mol_indices": torch.tensor([int(x["mol_idx"]) for x in items], dtype=torch.long),
        "is_sim": torch.tensor([int(x["is_sim"]) for x in items], dtype=torch.long),
    }


def make_synthetic_smoke_samples(
    n_samples: int = 8,
    *,
    tok_cfg: TokenizerConfig = TokenizerConfig(max_peaks=16),
    seed: int = 20261204,
) -> list[dict[str, Any]]:
    """Build deterministic real-chemistry synthetic samples for CPU smoke tests (0 disk I/O)."""
    pool = [
        ("CC(=O)Oc1ccccc1C(=O)O", "C9H8O4", "[M+H]+", 181.0495),
        ("Cn1cnc2c1c(=O)n(C)c(=O)n2C", "C8H10N4O2", "[M+H]+", 195.0877),
        ("O=C(O)c1ccccc1O", "C7H6O3", "[M-H]-", 137.0244),
        ("COc1cc(C=O)ccc1O", "C8H8O3", "[M-H]-", 151.0401),
        ("CC(C)Cc1ccc(C(C)C(=O)O)cc1", "C13H18O2", "[M+CH2O2-H]-", 251.1289),
        ("O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "C15H10O7", "[M+H]+", 303.0499),
        ("CC1(C)CCC2(C(=O)O)CCC3(C)C(=CCC4C5(C)CCC(O)C(C)(C)C5CCC43C)C2C1", "C30H48O3", "[M-H]-", 455.3531),
        ("COc1ccc2c(c1)oc(=O)c1ccccc21", "C14H10O3", "[M+Na]+", 249.0522),
    ]
    rng = np.random.default_rng(seed)
    samples: list[dict[str, Any]] = []
    for i in range(n_samples):
        smi, form, add, pmz = pool[i % len(pool)]
        mzs = np.sort(rng.uniform(55.0, max(65.0, pmz - 1.0), size=10)).astype(np.float32)
        mzs[-1] = np.float32(pmz)
        intens = rng.uniform(0.05, 1.0, size=10).astype(np.float32)
        intens /= intens.max()
        tok = tokenize_spectrum(mzs, intens, pmz, form, add, cfg=tok_cfg)
        if i % 2 == 1:
            tok = apply_sim_subformula_dropout(tok, drop_prob=0.20, rng=rng, inplace=True)
        g = featurize_compact_graph(smi, canonicalized=False, strip_stereo=False, fp16_x=True)
        assert g is not None
        samples.append(
            {
                "tok": tok,
                "adduct_id": encode_adduct_id(add),
                "polarity_id": encode_polarity_id(add),
                "energy_vec": encode_energy_vec(float(rng.choice([-1.0, 20.0, 40.0]))),
                "is_stepped_ce": int(i % 2 == 0),
                "fp_target": compute_fp_5286(smi),
                "graph": g,
                "hard_neg_graphs": [],
                "mol_idx": i,
                "is_sim": int(i % 2 == 1),
            }
        )
    return samples
