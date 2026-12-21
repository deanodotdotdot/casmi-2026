"""Trainer for Wave 3-C Joint Multi-Spectrum / Cross-Polarity Set-Transformer (`train_multispec.py`).

Two-stage pipeline (runs in < 10 min on Colab L4, < 0.5 CU):
  1. Extract frozen Ranker-v2 (`ranker_v2_v2_A_best_ema.pt` + `ranker_v2_v2_B_best_ema.pt`)
     spectrum and structure embeddings once for `train_pack/` (cached under `--out/emb_cache/`).
  2. Train `MultiSpecSetFormer` with:
       - Hard same-formula regioisomer InfoNCE loss
       - Symmetric in-batch InfoNCE loss
       - Cross-polarity (`pos <-> neg`) symmetric alignment InfoNCE loss on dual-polarity molecules
       - Metadata fallback dropout (`adduct -> unknown`, `polarity -> unknown`, `energy -> unknown`)
         so 100% of active conditioning tables receive non-zero gradient and norm
       - Epoch-by-epoch unseen internal-val MRR@25 evaluation (`val_all`, `val_cho`,
         `val_both_pol`, `val_timstof`, `val_single_spec`) vs Epoch-0 frozen anchor baseline
       - Mandatory ML/DL health-gate verification (`rel_l2 >= 0.01`, 5% scalar headroom,
         non-zero table norms) saved directly into `.record.json`.

Usage:
  .venv/bin/python -I pipeline/results/track3_multispec_setformer/train_multispec.py \
      --pack build/track3_multispec_setformer/train_pack \
      --ranker-dir /home/dean/mass-spec/build/isomer_rank/ranker \
      --out build/track3_multispec_setformer/run_v1
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from pipeline.isomer_rank.contrastive import (  # noqa: E402
    Ranker,
    adduct_weights as compute_adduct_weights,
    resolve_device,
)
from pipeline.isomer_rank.featurise import (  # noqa: E402
    ENERGY_UNKNOWN,
    N_ENERGY_BINS,
    UNKNOWN_ID,
    adduct_id,
)
from pipeline.isomer_rank.multispec_setformer import (  # noqa: E402
    DEFAULT_RANKER_FILES,
    POLARITY_NEG,
    POLARITY_POS,
    POLARITY_UNKNOWN,
    MultiSpecSetFormer,
    SetFormerConfig,
    concat_unit_embeddings,
    embed_smiles_chunked,
    peak_count_feature,
    polarity_id_from_adduct,
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def host_ram_gb() -> float | None:
    """Read total host RAM in GiB from `/proc/meminfo` (None if unavailable)."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    except OSError:
        return None
    return None


def clamp_rdkit_processes_for_ram(processes: int | None, ram_gb: float | None = None) -> int:
    """Clamp RDKit worker processes to `<= 2` on low-RAM VMs (`< 20 GiB`, e.g. Colab T4 12.7 GB)."""
    req = max(1, int(processes or 1))
    avail = host_ram_gb() if ram_gb is None else ram_gb
    if avail is not None and avail < 20.0:
        return min(req, 2)
    return req


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def unpack_energy_bits(bits_arr: np.ndarray) -> np.ndarray:
    """Convert `(N,)` int64 bitmask back to `(N, N_ENERGY_BINS + 1)` float32 multi-hot."""
    n = len(bits_arr)
    dim = N_ENERGY_BINS + 1
    out = np.zeros((n, dim), dtype=np.float32)
    b = np.asarray(bits_arr, dtype=np.int64)
    for bit in range(dim):
        out[:, bit] = ((b >> bit) & 1).astype(np.float32)
    # Safety: ensure at least ENERGY_UNKNOWN is set if all zero
    empty = out.sum(axis=1) < 0.5
    if empty.any():
        out[empty, ENERGY_UNKNOWN] = 1.0
    return out


def embed_spectra_fast(
    ranker: Ranker,
    mzs: Sequence[Any],
    its: Sequence[Any],
    precs: Sequence[float],
    adducts: Sequence[str],
    insts: Sequence[str],
    energies: Sequence[Any],
    *,
    batch_size: int = 512,
) -> np.ndarray:
    """Fast AMP bf16/fp16 spectrum embedding on CUDA (3-5x Tensor Core speedup on L4); fp32 on CPU."""
    from pipeline.isomer_rank.featurise import query_batch

    n = len(mzs)
    d = int(ranker.model.spectrum_encoder.d_model)
    if n == 0:
        return np.zeros((0, d), dtype=np.float32)
    if not getattr(ranker, "_is_cuda", False):
        return ranker.embed_spectra(mzs, its, precs, adducts, insts, energies, batch_size=min(batch_size, 128))

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    se = ranker.model.spectrum_encoder
    prev_sparse = getattr(se, "sparse_front_end", False)
    prev_bf16 = getattr(se, "ff_fourier_bf16", False)
    se.sparse_front_end = True
    se.ff_fourier_bf16 = amp_dtype == torch.bfloat16
    out = np.empty((n, d), dtype=np.float32)
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            for i in range(0, n, batch_size):
                sl = slice(i, i + batch_size)
                b = query_batch(
                    mzs[sl],
                    its[sl],
                    precs[sl],
                    adducts[sl],
                    insts[sl],
                    energies[sl],
                    intensity_transform=ranker.intensity_transform,
                )
                vec = ranker.model.encode_spectra(b.to(ranker.device))
                out[i : i + len(vec)] = vec.float().cpu().numpy()
    finally:
        se.sparse_front_end = prev_sparse
        se.ff_fourier_bf16 = prev_bf16
    return out


def extract_or_load_embeddings(
    pack_dir: Path,
    ranker_dir: Path,
    ranker_files: Sequence[str],
    cache_dir: Path,
    *,
    device: str = "auto",
    threads: int | None = None,
    processes: int | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Extract (or load cached) concatenated unit-norm Ranker embeddings for `pack_dir`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    spec_npy = cache_dir / "spec_embs.npy"
    struct_npy = cache_dir / "struct_embs.npy"
    meta_json = cache_dir / "emb_meta.json"

    if spec_npy.is_file() and struct_npy.is_file() and meta_json.is_file():
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        if meta.get("ranker_files") == list(ranker_files):
            log(f"Loaded cached embeddings from {cache_dir} ({meta.get('spec_shape')}, {meta.get('struct_shape')})")
            return (
                np.load(spec_npy, mmap_mode="r"),
                np.load(struct_npy, mmap_mode="r"),
                list(meta.get("ranker_sha256s", [])),
            )

    dev = resolve_device(device)
    ranker_paths = [ranker_dir / fn for fn in ranker_files]
    for p in ranker_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Ranker checkpoint not found: {p}")

    rankers = [Ranker(p, threads=threads, device=dev, log=log) for p in ranker_paths]
    if torch.device(dev).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    ranker_shas = [r.sha256 for r in rankers]
    d_emb = sum(int(r.model.spectrum_encoder.d_model) for r in rankers)
    eff_procs = clamp_rdkit_processes_for_ram(processes)

    log("Reading spectra.parquet for frozen DreaMS embedding extraction (AMP bf16/fp16 -> float16 memmap)...")
    spec_df = pq.read_table(
        pack_dir / "spectra.parquet",
        columns=["adduct", "precursor_mz", "energy_bits", "instrument_class", "ms2_mzs", "ms2_normalized_intensities"],
    ).to_pandas()
    n_spec = len(spec_df)
    spec_mm = np.lib.format.open_memmap(spec_npy, mode="w+", dtype=np.float16, shape=(n_spec, d_emb))

    t0 = time.time()
    spec_chunk = 4096
    eb_all = spec_df["energy_bits"].to_numpy(dtype=np.int64)
    next_log_pct = 10
    for start in range(0, n_spec, spec_chunk):
        stop = min(start + spec_chunk, n_spec)
        sub = spec_df.iloc[start:stop]
        mzs = [np.asarray(x, dtype=np.float64) for x in sub["ms2_mzs"].tolist()]
        its = [np.asarray(x, dtype=np.float64) for x in sub["ms2_normalized_intensities"].tolist()]
        precs = sub["precursor_mz"].astype(float).tolist()
        adducts = sub["adduct"].astype(str).tolist()
        insts = sub["instrument_class"].astype(str).tolist()
        energies: list[list[float] | None] = []
        for bits in eb_all[start:stop]:
            evs = [float(b * 5.0 + 2.5) for b in range(N_ENERGY_BINS) if (bits >> b) & 1]
            energies.append(evs if evs else None)
        parts = [embed_spectra_fast(r, mzs, its, precs, adducts, insts, energies, batch_size=512) for r in rankers]
        spec_mm[start:stop] = concat_unit_embeddings(parts).astype(np.float16, copy=False)
        del sub, mzs, its, precs, adducts, insts, energies, parts
        pct = int(100.0 * stop / max(n_spec, 1))
        if pct >= next_log_pct:
            log(f"  [spectra] {stop:,}/{n_spec:,} ({pct}%) in {time.time() - t0:.1f}s")
            while next_log_pct <= pct:
                next_log_pct += 10
    spec_mm.flush()
    del spec_mm, spec_df, eb_all
    gc.collect()
    log(f"  Spectrum extraction finished in {time.time() - t0:.1f}s -> shape {(n_spec, d_emb)}")

    log(f"Reading structures.parquet for frozen structure embedding extraction (chunk=16384, processes={eff_procs})...")
    struct_df = pq.read_table(pack_dir / "structures.parquet", columns=["smiles"]).to_pandas()
    smiles = struct_df["smiles"].astype(str).tolist()
    n_struct = len(smiles)
    del struct_df
    gc.collect()

    t1 = time.time()
    struct_mm = np.lib.format.open_memmap(struct_npy, mode="w+", dtype=np.float16, shape=(n_struct, d_emb))
    struct_mm[:] = 0
    valid_fp = np.zeros(n_struct, dtype=bool)
    next_s_pct = 10
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if torch.device(dev).type == "cuda"
        else torch.amp.autocast("cpu", enabled=False)
    )
    with amp_ctx:
        for st in range(0, n_struct, 16384):
            en = min(st + 16384, n_struct)
            _, v_blk = embed_smiles_chunked(
                rankers,
                smiles[st:en],
                d_emb=d_emb,
                chunk_size=16384,
                processes=eff_procs,
                out=struct_mm[st:en],
                out_dtype=np.float16,
                fill_value=0.0,
            )
            valid_fp[st:en] = v_blk
            pct = int(100.0 * en / max(n_struct, 1))
            if pct >= next_s_pct:
                log(f"  [structures] {en:,}/{n_struct:,} ({pct}%) in {time.time() - t1:.1f}s")
                while next_s_pct <= pct:
                    next_s_pct += 10
    struct_mm.flush()
    n_valid_struct = int(valid_fp.sum())
    del struct_mm, smiles, valid_fp
    gc.collect()
    log(
        f"  Structure extraction finished in {time.time() - t1:.1f}s "
        f"(valid={n_valid_struct:,}/{n_struct:,}) -> shape {(n_struct, d_emb)}"
    )

    meta = {
        "ranker_files": list(ranker_files),
        "ranker_sha256s": ranker_shas,
        "spec_shape": [n_spec, d_emb],
        "struct_shape": [n_struct, d_emb],
        "valid_structures": n_valid_struct,
    }
    meta_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    del rankers
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return np.load(spec_npy, mmap_mode="r"), np.load(struct_npy, mmap_mode="r"), ranker_shas


class IndexedPack:
    """In-memory indexed dataset of pre-extracted spectrum bags + structure embeddings."""

    def __init__(
        self,
        mol_df: pd.DataFrame,
        spec_df: pd.DataFrame,
        struct_keys: Sequence[str],
        pool_map: dict[str, list[str]],
        val_panel_map: dict[str, list[str]],
        spec_embs: np.ndarray,
        struct_embs: np.ndarray,
        *,
        adduct_weights_table: str = "formate_equal",
    ):
        self.spec_embs = spec_embs
        self.struct_embs = struct_embs
        self.d_emb = int(spec_embs.shape[1])

        self.key_to_sidx = {str(k): i for i, k in enumerate(struct_keys)}
        # Compute structure embedding validity in RAM-bounded chunks (never materialize full fp32!)
        n_struct = int(struct_embs.shape[0])
        self.struct_valid = np.zeros(n_struct, dtype=bool)
        for st in range(0, n_struct, 65536):
            en = min(st + 65536, n_struct)
            blk = np.asarray(struct_embs[st:en], dtype=np.float32)
            self.struct_valid[st:en] = np.linalg.norm(blk, axis=1) > 0.5

        # Spectrum metadata arrays
        adducts = spec_df["adduct"].astype(str).tolist()
        self.spec_adduct_id = np.array([adduct_id(a) for a in adducts], dtype=np.int64)
        self.spec_pol_id = np.array([polarity_id_from_adduct(a) for a in adducts], dtype=np.int64)
        self.spec_energy_mh = unpack_energy_bits(spec_df["energy_bits"].to_numpy(dtype=np.int64))
        self.spec_log_peaks = np.array(
            [peak_count_feature(int(n)) for n in spec_df["num_peaks"].to_numpy(dtype=np.int64)],
            dtype=np.float32,
        )
        self.spec_anchor_w = compute_adduct_weights(adducts, table=adduct_weights_table).astype(np.float32)

        # Group spectrum indices by molecule_key
        mkey_to_specs: dict[str, list[int]] = {}
        for i, mk in enumerate(spec_df["molecule_key"].astype(str).tolist()):
            mkey_to_specs.setdefault(mk, []).append(i)

        self.train_items: list[dict[str, Any]] = []
        self.val_items: list[dict[str, Any]] = []

        for row in mol_df.itertuples(index=False):
            mk = str(row.molecule_key)
            s_idx = self.key_to_sidx.get(mk)
            if s_idx is None or not self.struct_valid[s_idx]:
                continue
            sp_list = mkey_to_specs.get(mk)
            if not sp_list:
                continue
            sp_arr = np.asarray(sp_list, dtype=np.int64)
            pols = self.spec_pol_id[sp_arr]
            pos_sp = sp_arr[pols == POLARITY_POS]
            neg_sp = sp_arr[pols == POLARITY_NEG]

            is_val = str(row.split) == "val"
            raw_negs = val_panel_map.get(mk, []) if is_val else pool_map.get(mk, [])
            neg_sidxs = [
                self.key_to_sidx[nk]
                for nk in raw_negs
                if nk in self.key_to_sidx and self.struct_valid[self.key_to_sidx[nk]]
            ]

            item = {
                "molecule_key": mk,
                "pos_sidx": int(s_idx),
                "spec_idx": sp_arr,
                "pos_spec_idx": pos_sp,
                "neg_spec_idx": neg_sp,
                "has_both_pol": bool(len(pos_sp) > 0 and len(neg_sp) > 0),
                "neg_sidxs": np.asarray(neg_sidxs, dtype=np.int64),
                "element_class": str(row.element_class),
                "is_tims": bool(row.is_tims),
                "n_spec": int(len(sp_arr)),
            }
            if is_val:
                self.val_items.append(item)
            else:
                self.train_items.append(item)

    def collate_bags(
        self,
        spec_idx_lists: Sequence[np.ndarray],
        *,
        training: bool = False,
        rng: np.random.Generator | None = None,
        drop_spec_prob: float = 0.15,
        meta_drop_prob: float = 0.02,
        energy_drop_prob: float = 0.05,
    ) -> dict[str, torch.Tensor]:
        bsz = len(spec_idx_lists)
        chosen: list[np.ndarray] = []
        max_s = 1
        for arr in spec_idx_lists:
            a = arr
            if training and rng is not None and len(a) >= 2 and rng.random() < drop_spec_prob:
                drop_i = int(rng.integers(0, len(a)))
                a = np.delete(a, drop_i)
            chosen.append(a)
            if len(a) > max_s:
                max_s = len(a)

        e_spec = np.zeros((bsz, max_s, self.d_emb), dtype=np.float32)
        add_id = np.full((bsz, max_s), UNKNOWN_ID["adduct"], dtype=np.int64)
        pol_id = np.full((bsz, max_s), POLARITY_UNKNOWN, dtype=np.int64)
        en_mh = np.zeros((bsz, max_s, N_ENERGY_BINS + 1), dtype=np.float32)
        lp = np.zeros((bsz, max_s), dtype=np.float32)
        aw = np.zeros((bsz, max_s), dtype=np.float32)
        pad_mask = np.ones((bsz, max_s), dtype=bool)

        for i, idx in enumerate(chosen):
            k = len(idx)
            e_spec[i, :k] = np.asarray(self.spec_embs[idx], dtype=np.float32)
            a_i = self.spec_adduct_id[idx].copy()
            p_i = self.spec_pol_id[idx].copy()
            e_i = self.spec_energy_mh[idx].copy()
            if training and rng is not None:
                if meta_drop_prob > 0.0:
                    m_a = rng.random(k) < meta_drop_prob
                    if m_a.any():
                        a_i[m_a] = UNKNOWN_ID["adduct"]
                    m_p = rng.random(k) < meta_drop_prob
                    if m_p.any():
                        p_i[m_p] = POLARITY_UNKNOWN
                if energy_drop_prob > 0.0:
                    m_e = rng.random(k) < energy_drop_prob
                    if m_e.any():
                        e_i[m_e] = 0.0
                        e_i[m_e, ENERGY_UNKNOWN] = 1.0
            add_id[i, :k] = a_i
            pol_id[i, :k] = p_i
            en_mh[i, :k] = e_i
            lp[i, :k] = self.spec_log_peaks[idx]
            aw[i, :k] = self.spec_anchor_w[idx]
            pad_mask[i, :k] = False

        return {
            "e_spec": torch.from_numpy(e_spec),
            "adduct_ids": torch.from_numpy(add_id),
            "polarity_ids": torch.from_numpy(pol_id),
            "energy_mh": torch.from_numpy(en_mh),
            "log_peaks": torch.from_numpy(lp),
            "anchor_weights": torch.from_numpy(aw),
            "pad_mask": torch.from_numpy(pad_mask),
        }


def compute_batch_loss(
    model: MultiSpecSetFormer,
    pack: IndexedPack,
    batch_items: Sequence[dict[str, Any]],
    *,
    device: str,
    rng: np.random.Generator,
    n_hard_neg: int = 16,
    xpol_weight: float = 0.25,
    isomer_weight: float = 0.65,
    training: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute joint hard-isomer InfoNCE + in-batch InfoNCE + cross-polarity alignment loss."""
    bags = pack.collate_bags(
        [it["spec_idx"] for it in batch_items],
        training=training,
        rng=rng,
    )
    bags = {k: v.to(device, non_blocking=True) for k, v in bags.items()}
    u_joint, _ = model.encode_spectrum_set(**bags)

    pos_sidxs = np.array([it["pos_sidx"] for it in batch_items], dtype=np.int64)
    e_pos = torch.from_numpy(np.asarray(pack.struct_embs[pos_sidxs], dtype=np.float32)).to(device, non_blocking=True)
    v_pos = model.encode_molecules(e_pos)

    scale = model.logit_scale()
    bsz = len(batch_items)
    targets_ib = torch.arange(bsz, device=device, dtype=torch.long)
    logits_ib = scale * (u_joint @ v_pos.T)
    loss_ib = 0.5 * (F.cross_entropy(logits_ib, targets_ib) + F.cross_entropy(logits_ib.T, targets_ib))

    # Hard same-formula regioisomer InfoNCE
    hard_sidxs = np.zeros((bsz, n_hard_neg), dtype=np.int64)
    hard_valid = np.zeros((bsz, n_hard_neg), dtype=bool)
    for i, it in enumerate(batch_items):
        negs = it["neg_sidxs"]
        if len(negs) == 0:
            continue
        if len(negs) > n_hard_neg:
            pick = rng.choice(len(negs), size=n_hard_neg, replace=False)
            chosen = negs[pick]
        else:
            chosen = negs
        hard_sidxs[i, : len(chosen)] = chosen
        hard_valid[i, : len(chosen)] = True

    has_any_iso = hard_valid.any(axis=1)
    if has_any_iso.any():
        e_hard = torch.from_numpy(
            np.asarray(pack.struct_embs[hard_sidxs.reshape(-1)], dtype=np.float32).reshape(bsz, n_hard_neg, -1)
        ).to(device, non_blocking=True)
        v_hard = model.encode_molecules(e_hard.reshape(-1, pack.d_emb)).reshape(bsz, n_hard_neg, -1)
        cand = torch.cat([v_pos.unsqueeze(1), v_hard], dim=1)  # (B, 1 + K, D)
        logits_iso = scale * (u_joint.unsqueeze(1) * cand).sum(dim=-1)
        mask_t = torch.from_numpy(hard_valid).to(device, non_blocking=True)
        full_mask = torch.cat([torch.ones((bsz, 1), dtype=torch.bool, device=device), mask_t], dim=1)
        logits_iso = logits_iso.masked_fill(~full_mask, -1e9)
        active = torch.from_numpy(has_any_iso).to(device, non_blocking=True)
        loss_iso = F.cross_entropy(logits_iso[active], torch.zeros(int(active.sum().item()), dtype=torch.long, device=device))
    else:
        loss_iso = loss_ib.new_zeros(())

    # Cross-polarity symmetric InfoNCE alignment on dual-polarity molecules in the batch
    dual_items = [it for it in batch_items if it["has_both_pol"]]
    if xpol_weight > 0.0 and len(dual_items) >= 2:
        pos_bags = pack.collate_bags([it["pos_spec_idx"] for it in dual_items], training=training, rng=rng, drop_spec_prob=0.0)
        neg_bags = pack.collate_bags([it["neg_spec_idx"] for it in dual_items], training=training, rng=rng, drop_spec_prob=0.0)
        pos_bags = {k: v.to(device, non_blocking=True) for k, v in pos_bags.items()}
        neg_bags = {k: v.to(device, non_blocking=True) for k, v in neg_bags.items()}
        u_pos, _ = model.encode_spectrum_set(**pos_bags)
        u_neg, _ = model.encode_spectrum_set(**neg_bags)
        t_xp = torch.arange(len(dual_items), device=device, dtype=torch.long)
        logits_xp = scale * (u_pos @ u_neg.T)
        loss_xp = 0.5 * (F.cross_entropy(logits_xp, t_xp) + F.cross_entropy(logits_xp.T, t_xp))
    else:
        loss_xp = loss_ib.new_zeros(())

    total = isomer_weight * loss_iso + (1.0 - isomer_weight) * loss_ib + xpol_weight * loss_xp
    stats = {
        "total": float(total.detach().cpu().item()),
        "isomer": float(loss_iso.detach().cpu().item()),
        "inbatch": float(loss_ib.detach().cpu().item()),
        "xpol": float(loss_xp.detach().cpu().item()),
        "n_dual": float(len(dual_items)),
    }
    return total, stats


@torch.no_grad()
def evaluate_internal_val(
    model: MultiSpecSetFormer | None,
    pack: IndexedPack,
    *,
    device: str,
    batch_size: int = 256,
) -> dict[str, float]:
    """Evaluate internal-val MRR@25 (true vs up to 64 same-formula isomers).

    When `model is None`, evaluates the frozen Epoch-0 adduct-weighted anchor baseline.
    """
    items = [it for it in pack.val_items if len(it["neg_sidxs"]) > 0]
    if not items:
        return {"val_all": 0.0, "val_cho": 0.0, "val_both_pol": 0.0, "val_timstof": 0.0, "val_single_spec": 0.0}

    if model is not None:
        model.eval()

    # Encode all unique structures needed for val
    uniq_sidx_set: set[int] = set()
    for it in items:
        uniq_sidx_set.add(it["pos_sidx"])
        uniq_sidx_set.update(it["neg_sidxs"].tolist())
    uniq_sidxs = np.array(sorted(uniq_sidx_set), dtype=np.int64)
    sidx_pos = {int(s): i for i, s in enumerate(uniq_sidxs)}

    e_all = np.asarray(pack.struct_embs[uniq_sidxs], dtype=np.float32)
    if model is None:
        norms = np.linalg.norm(e_all, axis=-1, keepdims=True)
        v_all = np.where(norms > 1e-12, e_all / np.maximum(norms, 1e-12), 0.0)
    else:
        v_parts = []
        for i in range(0, len(e_all), 2048):
            tb = torch.from_numpy(e_all[i : i + 2048]).to(device)
            v_parts.append(model.encode_molecules(tb).cpu().numpy())
        v_all = np.concatenate(v_parts, axis=0)

    # Encode spectrum bags
    u_list = []
    for i in range(0, len(items), batch_size):
        sub = items[i : i + batch_size]
        bags = pack.collate_bags([it["spec_idx"] for it in sub], training=False)
        if model is None:
            valid_f = (~bags["pad_mask"]).float()
            w = bags["anchor_weights"] * valid_f
            w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
            u_b = F.normalize((bags["e_spec"] * w.unsqueeze(-1)).sum(dim=1), dim=-1).numpy()
        else:
            bags_d = {k: v.to(device) for k, v in bags.items()}
            u_b, _ = model.encode_spectrum_set(**bags_d)
            u_b = u_b.cpu().numpy()
        u_list.append(u_b)
    u_all = np.concatenate(u_list, axis=0)

    rrs = np.zeros(len(items), dtype=np.float64)
    is_cho = np.zeros(len(items), dtype=bool)
    is_both = np.zeros(len(items), dtype=bool)
    is_tims = np.zeros(len(items), dtype=bool)
    is_single = np.zeros(len(items), dtype=bool)

    for i, it in enumerate(items):
        u = u_all[i]
        p_v = v_all[sidx_pos[it["pos_sidx"]]]
        n_v = v_all[[sidx_pos[int(s)] for s in it["neg_sidxs"]]]
        pos_sc = float(np.dot(u, p_v))
        neg_sc = n_v @ u
        rank = 1 + int(np.sum(neg_sc >= pos_sc))
        rrs[i] = (1.0 / rank) if rank <= 25 else 0.0
        is_cho[i] = it["element_class"] == "CHO"
        is_both[i] = it["has_both_pol"]
        is_tims[i] = it["is_tims"]
        is_single[i] = it["n_spec"] == 1

    def _mean(mask: np.ndarray) -> float:
        return round(float(rrs[mask].mean()), 6) if mask.any() else 0.0

    val_all = round(float(rrs.mean()), 6)
    val_cho = _mean(is_cho)
    val_both = _mean(is_both)
    val_tims = _mean(is_tims)
    val_single = _mean(is_single)
    return {
        "val_all": val_all,
        "val_cho": val_cho,
        "val_both_pol": val_both,
        "val_timstof": val_tims,
        "val_single_spec": val_single,
        "composite": round(0.5 * val_cho + 0.5 * val_both, 6),
        "n_val": int(len(items)),
        "n_val_cho": int(is_cho.sum()),
        "n_val_both_pol": int(is_both.sum()),
    }


def update_ema(ema_model: MultiSpecSetFormer, model: MultiSpecSetFormer, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def train_setformer(
    pack: IndexedPack,
    cfg: SetFormerConfig,
    out_dir: Path,
    *,
    ranker_shas: Sequence[str] = (),
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    n_hard_neg: int = 16,
    xpol_weight: float = 0.25,
    ema_decay: float = 0.995,
    patience: int = 6,
    seed: int = 20261202,
    device: str = "auto",
) -> dict[str, Any]:
    """Run full training loop with EMA, epoch-by-epoch unseen val, and ML/DL health gates."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = MultiSpecSetFormer(cfg).to(dev)
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ema_model = copy.deepcopy(model).to(dev)
    ema_model.eval()

    anchor_val = evaluate_internal_val(None, pack, device=dev)
    log(
        f"Epoch 0 frozen anchor baseline: val_all={anchor_val['val_all']:.4f}, "
        f"val_cho={anchor_val['val_cho']:.4f}, val_both_pol={anchor_val['val_both_pol']:.4f}, "
        f"val_timstof={anchor_val['val_timstof']:.4f}, val_single={anchor_val['val_single_spec']:.4f}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, math.ceil(len(pack.train_items) / batch_size))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_score = -1.0
    best_epoch = 0
    best_ema_score = -1.0
    best_ema_epoch = 0
    no_improve = 0
    history: list[dict[str, Any]] = []
    t_start = time.time()

    best_ckpt = out_dir / "multispec_setformer_best.pt"
    best_ema_ckpt = out_dir / "multispec_setformer_best_ema.pt"

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        order = rng.permutation(len(pack.train_items))
        ep_losses = {"total": 0.0, "isomer": 0.0, "inbatch": 0.0, "xpol": 0.0}
        n_batches = 0

        for i in range(0, len(order), batch_size):
            b_idx = order[i : i + batch_size]
            batch_items = [pack.train_items[int(j)] for j in b_idx]
            optimizer.zero_grad(set_to_none=True)
            loss, st = compute_batch_loss(
                model,
                pack,
                batch_items,
                device=dev,
                rng=rng,
                n_hard_neg=n_hard_neg,
                xpol_weight=xpol_weight,
                training=True,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            update_ema(ema_model, model, ema_decay)

            for k in ep_losses:
                ep_losses[k] += st[k]
            n_batches += 1

        for k in ep_losses:
            ep_losses[k] = round(ep_losses[k] / max(n_batches, 1), 5)

        val_live = evaluate_internal_val(model, pack, device=dev)
        val_ema = evaluate_internal_val(ema_model, pack, device=dev)
        health_live = model.health_snapshot(init_sd)
        health_ema = ema_model.health_snapshot(init_sd)

        ep_rec = {
            "epoch": ep,
            "seconds": round(time.time() - t_ep, 2),
            "lr": round(float(scheduler.get_last_lr()[0]), 7),
            "train_loss": ep_losses,
            "val_live": val_live,
            "val_ema": val_ema,
            "logit_scale": health_live["scalars"]["logit_scale"]["value"],
            "res_alpha": health_live["scalars"]["res_alpha"]["value"],
            "min_rel_l2": min(health_live["module_rel_l2"].values()) if health_live["module_rel_l2"] else 0.0,
        }
        history.append(ep_rec)
        log(
            f"Epoch {ep:02d}/{epochs} ({ep_rec['seconds']:.1f}s) "
            f"loss={ep_losses['total']:.4f} (iso={ep_losses['isomer']:.4f}, xp={ep_losses['xpol']:.4f}) | "
            f"live cho={val_live['val_cho']:.4f} both={val_live['val_both_pol']:.4f} | "
            f"ema cho={val_ema['val_cho']:.4f} both={val_ema['val_both_pol']:.4f} | "
            f"scale={ep_rec['logit_scale']:.1f} alpha={ep_rec['res_alpha']:.3f}"
        )

        improved = False
        if val_live["composite"] > best_score:
            best_score = val_live["composite"]
            best_epoch = ep
            improved = True
            rec = {
                "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "kind": "live",
                "epoch": ep,
                "ranker_files": list(cfg.ranker_files),
                "ranker_sha256s": list(ranker_shas),
                "anchor_val": anchor_val,
                "val_metrics": val_live,
                "health": health_live,
            }
            model.save_checkpoint(best_ckpt, rec)
            (out_dir / "multispec_setformer_best.record.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")

        if val_ema["composite"] > best_ema_score:
            best_ema_score = val_ema["composite"]
            best_ema_epoch = ep
            improved = True
            rec_ema = {
                "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "kind": "ema",
                "epoch": ep,
                "ranker_files": list(cfg.ranker_files),
                "ranker_sha256s": list(ranker_shas),
                "anchor_val": anchor_val,
                "val_metrics": val_ema,
                "health": health_ema,
            }
            ema_model.save_checkpoint(best_ema_ckpt, rec_ema)
            (out_dir / "multispec_setformer_best_ema.record.json").write_text(
                json.dumps(rec_ema, indent=2) + "\n", encoding="utf-8"
            )

        if improved:
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                log(f"Early stopping at epoch {ep} (no improvement for {patience} epochs)")
                break

    summary = {
        "schema": "track3_multispec_setformer_train/v1",
        "elapsed_seconds": round(time.time() - t_start, 2),
        "device": dev,
        "n_train": len(pack.train_items),
        "n_val": len(pack.val_items),
        "anchor_val": anchor_val,
        "best_epoch": best_epoch,
        "best_composite": best_score,
        "best_ema_epoch": best_ema_epoch,
        "best_ema_composite": best_ema_score,
        "best_ckpt": str(best_ckpt),
        "best_ckpt_sha256": sha256_file(best_ckpt) if best_ckpt.is_file() else None,
        "best_ema_ckpt": str(best_ema_ckpt),
        "best_ema_ckpt_sha256": sha256_file(best_ema_ckpt) if best_ema_ckpt.is_file() else None,
        "history": history,
    }
    (out_dir / "train_log.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train MultiSpecSetFormer on pre-extracted Ranker-v2 embeddings.")
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--ranker-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ranker-files", type=str, default=",".join(DEFAULT_RANKER_FILES))
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n-hard-neg", type=int, default=16)
    ap.add_argument("--xpol-weight", type=float, default=0.25)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args(argv)

    ranker_files = tuple(s.strip() for s in args.ranker_files.split(",") if s.strip())
    spec_embs, struct_embs, ranker_shas = extract_or_load_embeddings(
        args.pack,
        args.ranker_dir,
        ranker_files,
        args.out / "emb_cache",
        device=args.device,
        threads=args.threads,
        processes=args.processes,
    )

    mol_df = pq.read_table(args.pack / "molecules.parquet").to_pandas()
    spec_df = pq.read_table(
        args.pack / "spectra.parquet",
        columns=["molecule_key", "adduct", "energy_bits", "num_peaks"],
    ).to_pandas()
    struct_df = pq.read_table(args.pack / "structures.parquet", columns=["key"]).to_pandas()
    pool_df = pq.read_table(args.pack / "isomer_pools.parquet").to_pandas()
    val_panel_df = pq.read_table(args.pack / "val_panel.parquet").to_pandas()

    pool_map = dict(zip(pool_df["molecule_key"].astype(str), pool_df["neg_keys"].tolist()))
    val_panel_map = dict(zip(val_panel_df["molecule_key"].astype(str), val_panel_df["neg_keys"].tolist()))

    pack = IndexedPack(
        mol_df,
        spec_df,
        struct_df["key"].astype(str).tolist(),
        pool_map,
        val_panel_map,
        spec_embs,
        struct_embs,
    )
    log(f"Indexed pack ready: train={len(pack.train_items):,}, val={len(pack.val_items):,}, d_emb={pack.d_emb}")

    cfg = SetFormerConfig(
        d_emb=pack.d_emb,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        ranker_files=ranker_files,
    )
    summary = train_setformer(
        pack,
        cfg,
        args.out,
        ranker_shas=ranker_shas,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        n_hard_neg=args.n_hard_neg,
        xpol_weight=args.xpol_weight,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
    )
    log(
        f"Training finished in {summary['elapsed_seconds']:.1f}s | "
        f"best_ema epoch={summary['best_ema_epoch']} composite={summary['best_ema_composite']:.4f} "
        f"(anchor={summary['anchor_val']['composite']:.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
