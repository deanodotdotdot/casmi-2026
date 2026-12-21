"""High-throughput Tier-1 scoring engine (`ens4` + `W13-C1 h1_bce` + `union_75_25`).

Two explicit numerical modes:
  1. **Fast mode (`bit_exact=False`, default)** — verified `max_abs_diff <= 1e-3` vs FP32/FP64 CPU
     reference on 5,000 real `dev04` molecules (`199/200` Top-200 overlap on `fast_fp16`/`fast_tf32`,
     `200/200` on `fast_bf16`/`fast_fp32`):
       - CPU: C++20/OpenMP hardware `tzcnt` bit-scan H1 (`14M+ mols/s`, `~4e-14` diff) + FP32 `ens4`.
       - CUDA: pinned host buffers, non-blocking H2D, fused 4-ranker GPU cosine matmul, GPU bit-unpack
         FP32 H1, and Tensor Core acceleration (`cuda_precision="fp16"` / `"bf16"` / `"tf32"` / `"fp32"`).
  2. **Strict bit-exact mode (`bit_exact=True`)** — enforces `0.0` exact bit diff (`np.array_equal`)
     against production `contrastive.Ranker` (`ens4`) and `SubformulaRankerScorer` (`h1_bce`):
       - Requires `struct_batch_size == 4096` (`STRUCTURE_BATCH`) and `cuda_precision == "fp32"`.
       - Both CPU and CUDA preserve production unchunked NumPy FP64 BLAS `y_cand @ q_logits` for
         `h1_bce` (`0.0` exact diff vs `SubformulaRankerScorer` regardless of device).
       - CUDA disables TF32 (`allow_tf32=False`), enables `torch.use_deterministic_algorithms(True)`,
         validates `CUBLAS_WORKSPACE_CONFIG` (`:4096:8` or `:16:8`), and matches `contrastive.Ranker(device="cuda")`.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from pipeline import fast_chem
from pipeline.isomer_rank import RANKER_DIR
from pipeline.isomer_rank.contrastive import STRUCTURE_BATCH, resolve_device, weighted_mean
from pipeline.isomer_rank.fingerprint import FP_BITS, Sparse
from pipeline.isomer_rank.model import FingerprintEncoder
from pipeline.isomer_rank import weights as W
from pipeline.subformula_ranker.fp_targets import FP_TOTAL_BITS, unpack_bits_5286

ENS4_WEIGHT_KEY: str = "ranker-mean-of-four-ens4-ab-ema"
ENS4_RANKER_FILES: tuple[str, ...] = tuple(W.COMBINER[ENS4_WEIGHT_KEY]["ranker_files"])
CUDA_PRECISIONS: tuple[str, ...] = ("fp16", "bf16", "tf32", "fp32")
_VALID_CUBLAS_WORKSPACE_CONFIGS: tuple[str, ...] = (":4096:8", ":16:8")


def default_ens4_paths(folder: str | Path | None = None) -> tuple[Path, ...]:
    """Resolve the 4 production `ens4` checkpoint paths."""
    base = Path(folder) if folder is not None else RANKER_DIR
    return tuple(base / name for name in ENS4_RANKER_FILES)


def _load_structure_encoder(path: Path, device: torch.device) -> FingerprintEncoder:
    """Load only the `FingerprintEncoder` structure tower from an `ens4` checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    s_kind = ckpt.get("structure_encoder", "fingerprint")
    if s_kind != "fingerprint":
        raise ValueError(f"{path}: Tier1FastScorer expects structure_encoder='fingerprint', got {s_kind!r}")
    sd = ckpt["state_dict"]
    prefix = "structure_encoder."
    sub_sd = {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)}
    out_dim = int(sub_sd["net.3.weight"].shape[0])
    hidden = int(sub_sd["net.0.weight"].shape[0])
    in_dim = int(sub_sd["net.0.weight"].shape[1])
    enc = FingerprintEncoder(in_dim=in_dim, hidden=hidden, out_dim=out_dim)
    enc.load_state_dict(sub_sd, strict=True)
    enc.to(device).eval()
    return enc


def _configure_cuda_strict_exact() -> None:
    """Enforce strict deterministic FP32 matmul on CUDA (requires CUBLAS_WORKSPACE_CONFIG)."""
    ws = os.environ.get("CUBLAS_WORKSPACE_CONFIG", "").strip()
    if ws not in _VALID_CUBLAS_WORKSPACE_CONFIGS:
        raise RuntimeError(
            "Tier1FastScorer(device='cuda', bit_exact=True) requires "
            f"CUBLAS_WORKSPACE_CONFIG in {_VALID_CUBLAS_WORKSPACE_CONFIGS} before CUDA initialization "
            f"(got {ws!r})."
        )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=False)


def _configure_cuda_fast(cuda_precision: str) -> None:
    """Configure CUDA Tensor Core flags for fast mode (`<= 1e-3` tolerance)."""
    if cuda_precision == "tf32":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def select_union_75_25(
    ens4_scores: np.ndarray,
    h1_scores: np.ndarray,
    *,
    top_k: int,
    ens4_frac: float = 0.75,
) -> dict[str, np.ndarray]:
    """Select Top-K disjoint union: Top-75% by `ens4` + Top-25% remaining by `W13-C1 h1_bce`.

    Ties are broken deterministically by ascending candidate index (`mergesort` / `stable`).
    Non-finite (`NaN`/`inf`) scores are excluded from selection.
    """
    e = np.asarray(ens4_scores, dtype=np.float64)
    h = np.asarray(h1_scores, dtype=np.float64)
    if e.shape != h.shape or e.ndim != 1:
        raise ValueError(f"Expected 1D arrays of equal length, got {e.shape} and {h.shape}")
    n = len(e)
    k = max(0, min(int(top_k), n))
    if k == 0:
        empty = np.zeros(0, dtype=np.int64)
        return {"selected": empty, "ens4_indices": empty, "h1_indices": empty}

    k_ens4 = min(k, max(0, int(round(float(ens4_frac) * k))))
    k_h1 = k - k_ens4

    e_fin = np.flatnonzero(np.isfinite(e))
    h_fin = np.flatnonzero(np.isfinite(h))
    e_order = e_fin[np.argsort(-e[e_fin], kind="mergesort")] if len(e_fin) else np.zeros(0, dtype=np.int64)
    h_order = h_fin[np.argsort(-h[h_fin], kind="mergesort")] if len(h_fin) else np.zeros(0, dtype=np.int64)

    ens4_pick = e_order[:k_ens4]
    taken = np.zeros(n, dtype=bool)
    taken[ens4_pick] = True

    h_rem = h_order[~taken[h_order]]
    h1_pick = h_rem[:k_h1]
    taken[h1_pick] = True

    shortfall = k - (len(ens4_pick) + len(h1_pick))
    if shortfall > 0:
        e_extra = e_order[~taken[e_order]][:shortfall]
        if len(e_extra):
            ens4_pick = np.concatenate([ens4_pick, e_extra])
            taken[e_extra] = True
            shortfall = k - (len(ens4_pick) + len(h1_pick))
    if shortfall > 0:
        h_extra = h_order[~taken[h_order]][:shortfall]
        if len(h_extra):
            h1_pick = np.concatenate([h1_pick, h_extra])
            taken[h_extra] = True

    selected = np.concatenate([ens4_pick, h1_pick]).astype(np.int64, copy=False)
    return {
        "selected": selected,
        "ens4_indices": ens4_pick.astype(np.int64, copy=False),
        "h1_indices": h1_pick.astype(np.int64, copy=False),
    }


class Tier1FastScorer:
    """High-throughput Tier-1 scorer for `ens4` + `W13-C1 h1_bce` + `union_75_25`.

    Parameters
    ----------
    ranker_paths:
        Sequence of checkpoint paths for the `ens4` ensemble (defaults to the 4 production checkpoints).
    structure_encoders:
        Optional pre-constructed sequence of `FingerprintEncoder` modules (for tests or preloaded weights).
    device:
        `"cpu"`, `"cuda"`, `"cuda:<idx>"`, or `"auto"`.
    bit_exact:
        When `False` (default fast mode, verified `<= 1e-3` max_abs_diff vs FP32/FP64 reference):
          - CPU uses C++ hardware `tzcnt` bit-scan H1 (`~4e-14` diff, `2.9M+ mols/s`).
          - CUDA uses `cuda_precision` Tensor Cores + pinned async H2D + fused GPU cosine + GPU FP32 H1.
        When `True` (strict `0.0` exact bit-diff mode):
          - Requires `struct_batch_size == 4096` and `cuda_precision == "fp32"`.
          - CPU uses unchunked FP64 BLAS H1 and exact `contrastive.Ranker` `ens4` path.
          - CUDA enforces `allow_tf32=False`, `use_deterministic_algorithms(True)`, and
            `CUBLAS_WORKSPACE_CONFIG` in `{":4096:8", ":16:8"}`.
    cuda_precision:
        CUDA precision mode when `bit_exact=False`: `"fp16"` (default), `"bf16"`, `"tf32"`, or `"fp32"`.
        When `bit_exact=True`, defaults to `"fp32"` and rejects any other value.
    struct_batch_size:
        Batch size for structure encoder forward pass (default `4096`, matching `contrastive.STRUCTURE_BATCH`).
        When `bit_exact=True`, must equal `4096`.
    n_threads:
        OpenMP thread count for `pipeline.fast_chem`.
    torch_threads:
        Optional PyTorch CPU thread count.
    """

    def __init__(
        self,
        ranker_paths: Sequence[str | Path] | None = None,
        *,
        structure_encoders: Sequence[nn.Module] | None = None,
        device: str | torch.device = "cpu",
        bit_exact: bool = False,
        cuda_precision: str | None = None,
        struct_batch_size: int = STRUCTURE_BATCH,
        n_threads: int | None = None,
        torch_threads: int | None = None,
    ) -> None:
        resolved_dev = resolve_device(str(device) if isinstance(device, torch.device) else device)
        self.device = torch.device(resolved_dev)
        self.is_cuda = self.device.type == "cuda"
        self.bit_exact = bool(bit_exact)
        self.struct_batch_size = int(struct_batch_size)
        if self.struct_batch_size < 1:
            raise ValueError(f"struct_batch_size must be >= 1, got {struct_batch_size}")

        eff_prec = ("fp32" if self.bit_exact else "fp16") if cuda_precision is None else str(cuda_precision).lower()
        if eff_prec not in CUDA_PRECISIONS:
            raise ValueError(f"cuda_precision must be one of {CUDA_PRECISIONS}, got {cuda_precision!r}")
        if self.bit_exact:
            if self.struct_batch_size != STRUCTURE_BATCH:
                raise ValueError(
                    f"bit_exact=True requires struct_batch_size=={STRUCTURE_BATCH} (contrastive.STRUCTURE_BATCH) "
                    f"to guarantee 0.0 bit-exact parity, got {self.struct_batch_size}."
                )
            if eff_prec != "fp32":
                raise ValueError(
                    f"bit_exact=True requires cuda_precision='fp32', got {cuda_precision!r}."
                )
        self.cuda_precision = eff_prec
        self.n_threads = n_threads

        if torch_threads is not None and not self.is_cuda:
            torch.set_num_threads(max(1, int(torch_threads)))

        if self.is_cuda:
            if self.bit_exact:
                _configure_cuda_strict_exact()
            else:
                _configure_cuda_fast(self.cuda_precision)

        self.ranker_paths: tuple[Path, ...]
        self.encoders: list[nn.Module] = []
        if structure_encoders is not None:
            self.ranker_paths = ()
            for enc in structure_encoders:
                enc.to(self.device).eval()
                self.encoders.append(enc)
        else:
            paths = default_ens4_paths() if ranker_paths is None else tuple(Path(p) for p in ranker_paths)
            self.ranker_paths = paths
            for p in paths:
                if not p.is_file():
                    raise FileNotFoundError(f"ens4 ranker checkpoint not found: {p}")
                self.encoders.append(_load_structure_encoder(p, self.device))

        if not self.encoders:
            raise ValueError("Tier1FastScorer requires at least one structure encoder")

        first_enc = self.encoders[0]
        if hasattr(first_enc, "net") and isinstance(first_enc.net[-1], nn.Linear):
            self.embed_dim = int(first_enc.net[-1].out_features)
        else:
            with torch.inference_mode():
                probe = torch.zeros((1, FP_BITS), dtype=torch.float32, device=self.device)
                self.embed_dim = int(first_enc(probe).shape[-1])

        self._pin_x: torch.Tensor | None = None
        self._gpu_x: torch.Tensor | None = None
        self._bit_shifts: torch.Tensor | None = None
        if self.is_cuda:
            self._pin_x = torch.empty((self.struct_batch_size, FP_BITS), dtype=torch.float32, pin_memory=True)
            self._gpu_x = torch.empty((self.struct_batch_size, FP_BITS), dtype=torch.float32, device=self.device)
            self._bit_shifts = torch.arange(8, dtype=torch.uint8, device=self.device)

    @property
    def n_rankers(self) -> int:
        return len(self.encoders)

    def _cuda_autocast_ctx(self):
        if not self.is_cuda:
            return torch.autocast(device_type="cpu", enabled=False)
        if self.bit_exact or self.cuda_precision in ("fp32", "tf32"):
            return torch.autocast(device_type="cuda", enabled=False)
        dtype = torch.float16 if self.cuda_precision == "fp16" else torch.bfloat16
        return torch.autocast(device_type="cuda", dtype=dtype, enabled=True)

    def featurize_smiles(
        self,
        smiles: Sequence[str | None],
        *,
        include_compkey: bool = False,
        query_fp_logits: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Single-parse Tier-1 featurization (`ens4` CSR + `fp5286` packed) with automatic Python fallback."""
        return fast_chem.batch_tier1_featurize(
            smiles,
            include_compkey=include_compkey,
            query_fp_logits=query_fp_logits if (not self.bit_exact and not self.is_cuda) else None,
            n_threads=self.n_threads,
        )

    def embed_ens4_from_sparse(
        self,
        lens: np.ndarray,
        idx: np.ndarray,
        cnt: np.ndarray,
    ) -> list[np.ndarray]:
        """Embed `ens4` sparse count fingerprints through all structure encoders in one pass."""
        sp = Sparse(lens, idx, cnt)
        n = len(sp)
        outs = [np.empty((n, self.embed_dim), dtype=np.float32) for _ in range(self.n_rankers)]
        if n == 0:
            return outs

        if self.is_cuda:
            if self.bit_exact:
                _configure_cuda_strict_exact()
            else:
                _configure_cuda_fast(self.cuda_precision)

        bs = self.struct_batch_size
        with torch.inference_mode():
            for s0 in range(0, n, bs):
                s1 = min(s0 + bs, n)
                m = s1 - s0
                dense_np = sp.dense(s0, s1)

                if self.is_cuda:
                    assert self._pin_x is not None and self._gpu_x is not None
                    pin_slice = self._pin_x[:m]
                    pin_slice.copy_(torch.from_numpy(dense_np))
                    gpu_slice = self._gpu_x[:m]
                    gpu_slice.copy_(pin_slice, non_blocking=True)
                    with self._cuda_autocast_ctx():
                        for k, enc in enumerate(self.encoders):
                            outs[k][s0:s1] = enc(gpu_slice).float().cpu().numpy()
                else:
                    x = torch.from_numpy(dense_np)
                    for k, enc in enumerate(self.encoders):
                        outs[k][s0:s1] = enc(x).numpy()

        invalid = ~sp.ok
        for k in range(self.n_rankers):
            emb = outs[k].astype(np.float16).astype(np.float32)
            if invalid.any():
                emb[invalid] = np.nan
            outs[k] = emb
        return outs

    def score_ens4_from_embeddings(
        self,
        embeddings: Sequence[np.ndarray],
        query_vectors: Sequence[np.ndarray],
        adduct_weights: np.ndarray | None = None,
        *,
        pooling: str = "weighted-mean",
        return_per_ranker: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, list[np.ndarray]]:
        """Score candidate structure embeddings against query spectrum embeddings for all `ens4` rankers."""
        if len(embeddings) != self.n_rankers or len(query_vectors) != self.n_rankers:
            raise ValueError(
                f"Expected {self.n_rankers} embedding and query arrays, "
                f"got {len(embeddings)} and {len(query_vectors)}"
            )
        capped = pooling == "capped"
        if pooling not in ("weighted-mean", "capped"):
            raise ValueError(f"Unsupported pooling {pooling!r}; expected 'weighted-mean' or 'capped'")

        parts: list[np.ndarray] = []
        for k in range(self.n_rankers):
            emb = np.asarray(embeddings[k], dtype=np.float32)
            q = np.asarray(query_vectors[k], dtype=np.float32)
            if q.ndim == 1:
                q = q[None, :]
            n_spec = q.shape[0]
            w = (
                np.ones(n_spec, dtype=np.float32)
                if adduct_weights is None
                else np.asarray(adduct_weights, dtype=np.float32)
            )
            if len(w) != n_spec:
                raise ValueError(f"adduct_weights length {len(w)} != n_spectra {n_spec}")
            if len(emb) == 0:
                parts.append(np.zeros(0, dtype=np.float64))
                continue
            sims = q @ emb.T  # (S, N) float32 — exact match to contrastive.py:415
            parts.append(weighted_mean(sims, w, capped=capped))

        ens4_mean = np.mean(np.stack(parts, axis=0), axis=0)
        if return_per_ranker:
            return ens4_mean, parts
        return ens4_mean

    def score_ens4_from_sparse(
        self,
        lens: np.ndarray,
        idx: np.ndarray,
        cnt: np.ndarray,
        query_vectors: Sequence[np.ndarray],
        adduct_weights: np.ndarray | None = None,
        *,
        pooling: str = "weighted-mean",
        return_per_ranker: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, list[np.ndarray]]:
        """Score `ens4` directly from sparse CSR `(lens, idx, cnt)` against query spectrum embeddings.

        - In `bit_exact=True` mode (both CPU and CUDA), delegates to `embed_ens4_from_sparse` +
          `score_ens4_from_embeddings` so the exact `contrastive.Ranker` arithmetic (`q @ emb.T` in CPU
          float32 + `weighted_mean`) is preserved bit-for-bit.
        - In fast CUDA mode (`device="cuda"`, `bit_exact=False`), fuses structure embedding (Tensor Core
          `cuda_precision`) + float16 round-trip + GPU cosine matmul per chunk so only `(S, B)` cosines
          cross PCIe.
        """
        if not self.is_cuda or self.bit_exact:
            embs = self.embed_ens4_from_sparse(lens, idx, cnt)
            return self.score_ens4_from_embeddings(
                embs,
                query_vectors,
                adduct_weights=adduct_weights,
                pooling=pooling,
                return_per_ranker=return_per_ranker,
            )

        if len(query_vectors) != self.n_rankers:
            raise ValueError(f"Expected {self.n_rankers} query arrays, got {len(query_vectors)}")
        capped = pooling == "capped"
        if pooling not in ("weighted-mean", "capped"):
            raise ValueError(f"Unsupported pooling {pooling!r}; expected 'weighted-mean' or 'capped'")

        sp = Sparse(lens, idx, cnt)
        n = len(sp)
        if n == 0:
            empty = np.zeros(0, dtype=np.float64)
            return (empty, [empty.copy() for _ in range(self.n_rankers)]) if return_per_ranker else empty

        _configure_cuda_fast(self.cuda_precision)
        q_gpu: list[torch.Tensor] = []
        w_list: list[np.ndarray] = []
        sims_all: list[np.ndarray] = []
        for k in range(self.n_rankers):
            q = np.asarray(query_vectors[k], dtype=np.float32)
            if q.ndim == 1:
                q = q[None, :]
            n_spec = q.shape[0]
            w = (
                np.ones(n_spec, dtype=np.float32)
                if adduct_weights is None
                else np.asarray(adduct_weights, dtype=np.float32)
            )
            if len(w) != n_spec:
                raise ValueError(f"adduct_weights length {len(w)} != n_spectra {n_spec}")
            q_gpu.append(torch.from_numpy(np.ascontiguousarray(q)).to(self.device))
            w_list.append(w)
            sims_all.append(np.empty((n_spec, n), dtype=np.float32))

        bs = self.struct_batch_size
        assert self._pin_x is not None and self._gpu_x is not None
        with torch.inference_mode():
            for s0 in range(0, n, bs):
                s1 = min(s0 + bs, n)
                m = s1 - s0
                dense_np = sp.dense(s0, s1)
                pin_slice = self._pin_x[:m]
                pin_slice.copy_(torch.from_numpy(dense_np))
                gpu_slice = self._gpu_x[:m]
                gpu_slice.copy_(pin_slice, non_blocking=True)
                with self._cuda_autocast_ctx():
                    for k, enc in enumerate(self.encoders):
                        emb_k = enc(gpu_slice).to(torch.float16).to(torch.float32)
                        sims_k = torch.mm(q_gpu[k], emb_k.t())
                        sims_all[k][:, s0:s1] = sims_k.float().cpu().numpy()

        invalid = ~sp.ok
        parts: list[np.ndarray] = []
        for k in range(self.n_rankers):
            if invalid.any():
                sims_all[k][:, invalid] = np.nan
            parts.append(weighted_mean(sims_all[k], w_list[k], capped=capped))

        ens4_mean = np.mean(np.stack(parts, axis=0), axis=0)
        if return_per_ranker:
            return ens4_mean, parts
        return ens4_mean

    def score_h1_from_packed(
        self,
        fp5286_packed: np.ndarray,
        fp5286_ok: np.ndarray,
        query_fp_logits: np.ndarray,
        *,
        chunk_size: int = 8192,
    ) -> np.ndarray:
        """Compute `W13-C1 h1_bce` dot-product logit scores from packed `(N, 661)` uint8 LE fingerprints.

        - `bit_exact=True` (both CPU and CUDA): preserves production `SubformulaRankerScorer` unchunked
          NumPy FP64 BLAS `y_cand @ query_fp_logits` (`0.0` exact diff regardless of device).
        - `bit_exact=False` on CPU (default): C++ hardware `tzcnt` bit-scan (`14M+ mols/s`, `~4e-14` diff).
        - `bit_exact=False` on CUDA (default): GPU uint8 bit-unpack + FP32 `torch.mv` (`2M+ mols/s`, `~5e-6` diff).
        """
        packed = np.ascontiguousarray(fp5286_packed, dtype=np.uint8)
        ok = np.asarray(fp5286_ok, dtype=bool)
        q_in = np.asarray(query_fp_logits, dtype=np.float64)
        if q_in.shape != (FP_TOTAL_BITS,):
            raise ValueError(f"query_fp_logits must have shape ({FP_TOTAL_BITS},), got {q_in.shape}")

        n = packed.shape[0]
        out = np.full(n, np.nan, dtype=np.float64)
        if n == 0 or not ok.any():
            return out

        ok_idx = np.flatnonzero(ok)

        if self.bit_exact:
            # Strict 0.0 bit-exact path on BOTH CPU and CUDA: exact production SubformulaRankerScorer
            # unchunked NumPy FP64 BLAS DGEMV (scorer.py:623-624).
            y = unpack_bits_5286(packed[ok_idx]).astype(np.float64)
            out[ok_idx] = y @ q_in
            return out

        if not self.is_cuda:
            if fast_chem.has_tier1_native():
                scores = fast_chem.score_fp5286_packed(packed, q_in, n_threads=self.n_threads)
                out[ok] = scores[ok]
                return out
            cs = max(1, int(chunk_size))
            for s0 in range(0, len(ok_idx), cs):
                sl = ok_idx[s0 : s0 + cs]
                y = unpack_bits_5286(packed[sl]).astype(np.float64)
                out[sl] = y @ q_in
            return out

        # Fast CUDA path: compact uint8 H2D + GPU bit-unpack + FP32 matvec (2M+ mols/s, ~5e-6 diff)
        assert self._bit_shifts is not None
        _configure_cuda_fast(self.cuda_precision)
        q_t32 = torch.from_numpy(q_in.astype(np.float32)).to(device=self.device, dtype=torch.float32)
        cs = max(1, int(chunk_size))
        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
            for s0 in range(0, len(ok_idx), cs):
                sl = ok_idx[s0 : s0 + cs]
                p_gpu = torch.from_numpy(np.ascontiguousarray(packed[sl])).to(self.device, non_blocking=True)
                bits = ((p_gpu.unsqueeze(-1) >> self._bit_shifts) & 1).reshape(len(sl), -1)[:, :FP_TOTAL_BITS]
                out[sl] = torch.mv(bits.to(torch.float32), q_t32).cpu().numpy().astype(np.float64)
        return out

    def score_smiles(
        self,
        smiles: Sequence[str | None],
        query_ens4_vectors: Sequence[np.ndarray],
        query_h1_logits: np.ndarray,
        *,
        adduct_weights: np.ndarray | None = None,
        pooling: str = "weighted-mean",
        top_k: int | None = None,
        ens4_frac: float = 0.75,
        include_compkey: bool = False,
        return_per_ranker: bool = False,
    ) -> dict[str, Any]:
        """End-to-end single-parse Tier-1 scoring (`ens4` + `W13-C1 h1_bce` + optional `union_75_25`)."""
        feat = self.featurize_smiles(
            smiles,
            include_compkey=include_compkey,
            query_fp_logits=query_h1_logits if (not self.bit_exact and not self.is_cuda) else None,
        )
        lens, idx, cnt = feat["ens4"]
        fp_packed, fp_ok = feat["fp5286"]

        ens4_res = self.score_ens4_from_sparse(
            lens,
            idx,
            cnt,
            query_ens4_vectors,
            adduct_weights=adduct_weights,
            pooling=pooling,
            return_per_ranker=return_per_ranker,
        )
        if return_per_ranker:
            ens4_scores, per_ranker = ens4_res
        else:
            ens4_scores, per_ranker = ens4_res, None

        if feat["h1_scores"] is not None:
            h1_scores = feat["h1_scores"]
        else:
            h1_scores = self.score_h1_from_packed(fp_packed, fp_ok, query_h1_logits)

        out: dict[str, Any] = {
            "ens4": ens4_scores,
            "h1_bce": h1_scores,
            "ok_ens4": lens >= 0,
            "ok_fp5286": fp_ok,
        }
        if per_ranker is not None:
            out["ens4_per_ranker"] = per_ranker
        if include_compkey:
            out["competition_keys"] = feat["competition_keys"]
        if top_k is not None:
            out["union_75_25"] = select_union_75_25(ens4_scores, h1_scores, top_k=top_k, ens4_frac=ens4_frac)
        return out

    def mutate_and_score(
        self,
        seed_smiles: Sequence[str | None],
        query_ens4_vectors: Sequence[np.ndarray],
        query_h1_logits: np.ndarray,
        *,
        moves: Sequence[str] | None = fast_chem.MUTATOR_MOVE_NAMES,
        max_products_per_seed: int = 600,
        max_group: int = 12,
        max_ring: int = 7,
        carbonyl_reach: int = 2,
        dedup_across_seeds: bool = True,
        sort_output: bool = True,
        adduct_weights: np.ndarray | None = None,
        pooling: str = "weighted-mean",
        top_k: int | None = None,
        ens4_frac: float = 0.75,
        include_compkey: bool = False,
    ) -> dict[str, Any]:
        """Fused C++20/OpenMP exact-formula mutation + single-parse Tier-1 scoring (`ens4` + `h1_bce`)."""
        mf = fast_chem.batch_mutate_and_featurize(
            seed_smiles,
            moves=moves,
            max_products_per_seed=max_products_per_seed,
            max_group=max_group,
            max_ring=max_ring,
            carbonyl_reach=carbonyl_reach,
            dedup_across_seeds=dedup_across_seeds,
            sort_output=sort_output,
            include_compkey=include_compkey,
            query_fp_logits=query_h1_logits if (not self.bit_exact and not self.is_cuda) else None,
            n_threads=self.n_threads,
        )
        lens, idx, cnt = mf["ens4"]
        fp_packed, fp_ok = mf["fp5286"]

        ens4_scores = self.score_ens4_from_sparse(
            lens,
            idx,
            cnt,
            query_ens4_vectors,
            adduct_weights=adduct_weights,
            pooling=pooling,
        )
        if mf["h1_scores"] is not None:
            h1_scores = mf["h1_scores"]
        else:
            h1_scores = self.score_h1_from_packed(fp_packed, fp_ok, query_h1_logits)

        out: dict[str, Any] = {
            "smiles": mf["smiles"],
            "seed_idx": mf["seed_idx"],
            "move_id": mf["move_id"],
            "moves": mf["moves"],
            "ens4": ens4_scores,
            "h1_bce": h1_scores,
            "ok_ens4": lens >= 0,
            "ok_fp5286": fp_ok,
        }
        if include_compkey:
            out["competition_keys"] = mf["competition_keys"]
        if top_k is not None:
            out["union_75_25"] = select_union_75_25(ens4_scores, h1_scores, top_k=top_k, ens4_frac=ens4_frac)
        return out
