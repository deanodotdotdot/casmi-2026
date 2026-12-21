"""Bit-exact & bounded-tolerance (`<= 1e-3`) GPU acceleration primitives for Stage-2 neural verifiers.

Self-contained runtime module (ZERO imports from `pipeline.results.*` or `legacy-pipeline/`, safe for
offline Kaggle `code.zip`).

Two operating contracts:
  1. **Strict bit-exact mode (`MASS_SPEC_BIT_EXACT=1` or `bit_exact=True`):**
     - `MASS_SPEC_BIT_EXACT=1` is strictly authoritative (cannot be weakened by `bit_exact=False`).
     - Enforces `allow_tf32 = False` via thread-safe reference-counted guard and disables autocast.
     - Verification gates enforce `max_abs_diff == 0.0` (`torch.equal` / `np.array_equal`).
  2. **Fast GPU mode (default when NOT in strict bit-exact mode):**
     - Permits FP16/BF16 Tensor Cores (via `amp_utils`), TF32, length-bucketed batching, CUDA Graphs,
       and `torch.compile`, gated by a strict **`max_abs_diff <= 1e-3`** verification check against eager!

Provides:
  1. `bit_exact_context`, `compile_requested`, `cuda_graph_requested`, `resolve_verify_tolerance`.
  2. `verify_callable_parity` / `verify_bit_exact_callable`: independent input snapshots + cloned reference
     outputs so aliased or in-place candidate mutations cannot defeat verification.
  3. `LengthBucketPlanner` / `iter_length_buckets`: deterministic length-sorted / ragged bucketed micro-batching
     with exact inverse-permutation scatter back to original order and quadratic `O(N^2)` FLOP stats.
  4. `BucketedCudaGraphRunner`: full nested input-signature validation, mandatory parity self-test, and
     safe eviction/fallback to eager on any replay error.
  5. `maybe_compile_bit_exact` + `_VerifiedCompiledCallable`: guards every subsequent call across new shape
     specializations and runtime exceptions, failing closed to eager on any drift > `max_tol` or error.
  6. `pin_tensors`, `to_device_async`, `PinnedPrefetchLoader`: cancellation-aware pinned async H2D prefetch
     with zero leaked threads on early consumer termination.
  7. `DeviceTensorAccumulator`: zero-sync on-device output accumulation with one final CPU transfer.
"""
from __future__ import annotations

import contextlib
import math
import os
import queue
import threading
from typing import Any, Callable, Iterator, Mapping, Sequence, TypeVar

import numpy as np
import torch

from pipeline.amp_utils import (
    _enter_strict_context,
    _exit_strict_context,
    active_execution_state,
    bit_exact_enabled_by_env,
    in_strict_bit_exact_context,
    is_bit_exact,
    no_tf32_guard,
)

T = TypeVar("T")

ENV_TORCH_COMPILE = "MASS_SPEC_TORCH_COMPILE"
ENV_ALLOW_NON_BITEXACT_COMPILE = "MASS_SPEC_ALLOW_NON_BITEXACT_COMPILE"
ENV_CUDA_GRAPH = "MASS_SPEC_CUDA_GRAPH"

FAST_GPU_MAX_ABS_TOL = 1e-3
DEFAULT_ATOM_BUCKETS: tuple[int, ...] = (16, 24, 32, 48, 64, 96, 128)
_TRUTHY = ("1", "true", "yes", "on")


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY


def compile_requested(compile_model: bool | None = None) -> bool:
    """Resolve whether `torch.compile` was requested via explicit flag or `MASS_SPEC_TORCH_COMPILE=1`."""
    if compile_model is not None:
        return bool(compile_model)
    return _env_truthy(ENV_TORCH_COMPILE)


def cuda_graph_requested(use_cuda_graph: bool | None = None) -> bool:
    """Resolve whether CUDA Graph capture was requested via explicit flag or `MASS_SPEC_CUDA_GRAPH=1`."""
    if use_cuda_graph is not None:
        return bool(use_cuda_graph)
    return _env_truthy(ENV_CUDA_GRAPH)


def resolve_verify_tolerance(
    *,
    bit_exact: bool | None = None,
    max_tol: float | None = None,
) -> float:
    """Resolve parity gate tolerance: `0.0` in strict bit-exact mode, else `max_tol` (default `1e-3`).

    `MASS_SPEC_BIT_EXACT=1` is strictly authoritative and always forces `0.0`.
    """
    if is_bit_exact(bit_exact):
        return 0.0
    if max_tol is not None:
        return max(0.0, float(max_tol))
    return FAST_GPU_MAX_ABS_TOL


# ============================================================================== 1. Bit-exact FP32 guard & parity gate


@contextlib.contextmanager
def bit_exact_context(
    device: str | torch.device = "cpu",
    *,
    enabled: bool = True,
) -> Iterator[None]:
    """Enforce deterministic FP32 execution (`allow_tf32 = False`, CPU & CUDA autocast off, thread-local strict flag).

    If `MASS_SPEC_BIT_EXACT=1` is set in env or the thread is already in a strict context, remains enabled
    even if `enabled=False`.
    """
    if not enabled and not (bit_exact_enabled_by_env() or in_strict_bit_exact_context()):
        yield
        return
    _enter_strict_context()
    try:
        with no_tf32_guard(), torch.autocast(device_type="cpu", enabled=False), torch.autocast(
            device_type="cuda", enabled=False
        ):
            yield
    finally:
        _exit_strict_context()


def _clone_tree(obj: Any, _memo: dict[int, Any] | None = None) -> Any:
    """Deep-clone nested tensors / numpy arrays / dicts / lists / tuples while preserving shared object
    aliases within each independent snapshot (Round-2 Finding #6)."""
    if _memo is None:
        _memo = {}
    oid = id(obj)
    if oid in _memo:
        return _memo[oid]
    if isinstance(obj, torch.Tensor):
        res = obj.detach().clone()
        _memo[oid] = res
        return res
    if isinstance(obj, np.ndarray):
        res = obj.copy()
        _memo[oid] = res
        return res
    if isinstance(obj, dict):
        res = {}
        _memo[oid] = res
        for k, v in obj.items():
            res[k] = _clone_tree(v, _memo)
        return res
    if isinstance(obj, list):
        res = []
        _memo[oid] = res
        for v in obj:
            res.append(_clone_tree(v, _memo))
        return res
    if isinstance(obj, tuple):
        res = tuple(_clone_tree(v, _memo) for v in obj)
        _memo[oid] = res
        return res
    return obj


def _nested_signature(obj: Any, _seen: dict[int, int] | None = None) -> Any:
    """Compute a hashable complete structural signature of nested tensors (shape, stride, layout, dtype, device),
    arrays, containers, scalars, AND shared-object alias equivalence classes across all inputs
    (Round-2 Finding #3, Round-3 Finding #3)."""
    if _seen is None:
        _seen = {}
    if isinstance(obj, torch.Tensor):
        oid = id(obj)
        alias_id = _seen.get(oid)
        if alias_id is None:
            alias_id = len(_seen)
            _seen[oid] = alias_id
        return ("T", alias_id, tuple(obj.shape), tuple(obj.stride()), str(obj.layout), str(obj.dtype), str(obj.device))
    if isinstance(obj, np.ndarray):
        oid = id(obj)
        alias_id = _seen.get(oid)
        if alias_id is None:
            alias_id = len(_seen)
            _seen[oid] = alias_id
        return ("N", alias_id, tuple(obj.shape), tuple(obj.strides), str(obj.dtype))
    if isinstance(obj, dict):
        oid = id(obj)
        if oid in _seen:
            return ("D_REF", _seen[oid])
        alias_id = len(_seen)
        _seen[oid] = alias_id
        return ("D", alias_id, tuple((k, _nested_signature(obj[k], _seen)) for k in sorted(obj.keys(), key=str)))
    if isinstance(obj, list):
        oid = id(obj)
        if oid in _seen:
            return ("L_REF", _seen[oid])
        alias_id = len(_seen)
        _seen[oid] = alias_id
        return ("L", alias_id, tuple(_nested_signature(v, _seen) for v in obj))
    if isinstance(obj, tuple):
        return ("P", tuple(_nested_signature(v, _seen) for v in obj))
    if isinstance(obj, (int, float, bool, str, type(None))):
        return ("S", type(obj).__name__, obj)
    return ("O", type(obj).__name__)


def validate_amp_against_fp32(
    fn: Callable[..., Any],
    sample_args: tuple[Any, ...],
    device: str | torch.device,
    *,
    use_amp: bool,
    bit_exact: bool | None = None,
    max_tol: float | None = None,
    amp_context_fn: Callable[[], Any] | None = None,
) -> tuple[bool, float]:
    """Validate opt-in AMP execution against a strict FP32 eager reference outside autocast (Round-3 Finding #2).

    Returns `(use_amp_approved, max_abs_diff)`. Always returns `(False, 0.0)` when `use_amp=False` or
    strict bit-exact mode is active; returns `(False, diff)` whenever `diff > max_tol` (default `1e-3`).
    """
    from pipeline.amp_utils import amp_context

    if not use_amp or is_bit_exact(bit_exact):
        return False, 0.0
    tol = resolve_verify_tolerance(bit_exact=bit_exact, max_tol=max_tol)
    dev = torch.device(device)

    def _ref(*a: Any) -> Any:
        with bit_exact_context(dev):
            return fn(*a)

    def _cand(*a: Any) -> Any:
        ctx = amp_context_fn() if amp_context_fn is not None else amp_context(dev, use_amp=True, bit_exact=False)
        with ctx:
            return fn(*a)

    ok, diff = verify_callable_parity(_cand, _ref, sample_args=sample_args, max_tol=tol)
    return bool(ok), float(diff)


def _compare_outputs(a: Any, b: Any, *, max_tol: float = 0.0) -> tuple[bool, float]:
    """Recursively compare two nested outputs under exact (`max_tol == 0.0`) or bounded (`<= max_tol`) parity."""
    tol = max(0.0, float(max_tol))
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if a.shape != b.shape:
            return False, float("inf")
        if tol == 0.0 and a.dtype != b.dtype:
            return False, float("inf")
        ta = a.detach().cpu()
        tb = b.detach().cpu()
        if ta.numel() == 0:
            return True, 0.0
        if ta.is_floating_point() or tb.is_floating_point():
            fa_all = ta.double()
            fb_all = tb.double()
            nan_a = torch.isnan(fa_all)
            nan_b = torch.isnan(fb_all)
            if not torch.equal(nan_a, nan_b):
                return False, float("inf")
            fin = ~nan_a
            if not bool(fin.any()):
                return True, 0.0
            if tol == 0.0:
                if bool(torch.equal(ta[fin], tb[fin])):
                    return True, 0.0
                diff = float((fa_all[fin] - fb_all[fin]).abs().max().item())
                return False, diff
            diff = float((fa_all[fin] - fb_all[fin]).abs().max().item())
            return (math.isfinite(diff) and diff <= tol), diff
        exact = bool(torch.equal(ta, tb))
        if exact:
            return True, 0.0
        diff = float((ta.to(torch.int64) - tb.to(torch.int64)).abs().max().item())
        return (tol > 0.0 and diff <= tol), diff

    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        if a.shape != b.shape:
            return False, float("inf")
        if tol == 0.0 and a.dtype != b.dtype:
            return False, float("inf")
        if a.size == 0:
            return True, 0.0
        if np.issubdtype(a.dtype, np.floating) or np.issubdtype(b.dtype, np.floating):
            fa = a.astype(np.float64, copy=False)
            fb = b.astype(np.float64, copy=False)
            nan_a = np.isnan(fa)
            nan_b = np.isnan(fb)
            if not np.array_equal(nan_a, nan_b):
                return False, float("inf")
            fin = ~nan_a
            if not bool(fin.any()):
                return True, 0.0
            if tol == 0.0:
                if bool(np.array_equal(a[fin], b[fin])):
                    return True, 0.0
                diff = float(np.max(np.abs(fa[fin] - fb[fin])))
                return False, diff
            diff = float(np.max(np.abs(fa[fin] - fb[fin])))
            return (math.isfinite(diff) and diff <= tol), diff
        exact = bool(np.array_equal(a, b))
        if exact:
            return True, 0.0
        diff = float(np.max(np.abs(a.astype(np.int64) - b.astype(np.int64))))
        return (tol > 0.0 and diff <= tol), diff

    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if set(a.keys()) != set(b.keys()):
            return False, float("inf")
        all_ok = True
        max_d = 0.0
        for k in a:
            ok_k, d_k = _compare_outputs(a[k], b[k], max_tol=tol)
            all_ok = all_ok and ok_k
            max_d = max(max_d, d_k)
        return all_ok, max_d

    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and type(a) is type(b):
        if len(a) != len(b):
            return False, float("inf")
        all_ok = True
        max_d = 0.0
        for x, y in zip(a, b):
            ok_i, d_i = _compare_outputs(x, y, max_tol=tol)
            all_ok = all_ok and ok_i
            max_d = max(max_d, d_i)
        return all_ok, max_d

    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True, 0.0
        diff = abs(fa - fb)
        return (fa == fb if tol == 0.0 else diff <= tol), diff

    if a == b:
        return True, 0.0
    return False, float("inf")


def _compare_outputs_bit_exact(a: Any, b: Any) -> tuple[bool, float]:
    """Recursively check exact bit equality (`0.0` max abs diff) between two nested outputs."""
    return _compare_outputs(a, b, max_tol=0.0)


def verify_callable_parity(
    candidate_fn: Callable[..., Any],
    reference_fn: Callable[..., Any],
    sample_args: tuple[Any, ...] = (),
    sample_kwargs: Mapping[str, Any] | None = None,
    *,
    max_tol: float = 0.0,
) -> tuple[bool, float]:
    """Verify `candidate_fn` vs `reference_fn` using independent input snapshots and cloned reference outputs.

    Cloning inputs and reference outputs prevents in-place or aliased candidate mutations from defeating
    the parity gate (Finding #7). Fails closed (`False`) on any exception or diff > `max_tol`.
    """
    kw = dict(sample_kwargs or {})
    try:
        ref_args, ref_kw = _clone_tree((sample_args, kw))
        cand_args, cand_kw = _clone_tree((sample_args, kw))
        with torch.inference_mode():
            ref_out = _clone_tree(reference_fn(*ref_args, **ref_kw))
            cand_out = candidate_fn(*cand_args, **cand_kw)
        return _compare_outputs(cand_out, ref_out, max_tol=max_tol)
    except Exception:  # noqa: BLE001
        return False, float("inf")


def verify_bit_exact_callable(
    candidate_fn: Callable[..., Any],
    reference_fn: Callable[..., Any],
    sample_args: tuple[Any, ...] = (),
    sample_kwargs: Mapping[str, Any] | None = None,
) -> tuple[bool, float]:
    """Verify `candidate_fn` matches `reference_fn` with `max_abs_diff == 0.0` (`torch.equal`/`np.array_equal`)."""
    return verify_callable_parity(candidate_fn, reference_fn, sample_args, sample_kwargs, max_tol=0.0)


# ============================================================================== 2. Length-sorted / bucketed batching


class LengthBucketPlanner:
    """Deterministic length-sorted / bucketed micro-batch planner with exact inverse-permutation scatter.

    Eliminates quadratic `O(N^2)` attention padding waste across mixed-size molecule pools (e.g. 12-atom
    and 80-atom natural products) while preserving exact deterministic ordering and 1-to-1 inverse scatter
    back to original candidate positions.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        *,
        buckets: Sequence[int] | None = None,
        tie_breakers: Sequence[Any] | None = None,
        fixed_pad_to_bucket: bool = False,
    ) -> None:
        self.n = len(lengths)
        self.batch_size = max(1, int(batch_size))
        self.lengths = [int(x) for x in lengths]
        self.buckets = tuple(sorted(int(b) for b in buckets if int(b) > 0)) if buckets is not None else None
        self.fixed_pad_to_bucket = bool(fixed_pad_to_bucket)

        if tie_breakers is not None and len(tie_breakers) != self.n:
            raise ValueError(f"tie_breakers length {len(tie_breakers)} != lengths length {self.n}")

        if self.n == 0:
            self.order: list[int] = []
            self.inverse_order: list[int] = []
            self.batches: list[list[int]] = []
            self.batch_max_lengths: list[int] = []
            return

        if tie_breakers is None:
            sorted_idx = sorted(range(self.n), key=lambda i: (self.lengths[i], i))
        else:
            sorted_idx = sorted(range(self.n), key=lambda i: (self.lengths[i], tie_breakers[i], i))

        batches: list[list[int]] = []
        batch_max_lengths: list[int] = []

        if self.buckets is None:
            for start in range(0, self.n, self.batch_size):
                b_idx = sorted_idx[start : start + self.batch_size]
                batches.append(b_idx)
                batch_max_lengths.append(max(self.lengths[i] for i in b_idx))
        else:
            groups: list[tuple[int | None, list[int]]] = [(b, []) for b in self.buckets]
            overflow: list[int] = []
            for idx in sorted_idx:
                ln = self.lengths[idx]
                placed = False
                for bi, b_bound in enumerate(self.buckets):
                    if ln <= b_bound:
                        groups[bi][1].append(idx)
                        placed = True
                        break
                if not placed:
                    overflow.append(idx)
            if overflow:
                groups.append((None, overflow))
            for b_bound, grp in groups:
                if not grp:
                    continue
                for start in range(0, len(grp), self.batch_size):
                    b_idx = grp[start : start + self.batch_size]
                    batches.append(b_idx)
                    if self.fixed_pad_to_bucket and b_bound is not None:
                        batch_max_lengths.append(int(b_bound))
                    else:
                        batch_max_lengths.append(max(self.lengths[i] for i in b_idx))

        self.batches = batches
        self.batch_max_lengths = batch_max_lengths
        self.order = [idx for b in self.batches for idx in b]
        inv = [0] * self.n
        for sorted_pos, orig_idx in enumerate(self.order):
            inv[orig_idx] = sorted_pos
        self.inverse_order = inv

    def __len__(self) -> int:
        return len(self.batches)

    def scatter(self, batch_outputs: Sequence[Sequence[T]]) -> list[T]:
        """Scatter per-batch output sequences back into the exact original input order."""
        if self.n == 0:
            return []
        if len(batch_outputs) != len(self.batches):
            raise ValueError(f"expected {len(self.batches)} batch outputs, got {len(batch_outputs)}")
        out: list[Any] = [None] * self.n
        for b_idx, b_vals in zip(self.batches, batch_outputs):
            if len(b_vals) != len(b_idx):
                raise ValueError(f"batch output length {len(b_vals)} != batch index length {len(b_idx)}")
            for orig_i, val in zip(b_idx, b_vals):
                out[orig_i] = val
        return out

    def scatter_array(self, batch_arrays: Sequence[np.ndarray]) -> np.ndarray:
        """Concatenate per-batch numpy arrays and inverse-permute into exact original input order."""
        if self.n == 0:
            return np.empty((0,), dtype=np.float32)
        cat = np.concatenate(list(batch_arrays), axis=0)
        if cat.shape[0] != self.n:
            raise ValueError(f"concatenated rows {cat.shape[0]} != planned n {self.n}")
        return cat[np.asarray(self.inverse_order, dtype=np.int64)]

    def scatter_tensor(self, batch_tensors: Sequence[torch.Tensor]) -> torch.Tensor:
        """Zero-sync on-device concatenation and inverse-permutation into exact original input order."""
        if self.n == 0:
            return torch.empty((0,), dtype=torch.float32)
        cat = torch.cat(list(batch_tensors), dim=0)
        if cat.shape[0] != self.n:
            raise ValueError(f"concatenated rows {cat.shape[0]} != planned n {self.n}")
        inv_t = torch.as_tensor(self.inverse_order, dtype=torch.long, device=cat.device)
        return cat.index_select(0, inv_t)

    def padding_stats(self) -> dict[str, Any]:
        """Compute exact padding FLOP reduction (`sum(B * max_N^2)`) vs unsorted batches of `batch_size`."""
        if self.n == 0:
            return {
                "n_items": 0,
                "n_batches": 0,
                "linear_pad_before": 0,
                "linear_pad_after": 0,
                "quad_work_before": 0,
                "quad_work_after": 0,
                "quad_reduction_ratio": 1.0,
                "quad_savings_pct": 0.0,
            }
        lin_before = 0
        quad_before = 0
        for start in range(0, self.n, self.batch_size):
            sl = self.lengths[start : start + self.batch_size]
            b = len(sl)
            mx = max(sl)
            lin_before += b * mx
            quad_before += b * mx * mx

        lin_after = 0
        quad_after = 0
        for b_idx, mx in zip(self.batches, self.batch_max_lengths):
            b = len(b_idx)
            lin_after += b * mx
            quad_after += b * mx * mx

        ratio = float(quad_before) / max(float(quad_after), 1.0)
        savings_pct = (1.0 - float(quad_after) / max(float(quad_before), 1.0)) * 100.0
        return {
            "n_items": self.n,
            "n_batches": len(self.batches),
            "linear_pad_before": int(lin_before),
            "linear_pad_after": int(lin_after),
            "quad_work_before": int(quad_before),
            "quad_work_after": int(quad_after),
            "quad_reduction_ratio": round(ratio, 4),
            "quad_savings_pct": round(savings_pct, 2),
        }


def iter_length_buckets(
    items: Sequence[T],
    lengths: Sequence[int],
    batch_size: int,
    *,
    buckets: Sequence[int] | None = None,
    tie_breakers: Sequence[Any] | None = None,
    fixed_pad_to_bucket: bool = False,
) -> Iterator[tuple[list[int], list[T], int]]:
    """Yield `(orig_indices, batch_items, pad_len)` in deterministic length-bucketed order."""
    planner = LengthBucketPlanner(
        lengths,
        batch_size,
        buckets=buckets,
        tie_breakers=tie_breakers,
        fixed_pad_to_bucket=fixed_pad_to_bucket,
    )
    for b_idx, pad_len in zip(planner.batches, planner.batch_max_lengths):
        yield b_idx, [items[i] for i in b_idx], pad_len


# ============================================================================== 3. Fixed-bucket CUDA Graph runner


def _copy_tree_checked_(dst: Any, src: Any) -> None:
    """Copy nested tensors from `src` into `dst`, raising ValueError on any shape/dtype/key mismatch."""
    if isinstance(dst, torch.Tensor) and isinstance(src, torch.Tensor):
        if dst.shape != src.shape or dst.dtype != src.dtype:
            raise ValueError(f"CUDA Graph input mismatch: expected {tuple(dst.shape)}/{dst.dtype}, got {tuple(src.shape)}/{src.dtype}")
        dst.copy_(src)
        return
    if isinstance(dst, dict) and isinstance(src, dict):
        if set(dst.keys()) != set(src.keys()):
            raise ValueError(f"CUDA Graph dict key mismatch: {sorted(dst.keys())} vs {sorted(src.keys())}")
        for k in dst:
            _copy_tree_checked_(dst[k], src[k])
        return
    if isinstance(dst, (list, tuple)) and isinstance(src, (list, tuple)) and type(dst) is type(src):
        if len(dst) != len(src):
            raise ValueError(f"CUDA Graph sequence length mismatch: {len(dst)} vs {len(src)}")
        for d, s in zip(dst, src):
            _copy_tree_checked_(d, s)
        return
    if dst != src:
        raise ValueError(f"CUDA Graph scalar mismatch: {dst!r} vs {src!r}")


class BucketedCudaGraphRunner:
    """Static-shape CUDA Graph capture/replay manager with full nested signature validation & safe fallback.

    Guarantees (Finding #8):
      - Keys cached graphs by `(shape_key, full_nested_input_signature)` so varying nested tensor shapes
        (such as F7-AnaCross spectrum dimensions) never alias onto the wrong captured graph.
      - Verifies captured output against cloned eager reference (`max_tol == 0.0` in strict mode,
        or caller-specified `max_tol <= 1e-3` in fast GPU mode).
      - Catches any replay/copy exception, evicts the broken graph, marks the key rejected, and falls back
        to eager cleanly.
    """

    def __init__(
        self,
        fn: Callable[[Any], Any],
        device: str | torch.device = "cpu",
        *,
        enabled: bool | None = None,
        warmup_steps: int = 3,
        max_cached_shapes: int = 16,
        verify_parity: bool = True,
        max_tol: float = 0.0,
        reference_fn: Callable[[Any], Any] | None = None,
        _capture_backend: Callable[[Callable[[Any], Any], Any], tuple[Any, Any, Callable[[], None]]] | None = None,
    ) -> None:
        self.fn = fn
        self._reference_fn = reference_fn if reference_fn is not None else fn
        self.device = torch.device(device)
        self.enabled = cuda_graph_requested(enabled)
        self.warmup_steps = max(1, int(warmup_steps))
        self.max_cached_shapes = max(1, int(max_cached_shapes))
        self.verify_parity = bool(verify_parity)
        self.max_tol = 0.0 if bit_exact_enabled_by_env() else max(0.0, float(max_tol))
        self._capture_backend = _capture_backend

        # full_key -> (static_in, static_out, replay_fn, input_sig)
        self._graphs: dict[Any, tuple[Any, Any, Callable[[], None], Any]] = {}
        self._rejected_shapes: set[Any] = set()
        self.stats: dict[str, int] = {
            "hits": 0,
            "captures": 0,
            "fallbacks": 0,
            "parity_failures": 0,
            "replay_errors": 0,
        }

    def _can_use_graphs(self) -> bool:
        if not self.enabled:
            return False
        if self._capture_backend is not None:
            return True
        return self.device.type == "cuda" and torch.cuda.is_available()

    def _capture_cuda(self, sample_input: Any) -> tuple[Any, Any, Callable[[], None]]:
        static_in = _clone_tree(sample_input)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(self.warmup_steps):
                _ = self.fn(static_in)
        torch.cuda.current_stream(device=self.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.inference_mode():
            static_out = self.fn(static_in)
        return static_in, static_out, graph.replay

    def __call__(self, inputs: Any, *, shape_key: Any = None) -> Any:
        if not self._can_use_graphs():
            self.stats["fallbacks"] += 1
            return self._reference_fn(inputs)

        # Round-2 Findings #3, #4, #5: include active strictness/tolerance & execution state in cache key
        eff_tol = 0.0 if (bit_exact_enabled_by_env() or in_strict_bit_exact_context()) else self.max_tol
        exec_state = active_execution_state()
        input_sig = _nested_signature(inputs)
        full_key = (shape_key, input_sig, eff_tol, exec_state)
        if full_key in self._rejected_shapes:
            self.stats["fallbacks"] += 1
            return self._reference_fn(inputs)

        entry = self._graphs.get(full_key)
        if entry is not None:
            static_in, static_out, replay, cached_sig = entry
            if cached_sig != input_sig:
                self.stats["fallbacks"] += 1
                return self._reference_fn(inputs)
            try:
                _copy_tree_checked_(static_in, inputs)
                replay()
                self.stats["hits"] += 1
                return _clone_tree(static_out)
            except Exception:  # noqa: BLE001
                self._graphs.pop(full_key, None)
                self._rejected_shapes.add(full_key)
                self.stats["replay_errors"] += 1
                self.stats["fallbacks"] += 1
                return self._reference_fn(inputs)

        if len(self._graphs) >= self.max_cached_shapes:
            self.stats["fallbacks"] += 1
            return self._reference_fn(inputs)

        try:
            ref_in = _clone_tree(inputs)
            cap_in = _clone_tree(inputs)
            with torch.inference_mode():
                eager_ref = _clone_tree(self._reference_fn(ref_in))
            if self._capture_backend is not None:
                static_in, static_out, replay = self._capture_backend(self.fn, cap_in)
            else:
                static_in, static_out, replay = self._capture_cuda(cap_in)

            if self.verify_parity:
                _copy_tree_checked_(static_in, _clone_tree(inputs))
                replay()
                is_ok, _diff = _compare_outputs(static_out, eager_ref, max_tol=eff_tol)
                if not is_ok:
                    self._rejected_shapes.add(full_key)
                    self.stats["parity_failures"] += 1
                    self.stats["fallbacks"] += 1
                    return eager_ref

            self._graphs[full_key] = (static_in, static_out, replay, input_sig)
            self.stats["captures"] += 1
            return eager_ref
        except Exception:  # noqa: BLE001
            self._rejected_shapes.add(full_key)
            self.stats["fallbacks"] += 1
            return self._reference_fn(inputs)

    def clear(self) -> None:
        self._graphs.clear()
        self._rejected_shapes.clear()


# ============================================================================== 4. Verified torch.compile wrapper


class _VerifiedCompiledCallable:
    """Runtime-guarded wrapper around a compiled callable (Finding #5).

    Validates every new input specialization signature against eager under `max_tol` before trusting it,
    and catches any runtime exception on verified signatures to fall back cleanly to eager.
    """

    def __init__(
        self,
        compiled_fn: Callable[..., Any],
        eager_fn: Callable[..., Any],
        *,
        max_tol: float = 0.0,
        verified_signatures: set[Any] | None = None,
        reference_fn: Callable[..., Any] | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self._compiled_fn = compiled_fn
        self._eager_fn = eager_fn
        self._reference_fn = reference_fn if reference_fn is not None else eager_fn
        self._max_tol = max(0.0, float(max_tol))
        self._verified_sigs: set[Any] = set(verified_signatures or ())
        self._rejected_sigs: set[Any] = set()
        self._disabled = False
        self._log = log
        self.stats: dict[str, int] = {
            "compiled_calls": 0,
            "eager_fallbacks": 0,
            "specialization_checks": 0,
            "parity_rejections": 0,
            "runtime_errors": 0,
        }

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        # Round-2 Findings #3, #4: respect both env and thread-local explicit strict context + execution state
        eff_tol = 0.0 if (bit_exact_enabled_by_env() or in_strict_bit_exact_context()) else self._max_tol
        if self._disabled:
            self.stats["eager_fallbacks"] += 1
            return self._reference_fn(*args, **kwargs)

        exec_state = active_execution_state()
        # Round-3 Finding #3: compute alias-aware signature jointly across positional & keyword args
        sig = (_nested_signature((args, kwargs)), eff_tol, exec_state)
        if sig in self._rejected_sigs:
            self.stats["eager_fallbacks"] += 1
            return self._reference_fn(*args, **kwargs)

        if sig not in self._verified_sigs:
            self.stats["specialization_checks"] += 1
            try:
                ref_args, ref_kw = _clone_tree((args, kwargs))
                cand_args, cand_kw = _clone_tree((args, kwargs))
                with torch.inference_mode():
                    ref_out = _clone_tree(self._reference_fn(*ref_args, **ref_kw))
                    cand_out = self._compiled_fn(*cand_args, **cand_kw)
                is_ok, diff = _compare_outputs(cand_out, ref_out, max_tol=eff_tol)
            except Exception:  # noqa: BLE001
                self._rejected_sigs.add(sig)
                self.stats["runtime_errors"] += 1
                self.stats["eager_fallbacks"] += 1
                return self._reference_fn(*args, **kwargs)

            if not is_ok:
                self._rejected_sigs.add(sig)
                self.stats["parity_rejections"] += 1
                self.stats["eager_fallbacks"] += 1
                if self._log is not None:
                    self._log(
                        f"  gpu_accel: compiled specialization rejected (max_abs_diff={diff:.3e} > tol={eff_tol:.3e}); using reference"
                    )
                return ref_out

            self._verified_sigs.add(sig)
            self.stats["compiled_calls"] += 1
            return cand_out

        # Round-2 Finding #7: pass independent input snapshot to compiled callable so a mutating-then-raising
        # compiled path never corrupts caller inputs before fallback!
        safe_args, safe_kw = _clone_tree((args, kwargs))
        try:
            out = self._compiled_fn(*safe_args, **safe_kw)
            self.stats["compiled_calls"] += 1
            return out
        except Exception:  # noqa: BLE001
            self._rejected_sigs.add(sig)
            self._verified_sigs.discard(sig)
            self.stats["runtime_errors"] += 1
            self.stats["eager_fallbacks"] += 1
            return self._reference_fn(*args, **kwargs)


def maybe_compile_bit_exact(
    fn_or_module: Callable[..., Any],
    sample_args: tuple[Any, ...] | None = None,
    sample_kwargs: Mapping[str, Any] | None = None,
    *,
    compile_model: bool | None = None,
    bit_exact: bool | None = None,
    max_tol: float | None = None,
    mode: str = "default",
    fullgraph: bool = False,
    dynamic: bool = True,
    compiler: Callable[[Callable[..., Any]], Callable[..., Any]] | None = None,
    reference_fn: Callable[..., Any] | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[Callable[..., Any], dict[str, Any]]:
    """Opt-in `torch.compile` wrapper gated by a mandatory parity check (`0.0` in strict mode, `<= 1e-3` in fast mode).

    - Disabled unless `compile_model=True` or env `MASS_SPEC_TORCH_COMPILE=1`.
    - `MASS_SPEC_BIT_EXACT=1` is strictly authoritative (forces `max_tol=0.0`, overriding `bit_exact=False`
      and `MASS_SPEC_ALLOW_NON_BITEXACT_COMPILE=1`, Finding #9).
    - Wraps verified compiled callables in `_VerifiedCompiledCallable` so every new input specialization
      and runtime exception is guarded (Finding #5).
    """
    ref_fn = reference_fn if reference_fn is not None else fn_or_module
    want_compile = compile_requested(compile_model)
    if not want_compile:
        fallback_disabled = ref_fn if is_bit_exact(bit_exact) else fn_or_module
        return fallback_disabled, {"compiled": False, "reason": "disabled", "max_abs_diff": 0.0}

    # Precedence (Round-1 #9, Round-3 #4): BOTH MASS_SPEC_BIT_EXACT=1 AND active thread-local strict context
    # are strictly authoritative BEFORE any unverified_allowed escape hatch!
    strict_authoritative = bit_exact_enabled_by_env() or in_strict_bit_exact_context()
    if strict_authoritative:
        strict = True
        eff_tol = 0.0
    elif bit_exact is not None:
        strict = bool(bit_exact)
        eff_tol = 0.0 if strict else (FAST_GPU_MAX_ABS_TOL if max_tol is None else max(0.0, float(max_tol)))
    else:
        strict = not _env_truthy(ENV_ALLOW_NON_BITEXACT_COMPILE)
        eff_tol = 0.0 if strict else (FAST_GPU_MAX_ABS_TOL if max_tol is None else max(0.0, float(max_tol)))

    if sample_args is None and sample_kwargs is None:
        if strict or eff_tol <= FAST_GPU_MAX_ABS_TOL:
            if log is not None:
                log("  gpu_accel: torch.compile skipped (verification gate requires calibration sample)")
            return ref_fn, {"compiled": False, "reason": "missing_calibration_sample", "max_abs_diff": 0.0}

    try:
        if compiler is not None:
            compiled = compiler(fn_or_module)
        else:
            compiled = torch.compile(fn_or_module, mode=mode, fullgraph=bool(fullgraph), dynamic=bool(dynamic))
    except Exception as exc:  # noqa: BLE001
        if log is not None:
            log(f"  gpu_accel: torch.compile failed ({type(exc).__name__}: {exc}); falling back to reference")
        return ref_fn, {"compiled": False, "reason": f"compile_error:{type(exc).__name__}", "max_abs_diff": 0.0}

    # Explicit opt-out of all verification only when NOT strict_authoritative and max_tol == inf
    if (not strict_authoritative) and (not strict) and max_tol is not None and math.isinf(float(max_tol)):
        return compiled, {"compiled": True, "bit_exact": False, "reason": "unverified_allowed", "max_abs_diff": None}

    is_ok, diff = verify_callable_parity(
        compiled,
        ref_fn,
        sample_args=sample_args or (),
        sample_kwargs=sample_kwargs or {},
        max_tol=eff_tol,
    )
    if not is_ok:
        if log is not None:
            log(
                f"  gpu_accel: torch.compile rejected by parity gate (max_abs_diff={diff:.3e} > tol={eff_tol:.3e}); using reference"
            )
        reason = "non_bit_exact" if eff_tol == 0.0 else "exceeds_tolerance"
        return ref_fn, {"compiled": False, "reason": reason, "max_abs_diff": float(diff), "max_tol": eff_tol}

    init_sig = (
        _nested_signature((sample_args or (), dict(sample_kwargs or {}))),
        eff_tol,
        active_execution_state(),
    )
    guarded = _VerifiedCompiledCallable(
        compiled,
        fn_or_module,
        max_tol=eff_tol,
        verified_signatures={init_sig},
        reference_fn=ref_fn,
        log=log,
    )
    return guarded, {
        "compiled": True,
        "bit_exact": bool(diff == 0.0),
        "reason": "verified_bit_exact" if eff_tol == 0.0 else "verified_within_tol",
        "max_abs_diff": float(diff),
        "max_tol": eff_tol,
    }


# ============================================================================== 5. Pinned async H2D prefetch


def pin_tensors(obj: Any, _memo: dict[int, Any] | None = None) -> Any:
    """Recursively pin CPU tensors inside dicts/lists/tuples when CUDA is available (preserves shared identity)."""
    if not torch.cuda.is_available():
        return obj
    if _memo is None:
        _memo = {}
    oid = id(obj)
    if oid in _memo:
        return _memo[oid]
    if isinstance(obj, torch.Tensor):
        res = obj.pin_memory() if (obj.device.type == "cpu" and not obj.is_pinned()) else obj
        _memo[oid] = res
        return res
    if isinstance(obj, dict):
        res = {k: pin_tensors(v, _memo) for k, v in obj.items()}
        _memo[oid] = res
        return res
    if isinstance(obj, list):
        res = [pin_tensors(v, _memo) for v in obj]
        _memo[oid] = res
        return res
    if isinstance(obj, tuple):
        res = tuple(pin_tensors(v, _memo) for v in obj)
        _memo[oid] = res
        return res
    return obj


def to_device_async(
    obj: Any,
    device: str | torch.device,
    *,
    pin_if_cuda: bool = False,
    _memo: dict[int, Any] | None = None,
) -> Any:
    """Recursively move tensors to `device` using `non_blocking=True` on CUDA (preserves shared identity)."""
    dev = torch.device(device)
    is_cuda = dev.type == "cuda" and torch.cuda.is_available()
    if _memo is None:
        _memo = {}
    oid = id(obj)
    if oid in _memo:
        return _memo[oid]
    if isinstance(obj, torch.Tensor):
        t = obj
        if is_cuda and pin_if_cuda and t.device.type == "cpu" and not t.is_pinned():
            t = t.pin_memory()
        res = t.to(dev, non_blocking=is_cuda)
        _memo[oid] = res
        return res
    if isinstance(obj, dict):
        res = {k: to_device_async(v, dev, pin_if_cuda=pin_if_cuda, _memo=_memo) for k, v in obj.items()}
        _memo[oid] = res
        return res
    if isinstance(obj, list):
        res = [to_device_async(v, dev, pin_if_cuda=pin_if_cuda, _memo=_memo) for v in obj]
        _memo[oid] = res
        return res
    if isinstance(obj, tuple):
        res = tuple(to_device_async(v, dev, pin_if_cuda=pin_if_cuda, _memo=_memo) for v in obj)
        _memo[oid] = res
        return res
    return obj


class PinnedPrefetchLoader:
    """Overlaps CPU batch collation + pinned-memory staging with GPU forward passes (`0.0` bit diff).

    Yields `(batch_index, device_batch)` in exact input batch order. Uses cancellation-aware timed
    enqueues for items, errors, AND the terminal sentinel so early consumer exit never leaks a worker thread
    (Finding #11).
    """

    def __init__(
        self,
        batches: Sequence[Any],
        collate_fn: Callable[[Any], Any],
        device: str | torch.device,
        *,
        prefetch: int = 2,
        pin_memory: bool = True,
        force_threaded: bool = False,
    ) -> None:
        self.batches = list(batches)
        self.collate_fn = collate_fn
        self.device = torch.device(device)
        self.prefetch = max(0, int(prefetch))
        self.pin_memory = bool(pin_memory)
        self.force_threaded = bool(force_threaded)
        self._last_thread: threading.Thread | None = None

    def __len__(self) -> int:
        return len(self.batches)

    def __iter__(self) -> Iterator[tuple[int, Any]]:
        if not self.batches:
            return
        is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        use_thread = (self.prefetch > 0 and len(self.batches) > 1) and (is_cuda or self.force_threaded)

        if not use_thread:
            for idx, b in enumerate(self.batches):
                cpu_b = self.collate_fn(b)
                if is_cuda and self.pin_memory:
                    cpu_b = pin_tensors(cpu_b)
                yield idx, to_device_async(cpu_b, self.device)
            return

        q: queue.Queue[tuple[str, int, Any]] = queue.Queue(maxsize=self.prefetch)
        stop_ev = threading.Event()

        def _put_cancellable(item: tuple[str, int, Any]) -> bool:
            while not stop_ev.is_set():
                try:
                    q.put(item, timeout=0.05)
                    return True
                except queue.Full:
                    continue
            return False

        def _producer() -> None:
            try:
                for idx, b in enumerate(self.batches):
                    if stop_ev.is_set():
                        return
                    cpu_b = self.collate_fn(b)
                    if is_cuda and self.pin_memory:
                        cpu_b = pin_tensors(cpu_b)
                    if not _put_cancellable(("item", idx, cpu_b)):
                        return
                _put_cancellable(("done", -1, None))
            except BaseException as exc:  # noqa: BLE001
                _put_cancellable(("err", -1, exc))

        th = threading.Thread(target=_producer, daemon=True)
        self._last_thread = th
        th.start()
        try:
            while True:
                kind, idx, payload = q.get()
                if kind == "done":
                    break
                if kind == "err":
                    raise payload
                yield idx, to_device_async(payload, self.device)
        finally:
            stop_ev.set()
            # Drain any queued items so producer cannot block on a full queue while checking stop_ev
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            th.join(timeout=2.0)


# ============================================================================== 6. Zero-sync on-device accumulator


class DeviceTensorAccumulator:
    """Accumulate output tensors on device without per-batch `.cpu()` syncs; transfer once at end."""

    def __init__(self) -> None:
        self._parts: list[torch.Tensor] = []

    def append(self, tensor: torch.Tensor) -> None:
        self._parts.append(tensor.detach())

    def __len__(self) -> int:
        return len(self._parts)

    def finalize(self, *, dim: int = 0, to_cpu: bool = True, dtype: torch.dtype | None = None) -> torch.Tensor:
        if not self._parts:
            return torch.empty((0,), dtype=dtype or torch.float32)
        cat = self._parts[0] if len(self._parts) == 1 else torch.cat(self._parts, dim=dim)
        if dtype is not None and cat.dtype != dtype:
            cat = cat.to(dtype)
        return cat.cpu() if to_cpu else cat
