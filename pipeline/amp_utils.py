"""Hardware-aware CUDA Automatic Mixed Precision (AMP) and bit-exact FP32 helpers for production inference.

Policy:
  - Env `MASS_SPEC_BIT_EXACT=1` (truthy) is STRICTLY AUTHORITATIVE: forces FP32 (`None`), disables autocast,
    and disables CUDA matmul/cuDNN TF32 via a thread-safe reference-counted guard regardless of `bit_exact=False`
    or `use_amp=True`.
  - Explicit `bit_exact=True` enforces the same strict FP32 + TF32-off guard.
  - Explicit `use_amp=False` or env `MASS_SPEC_DISABLE_FP16=1` (truthy) -> FP32 (`None`).
  - CUDA SM >= 8.0 (Ampere/Ada/Hopper) with `torch.cuda.is_bf16_supported()` -> `torch.bfloat16`.
  - CUDA SM >= 7.0 (Volta/Turing, e.g. Kaggle T4 SM 7.5) -> native Tensor-Core `torch.float16`.
  - Pre-Volta CUDA (SM < 7.0) or CPU -> FP32 (`None`).
"""
from __future__ import annotations

import contextlib
import os
import threading
from typing import Iterator

import torch

ENV_DISABLE_FP16 = "MASS_SPEC_DISABLE_FP16"
ENV_BIT_EXACT = "MASS_SPEC_BIT_EXACT"

_TRUTHY = ("1", "true", "yes", "on")

# Synchronized, reference-counted process-wide TF32 guard state (Finding #3).
_TF32_LOCK = threading.Lock()
_TF32_GUARD_DEPTH = 0
_TF32_SAVED: tuple[bool, bool] | None = None

# Thread-local strict bit-exact context depth (Round-2 Finding #4).
_STRICT_TLS = threading.local()


def in_strict_bit_exact_context() -> bool:
    """Return True when the current thread is inside an explicit `bit_exact=True` / `bit_exact_context` block."""
    return int(getattr(_STRICT_TLS, "depth", 0)) > 0


def _enter_strict_context() -> None:
    _STRICT_TLS.depth = int(getattr(_STRICT_TLS, "depth", 0)) + 1


def _exit_strict_context() -> None:
    cur = int(getattr(_STRICT_TLS, "depth", 0))
    _STRICT_TLS.depth = max(0, cur - 1)


def active_execution_state() -> tuple[object, ...]:
    """Return a hashable tuple describing the current thread's strictness, autocast, and TF32 execution state."""
    has_matmul, has_cudnn = _has_tf32_attrs()
    tf32_m = bool(torch.backends.cuda.matmul.allow_tf32) if has_matmul else False
    tf32_c = bool(torch.backends.cudnn.allow_tf32) if has_cudnn else False
    cuda_ac = bool(torch.is_autocast_enabled("cuda"))
    cuda_dt = str(torch.get_autocast_dtype("cuda")) if cuda_ac else "none"
    cpu_ac = bool(torch.is_autocast_enabled("cpu"))
    cpu_dt = str(torch.get_autocast_dtype("cpu")) if cpu_ac else "none"
    return (
        bit_exact_enabled_by_env(),
        in_strict_bit_exact_context(),
        cuda_ac,
        cuda_dt,
        cpu_ac,
        cpu_dt,
        tf32_m,
        tf32_c,
    )


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY


def amp_disabled_by_env() -> bool:
    """Return True when `MASS_SPEC_DISABLE_FP16` or `MASS_SPEC_BIT_EXACT` is set to a truthy value."""
    return _env_truthy(ENV_DISABLE_FP16) or _env_truthy(ENV_BIT_EXACT)


def bit_exact_enabled_by_env() -> bool:
    """Return True when `MASS_SPEC_BIT_EXACT` is set to a truthy value."""
    return _env_truthy(ENV_BIT_EXACT)


def is_bit_exact(bit_exact: bool | None = None) -> bool:
    """Resolve whether strict bit-exact FP32 mode is active.

    `MASS_SPEC_BIT_EXACT=1` and any active thread-local strict bit-exact context are strictly authoritative
    and cannot be weakened by `bit_exact=False` (Round-1 Finding #9, Round-2 Finding #4).
    """
    if bit_exact_enabled_by_env() or in_strict_bit_exact_context():
        return True
    if bit_exact is not None:
        return bool(bit_exact)
    return False


def _has_tf32_attrs() -> tuple[bool, bool]:
    has_matmul = hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul")
    has_cudnn = hasattr(torch.backends, "cudnn")
    return has_matmul, has_cudnn


def disable_tf32() -> None:
    """Disable CUDA matmul and cuDNN TF32 globally (safe no-op if CUDA backend attrs absent)."""
    has_matmul, has_cudnn = _has_tf32_attrs()
    if has_matmul:
        torch.backends.cuda.matmul.allow_tf32 = False
    if has_cudnn:
        torch.backends.cudnn.allow_tf32 = False


def enable_tf32_if_allowed(*, bit_exact: bool | None = None) -> bool:
    """Enable CUDA matmul/cuDNN TF32 for fast GPU mode ONLY when no strict bit-exact guard is active."""
    if is_bit_exact(bit_exact):
        return False
    with _TF32_LOCK:
        if _TF32_GUARD_DEPTH > 0:
            return False
        has_matmul, has_cudnn = _has_tf32_attrs()
        if has_matmul:
            torch.backends.cuda.matmul.allow_tf32 = True
        if has_cudnn:
            torch.backends.cudnn.allow_tf32 = True
        return True


def _acquire_no_tf32() -> None:
    global _TF32_GUARD_DEPTH, _TF32_SAVED
    with _TF32_LOCK:
        has_matmul, has_cudnn = _has_tf32_attrs()
        if _TF32_GUARD_DEPTH == 0:
            prev_m = bool(torch.backends.cuda.matmul.allow_tf32) if has_matmul else False
            prev_c = bool(torch.backends.cudnn.allow_tf32) if has_cudnn else False
            _TF32_SAVED = (prev_m, prev_c)
        _TF32_GUARD_DEPTH += 1
        if has_matmul:
            torch.backends.cuda.matmul.allow_tf32 = False
        if has_cudnn:
            torch.backends.cudnn.allow_tf32 = False


def _release_no_tf32() -> None:
    global _TF32_GUARD_DEPTH, _TF32_SAVED
    with _TF32_LOCK:
        if _TF32_GUARD_DEPTH <= 0:
            return
        _TF32_GUARD_DEPTH -= 1
        if _TF32_GUARD_DEPTH == 0 and _TF32_SAVED is not None:
            prev_m, prev_c = _TF32_SAVED
            _TF32_SAVED = None
            has_matmul, has_cudnn = _has_tf32_attrs()
            if has_matmul:
                torch.backends.cuda.matmul.allow_tf32 = prev_m
            if has_cudnn:
                torch.backends.cudnn.allow_tf32 = prev_c


@contextlib.contextmanager
def no_tf32_guard() -> Iterator[None]:
    """Thread-safe reference-counted context manager disabling CUDA matmul & cuDNN TF32.

    Restores prior TF32 settings only after the last active guard across all threads exits.
    """
    _acquire_no_tf32()
    try:
        yield
    finally:
        _release_no_tf32()


class _BitExactAutocast(torch.autocast):
    """`torch.autocast(enabled=False)` subclass that disables BOTH CPU and CUDA autocast,
    acquires the reference-counted TF32-off guard, and marks the thread-local strict context."""

    def __init__(self, device_type: str) -> None:
        super().__init__(device_type=device_type, enabled=False)
        self._other_type = "cpu" if device_type == "cuda" else "cuda"
        self._other_ac: torch.autocast | None = None
        self._acquired = False

    def __enter__(self) -> None:
        _acquire_no_tf32()
        _enter_strict_context()
        self._acquired = True
        try:
            self._other_ac = torch.autocast(device_type=self._other_type, enabled=False)
            self._other_ac.__enter__()
            return super().__enter__()
        except BaseException:
            if self._other_ac is not None:
                try:
                    self._other_ac.__exit__(None, None, None)
                finally:
                    self._other_ac = None
            self._acquired = False
            _exit_strict_context()
            _release_no_tf32()
            raise

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            return super().__exit__(exc_type, exc_val, exc_tb)
        finally:
            if self._other_ac is not None:
                try:
                    self._other_ac.__exit__(exc_type, exc_val, exc_tb)
                finally:
                    self._other_ac = None
            if self._acquired:
                self._acquired = False
                _exit_strict_context()
                _release_no_tf32()


def resolve_amp_dtype(
    device: str | torch.device,
    *,
    use_amp: bool = True,
    bit_exact: bool | None = None,
) -> torch.dtype | None:
    """Resolve optimal CUDA AMP dtype for `device`, or `None` for FP32.

    When `bit_exact=True` or `MASS_SPEC_BIT_EXACT=1`, always returns `None` (strict FP32).
    """
    if is_bit_exact(bit_exact) or not use_amp or amp_disabled_by_env():
        return None
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    if not torch.cuda.is_available():
        return None
    try:
        major, _minor = torch.cuda.get_device_capability(dev)
    except Exception:  # noqa: BLE001
        return None
    if major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if major >= 7:
        return torch.float16
    return None


def amp_context(
    device: str | torch.device,
    *,
    use_amp: bool = True,
    bit_exact: bool | None = None,
) -> torch.autocast:
    """Return a `torch.autocast` context manager for `device` using `resolve_amp_dtype`.

    When strict bit-exact mode is active (`bit_exact=True` or `MASS_SPEC_BIT_EXACT=1`),
    disables autocast AND acquires the thread-safe reference-counted TF32-off guard.
    """
    dev = torch.device(device)
    if is_bit_exact(bit_exact):
        return _BitExactAutocast(device_type=dev.type)
    dtype = resolve_amp_dtype(dev, use_amp=use_amp, bit_exact=False)
    if dtype is None:
        return torch.autocast(device_type=dev.type, enabled=False)
    return torch.autocast(device_type="cuda", dtype=dtype, enabled=True)


def precision_label(
    device: str | torch.device,
    *,
    use_amp: bool = True,
    cpu_threads: int | None = None,
    bit_exact: bool | None = None,
) -> str:
    """Human-readable precision summary for stage/scorer records."""
    dev = torch.device(device)
    exact = is_bit_exact(bit_exact)
    if dev.type != "cuda":
        if cpu_threads is not None:
            return f"float32 on CPU ({cpu_threads} threads)"
        return "float32 on CPU"
    dtype = resolve_amp_dtype(dev, use_amp=use_amp, bit_exact=exact)
    if dtype is None:
        if exact:
            return "float32 on CUDA (bit-exact, TF32 off, autocast off)"
        return "float32 on CUDA (TF32 off, autocast off)"
    name = "bfloat16" if dtype == torch.bfloat16 else "float16"
    return f"{name} autocast on CUDA (FP32 reductions)"
