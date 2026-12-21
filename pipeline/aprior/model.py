"""Offline-safe pure-NumPy (+ optional Numba) JSON-backed GBDT model for APRIOR.

Design guarantees:
  - ZERO `pickle`, ZERO `xgboost`/`lightgbm`/`sklearn`/`torch` imports needed at runtime!
  - Works 100% offline in Kaggle Python 3.13 CPU/GPU images using only stdlib (`json`, `gzip`) + `numpy`
    (with optional `@numba.njit` fast path when `numba` is installed, verified to match pure-NumPy to < 1e-6).
  - Supports exact conversion from trained `xgboost.Booster` objects (`from_xgboost_boosters`), matching
    `xgboost.Booster.predict(output_margin=True)` to < 1e-5!
  - Per-class temperature + bias Platt calibration so `log P(adduct_class | structure)` is well calibrated.
"""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from pipeline.aprior import ADDUCT_CLASSES, FORMAT_VERSION
from pipeline.aprior.features import FEATURE_NAMES

try:
    import numba as _numba  # type: ignore

    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _numba = None
    _HAS_NUMBA = False


if _HAS_NUMBA:
    @_numba.njit(cache=False)
    def _eval_forest_numba(
        x: np.ndarray,
        tree_offsets: np.ndarray,
        feat: np.ndarray,
        thresh: np.ndarray,
        yes: np.ndarray,
        no: np.ndarray,
        missing: np.ndarray,
        leaf: np.ndarray,
        base_margin: float,
    ) -> np.ndarray:
        n_rows = x.shape[0]
        n_trees = tree_offsets.shape[0]
        out = np.full(n_rows, base_margin, dtype=np.float64)
        for i in range(n_rows):
            acc = base_margin
            for t in range(n_trees):
                off = tree_offsets[t]
                node = off
                while True:
                    f = feat[node]
                    if f < 0:
                        acc += leaf[node]
                        break
                    val = x[i, f]
                    if np.isnan(val):
                        node = off + missing[node]
                    elif val < thresh[node]:
                        node = off + yes[node]
                    else:
                        node = off + no[node]
            out[i] = acc
        return out


def _eval_forest_numpy(
    x: np.ndarray,
    tree_offsets: np.ndarray,
    feat: np.ndarray,
    thresh: np.ndarray,
    yes: np.ndarray,
    no: np.ndarray,
    missing: np.ndarray,
    leaf: np.ndarray,
    base_margin: float,
) -> np.ndarray:
    """Pure-NumPy vectorized fallback evaluator (matches Numba & XGBoost to < 1e-6)."""
    n_rows = x.shape[0]
    out = np.full(n_rows, float(base_margin), dtype=np.float64)
    if n_rows == 0 or len(tree_offsets) == 0:
        return out
    row_idx = np.arange(n_rows, dtype=np.int64)
    for off in tree_offsets.tolist():
        nodes = np.full(n_rows, off, dtype=np.int32)
        while True:
            f = feat[nodes]
            active = f >= 0
            if not active.any():
                break
            a_rows = row_idx[active]
            a_nodes = nodes[active]
            a_feat = f[active]
            vals = x[a_rows, a_feat]
            is_nan = np.isnan(vals)
            go_yes = vals < thresh[a_nodes]
            nxt = np.where(is_nan, missing[a_nodes], np.where(go_yes, yes[a_nodes], no[a_nodes]))
            nodes[active] = off + nxt
        out += leaf[nodes]
    return out


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@dataclass
class CompiledHead:
    """Contiguous flat-array representation of one binary GBDT head for fast NumPy/Numba scoring."""

    adduct_class: str
    base_margin: float
    temperature: float
    bias: float
    tree_offsets: np.ndarray  # (n_trees,) int32
    feat: np.ndarray          # (n_nodes,) int32, -1 for leaf
    thresh: np.ndarray        # (n_nodes,) float32
    yes: np.ndarray           # (n_nodes,) int32 (tree-local child index)
    no: np.ndarray            # (n_nodes,) int32 (tree-local child index)
    missing: np.ndarray       # (n_nodes,) int32 (tree-local child index)
    leaf: np.ndarray          # (n_nodes,) float32
    n_trees: int

    def predict_raw_margin(self, x: np.ndarray, *, use_numba: bool = True) -> np.ndarray:
        x32 = np.ascontiguousarray(x, dtype=np.float32)
        if use_numba and _HAS_NUMBA:
            return _eval_forest_numba(
                x32,
                self.tree_offsets,
                self.feat,
                self.thresh,
                self.yes,
                self.no,
                self.missing,
                self.leaf,
                float(self.base_margin),
            )
        return _eval_forest_numpy(
            x32,
            self.tree_offsets,
            self.feat,
            self.thresh,
            self.yes,
            self.no,
            self.missing,
            self.leaf,
            float(self.base_margin),
        )

    def predict_proba(self, x: np.ndarray, *, use_numba: bool = True, eps: float = 1e-6) -> np.ndarray:
        margin = self.predict_raw_margin(x, use_numba=use_numba)
        cal = margin / float(self.temperature) + float(self.bias)
        cal = np.clip(cal, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-cal))
        return np.clip(p, eps, 1.0 - eps)

    def predict_log_proba(self, x: np.ndarray, *, use_numba: bool = True, eps: float = 1e-6) -> np.ndarray:
        return np.log(self.predict_proba(x, use_numba=use_numba, eps=eps))


def _compile_head(adduct_class: str, raw_head: Mapping[str, Any], n_features: int) -> CompiledHead:
    base_margin = float(raw_head.get("base_margin", 0.0))
    temperature = float(raw_head.get("temperature", 1.0))
    bias = float(raw_head.get("bias", 0.0))
    if not (math.isfinite(base_margin) and math.isfinite(temperature) and temperature > 0.0 and math.isfinite(bias)):
        raise ValueError(f"APRIOR head {adduct_class!r} has invalid calibration/base_margin")

    trees = raw_head.get("trees") or []
    offsets: list[int] = []
    feats: list[int] = []
    threshs: list[float] = []
    yess: list[int] = []
    nos: list[int] = []
    missings: list[int] = []
    leaves: list[float] = []

    cur = 0
    for ti, tr in enumerate(trees):
        f_arr = tr["feat"]
        t_arr = tr["thresh"]
        y_arr = tr["yes"]
        n_arr = tr["no"]
        m_arr = tr["missing"]
        l_arr = tr["leaf"]
        sz = len(f_arr)
        if not (len(t_arr) == len(y_arr) == len(n_arr) == len(m_arr) == len(l_arr) == sz) or sz == 0:
            raise ValueError(f"APRIOR head {adduct_class!r} tree {ti}: inconsistent/empty node arrays")
        offsets.append(cur)
        for j in range(sz):
            fj = int(f_arr[j])
            if fj >= n_features or fj < -1:
                raise ValueError(f"APRIOR head {adduct_class!r} tree {ti} node {j}: invalid feature index {fj}")
            if fj >= 0:
                yj, nj, mj = int(y_arr[j]), int(n_arr[j]), int(m_arr[j])
                if not (0 <= yj < sz and 0 <= nj < sz and 0 <= mj < sz):
                    raise ValueError(f"APRIOR head {adduct_class!r} tree {ti} node {j}: child index out of range [0, {sz})")
            feats.append(fj)
            threshs.append(float(t_arr[j]))
            yess.append(int(y_arr[j]))
            nos.append(int(n_arr[j]))
            missings.append(int(m_arr[j]))
            leaves.append(float(l_arr[j]))
        cur += sz

    return CompiledHead(
        adduct_class=str(adduct_class),
        base_margin=base_margin,
        temperature=temperature,
        bias=bias,
        tree_offsets=np.asarray(offsets, dtype=np.int32),
        feat=np.asarray(feats, dtype=np.int32),
        thresh=np.asarray(threshs, dtype=np.float32),
        yes=np.asarray(yess, dtype=np.int32),
        no=np.asarray(nos, dtype=np.int32),
        missing=np.asarray(missings, dtype=np.int32),
        leaf=np.asarray(leaves, dtype=np.float32),
        n_trees=len(trees),
    )


class ApriorGBDTModel:
    """Multi-head pure-NumPy/JSON GBDT model predicting `log P(adduct_class | structure)`."""

    def __init__(self, payload: Mapping[str, Any], *, source_path: str | None = None, sha256_hex: str | None = None):
        ver = str(payload.get("format_version", ""))
        if ver != FORMAT_VERSION:
            raise ValueError(f"unsupported APRIOR format_version {ver!r} (expected {FORMAT_VERSION!r})")
        feat_names = [str(f) for f in (payload.get("feature_names") or [])]
        if tuple(feat_names) != FEATURE_NAMES:
            raise ValueError(
                f"APRIOR feature_names mismatch: model has {len(feat_names)} features, "
                f"runtime expects {len(FEATURE_NAMES)}"
            )
        raw_heads = payload.get("heads")
        if not isinstance(raw_heads, Mapping) or not raw_heads:
            raise ValueError("APRIOR payload missing 'heads' dict")
        adduct_classes = [str(c) for c in (payload.get("adduct_classes") or list(raw_heads.keys()))]
        unknown_c = [c for c in adduct_classes if c not in ADDUCT_CLASSES]
        if unknown_c:
            raise ValueError(f"APRIOR unknown adduct_class(es): {unknown_c}; allowed: {ADDUCT_CLASSES}")

        self.format_version = ver
        self.feature_names = tuple(feat_names)
        self.adduct_classes = tuple(adduct_classes)
        self.provenance = dict(payload.get("provenance") or {})
        self.source_path = source_path
        self.sha256 = sha256_hex
        self._payload = payload
        self.heads: dict[str, CompiledHead] = {
            c: _compile_head(c, raw_heads[c], len(self.feature_names))
            for c in self.adduct_classes
        }

    def predict_log_proba_class(self, x: np.ndarray, adduct_class: str, *, use_numba: bool = True) -> np.ndarray:
        if x.ndim != 2 or x.shape[1] != len(self.feature_names):
            raise ValueError(f"expected X shape (n, {len(self.feature_names)}), got {x.shape}")
        if adduct_class not in self.heads:
            raise KeyError(f"APRIOR model has no head for adduct_class={adduct_class!r}")
        return self.heads[adduct_class].predict_log_proba(x, use_numba=use_numba)

    def predict_proba_all(self, x: np.ndarray, *, use_numba: bool = True) -> dict[str, np.ndarray]:
        if x.ndim != 2 or x.shape[1] != len(self.feature_names):
            raise ValueError(f"expected X shape (n, {len(self.feature_names)}), got {x.shape}")
        return {c: h.predict_proba(x, use_numba=use_numba) for c, h in self.heads.items()}

    def predict_log_proba_all(self, x: np.ndarray, *, use_numba: bool = True) -> dict[str, np.ndarray]:
        if x.ndim != 2 or x.shape[1] != len(self.feature_names):
            raise ValueError(f"expected X shape (n, {len(self.feature_names)}), got {x.shape}")
        return {c: h.predict_log_proba(x, use_numba=use_numba) for c, h in self.heads.items()}

    def save(self, path: str | Path) -> str:
        """Atomically save pure JSON (or gzip-compressed `.json.gz`); return file SHA-256."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self._payload, separators=(",", ":"))
        tmp = p.with_name(f".{p.name}.tmp")
        if p.suffix == ".gz":
            with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as f:
                f.write(text)
        else:
            tmp.write_text(text, encoding="utf-8")
        tmp.replace(p)
        self.source_path = str(p.resolve())
        self.sha256 = file_sha256(p)
        return self.sha256

    @classmethod
    def load(cls, path: str | Path, *, expected_sha256: str | None = None) -> "ApriorGBDTModel":
        """Load pure JSON / `.json.gz` APRIOR model with optional SHA-256 verification (ZERO pickle!)."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"{p}: APRIOR model file does not exist")
        digest = file_sha256(p)
        if expected_sha256 is not None and digest != str(expected_sha256):
            raise RuntimeError(f"{p}: APRIOR SHA-256 mismatch ({digest[:12]}... != expected {str(expected_sha256)[:12]}...)")
        if p.suffix == ".gz":
            with gzip.open(p, "rt", encoding="utf-8") as f:
                payload = json.load(f)
        else:
            payload = json.loads(p.read_text(encoding="utf-8"))
        return cls(payload, source_path=str(p.resolve()), sha256_hex=digest)


# ---------------------------------------------------------------------------------------------------
# XGBoost -> Pure-NumPy JSON exporter (used during training only; runtime NEVER imports xgboost!)
# ---------------------------------------------------------------------------------------------------

def _parse_xgb_raw_tree(tr: Mapping[str, Any]) -> dict[str, list]:
    """Convert one lossless XGBoost `save_raw(raw_format='json')` tree into flat node arrays (0-ULP float32 parity)."""
    left = tr["left_children"]
    right = tr["right_children"]
    s_idx = tr["split_indices"]
    s_cond = tr["split_conditions"]
    def_left = tr["default_left"]
    sz = len(left)
    feat: list[int] = []
    thresh: list[float] = []
    yes: list[int] = []
    no: list[int] = []
    missing: list[int] = []
    leaf: list[float] = []
    for j in range(sz):
        lc = int(left[j])
        rc = int(right[j])
        if lc < 0 or rc < 0:
            feat.append(-1)
            thresh.append(0.0)
            yes.append(0)
            no.append(0)
            missing.append(0)
            leaf.append(float(s_cond[j]))
        else:
            feat.append(int(s_idx[j]))
            thresh.append(float(s_cond[j]))
            yes.append(lc)
            no.append(rc)
            missing.append(lc if int(def_left[j]) else rc)
            leaf.append(0.0)
    return {
        "feat": feat,
        "thresh": thresh,
        "yes": yes,
        "no": no,
        "missing": missing,
        "leaf": leaf,
    }


def _extract_xgb_base_margin_from_raw(raw_model: Mapping[str, Any]) -> float:
    """Extract exact raw logit base_margin from lossless XGBoost JSON model."""
    raw_bs = raw_model["learner"]["learner_model_param"]["base_score"]
    if isinstance(raw_bs, str):
        raw_bs = raw_bs.strip()
        if raw_bs.startswith("[") and raw_bs.endswith("]"):
            vals = [float(x) for x in raw_bs[1:-1].split(",") if x.strip()]
            p0 = vals[0]
        else:
            p0 = float(raw_bs)
    elif isinstance(raw_bs, list):
        p0 = float(raw_bs[0])
    else:
        p0 = float(raw_bs)
    p0 = min(max(p0, 1e-7), 1.0 - 1e-7)
    return float(math.log(p0 / (1.0 - p0)))


def from_xgboost_boosters(
    boosters: Mapping[str, Any],
    *,
    calibrations: Mapping[str, tuple[float, float]] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> ApriorGBDTModel:
    """Convert trained `{adduct_class: xgboost.Booster}` dict into a pure-NumPy JSON `ApriorGBDTModel`."""
    heads: dict[str, Any] = {}
    classes: list[str] = []
    for c in ADDUCT_CLASSES:
        if c not in boosters:
            continue
        classes.append(c)
        b = boosters[c]
        raw_model = json.loads(bytes(b.save_raw(raw_format="json")))
        raw_trees = raw_model["learner"]["gradient_booster"]["model"]["trees"]
        trees = [_parse_xgb_raw_tree(tr) for tr in raw_trees]
        temp, bias = calibrations.get(c, (1.0, 0.0)) if calibrations else (1.0, 0.0)
        heads[c] = {
            "base_margin": _extract_xgb_base_margin_from_raw(raw_model),
            "temperature": round(float(temp), 6),
            "bias": round(float(bias), 6),
            "n_trees": len(trees),
            "trees": trees,
        }
    payload = {
        "format_version": FORMAT_VERSION,
        "adduct_classes": classes,
        "feature_names": list(FEATURE_NAMES),
        "heads": heads,
        "provenance": dict(provenance or {}),
    }
    return ApriorGBDTModel(payload)
