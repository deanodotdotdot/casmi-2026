"""Offline production scoring of DreaMS-Ana v2 inside the isomer stage (default OFF).

`apply_mode_dreams_ana` is called by `pipeline/isomer_rank/fusion.py:finalize_and_write_mode`
after F7-AnaCross and before batch networking / final ordering, ONLY when `dreams_ana_config` is set,
`dreams_ana_weight > 0`, and `mode_reference is not None`.

Guarantees:
  - Strictly default OFF (`dreams_ana_weight == 0.0` -> never called, bit-exact 0.0 invariance).
  - Strictly zero imports from `pipeline.results.*` or `legacy-pipeline` (Kaggle offline safe).
  - Deterministic offline scaling via required index metadata (`component_stds`, `pos_pair_std`,
    `neg_pair_std`, `final_std`) -> zero batch-size dependence.
  - Exact hide masking (`hide_noref` / `hide_twins` -> masks both `ref_pos` and hidden keys/ik14)
    and cross-set exclusion of ALL shortlisted candidate keys & stereo-free `ik14`.
  - Exact P3 blind == 0.0 (zero-peak spectra abstain cleanly with exact 0.0).
  - Exact P3 stereo == 0.0 (all structural features & formulas strictly stereo-stripped).
  - Exact per-molecule variance lock (`stdR == 1.0`, `0%` prior shrinkage, prior & non-shortlisted untouched).
"""
from __future__ import annotations

import glob
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from clean.adducts import ADDUCTS, norm_adduct
from pipeline.dreams_ana.chemistry import StereoFreeChem, affinity_and_tiers, compute_stereo_free_chem
from pipeline.dreams_ana.models import (
    embed_dreams_spectra,
    embed_ms2ds_spectra,
    load_dreams_model,
    load_ms2ds_model,
)
from pipeline.orth_anacross.prod_scorer import STD_EPS

CACHE_KEY = "dreams_ana_v2"
VERSION = "dreams_ana_v2_prod/v2"
POOL_NAMES: tuple[str, ...] = ("real_pos", "pool_b_pos", "coc_pos", "real_neg", "pool_b_neg", "coc_neg")
COMPONENT_NAMES: tuple[str, ...] = ("real_pos", "coc_pos", "real_neg", "coc_neg")
DREAMS_ANA_ASSET_KEYS: tuple[str, ...] = ("index", "dreams_ckpt", "ms2ds_ckpt", "ms2ds_settings")
DEFAULT_SEARCH_ROOTS: tuple[Path, ...] = (Path("/tmp/dreams_ana"), Path("/kaggle/input"))


def _center_mol_within_formula(
    vals: np.ndarray,
    fks: np.ndarray,
    covered: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(vals)
    out = np.zeros(n, dtype=np.float64)
    ok = np.zeros(n, dtype=bool)
    if n < 2:
        return out, ok
    cov_m = np.ones(n, dtype=bool) if covered is None else np.asarray(covered, dtype=bool)
    for fk in np.unique(fks):
        sel = np.flatnonzero((fks == fk) & cov_m & np.isfinite(vals))
        if len(sel) < 2:
            continue
        v = vals[sel]
        out[sel] = v - float(v.mean())
        ok[sel] = True
    return out, ok


def _lse_weighted(mat: np.ndarray, weights: np.ndarray, tau: float) -> np.ndarray:
    if mat.shape[0] == 1:
        return mat[0].copy()
    w = weights / max(float(weights.sum()), 1e-12)
    if tau >= 1e5:
        return np.sum(w[:, None] * mat, axis=0)
    scaled = mat / float(tau)
    mx = np.max(scaled, axis=0, keepdims=True)
    lse = mx[0] + np.log(np.maximum(np.sum(w[:, None] * np.exp(np.clip(scaled - mx, -60.0, 0.0)), axis=0), 1e-300))
    return float(tau) * lse


def _agg_affinity(
    sim_mat: np.ndarray,
    spec_sims: np.ndarray,
    df_tiers: np.ndarray,
    *,
    kernel: str,
    tau: float,
    beta_df: tuple[float, float, float],
) -> np.ndarray:
    na, nb = sim_mat.shape
    boost = np.ones((na, nb), dtype=np.float64)
    if beta_df[0] > 0.0:
        boost[df_tiers == 0] += beta_df[0]
    if beta_df[1] > 0.0:
        boost[df_tiers == 1] += beta_df[1]
    if beta_df[2] > 0.0:
        boost[df_tiers == 2] += beta_df[2]

    if kernel == "soft":
        z = (spec_sims.astype(np.float64) - float(spec_sims.max())) / float(tau)
        w = np.exp(np.clip(z, -60.0, 0.0))[None, :] * boost
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        return np.sum(w * sim_mat, axis=1)
    if kernel == "maxp3":
        sp3 = (np.maximum(spec_sims.astype(np.float64), 0.0) ** 3)[None, :] * boost
        return np.max(sim_mat * sp3, axis=1)
    raise ValueError(f"Unknown DreaMS-Ana v2 kernel: {kernel!r}")


def _req_positive_scale(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or val is None:
        raise ValueError(f"ReferenceIndex meta missing required positive offline scale {name!r}")
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"ReferenceIndex meta invalid offline scale {name!r}: {val!r}") from exc
    if not math.isfinite(fv) or fv <= STD_EPS:
        raise ValueError(f"ReferenceIndex meta offline scale {name!r} must be finite and > {STD_EPS}, got {val!r}")
    return fv


def validate_index_scales(
    index: "ReferenceIndex",
    fallback_scales: Mapping[str, Any] | None = None,
) -> tuple[dict[str, float], float, float, float]:
    """Require deterministic offline scaling constants in `index.meta` (with optional `config.json` `offline_scales`
    fallback ONLY for keys absent from `index.meta`; fail closed on any missing or invalid value)."""
    meta = index.meta
    if fallback_scales is not None and not isinstance(fallback_scales, Mapping):
        raise ValueError(f"fallback_scales must be a mapping when provided, got {type(fallback_scales).__name__}")
    fb: Mapping[str, Any] = fallback_scales if fallback_scales is not None else {}

    if "component_stds" in meta:
        raw_comp_meta = meta["component_stds"]
        if not isinstance(raw_comp_meta, Mapping):
            raise ValueError("ReferenceIndex meta['component_stds'] must be a mapping")
    else:
        raw_comp_meta = {}
    if "component_stds" in fb:
        raw_comp_fb = fb["component_stds"]
        if not isinstance(raw_comp_fb, Mapping):
            raise ValueError("fallback offline_scales['component_stds'] must be a mapping")
    else:
        raw_comp_fb = {}
    raw_comp = {**raw_comp_fb, **raw_comp_meta}
    if not raw_comp:
        raise ValueError("ReferenceIndex meta missing required non-empty 'component_stds' offline scale mapping")

    required_comps: set[str] = set()
    if "real_pos" in index.pools or "pool_b_pos" in index.pools:
        required_comps.add("real_pos")
    if "coc_pos" in index.pools:
        required_comps.add("coc_pos")
    if "real_neg" in index.pools or "pool_b_neg" in index.pools:
        required_comps.add("real_neg")
    if "coc_neg" in index.pools:
        required_comps.add("coc_neg")

    comp_stds: dict[str, float] = {}
    for cname in COMPONENT_NAMES:
        if cname in raw_comp:
            comp_stds[cname] = _req_positive_scale(raw_comp[cname], f"component_stds[{cname!r}]")
        elif cname in required_comps:
            raise ValueError(f"ReferenceIndex meta['component_stds'] missing required offline scale for {cname!r}")

    if not comp_stds:
        raise ValueError("ReferenceIndex meta['component_stds'] has no recognized component scales")

    def _pick(key: str) -> Any:
        return meta[key] if key in meta else fb.get(key)

    pos_pair_std = _req_positive_scale(_pick("pos_pair_std"), "pos_pair_std")
    neg_pair_std = _req_positive_scale(_pick("neg_pair_std"), "neg_pair_std")
    final_std = _req_positive_scale(_pick("final_std"), "final_std")
    return comp_stds, pos_pair_std, neg_pair_std, final_std


def bundle_files(cfg_path: str | Path) -> list[Path]:
    """Return the config file and every asset file it names (`index`, `dreams_ckpt`, `ms2ds_ckpt`, `ms2ds_settings`),
    resolved and checked as regular NIST-free/CASMI-free files for Kaggle dataset bundling."""
    p = Path(cfg_path)
    if not p.is_file():
        raise FileNotFoundError(f"dreams_ana_config file not found: {p}")
    cfg_data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(cfg_data, Mapping):
        raise ValueError(f"dreams_ana_config {p} must be a JSON object")
    if not cfg_data.get("index"):
        raise ValueError(f"dreams_ana_config {p} missing required 'index' field")

    out: list[Path] = [p.resolve()]
    seen_resolved: set[Path] = {p.resolve()}
    seen_names: set[str] = {p.name}
    for key in DREAMS_ANA_ASSET_KEYS:
        val = cfg_data.get(key)
        if not val:
            continue
        asset = resolve_dreams_asset(val, p.parent, allow_dir=False)
        if asset is None or not asset.is_file():
            raise FileNotFoundError(f"dreams_ana_config {p}: asset {key}={val!r} is not a regular file")
        low = asset.name.lower()
        if "nist" in low or "casmi" in low:
            raise ValueError(f"dreams_ana_config {p}: refusing disallowed filename {asset.name!r}")
        res = asset.resolve()
        if res not in seen_resolved:
            if asset.name in seen_names:
                raise ValueError(f"dreams_ana_config {p}: duplicate destination filename {asset.name!r}")
            seen_resolved.add(res)
            seen_names.add(asset.name)
            out.append(res)
    return out


def resolve_dreams_asset(
    val: Any,
    cfg_dir: Path | None,
    *,
    allow_dir: bool = False,
    search_roots: Sequence[Path] | None = None,
) -> Path | None:
    """Resolve a path from `dreams_ana_config`: symbolic root, absolute, config dir, repo root, or /kaggle/input/**."""
    if not val:
        return None
    raw = str(val).strip()
    if not raw:
        return None

    def _ok(p: Path) -> bool:
        return p.exists() if allow_dir else p.is_file()

    from pipeline.paths import INPUTS, OUT, ROOT

    for prefix, base in (("$INPUTS/", INPUTS), ("$ROOT/", ROOT), ("$OUT/", OUT)):
        if raw.startswith(prefix):
            rel = raw[len(prefix):]
            cand = base / rel
            if _ok(cand):
                return cand
            if prefix == "$INPUTS/" and _ok(OUT / rel):
                return OUT / rel
            raw = Path(rel).name
            break

    p = Path(raw)
    if p.is_absolute():
        if _ok(p):
            return p
    else:
        if cfg_dir is not None:
            for cand in (cfg_dir / raw, cfg_dir / p.name):
                if _ok(cand):
                    return cand
        for base_d in (ROOT, INPUTS, OUT):
            cand = base_d / raw
            if _ok(cand):
                return cand

    # Fallback: search /tmp/dreams_ana and /kaggle/input/** by filename (offline Kaggle layout)
    fname = p.name
    roots = tuple(search_roots) if search_roots is not None else DEFAULT_SEARCH_ROOTS
    seen: set[Path] = set()
    hits: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        direct = root / fname
        if _ok(direct):
            res = direct.resolve()
            if res not in seen:
                seen.add(res)
                hits.append(direct)
        for m in sorted(glob.glob(str(root / "**" / fname), recursive=True)):
            mp = Path(m)
            if _ok(mp):
                res = mp.resolve()
                if res not in seen:
                    seen.add(res)
                    hits.append(mp)
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        raise FileNotFoundError(f"dreams_ana: ambiguous asset {val!r}; multiple matches: {[str(h) for h in hits]}")
    raise FileNotFoundError(
        f"dreams_ana: cannot resolve asset {val!r} (config_dir={cfg_dir}, roots={[str(r) for r in roots]})"
    )


def variance_lock_blend_exact(
    sp_base: np.ndarray,
    pot: np.ndarray,
    mol_short: np.ndarray,
    weight: float,
    *,
    covered: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact per-molecule variance-locked blend (`stdR == 1.0`, `0%` prior shrinkage, fail-safe on degenerate batches).

    Mathematically identical to `pipeline.orth_anacross.prod_scorer.blend(..., mode='raw')`, while subtracting
    per-molecule means before scaling to avoid catastrophic cancellation and reverting any numerically degenerate
    molecule to `sp_base` rather than crashing a live Kaggle batch.
    """
    w = float(weight)
    if w < 0.0:
        raise ValueError("dreams_ana_weight must be >= 0")
    sb_all = np.asarray(sp_base, dtype=np.float64)
    out = sb_all.copy()
    cov_all = np.ones(len(out), dtype=bool) if covered is None else np.asarray(covered, dtype=bool)
    st: dict[str, Any] = {
        "molecules": 0,
        "molecules_blended": 0,
        "molecules_kept": 0,
        "molecules_reverted_degenerate": 0,
        "rows_covered": int(cov_all.sum()),
        "mean_std_ratio": 1.0,
        "max_abs_std_ratio_err": 0.0,
        "max_abs_mean_shift": 0.0,
        "rows_changed": 0,
    }
    if w == 0.0 or len(out) == 0:
        return out, st

    ratios: list[float] = []
    shifts: list[float] = []
    ms = np.asarray(mol_short)
    order = np.argsort(ms, kind="stable")
    cuts = np.flatnonzero(ms[order][1:] != ms[order][:-1]) + 1
    for idx in np.split(order, cuts):
        st["molecules"] += 1
        ic = idx[cov_all[idx]]
        if len(ic) < 2:
            st["molecules_kept"] += 1
            continue
        sb = sb_all[ic]
        rp = np.asarray(pot[ic], dtype=np.float64)
        if not (np.all(np.isfinite(sb)) and np.all(np.isfinite(rp))):
            st["molecules_kept"] += 1
            continue
        mu_b = float(np.mean(sb))
        sb_c = sb - mu_b
        sd_b = float(np.std(sb_c))
        rp_c = rp - float(np.mean(rp))
        sd_r = float(np.std(rp_c))
        if sd_r <= STD_EPS or sd_b <= STD_EPS:
            st["molecules_kept"] += 1
            continue
        mix_c = sb_c + w * rp_c
        mix_c = mix_c - float(np.mean(mix_c))
        sd_m = float(np.std(mix_c))
        if not math.isfinite(sd_m) or sd_m <= STD_EPS:
            st["molecules_kept"] += 1
            continue

        cand_ic = mu_b + mix_c * (sd_b / sd_m)
        # Verify exact std preservation on the covered subset and full molecule; refine once if needed
        sd_full = float(np.std(sb_all[idx]))
        if sd_full <= STD_EPS:
            st["molecules_kept"] += 1
            continue
        cand_full = sb_all[idx].copy()
        loc_cov = cov_all[idx]
        cand_full[loc_cov] = cand_ic
        ratio = float(np.std(cand_full)) / sd_full
        if not math.isfinite(ratio) or abs(ratio - 1.0) > 1e-12:
            d_ic = cand_ic - float(np.mean(cand_ic))
            sd_d = float(np.std(d_ic))
            if math.isfinite(sd_d) and sd_d > STD_EPS:
                cand_ic = mu_b + d_ic * (sd_b / sd_d)
                cand_full[loc_cov] = cand_ic
                ratio = float(np.std(cand_full)) / sd_full

        if not math.isfinite(ratio) or abs(ratio - 1.0) > 1e-6:
            st["molecules_kept"] += 1
            st["molecules_reverted_degenerate"] += 1
            continue

        out[ic] = cand_ic
        st["molecules_blended"] += 1
        ratios.append(ratio)
        shifts.append(abs(float(np.mean(cand_full)) - float(np.mean(sb_all[idx]))))

    if ratios:
        st["mean_std_ratio"] = float(np.mean(ratios))
        st["max_abs_std_ratio_err"] = float(np.max(np.abs(np.asarray(ratios) - 1.0)))
        st["max_abs_mean_shift"] = float(np.max(shifts))
    st["rows_changed"] = int((out != sb_all).sum())
    return out, st


class ReferenceIndex:
    """Compact int8 embedding + metadata index supporting Pool A/B (real) and optional Pool C (COCONUT)."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.meta: dict[str, Any] = dict(payload.get("meta", {}))
        self.pools: dict[str, dict[str, Any]] = {}
        for pname in POOL_NAMES:
            if pname in payload and payload[pname] is not None:
                self.pools[pname] = dict(payload[pname])

    @classmethod
    def load(cls, path: str | Path) -> "ReferenceIndex":
        p = Path(path)
        if p.is_dir():
            meta = json.loads((p / "index_meta.json").read_text(encoding="utf-8")) if (p / "index_meta.json").is_file() else {}
            payload: dict[str, Any] = {"meta": meta}
            for pname in POOL_NAMES:
                fp = p / f"{pname}.npz"
                if fp.is_file():
                    z = np.load(fp, allow_pickle=False)
                    payload[pname] = {k: z[k] for k in z.files}
                    z.close()
            return cls(payload)
        z = np.load(p, allow_pickle=False)
        if "meta_json" in z.files:
            raw_m = z["meta_json"][0]
            meta = json.loads(raw_m.decode("utf-8") if isinstance(raw_m, (bytes, np.bytes_)) else str(raw_m))
        else:
            meta = {}
        payload = {"meta": meta}
        for pname in POOL_NAMES:
            pfx = f"{pname}__"
            sub = {k[len(pfx):]: z[k] for k in z.files if k.startswith(pfx)}
            if sub:
                payload[pname] = sub
        z.close()
        return cls(payload)

    def topk_search(
        self,
        pool_name: str,
        q_emb: np.ndarray,
        q_mass: np.ndarray,
        *,
        mass_window_da: float | None,
        k: int = 512,
        device: torch.device | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact cosine Top-K against dequantized int8 reference embeddings in chunks."""
        n_q = len(q_emb)
        if n_q == 0 or pool_name not in self.pools:
            return np.full((n_q, k), -1, dtype=np.int32), np.full((n_q, k), -2.0, dtype=np.float32)
        pool = self.pools[pool_name]
        emb_i8 = pool["emb"]
        scale = pool["scale"].astype(np.float32)
        r_mass = pool["neutral_mass"].astype(np.float32)
        n_r = len(emb_i8)
        if n_r == 0:
            return np.full((n_q, k), -1, dtype=np.int32), np.full((n_q, k), -2.0, dtype=np.float32)

        # Optional linear projection matrix (if compact 512d/256d index)
        if "proj" in pool:
            proj = pool["proj"].astype(np.float32)
            q_eff = q_emb.astype(np.float32) @ proj
            q_eff /= np.maximum(np.linalg.norm(q_eff, axis=1, keepdims=True), 1e-8)
        else:
            q_eff = q_emb.astype(np.float32)

        k_eff = min(k, n_r)
        best_idx = np.full((n_q, k_eff), -1, dtype=np.int32)
        best_sim = np.full((n_q, k_eff), -2.0, dtype=np.float32)

        dev = device if (device is not None and device.type == "cuda") else torch.device("cpu")
        chunk_r = 65536 if dev.type == "cuda" else 32768
        q_batch = 1024 if dev.type == "cuda" else 2048
        Q_t = torch.from_numpy(q_eff).to(device=dev, dtype=torch.float32)
        qm_t = torch.from_numpy(q_mass.astype(np.float32)).to(device=dev, dtype=torch.float32).unsqueeze(1) if mass_window_da is not None else None

        with torch.inference_mode():
            for a in range(0, n_r, chunk_r):
                b = min(n_r, a + chunk_r)
                R_c = torch.from_numpy(emb_i8[a:b]).to(device=dev, dtype=torch.float32)
                R_c.mul_(torch.from_numpy(scale[a:b]).to(device=dev, dtype=torch.float32).unsqueeze(1))
                rm_t = (
                    torch.from_numpy(r_mass[a:b]).to(device=dev, dtype=torch.float32).unsqueeze(0)
                    if (mass_window_da is not None and qm_t is not None)
                    else None
                )
                kc = min(k_eff, b - a)
                for qa in range(0, n_q, q_batch):
                    qb = min(n_q, qa + q_batch)
                    sims = torch.matmul(Q_t[qa:qb], R_c.T)
                    if rm_t is not None and qm_t is not None:
                        qm_b = qm_t[qa:qb]
                        valid = torch.isfinite(qm_b) & torch.isfinite(rm_t) & (torch.abs(qm_b - rm_t) <= float(mass_window_da))
                        sims = sims.masked_fill(~valid, -2.0)
                    vals, loc = torch.topk(sims, k=kc, dim=1, largest=True, sorted=True)
                    v_np = vals.cpu().numpy()
                    i_np = loc.cpu().numpy().astype(np.int32) + int(a)
                    i_np[v_np <= -1.5] = -1
                    if a == 0 and kc == k_eff:
                        best_sim[qa:qb, :kc] = v_np
                        best_idx[qa:qb, :kc] = i_np
                    else:
                        cat_s = np.concatenate([best_sim[qa:qb], v_np], axis=1)
                        cat_i = np.concatenate([best_idx[qa:qb], i_np], axis=1)
                        ord_k = np.argpartition(-cat_s, k_eff - 1, axis=1)[:, :k_eff]
                        rows_ar = np.arange(qb - qa)[:, None]
                        sub_s = cat_s[rows_ar, ord_k]
                        sub_i = cat_i[rows_ar, ord_k]
                        so = np.argsort(-sub_s, axis=1)
                        best_sim[qa:qb] = sub_s[rows_ar, so]
                        best_idx[qa:qb] = sub_i[rows_ar, so]
        return best_idx, best_sim


def _read_query_scans(spectra_path: str | Path, molecules: Sequence[str]) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    sp = Path(spectra_path)
    if sp.is_dir():
        sp = sp / "spectra.parquet"
    want = {str(m) for m in molecules}
    cols = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    tbl = pq.read_table(sp, columns=cols, filters=[("molecule_id", "in", sorted(want))] if want else None)
    d = {c: tbl.column(c).to_pylist() for c in cols}
    scans: list[dict[str, Any]] = []
    for i in range(tbl.num_rows):
        mid = str(d["molecule_id"][i])
        if mid not in want:
            continue
        mzs = d["ms2_mzs"][i]
        its = d["ms2_normalized_intensities"][i]
        if mzs is None or its is None or len(mzs) == 0:
            continue
        ad_raw = str(d["adduct"][i] or "")
        ad = norm_adduct(ad_raw) or ad_raw.strip()
        z, nm, shift = ADDUCTS.get(ad, (0, 0, 0.0))
        prec = float(d["precursor_mz"][i]) if d["precursor_mz"][i] is not None else float("nan")
        if nm != 1 or abs(z) != 1 or not np.isfinite(prec) or prec <= 0.0:
            continue
        scans.append({
            "molecule_id": mid,
            "polarity": 1 if z > 0 else -1,
            "precursor_mz": prec,
            "neutral_mass": float(prec - shift),
            "mz": np.asarray(mzs, dtype=np.float32),
            "it": np.asarray(its, dtype=np.float32),
        })
    return scans


def score_molecules_with_index(
    *,
    index: ReferenceIndex,
    scans: Sequence[dict[str, Any]],
    q_dreams_emb: np.ndarray | None,
    q_ms2ds_emb: np.ndarray | None,
    mol_shortlist_rows: Mapping[str, np.ndarray],
    keys_arr: np.ndarray,
    fks_arr: np.ndarray,
    smiles_by_row: Mapping[int, str],
    hidden_pos_by_mol: Mapping[str, set[int]],
    hidden_keys_by_mol: Mapping[str, frozenset[str]],
    n_total_rows: int,
    coconut_weight_pos: float = 0.20,
    coconut_weight_neg: float = 0.25,
    dual_neg_weight: float = 0.15,
    scan_tau_pos: float = 0.05,
    scan_tau_neg: float = 0.10,
    beta_df: tuple[float, float, float] = (0.0, 2.0, 0.5),
    top_k_real: int = 512,
    top_k_aux: int = 256,
    device: torch.device | None = None,
    chem_cache: dict[str, StereoFreeChem | None] | None = None,
    precomputed_topk: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    fallback_scales: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute strictly within-formula zero-mean DreaMS-Ana v2 potentials with deterministic offline scaling."""
    t0 = time.time()
    comp_std, pos_pair_std, neg_pair_std, final_std = validate_index_scales(index, fallback_scales=fallback_scales)

    pot_out = np.zeros(n_total_rows, dtype=np.float64)
    cov_out = np.zeros(n_total_rows, dtype=bool)
    if not scans or not mol_shortlist_rows:
        return pot_out, cov_out, {"version": VERSION, "n_covered_mols": 0, "n_covered_rows": 0, "seconds": 0.0}

    ccache = chem_cache if chem_cache is not None else {}

    def _get_chem(smis: Sequence[str], *, need_ik14: bool = True) -> list[StereoFreeChem | None]:
        missing = sorted({s for s in smis if s and s not in ccache})
        if missing:
            for s, rec in zip(missing, compute_stereo_free_chem(missing, need_ik14=need_ik14)):
                ccache[s] = rec
        return [ccache.get(s) if s else None for s in smis]

    # Partition scans by polarity
    pos_scan_idx = [i for i, s in enumerate(scans) if s["polarity"] > 0]
    neg_scan_idx = [i for i, s in enumerate(scans) if s["polarity"] < 0]

    # Top-K searches per pool (Pool A / real = 512, Pool B & C = 256)
    topk_tables: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    pre = precomputed_topk or {}

    def _get_topk(pname: str, emb: np.ndarray | None, masses: np.ndarray, *, mass_window_da: float | None, k: int, n_scans: int) -> None:
        if pname not in index.pools:
            return
        if pname in pre:
            t_i, t_s = pre[pname]
            if len(t_i) != n_scans or len(t_s) != n_scans:
                raise ValueError(f"precomputed_topk[{pname!r}] row count {len(t_i)} != {n_scans}")
            topk_tables[pname] = (np.asarray(t_i, dtype=np.int32), np.asarray(t_s, dtype=np.float32))
        elif emb is not None and len(emb) == n_scans:
            topk_tables[pname] = index.topk_search(pname, emb, masses, mass_window_da=mass_window_da, k=k, device=device)

    if pos_scan_idx:
        pos_mass = np.array([scans[i]["neutral_mass"] for i in pos_scan_idx], dtype=np.float32)
        _get_topk("real_pos", q_dreams_emb, pos_mass, mass_window_da=200.0, k=top_k_real, n_scans=len(pos_scan_idx))
        _get_topk("pool_b_pos", q_dreams_emb, pos_mass, mass_window_da=200.0, k=top_k_aux, n_scans=len(pos_scan_idx))
        if coconut_weight_pos > 0.0:
            _get_topk("coc_pos", q_dreams_emb, pos_mass, mass_window_da=200.0, k=top_k_aux, n_scans=len(pos_scan_idx))

    if neg_scan_idx:
        neg_mass = np.array([scans[i]["neutral_mass"] for i in neg_scan_idx], dtype=np.float32)
        _get_topk("real_neg", q_ms2ds_emb, neg_mass, mass_window_da=None, k=top_k_real, n_scans=len(neg_scan_idx))
        _get_topk("pool_b_neg", q_ms2ds_emb, neg_mass, mass_window_da=None, k=top_k_aux, n_scans=len(neg_scan_idx))
        if coconut_weight_neg > 0.0:
            _get_topk("coc_neg", q_ms2ds_emb, neg_mass, mass_window_da=None, k=top_k_aux, n_scans=len(neg_scan_idx))

    # Index scan local positions per molecule
    mol_pos_loc: dict[str, list[tuple[int, int]]] = {}
    for loc_i, gi in enumerate(pos_scan_idx):
        mol_pos_loc.setdefault(scans[gi]["molecule_id"], []).append((loc_i, gi))
    mol_neg_loc: dict[str, list[tuple[int, int]]] = {}
    for loc_i, gi in enumerate(neg_scan_idx):
        mol_neg_loc.setdefault(scans[gi]["molecule_id"], []).append((loc_i, gi))

    # Helper to score one component (one pool or merged Pool A + Pool B) for one molecule
    def _score_mol_component(
        pool_names: tuple[str, ...],
        scan_pairs: list[tuple[int, int]],
        cands_chem: list[StereoFreeChem | None],
        fks_m: np.ndarray,
        excl_keys: frozenset[str],
        hid_pos: set[int],
        hid_keys: frozenset[str],
        *,
        k_max: int,
        kernel: str,
        tau: float,
        scan_tau: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_c = len(cands_chem)
        active_pools = [pn for pn in pool_names if pn in topk_tables]
        if not active_pools or not scan_pairs:
            return np.zeros(n_c, dtype=np.float64), np.zeros(n_c, dtype=bool)

        scan_vecs: list[np.ndarray] = []
        scan_ws: list[float] = []
        for loc_i, gi in scan_pairs:
            best_by_key: dict[str, tuple[float, str, int]] = {}
            for pname in active_pools:
                pool = index.pools[pname]
                t_idx, t_sim = topk_tables[pname]
                r_keys = pool["molecule_key"]
                r_ik14 = pool["ik14"] if "ik14" in pool else r_keys
                r_pos = pool["ref_pos"] if "ref_pos" in pool else None
                for ei_raw, s_raw in zip(t_idx[loc_i], t_sim[loc_i]):
                    ei = int(ei_raw)
                    if ei < 0:
                        break
                    if r_pos is not None and hid_pos:
                        rp_val = int(r_pos[ei])
                        if rp_val >= 0 and rp_val in hid_pos:
                            continue
                    mk_raw = r_keys[ei]
                    mk = mk_raw.decode() if isinstance(mk_raw, (bytes, np.bytes_)) else str(mk_raw)
                    ik_raw = r_ik14[ei]
                    ik = ik_raw.decode() if isinstance(ik_raw, (bytes, np.bytes_)) else str(ik_raw)
                    if hid_keys and (mk in hid_keys or (ik and ik in hid_keys)):
                        continue
                    if excl_keys and (mk in excl_keys or (ik and ik in excl_keys)):
                        continue
                    sf = float(s_raw)
                    prev = best_by_key.get(mk)
                    if prev is None or sf > prev[0]:
                        best_by_key[mk] = (sf, pname, ei)
            if not best_by_key:
                continue
            items = sorted(best_by_key.values(), key=lambda x: -x[0])[:k_max]
            spec_sims = np.array([x[0] for x in items], dtype=np.float64)
            ref_smis = []
            for _, pname, ei in items:
                raw_s = index.pools[pname]["smiles"][ei]
                ref_smis.append(raw_s.decode() if isinstance(raw_s, (bytes, np.bytes_)) else str(raw_s))
            refs_chem = _get_chem(ref_smis, need_ik14=False)
            sim_mat, df_tiers = affinity_and_tiers(cands_chem, refs_chem, scans[gi]["neutral_mass"])
            aff = _agg_affinity(sim_mat, spec_sims, df_tiers, kernel=kernel, tau=tau, beta_df=beta_df)
            top_s = float(np.mean(spec_sims[: min(3, len(spec_sims))]))
            scan_vecs.append(aff)
            scan_ws.append(max(top_s, 0.05) ** 2)

        if not scan_vecs:
            return np.zeros(n_c, dtype=np.float64), np.zeros(n_c, dtype=bool)
        agg = _lse_weighted(np.stack(scan_vecs, axis=0), np.asarray(scan_ws, dtype=np.float64), tau=scan_tau)
        return _center_mol_within_formula(agg, fks_m)

    # Strictly per-molecule scoring with deterministic offline scaling (zero batch-size dependence!)
    n_cov_mols = 0
    for mid, sl_rows in mol_shortlist_rows.items():
        if len(sl_rows) < 2:
            continue
        p_scans = mol_pos_loc.get(mid, [])
        n_scans = mol_neg_loc.get(mid, [])
        if not p_scans and not n_scans:
            continue
        smis_m = [smiles_by_row.get(int(r), "") for r in sl_rows]
        cands_chem = _get_chem(smis_m, need_ik14=True)
        fks_m = fks_arr[sl_rows]
        excl = frozenset(
            {str(keys_arr[int(r)]) for r in sl_rows}
            | {c.ik14 for c in cands_chem if c is not None and c.ik14}
        )
        hid_p = hidden_pos_by_mol.get(mid, set())
        hid_k = hidden_keys_by_mol.get(mid, frozenset())

        parts_m: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for cname, pnames, spairs, km, kern, tau_k, stau in (
            ("real_pos", ("real_pos", "pool_b_pos"), p_scans, 32, "soft", 0.10, scan_tau_pos),
            ("coc_pos", ("coc_pos",), p_scans, 32, "soft", 0.10, scan_tau_pos),
            ("real_neg", ("real_neg", "pool_b_neg"), n_scans, 64, "maxp3", 0.10, scan_tau_neg),
            ("coc_neg", ("coc_neg",), n_scans, 32, "soft", 0.10, scan_tau_pos),
        ):
            parts_m[cname] = _score_mol_component(
                pnames, spairs, cands_chem, fks_m, excl, hid_p, hid_k,
                k_max=km, kernel=kern, tau=tau_k, scan_tau=stau,
            )

        def _combine_pair(n1: str, n2: str, w2: float, pair_std: float) -> tuple[np.ndarray, np.ndarray]:
            v1, c1 = parts_m[n1]
            v2, c2 = parts_m[n2]
            cov_u = c1 | c2
            if not cov_u.any():
                return np.zeros(len(sl_rows), dtype=np.float64), np.zeros(len(sl_rows), dtype=bool)
            a1 = v1 / comp_std[n1] if c1.any() else np.zeros_like(v1)
            a2 = v2 / comp_std[n2] if c2.any() else np.zeros_like(v2)
            comb = np.zeros_like(a1)
            both = c1 & c2
            comb[c1 & (~c2)] = a1[c1 & (~c2)]
            comb[c2 & (~c1)] = a2[c2 & (~c1)]
            comb[both] = a1[both] if w2 <= 0.0 else ((1.0 - w2) * a1[both] + w2 * a2[both])
            vc, cc = _center_mol_within_formula(comb, fks_m, covered=cov_u)
            if cc.any():
                vc[cc] /= pair_std
            return vc, cc

        vp, cp = _combine_pair("real_pos", "coc_pos", coconut_weight_pos, pos_pair_std)
        vn, cn = _combine_pair("real_neg", "coc_neg", coconut_weight_neg, neg_pair_std)
        cov_f = cp | cn
        if not cov_f.any():
            continue
        comb = np.zeros_like(vp)
        both = cp & cn
        comb[cp & (~cn)] = vp[cp & (~cn)]
        comb[cn & (~cp)] = vn[cn & (~cp)]
        comb[both] = vp[both] if dual_neg_weight <= 0.0 else ((1.0 - dual_neg_weight) * vp[both] + dual_neg_weight * vn[both])
        vf, cf = _center_mol_within_formula(comb, fks_m, covered=cov_f)
        if cf.any():
            vf[cf] /= final_std
            pot_out[sl_rows] = vf
            cov_out[sl_rows] = cf
            n_cov_mols += 1

    return pot_out, cov_out, {
        "version": VERSION,
        "n_covered_mols": n_cov_mols,
        "n_covered_rows": int(cov_out.sum()),
        "top_k_real": int(top_k_real),
        "top_k_aux": int(top_k_aux),
        "seconds": round(time.time() - t0, 2),
    }


def apply_mode_dreams_ana(
    *,
    opts: Mapping[str, Any],
    mode_reference: Any,
    mode_hide: str | Path | None,
    score: np.ndarray,
    prior: np.ndarray,
    mol: np.ndarray,
    rows: np.ndarray,
    keys: Any,
    col: Mapping[str, np.ndarray],
    short: np.ndarray | None,
    molecules: Sequence[str],
    n_mol: int,
    candidates: str | Path,
    spectra: str | Path,
    smiles_loader: Callable[[Path, np.ndarray], Sequence[str | None]] | None = None,
    cache: dict[str, Any] | None = None,
    log: Callable[[str], None] = print,
) -> tuple[np.ndarray, dict[str, Any], float]:
    """Apply default-OFF DreaMS-Ana v2 variance-locked blend to shortlisted spectral scores."""
    t0 = time.time()
    w = float(opts.get("dreams_ana_weight") or 0.0)
    cfg_path = opts.get("dreams_ana_config")
    score_in = np.asarray(score, dtype=np.float64)
    if w < 0.0:
        raise ValueError("dreams_ana_weight must be >= 0")
    if w == 0.0 or not cfg_path or mode_reference is None:
        return score_in.copy(), {"active": False}, 0.0

    cfg_p = Path(cfg_path)
    cfg_data: dict[str, Any] = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg_dir = cfg_p.parent

    idx_p = resolve_dreams_asset(cfg_data.get("index"), cfg_dir, allow_dir=True)
    if idx_p is None:
        raise ValueError(f"dreams_ana_config {cfg_p} missing required 'index' path")
    idx_path = str(idx_p)

    sc_cache = cache.setdefault(CACHE_KEY, {}) if cache is not None else {}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load & cache reference index (and validate required offline scales immediately)
    if sc_cache.get("index_path") != idx_path:
        sc_cache["index"] = ReferenceIndex.load(idx_path)
        sc_cache["index_path"] = idx_path
    index: ReferenceIndex = sc_cache["index"]
    cfg_scales = cfg_data.get("offline_scales")
    if cfg_scales is not None and not isinstance(cfg_scales, Mapping):
        raise ValueError(f"dreams_ana_config {cfg_p}: 'offline_scales' must be a JSON object when present")
    validate_index_scales(index, fallback_scales=cfg_scales)
    has_meta_scales = all(k in index.meta for k in ("component_stds", "pos_pair_std", "neg_pair_std", "final_std"))

    # 2. Read query scans & embed with DreaMS / MS2DeepScore 2 v4 (cached across hide modes!)
    q_key = (str(spectra), tuple(str(m) for m in molecules))
    if sc_cache.get("q_key") != q_key:
        scans = _read_query_scans(spectra, molecules)
        pos_specs = [(s["mz"], s["it"], s["precursor_mz"]) for s in scans if s["polarity"] > 0]
        neg_specs = [(s["mz"], s["it"], s["precursor_mz"], s["polarity"]) for s in scans if s["polarity"] < 0]

        q_d_emb = None
        d_ckpt_p = resolve_dreams_asset(cfg_data.get("dreams_ckpt"), cfg_dir, allow_dir=False) if pos_specs else None
        if pos_specs and d_ckpt_p is not None:
            d_ckpt = str(d_ckpt_p)
            if sc_cache.get("dreams_ckpt") != d_ckpt:
                sc_cache["dreams_model"], _ = load_dreams_model(d_ckpt, dev)
                sc_cache["dreams_ckpt"] = d_ckpt
            q_d_emb = embed_dreams_spectra(sc_cache["dreams_model"], pos_specs, dev)

        q_m_emb = None
        m_ckpt_p = resolve_dreams_asset(cfg_data.get("ms2ds_ckpt"), cfg_dir, allow_dir=False) if neg_specs else None
        m_set_p = resolve_dreams_asset(cfg_data.get("ms2ds_settings"), cfg_dir, allow_dir=False) if neg_specs else None
        if neg_specs and m_ckpt_p is not None and m_set_p is not None:
            m_pair = (str(m_ckpt_p), str(m_set_p))
            if sc_cache.get("ms2ds_ckpt") != m_pair:
                sc_cache["ms2ds_model"], sc_cache["ms2ds_info"] = load_ms2ds_model(m_pair[0], m_pair[1], dev)
                sc_cache["ms2ds_ckpt"] = m_pair
            q_m_emb = embed_ms2ds_spectra(sc_cache["ms2ds_model"], sc_cache["ms2ds_info"]["settings"], neg_specs, dev)

        sc_cache["q_key"] = q_key
        sc_cache["scans"] = scans
        sc_cache["q_d_emb"] = q_d_emb
        sc_cache["q_m_emb"] = q_m_emb

    scans = sc_cache["scans"]
    q_d_emb = sc_cache["q_d_emb"]
    q_m_emb = sc_cache["q_m_emb"]

    # 3. Read mode hides -> BOTH hidden ref_pos AND hidden keys/ik14
    hid_pos_by_mol: dict[str, set[int]] = {}
    hid_keys_by_mol: dict[str, frozenset[str]] = {}
    if mode_hide is not None:
        from pipeline.isomer_rank import analogue as A
        from pipeline.isomer_rank.reference import Reference

        reference = mode_reference if hasattr(mode_reference, "spectrum_key") else Reference(mode_reference)
        hmap, _ = A.read_hide(mode_hide, reference, molecules={str(m) for m in molecules})
        ref_keys = [k.decode() if isinstance(k, (bytes, np.bytes_)) else str(k) for k in reference.keys]
        ref_sk = np.asarray(reference.spectrum_key, dtype=np.int64)
        for mid, arr in hmap.items():
            pset = {int(x) for x in arr.tolist()}
            hid_pos_by_mol[str(mid)] = pset
            hks = {ref_keys[ref_sk[p]] for p in pset if 0 <= p < len(ref_sk)}
            hid_keys_by_mol[str(mid)] = frozenset(hks | {k[:14] for k in hks})

    # 4. Build shortlist row mapping (supports None, boolean mask, or integer row index array) & SMILES lookup
    if short is None:
        sl_idx = np.arange(len(mol), dtype=np.int64)
    else:
        short_arr = np.asarray(short)
        sl_idx = np.flatnonzero(short_arr).astype(np.int64) if short_arr.dtype == np.bool_ else short_arr.astype(np.int64)
    if len(sl_idx) == 0:
        return score_in.copy(), {"active": True, "n_covered_mols": 0}, round(time.time() - t0, 3)

    mol_arr = np.asarray(mol, dtype=np.int64)
    mol_names = [str(m) for m in molecules]
    mol_sl_rows: dict[str, list[int]] = {}
    for r in sl_idx.tolist():
        mi = int(mol_arr[r])
        if 0 <= mi < len(mol_names):
            mol_sl_rows.setdefault(mol_names[mi], []).append(int(r))
    mol_sl_arrs = {m: np.asarray(v, dtype=np.int64) for m, v in mol_sl_rows.items()}

    smiles_by_row: dict[int, str] = {}
    if "smiles" in col:
        s_col = col["smiles"]
        for r in sl_idx.tolist():
            val = s_col[r]
            smiles_by_row[int(r)] = "" if val is None else str(val)
    elif smiles_loader is not None:
        cand_p = Path(candidates)
        cand_pq = cand_p if (cand_p.suffix == ".parquet" or cand_p.is_file()) else (cand_p / "candidates.parquet")
        src = np.asarray(rows, dtype=np.int64)[sl_idx]
        sc = sc_cache.setdefault("smiles", {})
        need = [int(x) for x in np.unique(src) if (str(cand_pq), int(x)) not in sc]
        if need:
            got = smiles_loader(cand_pq, np.asarray(need, dtype=np.int64))
            sc.update({(str(cand_pq), r): ("" if s is None else str(s)) for r, s in zip(need, got)})
        for r, src_r in zip(sl_idx.tolist(), src.tolist()):
            smiles_by_row[int(r)] = sc[(str(cand_pq), int(src_r))]

    fks_arr = np.asarray(col["formula_key"], dtype=np.uint64)
    keys_np = keys.to_numpy(zero_copy_only=False) if hasattr(keys, "to_numpy") else np.asarray(keys, dtype=object)
    keys_str = np.empty(len(keys_np), dtype=object)
    for r in sl_idx.tolist():
        k = keys_np[r]
        if isinstance(k, (bytes, np.bytes_)):
            keys_str[r] = k.decode()
        elif hasattr(k, "as_py"):
            kv = k.as_py()
            keys_str[r] = "" if kv is None else str(kv)
        else:
            keys_str[r] = "" if k is None else str(k)

    pot_all, cov_all, s_info = score_molecules_with_index(
        index=index,
        scans=scans,
        q_dreams_emb=q_d_emb,
        q_ms2ds_emb=q_m_emb,
        mol_shortlist_rows=mol_sl_arrs,
        keys_arr=keys_str,
        fks_arr=fks_arr,
        smiles_by_row=smiles_by_row,
        hidden_pos_by_mol=hid_pos_by_mol,
        hidden_keys_by_mol=hid_keys_by_mol,
        n_total_rows=len(score_in),
        coconut_weight_pos=float(cfg_data.get("coconut_weight_pos", 0.20)),
        coconut_weight_neg=float(cfg_data.get("coconut_weight_neg", 0.25)),
        dual_neg_weight=float(cfg_data.get("dual_neg_weight", 0.15)),
        scan_tau_pos=float(cfg_data.get("scan_tau_pos", 0.05)),
        scan_tau_neg=float(cfg_data.get("scan_tau_neg", 0.10)),
        beta_df=(
            float(cfg_data.get("df_beta0", 0.0)),
            float(cfg_data.get("df_beta1", 2.0)),
            float(cfg_data.get("df_beta2", 0.5)),
        ),
        top_k_real=int(cfg_data.get("top_k_real", 512)),
        top_k_aux=int(cfg_data.get("top_k_aux", 256)),
        device=dev,
        chem_cache=sc_cache.setdefault("chem_cache", {}),
        fallback_scales=cfg_scales,
    )

    # 5. Exact per-molecule variance-locked blend into shortlisted spectral part (`stdR == 1.0`, 0% prior shrinkage!)
    prior_s = np.nan_to_num(np.asarray(prior, dtype=np.float64)[sl_idx], nan=0.0, posinf=0.0, neginf=0.0)
    score_s = np.nan_to_num(score_in[sl_idx], nan=0.0, posinf=0.0, neginf=0.0)
    sp_base = score_s - prior_s
    pot_sl = pot_all[sl_idx]
    cov_sl = cov_all[sl_idx] & np.isfinite(score_in[sl_idx]) & np.isfinite(pot_sl)
    mol_sl = mol_arr[sl_idx]

    sp_new, bstats = variance_lock_blend_exact(sp_base, pot_sl, mol_sl, w, covered=cov_sl)
    score_new = score_in.copy()
    score_new[sl_idx] = score_in[sl_idx] + (sp_new - sp_base)

    dt = round(time.time() - t0, 3)
    info = {
        "active": True,
        "weight": w,
        "scales_source": "index_meta" if has_meta_scales else "config_fallback",
        **s_info,
        "blend_stats": bstats,
        "elapsed_s": dt,
    }
    log(
        f"  dreams_ana_v2: w={w:.3f}, covered_mols={s_info['n_covered_mols']}, "
        f"max_std_ratio_err={bstats['max_abs_std_ratio_err']:.2e} ({dt:.2f}s)"
    )
    return score_new, info, dt
