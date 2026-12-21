"""Offline production runtime scorer for W13-C1 (`Subformula-Ranker + 5286-bit FP`).

Design invariants:
- Purely offline (no network, no imports from `pipeline.results.*` or `legacy-pipeline/`).
- Uses CUDA `bf16`/`fp16` autocast when available with clean `fp32` CPU fallback.
- Deduplicates unique shortlisted candidate SMILES across all query molecules, caching
  compact variable-length `fp16` atom tokens + global embeddings + bit-packed `fp5286`
  (`661` bytes/SMILES) so 36.5k test SMILES finish in < 1 min and < 1.5 GB VRAM on T4x2.
- Exact per-molecule variance-locked blending (`apply_variance_locked_blend`) guarantees
  `std(sp_new) == std(sp_base)` and `mean(sp_new) == mean(sp_base)` on every molecule
  (`0.00%` prior shrinkage, frozen `prior` and `formula` untouched).
"""
from __future__ import annotations

import contextlib
import hashlib
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
import torch

from pipeline.flare.graph_data import (
    collate_compact_graphs,
    featurize_compact_graph,
    move_graph_batch,
)
from pipeline.subformula_ranker.data import (
    UNKNOWN_ADDUCT_ID,
    encode_adduct_id,
    encode_energy_vec,
    encode_polarity_id,
)
from pipeline.subformula_ranker.fp_targets import FP_TOTAL_BITS, compute_fp_5286
from pipeline.subformula_ranker.model import SubformulaRankerModel, score_candidates
from pipeline.subformula_ranker.tokenizer import (
    ADDUCT_TO_ID,
    infer_adduct_from_precursor,
    tokenize_spectrum,
)

_SPEC_ARRAY_KEYS: tuple[str, ...] = (
    "cand_counts",
    "cand_feats",
    "cand_valid",
    "cand_ppm",
    "assigned_flag",
    "peak_mz",
    "peak_nl_mz",
    "peak_rel_inten",
    "peak_log_inten",
    "peak_mask",
)
# MA-1A-Joint-Rxn: extra tokenizer arrays batched only for checkpoints with `use_rxn_pair_bias`
_RXN_SPEC_ARRAY_KEYS: tuple[str, ...] = ("cand_tier", "parent_counts")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_collision_energy(val: Any) -> tuple[float, int]:
    """Parse scalar or stepped/array collision energy (eV) into `(mean_ce_ev, is_stepped)`."""
    if val is None:
        return -1.0, 0
    if isinstance(val, (list, tuple, np.ndarray)):
        arr = []
        for x in val:
            if x is None:
                continue
            try:
                fx = float(x)
                if math.isfinite(fx) and fx >= 0.0:
                    arr.append(fx)
            except (TypeError, ValueError):
                continue
        if not arr:
            return -1.0, 0
        return float(np.mean(arr)), int(len(arr) > 1)
    try:
        f = float(val)
        return (f, 0) if (math.isfinite(f) and f >= 0.0) else (-1.0, 0)
    except (TypeError, ValueError):
        return -1.0, 0


_BITREV_LUT = np.packbits(
    np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little"),
    axis=1,
    bitorder="big",
).reshape(256)


def _pack_fp5286(bits: np.ndarray) -> np.ndarray:
    """Pack length-5286 uint8 {0,1} vector into 661 uint8 bytes (bitorder='big')."""
    return np.packbits(np.asarray(bits, dtype=np.uint8), bitorder="big")


def _unpack_fp5286(packed: np.ndarray) -> np.ndarray:
    """Unpack `(N, 661)` uint8 array back to `(N, 5286)` float32 {0.0, 1.0}."""
    return np.unpackbits(packed, axis=-1, bitorder="big")[..., :FP_TOTAL_BITS].astype(np.float32)


def _zscore_1d(vals: np.ndarray) -> np.ndarray:
    """Finite-safe z-score within one molecule's shortlisted candidates (non-finite -> 0.0)."""
    out = np.zeros(len(vals), dtype=np.float64)
    fin = np.isfinite(vals)
    if int(fin.sum()) < 2:
        return out
    v = vals[fin].astype(np.float64, copy=False)
    mu = float(np.mean(v))
    sd = float(np.std(v))
    if sd > 1e-12:
        out[fin] = (v - mu) / sd
    return out


def apply_variance_locked_blend(
    sp_base: np.ndarray,
    z_h2: np.ndarray,
    z_h1_bce: np.ndarray,
    mol_short: np.ndarray,
    n_mol: int,
    *,
    weight: float,
    h1_frac: float = 0.25,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Blend per-mol z-scored W13-C1 channels into `sp_base` with exact per-mol variance lock.

    For each molecule `m` with >= 2 shortlisted candidates and `std(sp_base) > 1e-12`:
      `z_blend = (1 - h1_frac) * z_h2 + h1_frac * z_h1_bce`
      `sp_raw  = sp_base + (weight * std_b) * z_blend`
      `sp_new  = mean_b + (sp_raw - mean(sp_raw)) * (std_b / std(sp_raw))`

    When `weight == 0.0`, returns an exact copy of `sp_base` (bit-exact no-op).
    """
    w = float(weight)
    hf = float(h1_frac)
    if w < 0.0 or not math.isfinite(w):
        raise ValueError(f"subformula_ranker_weight must be finite and >= 0, got {weight!r}")
    if hf < 0.0 or hf > 1.0 or not math.isfinite(hf):
        raise ValueError(f"subformula_ranker_h1_frac must be in [0, 1], got {h1_frac!r}")

    sp_base_f64 = np.asarray(sp_base, dtype=np.float64)
    if w == 0.0 or len(sp_base_f64) == 0:
        return sp_base_f64.copy(), {
            "weight": w,
            "h1_frac": hf,
            "molecules_blended": 0,
            "mean_std_ratio": 1.0,
            "max_abs_std_ratio_err": 0.0,
            "noop": True,
        }

    out = sp_base_f64.copy()
    zh2_f64 = np.nan_to_num(np.asarray(z_h2, dtype=np.float64), nan=0.0)
    zh1_f64 = np.nan_to_num(np.asarray(z_h1_bce, dtype=np.float64), nan=0.0)
    z_blend = (1.0 - hf) * zh2_f64 + hf * zh1_f64

    order = np.argsort(mol_short, kind="mergesort")
    m_sorted = mol_short[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]

    blended_mols = 0
    ratios: list[float] = []
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            continue
        idx = order[a:b]
        sb = sp_base_f64[idx]
        zb = z_blend[idx]
        if not np.any(zb != 0.0):
            continue
        std_b = float(np.std(sb))
        if std_b <= 1e-12:
            continue
        mean_b = float(np.mean(sb))
        sp_raw = sb + (w * std_b) * zb
        std_r = float(np.std(sp_raw))
        if std_r > 1e-12:
            sp_new = mean_b + (sp_raw - float(np.mean(sp_raw))) * (std_b / std_r)
            out[idx] = sp_new
            ratios.append(float(np.std(sp_new)) / std_b)
            blended_mols += 1

    mean_ratio = float(np.mean(ratios)) if ratios else 1.0
    max_err = float(np.max(np.abs(np.asarray(ratios, dtype=np.float64) - 1.0))) if ratios else 0.0
    return out, {
        "weight": w,
        "h1_frac": hf,
        "molecules_blended": blended_mols,
        "mean_std_ratio": round(mean_ratio, 8),
        "max_abs_std_ratio_err": round(max_err, 10),
        "noop": False,
    }


def _select_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _amp_dtype(device: torch.device, *, use_amp: bool = True, bit_exact: bool | None = None) -> torch.dtype | None:
    from pipeline.amp_utils import resolve_amp_dtype

    return resolve_amp_dtype(device, use_amp=use_amp, bit_exact=bit_exact)


class SubformulaRankerScorer:
    """Offline runtime scorer with unique-SMILES graph+FP5286 caching."""

    def __init__(
        self,
        ckpt_path: str | Path,
        *,
        device: str | torch.device | None = None,
        mol_batch_size: int = 256,
        spec_batch_size: int = 128,
        use_amp: bool = True,
        bit_exact: bool | None = None,
        length_bucket: bool | None = None,
        compile_model: bool | None = None,
        use_cuda_graph: bool | None = None,
        prefetch: int = 2,
    ) -> None:
        self.ckpt_path = Path(ckpt_path)
        if not self.ckpt_path.is_file():
            raise FileNotFoundError(f"Subformula-Ranker checkpoint not found: {self.ckpt_path}")
        self.device = _select_device(device)
        self.use_amp = bool(use_amp)
        self.bit_exact = bit_exact
        self.amp_dtype = _amp_dtype(self.device, use_amp=self.use_amp, bit_exact=self.bit_exact)
        self.mol_batch_size = max(1, int(mol_batch_size))
        self.spec_batch_size = max(1, int(spec_batch_size))
        # Finding #1: strict bit-exact mode preserves original batch membership/padding (`length_bucket=False`)
        # for true 0.0 diff against unbucketed baseline; fast <= 1e-3 mode defaults to length-bucketing (`True`).
        from pipeline.amp_utils import is_bit_exact

        if length_bucket is None:
            self.length_bucket = not is_bit_exact(self.bit_exact)
        else:
            self.length_bucket = False if is_bit_exact(self.bit_exact) else bool(length_bucket)
        self.compile_model = compile_model
        self.use_cuda_graph = use_cuda_graph
        self.prefetch = max(0, int(prefetch))

        self.model, self.meta = SubformulaRankerModel.load(self.ckpt_path, device=self.device)
        self.model.eval()
        self.tok_cfg = self.model.tokenizer_cfg
        self.alpha = float(self.model.scorer.alpha.item())
        self.gamma = float(self.model.scorer.gamma.item())

        # Unique SMILES cache: smi -> (atom_tokens_fp16[L, D], global_vec_fp16[D], fp5286_packed[661]) or None
        self._smi_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray] | None] = {}
        # Unique SMILES neutral formula caches:
        #   raw: exact rdMolDescriptors.CalcMolFormula (legacy bit-exactness)
        #   neutral: uncharged + charge-stripped neutral formula (parse_formula-safe)
        self._smi_formula_cache: dict[str, str] = {}
        self._smi_neutral_formula_cache: dict[str, str] = {}
        self._uncharger = rdMolStandardize.Uncharger()

    def _get_smiles_formula(self, smi: str, *, neutralize: bool = False) -> str:
        cache = self._smi_neutral_formula_cache if neutralize else self._smi_formula_cache
        if smi in cache:
            return cache[smi]
        if not smi:
            cache[smi] = ""
            return ""
        mol_obj = Chem.MolFromSmiles(smi)
        if mol_obj is None:
            cache[smi] = ""
            return ""
        form = rdMolDescriptors.CalcMolFormula(mol_obj)
        if neutralize and ("+" in form or "-" in form):
            try:
                uncharged = self._uncharger.uncharge(mol_obj)
                if uncharged is not None:
                    form = rdMolDescriptors.CalcMolFormula(uncharged)
            except Exception:  # noqa: BLE001
                pass
            form = re.sub(r"[+-]\d*$", "", form)
        cache[smi] = form
        return form

    def _ensure_smiles_encoded(self, smiles_list: Sequence[str]) -> None:
        missing = [s for s in dict.fromkeys(smiles_list) if s not in self._smi_cache]
        if not missing:
            return

        valid_smis: list[str] = []
        valid_graphs: list[dict[str, Any]] = []
        valid_fps: list[np.ndarray] = []

        use_fast = False
        try:
            from pipeline import fast_chem

            use_fast = fast_chem.is_available()
        except Exception:  # noqa: BLE001
            use_fast = False

        fast_done = False
        if use_fast:
            try:
                non_empty_smis = [smi for smi in missing if smi]
                if non_empty_smis:
                    graphs = fast_chem.batch_compact_graphs(
                        non_empty_smis,
                        strip_stereo=False,
                        multi_hop_max_dist=10,
                        spatial_pos_max=1024,
                        fp16_x=True,
                    )
                    valid_pair_smis: list[str] = []
                    valid_pair_graphs: list[dict[str, Any]] = []
                    invalid_smis: list[str] = []
                    for smi, g in zip(non_empty_smis, graphs):
                        if g is None:
                            invalid_smis.append(smi)
                        else:
                            valid_pair_smis.append(smi)
                            valid_pair_graphs.append(g)
                    if valid_pair_smis:
                        packed_le, ok_fp = fast_chem.batch_fp5286(valid_pair_smis)
                        packed_be = _BITREV_LUT[packed_le]
                        if not bool(ok_fp.all()):
                            packed_be[~ok_fp] = 0
                        for j_v, (smi, g) in enumerate(zip(valid_pair_smis, valid_pair_graphs)):
                            valid_smis.append(smi)
                            valid_graphs.append(g)
                            valid_fps.append(np.ascontiguousarray(packed_be[j_v]))
                    for smi in invalid_smis:
                        self._smi_cache[smi] = None
                for smi in missing:
                    if not smi:
                        self._smi_cache[smi] = None
                fast_done = True
            except Exception:  # noqa: BLE001
                valid_smis.clear()
                valid_graphs.clear()
                valid_fps.clear()
                fast_done = False

        if not fast_done:
            for smi in missing:
                if not smi:
                    self._smi_cache[smi] = None
                    continue
                g = featurize_compact_graph(smi, canonicalized=False, strip_stereo=False, fp16_x=True)
                if g is None:
                    self._smi_cache[smi] = None
                    continue
                fp_packed = _pack_fp5286(compute_fp_5286(smi))
                valid_smis.append(smi)
                valid_graphs.append(g)
                valid_fps.append(fp_packed)

        if not valid_graphs:
            return

        from pipeline.amp_utils import amp_context, is_bit_exact
        from pipeline.gpu_accel import (
            BucketedCudaGraphRunner,
            LengthBucketPlanner,
            PinnedPrefetchLoader,
            compile_requested,
            cuda_graph_requested,
            maybe_compile_bit_exact,
            resolve_verify_tolerance,
        )

        # Re-check authoritative MASS_SPEC_BIT_EXACT env at call time too (Findings #1, #9)
        use_bucket = self.length_bucket and (not is_bit_exact(self.bit_exact))
        if use_bucket:
            planner = LengthBucketPlanner(
                lengths=[int(g["num_atoms"]) for g in valid_graphs],
                batch_size=self.mol_batch_size,
                tie_breakers=valid_smis,
            )
            batches = planner.batches
        else:
            batches = [
                list(range(i, min(i + self.mol_batch_size, len(valid_graphs))))
                for i in range(0, len(valid_graphs), self.mol_batch_size)
            ]

        def _collate(b_idx: list[int]) -> dict[str, torch.Tensor]:
            return collate_compact_graphs([valid_graphs[k] for k in b_idx])

        def _fwd(gb: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            return self.model.encode_molecules(gb)

        exec_fn = _fwd
        cg_runner: BucketedCudaGraphRunner | None = None
        compile_checked = False
        want_compile = compile_requested(self.compile_model)
        want_cg = cuda_graph_requested(self.use_cuda_graph)
        verify_tol = resolve_verify_tolerance(bit_exact=self.bit_exact)
        pending: list[tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor]] = []
        flush_every = 8

        def _flush_pending() -> None:
            if not pending:
                return
            for b_idx_p, at_dev, am_dev, gv_dev in pending:
                atom_toks = at_dev.cpu().numpy()
                atom_mask = am_dev.cpu().numpy()
                g_vecs = gv_dev.cpu().numpy()
                for j, orig_k in enumerate(b_idx_p):
                    n_atoms = int(atom_mask[j].sum())
                    self._smi_cache[valid_smis[orig_k]] = (
                        np.ascontiguousarray(atom_toks[j, :n_atoms]),
                        np.ascontiguousarray(g_vecs[j]),
                        valid_fps[orig_k],
                    )
            pending.clear()

        loader = PinnedPrefetchLoader(batches, _collate, self.device, prefetch=self.prefetch, pin_memory=True)
        with torch.inference_mode(), amp_context(self.device, use_amp=(self.amp_dtype is not None), bit_exact=self.bit_exact):
            for bi, gb in loader:
                b_idx = batches[bi]
                if not compile_checked:
                    compile_checked = True
                    if want_compile:
                        exec_fn, _ = maybe_compile_bit_exact(
                            _fwd,
                            sample_args=(gb,),
                            compile_model=True,
                            bit_exact=self.bit_exact,
                            max_tol=verify_tol,
                        )
                    if want_cg:
                        cg_runner = BucketedCudaGraphRunner(exec_fn, self.device, enabled=True, max_tol=verify_tol)
                if cg_runner is not None:
                    shape_key = (len(b_idx), int(gb["x"].shape[1]), int(gb["bond_feats"].shape[1]))
                    m_enc = cg_runner(gb, shape_key=shape_key)
                else:
                    m_enc = exec_fn(gb)
                pending.append((
                    b_idx,
                    m_enc["atom_tokens"].detach().to(dtype=torch.float16),
                    m_enc["atom_mask"].detach(),
                    m_enc["global_vec"].detach().to(dtype=torch.float16),
                ))
                if len(pending) >= flush_every:
                    _flush_pending()
            _flush_pending()

    def _encode_spec_pairs(
        self,
        mol_spectra: Mapping[int, Sequence[Mapping[str, Any]]],
        pairs: Sequence[tuple[int, str]],
        *,
        infer_missing_adduct: bool = False,
        adduct_weights_table: str | dict | None = None,
        unknown_adduct_weight: float | None = None,
    ) -> dict[tuple[int, str], dict[str, Any]]:
        """Tokenize and batch-encode spectra for each unique `(mi, formula_str)` pair.

        A checkpoint with an MA-1A-Joint flag goes to `_encode_spec_pairs_joint` (molecule outputs from the shared
        `model.fuse_molecule_views`); every other checkpoint takes the unchanged legacy path below."""
        flat_toks: list[dict[str, Any]] = []
        flat_add: list[int] = []
        flat_eff_add_str: list[str] = []
        flat_pol: list[int] = []
        flat_en: list[np.ndarray] = []
        flat_stp: list[int] = []
        pair_slices: list[tuple[tuple[int, str], int, int]] = []

        for mi, form in pairs:
            recs = mol_spectra.get(mi)
            if not recs:
                continue
            s0 = len(flat_toks)
            for rec in recs:
                mzs = rec.get("mzs")
                if mzs is None:
                    mzs = rec.get("ms2_mzs")
                ints = rec.get("intensities")
                if ints is None:
                    ints = rec.get("ms2_normalized_intensities")
                pmz = float(rec["precursor_mz"])
                adduct = str(rec["adduct"])
                pol_hint = rec.get("polarity")
                eff_adduct = adduct
                if infer_missing_adduct and encode_adduct_id(adduct) == UNKNOWN_ADDUCT_ID:
                    inferred = infer_adduct_from_precursor(pmz, form, polarity=pol_hint)
                    if inferred is not None:
                        eff_adduct = inferred
                tok = tokenize_spectrum(mzs, ints, pmz, form, eff_adduct, cfg=self.tok_cfg)
                flat_toks.append(tok)
                flat_add.append(encode_adduct_id(eff_adduct))
                flat_eff_add_str.append(eff_adduct)
                flat_pol.append(
                    encode_polarity_id(eff_adduct, pol_hint)
                    if infer_missing_adduct
                    else encode_polarity_id(eff_adduct)
                )
                ce_v, stp_v = parse_collision_energy(rec.get("collision_energy_ev"))
                flat_en.append(encode_energy_vec(ce_v))
                flat_stp.append(stp_v)
            pair_slices.append(((int(mi), str(form)), s0, len(flat_toks)))

        if not flat_toks:
            return {}
        if self.model.cfg.uses_joint_views:
            return self._encode_spec_pairs_joint(flat_toks, flat_add, flat_pol, flat_en, flat_stp, pair_slices)

        all_pt: list[torch.Tensor] = []
        all_pm: list[torch.Tensor] = []
        all_pw: list[torch.Tensor] = []
        all_gv: list[torch.Tensor] = []
        all_fp: list[torch.Tensor] = []
        all_gl: list[torch.Tensor] = []
        pooler = getattr(self.model, "view_quality_pooler", None)

        from pipeline.amp_utils import amp_context

        with torch.inference_mode(), amp_context(self.device, use_amp=(self.amp_dtype is not None), bit_exact=self.bit_exact):
            for i in range(0, len(flat_toks), self.spec_batch_size):
                j = min(i + self.spec_batch_size, len(flat_toks))
                chunk = flat_toks[i:j]
                nb = self.device.type == "cuda" and torch.cuda.is_available()
                sb: dict[str, torch.Tensor] = {
                    k: torch.from_numpy(np.stack([t[k] for t in chunk], axis=0)).to(self.device, non_blocking=nb)
                    for k in _SPEC_ARRAY_KEYS
                }
                sb["precursor_mz"] = torch.tensor(
                    [float(t["precursor_mz"]) for t in chunk], dtype=torch.float32, device=self.device
                )
                sb["adduct_id"] = torch.tensor(flat_add[i:j], dtype=torch.long, device=self.device)
                sb["polarity_id"] = torch.tensor(flat_pol[i:j], dtype=torch.long, device=self.device)
                sb["energy_vec"] = torch.from_numpy(np.stack(flat_en[i:j], axis=0)).to(self.device, non_blocking=nb)
                sb["is_stepped_ce"] = torch.tensor(flat_stp[i:j], dtype=torch.long, device=self.device)
                enc = self.model.encode_spectra(sb)
                all_pt.append(enc["peak_tokens"].detach().to(dtype=torch.float32, device="cpu"))
                all_pm.append(enc["peak_mask"].detach().cpu())
                all_pw.append(enc["peak_weights"].detach().to(dtype=torch.float32, device="cpu"))
                all_gv.append(enc["global_vec"].detach().to(dtype=torch.float32, device="cpu"))
                all_fp.append(enc["fp_logits"].detach().to(dtype=torch.float32, device="cpu"))
                if pooler is not None:
                    all_gl.append(enc["view_gate_logits"].detach().to(dtype=torch.float32, device="cpu"))

        pt_cat = torch.cat(all_pt, dim=0)
        pm_cat = torch.cat(all_pm, dim=0)
        pw_cat = torch.cat(all_pw, dim=0)
        gv_cat = torch.cat(all_gv, dim=0)
        fp_cat = torch.cat(all_fp, dim=0)

        out: dict[tuple[int, str], dict[str, Any]] = {}
        if pooler is not None:
            # MA-1A-Lite: dual-gate per-molecule view weights (w_fp pools Head-1 logits, w_h2 pools Head-2 scores)
            gl_cat = torch.cat(all_gl, dim=0)
            tau_fp = float(pooler.tau_fp.detach().cpu().item())
            tau_h2 = float(pooler.tau_h2.detach().cpu().item())
            for pair_key, s0, s1 in pair_slices:
                w_fp = torch.softmax(gl_cat[s0:s1, 0] / tau_fp, dim=0)
                w_h2 = torch.softmax(gl_cat[s0:s1, 1] / tau_h2, dim=0)
                out[pair_key] = {
                    "peak_tokens": pt_cat[s0:s1],
                    "peak_mask": pm_cat[s0:s1],
                    "peak_weights": pw_cat[s0:s1],
                    "global_vec": gv_cat[s0:s1],
                    "mean_fp_logits": (w_fp[:, None] * fp_cat[s0:s1]).sum(dim=0).numpy().astype(np.float64),
                    "view_w_fp": w_fp,
                    "view_w_h2": w_h2,
                }
            return out
        if adduct_weights_table is not None:
            from pipeline.isomer_rank.contrastive import DEFAULT_ADDUCT_WEIGHT, adduct_weights as _adduct_weights
            eff_def = DEFAULT_ADDUCT_WEIGHT if unknown_adduct_weight is None else float(unknown_adduct_weight)
            w_all_add = _adduct_weights(flat_eff_add_str, adduct_weights_table, default=eff_def).astype(np.float64)
            for pair_key, s0, s1 in pair_slices:
                w_sl = np.maximum(w_all_add[s0:s1], 0.0)
                w_sum = float(w_sl.sum())
                w_norm = (w_sl / w_sum) if w_sum > 0.0 else np.full(s1 - s0, 1.0 / max(1, s1 - s0), dtype=np.float64)
                w_t = torch.from_numpy(w_norm.astype(np.float32))
                out[pair_key] = {
                    "peak_tokens": pt_cat[s0:s1],
                    "peak_mask": pm_cat[s0:s1],
                    "peak_weights": pw_cat[s0:s1],
                    "global_vec": gv_cat[s0:s1],
                    "mean_fp_logits": (w_norm[:, None] * fp_cat[s0:s1].numpy().astype(np.float64)).sum(axis=0),
                    "view_w_h2": w_t,
                }
            return out
        for pair_key, s0, s1 in pair_slices:
            out[pair_key] = {
                "peak_tokens": pt_cat[s0:s1],
                "peak_mask": pm_cat[s0:s1],
                "peak_weights": pw_cat[s0:s1],
                "global_vec": gv_cat[s0:s1],
                "mean_fp_logits": fp_cat[s0:s1].mean(dim=0).numpy().astype(np.float64),
            }
        return out

    def _spec_batch(self, toks, adds, pols, ens, stps) -> dict[str, torch.Tensor]:
        sb: dict[str, torch.Tensor] = {
            k: torch.from_numpy(np.stack([t[k] for t in toks], axis=0)).to(self.device) for k in _SPEC_ARRAY_KEYS
        }
        sb["precursor_mz"] = torch.tensor([float(t["precursor_mz"]) for t in toks], dtype=torch.float32, device=self.device)
        sb["adduct_id"] = torch.tensor(list(adds), dtype=torch.long, device=self.device)
        sb["polarity_id"] = torch.tensor(list(pols), dtype=torch.long, device=self.device)
        sb["energy_vec"] = torch.from_numpy(np.stack(list(ens), axis=0)).to(self.device)
        sb["is_stepped_ce"] = torch.tensor(list(stps), dtype=torch.long, device=self.device)
        if getattr(self.model.cfg, "use_rxn_pair_bias", False):
            for k in _RXN_SPEC_ARRAY_KEYS:
                sb[k] = torch.from_numpy(np.stack([t[k] for t in toks], axis=0)).to(self.device)
        return sb

    def _encode_spec_pairs_joint(
        self,
        flat_toks: Sequence[Mapping[str, Any]],
        flat_add: Sequence[int],
        flat_pol: Sequence[int],
        flat_en: Sequence[np.ndarray],
        flat_stp: Sequence[int],
        pair_slices: Sequence[tuple[tuple[int, str], int, int]],
    ) -> dict[tuple[int, str], dict[str, Any]]:
        """MA-1A-Joint: encode whole `(mi, form)` pairs in chunks of at most `spec_batch_size` views (a larger pair
        is its own chunk), then call the shared `model.fuse_molecule_views` once per pair (`G = 1`), so a pair's
        molecule outputs do not depend on which other pairs share its chunk. Results are fp32 CPU tensors."""
        cfg = self.model.cfg
        out: dict[tuple[int, str], dict[str, Any]] = {}
        chunks: list[list[tuple[tuple[int, str], int, int]]] = []
        cur: list[tuple[tuple[int, str], int, int]] = []
        n_cur = 0
        for sl in pair_slices:
            n = sl[2] - sl[1]
            if cur and n_cur + n > self.spec_batch_size:
                chunks.append(cur)
                cur, n_cur = [], 0
            cur.append(sl)
            n_cur += n
        if cur:
            chunks.append(cur)

        def _cpu(t: torch.Tensor) -> torch.Tensor:
            return t.detach().to(device="cpu", dtype=torch.float32 if t.is_floating_point() else t.dtype)

        from pipeline.amp_utils import amp_context

        with torch.inference_mode(), amp_context(self.device, use_amp=(self.amp_dtype is not None), bit_exact=self.bit_exact):
            for chunk in chunks:
                i, j = chunk[0][1], chunk[-1][2]
                sb = self._spec_batch(flat_toks[i:j], flat_add[i:j], flat_pol[i:j], flat_en[i:j], flat_stp[i:j])
                enc = self.model.encode_spectra(sb)
                for pair_key, s0, s1 in chunk:
                    v_n = s1 - s0
                    rows = torch.arange(s0 - i, s1 - i, device=self.device)
                    enc_p = {k: v.index_select(0, rows) for k, v in enc.items() if torch.is_tensor(v) and v.ndim >= 1
                             and v.shape[0] == j - i}
                    sb_keys = (tuple(k for k, v in sb.items() if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == j - i)
                               if cfg.use_rxn_pair_bias else ("adduct_id", "polarity_id"))
                    sb_p = {k: sb[k].index_select(0, rows) for k in sb_keys}
                    fused = self.model.fuse_molecule_views(
                        enc_p, sb_p, torch.arange(v_n, device=self.device).view(1, v_n),
                        torch.ones((1, v_n), dtype=torch.bool, device=self.device),
                    )
                    w_fp, w_h2 = _cpu(fused["w_fp"][0]), _cpu(fused["w_h2"][0])
                    if cfg.use_joint_maxsim:
                        item: dict[str, Any] = {
                            "peak_tokens": _cpu(fused["pt_joint"]), "peak_mask": _cpu(fused["pm_joint"]),
                            "peak_weights": _cpu(fused["pw_joint"]), "global_vec": _cpu(fused["gv_joint"]),
                            "joint_pool": True,
                        }
                    else:
                        item = {
                            "peak_tokens": _cpu(fused["peak_tokens_fused"][0]),
                            "peak_mask": _cpu(fused["peak_mask_fused"][0]),
                            "peak_weights": _cpu(fused["peak_weights_fused"][0]),
                            "global_vec": _cpu(fused["global_vec_fused"][0]),
                            "view_w_h2": w_h2,
                        }
                    if cfg.use_fused_fp_head:
                        item["mean_fp_logits"] = _cpu(fused["fp_logits_mol"][0]).numpy().astype(np.float64)
                    else:
                        fp_v = _cpu(enc_p["fp_logits"])
                        item["mean_fp_logits"] = (w_fp[:, None] * fp_v).sum(dim=0).numpy().astype(np.float64)
                    item["view_w_fp"] = w_fp
                    item["joint_w_h2"] = w_h2  # diagnostics only (the joint pool already carries it)
                    out[pair_key] = item
        return out

    def encode_molecule_spectra(
        self,
        mol_spectra: Mapping[int, Sequence[Mapping[str, Any]]],
        mol_formulas: Mapping[int, str],
        *,
        infer_missing_adduct: bool = False,
        adduct_weights_table: str | dict | None = None,
        unknown_adduct_weight: float | None = None,
    ) -> dict[int, dict[str, Any]]:
        """Tokenize and encode all spectra grouped by integer molecule index."""
        pairs = [
            (int(mi), str(mol_formulas.get(mi, "") or ""))
            for mi, recs in mol_spectra.items()
            if recs
        ]
        pair_enc = self._encode_spec_pairs(
            mol_spectra, pairs, infer_missing_adduct=infer_missing_adduct,
            adduct_weights_table=adduct_weights_table, unknown_adduct_weight=unknown_adduct_weight,
        )
        return {mi: enc for (mi, _), enc in pair_enc.items()}

    def _score_cached_items(
        self,
        s_enc: Mapping[str, Any],
        cached_items: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute raw `(h2_vals, h1_vals)` for `cached_items` against one encoded spectrum set."""
        # Head-1: exact dot product Y_cand @ mean_fp_logits
        fp_packed = np.stack([it[2] for it in cached_items], axis=0)
        y_cand = _unpack_fp5286(fp_packed).astype(np.float64)
        h1_vals = y_cand @ s_enc["mean_fp_logits"]

        # Head-2: pad cached variable-length atom tokens to local max_atoms for this group
        n_cand = len(cached_items)
        max_atoms = max(it[0].shape[0] for it in cached_items)
        d_model = cached_items[0][0].shape[1]
        atom_toks_np = np.zeros((n_cand, max_atoms, d_model), dtype=np.float32)
        atom_mask_np = np.zeros((n_cand, max_atoms), dtype=bool)
        g_vecs_np = np.stack([it[1].astype(np.float32, copy=False) for it in cached_items], axis=0)
        for j, it in enumerate(cached_items):
            na = it[0].shape[0]
            atom_toks_np[j, :na] = it[0].astype(np.float32, copy=False)
            atom_mask_np[j, :na] = True

        from pipeline.amp_utils import amp_context

        with torch.inference_mode(), amp_context(self.device, use_amp=False, bit_exact=self.bit_exact):
            pt = s_enc["peak_tokens"].to(self.device)
            pm = s_enc["peak_mask"].to(self.device)
            pw = s_enc["peak_weights"].to(self.device)
            gv = s_enc["global_vec"].to(self.device)
            at = torch.from_numpy(atom_toks_np).to(self.device)
            am = torch.from_numpy(atom_mask_np).to(self.device)
            mg = torch.from_numpy(g_vecs_np).to(self.device)

            sc_out = score_candidates(
                pt, pm, pw, gv, at, am, mg, alpha=self.alpha, gamma=self.gamma
            )
            if s_enc.get("joint_pool"):
                # MA-1A-Joint: one score row from the joint (all-view) peak pool
                return sc_out["score"][0].detach().cpu().numpy().astype(np.float64), h1_vals
            w_h2 = s_enc.get("view_w_h2")
            if w_h2 is not None:
                h2_vals = (w_h2.to(sc_out["score"].device, sc_out["score"].dtype)[:, None] * sc_out["score"]).sum(dim=0)
                return h2_vals.detach().cpu().numpy().astype(np.float64), h1_vals
            h2_vals = sc_out["score"].mean(dim=0).detach().cpu().numpy().astype(np.float64)
            return h2_vals, h1_vals

    def score_shortlist(
        self,
        *,
        mol_short: np.ndarray,
        smiles_short: Sequence[str],
        mol_spectra: Mapping[int, Sequence[Mapping[str, Any]]],
        n_mol: int,
        mol_formulas: Mapping[int, str] | None = None,
        per_candidate_formula: bool = False,
        infer_missing_adduct: bool = False,
        adduct_weights_table: str | dict | None = None,
        unknown_adduct_weight: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Score shortlisted candidates aligned to `smiles_short` / `mol_short`.

        Returns dict with float64 arrays of length `len(smiles_short)`:
          - `h2`, `h1_bce`: raw Head-2 MaxSim+global and Head-1 FP dot-logit scores (`NaN` if unscored)
          - `z_h2`, `z_h1_bce`: per-molecule z-scored arrays (`0.0` where unscored)

        Flags (both default `False` for 100% bit-exact backward compatibility):
          - `per_candidate_formula`: group each molecule's shortlisted candidates by exact RDKit
            neutral formula `F_k`, encode `(mi, F_k)` spectrum tokens once per unique `(mi, F_k)`,
            and score each candidate against its own formula `F_k` before per-molecule z-scoring.
          - `infer_missing_adduct`: when a spectrum's adduct is missing/unknown (`adduct_id < 0`),
            infer it from `precursor_mz - exact_mass(formula)` within `max(15 ppm, 5 mDa)`.
        """
        n_short = len(smiles_short)
        h2 = np.full(n_short, np.nan, dtype=np.float64)
        h1_bce = np.full(n_short, np.nan, dtype=np.float64)
        z_h2 = np.zeros(n_short, dtype=np.float64)
        z_h1_bce = np.zeros(n_short, dtype=np.float64)
        if n_short == 0:
            return {"h2": h2, "h1_bce": h1_bce, "z_h2": z_h2, "z_h1_bce": z_h1_bce}

        # Group shortlisted indices by molecule index
        order = np.argsort(mol_short, kind="mergesort")
        m_sorted = mol_short[order]
        starts = np.searchsorted(m_sorted, np.arange(n_mol))
        ends = np.r_[starts[1:], len(m_sorted)]

        # 1. Encode all unique shortlisted SMILES once (graph + FP5286)
        self._ensure_smiles_encoded(smiles_short)

        if not per_candidate_formula:
            # Resolve neutral parent formula per molecule (exact match to eval_w13c1_dev04.py)
            resolved_formulas: dict[int, str] = {}
            for mi in range(n_mol):
                if mol_formulas is not None and mol_formulas.get(mi):
                    resolved_formulas[mi] = str(mol_formulas[mi])
                    continue
                a, b = int(starts[mi]), int(ends[mi])
                if a < b:
                    for pos in order[a:b]:
                        smi = smiles_short[int(pos)]
                        if not smi:
                            continue
                        form = self._get_smiles_formula(smi)
                        if form:
                            resolved_formulas[mi] = form
                            break

            # 2. Encode all query spectra
            spec_enc_by_mol = self.encode_molecule_spectra(
                mol_spectra, resolved_formulas, infer_missing_adduct=infer_missing_adduct,
                adduct_weights_table=adduct_weights_table, unknown_adduct_weight=unknown_adduct_weight,
            )

            # 3. Score candidates per molecule
            with torch.inference_mode():
                for mi in range(n_mol):
                    s_enc = spec_enc_by_mol.get(mi)
                    a, b = int(starts[mi]), int(ends[mi])
                    if s_enc is None or a >= b:
                        continue
                    idx = order[a:b]
                    ok_pos: list[int] = []
                    cached_items: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                    for pos in idx:
                        item = self._smi_cache.get(smiles_short[int(pos)])
                        if item is not None:
                            ok_pos.append(int(pos))
                            cached_items.append(item)
                    if not ok_pos:
                        continue

                    h2_vals, h1_vals = self._score_cached_items(s_enc, cached_items)
                    ok_arr = np.asarray(ok_pos, dtype=np.int64)
                    h2[ok_arr] = h2_vals
                    h1_bce[ok_arr] = h1_vals
                    z_h2[idx] = _zscore_1d(h2[idx])
                    z_h1_bce[idx] = _zscore_1d(h1_bce[idx])
        else:
            # Per-candidate neutral formula grouping: encode (mi, F_k) once per unique formula F_k
            mol_form_groups: dict[int, dict[str, tuple[list[int], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]]] = {}
            unique_pairs: list[tuple[int, str]] = []
            for mi in range(n_mol):
                a, b = int(starts[mi]), int(ends[mi])
                if a >= b or not mol_spectra.get(mi):
                    continue
                fallback_form = str(mol_formulas[mi]) if (mol_formulas is not None and mol_formulas.get(mi)) else ""
                groups: dict[str, tuple[list[int], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]] = {}
                for pos in order[a:b]:
                    smi = smiles_short[int(pos)]
                    item = self._smi_cache.get(smi)
                    if item is None:
                        continue
                    form = self._get_smiles_formula(smi, neutralize=True) or fallback_form
                    if form not in groups:
                        groups[form] = ([], [])
                        unique_pairs.append((mi, form))
                    groups[form][0].append(int(pos))
                    groups[form][1].append(item)
                if groups:
                    mol_form_groups[mi] = groups

            spec_enc_by_pair = self._encode_spec_pairs(
                mol_spectra, unique_pairs, infer_missing_adduct=infer_missing_adduct,
                adduct_weights_table=adduct_weights_table, unknown_adduct_weight=unknown_adduct_weight,
            )

            with torch.inference_mode():
                for mi, groups in mol_form_groups.items():
                    a, b = int(starts[mi]), int(ends[mi])
                    idx = order[a:b]
                    scored_any = False
                    for form, (grp_pos, grp_items) in groups.items():
                        s_enc = spec_enc_by_pair.get((mi, form))
                        if s_enc is None or not grp_pos:
                            continue
                        h2_vals, h1_vals = self._score_cached_items(s_enc, grp_items)
                        grp_arr = np.asarray(grp_pos, dtype=np.int64)
                        h2[grp_arr] = h2_vals
                        h1_bce[grp_arr] = h1_vals
                        scored_any = True
                    if scored_any:
                        z_h2[idx] = _zscore_1d(h2[idx])
                        z_h1_bce[idx] = _zscore_1d(h1_bce[idx])

        return {
            "h2": h2,
            "h1_bce": h1_bce,
            "z_h2": z_h2,
            "z_h1_bce": z_h1_bce,
        }


def combine_multiseed_zscores(
    raw_list: Sequence[Mapping[str, np.ndarray]],
    mol_short: np.ndarray,
    n_mol: int,
) -> dict[str, np.ndarray]:
    """Per-query z-score-calibrate and average multiple W13-C1 checkpoint outputs.

    Guarantees exact scale invariance across checkpoints whose raw score spreads differ
    by >1.25x (AGENTS.md), and bit-exact identity for a single checkpoint or identical
    duplicate checkpoints.
    """
    if not raw_list:
        raise ValueError("combine_multiseed_zscores requires at least one checkpoint output")
    if len(raw_list) == 1:
        return {k: np.asarray(v, dtype=np.float64) for k, v in raw_list[0].items()}

    n_cand = len(raw_list[0]["h2"])
    z_h2_sum = np.zeros(n_cand, dtype=np.float64)
    z_h1_sum = np.zeros(n_cand, dtype=np.float64)
    cnt_h2 = np.zeros(n_cand, dtype=np.int32)
    cnt_h1 = np.zeros(n_cand, dtype=np.int32)

    order = np.argsort(mol_short, kind="mergesort")
    m_sorted = mol_short[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]

    for raw_c in raw_list:
        h2_c = np.asarray(raw_c["h2"], dtype=np.float64)
        h1_c = np.asarray(raw_c["h1_bce"], dtype=np.float64)
        for mi in range(n_mol):
            a, b = int(starts[mi]), int(ends[mi])
            if b <= a:
                continue
            idx = order[a:b]
            f2 = np.isfinite(h2_c[idx])
            if f2.any():
                z_h2_sum[idx[f2]] += _zscore_1d(h2_c[idx])[f2]
                cnt_h2[idx[f2]] += 1
            f1 = np.isfinite(h1_c[idx])
            if f1.any():
                z_h1_sum[idx[f1]] += _zscore_1d(h1_c[idx])[f1]
                cnt_h1[idx[f1]] += 1

    h2_avg = np.full(n_cand, np.nan, dtype=np.float64)
    h1_avg = np.full(n_cand, np.nan, dtype=np.float64)
    m2 = cnt_h2 > 0
    m1 = cnt_h1 > 0
    h2_avg[m2] = z_h2_sum[m2] / cnt_h2[m2]
    h1_avg[m1] = z_h1_sum[m1] / cnt_h1[m1]

    z_h2_out = np.zeros(n_cand, dtype=np.float64)
    z_h1_out = np.zeros(n_cand, dtype=np.float64)
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b <= a:
            continue
        idx = order[a:b]
        if np.isfinite(h2_avg[idx]).any():
            z_h2_out[idx] = _zscore_1d(h2_avg[idx])
        if np.isfinite(h1_avg[idx]).any():
            z_h1_out[idx] = _zscore_1d(h1_avg[idx])

    return {
        "h2": h2_avg,
        "h1_bce": h1_avg,
        "z_h2": z_h2_out,
        "z_h1_bce": z_h1_out,
    }


def score_and_blend_shortlist(
    *,
    ckpt_path: str | Path,
    extra_ckpt_paths: Sequence[str | Path] | None = None,
    weight: float,
    h1_frac: float,
    sp_base: np.ndarray,
    mol_short: np.ndarray,
    smiles_short: Sequence[str],
    mol_spectra: Mapping[int, Sequence[Mapping[str, Any]]],
    n_mol: int,
    mol_formulas: Mapping[int, str] | None = None,
    per_candidate_formula: bool = False,
    infer_missing_adduct: bool = False,
    adduct_weights_table: str | dict | None = None,
    unknown_adduct_weight: float | None = None,
    cond_weight_mode: str = "uniform",
    weight_pubchem: float | None = None,
    base_score: np.ndarray | None = None,
    is_pubchem_only: np.ndarray | None = None,
    device: str | torch.device | None = None,
    model_cache: dict[str, Any] | None = None,
    log: Callable[[str], None] = print,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """End-to-end helper: score shortlisted candidates and apply exact variance-locked blend."""
    t0 = time.time()
    w = float(weight)
    hf = float(h1_frac)
    mode = str(cond_weight_mode or "uniform").strip()
    w_pub = float(weight_pubchem) if weight_pubchem is not None else w
    ckpt = Path(ckpt_path)
    is_noop = (w == 0.0) if mode == "uniform" else (w == 0.0 and w_pub == 0.0)
    if is_noop:
        sp_new, blend_stats = apply_variance_locked_blend(
            sp_base,
            np.zeros(len(sp_base), dtype=np.float64),
            np.zeros(len(sp_base), dtype=np.float64),
            mol_short,
            n_mol,
            weight=0.0,
            h1_frac=hf,
        )
        info = {
            "path": str(ckpt.resolve()) if ckpt.exists() else str(ckpt),
            "sha256": sha256_file(ckpt) if ckpt.is_file() else None,
            "weight": 0.0,
            "h1_frac": hf,
            "per_candidate_formula": bool(per_candidate_formula),
            "infer_missing_adduct": bool(infer_missing_adduct),
            "cond_weight_mode": mode,
            "weight_pubchem": weight_pubchem,
            "noop": True,
            "seconds": round(time.time() - t0, 3),
            "blend": blend_stats,
        }
        return sp_new, {}, info

    extra_ckpts = [Path(p) for p in (extra_ckpt_paths or ()) if str(p).strip()]
    all_ckpts = [ckpt, *extra_ckpts]
    from pipeline.multi_gpu import available_cuda_devices, run_parallel_on_devices

    dev_str = str(device) if isinstance(device, torch.device) else device
    devices = available_cuda_devices(dev_str)
    if len(all_ckpts) >= 2 and len(devices) >= 2:
        def _score_one_ckpt(d: str, cp: Path) -> tuple[dict[str, np.ndarray], int, str, str]:
            sc = SubformulaRankerScorer(cp, device=d)
            try:
                r = sc.score_shortlist(
                    mol_short=mol_short,
                    smiles_short=smiles_short,
                    mol_spectra=mol_spectra,
                    n_mol=n_mol,
                    mol_formulas=mol_formulas,
                    per_candidate_formula=per_candidate_formula,
                    infer_missing_adduct=infer_missing_adduct,
                    adduct_weights_table=adduct_weights_table,
                    unknown_adduct_weight=unknown_adduct_weight,
                )
                return r, len(sc._smi_cache), str(sc.device), (str(sc.amp_dtype) if sc.amp_dtype is not None else "float32")
            finally:
                del sc

        scored = run_parallel_on_devices(devices, _score_one_ckpt, all_ckpts)
        raw_list = [x[0] for x in scored]
        n_unique = scored[0][1]
        scorer_dev = scored[0][2]
        scorer_amp = scored[0][3]
        raw = combine_multiseed_zscores(raw_list, mol_short, n_mol)
    else:
        scorer = SubformulaRankerScorer(ckpt, device=device)
        raw = scorer.score_shortlist(
            mol_short=mol_short,
            smiles_short=smiles_short,
            mol_spectra=mol_spectra,
            n_mol=n_mol,
            mol_formulas=mol_formulas,
            per_candidate_formula=per_candidate_formula,
            infer_missing_adduct=infer_missing_adduct,
            adduct_weights_table=adduct_weights_table,
            unknown_adduct_weight=unknown_adduct_weight,
        )
        n_unique = len(scorer._smi_cache)
        scorer_dev = str(scorer.device)
        scorer_amp = str(scorer.amp_dtype) if scorer.amp_dtype is not None else "float32"
        if extra_ckpts:
            raw_list = [raw]
            del scorer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            for e_ckpt in extra_ckpts:
                e_scorer = SubformulaRankerScorer(e_ckpt, device=device)
                raw_list.append(
                    e_scorer.score_shortlist(
                        mol_short=mol_short,
                        smiles_short=smiles_short,
                        mol_spectra=mol_spectra,
                        n_mol=n_mol,
                        mol_formulas=mol_formulas,
                        per_candidate_formula=per_candidate_formula,
                        infer_missing_adduct=infer_missing_adduct,
                        adduct_weights_table=adduct_weights_table,
                        unknown_adduct_weight=unknown_adduct_weight,
                    )
                )
                del e_scorer
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            raw = combine_multiseed_zscores(raw_list, mol_short, n_mol)
        elif model_cache is not None:
            if scorer.device.type == "cuda":
                scorer.model.to("cpu")
                scorer.device = torch.device("cpu")
                torch.cuda.empty_cache()
            model_cache["w13c1_scorer"] = scorer
    if mode == "uniform":
        sp_new, blend_stats = apply_variance_locked_blend(
            sp_base,
            raw["z_h2"],
            raw["z_h1_bce"],
            mol_short,
            n_mol,
            weight=w,
            h1_frac=hf,
        )
    else:
        from pipeline.subformula_ranker.conditional_blend import apply_conditional_variance_locked_blend

        sp_new, blend_stats = apply_conditional_variance_locked_blend(
            sp_base,
            raw["z_h2"],
            raw["z_h1_bce"],
            mol_short,
            n_mol,
            base_score=base_score,
            is_pubchem_only=is_pubchem_only,
            mode=mode,
            w_base=w,
            w_pub=w_pub,
            h1_frac=hf,
        )
    secs = round(time.time() - t0, 2)
    n_scored = int(np.isfinite(raw["h2"]).sum())
    info = {
        "path": str(ckpt.resolve()),
        "sha256": sha256_file(ckpt),
        **({
            "n_checkpoints": 1 + len(extra_ckpts),
            "extra_paths": [str(p.resolve()) for p in extra_ckpts],
            "extra_sha256s": [sha256_file(p) for p in extra_ckpts],
        } if extra_ckpts else {}),
        "device": scorer_dev,
        "amp_dtype": scorer_amp,
        "weight": w,
        "h1_frac": hf,
        "per_candidate_formula": bool(per_candidate_formula),
        "infer_missing_adduct": bool(infer_missing_adduct),
        "cond_weight_mode": mode,
        "weight_pubchem": w_pub if mode != "uniform" else None,
        "unique_smiles": n_unique,
        "candidates_scored": n_scored,
        "candidates_total": len(smiles_short),
        "seconds": secs,
        "blend": blend_stats,
    }
    mode_tag = f", mode={mode}, w_pub={w_pub:.3f}" if mode != "uniform" else ""
    ens_tag = f", n_ckpts={1 + len(extra_ckpts)}" if extra_ckpts else ""
    log(
        f"  Subformula-Ranker W13-C1 (w={w:.3f}{mode_tag}{ens_tag}, h1_frac={hf:.2f}, "
        f"pcf={bool(per_candidate_formula)}, ima={bool(infer_missing_adduct)}, dev={scorer_dev}): "
        f"scored {n_scored:,}/{len(smiles_short):,} ({n_unique:,} unique SMILES), "
        f"blended {blend_stats['molecules_blended']:,} mols "
        f"(stdR={blend_stats['mean_std_ratio']:.6f}) in {secs} s"
    )
    return sp_new, raw, info


def _prepare_stage_subformula_inputs(
    *,
    candidates_dir: Path,
    spectra_path: Path,
    molecules: list[str],
    mol: np.ndarray,
    rows: np.ndarray,
    short: np.ndarray | None,
    read_spectra_fn: Callable[..., dict[str, Any]],
    smiles_loader: Callable[[Path, np.ndarray], np.ndarray],
) -> tuple[np.ndarray, list[str], dict[int, list[dict[str, Any]]]]:
    """Load shortlist SMILES and per-molecule spectrum dicts for stage-level Subformula-Ranker scoring."""
    sfr_short = short if short is not None else np.arange(len(mol), dtype=np.int64)
    sfr_rows = rows[sfr_short]
    sfr_order = np.argsort(sfr_rows, kind="mergesort")
    sfr_smiles = np.empty(len(sfr_short), dtype=object)
    sfr_smiles[sfr_order] = smiles_loader(candidates_dir / "candidates.parquet", sfr_rows[sfr_order])

    sfr_spec = read_spectra_fn(spectra_path, molecules, ranker_columns=True)
    mol_spectra: dict[int, list[dict[str, Any]]] = {}
    s_off = sfr_spec["off"]
    energies = sfr_spec.get("energies")
    polarities = sfr_spec.get("polarity")
    for si in range(len(sfr_spec["mol"])):
        mi = int(sfr_spec["mol"][si])
        a0, a1 = int(s_off[si]), int(s_off[si + 1])
        adduct_str = str(sfr_spec["adduct"][si])
        if polarities is not None and polarities[si] is not None:
            pol_val: str | None = str(polarities[si])
        elif adduct_str.endswith("+"):
            pol_val = "positive"
        elif adduct_str.endswith("-"):
            pol_val = "negative"
        else:
            pol_val = None
        mol_spectra.setdefault(mi, []).append({
            "mzs": sfr_spec["mz"][a0:a1],
            "intensities": sfr_spec["it"][a0:a1],
            "precursor_mz": float(sfr_spec["precursor_mz"][si]),
            "adduct": adduct_str,
            "polarity": pol_val,
            "collision_energy_ev": energies[si] if energies is not None else None,
        })
    return sfr_short, [str(x or "") for x in sfr_smiles.tolist()], mol_spectra


def score_stage_subformula_ranker_channel(
    *,
    ckpt_path: str | Path,
    extra_ckpt_paths: Sequence[str | Path] | None = None,
    candidates_dir: Path,
    spectra_path: Path,
    molecules: list[str],
    mol: np.ndarray,
    rows: np.ndarray,
    short: np.ndarray,
    n_mol: int,
    read_spectra_fn: Callable[..., dict[str, Any]],
    smiles_loader: Callable[[Path, np.ndarray], np.ndarray],
    per_candidate_formula: bool = False,
    infer_missing_adduct: bool = False,
    adduct_weights_table: str | dict | None = None,
    unknown_adduct_weight: float | None = None,
    device: str | torch.device | None = None,
    model_cache: dict[str, Any] | None = None,
    log: Callable[[str], None] = print,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], float]:
    """Score raw single-checkpoint shortlist Subformula-Ranker (`h2`, `h1_bce`) channel for routing into `combiner_v2`.

    Uses pure Head-2 (`h2`) raw logits on the configured `combiner_v2` scale; `extra_ckpt_paths`
    is unsupported and raises `ValueError`.
    """
    t0 = time.time()
    ckpt = Path(ckpt_path)
    extra_ckpts = [Path(p) for p in (extra_ckpt_paths or ()) if str(p).strip()]
    if extra_ckpts:
        raise ValueError(
            "score_stage_subformula_ranker_channel uses raw single-checkpoint Head-2 logits for combiner_v2; "
            "extra_ckpt_paths is not supported"
        )
    sfr_short, smiles_short, mol_spectra = _prepare_stage_subformula_inputs(
        candidates_dir=candidates_dir,
        spectra_path=spectra_path,
        molecules=molecules,
        mol=mol,
        rows=rows,
        short=short,
        read_spectra_fn=read_spectra_fn,
        smiles_loader=smiles_loader,
    )
    mol_short = mol[sfr_short]
    scorer = SubformulaRankerScorer(ckpt, device=device)
    raw = scorer.score_shortlist(
        mol_short=mol_short,
        smiles_short=smiles_short,
        mol_spectra=mol_spectra,
        n_mol=n_mol,
        per_candidate_formula=per_candidate_formula,
        infer_missing_adduct=infer_missing_adduct,
        adduct_weights_table=adduct_weights_table,
        unknown_adduct_weight=unknown_adduct_weight,
    )
    n_unique = len(scorer._smi_cache)
    scorer_dev = str(scorer.device)
    scorer_amp = str(scorer.amp_dtype) if scorer.amp_dtype is not None else "float32"
    if model_cache is not None:
        if scorer.device.type == "cuda":
            scorer.model.to("cpu")
            scorer.device = torch.device("cpu")
        model_cache["w13c1_scorer"] = scorer
    del scorer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    raw_h2 = np.asarray(raw["h2"], dtype=np.float64)
    raw_h1 = np.asarray(raw["h1_bce"], dtype=np.float64)
    secs = round(time.time() - t0, 2)
    n_scored = int(np.isfinite(raw_h2).sum())
    info = {
        "path": str(ckpt.resolve()),
        "sha256": sha256_file(ckpt),
        "device": scorer_dev,
        "amp_dtype": scorer_amp,
        "routed_to_combiner_v2": True,
        "head": "h2",
        "h1_frac": 0.0,
        "per_candidate_formula": bool(per_candidate_formula),
        "infer_missing_adduct": bool(infer_missing_adduct),
        "unique_smiles": n_unique,
        "candidates_scored": n_scored,
        "candidates_total": len(smiles_short),
        "seconds": secs,
    }
    log(
        f"  Subformula-Ranker -> combiner_v2 (head=h2, pcf={bool(per_candidate_formula)}, "
        f"ima={bool(infer_missing_adduct)}, dev={scorer_dev}): "
        f"scored {n_scored:,}/{len(smiles_short):,} ({n_unique:,} unique SMILES) in {secs} s"
    )
    return raw_h2, raw_h1, info, secs


def apply_stage_subformula_ranker(
    *,
    ckpt_path: str | Path,
    extra_ckpt_paths: Sequence[str | Path] | None = None,
    weight: float,
    h1_frac: float,
    candidates_dir: Path,
    spectra_path: Path,
    molecules: list[str],
    mol: np.ndarray,
    rows: np.ndarray,
    short: np.ndarray | None,
    n_mol: int,
    prior: np.ndarray,
    s: dict[str, Any],
    cv2_out: dict[str, Any],
    read_spectra_fn: Callable[..., dict[str, Any]],
    smiles_loader: Callable[[Path, np.ndarray], np.ndarray],
    ann: np.ndarray | None = None,
    per_candidate_formula: bool = False,
    infer_missing_adduct: bool = False,
    adduct_weights_table: str | dict | None = None,
    unknown_adduct_weight: float | None = None,
    cond_weight_mode: str = "uniform",
    weight_pubchem: float | None = None,
    model_cache: dict[str, Any] | None = None,
    log: Callable[[str], None] = print,
) -> tuple[dict[str, Any], float]:
    """Run W13-C1 Subformula-Ranker inside `isomer_rank/stage.py` with exact `0%` prior shrinkage."""
    t0 = time.time()
    if model_cache is None:
        from pipeline.isomer_rank.fusion import get_active_mass_vnp_cache

        model_cache = get_active_mass_vnp_cache()
    sfr_short, smiles_short, mol_spectra = _prepare_stage_subformula_inputs(
        candidates_dir=candidates_dir,
        spectra_path=spectra_path,
        molecules=molecules,
        mol=mol,
        rows=rows,
        short=short,
        read_spectra_fn=read_spectra_fn,
        smiles_loader=smiles_loader,
    )

    has_cv2_sp = ("new_sp_short" in cv2_out) and (short is not None)
    if has_cv2_sp:
        sp_base_sl = np.asarray(cv2_out["new_sp_short"], dtype=np.float64)
    else:
        formula_sl = (
            np.nan_to_num(s["formula"][sfr_short], nan=0.0)
            if s.get("formula") is not None
            else np.zeros(len(sfr_short), dtype=np.float64)
        )
        prior_sl = np.nan_to_num(prior[sfr_short], nan=0.0)
        sp_base_sl = np.nan_to_num(s["score"][sfr_short], nan=0.0) - prior_sl - formula_sl

    base_score_sl = np.asarray(s["score"][sfr_short], dtype=np.float64)
    is_pub_sl = (~np.asarray(ann[sfr_short], dtype=bool)) if ann is not None else None

    from pipeline.isomer_rank.contrastive import lse_v1_params

    mp = lse_v1_params(s.get("_multispec_pool_mode"))
    eff_adduct_weights = adduct_weights_table if adduct_weights_table is not None else mp["adduct_weights"]
    eff_unknown_aw = (
        unknown_adduct_weight
        if unknown_adduct_weight is not None
        else (mp["unknown_adduct_weight"] if mp["active"] else None)
    )
    sp_new_sl, raw_sfr, info = score_and_blend_shortlist(
        ckpt_path=ckpt_path,
        extra_ckpt_paths=extra_ckpt_paths,
        weight=weight,
        h1_frac=h1_frac,
        sp_base=sp_base_sl,
        mol_short=mol[sfr_short],
        smiles_short=smiles_short,
        mol_spectra=mol_spectra,
        n_mol=n_mol,
        per_candidate_formula=per_candidate_formula,
        infer_missing_adduct=infer_missing_adduct,
        adduct_weights_table=eff_adduct_weights,
        unknown_adduct_weight=eff_unknown_aw,
        cond_weight_mode=cond_weight_mode,
        weight_pubchem=weight_pubchem,
        base_score=base_score_sl,
        is_pubchem_only=is_pub_sl,
        model_cache=model_cache,
        log=log,
    )
    new_total = s["score"].copy()
    if has_cv2_sp:
        new_total[sfr_short] = new_total[sfr_short] + (sp_new_sl - sp_base_sl)
        cv2_out["new_sp_short"] = sp_new_sl
        if getattr(sys.modules.get("pipeline.isomer_rank.fusion"), "C3_KEEP_SP_BASE", False):  # c3_placer on only
            s["w13c1_sp_base_short"] = sp_base_sl  # the combiner_v2 sp before this blend (read only by c3_placer)
    else:
        new_total[sfr_short] = prior_sl + formula_sl + sp_new_sl
    s["score"] = new_total
    if raw_sfr:
        h2_full = np.full(len(mol), np.nan, dtype=np.float64)
        h1_full = np.full(len(mol), np.nan, dtype=np.float64)
        h2_full[sfr_short] = np.asarray(raw_sfr["h2"], dtype=np.float64)
        h1_full[sfr_short] = np.asarray(raw_sfr["h1_bce"], dtype=np.float64)
        s["w13c1_h2"] = h2_full
        s["w13c1_h1_bce"] = h1_full
    return info, round(time.time() - t0, 2)
