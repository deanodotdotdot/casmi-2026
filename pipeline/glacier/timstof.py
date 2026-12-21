"""Extended GLACIER model and loader for timsTOF fine-tuning (Stage 1: peak-height part).

Keeps the seven archived model files in pipeline/glacier/ (_model.py, _features.py, _decoder.py,
_graphormer.py, _dag.py, _chem.py, _nn.py) and pipeline/glacier/__init__.py untouched so existing
pipeline parity tests remain green while providing a Kaggle-ready vendored loader (torch, numpy,
scipy, RDKit only) for both the published checkpoint and fine-tuned timsTOF checkpoints.

Architectural extensions over CheckpointGLACIER (pipeline/docs/simulator-timstof.md):
- 3-class instrument conditioning (`Orbitrap`, `QTOF`, `timsTOF`) concatenated directly into
  `token_mapper` inside `inten_calculation()`, with the new columns zero-initialized at step 0
  while the frozen `root_module` always receives `"QTOF"` for `timsTOF` spectra.
- Optional neutral-loss outputs (`output_map_ext`, e.g., `losses=("H2O", "2H2O")` for Arm 2),
  gated by a zero-initialized non-negative tanh gate (`output_ext_gate`) so step 0 matches the
  published checkpoint bit-for-bit on merged spectra and positive rows while passing clean,
  non-vanishing gradients from step 1.
- Optional dedicated intensity encoder (`own_encoder=True` for Arm 3): `inten_root_module` is
  copied from `root_module` with one zero-initialized `is_timstof` input column in `atom_encoder`,
  so `root_module` stays frozen on `"QTOF"` while `inten_root_module` trains with `timsTOF`
  and preserves bit-for-bit step-0 parity.
- Fixes zero-mass ghost peaks (`valid_pos` requires `fragment_mass > 0`), avoids `float64`
  autograd promotion of intensities in `spectrum_rows()`, supports optional precomputed fragment
  bitmasks, and provides `valid_candidate_masses()` for Stage 0 fixed-fragment diagnostics.
"""
from __future__ import annotations

import copy
import math
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _chem as common
from . import _nn as nn_utils
from . import Simulation, merge_rows
from ._chem import AtomTable, normalize_smiles
from ._features import TreeProcessor
from ._model import CheckpointGLACIER

_C, _H, _O = (common.ELEMENT_TO_MASS[e] for e in ("C", "H", "O"))
# name: (mass_da, min_C, min_H, min_O required in fragment)
LOSSES: dict[str, tuple[float, int, int, int]] = {
    "H2O": (2 * _H + _O, 0, 2, 1),
    "2H2O": (4 * _H + 2 * _O, 0, 4, 2),
    "3H2O": (6 * _H + 3 * _O, 0, 6, 3),
    "CO": (_C + _O, 1, 0, 1),
    "CO2": (_C + 2 * _O, 1, 0, 2),
    "H2O+CO": (_C + 2 * _H + 2 * _O, 1, 2, 2),
    "CH2O": (_C + 2 * _H + _O, 1, 2, 1),
    "C2H2O": (2 * _C + 2 * _H + _O, 2, 2, 1),
    "CH4O": (_C + 4 * _H + _O, 1, 4, 1),
}
_EL = {e: i for i, e in enumerate(common.VALID_ELEMENTS)}

INTEN_INSTRUMENTS: tuple[str, ...] = ("Orbitrap", "QTOF", "timsTOF")
ROOT_INSTRUMENT_MAP: dict[str, str] = {
    "Orbitrap": "Orbitrap",
    "QTOF": "QTOF",
    "timsTOF": "QTOF",
    "IT-FT": "IT-FT",
    "Unknown": "Unknown",
}
ADDUCT_ALIASES: dict[str, str] = {
    "[M+CH2O2-H]-": "[M+CHO2]-",
    "[M+HCOO]-": "[M+CHO2]-",
    "[M+FA-H]-": "[M+CHO2]-",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M-2H2O+H]+": "[M+H-2H2O]+",
    "[M-H4O2+H]+": "[M+H-2H2O]+",
    "[M+H3N+H]+": "[M+NH4]+",
}
PROTONATED_FRAGMENT_ADDUCTS: frozenset[str] = frozenset({
    "[M+H]+",
    "[M+NH4]+",
    "[M+H3N+H]+",
    "[M-H2O+H]+",
    "[M+H-H2O]+",
    "[M-2H2O+H]+",
    "[M+H-2H2O]+",
    "[M-H4O2+H]+",
})
POSITIVE_ADDUCTS: tuple[str, ...] = ("[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+H-2H2O]+", "[M+Na]+", "[M+K]+")
NEGATIVE_ADDUCTS: tuple[str, ...] = ("[M-H]-", "[M+CH2O2-H]-", "[M+CHO2]-", "[M+Cl]-", "[M-H2O-H]-")
SUPPORTED_ADDUCTS: tuple[str, ...] = POSITIVE_ADDUCTS + NEGATIVE_ADDUCTS
MAX_DEGREE = 8  # Graphormer degree_encoder embedding size (valid heavy-atom degrees: 0..MAX_DEGREE-1)
MIN_HEAVY_ATOMS = 3  # breakpoint_inference topk up to MAX_TREE_DEPTH=3 requires >= 3 heavy atoms
FORMATE_ANION_MZ = 44.998201  # HCOO- monoisotopic m/z
CHLORIDE_ANION_MZ = 34.969402  # 35Cl- monoisotopic m/z
FORMATE_ADDUCT_IDX = int(common.ion2onehot_pos["[M+CHO2]-"])
CHLORIDE_ADDUCT_IDX = int(common.ion2onehot_pos["[M+Cl]-"])
WATER_LOSS_ADDUCT_IDX = int(common.ion2onehot_pos["[M-H2O+H]+"])
TWO_WATER_LOSS_ADDUCT_IDX = int(common.ion2onehot_pos["[M+H-2H2O]+"])
SODIUM_ADDUCT_IDX = int(common.ion2onehot_pos["[M+Na]+"])
POTASSIUM_ADDUCT_IDX = int(common.ion2onehot_pos["[M+K]+"])
NH4_ADDUCT_IDX = int(common.ion2onehot_pos["[M+NH4]+"])
PROTON_SHIFT = float(common.ion2mass["[M+H]+"])
SODIUM_SHIFT = float(common.ion2mass["[M+Na]+"])
POTASSIUM_SHIFT = float(common.ion2mass["[M+K]+"])
NH4_SHIFT = float(common.ion2mass["[M+NH4]+"])
WATER_LOSS_PREC_SHIFT = float(common.ion2mass["[M-H2O+H]+"])
TWO_WATER_LOSS_PREC_SHIFT = float(common.ion2mass["[M+H-2H2O]+"])
POS_ADDUCT_CHANNEL_COUNT = 3  # [F+Na]+ (Na), [F+H]+ metal-loss (Na/K), [F+K]+/[F+NH4]+/[F+H-H2O]+ specialist
POS_ADDUCT_ION_COUNT = 5  # intact [M+Na]+, [M+K]+, [M+NH4]+, [M-H2O+H]+, [M-2H2O+H]+
POS_V3_SUPPORTED_ADDUCTS: tuple[str, ...] = ("[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+")
NEG_V3_SUPPORTED_ADDUCTS: tuple[str, ...] = ("[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-")
VALID_GATE_TYPES: tuple[str, ...] = ("tanh", "softplus")
GATE_PARAM_NAMES: frozenset[str] = frozenset({
    "output_ext_gate",
    "output_cl_gate",
    "adduct_ion_gate",
    "output_pos_adduct_gate",
    "pos_adduct_ion_gate",
})
CONDITIONING_PARAMS: tuple[str, ...] = (
    "adduct_embedder",
    "instrument_embedder",
    "collision_embed_merged",
)


def normalize_glacier_adduct(adduct: str) -> str:
    """Map canonical pipeline adduct spellings (e.g. '[M+CH2O2-H]-') to GLACIER's _chem.py vocabulary."""
    mapped = ADDUCT_ALIASES.get(adduct, adduct)
    if mapped not in common.ion2onehot_pos or mapped not in common.ion2mass:
        raise ValueError(f"unsupported GLACIER adduct {adduct!r}")
    return mapped


def simulable_smiles(
    smiles: str,
    adduct: str = "[M+H]+",
    max_degree: int = MAX_DEGREE,
    min_atoms: int = MIN_HEAVY_ATOMS,
) -> str | None:
    """Return canonical GLACIER SMILES if `smiles` is safe to run through Graphormer/GLACIER on CUDA and CPU, else None.

    Prevents unrecoverable CUDA device-side asserts and batch crashes from:
    - unparsable SMILES, unsupported elements, or > MAX_HEAVY_ATOMS (100) heavy atoms (`normalize_smiles`);
    - molecules with fewer than `min_atoms` heavy atoms or 0 covalent bonds (`breakpoint_inference` / `breakpoints_to_patterns`);
    - atoms whose heavy-atom degree is outside `[0, max_degree)` (`degree_encoder = nn.Embedding(8, ...)`, e.g. ferrocene);
    - structures RDKit cannot kekulize (`AtomTable`).
    (Zero-H molecules under negative adducts are safe on GPU: Mode 1 `[F]-.` requires 0 H and Mode 0 `[F-H]-` is
    masked per-fragment in `_compute_masses_and_valid()`.)
    """
    from rdkit import Chem

    normalize_glacier_adduct(adduct)
    canon = normalize_smiles(smiles)
    if canon is None:
        return None
    mol = Chem.MolFromSmiles(canon)
    if mol is None:
        return None
    n_atoms = mol.GetNumAtoms()
    if n_atoms < int(min_atoms) or n_atoms > common.MAX_HEAVY_ATOMS or mol.GetNumBonds() < 1:
        return None
    deg_limit = int(max_degree)
    for atom in mol.GetAtoms():
        deg = atom.GetTotalDegree() - atom.GetTotalNumHs()
        if deg < 0 or deg >= deg_limit:
            return None
    try:
        Chem.Kekulize(Chem.Mol(mol), clearAromaticFlags=True)
    except Exception:  # noqa: BLE001
        return None
    return canon


def validate_batch_indices(batch: dict, model: nn.Module) -> None:
    """Validate integer embedding indices on CPU before moving a batch to CUDA (prevents fatal CUDA device-side asserts)."""
    gi = batch.get("unique_graphormer") or batch["graphormer"]
    encoders = [model.root_module]
    if getattr(model, "own_encoder", False) and hasattr(model, "inten_root_module"):
        encoders.append(model.inten_root_module)
    deg_limit = min(int(enc.graph_node_feature.degree_encoder.num_embeddings) for enc in encoders)
    sp_limit = min(int(enc.graph_attn_bias.spatial_pos_encoder.num_embeddings) for enc in encoders)
    deg = gi["degree"]
    if deg.numel() > 0:
        dmin, dmax = int(deg.min().item()), int(deg.max().item())
        if dmin < 0 or dmax >= deg_limit:
            raise ValueError(f"heavy-atom degree index out of range [{dmin}, {dmax}] for degree_encoder size {deg_limit}")
    sp = gi["spatial_pos"]
    if sp.numel() > 0:
        smin, smax = int(sp.min().item()), int(sp.max().item())
        if smin < 0 or smax >= sp_limit:
            raise ValueError(f"spatial_pos index out of range [{smin}, {smax}] for spatial_pos_encoder size {sp_limit}")
    add = batch["adducts"].long()
    if add.numel() > 0 and (int(add.min().item()) < 0 or int(add.max().item()) >= model.adduct_embedder.shape[0]):
        raise ValueError("adduct index out of range for adduct_embedder")
    inst = batch["instruments"].long()
    if inst.numel() > 0 and (int(inst.min().item()) < 0 or int(inst.max().item()) >= model.instrument_embedder.shape[0]):
        raise ValueError("instrument index out of range for instrument_embedder")
    if getattr(model, "inten_instruments", None) and batch.get("inten_instruments") is not None:
        ii = batch["inten_instruments"].long()
        if ii.numel() > 0 and (int(ii.min().item()) < 0 or int(ii.max().item()) >= len(model.inten_instruments)):
            raise ValueError("inten_instruments index out of range")


INTENSITY_STAGE: tuple[str, ...] = (
    "inten_decoder",
    "inten_encoder",
    "inten_group_embed",
    "token_mapper",
    "output_map",
    "output_map_ext",
    "output_ext_gate",
    "output_map_cl",
    "output_cl_gate",
    "adduct_ion_head",
    "adduct_ion_gate",
    "output_map_pos_adduct",
    "output_pos_adduct_gate",
    "pos_adduct_ion_head",
    "pos_adduct_ion_gate",
    "inten_root_module",
)
FRAGMENT_STAGE: tuple[str, ...] = (
    "root_module",
    "formula_mapper",
    "fragment_decoder",
    "fragment_encoder",
    "frag_card_mapper",
)
EXT_INIT_BIAS = -4.0


class _NonnegTanh(torch.autograd.Function):
    """Forward: clamp(tanh(x), min=0). Exact 0 at x<=0; backward passes right subgradient sech^2(0)=1 when x<=0 and grad_out<0."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        t = torch.tanh(x)
        ctx.save_for_backward(x, t)
        return torch.clamp(t, min=0.0)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        x, t = ctx.saved_tensors
        sech2 = torch.where(x > 0, 1.0 - t * t, torch.ones_like(t))
        active = (x > 0) | ((x <= 0) & (grad_out < 0))
        return torch.where(active, grad_out * sech2, torch.zeros_like(grad_out))


class _NonnegSoftplus(torch.autograd.Function):
    """Non-saturating gate: softplus(x) - ln(2) for x > 0, exact 0 for x <= 0.

    Preserves exact 0.0 at x == 0 for step-0 parity with release GLACIER while keeping
    derivative sigmoid(x) in [0.5, 1.0) at arbitrarily large x (avoiding tanh saturation),
    and passes right subgradient 0.5 when x <= 0 and grad_out < 0.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        xf = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        pos = (F.softplus(xf) - math.log(2.0)).to(x.dtype)
        return torch.where(x > 0, pos.clamp(min=0.0), torch.zeros_like(x))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        xf = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        slope = torch.where(x > 0, torch.sigmoid(xf).to(grad_out.dtype), torch.full_like(grad_out, 0.5))
        active = (x > 0) | ((x <= 0) & (grad_out < 0))
        return torch.where(active, grad_out * slope, torch.zeros_like(grad_out))


def apply_nonneg_gate(x: torch.Tensor, gate_type: str = "tanh") -> torch.Tensor:
    """Evaluate a non-negative zero-at-origin gate (`'tanh'` or `'softplus'`)."""
    if gate_type == "tanh":
        return _NonnegTanh.apply(x)
    if gate_type == "softplus":
        return _NonnegSoftplus.apply(x)
    raise ValueError(f"unknown gate_type {gate_type!r}; expected one of {VALID_GATE_TYPES}")


def _expand_linear_in(layer: nn.Linear, extra_in: int) -> nn.Linear:
    """Return a new Linear with `extra_in` additional zero-initialized input columns."""
    new = nn.Linear(layer.in_features + extra_in, layer.out_features, bias=layer.bias is not None)
    with torch.no_grad():
        new.weight[:, : layer.in_features].copy_(layer.weight)
        new.weight[:, layer.in_features :].zero_()
        if layer.bias is not None:
            new.bias.copy_(layer.bias)
    return new


class TrainableGLACIER(CheckpointGLACIER):
    """GLACIER with trainable peak-height stage, `token_mapper` instrument conditioning, optional neutral-loss/adduct-ion outputs and own encoder."""

    def __init__(
        self,
        losses: tuple[str, ...] | list[str] = (),
        own_encoder: bool = False,
        inten_instruments: tuple[str, ...] | list[str] = INTEN_INSTRUMENTS,
        gate_type: str = "tanh",
        adduct_ion_channels: bool = False,
        cl_fragment_channel: bool | None = None,
        pos_adduct_channels: bool = False,
        supported_adducts: tuple[str, ...] | list[str] | None = None,
        **config,
    ):
        super().__init__(**config)
        self.config = dict(config)
        self.losses = tuple(losses)
        self.own_encoder = bool(own_encoder)
        self.inten_instruments = tuple(inten_instruments)
        if gate_type not in VALID_GATE_TYPES:
            raise ValueError(f"unknown gate_type {gate_type!r}; expected one of {VALID_GATE_TYPES}")
        self.gate_type = str(gate_type)
        self.adduct_ion_channels = bool(adduct_ion_channels)
        self.cl_fragment_channel = bool(
            self.adduct_ion_channels if cl_fragment_channel is None else (cl_fragment_channel and self.adduct_ion_channels)
        )
        self.pos_adduct_channels = bool(pos_adduct_channels)
        if supported_adducts is not None:
            self.supported_adducts = tuple(str(a) for a in supported_adducts)
        elif self.pos_adduct_channels:
            self.supported_adducts = POS_V3_SUPPORTED_ADDUCTS
        else:
            self.supported_adducts = ()
        self._inten_inst_to_idx = {name: i for i, name in enumerate(self.inten_instruments)}
        self._base_token_in = self.token_mapper.in_features

        for name in self.losses:
            if name not in LOSSES:
                raise ValueError(f"unknown loss {name!r}; expected one of {sorted(LOSSES)}")

        if self.inten_instruments:
            self.token_mapper = _expand_linear_in(self.token_mapper, len(self.inten_instruments))

        if self.losses:
            self.output_map_ext = nn.Linear(self.hidden_size, self.output_size * len(self.losses))
            self.output_ext_gate = nn.Parameter(torch.zeros(len(self.losses)))

        if self.adduct_ion_channels:
            if self.output_size < 2:
                raise ValueError(f"adduct_ion_channels requires output_size >= 2, got {self.output_size}")
            self.adduct_ion_head = nn.Linear(self.hidden_size, 2)
            self.adduct_ion_gate = nn.Parameter(torch.zeros(2))
            if self.cl_fragment_channel:
                self.output_map_cl = nn.Linear(self.hidden_size, self.output_size)
                self.output_cl_gate = nn.Parameter(torch.zeros(1))

        if self.pos_adduct_channels:
            if self.output_size < POS_ADDUCT_ION_COUNT:
                raise ValueError(
                    f"pos_adduct_channels requires output_size >= {POS_ADDUCT_ION_COUNT}, got {self.output_size}"
                )
            self.output_map_pos_adduct = nn.Linear(self.hidden_size, self.output_size * POS_ADDUCT_CHANNEL_COUNT)
            self.output_pos_adduct_gate = nn.Parameter(torch.zeros(POS_ADDUCT_CHANNEL_COUNT))
            self.pos_adduct_ion_head = nn.Linear(self.hidden_size, POS_ADDUCT_ION_COUNT)
            self.pos_adduct_ion_gate = nn.Parameter(torch.zeros(POS_ADDUCT_ION_COUNT))

        if self.own_encoder:
            self.inten_root_module = copy.deepcopy(self.root_module)
            self.inten_root_module.graph_node_feature.atom_encoder = _expand_linear_in(
                self.inten_root_module.graph_node_feature.atom_encoder, 1
            )

    @property
    def shifts(self) -> int:
        extra_neg = (2 if self.cl_fragment_channel else 1) if self.adduct_ion_channels else 0
        extra_pos = (POS_ADDUCT_CHANNEL_COUNT + 1) if self.pos_adduct_channels else 0
        return 2 + len(self.losses) + extra_neg + extra_pos

    def clamp_gates_(self) -> None:
        """Keep all learnable non-negative gate parameters at >= 0.0 after an optimizer step."""
        with torch.no_grad():
            if self.losses:
                self.output_ext_gate.data.clamp_(min=0.0)
            if self.adduct_ion_channels:
                self.adduct_ion_gate.data.clamp_(min=0.0)
                if self.cl_fragment_channel:
                    self.output_cl_gate.data.clamp_(min=0.0)
            if self.pos_adduct_channels:
                self.output_pos_adduct_gate.data.clamp_(min=0.0)
                self.pos_adduct_ion_gate.data.clamp_(min=0.0)

    def ext_gate_values(self) -> list[float]:
        """Return evaluated neutral-loss gate values matching `self.gate_type` (for logging)."""
        if not self.losses:
            return []
        with torch.no_grad():
            vals = apply_nonneg_gate(self.output_ext_gate.detach(), self.gate_type)
            return [round(float(x.item()), 4) for x in vals]

    def gate_summary(self) -> dict[str, list[float]]:
        """Return evaluated values for all active learnable gates."""
        out: dict[str, list[float]] = {"ext_gate": self.ext_gate_values()}
        if self.adduct_ion_channels:
            with torch.no_grad():
                ion_vals = apply_nonneg_gate(self.adduct_ion_gate.detach(), self.gate_type)
                out["adduct_ion_gate"] = [round(float(x.item()), 4) for x in ion_vals]
                if self.cl_fragment_channel:
                    cl_vals = apply_nonneg_gate(self.output_cl_gate.detach(), self.gate_type)
                    out["cl_frag_gate"] = [round(float(x.item()), 4) for x in cl_vals]
        if self.pos_adduct_channels:
            with torch.no_grad():
                pa_vals = apply_nonneg_gate(self.output_pos_adduct_gate.detach(), self.gate_type)
                out["pos_adduct_gate"] = [round(float(x.item()), 4) for x in pa_vals]
                pi_vals = apply_nonneg_gate(self.pos_adduct_ion_gate.detach(), self.gate_type)
                out["pos_adduct_ion_gate"] = [round(float(x.item()), 4) for x in pi_vals]
        return out

    # ------------------------------------------------------------------------------------------------ checkpoints
    @classmethod
    def from_release(
        cls,
        path: str | Path,
        losses: tuple[str, ...] | list[str] = (),
        own_encoder: bool = False,
        inten_instruments: tuple[str, ...] | list[str] = INTEN_INSTRUMENTS,
        gate_type: str = "tanh",
        adduct_ion_channels: bool = False,
        cl_fragment_channel: bool | None = None,
        pos_adduct_channels: bool = False,
        supported_adducts: tuple[str, ...] | list[str] | None = None,
    ) -> "TrainableGLACIER":
        """Initialize from the published release checkpoint with exact step-0 parity."""
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if not {"state_dict", "hyper_parameters"} <= set(ck):
            raise ValueError("expected a GLACIER checkpoint with state_dict and hyper_parameters")
        net = cls(
            losses=losses,
            own_encoder=own_encoder,
            inten_instruments=inten_instruments,
            gate_type=gate_type,
            adduct_ion_channels=adduct_ion_channels,
            cl_fragment_channel=cl_fragment_channel,
            pos_adduct_channels=pos_adduct_channels,
            supported_adducts=supported_adducts,
            **ck["hyper_parameters"],
        )
        sd = dict(ck["state_dict"])
        orig_tm_w = sd.pop("token_mapper.weight") if net.inten_instruments else None
        missing, unexpected = net.load_state_dict(sd, strict=False)
        allowed_prefixes = (
            "output_map_ext.",
            "inten_root_module.",
            "output_map_cl.",
            "adduct_ion_head.",
            "output_map_pos_adduct.",
            "pos_adduct_ion_head.",
        )
        allowed_exact = set(GATE_PARAM_NAMES)
        if net.inten_instruments:
            allowed_exact.add("token_mapper.weight")
        bad_missing = [m for m in missing if m not in allowed_exact and not m.startswith(allowed_prefixes)]
        if unexpected or bad_missing:
            raise ValueError(f"release checkpoint mismatch: missing={bad_missing[:5]}, unexpected={unexpected[:5]}")
        with torch.no_grad():
            if orig_tm_w is not None:
                base_in = orig_tm_w.shape[1]
                if base_in != net._base_token_in:
                    raise ValueError(f"token_mapper.weight in_features {base_in} != expected {net._base_token_in}")
                net.token_mapper.weight[:, :base_in].copy_(orig_tm_w)
                net.token_mapper.weight[:, base_in:].zero_()
            if net.losses:
                n = net.output_size
                net.output_map_ext.weight.copy_(net.output_map.weight[:n].repeat(len(net.losses), 1))
                net.output_map_ext.bias.copy_(net.output_map.bias[:n].repeat(len(net.losses)) + EXT_INIT_BIAS)
                net.output_ext_gate.zero_()
            if net.adduct_ion_channels:
                net.adduct_ion_head.weight.zero_()
                net.adduct_ion_head.bias.zero_()
                net.adduct_ion_gate.zero_()
                if net.cl_fragment_channel:
                    n = net.output_size
                    net.output_map_cl.weight.copy_(net.output_map.weight[:n])
                    net.output_map_cl.bias.copy_(net.output_map.bias[:n] + EXT_INIT_BIAS)
                    net.output_cl_gate.zero_()
            if net.pos_adduct_channels:
                net.output_map_pos_adduct.weight.zero_()
                net.output_map_pos_adduct.bias.fill_(EXT_INIT_BIAS)
                net.output_pos_adduct_gate.zero_()
                net.pos_adduct_ion_head.weight.zero_()
                net.pos_adduct_ion_head.bias.zero_()
                net.pos_adduct_ion_gate.zero_()
            if net.own_encoder:
                root_sd = net.root_module.state_dict()
                orig_ae_w = root_sd.pop("graph_node_feature.atom_encoder.weight")
                m2, u2 = net.inten_root_module.load_state_dict(root_sd, strict=False)
                if u2 or m2 != ["graph_node_feature.atom_encoder.weight"]:
                    raise ValueError(f"inten_root_module init mismatch: missing={m2}, unexpected={u2}")
                ae = net.inten_root_module.graph_node_feature.atom_encoder
                ae.weight[:, : orig_ae_w.shape[1]].copy_(orig_ae_w)
                ae.weight[:, orig_ae_w.shape[1] :].zero_()
        return net.eval().requires_grad_(False)

    def save(self, path: str | Path, extra: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        payload = {
            "checkpoint_kind": "glacier_timstof_v1",
            "state_dict": self.state_dict(),
            "hyper_parameters": self.config,
            "losses": list(self.losses),
            "own_encoder": self.own_encoder,
            "inten_instruments": list(self.inten_instruments),
            "gate_type": self.gate_type,
            "adduct_ion_channels": self.adduct_ion_channels,
            "cl_fragment_channel": self.cl_fragment_channel,
            "pos_adduct_channels": self.pos_adduct_channels,
            "supported_adducts": list(self.supported_adducts),
            "extra": extra or {},
        }
        torch.save(payload, tmp)
        tmp.rename(path)

    @classmethod
    def load(cls, path: str | Path, threads: int | None = None, device: str = "cpu") -> "TrainableGLACIER":
        """Load either a TrainableGLACIER checkpoint or the unmodified published glacier_msg.ckpt strictly."""
        if threads:
            torch.set_num_threads(int(threads))
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if not {"state_dict", "hyper_parameters"} <= set(ck):
            raise ValueError("expected a GLACIER checkpoint with state_dict and hyper_parameters")
        sd = ck["state_dict"]
        inten_instruments = tuple(ck.get("inten_instruments", ()))
        losses = tuple(ck.get("losses", ()))
        own_encoder = bool(ck.get("own_encoder", any(k.startswith("inten_root_module.") for k in sd)))
        gate_type = str(ck.get("gate_type", "tanh"))
        if "adduct_ion_channels" in ck:
            adduct_ion_channels = bool(ck["adduct_ion_channels"])
        else:
            adduct_ion_channels = "adduct_ion_head.weight" in sd
        if "cl_fragment_channel" in ck:
            cl_fragment_channel = bool(ck["cl_fragment_channel"])
        elif "adduct_ion_channels" in ck:
            cl_fragment_channel = adduct_ion_channels and ("output_map_cl.weight" in sd or not sd)
        else:
            cl_fragment_channel = adduct_ion_channels and ("output_map_cl.weight" in sd)
        if "pos_adduct_channels" in ck:
            pos_adduct_channels = bool(ck["pos_adduct_channels"])
        else:
            pos_adduct_channels = "output_map_pos_adduct.weight" in sd
        supported_adducts = ck.get("supported_adducts")
        if supported_adducts is not None:
            supported_adducts = tuple(str(a) for a in supported_adducts)
        net = cls(
            losses=losses,
            own_encoder=own_encoder,
            inten_instruments=inten_instruments,
            gate_type=gate_type,
            adduct_ion_channels=adduct_ion_channels,
            cl_fragment_channel=cl_fragment_channel,
            pos_adduct_channels=pos_adduct_channels,
            supported_adducts=supported_adducts,
            **ck["hyper_parameters"],
        )
        net.load_state_dict(sd, strict=True)
        return net.to(device).eval().requires_grad_(False)

    @classmethod
    def upgrade_from_checkpoint(
        cls,
        path: str | Path,
        gate_type: str | None = None,
        adduct_ion_channels: bool | None = None,
        cl_fragment_channel: bool | None = None,
        pos_adduct_channels: bool | None = None,
        losses: tuple[str, ...] | list[str] | None = None,
        supported_adducts: tuple[str, ...] | list[str] | None = None,
        device: str = "cpu",
    ) -> "TrainableGLACIER":
        """Warm-start a v2/v3 TrainableGLACIER from an existing checkpoint while preserving exact step-0 output parity.

        - Converting `gate_type` from `'tanh'` to `'softplus'` solves `softplus(z) - ln(2) == tanh(x)`
          exactly (`z = ln(2 * exp(tanh(x)) - 1)` for `x > 0`, `0` for `x <= 0`) so step-0 neutral-loss
          intensities match the source checkpoint while eliminating tanh saturation.
        - Expanding `losses` (prefix-preserving superset) copies existing neutral-loss rows and cleanly
          zero-initializes ONLY the newly added loss rows & gates.
        - Enabling `adduct_ion_channels=True` / `cl_fragment_channel=True` on a negative checkpoint (e.g. `s2_neg.pt`)
          loads all shared weights and cleanly zero-initializes ONLY the new formate (`HCOO-`) and chloride
          (`Cl-`, `[F+Cl]-`) head weights and gates (exact step-0 parity on `[M-H]-` and all negative adducts).
        - Enabling `pos_adduct_channels=True` on a positive checkpoint (e.g. `s3_arm3.pt`) loads all shared weights
          and cleanly zero-initializes ONLY the new sodiated/potassiated/ammoniated/water-loss head weights and
          gates (bit-exact step-0 parity on `[M+H]+` and all protonated adducts).
        """
        src = cls.load(path, device="cpu")
        new_gate = src.gate_type if gate_type is None else str(gate_type)
        new_ion = src.adduct_ion_channels if adduct_ion_channels is None else bool(adduct_ion_channels)
        if not new_ion:
            new_cl = False
        elif cl_fragment_channel is None:
            new_cl = src.cl_fragment_channel if src.adduct_ion_channels else True
        else:
            new_cl = bool(cl_fragment_channel)
        new_pos_ad = src.pos_adduct_channels if pos_adduct_channels is None else bool(pos_adduct_channels)
        new_losses = src.losses if losses is None else tuple(str(x) for x in losses)
        if len(new_losses) < len(src.losses) or new_losses[: len(src.losses)] != src.losses:
            raise ValueError(
                f"losses upgrade must be a prefix-preserving superset of source losses {src.losses}, got {new_losses}"
            )
        if src.adduct_ion_channels and not new_ion:
            raise ValueError("cannot downgrade a checkpoint with adduct_ion_channels=True to False")
        if src.pos_adduct_channels and not new_pos_ad:
            raise ValueError("cannot downgrade a checkpoint with pos_adduct_channels=True to False")
        new_supp = (
            tuple(str(a) for a in supported_adducts)
            if supported_adducts is not None
            else (POS_V3_SUPPORTED_ADDUCTS if new_pos_ad else (NEG_V3_SUPPORTED_ADDUCTS if new_ion else src.supported_adducts))
        )
        if (
            new_gate == src.gate_type
            and new_ion == src.adduct_ion_channels
            and new_cl == src.cl_fragment_channel
            and new_pos_ad == src.pos_adduct_channels
            and new_losses == src.losses
            and new_supp == src.supported_adducts
        ):
            return src.to(device).eval().requires_grad_(False)

        dst = cls(
            losses=new_losses,
            own_encoder=src.own_encoder,
            inten_instruments=src.inten_instruments,
            gate_type=new_gate,
            adduct_ion_channels=new_ion,
            cl_fragment_channel=new_cl,
            pos_adduct_channels=new_pos_ad,
            supported_adducts=new_supp,
            **src.config,
        )
        src_sd = dict(src.state_dict())
        losses_expanded = len(new_losses) > len(src.losses)
        orig_ext_w = src_sd.pop("output_map_ext.weight", None) if losses_expanded else None
        orig_ext_b = src_sd.pop("output_map_ext.bias", None) if losses_expanded else None
        orig_ext_g = src_sd.pop("output_ext_gate", None) if losses_expanded else None

        missing, unexpected = dst.load_state_dict(src_sd, strict=False)
        allowed_prefixes = ("output_map_cl.", "adduct_ion_head.", "output_map_pos_adduct.", "pos_adduct_ion_head.")
        allowed_exact = {"output_cl_gate", "adduct_ion_gate", "output_pos_adduct_gate", "pos_adduct_ion_gate"}
        if losses_expanded:
            allowed_exact |= {"output_map_ext.weight", "output_map_ext.bias", "output_ext_gate"}
        bad_missing = [m for m in missing if m not in allowed_exact and not m.startswith(allowed_prefixes)]
        if unexpected or bad_missing:
            raise ValueError(f"upgrade checkpoint mismatch: missing={bad_missing[:5]}, unexpected={unexpected[:5]}")

        with torch.no_grad():
            if losses_expanded:
                n_old_rows = len(src.losses) * dst.output_size
                dst.output_map_ext.weight.zero_()
                dst.output_map_ext.bias.fill_(EXT_INIT_BIAS)
                dst.output_ext_gate.zero_()
                if orig_ext_w is not None and n_old_rows > 0:
                    dst.output_map_ext.weight[:n_old_rows].copy_(orig_ext_w)
                if orig_ext_b is not None and n_old_rows > 0:
                    dst.output_map_ext.bias[:n_old_rows].copy_(orig_ext_b)
                if orig_ext_g is not None and len(src.losses) > 0:
                    dst.output_ext_gate[: len(src.losses)].copy_(orig_ext_g)
            if new_ion and not src.adduct_ion_channels:
                dst.adduct_ion_head.weight.zero_()
                dst.adduct_ion_head.bias.zero_()
                dst.adduct_ion_gate.zero_()
            if new_cl and not src.cl_fragment_channel:
                dst.output_map_cl.weight.zero_()
                dst.output_map_cl.bias.fill_(-2.5)
                dst.output_cl_gate.zero_()
            if new_pos_ad and not src.pos_adduct_channels:
                dst.output_map_pos_adduct.weight.zero_()
                dst.output_map_pos_adduct.bias.fill_(-2.5)
                dst.output_pos_adduct_gate.zero_()
                dst.pos_adduct_ion_head.weight.zero_()
                dst.pos_adduct_ion_head.bias.zero_()
                dst.pos_adduct_ion_gate.zero_()
            if src.gate_type == "tanh" and new_gate == "softplus":
                for gname in GATE_PARAM_NAMES:
                    if hasattr(dst, gname) and (gname in src_sd or (gname == "output_ext_gate" and orig_ext_g is not None)):
                        g = getattr(dst, gname)
                        x = g.detach().double()
                        y = torch.clamp(torch.tanh(x), min=0.0, max=1.0 - 1e-7)
                        z = torch.where(x > 0.0, torch.log(2.0 * torch.exp(y) - 1.0), torch.zeros_like(y))
                        g.copy_(z.to(g.dtype))
            elif src.gate_type == "softplus" and new_gate == "tanh":
                for gname in GATE_PARAM_NAMES:
                    if hasattr(dst, gname) and (gname in src_sd or (gname == "output_ext_gate" and orig_ext_g is not None)):
                        g = getattr(dst, gname)
                        x = g.detach().double()
                        y = torch.where(x > 0.0, (F.softplus(x) - math.log(2.0)).clamp(min=0.0), torch.zeros_like(x))
                        z = torch.atanh(y.clamp(max=1.0 - 1e-6))
                        g.copy_(z.to(g.dtype))
        return dst.to(device).eval().requires_grad_(False)

    def trainable(self, encoder: bool = True) -> list[nn.Parameter]:
        """Enable gradients only on the intensity stage (optionally excluding inten_root_module)."""
        out = []
        for name, p in self.named_parameters():
            top = name.split(".")[0]
            on = top in INTENSITY_STAGE and (encoder or top != "inten_root_module")
            p.requires_grad_(on)
            if on:
                out.append(p)
        return out

    def dropout(self, on: bool) -> None:
        """Toggle dropout only inside the intensity stage; keep the frozen fragment stage in eval mode."""
        for name in INTENSITY_STAGE:
            m = getattr(self, name, None)
            if isinstance(m, nn.Module):
                m.train(on)

    def trainable_joint(self, frag_encoder: bool = True, inten_encoder: bool = True) -> dict[str, list[nn.Parameter]]:
        """Enable gradients for Stage 2 joint fragment + intensity fine-tuning, returning grouped parameter lists."""
        groups: dict[str, list[nn.Parameter]] = {
            "frag_encoder": [],
            "frag_decoder": [],
            "inten_encoder": [],
            "inten_decoder": [],
            "gate": [],
        }
        for name, p in self.named_parameters():
            top = name.split(".")[0]
            if name in GATE_PARAM_NAMES:
                p.requires_grad_(True)
                groups["gate"].append(p)
            elif top == "root_module":
                p.requires_grad_(frag_encoder)
                if frag_encoder:
                    groups["frag_encoder"].append(p)
            elif top in FRAGMENT_STAGE:
                p.requires_grad_(True)
                groups["frag_decoder"].append(p)
            elif top == "inten_root_module":
                p.requires_grad_(inten_encoder)
                if inten_encoder:
                    groups["inten_encoder"].append(p)
            elif top in INTENSITY_STAGE:
                p.requires_grad_(True)
                groups["inten_decoder"].append(p)
            else:
                p.requires_grad_(False)
        return groups

    def dropout_joint(self, frag_on: bool, inten_on: bool) -> None:
        """Toggle dropout independently for the fragment stage and the intensity stage (Stage 2)."""
        for name in FRAGMENT_STAGE:
            m = getattr(self, name, None)
            if isinstance(m, nn.Module):
                m.train(frag_on)
        for name in INTENSITY_STAGE:
            m = getattr(self, name, None)
            if isinstance(m, nn.Module):
                m.train(inten_on)

    def trainable_v3(
        self,
        unfreeze_top_layers: int = 2,
        unfreeze_all_encoders: bool = False,
        unfreeze_cond: bool = True,
        unfreeze_frag_head: bool = True,
    ) -> dict[str, list[tuple[str, nn.Parameter]]]:
        """Unfreeze GLACIER v3 modules cleanly with differential LR grouping (`head`, `cond`, `backbone`, `gate`).

        Fixes the GLACIER v2 dead-module bug (`adduct_embedder`, `instrument_embedder`, `collision_embed_merged`,
        `root_module`, `fragment_decoder`, `formula_mapper`, `frag_card_mapper` frozen at rel_l2=0.00000).
        """
        n_enc = int(getattr(self, "graphormer_layers", 5))
        n_fdec = int(getattr(self, "frag_decoder_layers", 4))
        k_top = max(0, int(unfreeze_top_layers))
        enc_cut = 0 if unfreeze_all_encoders else max(0, n_enc - k_top)
        fdec_cut = 0 if unfreeze_all_encoders else max(0, n_fdec - k_top)

        groups: dict[str, list[tuple[str, nn.Parameter]]] = {
            "head": [],
            "cond": [],
            "backbone": [],
            "gate": [],
        }

        def _layer_idx(param_name: str, marker: str) -> int | None:
            parts = param_name.split(".")
            for i, tok in enumerate(parts[:-1]):
                if tok == marker and parts[i + 1].isdigit():
                    return int(parts[i + 1])
            return None

        for name, p in self.named_parameters():
            top = name.split(".")[0]
            if name in GATE_PARAM_NAMES:
                p.requires_grad_(True)
                groups["gate"].append((name, p))
            elif name in CONDITIONING_PARAMS:
                p.requires_grad_(bool(unfreeze_cond))
                if unfreeze_cond:
                    groups["cond"].append((name, p))
            elif top in ("root_module", "inten_root_module"):
                on = False
                if unfreeze_all_encoders:
                    on = True
                elif k_top > 0:
                    li = _layer_idx(name, "layers")
                    if li is not None:
                        on = li >= enc_cut
                    elif "graph_node_feature.atom_encoder" in name or "final_layer_norm" in name:
                        on = True
                    elif top == "inten_root_module" and "graph_node_feature." in name:
                        on = True
                p.requires_grad_(on)
                if on:
                    groups["backbone"].append((name, p))
            elif top == "fragment_decoder":
                on = False
                if unfreeze_all_encoders:
                    on = True
                elif k_top > 0:
                    li = _layer_idx(name, "decoder_layers")
                    if li is not None:
                        on = li >= fdec_cut
                    elif name.endswith(".slots") or "decoder_norm" in name:
                        on = True
                p.requires_grad_(on)
                if on:
                    groups["backbone"].append((name, p))
            elif top in ("formula_mapper", "frag_card_mapper", "fragment_encoder"):
                on = bool(unfreeze_all_encoders or (unfreeze_frag_head and k_top > 0))
                p.requires_grad_(on)
                if on:
                    groups["backbone"].append((name, p))
            elif top == "embedder":
                # Keep `embedder` (FourierFeaturizerAbsoluteSines) frozen: `int_to_feat_matrix` is fixed and
                # `_extra_embeddings` is only indexed when element count >= 255 (unreachable for <=100 heavy atoms).
                p.requires_grad_(False)
            elif top in INTENSITY_STAGE:
                p.requires_grad_(True)
                groups["head"].append((name, p))
            else:
                p.requires_grad_(False)
        return groups

    def dropout_v3(self, on: bool) -> None:
        """Enable dropout strictly on trainable subtrees; keep ALL frozen layers (and their Dropout/MHA leaves) in eval mode."""
        self.eval()
        if not on:
            return
        # Cache whether each named submodule contains any parameters and whether any of them require grad.
        has_any_param: dict[str, bool] = {}
        has_train_param: dict[str, bool] = {}
        for name, mod in self.named_modules():
            ps = list(mod.parameters(recurse=True))
            has_any_param[name] = len(ps) > 0
            has_train_param[name] = any(p.requires_grad for p in ps)
        for name, mod in self.named_modules():
            if not name:
                mod.training = bool(has_train_param[""])
                continue
            # Find the nearest enclosing module (starting at `mod` itself) that actually holds parameters.
            # Frozen blocks (e.g. root_module.layers.0 and all their child Dropout / MultiheadAttention leaves)
            # resolve to `layers.0` (has_any_param=True, has_train_param=False) -> strictly eval mode!
            parts = name.split(".")
            active = False
            for k in range(len(parts), 0, -1):
                anc_name = ".".join(parts[:k])
                if has_any_param.get(anc_name, False):
                    active = has_train_param.get(anc_name, False)
                    break
            mod.training = bool(active)

    # ------------------------------------------------------------------------------------------------ forward stages
    def _collision_embedding(self, collision_engs: torch.Tensor) -> torch.Tensor:
        """NaN-grad-safe sinusoidal collision-energy embedding [B, collision_dim] (bit-exact forward vs CheckpointGLACIER)."""
        is_nan = torch.isnan(collision_engs)
        safe_ce = torch.where(is_nan, torch.zeros_like(collision_engs), collision_engs)
        angle = safe_ce.unsqueeze(1) / self.collision_embedder_denominators.unsqueeze(0)
        sin_cos = torch.cat((torch.sin(angle), torch.cos(angle)), dim=1)
        return torch.where(is_nan.unsqueeze(1), self.collision_embed_merged.unsqueeze(0), sin_cos)

    @staticmethod
    def _fast_graphormer_forward(module: nn.Module, x: torch.Tensor, attn_bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run GraphormerGraphEncoder layers directly from deduplicated `tok_emb` & `attn_bias` (exact FP32 parity)."""
        if module.embed_scale is not None:
            x = x * module.embed_scale
        if module.emb_layer_norm is not None:
            x = module.emb_layer_norm(x)
        x = module.dropout(x)
        x = x.transpose(0, 1)  # T x B x C
        for layer in module.layers:
            x = layer(x, self_attn_bias=attn_bias)
        return x[0, :, :].unsqueeze(1), x[1:].transpose(0, 1)

    @staticmethod
    def _fast_slot_decoder_last(slot_dec: nn.Module, graph_tokens: torch.Tensor, node_embeddings: torch.Tensor,
                                memory_key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Fast eval-only SlotDecoder forward: computes layer-0 self-attention once at B=1 and returns last layer only."""
        B = node_embeddings.size(0)
        memory = torch.cat([graph_tokens, node_embeddings], dim=1)
        if (not slot_dec.training and B > 1 and len(slot_dec.decoder_layers) > 0
                and not getattr(slot_dec.decoder_layers[0], "norm_first", False)):
            l0 = slot_dec.decoder_layers[0]
            s1 = slot_dec.slots.unsqueeze(0)
            sa1 = l0.self_attn(s1, s1, s1, need_weights=False)[0]
            x1 = l0.norm1(s1 + sa1)
            x = x1.expand(B, slot_dec.num_slots, slot_dec.hidden_dim)
            ca = l0.multihead_attn(x, memory, memory, key_padding_mask=memory_key_padding_mask, need_weights=False)[0]
            x = l0.norm2(x + ca)
            ff = l0.linear2(l0.activation(l0.linear1(x)))
            slots = l0.norm3(x + ff)
            start_idx = 1
        else:
            slots = slot_dec.slots.unsqueeze(0).expand(B, slot_dec.num_slots, slot_dec.hidden_dim)
            start_idx = 0
        for decoder_layer in slot_dec.decoder_layers[start_idx:]:
            slots = decoder_layer(tgt=slots, memory=memory, memory_key_padding_mask=memory_key_padding_mask)
        out_last = slot_dec.decoder_norm(slots) if slot_dec.enable_norm else slots
        return out_last.unsqueeze(0)

    @staticmethod
    def _fast_membership_decoder(inten_dec: nn.Module, tgt: torch.Tensor, memory: torch.Tensor,
                                 group_embed: torch.Tensor, membership: torch.Tensor,
                                 atom_pad: torch.Tensor, tgt_key_padding_mask: torch.Tensor) -> torch.Tensor:
        """Fast gather + scatter_add + matmul equivalent of MembershipIntenDecoder (eliminates F.one_hot + 5-group einsum)."""
        x = tgt
        B, Fq, H = tgt.shape
        N = memory.shape[1]
        G = group_embed.shape[0]
        for layer in inten_dec.layers:
            nh, hd = layer.nhead, layer.head_dim
            if layer.self_attn_mode == "none":
                y = layer.norm_in(x)
            else:
                if layer.self_attn_mode == "cross_fragment":
                    sa = layer.self_attn(x, x, x, key_padding_mask=tgt_key_padding_mask, need_weights=False)[0]
                else:
                    sa = layer.self_transform(x)
                y = layer.norm1(x + layer.dropout1(sa))
            q = layer.q_proj(y).view(B, Fq, nh, hd).transpose(1, 2)
            k_base = layer.k_proj(memory).view(B, N, nh, hd).transpose(1, 2)
            v_base = layer.v_proj(memory).view(B, N, nh, hd).transpose(1, 2)
            k_tag = F.linear(group_embed, layer.k_proj.weight).view(G, nh, hd)
            v_tag = F.linear(group_embed, layer.v_proj.weight).view(G, nh, hd)
            base = torch.matmul(q, k_base.transpose(-2, -1))
            q_kt = torch.matmul(q, k_tag.permute(1, 2, 0))
            idx_exp = membership.unsqueeze(1).expand(B, nh, Fq, N)
            tag_logit = torch.gather(q_kt, dim=-1, index=idx_exp)
            logits = (base + tag_logit) * layer.scale
            logits = logits.float().masked_fill(atom_pad[:, None, None, :], float("-inf"))
            attn = torch.softmax(logits, dim=-1).to(v_base.dtype)
            attn = F.dropout(attn, p=layer.attn_dropout_p, training=layer.training)
            ctx = torch.matmul(attn, v_base)
            attn_g = torch.zeros((B, nh, Fq, G), dtype=attn.dtype, device=attn.device)
            attn_g.scatter_add_(-1, idx_exp, attn)
            ctx = ctx + torch.matmul(attn_g, v_tag.transpose(0, 1))
            ctx = layer.out_proj(ctx.transpose(1, 2).reshape(B, Fq, H))
            y = layer.norm2(y + layer.dropout2(ctx))
            ff = layer.linear2(layer.ff_dropout(layer.activation(layer.linear1(y))))
            x = layer.norm3(y + layer.dropout3(ff))
        return inten_dec.norm(x) if getattr(inten_dec, "norm", None) is not None else x

    @staticmethod
    def _fp16_safe_attn_bias(attn_bias: torch.Tensor) -> torch.Tensor:
        """Align `attn_bias` dtype under autocast and clamp pad masks (-99999 -> -1e4) under FP16 so padded rows never produce NaN."""
        dev = attn_bias.device
        if torch.is_autocast_enabled(dev.type):
            dt = torch.get_autocast_dtype(dev.type)
            if dt == torch.float16:
                return attn_bias.clamp(min=-1e4).to(torch.float16)
            if dt == torch.bfloat16:
                return attn_bias.to(torch.bfloat16)
        return attn_bias

    def _embed(self, batch: dict, module: nn.Module, append_is_timstof: bool = False):
        gi = batch["graphormer"]
        u_gi = batch.get("unique_graphormer")
        mol_idx = batch.get("mol_idx")
        cond_parts = [
            self.adduct_embedder[batch["adducts"].long()],
            self._collision_embedding(batch["collision_engs"]),
            self.instrument_embedder[batch["instruments"].long()],
        ]
        if u_gi is not None and mol_idx is not None:
            ux = u_gi["x"]
            b = int(mol_idx.shape[0])
            if append_is_timstof:
                is_tims = batch.get("is_timstof")
                if is_tims is None:
                    is_tims = torch.zeros(b, device=ux.device, dtype=ux.dtype)
                cond_parts.append(is_tims.to(device=ux.device, dtype=ux.dtype).view(b, 1))
            cond = torch.cat(cond_parts, dim=-1)
            gnf = module.graph_node_feature
            n = ux.shape[1]
            # Keep atom_encoder fused for bit-exact FP32 parity (0.0 diff -> zero discrete breakpoint flips)
            # while deduplicating degree_encoder and multi-hop GraphAttnBias (edge_input H2D + bmm) once per SMILES.
            x_cat = torch.cat([ux[mol_idx], cond.unsqueeze(1).expand(b, n, -1)], dim=-1)
            node_feat = gnf.atom_encoder(x_cat) + gnf.degree_encoder(u_gi["degree"])[mol_idx]
            graph_tok = gnf.graph_token.weight.unsqueeze(0).expand(b, 1, -1)
            tok_emb = torch.cat([graph_tok, node_feat], dim=1)
            attn_bias = self._fp16_safe_attn_bias(module.graph_attn_bias(u_gi)[mol_idx])
            return self._fast_graphormer_forward(module, tok_emb, attn_bias)

        x = gi["x"]
        b, n = x.shape[0], x.shape[1]
        parts = [
            x,
            cond_parts[0].unsqueeze(1).expand(b, n, -1),
            cond_parts[1].unsqueeze(1).expand(b, n, -1),
            cond_parts[2].unsqueeze(1).expand(b, n, -1),
        ]
        if append_is_timstof:
            is_tims = batch.get("is_timstof")
            if is_tims is None:
                is_tims = torch.zeros(b, device=x.device, dtype=x.dtype)
            parts.append(is_tims.to(device=x.device, dtype=x.dtype).view(b, 1, 1).expand(b, n, 1))
        x_cat = torch.cat(parts, dim=-1)

        # Bit-exact multi-energy / multi-adduct Graphormer graph_attn_bias caching:
        # `graph_attn_bias` depends ONLY on the molecular graph (edge_input, spatial_pos, attn_bias) and NOT on
        # collision energy, adduct, or instrument. When a batch contains repeated molecules across settings
        # (`_unique_mol_idx` / `_mol_inv_idx`, with U < B), compute the expensive O(N^2 * multi_hop) edge bias once per
        # unique molecule and gather it bit-exactly.
        uniq_idx = batch.get("_unique_mol_idx")
        inv_idx = batch.get("_mol_inv_idx")
        if (
            uniq_idx is not None
            and inv_idx is not None
            and not torch.is_grad_enabled()
            and int(uniq_idx.numel()) < b
            and hasattr(module, "graph_node_feature")
            and hasattr(module, "graph_attn_bias")
        ):
            batched_data = {**gi, "x": x_cat}
            node_x = module.graph_node_feature(batched_data)
            gi_u = {
                "x": x.index_select(0, uniq_idx),
                "attn_bias": gi["attn_bias"].index_select(0, uniq_idx),
                "attn_edge_type": gi["attn_edge_type"].index_select(0, uniq_idx),
                "spatial_pos": gi["spatial_pos"].index_select(0, uniq_idx),
                "degree": gi["degree"].index_select(0, uniq_idx),
                "edge_input": gi["edge_input"].index_select(0, uniq_idx),
            }
            attn_bias = self._fp16_safe_attn_bias(module.graph_attn_bias(gi_u).index_select(0, inv_idx))
            if module.embed_scale is not None:
                node_x = node_x * module.embed_scale
            if module.emb_layer_norm is not None:
                node_x = module.emb_layer_norm(node_x)
            node_x = module.dropout(node_x).transpose(0, 1)
            for layer in module.layers:
                node_x = layer(node_x, self_attn_bias=attn_bias)
            graph_rep = node_x[0, :, :]
            return graph_rep.unsqueeze(1), node_x[1:].transpose(0, 1)

        if torch.is_autocast_enabled(x.device.type) and torch.get_autocast_dtype(x.device.type) in (
            torch.float16,
            torch.bfloat16,
        ):
            batched_data = {**gi, "x": x_cat}
            tok_emb = module.graph_node_feature(batched_data)
            attn_bias = self._fp16_safe_attn_bias(module.graph_attn_bias(batched_data))
            return self._fast_graphormer_forward(module, tok_emb, attn_bias)
        inner, graph_rep = module({**gi, "x": x_cat}, last_state_only=True)
        return graph_rep.unsqueeze(1), inner[-1][1:].transpose(0, 1)

    def proposals_with_logits(self, batch: dict) -> dict:
        """Differentiable fragment stage for Stage 2: returns breakpoint logits across all decoder layers plus discrete fragments."""
        root_tokens, nodes = self._embed(batch, self.root_module, append_is_timstof=False)
        predicted = self.breakpoint_forward(nodes, root_tokens, batch["num_atoms"], batch["root_form_vecs"])
        with torch.no_grad(), torch.amp.autocast(device_type=predicted["frag_logits"].device.type, enabled=False):
            breakpoints = self.breakpoint_inference(
                predicted["frag_logits"][-1].float(), predicted["frag_card_logits"][-1].float(), batch["num_atoms"]
            )
            fragments, counts = self.breakpoints_to_patterns(breakpoints, batch["adj_matrices"], batch["num_atoms"])
            packed_frags = nn_utils.pack_padded_tensor(fragments, counts).bool()
        return {
            "root_tokens": root_tokens,
            "nodes": nodes,
            "frag_logits": predicted["frag_logits"],
            "frag_card_logits": predicted["frag_card_logits"],
            "breakpoints": breakpoints,
            "fragments": packed_frags,
            "counts": counts,
        }

    @torch.no_grad()
    def proposals(self, batch: dict, precomputed_fragments: tuple[torch.Tensor, torch.Tensor] | None = None) -> dict:
        """Frozen fragment stage: encoder embeddings + discrete fragment masks (or precomputed bitmasks)."""
        root_tokens, nodes = self._embed(batch, self.root_module, append_is_timstof=False)
        if precomputed_fragments is not None:
            fragments, counts = precomputed_fragments
            return {"root_tokens": root_tokens, "nodes": nodes, "fragments": fragments, "counts": counts}
        if bool(batch.get("fast_inference", False)) and not self.training:
            device = nodes.device
            batch_size, max_atoms = nodes.shape[0], nodes.shape[1]
            frag_mask = torch.arange(max_atoms, device=device).unsqueeze(0) >= batch["num_atoms"].unsqueeze(1)
            frag_mask = torch.cat([torch.zeros((batch_size, 1), dtype=frag_mask.dtype, device=device), frag_mask], dim=1)
            if getattr(self, "encode_forms", True):
                encoded_form = self.embedder(batch["root_form_vecs"]).unsqueeze(1)
                rt = self.formula_mapper(torch.cat((root_tokens, encoded_form), dim=-1))
            else:
                rt = root_tokens
            frag_vecs = self._fast_slot_decoder_last(self.fragment_decoder, rt, nodes, memory_key_padding_mask=frag_mask)
            if self.frag_encoder_layers > 0:
                frag_vecs = self.fragment_encoder(frag_vecs.reshape(-1, self.max_breakpoints, self.hidden_size)).reshape(
                    1, batch_size, self.max_breakpoints, self.hidden_size
                )
            frag_logits = torch.einsum("lbsh,bnh->lbsn", frag_vecs, nodes)
            frag_card_logits = self.frag_card_mapper(frag_vecs)
            predicted = {"frag_logits": frag_logits, "frag_card_logits": frag_card_logits}
        else:
            predicted = self.breakpoint_forward(nodes, root_tokens, batch["num_atoms"], batch["root_form_vecs"], last_only=True)
        with torch.amp.autocast(device_type=predicted["frag_logits"].device.type, enabled=False):
            breakpoints = self.breakpoint_inference(
                predicted["frag_logits"][-1].float(), predicted["frag_card_logits"][-1].float(), batch["num_atoms"]
            )
            fragments, counts = self.breakpoints_to_patterns(breakpoints, batch["adj_matrices"], batch["num_atoms"])
        return {
            "root_tokens": root_tokens,
            "nodes": nodes,
            "fragments": nn_utils.pack_padded_tensor(fragments, counts).bool(),
            "counts": counts,
        }

    def spectrum_rows(
        self,
        batch: dict,
        prop: dict | None = None,
        precomputed_fragments: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (masses_f64, intensities_f32, valid_pos_bool, fragment_counts).

        Keeps intensities in float32 for GPU autograd (avoiding CheckpointGLACIER's float64 stack promotion).
        """
        prop = prop or self.proposals(batch, precomputed_fragments=precomputed_fragments)
        if self.own_encoder:
            root_tokens, nodes = self._embed(batch, self.inten_root_module, append_is_timstof=True)
        else:
            root_tokens, nodes = prop["root_tokens"], prop["nodes"]
            if not torch.is_autocast_enabled(root_tokens.device.type):
                target_dtype = self.output_map.weight.dtype
                if root_tokens.dtype != target_dtype:
                    root_tokens = root_tokens.to(target_dtype)
                if nodes.dtype != target_dtype:
                    nodes = nodes.to(target_dtype)
        res = self._inten_forward(
            root_tokens,
            nodes,
            prop["fragments"],
            prop["counts"],
            batch["root_form_vecs"],
            batch["atom_form_vecs"],
            batch["num_atoms"],
            batch["atom_hs"],
            batch["total_hs"],
            batch["adj_matrices"],
            batch["adduct_mass_shifts"],
            batch["masses"],
            collision_engs=batch["collision_engs"],
            bond_feats=(
                (batch["unique_graphormer"]["attn_edge_type"][batch["mol_idx"]]
                 if batch.get("unique_graphormer") is not None and batch.get("mol_idx") is not None
                 else batch["graphormer"]["attn_edge_type"])
                if self.inten_broken_bond_feats
                else None
            ),
            inten_instruments=batch.get("inten_instruments"),
            adducts=batch.get("adducts"),
            fast_inference=bool(batch.get("fast_inference", False)),
        )
        return res["masses"], res["inten"], res["valid_pos"], prop["counts"]

    def _compute_masses_and_valid(
        self,
        frag_targs: torch.Tensor,
        num_frag_targs: torch.Tensor,
        fragment_form_vecs: torch.Tensor,
        frag_mask: torch.Tensor,
        atom_hs: torch.Tensor,
        total_hs: torch.Tensor,
        adduct_mass_shifts: torch.Tensor,
        masses: torch.Tensor,
        losses: tuple[str, ...],
        adducts: torch.Tensor | None = None,
        include_adduct_ions: bool = False,
        include_cl_fragment: bool = False,
        include_pos_adducts: bool = False,
        root_form_vecs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute [B, F, shifts, 13] fragment masses and exact chemical validity mask."""
        batch_size = adduct_mass_shifts.shape[0]
        device = frag_targs.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            frag_to_mol = torch.arange(batch_size, device=device).repeat_interleave(num_frag_targs)
            frag_masks = frag_targs.bool()
            frag_hs = (frag_masks.float() * atom_hs[frag_to_mol].float()).sum(dim=1)
            mol_total_hs = total_hs[frag_to_mol].float()
            max_remove = torch.clamp(frag_hs, max=self.max_broken_bonds)
            max_add = torch.clamp(mol_total_hs - frag_hs, max=self.max_broken_bonds)
            max_add_padded = nn_utils.pad_packed_tensor(max_add, num_frag_targs, 0)
            max_remove_padded = nn_utils.pad_packed_tensor(max_remove, num_frag_targs, 0)
            k = self.max_broken_bonds
            hydrogen_shift = torch.arange(-k, k + 1, device=device) * common.ELEMENT_TO_MASS["H"]
            net_fragment_mass = nn_utils.pad_packed_tensor(
                (masses[frag_to_mol] * frag_targs.float()).sum(dim=-1), num_frag_targs, 0
            )
            shifts = adduct_mass_shifts
            if losses:
                loss_mass = torch.tensor([LOSSES[n][0] for n in losses], device=device, dtype=shifts.dtype)
                shifts = torch.cat([shifts, shifts[:, :1] - loss_mass[None, :]], dim=1)
            fragment_mass = (
                net_fragment_mass[:, :, None, None]
                + hydrogen_shift[None, None, None, :]
                + shifts[:, None, :, None]
            )
            min_mass = torch.where(
                adduct_mass_shifts[:, 1] > 0,
                torch.ones_like(adduct_mass_shifts[:, 1]),
                torch.zeros_like(adduct_mass_shifts[:, 1]),
            )[:, None, None, None]
            pos_mass = fragment_mass > min_mass
            fragment_mass = torch.where(pos_mass, fragment_mass, torch.zeros_like(fragment_mass))
            position = torch.arange(self.output_size, device=device)[None, None, :]
            valid = (
                (position <= (max_add_padded + k)[:, :, None])
                & (position >= (-max_remove_padded + k)[:, :, None])
                & ~frag_mask[:, :, None]
            )
            frag_hs_padded = nn_utils.pad_packed_tensor(frag_hs, num_frag_targs, 0)
            # Negative deprotonated ions ([F - H]- and [F - H - loss]-) require 1 extra H for deprotonation,
            # while positive mode (adduct_mass_shifts[:, 1] < 0) stays bit-for-bit identical (extra_h == 0).
            extra_h = (adduct_mass_shifts[:, 1] > 0).to(frag_hs_padded.dtype)[:, None, None]
            valid_m0 = valid & ((frag_hs_padded[:, :, None] + (position - k)) >= extra_h)
            valid_all = [valid_m0, valid]
            if losses:
                for name in losses:
                    _, c, h, o = LOSSES[name]
                    has = (fragment_form_vecs[..., _EL["C"]] >= c) & (fragment_form_vecs[..., _EL["O"]] >= o)
                    enough_h = (frag_hs_padded[:, :, None] + (position - k)) >= (h + extra_h)
                    valid_all.append(valid & has[:, :, None] & enough_h)
            valid_pos = torch.stack(valid_all, dim=2) & pos_mass

            # For positive water-loss precursors ([M-H2O+H]+ / [M-2H2O+H]+), mask out physically impossible
            # fragment peaks above precursor_mz + 0.5 Da while keeping [M+H]+, [M+NH4]+, and negative mode bit-exact.
            root_neutral_mass = masses.sum(dim=1)
            max_wl_mz_3d = None
            is_pos_wl = None
            if adducts is not None:
                ad_long_wl = adducts.long().to(device)
                is_wl1 = ad_long_wl == WATER_LOSS_ADDUCT_IDX
                is_wl2 = ad_long_wl == TWO_WATER_LOSS_ADDUCT_IDX
                is_pos_wl = is_wl1 | is_wl2
                if is_pos_wl.any():
                    prec_shift = torch.where(
                        is_wl2,
                        torch.full_like(root_neutral_mass, TWO_WATER_LOSS_PREC_SHIFT),
                        torch.full_like(root_neutral_mass, WATER_LOSS_PREC_SHIFT),
                    )
                    max_wl_mz_3d = (root_neutral_mass + prec_shift + 0.5)[:, None, None]
                    valid_pos = valid_pos & (~is_pos_wl[:, None, None, None] | (fragment_mass <= max_wl_mz_3d[:, :, None, :]))

            if include_adduct_ions:
                max_frags = frag_mask.shape[1]
                if adducts is not None:
                    ad_long = adducts.long().to(device)
                    is_formate = ad_long == FORMATE_ADDUCT_IDX
                    is_chloride = ad_long == CHLORIDE_ADDUCT_IDX
                else:
                    is_formate = torch.zeros(batch_size, dtype=torch.bool, device=device)
                    is_chloride = torch.zeros(batch_size, dtype=torch.bool, device=device)

                extra_masses: list[torch.Tensor] = []
                extra_valids: list[torch.Tensor] = []
                if include_cl_fragment:
                    cl_frag_mass = (
                        net_fragment_mass[:, :, None]
                        + hydrogen_shift[None, None, :]
                        + float(CHLORIDE_ANION_MZ)
                    )
                    cl_valid = valid & is_chloride[:, None, None] & (cl_frag_mass > 1.0)
                    cl_frag_mass = torch.where(cl_valid, cl_frag_mass, torch.zeros_like(cl_frag_mass))
                    extra_masses.append(cl_frag_mass.unsqueeze(2))
                    extra_valids.append(cl_valid.unsqueeze(2))

                ion_mass = torch.zeros((batch_size, max_frags, 1, self.output_size), device=device, dtype=fragment_mass.dtype)
                ion_valid = torch.zeros((batch_size, max_frags, 1, self.output_size), device=device, dtype=torch.bool)
                if max_frags > 0:
                    f0_ok = ~frag_mask[:, 0]
                    form_ok = is_formate & f0_ok
                    cl_ok = is_chloride & f0_ok
                    ion_mass[:, 0, 0, 0] = torch.where(
                        form_ok,
                        torch.full((batch_size,), FORMATE_ANION_MZ, device=device, dtype=ion_mass.dtype),
                        ion_mass[:, 0, 0, 0],
                    )
                    ion_mass[:, 0, 0, 1] = torch.where(
                        cl_ok,
                        torch.full((batch_size,), CHLORIDE_ANION_MZ, device=device, dtype=ion_mass.dtype),
                        ion_mass[:, 0, 0, 1],
                    )
                    ion_valid[:, 0, 0, 0] = form_ok
                    ion_valid[:, 0, 0, 1] = cl_ok
                extra_masses.append(ion_mass)
                extra_valids.append(ion_valid)
                fragment_mass = torch.cat([fragment_mass, *extra_masses], dim=2)
                valid_pos = torch.cat([valid_pos, *extra_valids], dim=2)

            if include_pos_adducts:
                max_frags = frag_mask.shape[1]
                if adducts is not None:
                    ad_long_p = adducts.long().to(device)
                    is_na = ad_long_p == SODIUM_ADDUCT_IDX
                    is_k = ad_long_p == POTASSIUM_ADDUCT_IDX
                    is_nh4 = ad_long_p == NH4_ADDUCT_IDX
                    is_wl1_p = ad_long_p == WATER_LOSS_ADDUCT_IDX
                    is_wl2_p = ad_long_p == TWO_WATER_LOSS_ADDUCT_IDX
                else:
                    z = torch.zeros(batch_size, dtype=torch.bool, device=device)
                    is_na = is_k = is_nh4 = is_wl1_p = is_wl2_p = z
                is_metal = is_na | is_k
                is_wl_any = is_wl1_p | is_wl2_p
                base_frag_h = net_fragment_mass[:, :, None] + hydrogen_shift[None, None, :]

                # Shift pos_0: dedicated metal-adducted fragment specialist ([F+Na]+ for Na, [F+K]+ for K)
                metal_shift = torch.where(
                    is_k,
                    torch.full((batch_size,), POTASSIUM_SHIFT, device=device, dtype=fragment_mass.dtype),
                    torch.full((batch_size,), SODIUM_SHIFT, device=device, dtype=fragment_mass.dtype),
                )
                pa0_mass = base_frag_h + metal_shift[:, None, None]
                pa0_valid = valid & is_metal[:, None, None] & (pa0_mass > 1.0)
                pa0_mass = torch.where(pa0_valid, pa0_mass, torch.zeros_like(pa0_mass))

                # Shift pos_1: metal-loss protonated fragments [F+H]+ (for Na/K) AND intact ammoniated [F+NH4]+ (for NH4)
                pa1_shift = torch.where(
                    is_nh4,
                    torch.full((batch_size,), NH4_SHIFT, device=device, dtype=fragment_mass.dtype),
                    torch.full((batch_size,), PROTON_SHIFT, device=device, dtype=fragment_mass.dtype),
                )
                pa1_mass = base_frag_h + pa1_shift[:, None, None]
                pa1_valid = valid & (is_metal | is_nh4)[:, None, None] & (pa1_mass > 1.0)
                pa1_mass = torch.where(pa1_valid, pa1_mass, torch.zeros_like(pa1_mass))

                # Shift pos_2: dehydrated adduct-specialist fragment channel ([F+Na-H2O]+, [F+K-H2O]+, [F+H-H2O]+ for NH4/WL)
                h2o_mass = float(LOSSES["H2O"][0])
                pa2_base_shift = torch.where(
                    is_na,
                    torch.full((batch_size,), SODIUM_SHIFT, device=device, dtype=fragment_mass.dtype),
                    torch.where(
                        is_k,
                        torch.full((batch_size,), POTASSIUM_SHIFT, device=device, dtype=fragment_mass.dtype),
                        torch.full((batch_size,), PROTON_SHIFT, device=device, dtype=fragment_mass.dtype),
                    ),
                )
                pa2_mass = base_frag_h + pa2_base_shift[:, None, None] - h2o_mass
                has_o = fragment_form_vecs[..., _EL["O"]] >= 1
                enough_h2 = (frag_hs_padded[:, :, None] + (position - k)) >= 2
                pa2_valid = valid & (is_metal | is_nh4 | is_wl_any)[:, None, None] & has_o[:, :, None] & enough_h2 & (pa2_mass > 1.0)
                if is_pos_wl is not None and max_wl_mz_3d is not None and is_pos_wl.any():
                    pa2_valid = pa2_valid & (~is_pos_wl[:, None, None] | (pa2_mass <= max_wl_mz_3d))
                pa2_mass = torch.where(pa2_valid, pa2_mass, torch.zeros_like(pa2_mass))

                # Shift pos_3: molecule-level intact adduct-ion channel (5 slots on frag_idx=0):
                #   slot 0: [M+Na]+, slot 1: [M+K]+, slot 2: [M+NH4]+, slot 3: [M-H2O+H]+, slot 4: [M-2H2O+H]+
                pion_mass = torch.zeros((batch_size, max_frags, 1, self.output_size), device=device, dtype=fragment_mass.dtype)
                pion_valid = torch.zeros((batch_size, max_frags, 1, self.output_size), device=device, dtype=torch.bool)
                if max_frags > 0:
                    f0_ok = ~frag_mask[:, 0]
                    if root_form_vecs is not None:
                        root_o = root_form_vecs[:, _EL["O"]].to(device)
                        ok_o1 = root_o >= 1
                        ok_o2 = root_o >= 2
                    else:
                        ok_o1 = torch.ones(batch_size, dtype=torch.bool, device=device)
                        ok_o2 = ok_o1
                    m_na = root_neutral_mass + SODIUM_SHIFT
                    m_k = root_neutral_mass + POTASSIUM_SHIFT
                    m_nh4 = root_neutral_mass + NH4_SHIFT
                    m_wl1 = root_neutral_mass + WATER_LOSS_PREC_SHIFT
                    m_wl2 = root_neutral_mass + TWO_WATER_LOSS_PREC_SHIFT
                    slots = (
                        (0, is_na & f0_ok & (m_na > 1.0), m_na),
                        (1, is_k & f0_ok & (m_k > 1.0), m_k),
                        (2, is_nh4 & f0_ok & (m_nh4 > 1.0), m_nh4),
                        (3, is_wl1_p & f0_ok & ok_o1 & (total_hs >= 2) & (m_wl1 > 1.0), m_wl1),
                        (4, is_wl2_p & f0_ok & ok_o2 & (total_hs >= 4) & (m_wl2 > 1.0), m_wl2),
                    )
                    for col_idx, ok_slot, m_slot in slots:
                        pion_mass[:, 0, 0, col_idx] = torch.where(ok_slot, m_slot.to(pion_mass.dtype), pion_mass[:, 0, 0, col_idx])
                        pion_valid[:, 0, 0, col_idx] = ok_slot

                fragment_mass = torch.cat(
                    [fragment_mass, pa0_mass.unsqueeze(2), pa1_mass.unsqueeze(2), pa2_mass.unsqueeze(2), pion_mass], dim=2
                )
                valid_pos = torch.cat(
                    [valid_pos, pa0_valid.unsqueeze(2), pa1_valid.unsqueeze(2), pa2_valid.unsqueeze(2), pion_valid], dim=2
                )

            return fragment_mass, valid_pos

    def _inten_forward(
        self,
        root_tokens,
        node_embeddings,
        frag_targs,
        num_frag_targs,
        root_form_vecs,
        atom_form_vecs,
        num_atoms,
        atom_hs,
        total_hs,
        adj_matrices,
        adduct_mass_shifts,
        masses,
        collision_engs=None,
        bond_feats=None,
        inten_instruments=None,
        adducts=None,
        fast_inference: bool = False,
    ) -> dict[str, torch.Tensor]:
        batch_size = root_tokens.shape[0]
        device = frag_targs.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            atom_form_vecs_padded = nn_utils.pad_packed_tensor(atom_form_vecs, num_atoms, 0)
            frag_targs_padded = nn_utils.pad_packed_tensor(frag_targs, num_frag_targs, True)
            expanded_atom_form_vecs = torch.repeat_interleave(atom_form_vecs_padded, num_frag_targs, dim=0)
            frag_mask_padded = nn_utils.pad_packed_tensor(frag_targs.float(), num_frag_targs, 0)
            node_degrees = adj_matrices.sum(dim=-1)
            adj_times_mask = torch.einsum("bij,bkj->bki", adj_matrices, frag_mask_padded)
            term_deg = (frag_mask_padded * node_degrees.unsqueeze(1)).sum(dim=-1)
            term_quad = (frag_mask_padded * adj_times_mask).sum(dim=-1)
            num_broken_padded = term_deg - term_quad
            fragment_form_vecs_flat = torch.sum(expanded_atom_form_vecs * frag_targs.unsqueeze(-1).float(), dim=1)
            max_frags = frag_targs_padded.shape[1]
            fragment_form_vecs = nn_utils.pad_packed_tensor(fragment_form_vecs_flat, num_frag_targs, 0)
            diffs = root_form_vecs[:, None, :] - fragment_form_vecs
            broken = F.one_hot(
                torch.clamp(num_broken_padded, min=0, max=self.max_broken_bonds).long(),
                num_classes=self.max_broken_bonds + 1,
            ).float()
            broken_bond_vec = None
            if self.inten_broken_bond_feats:
                if bond_feats is None:
                    raise ValueError("bond_feats is required when inten_broken_bond_feats=True")
                deg_f = bond_feats.sum(dim=2)
                if fast_inference:
                    term_deg_f = torch.matmul(frag_mask_padded, deg_f)
                    b_bf, n_bf, _, f_bf = bond_feats.shape
                    k_bf = frag_mask_padded.shape[1]
                    bf_m = torch.matmul(frag_mask_padded, bond_feats.reshape(b_bf, n_bf, n_bf * f_bf)).reshape(b_bf, k_bf, n_bf, f_bf)
                    term_quad_f = (bf_m * frag_mask_padded.unsqueeze(-1)).sum(dim=2)
                    broken_bond_vec = term_deg_f - term_quad_f
                else:
                    term_deg_f = torch.einsum("bki,bif->bkf", frag_mask_padded, deg_f)
                    quad_cols = [
                        (
                            frag_mask_padded
                            * torch.einsum("bij,bkj->bki", bond_feats[..., f_i], frag_mask_padded)
                        ).sum(dim=-1)
                        for f_i in range(bond_feats.shape[-1])
                    ]
                    broken_bond_vec = term_deg_f - torch.stack(quad_cols, dim=-1)
        root_tokens_expanded = root_tokens.expand(batch_size, max_frags, self.hidden_size)
        token_list = [
            root_tokens_expanded,
            self.embedder(fragment_form_vecs),
            self.embedder(diffs),
            broken,
        ]
        if self.embed_collision:
            if collision_engs is None:
                raise ValueError("collision_engs is required when embed_collision=True")
            token_list.append(self._collision_embedding(collision_engs)[:, None, :].expand(batch_size, max_frags, -1))
        if self.inten_broken_bond_feats:
            token_list.append(self.embedder(broken_bond_vec))
        if self.inten_instruments:
            if inten_instruments is None:
                raise ValueError("inten_instruments is required when inten_instruments is configured")
            inst_oh = F.one_hot(inten_instruments.long(), num_classes=len(self.inten_instruments)).float()
            token_list.append(inst_oh[:, None, :].expand(batch_size, max_frags, -1))
        root_token_embedded = self.token_mapper(torch.cat(token_list, dim=-1))
        frag_mask = torch.arange(max_frags, device=device).unsqueeze(0) >= num_frag_targs.unsqueeze(-1)
        memory = torch.cat([root_tokens, node_embeddings], dim=1)
        n_nodes = node_embeddings.shape[1]
        atom_pad = torch.arange(n_nodes, device=device).unsqueeze(0) >= num_atoms.unsqueeze(1)
        in_frag = frag_targs_padded.bool()
        membership = torch.where(in_frag, 0, 1)
        out_frag_neighbors = node_degrees.unsqueeze(1) - adj_times_mask
        membership = torch.where(in_frag & (out_frag_neighbors > 1e-06), 3, membership)
        membership = torch.where(~in_frag & (adj_times_mask > 1e-06), 4, membership)
        membership = torch.cat(
            [torch.full((batch_size, max_frags, 1), 2, dtype=membership.dtype, device=device), membership], dim=2
        )
        atom_pad = torch.cat([torch.zeros((batch_size, 1), dtype=atom_pad.dtype, device=device), atom_pad], dim=1)
        if fast_inference and not self.training:
            hidden = self._fast_membership_decoder(
                self.inten_decoder,
                tgt=root_token_embedded,
                memory=memory,
                group_embed=self.inten_group_embed.weight,
                membership=membership,
                atom_pad=atom_pad,
                tgt_key_padding_mask=frag_mask,
            )
        else:
            hidden = self.inten_decoder(
                tgt=root_token_embedded,
                memory=memory,
                group_embed=self.inten_group_embed.weight,
                membership=membership,
                atom_pad=atom_pad,
                tgt_key_padding_mask=frag_mask,
            )
        if self.inten_encoder_layers > 0:
            if torch.is_autocast_enabled(device.type):
                prev_fp = torch.backends.mha.get_fastpath_enabled()
                torch.backends.mha.set_fastpath_enabled(False)
                try:
                    for mod in self.inten_encoder.layers:
                        hidden = mod(hidden, src_key_padding_mask=frag_mask)
                    if self.inten_encoder.norm is not None:
                        hidden = self.inten_encoder.norm(hidden)
                finally:
                    torch.backends.mha.set_fastpath_enabled(prev_fp)
            else:
                hidden = self.inten_encoder(hidden, src_key_padding_mask=frag_mask)

        fragment_mass, valid_pos = self._compute_masses_and_valid(
            frag_targs,
            num_frag_targs,
            fragment_form_vecs,
            frag_mask,
            atom_hs,
            total_hs,
            adduct_mass_shifts,
            masses,
            self.losses,
            adducts=adducts,
            include_adduct_ions=self.adduct_ion_channels,
            include_cl_fragment=self.cl_fragment_channel,
            include_pos_adducts=self.pos_adduct_channels,
            root_form_vecs=root_form_vecs,
        )
        with torch.amp.autocast(device_type=device.type, enabled=False):
            hidden_f = hidden.float()
            inten_base = self.inten_activation(self.output_map(hidden_f))
            inten_parts = [inten_base]
            if self.losses:
                ext_logits = self.output_map_ext(hidden_f).view(batch_size, max_frags, len(self.losses), self.output_size)
                gate = apply_nonneg_gate(self.output_ext_gate.float(), self.gate_type).view(1, 1, len(self.losses), 1)
                inten_ext = (self.inten_activation(ext_logits) * gate).reshape(batch_size, max_frags, -1)
                inten_parts.append(inten_ext)
            mol_ctx = None
            if self.adduct_ion_channels or self.pos_adduct_channels:
                valid_f = (~frag_mask).float().unsqueeze(-1)
                mol_ctx = (hidden_f * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
            if self.adduct_ion_channels:
                if self.cl_fragment_channel:
                    cl_logits = self.output_map_cl(hidden_f)
                    cl_gate = apply_nonneg_gate(self.output_cl_gate.float(), self.gate_type).view(1, 1, 1)
                    inten_parts.append(self.inten_activation(cl_logits) * cl_gate)
                ion_gate = apply_nonneg_gate(self.adduct_ion_gate.float(), self.gate_type).view(1, 2)
                ion_inten = self.inten_activation(self.adduct_ion_head(mol_ctx)) * ion_gate
                ion_row0 = F.pad(ion_inten, (0, self.output_size - 2))
                if max_frags == 0:
                    inten_ion = torch.zeros((batch_size, 0, self.output_size), device=device, dtype=ion_row0.dtype)
                elif max_frags == 1:
                    inten_ion = ion_row0.unsqueeze(1)
                else:
                    ion_rest = torch.zeros((batch_size, max_frags - 1, self.output_size), device=device, dtype=ion_row0.dtype)
                    inten_ion = torch.cat([ion_row0.unsqueeze(1), ion_rest], dim=1)
                inten_parts.append(inten_ion)
            if self.pos_adduct_channels:
                pa_logits = self.output_map_pos_adduct(hidden_f).view(
                    batch_size, max_frags, POS_ADDUCT_CHANNEL_COUNT, self.output_size
                )
                pa_gate = apply_nonneg_gate(self.output_pos_adduct_gate.float(), self.gate_type).view(
                    1, 1, POS_ADDUCT_CHANNEL_COUNT, 1
                )
                inten_pa = (self.inten_activation(pa_logits) * pa_gate).reshape(batch_size, max_frags, -1)
                inten_parts.append(inten_pa)
                pi_gate = apply_nonneg_gate(self.pos_adduct_ion_gate.float(), self.gate_type).view(1, POS_ADDUCT_ION_COUNT)
                pi_inten = self.inten_activation(self.pos_adduct_ion_head(mol_ctx)) * pi_gate
                pi_row0 = F.pad(pi_inten, (0, self.output_size - POS_ADDUCT_ION_COUNT))
                if max_frags == 0:
                    inten_pi = torch.zeros((batch_size, 0, self.output_size), device=device, dtype=pi_row0.dtype)
                elif max_frags == 1:
                    inten_pi = pi_row0.unsqueeze(1)
                else:
                    pi_rest = torch.zeros((batch_size, max_frags - 1, self.output_size), device=device, dtype=pi_row0.dtype)
                    inten_pi = torch.cat([pi_row0.unsqueeze(1), pi_rest], dim=1)
                inten_parts.append(inten_pi)
            inten_all = torch.cat(inten_parts, dim=-1) if len(inten_parts) > 1 else inten_base

            valid_flat = valid_pos.reshape(batch_size, max_frags, -1)
            inten_all = inten_all.float().masked_fill(~valid_flat, 0.0).reshape(batch_size, -1)
        return {
            "masses": fragment_mass.reshape(batch_size, -1),
            "inten": inten_all,
            "valid_pos": valid_flat.reshape(batch_size, -1),
        }

    def inten_calculation(
        self,
        root_tokens,
        node_embeddings,
        frag_targs,
        num_frag_targs,
        root_form_vecs,
        atom_form_vecs,
        num_atoms,
        atom_hs,
        total_hs,
        adj_matrices,
        adduct_mass_shifts,
        masses,
        collision_engs=None,
        bond_feats=None,
        inten_instruments=None,
        adducts=None,
    ):
        res = self._inten_forward(
            root_tokens,
            node_embeddings,
            frag_targs,
            num_frag_targs,
            root_form_vecs,
            atom_form_vecs,
            num_atoms,
            atom_hs,
            total_hs,
            adj_matrices,
            adduct_mass_shifts,
            masses,
            collision_engs=collision_engs,
            bond_feats=bond_feats,
            inten_instruments=inten_instruments,
            adducts=adducts,
        )
        return {"output": torch.stack((res["masses"], res["inten"]), dim=-1)}

    @torch.no_grad()
    def valid_candidate_masses(
        self,
        batch: dict,
        prop: dict | None = None,
        extra_losses: tuple[str, ...] = (),
        include_adduct_ions: bool | None = None,
        include_cl_fragment: bool | None = None,
        include_pos_adducts: bool | None = None,
    ) -> list[np.ndarray]:
        """Return physically valid proposed fragment masses per molecule (`valid_pos & mass > 0`).

        Fixes prior loss_coverage.py's bug that included invalid H-shift masses where valid_pos was False.
        Can evaluate with `extra_losses=()` or `extra_losses=("H2O", "2H2O")` on any checkpoint.
        """
        prop = prop or self.proposals(batch)
        frag_targs = prop["fragments"]
        num_frag_targs = prop["counts"]
        device = frag_targs.device
        batch_size = batch["num_atoms"].shape[0]
        atom_form_vecs_padded = nn_utils.pad_packed_tensor(batch["atom_form_vecs"], batch["num_atoms"], 0)
        expanded_atom_form_vecs = torch.repeat_interleave(atom_form_vecs_padded, num_frag_targs, dim=0)
        fragment_form_vecs_flat = torch.sum(expanded_atom_form_vecs * frag_targs.unsqueeze(-1).float(), dim=1)
        fragment_form_vecs = nn_utils.pad_packed_tensor(fragment_form_vecs_flat, num_frag_targs, 0)
        max_frags = fragment_form_vecs.shape[1]
        frag_mask = torch.arange(max_frags, device=device).unsqueeze(0) >= num_frag_targs.unsqueeze(-1)
        use_ion = self.adduct_ion_channels if include_adduct_ions is None else bool(include_adduct_ions)
        if include_cl_fragment is None:
            use_cl = self.cl_fragment_channel if include_adduct_ions is None else use_ion
        else:
            use_cl = bool(include_cl_fragment) and use_ion
        use_pos_ad = self.pos_adduct_channels if include_pos_adducts is None else bool(include_pos_adducts)
        fragment_mass, valid_pos = self._compute_masses_and_valid(
            frag_targs,
            num_frag_targs,
            fragment_form_vecs,
            frag_mask,
            batch["atom_hs"],
            batch["total_hs"],
            batch["adduct_mass_shifts"],
            batch["masses"],
            tuple(extra_losses),
            adducts=batch.get("adducts"),
            include_adduct_ions=use_ion,
            include_cl_fragment=use_cl,
            include_pos_adducts=use_pos_ad,
            root_form_vecs=batch.get("root_form_vecs"),
        )
        m_np = fragment_mass.reshape(batch_size, -1).detach().cpu().numpy().astype(np.float64)
        v_np = valid_pos.reshape(batch_size, -1).detach().cpu().numpy()
        counts_np = num_frag_targs.detach().cpu().numpy()
        per = int(valid_pos.shape[2]) * int(valid_pos.shape[3])
        out = []
        for i in range(batch_size):
            k = int(counts_np[i]) * per
            vals = m_np[i, :k][v_np[i, :k]]
            out.append(np.sort(np.unique(vals)) if len(vals) else np.zeros(0, dtype=np.float64))
        return out

    # ------------------------------------------------------------------------------------------------ inference
    def forward(
        self,
        graphormer_input,
        num_atoms,
        adducts,
        collision_engs,
        root_form_vecs,
        masses,
        adduct_mass_shifts,
        atom_form_vecs,
        adj_matrices,
        atom_hs,
        total_hs,
        instruments=None,
        root_graph=None,
        inten_instruments=None,
        is_timstof=None,
        _unique_mol_idx=None,
        _mol_inv_idx=None,
        unique_graphormer=None,
        mol_idx=None,
        fast_inference: bool = False,
    ):
        batch = {
            "graphormer": graphormer_input,
            "num_atoms": num_atoms,
            "adducts": adducts,
            "collision_engs": collision_engs,
            "root_form_vecs": root_form_vecs,
            "masses": masses,
            "adduct_mass_shifts": adduct_mass_shifts,
            "atom_form_vecs": atom_form_vecs,
            "adj_matrices": adj_matrices,
            "atom_hs": atom_hs,
            "total_hs": total_hs,
            "instruments": instruments,
            "inten_instruments": inten_instruments,
            "is_timstof": is_timstof,
            "unique_graphormer": unique_graphormer,
            "mol_idx": mol_idx,
            "fast_inference": fast_inference,
        }
        if _unique_mol_idx is not None and _mol_inv_idx is not None:
            batch["_unique_mol_idx"] = _unique_mol_idx
            batch["_mol_inv_idx"] = _mol_inv_idx
        prop = self.proposals(batch)
        m, i, _, counts = self.spectrum_rows(batch, prop)
        return {
            "inten_pred_end_to_end": {"output": torch.stack((m, i), dim=-1)},
            "frags_pred": {"fragments": prop["fragments"], "fragment_count": counts},
        }

    def predict_multi_setting(
        self,
        smi: str,
        settings: list[tuple[float, str, str]],
        device: str | torch.device = "cpu",
    ) -> dict[str, list[torch.Tensor]]:
        """Predict one molecule across multiple `(collision_eng, adduct, instrument)` settings in one batched pass.

        Computes `features_of(smi)` once and caches Graphormer `graph_attn_bias` across settings (bit-exact vs
        separate `predict_mol` calls).
        """
        self.eval()
        self.requires_grad_(False)
        k = len(settings)
        if k == 0:
            return {"spec": [], "frag": []}
        feat = features_of(smi)
        energies = [s[0] for s in settings]
        adducts = [s[1] for s in settings]
        instruments = [s[2] for s in settings]
        cpu_batch = prepare([feat] * k, energies, adducts, instruments, self.inten_instruments)
        validate_batch_indices(cpu_batch, self)
        batch = to_device(cpu_batch, device)
        uniq_idx = torch.tensor([0], dtype=torch.long, device=batch["num_atoms"].device) if k > 1 else None
        inv_idx = torch.zeros(k, dtype=torch.long, device=batch["num_atoms"].device) if k > 1 else None
        from pipeline.amp_utils import amp_context

        with torch.inference_mode(), amp_context(batch["num_atoms"].device):
            pred = self.forward(
                batch["graphormer"],
                batch["num_atoms"],
                batch["adducts"],
                batch["collision_engs"],
                root_form_vecs=batch["root_form_vecs"],
                masses=batch["masses"],
                adduct_mass_shifts=batch["adduct_mass_shifts"],
                atom_form_vecs=batch["atom_form_vecs"],
                adj_matrices=batch["adj_matrices"],
                atom_hs=batch["atom_hs"],
                total_hs=batch["total_hs"],
                instruments=batch["instruments"],
                inten_instruments=batch.get("inten_instruments"),
                is_timstof=batch.get("is_timstof"),
                _unique_mol_idx=uniq_idx,
                _mol_inv_idx=inv_idx,
            )
            return self._assemble_spec_frag(pred, batch["adduct_mass_shifts"])

    def predict_multi_energy(
        self,
        smi: str,
        energies: list[float],
        adduct: str = "[M+H]+",
        device: str | torch.device = "cpu",
        instrument: str = "timsTOF",
    ) -> dict[str, list[torch.Tensor]]:
        """Predict one molecule across multiple collision energies (e.g. [20.0, 40.0, 60.0]) with bit-exact attn-bias caching."""
        return self.predict_multi_setting(smi, [(float(e), adduct, instrument) for e in energies], device=device)

    def _assemble_spec_frag(self, pred, adduct_mass_shifts):
        output = pred["inten_pred_end_to_end"]["output"]
        frags = pred["frags_pred"]
        per = self.shifts * self.output_size
        counts = frags["fragment_count"]
        fragments = nn_utils.pad_packed_tensor(frags["fragments"], counts, 0)
        # Single host transfer of counts avoids per-item .item() CUDA sync barriers inside the loop (0.0 diff).
        counts_list = counts.detach().cpu().tolist()
        out = {"spec": [], "frag": []}
        for i, n in enumerate(counts_list):
            n_int = int(n)
            out["spec"].append(output[i, : n_int * per, :])
            out["frag"].append(fragments[i, :n_int].repeat_interleave(per, dim=0))
        return out

    def predict_mol(
        self,
        smi,
        collision_eng,
        adduct,
        device,
        instrument=None,
        *,
        bit_exact: bool | None = None,
        precomputed_feats: list[dict] | None = None,
        forward_fn=None,
    ):
        """Drop-in replacement for CheckpointGLACIER.predict_mol supporting `timsTOF`."""
        self.eval()
        self.requires_grad_(False)
        batched_input = not isinstance(smi, str)
        if not batched_input:
            smi = [smi]
            collision_eng = [collision_eng]
            adduct = [adduct]
            instrument = [instrument] if instrument is not None else ["QTOF"]
        else:
            if instrument is None:
                instrument = ["QTOF"] * len(smi)
        feats = precomputed_feats if precomputed_feats is not None else features_of_batch(smi)
        cpu_batch = prepare(feats, list(collision_eng), list(adduct), list(instrument), self.inten_instruments)
        validate_batch_indices(cpu_batch, self)
        from pipeline.amp_utils import amp_context
        from pipeline.gpu_accel import to_device_async

        batch = to_device_async(cpu_batch, device, pin_if_cuda=True)
        run_fwd = self.forward if forward_fn is None else forward_fn

        with torch.inference_mode(), amp_context(batch["num_atoms"].device, bit_exact=bit_exact):
            pred = run_fwd(
                batch["graphormer"],
                batch["num_atoms"],
                batch["adducts"],
                batch["collision_engs"],
                root_form_vecs=batch["root_form_vecs"],
                masses=batch["masses"],
                adduct_mass_shifts=batch["adduct_mass_shifts"],
                atom_form_vecs=batch["atom_form_vecs"],
                adj_matrices=batch["adj_matrices"],
                atom_hs=batch["atom_hs"],
                total_hs=batch["total_hs"],
                instruments=batch["instruments"],
                inten_instruments=batch.get("inten_instruments"),
                is_timstof=batch.get("is_timstof"),
            )
            out = self._assemble_spec_frag(pred, batch["adduct_mass_shifts"])
        return out if batched_input else {k: v[0] for k, v in out.items()}


# ---------------------------------------------------------------------------------------------------- featurisation
_PROCESSOR: TreeProcessor | None = None


def processor() -> TreeProcessor:
    global _PROCESSOR
    if _PROCESSOR is None:
        _PROCESSOR = TreeProcessor(pe_embed_k=14, root_encode="graphormer", embed_elem_group=True, multi_hop_max_dist=10)
    return _PROCESSOR


def _compact_graph_to_glacier_g(cg: dict, mol, compact_edge_input: bool = True) -> dict:
    """Convert a `pipeline.fast_chem.batch_compact_graphs` dict into `TreeProcessor.create_graphormer_input` format."""
    from rdkit import Chem

    na = int(cg["num_atoms"])
    x_np = np.asarray(cg["x"], dtype=np.float32).copy()
    # Replace RWPE tail [75:89] with TreeProcessor.get_pe_for_tensor for 0.0 ULP bit-exact parity with archived GLACIER
    if x_np.shape[1] > 75:
        x_base = torch.from_numpy(x_np[:, :75])
        x = torch.cat((x_base, processor().get_pe_for_tensor(mol, x_base)), dim=-1).float()
    else:
        x = torch.from_numpy(x_np)
    sp_np = np.asarray(cg["spatial_pos"], dtype=np.int64)
    spatial_pos = torch.from_numpy(sp_np)
    degree = torch.from_numpy(np.asarray(cg["degree"], dtype=np.int64))
    bf_np = np.asarray(cg["bond_feats"], dtype=np.float32)
    pe_np = np.asarray(cg["path_edge_idx"])
    if pe_np.shape[2] > 0:
        is_bond = sp_np == 1
        direct_idx = np.where(is_bond, pe_np[:, :, 0], 0)
        aet_np = bf_np[direct_idx].copy()
        # Restore exact float32 bond polarity |q_i - q_j| in column 29 (truncated to int in compact bond_feats for edge_input)
        if aet_np.shape[2] > 29:
            gast_col = 75 - common.ELEMENT_GROUP_DIM - 2
            q = x_np[:, gast_col]
            aet_np[:, :, 29] = np.where(is_bond, np.abs(q[:, None] - q[None, :]), 0.0).astype(np.float32)
        attn_edge_type = torch.from_numpy(aet_np)
    else:
        attn_edge_type = torch.zeros((na, na, bf_np.shape[1]), dtype=torch.float32)
    if compact_edge_input and bf_np.size > 0:
        mn, mx = float(bf_np.min()), float(bf_np.max())
        if 0.0 <= mn and mx <= 255.0:
            edge_input = torch.from_numpy(bf_np.astype(np.uint8)[pe_np])
        else:
            edge_input = torch.from_numpy(bf_np.astype(np.int64)[pe_np])
    else:
        edge_input = torch.from_numpy(bf_np.astype(np.int64)[pe_np])
    attn_bias = torch.zeros((na + 1, na + 1), dtype=torch.float32)
    return {
        "x": x,
        "attn_bias": attn_bias,
        "attn_edge_type": attn_edge_type,
        "spatial_pos": spatial_pos,
        "degree": degree,
        "edge_input": edge_input,
        "num_atoms": na,
    }


def _atom_payload_of(smiles: str, mol) -> dict:
    from rdkit import Chem

    engine = AtomTable(smiles)
    atom_form = np.stack([common.formula_to_dense(f"{s}H{h}") for s, h in zip(engine.atom_symbols, engine.atom_hs)], axis=0)
    return {
        "adj": torch.from_numpy(Chem.rdmolops.GetAdjacencyMatrix(mol, useBO=True)).float(),
        "masses": torch.from_numpy(engine.atom_weights_h),
        "atom_hs": torch.tensor(engine.atom_hs),
        "total_hs": int(engine.total_hs),
        "root_form": torch.from_numpy(common.formula_to_dense(common.form_from_smi(smiles))),
        "atom_form": torch.from_numpy(atom_form),
    }


def _is_canonical_heavy_smiles(smiles: str, mol) -> bool:
    from rdkit import Chem

    try:
        mol_no_h = Chem.RemoveHs(mol)
        return Chem.MolToSmiles(mol_no_h, isomericSmiles=True, canonical=True) == smiles
    except Exception:  # noqa: BLE001
        return False


def features_of(smiles: str, compact_edge_input: bool = True, *, canonicalized: bool = False) -> dict:
    """Compute one molecule's Graphormer and atom tensors on the fly (canonical GLACIER SMILES).

    Uses `pipeline.fast_chem.batch_compact_graphs` when available and `smiles` is already canonical (preserving
    exact atom ordering with `AtomTable(smiles)`), falling back cleanly to `TreeProcessor.create_graphormer_input`
    otherwise. With `compact_edge_input=True`, stores `edge_input` as `uint8` (verified values in {0, 1} from
    `_features.py`), cutting in-memory worker cache footprint by 8x (~165 KB/mol vs ~1.32 MB/mol) with bit-identical
    float32 conversion inside `prepare()`.
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles!r}")
    g = None
    try:
        from pipeline import fast_chem

        if fast_chem.is_available() and (canonicalized or _is_canonical_heavy_smiles(smiles, mol)):
            cg = fast_chem.batch_compact_graphs(
                [smiles],
                strip_stereo=False,
                multi_hop_max_dist=10,
                spatial_pos_max=1024,
                fp16_x=False,
                n_threads=1,
            )[0]
            if cg is not None and int(cg["num_atoms"]) == mol.GetNumAtoms():
                g = _compact_graph_to_glacier_g(cg, mol, compact_edge_input=compact_edge_input)
    except Exception:  # noqa: BLE001
        g = None
    if g is None:
        tp = processor()
        g = tp.create_graphormer_input(mol=mol, multi_hop_max_dist=tp.multi_hop_max_dist)
        if compact_edge_input:
            ei = g["edge_input"]
            if ei.numel() > 0:
                mn, mx = int(ei.min()), int(ei.max())
                if 0 <= mn and mx <= 255:
                    g = {**g, "edge_input": ei.to(torch.uint8)}
    return {"g": g, **_atom_payload_of(smiles, mol)}


def features_of_batch(
    smiles_list: list[str] | tuple[str, ...],
    compact_edge_input: bool = True,
    n_threads: int | None = None,
    *,
    canonicalized: bool = False,
) -> list[dict]:
    """Batch-compute `features_of()` dicts using OpenMP `pipeline.fast_chem.batch_compact_graphs` when available."""
    smis = list(smiles_list)
    if not smis:
        return []
    from rdkit import Chem

    mols: list = []
    canon_flags: list[bool] = []
    for s in smis:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            raise ValueError(f"invalid SMILES: {s!r}")
        mols.append(mol)
        canon_flags.append(True if canonicalized else _is_canonical_heavy_smiles(s, mol))

    cgs: list[dict | None] | None = None
    fast_indices = [i for i, ok in enumerate(canon_flags) if ok]
    if fast_indices:
        try:
            from pipeline import fast_chem

            if fast_chem.is_available():
                fast_cgs = fast_chem.batch_compact_graphs(
                    [smis[i] for i in fast_indices],
                    strip_stereo=False,
                    multi_hop_max_dist=10,
                    spatial_pos_max=1024,
                    fp16_x=False,
                    n_threads=n_threads,
                )
                cgs = [None] * len(smis)
                for idx_f, cg in zip(fast_indices, fast_cgs):
                    cgs[idx_f] = cg
        except Exception:  # noqa: BLE001
            cgs = None
    if cgs is None:
        return [features_of(s, compact_edge_input=compact_edge_input) for s in smis]

    out: list[dict] = []
    for s, mol, cg in zip(smis, mols, cgs):
        if cg is not None and int(cg["num_atoms"]) == mol.GetNumAtoms():
            g = _compact_graph_to_glacier_g(cg, mol, compact_edge_input=compact_edge_input)
            out.append({"g": g, **_atom_payload_of(s, mol)})
        else:
            out.append(features_of(s, compact_edge_input=compact_edge_input))
    return out


_ORIG_FEATURES_OF = features_of


def prepare(
    feats: list[dict],
    energies: list[float],
    adducts: list[str],
    instruments: list[str],
    inten_instruments: tuple[str, ...] | list[str] = INTEN_INSTRUMENTS,
) -> dict:
    """Collate per-row `features_of()` dicts into padded batch tensors matching `predict_mol`."""
    b = len(feats)
    gs = [f["g"] for f in feats]
    num_atoms = torch.tensor([g["num_atoms"] for g in gs], dtype=torch.long)
    n = max(g["x"].shape[0] for g in gs)
    dist = max(g["edge_input"].shape[2] for g in gs)
    nf, ef = gs[0]["x"].shape[1], gs[0]["attn_edge_type"].shape[2]
    x = torch.zeros([b, n, nf], dtype=torch.float32)
    attn_bias = torch.full([b, n + 1, n + 1], -99999.0, dtype=torch.float32)
    attn_edge_type = torch.zeros([b, n, n, ef], dtype=torch.float32)
    spatial_pos = torch.zeros([b, n, n], dtype=torch.long)
    degree = torch.zeros([b, n], dtype=torch.long)
    edge_input = torch.zeros([b, n, n, dist, ef], dtype=torch.float32)
    adj = torch.zeros([b, n, n], dtype=torch.float32)
    for i, g in enumerate(gs):
        k = g["x"].shape[0]
        x[i, :k] = g["x"]
        attn_bias[i, : k + 1, : k + 1] = g["attn_bias"]
        attn_edge_type[i, :k, :k] = g["attn_edge_type"]
        spatial_pos[i, :k, :k] = g["spatial_pos"]
        degree[i, :k] = g["degree"]
        edge_input[i, :k, :k, : g["edge_input"].shape[2]] = g["edge_input"].float()
        adj[i, :k, :k] = feats[i]["adj"]
    glacier_adducts = [normalize_glacier_adduct(a) for a in adducts]
    # Protonated positive-family CID/HCD fragments ([M+H]+, [M+NH4]+, [M-H2O+H]+, [M-2H2O+H]+) share protonated
    # [F+H]+ / [F]+. fragment physics while passing their true adduct index to Graphormer; sodiated [M+Na]+ keeps
    # ion2mass["[M+Na]+"] bit-for-bit unchanged. Negative-mode CID/HCD fragments below [M-H]- are deprotonated ions
    # ([F-H]-, mode 0) and radical anions ([F]-., mode 1) across [M-H]-, formate [M+CHO2]-, [M+Cl]-, and [M-H2O-H]-.
    shift = torch.tensor(
        [
            [
                (
                    common.ion2mass["[M+H]+"]
                    if a in PROTONATED_FRAGMENT_ADDUCTS
                    else common.ion2mass[a]
                )
                if common.is_positive_adduct(a)
                else common.ion2mass["[M-H]-"],
                -common.ELECTRON_MASS if common.is_positive_adduct(a) else common.ELECTRON_MASS,
            ]
            for a in glacier_adducts
        ]
    )
    atom_form_padded = torch.nn.utils.rnn.pad_sequence([f["atom_form"] for f in feats], batch_first=True)
    root_inst = [common.instrument2onehot_pos[ROOT_INSTRUMENT_MAP[i]] for i in instruments]
    out = {
        "graphormer": {
            "x": x,
            "attn_bias": attn_bias,
            "attn_edge_type": attn_edge_type,
            "spatial_pos": spatial_pos,
            "degree": degree,
            "edge_input": edge_input,
        },
        "num_atoms": num_atoms,
        "adducts": torch.tensor([common.ion2onehot_pos[a] for a in glacier_adducts], dtype=torch.float),
        "collision_engs": torch.tensor(energies, dtype=torch.float),
        "instruments": torch.tensor(root_inst, dtype=torch.float),
        "is_timstof": torch.tensor([1.0 if i == "timsTOF" else 0.0 for i in instruments], dtype=torch.float32),
        "root_form_vecs": torch.stack([f["root_form"] for f in feats]),
        "masses": torch.nn.utils.rnn.pad_sequence([f["masses"] for f in feats], batch_first=True),
        "adduct_mass_shifts": shift,
        "atom_form_vecs": nn_utils.pack_padded_tensor(atom_form_padded, lengths=num_atoms),
        "adj_matrices": adj,
        "atom_hs": torch.nn.utils.rnn.pad_sequence([f["atom_hs"] for f in feats], batch_first=True),
        "total_hs": torch.tensor([f["total_hs"] for f in feats], dtype=torch.long),
    }
    if inten_instruments:
        imap = {name: idx for idx, name in enumerate(inten_instruments)}
        out["inten_instruments"] = torch.tensor([imap[i] for i in instruments], dtype=torch.long)
    return out


def prepare_dedup(
    unique_feats: list[dict],
    mol_idx: list[int],
    energies: list[float],
    adducts: list[str],
    instruments: list[str],
    inten_instruments: tuple[str, ...] | list[str] = INTEN_INSTRUMENTS,
) -> dict:
    """Collate multi-(adduct, energy, instrument) batch while materializing Graphormer tensors (`edge_input`,
    `spatial_pos`, `attn_bias`, `attn_edge_type`, `degree`, `x`) strictly ONCE per unique molecule in `unique_feats`.

    Cuts H2D bandwidth, VRAM footprint, and `GraphAttnBias` compute by ~2.5-3x on 20/40/60 eV multi-energy batches
    with exact FP32 parity (< 1e-5)."""
    u = len(unique_feats)
    b = len(mol_idx)
    ugs = [f["g"] for f in unique_feats]
    n = max(g["x"].shape[0] for g in ugs)
    dist = max(g["edge_input"].shape[2] for g in ugs)
    nf, ef = ugs[0]["x"].shape[1], ugs[0]["attn_edge_type"].shape[2]
    ux = torch.zeros([u, n, nf], dtype=torch.float32)
    u_attn_bias = torch.full([u, n + 1, n + 1], -99999.0, dtype=torch.float32)
    u_attn_edge_type = torch.zeros([u, n, n, ef], dtype=torch.float32)
    u_spatial_pos = torch.zeros([u, n, n], dtype=torch.long)
    u_degree = torch.zeros([u, n], dtype=torch.long)
    u_edge_input = torch.zeros([u, n, n, dist, ef], dtype=torch.float32)
    u_adj = torch.zeros([u, n, n], dtype=torch.float32)
    for i, g in enumerate(ugs):
        k = g["x"].shape[0]
        ux[i, :k] = g["x"]
        u_attn_bias[i, : k + 1, : k + 1] = g["attn_bias"]
        u_attn_edge_type[i, :k, :k] = g["attn_edge_type"]
        u_spatial_pos[i, :k, :k] = g["spatial_pos"]
        u_degree[i, :k] = g["degree"]
        u_edge_input[i, :k, :k, : g["edge_input"].shape[2]] = g["edge_input"].float()
        u_adj[i, :k, :k] = unique_feats[i]["adj"]

    mol_idx_t = torch.tensor(mol_idx, dtype=torch.long)
    feats = [unique_feats[i] for i in mol_idx]
    num_atoms = torch.tensor([f["g"]["num_atoms"] for f in feats], dtype=torch.long)
    glacier_adducts = [normalize_glacier_adduct(a) for a in adducts]
    shift = torch.tensor(
        [
            [
                (
                    common.ion2mass["[M+H]+"]
                    if a in PROTONATED_FRAGMENT_ADDUCTS
                    else common.ion2mass[a]
                )
                if common.is_positive_adduct(a)
                else common.ion2mass["[M-H]-"],
                -common.ELECTRON_MASS if common.is_positive_adduct(a) else common.ELECTRON_MASS,
            ]
            for a in glacier_adducts
        ]
    )
    atom_form_padded = torch.nn.utils.rnn.pad_sequence([f["atom_form"] for f in feats], batch_first=True)
    root_inst = [common.instrument2onehot_pos[ROOT_INSTRUMENT_MAP[i]] for i in instruments]
    unique_graphormer = {
        "x": ux,
        "attn_bias": u_attn_bias,
        "attn_edge_type": u_attn_edge_type,
        "spatial_pos": u_spatial_pos,
        "degree": u_degree,
        "edge_input": u_edge_input,
    }
    out = {
        "graphormer": unique_graphormer,
        "unique_graphormer": unique_graphormer,
        "mol_idx": mol_idx_t,
        "num_atoms": num_atoms,
        "adducts": torch.tensor([common.ion2onehot_pos[a] for a in glacier_adducts], dtype=torch.float),
        "collision_engs": torch.tensor(energies, dtype=torch.float),
        "instruments": torch.tensor(root_inst, dtype=torch.float),
        "is_timstof": torch.tensor([1.0 if i == "timsTOF" else 0.0 for i in instruments], dtype=torch.float32),
        "root_form_vecs": torch.stack([f["root_form"] for f in feats]),
        "masses": torch.nn.utils.rnn.pad_sequence([f["masses"] for f in feats], batch_first=True),
        "adduct_mass_shifts": shift,
        "atom_form_vecs": nn_utils.pack_padded_tensor(atom_form_padded, lengths=num_atoms),
        "adj_matrices": u_adj[mol_idx_t],
        "atom_hs": torch.nn.utils.rnn.pad_sequence([f["atom_hs"] for f in feats], batch_first=True),
        "total_hs": torch.tensor([f["total_hs"] for f in feats], dtype=torch.long),
    }
    if inten_instruments:
        imap = {name: idx for idx, name in enumerate(inten_instruments)}
        out["inten_instruments"] = torch.tensor([imap[i] for i in instruments], dtype=torch.long)
    return out


def to_device(obj, device: str | torch.device, _memo: dict[int, object] | None = None):
    """Recursively move tensors inside dicts/lists/tuples to `device`, preserving shared object identity
    (so deduplicated `unique_graphormer` / `graphormer` dicts and tensors are transferred strictly once)."""
    if _memo is None:
        _memo = {}
    obj_id = id(obj)
    if obj_id in _memo:
        return _memo[obj_id]
    if isinstance(obj, torch.Tensor):
        res = obj.to(device, non_blocking=True)
        _memo[obj_id] = res
        return res
    if isinstance(obj, dict):
        res = {k: to_device(v, device, _memo) for k, v in obj.items()}
        _memo[obj_id] = res
        return res
    if isinstance(obj, list):
        res = [to_device(v, device, _memo) for v in obj]
        _memo[obj_id] = res
        return res
    if isinstance(obj, tuple):
        res = tuple(to_device(v, device, _memo) for v in obj)
        _memo[obj_id] = res
        return res
    return obj


def merged(net: TrainableGLACIER, masses_row: torch.Tensor, inten_row: torch.Tensor, n_fragments: int):
    """Coalesce one molecule's fragment rows into (mz, intensity) via pipeline.glacier.merge_rows."""
    k = int(n_fragments) * net.shifts * net.output_size
    m = masses_row[:k].detach().cpu().numpy().astype(np.float64)
    it = inten_row[:k].detach().cpu().numpy().astype(np.float64)
    return merge_rows(m, it, float(net.upper_limit), int(net.num_bins))


def pack_fragments_bitmask(fragments: torch.Tensor, counts: torch.Tensor, num_atoms: torch.Tensor) -> list[np.ndarray]:
    """Pack per-molecule boolean fragment masks into compact uint64 bitmasks (2 words for <= 100 atoms)."""
    padded = nn_utils.pad_packed_tensor(fragments, counts, 0).detach().cpu().numpy().astype(bool)
    counts_np = counts.detach().cpu().numpy()
    nat_np = num_atoms.detach().cpu().numpy()
    out = []
    for i in range(len(counts_np)):
        nf, na = int(counts_np[i]), int(nat_np[i])
        arr = padded[i, :nf, :na]
        n_words = (na + 63) // 64
        words = np.zeros((nf, n_words), dtype=np.uint64)
        for bit in range(na):
            w, b = divmod(bit, 64)
            words[:, w] |= arr[:, bit].astype(np.uint64) << np.uint64(b)
        out.append(words)
    return out


def unpack_fragments_bitmask(
    bitmasks: list[np.ndarray], num_atoms: torch.Tensor, device: str | torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack list of per-molecule uint64 fragment bitmasks into packed (fragments_bool, counts) on `device`."""
    max_n = int(num_atoms.max().item())
    counts = torch.tensor([len(bm) for bm in bitmasks], dtype=torch.long, device=device)
    parts = []
    for bm, na in zip(bitmasks, num_atoms.tolist()):
        nf = len(bm)
        mat = np.zeros((nf, max_n), dtype=bool)
        for bit in range(na):
            w, b = divmod(bit, 64)
            mat[:, bit] = ((bm[:, w] >> np.uint64(b)) & np.uint64(1)) != 0
        parts.append(torch.from_numpy(mat))
    return torch.cat(parts, dim=0).to(device, non_blocking=True), counts


def is_timstof_checkpoint(path: str | Path) -> bool:
    """Return True when `path` is a TrainableGLACIER timsTOF checkpoint (not the archived glacier_msg.ckpt)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict):
        return False
    if (
        ck.get("checkpoint_kind") == "glacier_timstof_v1"
        or "inten_instruments" in ck
        or "gate_type" in ck
        or "adduct_ion_channels" in ck
        or "pos_adduct_channels" in ck
    ):
        return True
    sd = ck.get("state_dict") or {}
    return any(
        k.startswith(
            (
                "output_map_ext.",
                "inten_root_module.",
                "output_ext_gate",
                "output_map_cl.",
                "output_cl_gate",
                "adduct_ion_head.",
                "adduct_ion_gate",
                "output_map_pos_adduct.",
                "output_pos_adduct_gate",
                "pos_adduct_ion_head.",
                "pos_adduct_ion_gate",
            )
        )
        for k in sd
    )


_CAPABILITY_CACHE: dict[tuple[str, int, int], dict] = {}


def checkpoint_capabilities(path: str | Path) -> dict:
    """Inspect a GLACIER checkpoint's optional v2/v3 channel flags (cached by path/mtime/size, stub-safe)."""
    default = {
        "is_timstof": False,
        "adduct_ion_channels": False,
        "cl_fragment_channel": False,
        "pos_adduct_channels": False,
        "supported_adducts": (),
    }
    try:
        p = Path(path).resolve()
        st = p.stat()
    except OSError:
        return dict(default)
    cache_key = (str(p), int(st.st_mtime_ns), int(st.st_size))
    if cache_key in _CAPABILITY_CACHE:
        return dict(_CAPABILITY_CACHE[cache_key])
    try:
        ck = torch.load(p, map_location="cpu", weights_only=True)
        if not isinstance(ck, dict):
            _CAPABILITY_CACHE[cache_key] = dict(default)
            return dict(default)
        sd = ck.get("state_dict") or {}
        is_t = bool(
            ck.get("checkpoint_kind") == "glacier_timstof_v1"
            or "inten_instruments" in ck
            or "gate_type" in ck
            or "adduct_ion_channels" in ck
            or "pos_adduct_channels" in ck
            or any(
                k.startswith(
                    (
                        "output_map_ext.",
                        "inten_root_module.",
                        "output_ext_gate",
                        "output_map_cl.",
                        "output_cl_gate",
                        "adduct_ion_head.",
                        "adduct_ion_gate",
                        "output_map_pos_adduct.",
                        "output_pos_adduct_gate",
                        "pos_adduct_ion_head.",
                        "pos_adduct_ion_gate",
                    )
                )
                for k in sd
            )
        )
        ad_ion = bool(ck["adduct_ion_channels"]) if "adduct_ion_channels" in ck else ("adduct_ion_head.weight" in sd)
        if "cl_fragment_channel" in ck:
            cl_frag = bool(ck["cl_fragment_channel"])
        elif "adduct_ion_channels" in ck:
            cl_frag = ad_ion and ("output_map_cl.weight" in sd or not sd)
        else:
            cl_frag = ad_ion and ("output_map_cl.weight" in sd)
        pos_ad = bool(ck["pos_adduct_channels"]) if "pos_adduct_channels" in ck else ("output_map_pos_adduct.weight" in sd)
        raw_supp = ck.get("supported_adducts")
        if raw_supp is not None:
            supp = tuple(str(a) for a in raw_supp)
        elif pos_ad:
            supp = POS_V3_SUPPORTED_ADDUCTS
        else:
            supp = ()
        caps = {
            "is_timstof": is_t,
            "adduct_ion_channels": ad_ion,
            "cl_fragment_channel": cl_frag,
            "pos_adduct_channels": pos_ad,
            "supported_adducts": supp,
        }
    except Exception:  # noqa: BLE001  stub/dummy files in unit tests fall back cleanly to legacy capabilities
        caps = dict(default)
    _CAPABILITY_CACHE[cache_key] = caps
    return dict(caps)


ExtendedGLACIER = TrainableGLACIER


def load_checkpoint(path: str | Path, threads: int | None = None, device: str = "cpu") -> TrainableGLACIER:
    """Unified vendored loader: strictly loads both glacier_msg.ckpt and TrainableGLACIER checkpoints."""
    return TrainableGLACIER.load(path, threads=threads, device=device)


def simulate_timstof(
    model: TrainableGLACIER,
    smiles,
    energies,
    adduct: str = "[M+H]+",
    instrument: str = "timsTOF",
    batch_size: int = 16,
    device: str = "cpu",
    *,
    bit_exact: bool | None = None,
    use_amp: bool = False,
    compile_model: bool | None = None,
    use_cuda_graph: bool | None = None,
    prefetch: int = 2,
) -> list[Simulation | None]:
    """Simulate a list of (SMILES, energy) pairs with TrainableGLACIER (supports Orbitrap, QTOF, timsTOF).

    Defaults to `use_amp=False` (validated FP32 length-bucketed mode, avoiding the 0.1576 BF16 topk drift;
    Round-2 Finding #2; `use_amp=True` remains opt-in). Uses deterministic length-sorted tight-padding
    micro-batching (`LengthBucketPlanner`), deduplicated canonical SMILES featurization, pinned async H2D
    prefetch (`PinnedPrefetchLoader`), zero-sync batch count transfers, and optional verified `torch.compile`
    / CUDA Graph acceleration.
    """
    from rdkit import Chem
    from pipeline.amp_utils import amp_context, no_tf32_guard
    from pipeline.gpu_accel import (
        BucketedCudaGraphRunner,
        LengthBucketPlanner,
        PinnedPrefetchLoader,
        bit_exact_context,
        compile_requested,
        cuda_graph_requested,
        maybe_compile_bit_exact,
        resolve_verify_tolerance,
        validate_amp_against_fp32,
    )

    norm_adduct = normalize_glacier_adduct(adduct)
    if norm_adduct not in SUPPORTED_ADDUCTS and adduct not in SUPPORTED_ADDUCTS:
        raise ValueError(f"unsupported adduct {adduct!r}; expected one of {SUPPORTED_ADDUCTS}")
    valid_inst = model.inten_instruments if model.inten_instruments else ("Orbitrap", "QTOF")
    if instrument not in valid_inst and not (not model.inten_instruments and instrument == "timsTOF"):
        raise ValueError(f"instrument {instrument!r} not in {valid_inst}")
    smiles = list(smiles)
    if np.ndim(energies) == 0:
        energies = [energies] * len(smiles)
    energies = [float("nan") if e is None else float(e) for e in energies]
    if len(energies) != len(smiles):
        raise ValueError("smiles and energies differ in length")
    for e in energies:
        if not math.isnan(e) and (not math.isfinite(e) or e < 0):
            raise ValueError("collision energy must be a nonnegative finite value in eV (or None)")
    max_deg = int(model.root_module.graph_node_feature.degree_encoder.num_embeddings)
    canon = [simulable_smiles(s, adduct=adduct, max_degree=max_deg) for s in smiles]
    uniq_canon = sorted({c for c in canon if c is not None})
    out: list[Simulation | None] = [None] * len(smiles)
    if not uniq_canon:
        return out

    size = {c: Chem.MolFromSmiles(c).GetNumAtoms() for c in uniq_canon}
    # Deduplicate SMILES featurization once per unique canonical SMILES (0.0 bit-identical to per-batch featurization)
    feat_by_canon = dict(zip(uniq_canon, features_of_batch(uniq_canon, canonicalized=True)))

    valid_orig = [i for i, c in enumerate(canon) if c is not None]
    planner = LengthBucketPlanner(
        lengths=[size[canon[i]] for i in valid_orig],
        batch_size=batch_size,
        tie_breakers=[(canon[i], energies[i], i) for i in valid_orig],
    )
    index_batches = [[valid_orig[pos] for pos in b] for b in planner.batches]

    upper, nbins = float(model.upper_limit), int(model.num_bins)
    per = model.shifts * model.output_size
    dev = torch.device(device)

    def _collate_batch(idx: list[int]) -> dict:
        cpu_b = prepare(
            [feat_by_canon[canon[i]] for i in idx],
            [energies[i] for i in idx],
            [adduct] * len(idx),
            [instrument] * len(idx),
            model.inten_instruments,
        )
        validate_batch_indices(cpu_b, model)
        return cpu_b

    def _run_model(batch: dict) -> dict:
        return model.forward(
            batch["graphormer"],
            batch["num_atoms"],
            batch["adducts"],
            batch["collision_engs"],
            root_form_vecs=batch["root_form_vecs"],
            masses=batch["masses"],
            adduct_mass_shifts=batch["adduct_mass_shifts"],
            atom_form_vecs=batch["atom_form_vecs"],
            adj_matrices=batch["adj_matrices"],
            atom_hs=batch["atom_hs"],
            total_hs=batch["total_hs"],
            instruments=batch["instruments"],
            inten_instruments=batch.get("inten_instruments"),
            is_timstof=batch.get("is_timstof"),
        )

    def _run_fp32_eager(b_in: dict) -> dict:
        with bit_exact_context(dev):
            return _run_model(b_in)

    exec_fn = _run_fp32_eager
    cg_runner: BucketedCudaGraphRunner | None = None
    compile_checked = False
    eff_use_amp = bool(use_amp)
    want_compile = compile_requested(compile_model)
    want_cg = cuda_graph_requested(use_cuda_graph)
    verify_tol = resolve_verify_tolerance(bit_exact=bit_exact)
    model.eval()
    model.requires_grad_(False)

    loader = PinnedPrefetchLoader(index_batches, _collate_batch, dev, prefetch=prefetch, pin_memory=True)
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
        for b_i, batch in loader:
            idx = index_batches[b_i]
            if not compile_checked:
                compile_checked = True
                # Round-3 Finding #2: validate opt-in use_amp=True against strict FP32 baseline (with OR without compile!)
                if eff_use_amp:
                    amp_ok, _ = validate_amp_against_fp32(
                        _run_model, (batch,), dev, use_amp=True, bit_exact=bit_exact, max_tol=verify_tol
                    )
                    eff_use_amp = amp_ok

                def _run_target(b_in: dict) -> dict:
                    if eff_use_amp:
                        with amp_context(dev, use_amp=True, bit_exact=bit_exact):
                            return _run_model(b_in)
                    return _run_fp32_eager(b_in)

                exec_fn = _run_target
                if want_compile:
                    # Round-4 Finding #2: compare combined execution path directly against FP32 eager
                    # (`_run_fp32_eager`) so additive AMP + compile drift > max_tol is always rejected.
                    exec_fn, _ = maybe_compile_bit_exact(
                        _run_target,
                        sample_args=(batch,),
                        compile_model=True,
                        bit_exact=bit_exact,
                        max_tol=verify_tol,
                        reference_fn=_run_fp32_eager,
                    )
                if want_cg:
                    cg_runner = BucketedCudaGraphRunner(
                        exec_fn, dev, enabled=True, max_tol=verify_tol, reference_fn=_run_fp32_eager
                    )
            # Round-3 #1 & Round-4 #2: `exec_fn` manages its own precision context cleanly so
            # `_run_fp32_eager` is never nested inside an outer autocast during specialization checks.
            if cg_runner is not None:
                shape_key = (len(idx), int(batch["graphormer"]["x"].shape[1]))
                pred = cg_runner(batch, shape_key=shape_key)
            else:
                pred = exec_fn(batch)
            if eff_use_amp:
                with amp_context(dev, use_amp=True, bit_exact=bit_exact):
                    res = model._assemble_spec_frag(pred, batch["adduct_mass_shifts"])
            else:
                with no_tf32_guard(), amp_context(dev, use_amp=False, bit_exact=bit_exact):
                    res = model._assemble_spec_frag(pred, batch["adduct_mass_shifts"])
            # Single CPU materialization per batch
            specs_cpu = [s.detach().cpu().numpy().astype(np.float64) for s in res["spec"]]
            frags_cpu = [f.detach().cpu().numpy().astype(bool) for f in res["frag"]]
            for j, i in enumerate(idx):
                spec = specs_cpu[j]
                frag_rows = frags_cpu[j]
                n_rows = len(spec)
                frag_idx = np.arange(n_rows) // per
                n_atoms = size[canon[i]]
                fragments = frag_rows[::per, :n_atoms] if n_rows else np.zeros((0, n_atoms), bool)
                pos = spec[:, 1] > 0
                mz, it = merge_rows(spec[:, 0], spec[:, 1], upper, nbins)
                out[i] = Simulation(canon[i], energies[i], mz, it, spec[pos, 0], spec[pos, 1], frag_idx[pos], fragments)
    return out
