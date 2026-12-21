"""GLACIER with a trainable intensity stage: the vendored model (pipeline/glacier/_model.py, unchanged), plus

- gradients through the intensity stage (the vendored forward runs under inference mode and refuses training);
- optional extra positions per fragment: the fragment's ion less a neutral loss (LOSSES; water by default), each with
  the 13 hydrogen shifts, read from a second output layer (`output_map_ext`);
- optionally an encoder of its own for the intensity stage (`inten_root_module`, a copy of the release encoder), so
  that the encoder can be trained without moving the fragment stage's choices.

The fragment stage (the encoder `root_module`, `formula_mapper`, `fragment_decoder`, `frag_card_mapper`) is never
trained here: it picks its fragments by a hard choice that passes no gradient, and it runs without gradients.

  net = TrainableGLACIER.from_release(path, losses=("H2O", "2H2O"), own_encoder=False)
  batch = prepare(features_of(smiles), rows)          # tensors, as predict_mol builds them
  masses, inten = net.spectrum_rows(batch)            # [rows, positions] each; gradients to the intensity stage
  net.save(path); net = TrainableGLACIER.load(path)   # a checkpoint of this class
  net.predict_mol(...)                                # as the vendored model, with the extra positions

With no losses and no own encoder, `predict_mol` returns what the vendored model returns (checked by `parity`).
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from pipeline.glacier import _chem as common  # noqa: E402
from pipeline.glacier import _nn as nn_utils  # noqa: E402
from pipeline.glacier._chem import AtomTable  # noqa: E402
from pipeline.glacier._features import TreeProcessor  # noqa: E402
from pipeline.glacier._model import CheckpointGLACIER  # noqa: E402

_C, _H, _O = (common.ELEMENT_TO_MASS[e] for e in ("C", "H", "O"))
# name: (mass, carbons, hydrogens, oxygens the fragment must hold)
LOSSES = {"H2O": (2 * _H + _O, 0, 2, 1), "2H2O": (4 * _H + 2 * _O, 0, 4, 2), "3H2O": (6 * _H + 3 * _O, 0, 6, 3), "CO": (_C + _O, 1, 0, 1),
          "CO2": (_C + 2 * _O, 1, 0, 2), "H2O+CO": (_C + 2 * _H + 2 * _O, 1, 2, 2), "CH2O": (_C + 2 * _H + _O, 1, 2, 1),
          "C2H2O": (2 * _C + 2 * _H + _O, 2, 2, 1), "CH4O": (_C + 4 * _H + _O, 1, 4, 1)}
_EL = {e: i for i, e in enumerate(common.VALID_ELEMENTS)}
INTENSITY_STAGE = ("inten_decoder", "inten_encoder", "inten_group_embed", "token_mapper", "output_map", "output_map_ext", "inten_root_module")
EXT_BIAS = -3.0  # a new position starts at the fragment's own logit less 3


class TrainableGLACIER(CheckpointGLACIER):
    def __init__(self, losses=(), own_encoder: bool = False, **config):
        super().__init__(**config)
        self.config = dict(config)
        self.losses = tuple(losses)
        self.own_encoder = bool(own_encoder)
        for name in self.losses:
            if name not in LOSSES:
                raise ValueError(f"unknown loss {name!r}; one of {sorted(LOSSES)}")
        if self.losses:
            self.output_map_ext = nn.Linear(self.hidden_size, self.output_size * len(self.losses))
        if self.own_encoder:
            self.inten_root_module = copy.deepcopy(self.root_module)

    # ------------------------------------------------------------------------------------------------ checkpoints
    @classmethod
    def from_release(cls, path, losses=(), own_encoder: bool = False):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        net = cls(losses=losses, own_encoder=own_encoder, **ck["hyper_parameters"])
        missing, unexpected = net.load_state_dict(ck["state_dict"], strict=False)
        allowed = ("output_map_ext.", "inten_root_module.")
        if unexpected or any(not m.startswith(allowed) for m in missing):
            raise ValueError(f"the release checkpoint does not fit: missing {missing[:5]}, unexpected {unexpected[:5]}")
        with torch.no_grad():
            if net.losses:
                n = net.output_size
                net.output_map_ext.weight.copy_(net.output_map.weight[:n].repeat(len(net.losses), 1))
                net.output_map_ext.bias.copy_(net.output_map.bias[:n].repeat(len(net.losses)) + EXT_BIAS)
            if net.own_encoder:
                net.inten_root_module.load_state_dict(net.root_module.state_dict())
        return net.eval().requires_grad_(False)

    def save(self, path, extra: dict | None = None) -> None:
        torch.save({"state_dict": self.state_dict(), "hyper_parameters": self.config, "losses": list(self.losses),
                    "own_encoder": self.own_encoder, "extra": extra or {}}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        net = cls(losses=ck.get("losses", ()), own_encoder=ck.get("own_encoder", False), **ck["hyper_parameters"])
        net.load_state_dict(ck["state_dict"], strict=True)
        return net.eval().requires_grad_(False)

    def trainable(self, encoder: bool = True) -> list:
        """Marks the intensity stage's parameters as trainable (all others not) and returns them."""
        out = []
        for name, p in self.named_parameters():
            top = name.split(".")[0]
            on = top in INTENSITY_STAGE and (encoder or top != "inten_root_module")
            p.requires_grad_(on)
            if on:
                out.append(p)
        return out

    def dropout(self, on: bool) -> None:
        """Dropout in the intensity stage only; the model itself stays in eval mode (the fragment stage's choice must not move)."""
        for name in INTENSITY_STAGE:
            m = getattr(self, name, None)
            if isinstance(m, nn.Module):
                m.train(on)

    # ------------------------------------------------------------------------------------------------ the stages
    def _embed(self, batch, module):
        gi = batch["graphormer"]
        x = gi["x"]
        b, n = x.shape[0], x.shape[1]
        parts = [x, self.adduct_embedder[batch["adducts"].long()].unsqueeze(1).expand(b, n, -1),
                 self._collision_embedding(batch["collision_engs"]).unsqueeze(1).expand(b, n, -1),
                 self.instrument_embedder[batch["instruments"].long()].unsqueeze(1).expand(b, n, -1)]
        inner, graph_rep = module({**gi, "x": torch.cat(parts, dim=-1)})
        return graph_rep.unsqueeze(1), inner[-1][1:].transpose(0, 1)

    @torch.no_grad()
    def proposals(self, batch) -> dict:
        """The fragment stage, without gradients: the encoder's tokens and the fragments it picks."""
        root_tokens, nodes = self._embed(batch, self.root_module)
        predicted = self.breakpoint_forward(nodes, root_tokens, batch["num_atoms"], batch["root_form_vecs"], last_only=True)
        breakpoints = self.breakpoint_inference(predicted["frag_logits"][-1], predicted["frag_card_logits"][-1], batch["num_atoms"])
        fragments, counts = self.breakpoints_to_patterns(breakpoints, batch["adj_matrices"], batch["num_atoms"])
        return {"root_tokens": root_tokens, "nodes": nodes, "fragments": nn_utils.pack_padded_tensor(fragments, counts).bool(), "counts": counts}

    def spectrum_rows(self, batch, prop: dict | None = None):
        """(masses, intensities, fragment counts): [rows, max fragments * shifts * 13] each, zero where a position is not valid."""
        prop = prop or self.proposals(batch)
        if self.own_encoder:
            root_tokens, nodes = self._embed(batch, self.inten_root_module)
        else:
            root_tokens, nodes = prop["root_tokens"], prop["nodes"]
        out = self.inten_calculation(root_tokens, nodes, prop["fragments"], prop["counts"], batch["root_form_vecs"], batch["atom_form_vecs"],
                                     batch["num_atoms"], batch["atom_hs"], batch["total_hs"], batch["adj_matrices"], batch["adduct_mass_shifts"],
                                     batch["masses"], collision_engs=batch["collision_engs"], bond_feats=batch["graphormer"]["attn_edge_type"])["output"]
        return out[..., 0], out[..., 1], prop["counts"]

    @property
    def shifts(self) -> int:
        return 2 + len(self.losses)

    def inten_calculation(self, root_tokens, node_embeddings, frag_targs, num_frag_targs, root_form_vecs, atom_form_vecs, num_atoms, atom_hs,
                          total_hs, adj_matrices, adduct_mass_shifts, masses, collision_engs=None, bond_feats=None):
        """The vendored inten_calculation (membership attention, broken-bond features), with the extra loss positions."""
        batch_size = root_tokens.shape[0]
        device = frag_targs.device
        atom_form_vecs_padded = nn_utils.pad_packed_tensor(atom_form_vecs, num_atoms, 0)
        frag_targs_padded = nn_utils.pad_packed_tensor(frag_targs, num_frag_targs, True)
        frag_to_mol = torch.arange(batch_size, device=device).repeat_interleave(num_frag_targs)
        expanded_atom_form_vecs = torch.repeat_interleave(atom_form_vecs_padded, num_frag_targs, dim=0)
        frag_masks = frag_targs.bool()
        frag_hs = (frag_masks.float() * atom_hs[frag_to_mol].float()).sum(dim=1)
        mol_total_hs = total_hs[frag_to_mol].float()
        max_remove = torch.clamp(frag_hs, max=self.max_broken_bonds)
        max_add = torch.clamp(mol_total_hs - frag_hs, max=self.max_broken_bonds)
        frag_mask_padded = nn_utils.pad_packed_tensor(frag_targs.float(), num_frag_targs, 0)
        node_degrees = adj_matrices.sum(dim=-1)
        adj_times_mask = torch.einsum("bij,bkj->bki", adj_matrices, frag_mask_padded)
        term_deg = (frag_mask_padded * node_degrees.unsqueeze(1)).sum(dim=-1)
        term_quad = (frag_mask_padded * adj_times_mask).sum(dim=-1)
        num_broken_padded = term_deg - term_quad
        max_add_padded = nn_utils.pad_packed_tensor(max_add, num_frag_targs, 0)
        max_remove_padded = nn_utils.pad_packed_tensor(max_remove, num_frag_targs, 0)
        fragment_form_vecs_flat = torch.sum(expanded_atom_form_vecs * frag_targs.unsqueeze(-1).float(), dim=1)
        max_frags = frag_targs_padded.shape[1]
        fragment_form_vecs = nn_utils.pad_packed_tensor(fragment_form_vecs_flat, num_frag_targs, 0)
        root_tokens_expanded = root_tokens.expand(batch_size, max_frags, self.hidden_size)
        diffs = root_form_vecs[:, None, :] - fragment_form_vecs
        broken = F.one_hot(torch.clamp(num_broken_padded, max=self.max_broken_bonds).long(), num_classes=self.max_broken_bonds + 1).float()
        token_list = [root_tokens_expanded, self.embedder(fragment_form_vecs), self.embedder(diffs), broken,
                      self._collision_embedding(collision_engs)[:, None, :].expand(batch_size, max_frags, -1)]
        deg_f = bond_feats.sum(dim=2)
        term_deg_f = torch.einsum("bkn,bnf->bkf", frag_mask_padded, deg_f)
        quad_cols = [(frag_mask_padded * torch.einsum("bij,bkj->bki", bond_feats[..., f], frag_mask_padded)).sum(dim=-1) for f in range(bond_feats.shape[-1])]
        token_list.append(self.embedder(term_deg_f - torch.stack(quad_cols, dim=-1)))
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
        membership = torch.cat([torch.full((batch_size, max_frags, 1), 2, dtype=membership.dtype, device=device), membership], dim=2)
        atom_pad = torch.cat([torch.zeros((batch_size, 1), dtype=atom_pad.dtype, device=device), atom_pad], dim=1)
        hidden = self.inten_decoder(tgt=root_token_embedded, memory=memory, group_embed=self.inten_group_embed.weight, membership=membership,
                                    atom_pad=atom_pad, tgt_key_padding_mask=frag_mask)
        if self.inten_encoder_layers > 0:
            hidden = self.inten_encoder(hidden, src_key_padding_mask=frag_mask)
        k = self.max_broken_bonds
        hydrogen_shift = torch.arange(-k, k + 1, device=device) * common.ELEMENT_TO_MASS["H"]
        net_fragment_mass = nn_utils.pad_packed_tensor((masses[frag_to_mol] * frag_targs.float()).sum(dim=-1), num_frag_targs, 0)
        shifts = adduct_mass_shifts
        if self.losses:
            loss_mass = torch.tensor([LOSSES[n][0] for n in self.losses], device=device, dtype=shifts.dtype)
            shifts = torch.cat([shifts, shifts[:, :1] - loss_mass[None, :]], dim=1)
        fragment_mass = net_fragment_mass[:, :, None, None] + hydrogen_shift[None, None, None, :] + shifts[:, None, :, None]
        fragment_mass = torch.where(fragment_mass > 0, fragment_mass, torch.zeros_like(fragment_mass))
        position = torch.arange(self.output_size, device=device)[None, None, :]
        valid = (position <= (max_add_padded + k)[:, :, None]) & (position >= (-max_remove_padded + k)[:, :, None]) & ~frag_mask[:, :, None]
        valid_all = [valid, valid]
        output = self.output_map(hidden)
        if self.losses:
            frag_hs_padded = nn_utils.pad_packed_tensor(frag_hs, num_frag_targs, 0)
            for name in self.losses:
                _, c, h, o = LOSSES[name]
                has = (fragment_form_vecs[..., _EL["C"]] >= c) & (fragment_form_vecs[..., _EL["O"]] >= o)
                enough_h = (frag_hs_padded[:, :, None] + (position - k)) >= h
                valid_all.append(valid & has[:, :, None] & enough_h)
            output = torch.cat([output, self.output_map_ext(hidden)], dim=-1)
        valid_pos = torch.stack(valid_all, dim=2).reshape(batch_size, max_frags, -1)
        inten = self.inten_activation(output).masked_fill(~valid_pos, 0).reshape(batch_size, -1)
        return {"output": torch.stack((fragment_mass.reshape(batch_size, -1), inten), dim=-1)}

    # ------------------------------------------------------------------------------------------------ inference
    def forward(self, graphormer_input, num_atoms, adducts, collision_engs, root_form_vecs, masses, adduct_mass_shifts, atom_form_vecs,
                adj_matrices, atom_hs, total_hs, instruments=None, root_graph=None):
        batch = {"graphormer": graphormer_input, "num_atoms": num_atoms, "adducts": adducts, "collision_engs": collision_engs,
                 "root_form_vecs": root_form_vecs, "masses": masses, "adduct_mass_shifts": adduct_mass_shifts, "atom_form_vecs": atom_form_vecs,
                 "adj_matrices": adj_matrices, "atom_hs": atom_hs, "total_hs": total_hs, "instruments": instruments}
        prop = self.proposals(batch)
        m, i, counts = self.spectrum_rows(batch, prop)
        return {"inten_pred_end_to_end": {"output": torch.stack((m, i), dim=-1)}, "frags_pred": {"fragments": prop["fragments"], "fragment_count": counts}}

    def _assemble_spec_frag(self, pred, adduct_mass_shifts):
        output = pred["inten_pred_end_to_end"]["output"]
        frags = pred["frags_pred"]
        per = self.shifts * self.output_size
        fragments = nn_utils.pad_packed_tensor(frags["fragments"], frags["fragment_count"], 0)
        out = {"spec": [], "frag": []}
        for i, n in enumerate(frags["fragment_count"]):
            out["spec"].append(output[i, :int(n.item()) * per, :])
            out["frag"].append(fragments[i, :n].repeat_interleave(per, dim=0))
        return out


# ---------------------------------------------------------------------------------------------------- featurisation
_PROCESSOR = None


def processor() -> TreeProcessor:
    global _PROCESSOR
    if _PROCESSOR is None:
        _PROCESSOR = TreeProcessor(pe_embed_k=14, root_encode="graphormer", embed_elem_group=True, multi_hop_max_dist=10)  # the release settings
    return _PROCESSOR


def features_of(smiles: str) -> dict:
    """One molecule's tensors, as predict_mol makes them (the SMILES is GLACIER's canonical form)."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    tp = processor()
    g = tp.create_graphormer_input(mol=mol, multi_hop_max_dist=tp.multi_hop_max_dist)
    engine = AtomTable(smiles)
    atom_form = np.stack([common.formula_to_dense(f"{s}H{h}") for s, h in zip(engine.atom_symbols, engine.atom_hs)], axis=0)
    return {"g": g, "adj": torch.from_numpy(Chem.rdmolops.GetAdjacencyMatrix(mol, useBO=True)).float(),
            "masses": torch.from_numpy(engine.atom_weights_h), "atom_hs": torch.tensor(engine.atom_hs),
            "total_hs": int(engine.total_hs), "root_form": torch.from_numpy(common.formula_to_dense(common.form_from_smi(smiles))),
            "atom_form": torch.from_numpy(atom_form)}


def prepare(feats: list, energies: list, adducts: list, instruments: list) -> dict:
    """The batch tensors predict_mol builds, from one features_of() per row."""
    b = len(feats)
    gs = [f["g"] for f in feats]
    num_atoms = torch.tensor([g["num_atoms"] for g in gs], dtype=torch.long)
    n = max(g["x"].shape[0] for g in gs)
    dist = max(g["edge_input"].shape[2] for g in gs)
    nf, ef = gs[0]["x"].shape[1], gs[0]["attn_edge_type"].shape[2]
    x = torch.zeros([b, n, nf], dtype=torch.float32)
    attn_bias = torch.full([b, n + 1, n + 1], -99999, dtype=torch.float32)
    attn_edge_type = torch.zeros([b, n, n, ef], dtype=torch.float32)
    spatial_pos = torch.zeros([b, n, n], dtype=torch.long)
    degree = torch.zeros([b, n], dtype=torch.long)
    edge_input = torch.zeros([b, n, n, dist, ef], dtype=torch.float32)
    adj = torch.zeros([b, n, n], dtype=torch.float32)
    for i, g in enumerate(gs):
        k = g["x"].shape[0]
        x[i, :k] = g["x"]
        attn_bias[i, :k + 1, :k + 1] = g["attn_bias"]
        attn_edge_type[i, :k, :k] = g["attn_edge_type"]
        spatial_pos[i, :k, :k] = g["spatial_pos"]
        degree[i, :k] = g["degree"]
        edge_input[i, :k, :k, :g["edge_input"].shape[2]] = g["edge_input"]
        adj[i, :k, :k] = feats[i]["adj"]
    shift = torch.tensor([[common.ion2mass[a], -common.ELECTRON_MASS if common.is_positive_adduct(a) else common.ELECTRON_MASS] for a in adducts])
    atom_form_padded = torch.nn.utils.rnn.pad_sequence([f["atom_form"] for f in feats], batch_first=True)
    return {"graphormer": {"x": x, "attn_bias": attn_bias, "attn_edge_type": attn_edge_type, "spatial_pos": spatial_pos, "degree": degree,
                           "edge_input": edge_input},
            "num_atoms": num_atoms, "adducts": torch.tensor([common.ion2onehot_pos[a] for a in adducts], dtype=torch.float),
            "collision_engs": torch.tensor(energies, dtype=torch.float),
            "instruments": torch.tensor([common.instrument2onehot_pos[i] for i in instruments], dtype=torch.float),
            "root_form_vecs": torch.stack([f["root_form"] for f in feats]), "masses": torch.nn.utils.rnn.pad_sequence([f["masses"] for f in feats], batch_first=True),
            "adduct_mass_shifts": shift, "atom_form_vecs": nn_utils.pack_padded_tensor(atom_form_padded, lengths=num_atoms), "adj_matrices": adj,
            "atom_hs": torch.nn.utils.rnn.pad_sequence([f["atom_hs"] for f in feats], batch_first=True),
            "total_hs": torch.tensor([f["total_hs"] for f in feats], dtype=torch.long)}


def merged(net, masses_row, inten_row, n_fragments: int):
    """One row's merged spectrum (m/z ascending, intensity), as pipeline.glacier.simulate merges it."""
    from pipeline.glacier import merge_rows
    k = int(n_fragments) * net.shifts * net.output_size
    return merge_rows(masses_row[:k].detach().numpy().astype(np.float64), inten_row[:k].detach().numpy().astype(np.float64), float(net.upper_limit), int(net.num_bins))


def parity(n: int = 24) -> None:
    """The class with no extra positions and no own encoder against the vendored model, on n structures and three energies."""
    from pipeline import glacier as G
    import pyarrow.parquet as pq
    from pipeline.paths import OUT
    smiles = pq.read_table(OUT / "glacier_finetune" / "table" / "spectra.parquet", columns=["smiles"]).column("smiles").to_pylist()
    smiles = sorted(set(smiles[:: max(1, len(smiles) // (4 * n))]))[:n]
    ref = G.load(G.CHECKPOINT, threads=4)
    net = TrainableGLACIER.from_release(G.CHECKPOINT)
    worst = 0.0
    for e in (20.0, 35.0, 60.0):
        a = ref.predict_mol(smiles, [e] * len(smiles), ["[M+H]+"] * len(smiles), "cpu", instrument=["QTOF"] * len(smiles))
        b = net.predict_mol(smiles, [e] * len(smiles), ["[M+H]+"] * len(smiles), "cpu", instrument=["QTOF"] * len(smiles))
        batch = prepare([features_of(s) for s in smiles], [e] * len(smiles), ["[M+H]+"] * len(smiles), ["QTOF"] * len(smiles))
        with torch.no_grad():
            m, i, counts = net.spectrum_rows(batch)
        for j in range(len(smiles)):
            assert a["spec"][j].shape == b["spec"][j].shape, (a["spec"][j].shape, b["spec"][j].shape)
            worst = max(worst, float((a["spec"][j] - b["spec"][j]).abs().max()))
            k = a["spec"][j].shape[0]
            worst = max(worst, float((a["spec"][j][:, 1] - i[j, :k]).abs().max()), float((a["spec"][j][:, 0] - m[j, :k]).abs().max()))
    print(f"parity on {len(smiles)} structures at 20, 35 and 60 eV: the largest difference from the vendored model is {worst:.3g}")
    ext = TrainableGLACIER.from_release(G.CHECKPOINT, losses=("H2O", "2H2O"), own_encoder=True)
    c = ext.predict_mol(smiles, [35.0] * len(smiles), ["[M+H]+"] * len(smiles), "cpu", instrument=["QTOF"] * len(smiles))
    print("with water positions and an own encoder: rows per structure", [int(x.shape[0]) for x in c["spec"]][:6], "against", [int(x.shape[0]) for x in a["spec"]][:6],
          "| positive extra positions:", int(sum((x[:, 1] > 0).sum() for x in c["spec"]) - sum((x[:, 1] > 0).sum() for x in a["spec"])))


if __name__ == "__main__":
    torch.set_num_threads(4)
    parity()
