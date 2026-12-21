"""ICEBERG's two models (the fragment generator FragGNN and the intensity model IntenGNN) and the joint prediction, for
one molecule at a time on the CPU.

Derived from ms-pred (https://github.com/coleygroup/ms-pred, MIT, LICENSE-ms-pred.txt) at fc25cec6:
  src/ms_pred/dag_pred/gen_model.py    FragGNN.__init__ (the modules), forward, predict_mol, auto_regressive_decode
  src/ms_pred/dag_pred/inten_model.py  IntenGNN.__init__ (the modules), forward, predict
  src/ms_pred/dag_pred/joint_model.py  JointModel.predict_mol
  src/ms_pred/dag_pred/dag_data.py     TreeProcessor.get_frag_info, featurize_frag, _convert_to_dgl (masses), the collate
Changes (none changes the algorithm; results/rankers/iceberg/README.md):
  - one molecule per call (ms-pred batches molecules; each molecule's fragments at one depth are still one batch, as
    there), so a simulation never depends on what else is simulated;
  - DGL graphs are _nn.Graph, torch_scatter's scatter_softmax / scatter_add / scatter_max are Tensor.scatter_reduce_
    and index_add_ with the same groups; the random-walk encoding of a depth's fragments is computed per fragment
    (the original computed it on their batch, a block-diagonal matrix: the same values);
  - in the decode, the running "max_nodes-th largest generation probability" is kept in a sorted list instead of
    re-sorting every entry after each new fragment (the same value at every step); the parent bookkeeping the intensity
    model never reads (atoms_pulled, left_pred, parents) is dropped;
  - the root embedding of the generator is computed once per molecule (the original recomputed the same value at every
    depth).
"""
from __future__ import annotations

import bisect

import numpy as np
import torch
import torch.nn as nn

from . import _chem as common
from . import _nn
from ._fragmentation import MAX_BONDS, MAX_BROKEN_BONDS, FragmentEngine

N_BINS = 15000
UPPER = 1500.0


class _Conditioning(nn.Module):
    """The fixed embeddings both models build the same way (adduct one-hot + mode multi-hot, sinusoidal collision energy,
    instrument one-hot); their values are read from the checkpoint."""

    def _init_conditioning(self):
        adduct_types = len(set(common.ion2onehot_pos.values()))
        self.adduct_embedder = nn.Parameter(torch.zeros(adduct_types, adduct_types + 8), requires_grad=False)
        self.collision_embedder_denominators = nn.Parameter(torch.zeros(common.COLLISION_PE_DIM // 2), requires_grad=False)
        self.collision_embed_merged = nn.Parameter(torch.zeros(common.COLLISION_PE_DIM), requires_grad=False)
        n_inst = len(set(common.instrument2onehot_pos.values()))
        self.instrument_embedder = nn.Parameter(torch.eye(n_inst), requires_grad=False)
        return adduct_types + 8, common.COLLISION_PE_DIM, n_inst

    def conditioning(self, adduct: str, energy: float, instrument: str) -> torch.Tensor:
        """(1, adduct + collision + instrument) row: [adduct_embedder[a], sin/cos(e / denominators), instrument one-hot]."""
        a = self.adduct_embedder[torch.tensor([common.ion2onehot_pos[adduct]])]
        e = torch.FloatTensor([energy])
        c = torch.cat((torch.sin(e.unsqueeze(1) / self.collision_embedder_denominators.unsqueeze(0)),
                       torch.cos(e.unsqueeze(1) / self.collision_embedder_denominators.unsqueeze(0))), dim=1)
        c = torch.where(torch.isnan(c), self.collision_embed_merged.unsqueeze(0), c)
        i = self.instrument_embedder[torch.tensor([common.instrument2onehot_pos[instrument]])]
        return torch.cat([a, c, i], -1)


class FragGNN(_Conditioning):
    """The fragment generator: for every atom of a fragment, the probability that removing it yields a kept fragment."""

    def __init__(self, hidden_size: int, layers: int = 2, set_layers: int = 2, dropout: float = 0, mpnn_type: str = "GGNN",
                 pool_op: str = "avg", node_feats: int = 32, pe_embed_k: int = 0, max_broken: int = MAX_BROKEN_BONDS,
                 root_encode: str = "gnn", inject_early: bool = False, embed_adduct=False, embed_collision=False,
                 embed_instrument=False, embed_elem_group=False, encode_forms: bool = False, add_hs: bool = False, **kwargs):
        super().__init__()
        if not (root_encode == "gnn" and not inject_early and pool_op == "avg" and embed_adduct and embed_collision and embed_instrument
                and encode_forms):
            raise ValueError("only the MassSpecGym checkpoint's generator configuration is vendored")
        self.hidden_size, self.pe_embed_k, self.add_hs, self.embed_elem_group = hidden_size, pe_embed_k, add_hs, embed_elem_group
        self.max_broken = max_broken + 1
        self.broken_onehot = nn.Parameter(torch.eye(self.max_broken), requires_grad=False)
        self.broken_clamp = max_broken
        self.embedder = _nn.FourierFeaturizerAbsoluteSines()
        self.formula_in_dim = common.NORM_VEC.shape[0] * self.embedder.num_dim * 2
        cond = sum(self._init_conditioning())
        self.gnn = _nn.MoleculeGNN(hidden_size=hidden_size, num_step_message_passing=layers, set_transform_layers=set_layers,
                                   mpnn_type=mpnn_type, gnn_node_feats=node_feats + cond, gnn_edge_feats=MAX_BONDS, dropout=dropout)
        self.root_module = self.gnn
        self.output_map = _nn.MLPBlocks(input_size=hidden_size * 3 + self.max_broken + self.formula_in_dim, hidden_size=hidden_size,
                                        output_size=1, dropout=dropout, num_layers=1, use_residuals=True)

    def root_embedding(self, g: _nn.Graph, cond: torch.Tensor) -> torch.Tensor:
        x = torch.cat([g.x, cond.expand(g.n, -1)], -1)
        h = self.root_module(x, g.src, g.dst, g.etype)
        return h.mean(0, keepdim=True)

    def leaving(self, graphs: list, root_emb, cond, broken, root_form, frag_forms) -> torch.Tensor:
        """forward(): per fragment and atom, sigmoid(output); padded (n_frags, max atoms) with 0."""
        g, counts = _nn.batch_graphs(graphs)
        n_tot = g.n
        ext_root_atoms = root_emb.expand(n_tot, -1)
        x = torch.cat([g.x, cond.expand(n_tot, -1)], -1).float()
        frag_embeddings = self.gnn(x, g.src, g.dst, g.etype)
        avg_frags = _nn.segment_mean(frag_embeddings, counts)
        ext_frag_atoms = torch.repeat_interleave(avg_frags, counts, dim=0)
        broken = torch.clamp(broken, max=self.broken_clamp)
        broken_onehots = self.broken_onehot[torch.repeat_interleave(broken, counts, dim=0).long()]
        root_exp = root_form.expand(len(graphs), -1)
        diffs = root_exp - frag_forms
        form_atom_exp = torch.repeat_interleave(self.embedder(frag_forms), counts, dim=0)
        diff_atom_exp = torch.repeat_interleave(self.embedder(diffs), counts, dim=0)
        hidden = torch.cat([ext_root_atoms, ext_root_atoms - ext_frag_atoms, frag_embeddings, broken_onehots, form_atom_exp, diff_atom_exp], dim=1)
        output = torch.sigmoid(self.output_map(hidden)).squeeze(-1)
        padded = output.new_zeros((len(graphs), int(counts.max())))
        seg = torch.repeat_interleave(torch.arange(len(graphs)), counts)
        pos = torch.arange(n_tot) - torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
        padded[seg, pos] = output
        return padded


class IntenGNN(_Conditioning):
    """The intensity model: per fragment and hydrogen shift, an intensity, pooled into 15,000 bins of 0.1 Da."""

    def __init__(self, hidden_size: int, gnn_layers: int = 2, mlp_layers: int = 0, set_layers: int = 2, dropout: float = 0,
                 mpnn_type: str = "PNA", pool_op: str = "avg", node_feats: int = 32, pe_embed_k: int = 0, max_broken: int = MAX_BROKEN_BONDS,
                 frag_set_layers: int = 0, loss_fn: str = "cosine", root_encode: str = "gnn", inject_early: bool = False,
                 embed_adduct: bool = False, embed_collision: bool = False, embed_elem_group: bool = False, embed_instrument: bool = False,
                 include_unshifted_mz: bool = False, binned_targs: bool = True, encode_forms: bool = False, add_hs: bool = False, **kwargs):
        super().__init__()
        if not (root_encode == "gnn" and not inject_early and pool_op == "avg" and embed_adduct and embed_collision and embed_instrument
                and encode_forms and include_unshifted_mz and binned_targs and loss_fn in ("cosine", "entropy", "weighted_entropy")):
            raise ValueError("only the MassSpecGym checkpoint's intensity configuration is vendored")
        self.hidden_size, self.pe_embed_k, self.add_hs, self.embed_elem_group = hidden_size, pe_embed_k, add_hs, embed_elem_group
        self.include_unshifted_mz = include_unshifted_mz
        self.max_broken = max_broken + 1
        self.broken_onehot = nn.Parameter(torch.eye(self.max_broken), requires_grad=False)
        self.broken_clamp = max_broken
        self.embedder = _nn.FourierFeaturizerAbsoluteSines()
        self.formula_in_dim = common.NORM_VEC.shape[0] * self.embedder.num_dim * 2
        cond = sum(self._init_conditioning())
        self.gnn = _nn.MoleculeGNN(hidden_size=hidden_size, num_step_message_passing=gnn_layers, set_transform_layers=set_layers,
                                   mpnn_type=mpnn_type, gnn_node_feats=node_feats + cond, gnn_edge_feats=MAX_BONDS, dropout=dropout)
        self.root_module = self.gnn
        self.intermediate_out = _nn.MLPBlocks(input_size=hidden_size * 3 + self.max_broken + self.formula_in_dim, hidden_size=hidden_size,
                                              output_size=hidden_size, dropout=dropout, num_layers=mlp_layers, use_residuals=True)
        self.trans_layers = nn.ModuleList([_nn.TransformerEncoderLayer(hidden_size, nhead=8, batch_first=True, norm_first=False,
                                                                       dim_feedforward=hidden_size * 4) for _ in range(frag_set_layers)])
        self.num_outputs = 1
        self.output_size = MAX_BROKEN_BONDS * 2 + 1
        self.output_map = nn.Linear(hidden_size, self.num_outputs * self.output_size * (2 if include_unshifted_mz else 1))
        self.isomer_attn_out = nn.Linear(hidden_size, self.num_outputs * self.output_size * (2 if include_unshifted_mz else 1))
        self.inten_buckets = nn.Parameter(torch.DoubleTensor(np.linspace(0, UPPER, N_BINS)), requires_grad=False)

    def intensities(self, root: _nn.Graph, graphs: list, cond, broken, max_add_hs, max_remove_hs, masses, root_form, frag_forms) -> dict:
        """forward() for one molecule: the binned spectrum (N_BINS,), and per fragment x 2 x 13 positions the pooled
        intensity (output_unbinned_alpha), the pooling weight, the bin, the validity and the m/z."""
        rx = torch.cat([root.x, cond.expand(root.n, -1)], -1)
        root_emb = self.root_module(rx, root.src, root.dst, root.etype).mean(0, keepdim=True)
        g, counts = _nn.batch_graphs(graphs)
        L = len(graphs)
        x = torch.cat([g.x, cond.expand(g.n, -1)], -1).float()
        avg_frags = _nn.segment_mean(self.gnn(x, g.src, g.dst, g.etype), counts)
        ext_root = root_emb.expand(L, -1)
        broken_onehots = self.broken_onehot[torch.clamp(broken, max=self.broken_clamp).long()]
        hidden = torch.cat([ext_root, ext_root - avg_frags, avg_frags, broken_onehots], dim=1)[None]  # 1 x L x h
        diffs = root_form[None, None, :] - frag_forms[None]
        hidden = torch.cat([hidden, self.embedder(frag_forms[None]), self.embedder(diffs)], dim=-1)
        hidden = self.intermediate_out(hidden)
        attn_mask = torch.zeros((1, L), dtype=torch.bool)
        for layer in self.trans_layers:
            hidden = layer(hidden, src_key_padding_mask=attn_mask)
        shift = (self.output_size - 1) / 2
        ar = torch.arange(self.output_size)[None, None, :]
        valid = (ar <= (max_add_hs + shift)[None, :, None]) & (ar >= (-max_remove_hs + shift)[None, :, None])  # 1 x L x 13
        groups = 2 if self.include_unshifted_mz else 1
        valid = valid[:, :, None, None, :].expand(1, L, 1, groups, self.output_size)
        output = self.output_map(hidden).reshape(1, L, 1, groups, -1)
        attn = self.isomer_attn_out(hidden).reshape(1, L, 1, groups, -1)
        attn.masked_fill_(~valid, -99999)
        output, attn, valid = output.transpose(1, 2), attn.transpose(1, 2), valid.transpose(1, 2)  # 1 x 1 x L x 2 x 13
        bins = torch.clamp(torch.bucketize(masses[None].double(), self.inten_buckets, right=False), max=N_BINS - 1)  # 1 x L x 2 x 13
        bins = bins[:, None].expand(attn.shape).reshape(-1)
        attn, output, valid = attn.reshape(-1), output.reshape(-1), valid.reshape(-1)
        binned, w = pool_bins(attn, output, valid, bins, N_BINS)
        unbinned = binned[bins] * w
        return {"binned": binned, "unbinned": unbinned, "weight": w, "bins": bins, "valid": valid, "mz": masses.reshape(-1)}


def pool_bins(attn, output, valid, bins, n_bins: int):
    """The intensity model's pooling of positions into bins: the pooling weights (torch_scatter.scatter_softmax of the
    attention logits within each bin: exp(x - bin max) / bin sum), the bin's value sigmoid(sum of weight x output),
    0 for a bin without a valid position (scatter_max of the validity). Returns (binned (n_bins,), weights)."""
    mx = torch.full((n_bins,), float("-inf"), dtype=attn.dtype).scatter_reduce_(0, bins, attn, reduce="amax", include_self=True)
    ex = (attn - mx[bins]).exp()
    den = torch.zeros(n_bins, dtype=attn.dtype).index_add_(0, bins, ex)
    w = ex / den[bins]
    binned = torch.zeros(n_bins, dtype=attn.dtype).index_add_(0, bins, w * output)
    any_valid = torch.zeros(n_bins, dtype=torch.long).scatter_reduce_(0, bins, valid.long(), reduce="amax", include_self=True).bool()
    binned = torch.sigmoid(binned)
    binned.masked_fill_(~any_valid, 0)
    return binned, w


def generate(gen: FragGNN, engine: FragmentEngine, cond: torch.Tensor, threshold: float = 0.0, max_nodes: int | None = 100) -> dict:
    """FragGNN.predict_mol for one molecule: the fragment DAG, as {hash: entry} (entries: frag, max_broken, tree_depth,
    prob_gen, score, form, base_mass, frag_hs, max_remove_hs, max_add_hs), kept to the min-score entry of each formula
    and the max_nodes most probable."""
    max_depth = engine.max_tree_depth
    root_frag = engine.get_root_frag()
    root_form_vec = torch.FloatTensor(common.formula_to_dense(common.form_from_smi(engine.smiles)))
    root_graph, _ = _nn.frag_graph(engine, root_frag, gen.embed_elem_group, gen.add_hs)
    with torch.no_grad():
        root_emb = gen.root_embedding(_nn.with_pe(root_graph, gen.pe_embed_k), cond)
    form_to_min_score, frag_hash_to_entry = {}, {}
    stack = [root_frag]
    depth = 0
    root_hash = engine.wl_hash(root_frag)
    root_entry = {"frag": int(root_frag), "frag_hash": root_hash, "max_broken": 0, "tree_depth": 0, "id": 0, "prob_gen": 1,
                  "score": engine.score_fragment(root_frag)[1]}
    id_ = 1
    root_entry.update(engine.atom_pass_stats(root_frag, depth=0))
    form_to_min_score[root_entry["form"]] = root_entry["score"]
    frag_hash_to_entry[root_hash] = root_entry
    probs = [1]  # every entry's prob_gen, ascending (the decode's cur_probs, kept sorted)
    with torch.no_grad():
        while depth < max_depth:
            graphs, new_stack, n2o, forms = [], [], [], []
            for f in stack:
                g, kept = _nn.frag_graph(engine, f, gen.embed_elem_group, gen.add_hs)
                if len(kept) > 1:
                    graphs.append(_nn.with_pe(g, gen.pe_embed_k))
                    new_stack.append(f)
                    n2o.append(np.asarray(kept))
                    forms.append(engine.formula_from_kept_inds(kept))
            if not graphs:
                break
            stack = new_stack
            frag_forms = torch.FloatTensor(np.array([common.formula_to_dense(i) for i in forms]))
            new_hashes = [engine.wl_hash(f) for f in stack]
            broken = torch.FloatTensor(np.array([frag_hash_to_entry[h]["max_broken"] for h in new_hashes]))
            pred_leaving = gen.leaving(graphs, root_emb, cond, broken, root_form_vec, frag_forms)
            depth += 1
            if max_nodes is None or len(probs) < max_nodes:
                min_prob = threshold
            else:
                min_prob = float(torch.FloatTensor([probs[-max_nodes]])[0])
            sorted_order = []
            for item_ind, (frag, h, pred, nto) in enumerate(zip(stack, new_hashes, pred_leaving, n2o)):
                parent_prob = frag_hash_to_entry[h]["prob_gen"]
                for atom_ind, (atom_pred, prob_gen) in enumerate(zip(pred, parent_prob * pred)):
                    sorted_order.append((prob_gen.item(), atom_ind, atom_pred.item(), item_ind))
            sorted_order.sort(key=lambda x: -x[0])  # stable, as sorted(..., key=-prob_gen)
            new_stack = []
            for prob_gen, atom_ind, atom_pred, item_ind in sorted_order:
                if prob_gen <= min_prob:
                    continue
                frag_int, frag_hash, nto = stack[item_ind], new_hashes[item_ind], n2o[item_ind]
                atom = nto[atom_ind]
                out_dicts = engine.remove_atom(frag_int, int(atom))
                parent_broken = frag_hash_to_entry[frag_hash]["max_broken"]
                for out_dict in out_dicts:
                    out_hash, out_frag, rm_bond_t = out_dict["new_hash"], out_dict["new_frag"], out_dict["rm_bond_t"]
                    current_entry = frag_hash_to_entry.get(out_hash)
                    max_broken = parent_broken + rm_bond_t
                    if current_entry is None:
                        new_stack.append(out_frag)
                        new_entry = {"frag": int(out_frag), "frag_hash": out_hash, "score": engine.score_fragment(int(out_frag))[1], "id": id_,
                                     "max_broken": max_broken, "tree_depth": depth, "prob_gen": prob_gen}
                        id_ += 1
                        new_entry.update(engine.atom_pass_stats(out_frag, depth=max_broken))
                        temp_form = new_entry["form"]
                        form_to_min_score[temp_form] = min(new_entry["score"], form_to_min_score.get(temp_form, float("inf")))
                        frag_hash_to_entry[out_hash] = new_entry
                        bisect.insort(probs, prob_gen)
                    else:
                        old = current_entry["prob_gen"]
                        current_entry["prob_gen"] = max(old, prob_gen)
                        if current_entry["prob_gen"] != old:
                            del probs[bisect.bisect_left(probs, old)]
                            bisect.insort(probs, current_entry["prob_gen"])
                    if max_nodes is None or len(probs) < max_nodes:
                        min_prob = threshold
                    else:
                        min_prob = probs[-max_nodes]
            stack = new_stack
    frag_hash_to_entry = {k: v for k, v in frag_hash_to_entry.items() if form_to_min_score[v["form"]] == v["score"]}
    if max_nodes is not None:
        keys = sorted(frag_hash_to_entry, key=lambda x: -frag_hash_to_entry[x]["prob_gen"])
        frag_hash_to_entry = {k: frag_hash_to_entry[k] for k in keys[:max_nodes]}
    return frag_hash_to_entry


def predict(gen: FragGNN, inten: IntenGNN, smiles: str, energy: float, adduct: str, instrument: str, threshold: float = 0.0,
            max_nodes: int = 100) -> dict | None:
    """JointModel.predict_mol (binned_out False, adduct_shift True) for one root SMILES (already _chem.root_smiles): the
    fragment DAG, then the intensity model's per-position output and its binned spectrum."""
    engine = FragmentEngine(smiles)
    cond_g = gen.conditioning(adduct, energy, instrument)
    frags = generate(gen, engine, cond_g, threshold=threshold, max_nodes=max_nodes)
    root_graph, _ = _nn.frag_graph(engine, engine.get_root_frag(), inten.embed_elem_group, inten.add_hs)
    graphs, forms, base, broken, add_hs, rm_hs, frag_ints = [], [], [], [], [], [], []
    for k, sub in frags.items():  # _convert_to_dgl with last_row=True: every fragment of the DAG
        g, kept = _nn.frag_graph(engine, sub["frag"], inten.embed_elem_group, inten.add_hs)
        graphs.append(_nn.with_pe(g, inten.pe_embed_k))
        forms.append(engine.formula_from_kept_inds(kept))
        base.append(sub["base_mass"])
        broken.append(sub["max_broken"])
        add_hs.append(sub["max_add_hs"])
        rm_hs.append(sub["max_remove_hs"])
        frag_ints.append(sub["frag"])
    shift = np.array([common.ion2mass[adduct], -common.ELECTRON_MASS if common.is_positive_adduct(adduct) else common.ELECTRON_MASS])
    masses = engine.shift_bucket_masses[None, None, :] + shift[None, :, None] + np.array(base)[:, None, None]
    cond_i = inten.conditioning(adduct, energy, instrument)
    with torch.no_grad():
        out = inten.intensities(root_graph, graphs, cond_i, torch.LongTensor(broken), torch.FloatTensor(add_hs), torch.FloatTensor(rm_hs),
                                torch.FloatTensor(masses), torch.FloatTensor(common.formula_to_dense(common.form_from_smi(smiles))),
                                torch.FloatTensor(np.array([common.formula_to_dense(f) for f in forms])))
    out["n_fragments"] = len(graphs)
    out["frag_ints"] = frag_ints
    return out
