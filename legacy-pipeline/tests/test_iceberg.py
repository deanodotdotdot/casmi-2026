"""predict/scorers/iceberg, the vendored ICEBERG inference and its scorer: each change of the port against a literal
port of the original (the fragment hash's loop, the fragment featurisation, the decode with its full re-sorting),
DGL's message passing against a per-edge loop, the transformer layer against torch's, the bin pooling against an
explicit loop; the chemistry helpers; and, when the checkpoints are on disk, strict loading, the publisher's run names
in the checkpoints, a deterministic simulation (no reference output is published), equal values from the worker pool
and from this process, and the scorer contract. The registered S1 variant is checked byte for byte, and (opt in,
ICEBERG_REAL_DATA=1) its served lists on a sample against main's end-to-end run."""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from predict.scorers import Context, MoleculeInput, check_output, load
from predict.scorers.iceberg import _chem, _model, _nn
from predict.scorers.iceberg._fragmentation import FragmentEngine, _hash_label

ROOT = Path(__file__).resolve().parent.parent
DL = ROOT / "build" / "rankers" / "iceberg" / "downloads" / "zenodo_18502041"
GEN, INTEN = DL / "msg_gen.ckpt", DL / "msg_inten_cosine.ckpt"
HAVE_CKPT = GEN.exists() and INTEN.exists()
MOLS = ["CC(=O)Oc1ccccc1C(=O)O", "COc1cc(C=CC(=O)O)ccc1O", "CN1CCCC1c1cccnc1", "O=C1c2ccccc2C(=O)c2c(O)cccc21", "CC(C)=CCCC(C)=CCO"]


# ------------------------------------------------------------------------------------- literal ports of the original

def wl_hash_literal(e: FragmentEngine, template_fragment: int) -> str:
    """fragmentation.FragmentEngine.wl_hash as written (including `cur_hash = new_hashes`)."""
    cur_hashes = [f"{i}" for i in e.atom_symbols]

    def get_graph_hash(full_hashes):
        counter = Counter(full_hashes)
        return _hash_label(str(tuple(sorted(counter.items(), key=lambda x: x[0]))))

    graph_hash = get_graph_hash(cur_hashes)
    iterations, changed, ct = e.natoms, True, 0
    while ct <= iterations and changed:
        new_hashes, temp_atoms = [], 0
        for atom in range(e.natoms):
            atombit = 1 << atom
            cur_hash = cur_hashes[atom]
            if not atombit & template_fragment:
                new_hashes.append(cur_hash)
                continue
            temp_atoms += 1
            labels = []
            for t in e.bonded_atoms[atom]:
                tb = 1 << t
                if not tb & template_fragment:
                    continue
                labels.append(f"{e.bond_to_type[tb | atombit]}_{cur_hashes[t]}")
            new_hashes.append(_hash_label(cur_hash + "".join(sorted(labels))))
        iterations = temp_atoms
        new_graph_hash = get_graph_hash(new_hashes)
        changed = new_graph_hash != graph_hash
        graph_hash = new_graph_hash
        cur_hash = new_hashes  # noqa: F841  (the original's assignment)
        ct += 1
    return graph_hash


def frag_graph_reference(e: FragmentEngine, frag: int):
    """TreeProcessor.featurize_frag + dgl_featurize as written (per fragment, per atom)."""
    kept, symbols = e.get_present_atoms(frag)
    bond_types, bonds = e.get_present_edges(frag)
    old_to_new = np.zeros(e.natoms, dtype=int)
    old_to_new[kept] = np.arange(len(kept))
    nb = old_to_new[np.vstack(bonds)] if bonds else np.empty((0, 2), dtype=int)
    x = torch.from_numpy(np.vstack([_chem.element_to_position[el] for el in symbols]))
    x = torch.hstack([x, torch.from_numpy(np.vstack([_chem.element_to_group[el] for el in symbols]))])
    x = torch.hstack([x, torch.eye(_chem.MAX_H)[torch.from_numpy(np.array(e.atom_hs)[kept])]]).float()
    s, d = torch.from_numpy(nb[:, 0]), torch.from_numpy(nb[:, 1])
    t = torch.from_numpy(np.array(bond_types))
    return x, torch.cat([s, d]), torch.cat([d, s]), torch.cat([t, t]).long(), kept


def generate_reference(gen, engine, cond, threshold=0.0, max_nodes=100):
    """FragGNN.predict_mol + auto_regressive_decode for one molecule as written (cur_probs re-sorted after every new
    fragment, the bookkeeping kept), with this port's forward()."""
    max_depth = engine.max_tree_depth
    root_frag = engine.get_root_frag()
    root_form_vec = torch.FloatTensor(_chem.formula_to_dense(_chem.form_from_smi(engine.smiles)))
    rg, _ = _nn.frag_graph(engine, root_frag)
    root_emb = gen.root_embedding(_nn.with_pe(rg, gen.pe_embed_k), cond)
    form_to_min_score, fh2e = {}, {}
    stack, depth = [root_frag], 0
    rh = engine.wl_hash(root_frag)
    re_ = {"frag": int(root_frag), "frag_hash": rh, "parents": [], "atoms_pulled": [], "left_pred": [], "max_broken": 0, "tree_depth": 0,
           "id": 0, "prob_gen": 1, "score": engine.score_fragment(root_frag)[1]}
    id_ = 1
    re_.update(engine.atom_pass_stats(root_frag, depth=0))
    form_to_min_score[re_["form"]] = re_["score"]
    fh2e[rh] = re_
    while depth < max_depth:
        graphs, new_stack, infos = [], [], []
        for i in stack:
            g, kept = _nn.frag_graph(engine, i)
            if len(kept) > 1:
                graphs.append(_nn.with_pe(g, gen.pe_embed_k))
                new_stack.append(i)
                infos.append({"new_to_old": np.array(kept), "form": engine.formula_from_kept_inds(kept)})
        if not graphs:
            break
        stack = new_stack
        frag_form_vecs = torch.FloatTensor(np.array([_chem.formula_to_dense(i["form"]) for i in infos]))
        new_hashes = [engine.wl_hash(i) for i in stack]
        broken = torch.FloatTensor(np.array([fh2e[h]["max_broken"] for h in new_hashes]))
        pred_leaving = gen.leaving(graphs, root_emb, cond, broken, root_form_vec, frag_form_vecs)
        depth += 1
        cur_probs = sorted([i["prob_gen"] for i in fh2e.values()])[::-1]
        thresh = torch.FloatTensor([cur_probs[:max_nodes][-1]])
        min_prob = (torch.full_like(thresh, threshold) if len(cur_probs) < max_nodes else thresh)[0]
        items = list(zip(stack, new_hashes, pred_leaving, [d["new_to_old"] for d in infos]))
        so = []
        for item_ind, item in enumerate(items):
            parent_prob = fh2e[item[1]]["prob_gen"]
            for atom_ind, (atom_pred, prob_gen) in enumerate(zip(item[2], parent_prob * item[2])):
                so.append(dict(item_ind=item_ind, atom_ind=atom_ind, prob_gen=prob_gen.item(), atom_pred=atom_pred.item(), orig_entry=items[item_ind]))
        so = sorted(so, key=lambda x: -x["prob_gen"])
        new_stack = []
        for it in so:
            prob_gen = it["prob_gen"]
            if prob_gen <= min_prob:
                continue
            frag_int, frag_hash, _, n2o = it["orig_entry"]
            atom = n2o[it["atom_ind"]]
            out_dicts = engine.remove_atom(frag_int, int(atom))
            fh2e[frag_hash]["atoms_pulled"].append(int(atom))
            fh2e[frag_hash]["left_pred"].append(float(it["atom_pred"]))
            parent_broken = fh2e[frag_hash]["max_broken"]
            for od in out_dicts:
                cur = fh2e.get(od["new_hash"])
                max_broken = parent_broken + od["rm_bond_t"]
                if cur is None:
                    new_stack.append(od["new_frag"])
                    ne = {"frag": int(od["new_frag"]), "frag_hash": od["new_hash"], "score": engine.score_fragment(int(od["new_frag"]))[1], "id": id_,
                          "parents": [frag_hash], "atoms_pulled": [], "left_pred": [], "max_broken": max_broken, "tree_depth": depth, "prob_gen": prob_gen}
                    id_ += 1
                    ne.update(engine.atom_pass_stats(od["new_frag"], depth=max_broken))
                    form_to_min_score[ne["form"]] = min(ne["score"], form_to_min_score.get(ne["form"], float("inf")))
                    fh2e[od["new_hash"]] = ne
                else:
                    cur["parents"].append(frag_hash)
                    cur["prob_gen"] = max(cur["prob_gen"], prob_gen)
                cp = sorted([i["prob_gen"] for i in fh2e.values()])[::-1]
                min_prob = threshold if len(cp) < max_nodes else cp[max_nodes - 1]
        stack = new_stack
    fh2e = {k: v for k, v in fh2e.items() if form_to_min_score[v["form"]] == v["score"]}
    keys = sorted(list(fh2e.keys()), key=lambda x: -fh2e[x]["prob_gen"])
    return {k: fh2e[k] for k in keys[:max_nodes]}


# ----------------------------------------------------------------------------------------------- the port's pieces

@pytest.mark.parametrize("smi", MOLS + ["C1CC2CCC1C2", "OC1OC(CO)C(O)C(O)C1O"])
def test_wl_hash_equals_the_original_loop(smi):
    e = FragmentEngine(_chem.root_smiles(smi))
    rng = np.random.default_rng(0)
    frags = {e.get_root_frag()}
    for atom in range(e.natoms):  # the fragments one removal produces, and random subsets
        frags |= {d["new_frag"] for d in e.remove_atom(e.get_root_frag(), atom)}
    frags |= {int(sum(1 << a for a in range(e.natoms) if rng.random() < 0.6)) or 1 for _ in range(20)}
    for f in frags:
        assert e.wl_hash(f) == wl_hash_literal(e, f)


@pytest.mark.parametrize("smi", MOLS)
def test_frag_graph_equals_the_original_featurisation(smi):
    e = FragmentEngine(_chem.root_smiles(smi))
    frags = [e.get_root_frag()] + [d["new_frag"] for a in range(e.natoms) for d in e.remove_atom(e.get_root_frag(), a)]
    for f in frags:
        g, kept = _nn.frag_graph(e, f)
        x, s, d, t, k = frag_graph_reference(e, f)
        assert kept == k and torch.equal(g.x, x) and torch.equal(g.src, s) and torch.equal(g.dst, d) and torch.equal(g.etype, t)
        assert g.x.shape[1] == _chem.ELEMENT_DIM + _chem.ELEMENT_GROUP_DIM + _chem.MAX_H == 32


def test_engine_on_ethanol_and_a_ring():
    e = FragmentEngine("CCO")
    assert e.atom_symbols == ["C", "C", "O"] and e.atom_hs.tolist() == [3, 2, 1] and e.total_hs == 6
    st = e.atom_pass_stats(0b011, depth=1)  # C-C after losing the oxygen
    H = _chem.ELEMENT_TO_MASS["H"]
    assert st["form"] == "C2H5" and np.isclose(st["base_mass"], 24 + 5 * H) and st["max_remove_hs"] == 1 and st["max_add_hs"] == 1
    assert e.score_fragment(0b011) == (1, 1)  # one broken C-O bond, a hetero bond scores 1
    assert e.score_fragment(0b110) == (1, 2)  # one broken C-C bond scores 2
    r = FragmentEngine("C1CCCCC1")  # removing a ring atom leaves one chain of 5 (its two neighbours in one fragment)
    out = r.remove_atom(r.get_root_frag(), 0)
    assert len(out) == 1 and bin(out[0]["new_frag"]).count("1") == 5 and out[0]["rm_bond_t"] == 1


def test_random_walk_pe():
    # path 0-1-2 with bond types 1 and 2: P[1] = (1/3, 0, 2/3); diag(P^2) = (1/3, 1, 2/3)
    row, col = torch.tensor([0, 1, 1, 2]), torch.tensor([1, 0, 2, 1])
    pe = _nn.random_walk_pe(row, col, torch.tensor([1.0, 1.0, 2.0, 2.0]), num_nodes=3, k=3)
    torch.testing.assert_close(pe[:, 0], torch.zeros(3))
    torch.testing.assert_close(pe[:, 1], torch.tensor([1 / 3, 1.0, 2 / 3]))
    assert _nn.random_walk_pe(torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long), torch.zeros(0), 1, 4).abs().sum() == 0


def test_gated_graph_conv_equals_a_per_edge_loop():
    torch.manual_seed(0)
    conv = _nn.GatedGraphConv(8, 8, n_steps=3, n_etypes=4).eval()
    src, dst = torch.tensor([0, 1, 1, 2, 2, 3, 0, 3]), torch.tensor([1, 0, 2, 1, 3, 2, 3, 0])
    et = torch.tensor([1, 1, 2, 2, 1, 1, 3, 3])
    x = torch.randn(4, 8)
    got = conv(x, src, dst, et)
    h = x.clone()
    for _ in range(3):  # DGL: apply_edges(W_type h_src), update_all(copy_e, sum)
        a = torch.zeros_like(h)
        for k in range(len(src)):
            a[dst[k]] += conv.linears[int(et[k])](h[src[k]])
        h = conv.gru(a, h)
    torch.testing.assert_close(got, h, atol=1e-6, rtol=1e-5)


def test_transformer_layer_equals_torch():
    torch.manual_seed(1)
    ours = _nn.TransformerEncoderLayer(16, nhead=8, batch_first=True, dim_feedforward=64).eval()
    ref = nn.TransformerEncoderLayer(16, 8, dim_feedforward=64, batch_first=True, norm_first=False).eval()
    for p in list(ours.parameters()):
        nn.init.normal_(p, 0, 0.2)
    ref.load_state_dict(ours.state_dict(), strict=True)
    x = torch.randn(2, 5, 16)
    mask = torch.tensor([[False] * 5, [False, False, False, True, True]])
    with torch.no_grad():
        a, b = ours(x, src_key_padding_mask=mask), ref(x, src_key_padding_mask=mask)
    torch.testing.assert_close(a[0], b[0], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(a[1, :3], b[1, :3], atol=1e-5, rtol=1e-4)


def test_pool_bins_equals_an_explicit_loop():
    torch.manual_seed(2)
    bins = torch.tensor([3, 3, 5, 3, 7, 7, 5, 1])
    attn = torch.randn(8)
    valid = torch.tensor([True, True, False, True, False, False, True, True])
    attn = attn.masked_fill(~valid, -99999)
    out = torch.randn(8)
    binned, w = _model.pool_bins(attn, out, valid, bins, 10)
    for b in range(10):
        sel = bins == b
        if not sel.any() or not valid[sel].any():
            assert binned[b] == 0
            continue
        ww = torch.softmax(attn[sel], 0)
        torch.testing.assert_close(w[sel], ww)
        torch.testing.assert_close(binned[b], torch.sigmoid((ww * out[sel]).sum()))
    assert binned[7] == 0 and binned[1] > 0


def test_merge_peaks():
    m, i = np.array([100.0, 100.00005, 50.0, 100.2, 60.0]), np.array([0.2, 0.1, 0.0, 0.3, 0.4])
    from predict.scorers.iceberg import merge_peaks
    mz, it = merge_peaks(m, i)
    assert mz.tolist() == [60.0, 100.0, 100.2] and np.allclose(it, [0.4, 0.3, 0.3])


def test_root_smiles():
    assert _chem.root_smiles("C[C@H](N)C(=O)O") == _chem.root_smiles("CC(N)C(=O)O")  # stereo removed
    assert _chem.root_smiles("OC(=O)c1ccccc1OC(C)=O") == "CC(=O)Oc1ccccc1C(=O)O"
    assert _chem.root_smiles("not a smiles") is None and _chem.root_smiles("") is None
    assert _chem.root_smiles("[Li]CC") is None  # lithium: outside the model's elements
    assert _chem.root_smiles("C" * 101) is None  # the port's heavy-atom guard
    assert _chem.form_from_smi("CC(=O)[O-]") == "C2H3O2"


# --------------------------------------------------------------------------------------------- the checkpoints

def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def model():
    from predict.scorers import iceberg as I
    torch.set_num_threads(1)
    return I.load(GEN, INTEN)


@pytest.mark.skipif(not HAVE_CKPT, reason="the FOAM checkpoints are not downloaded")
def test_checkpoints_are_the_publisher_files_and_load_strictly():
    assert md5(GEN) == "2650c6755e27984ad05e1d9471278fba" and md5(INTEN) == "9795184f4ed992838012eb37e88cc4aa"  # Zenodo 18502041
    for path, cls, run in ((GEN, _model.FragGNN, "results/dag_msg_allev/split_rnd1/"), (INTEN, _model.IntenGNN, "results/dag_inten_msg/split_1_rnd1_cosine/")):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        res = cls(**ck["hyper_parameters"]).load_state_dict(ck["state_dict"], strict=False)
        assert not res.missing_keys and not res.unexpected_keys
        cb = [v for k, v in ck["callbacks"].items() if k.startswith("ModelCheckpoint")][0]
        assert cb["best_model_path"].startswith(run)  # the run names of ms-pred's configs dag_train_msg_allev / dag_inten_train_msg_allev
        assert ck["pytorch-lightning_version"] == "1.6.0"


@pytest.mark.skipif(not HAVE_CKPT, reason="the FOAM checkpoints are not downloaded")
@pytest.mark.parametrize("smi", MOLS[:3])
def test_decode_equals_the_original_decode(model, smi):
    e = FragmentEngine(_chem.root_smiles(smi))
    cond = model.gen.conditioning("[M+H]+", 35.0, "QTOF")
    with torch.no_grad():
        a = _model.generate(model.gen, e, cond)
        b = generate_reference(model.gen, FragmentEngine(_chem.root_smiles(smi)), cond)
    assert list(a) == list(b)
    for k in a:
        assert {f: a[k][f] for f in ("frag", "max_broken", "tree_depth", "prob_gen", "score", "form", "base_mass", "max_remove_hs", "max_add_hs")} == \
               {f: b[k][f] for f in ("frag", "max_broken", "tree_depth", "prob_gen", "score", "form", "base_mass", "max_remove_hs", "max_add_hs")}


@pytest.mark.skipif(not HAVE_CKPT, reason="the FOAM checkpoints are not downloaded")
def test_simulation_is_deterministic_and_sane(model):
    from predict.scorers import iceberg as I
    a = I.simulate(model, "OC(=O)c1ccccc1OC(C)=O", 35.0, "[M+H]+", "QTOF")
    b = I.simulate(model, "CC(=O)Oc1ccccc1C(=O)O", 35.0, "[M+H]+", "QTOF")
    assert a.smiles == b.smiles == "CC(=O)Oc1ccccc1C(=O)O" and np.array_equal(a.mz, b.mz) and np.array_equal(a.intensity, b.intensity)
    assert 0 < a.n_fragments <= I.MAX_NODES and len(a.mz) > 10 and np.all(np.diff(a.mz) > 0) and np.all(a.intensity > 0)
    top = a.mz[np.argsort(-a.intensity)[:2]]
    assert np.isclose(top, 121.0284, atol=1e-3).any() and np.isclose(top, 163.0390, atol=1e-3).any()  # C7H5O2+, [M+H-H2O]+
    na = I.simulate(model, "CC(=O)Oc1ccccc1C(=O)O", 35.0, "[M+Na]+", "QTOF")
    assert na is not None and not np.array_equal(na.mz, a.mz)
    assert I.simulate(model, "not a smiles") is None
    with pytest.raises(ValueError):
        I.simulate(model, "CCO", 35.0, "[M+NH4]+")  # not a trained adduct: the scorer uses the [M+H]+ proxy


def scorer_inputs():
    a = np.array([65.0386, 95.0491, 121.0284, 139.039, 163.039, 181.0495])
    rows = pd.DataFrame({"molecule_id": ["m"] * 3, "spectrum_id": ["s1", "s2", "s3"], "ms2_mzs": [a, a, a],
                         "ms2_normalized_intensities": [np.array([0.1, 0.1, 1.0, 0.05, 0.4, 0.2])] * 3,
                         "precursor_mz": [181.0495, 181.0495 + 17.0265, 181.0495], "adduct": ["[M+H]+", "[M+NH4]+", "[M-H]-"],
                         "ionization_mode": ["positive", "positive", "negative"], "collision_energy_ev": [[20.0], [20.0], [20.0]]})
    keys = ["A", "B", "C", "D", "E"]
    smiles = ["CC(=O)Oc1ccccc1C(=O)O", "COC(=O)c1ccccc1C(=O)O", "CC(=O)c1ccc(O)cc1C(=O)O", "CCO", "OC(=O)c1cc(C(=O)O)cc(O)c1"]
    return MoleculeInput("m", rows, keys, smiles)


@pytest.mark.skipif(not HAVE_CKPT or not (ROOT / "build" / "rankers" / "glacier" / "kaggle_dataset" / "glacier_msg.ckpt").exists(),
                    reason="the ICEBERG or GLACIER checkpoints are not on disk")
def test_scorer_contract_pool_and_glacier_column(tmp_path, monkeypatch):
    import predict.scorers.glacier as GL
    import predict.scorers.iceberg._scorer as S
    from predict.scorers.glacier._scorer import GlacierScorer
    monkeypatch.setenv("GLACIER_SIM_CACHE", str(tmp_path / "glacier"))  # neither scorer reads or writes a shared cache here
    monkeypatch.setenv(S.SIM_CACHE_ENV, str(tmp_path / "iceberg"))
    monkeypatch.setattr(GL, "SCORER", GlacierScorer())
    sc = load("iceberg")
    assert sc.name == "iceberg" and all(c.startswith("iceberg_") for c in sc.columns) and len(sc.columns) == 8
    fresh = S.IcebergScorer()
    m = scorer_inputs()
    ctx = Context("serve", processes=1, log=lambda *_: None, extra={S.TOP_POSITIONS_KEY: 4})
    fresh.prepare(ctx)
    X = check_output(fresh, [m], fresh.score([m], ctx))["m"]
    assert np.isnan(X[3:]).all()  # D is alone in its formula and E is outside the first 4: no value
    assert not np.isnan(X[:3, 0]).any() and (X[:3, 5] == 2).all()  # [M+H]+ and the [M+NH4]+ proxy; the negative spectrum has none
    assert sorted(X[:3, 2].tolist()) == [1.0, 2.0, 3.0] and np.isclose(X[:3, 4].mean(), 0.0) and np.isnan(X[:3, 6]).all()
    glacier = GL.SCORER.score([m], Context("serve", processes=1, log=lambda *_: None, extra={}))["m"][:, 0]
    np.testing.assert_allclose(X[:3, 7], X[:3, 0] - glacier[:3])
    # the same simulations from a pool of workers equal this process's (one thread each)
    pooled = S.IcebergScorer()
    pooled.prepare(ctx)
    pooled.sims = {}
    monkeypatch.setattr(S, "POOL_MIN_TASKS", 1)
    pairs = fresh.pairs([m], ctx)
    pooled.simulate(pairs, processes=2, log=lambda *_: None)
    for p in dict.fromkeys(pairs):
        assert np.array_equal(pooled.sims[p][0], fresh.sims[p][0]) and np.array_equal(pooled.sims[p][1], fresh.sims[p][1])
    # benchmark mode refuses to let GLACIER simulate (a GLACIER with an empty cache)
    monkeypatch.setenv("GLACIER_SIM_CACHE", str(tmp_path / "glacier_empty"))
    monkeypatch.setattr(GL, "SCORER", GlacierScorer())
    other = S.IcebergScorer()
    other.prepare(ctx)
    with pytest.raises(RuntimeError, match="GLACIER lacks"):
        other.score([m], Context("benchmark", processes=1, log=lambda *_: None, extra={S.TOP_POSITIONS_KEY: 4}))


# ------------------------------------------------------------------------------------------ existing methods unchanged

S1 = "merge_rerank_combined3_regroup_top300"
S1_BLOCK_MD5 = "fb4cf1f591b342b8f3c02827ecc4afea"  # json.dumps(block, sort_keys=True) of main at b887801
S1_MODEL_MD5 = "df7fe8ef0e253916777e1e92dc8cae2c"  # predict/rerank_model_combined3_regroup_top300.json (results/rankers/scope/README.md)


def test_s1_variant_and_model_unchanged():
    params = json.loads((ROOT / "predict" / "merge_params.json").read_text())
    block = params["variants"][S1]
    assert hashlib.md5(json.dumps(block, sort_keys=True).encode()).hexdigest() == S1_BLOCK_MD5
    assert md5(ROOT / "predict" / block["rerank"]["model"]) == S1_MODEL_MD5
    assert block["rerank"]["extra"] == ["frag2", "glacier", "analogue"] and "iceberg_top_positions" not in block["rerank"].get("scorer_extra", {})


REAL = os.environ.get("ICEBERG_REAL_DATA") == "1"


@pytest.mark.skipif(not (REAL and (ROOT / "build" / "benchmark" / "submissions" / f"{S1}@poolAB_t1_class2.csv").exists()),
                    reason="opt-in (ICEBERG_REAL_DATA=1; loads the library, the ranker and the scorers, about 25 GB)")
def test_s1_served_lists_unchanged_on_a_sample():
    """S1's served lists on a seeded sample of dev molecules, by this branch's serving code, equal the lists of main's
    end-to-end run (rankers/iceberg/check_unchanged.py writes the record)."""
    from rankers.iceberg.check_unchanged import check
    doc = check(n=8, conditions=("class2",), log=lambda *_: None)
    assert doc["pass"], doc["conditions"]


def test_folds_file_found_in_this_checkout_when_its_recorded_path_is_gone(tmp_path, monkeypatch):
    """rankers/folds.py: folds_t2.json records its table's absolute path in the worktree that wrote it; once that
    worktree is gone the same file name under this checkout's build/merge/ is read, and the md5 check still decides."""
    from rankers import folds as FO
    merge = tmp_path / "merge"
    merge.mkdir()
    (merge / "rerank_t2.parquet").write_bytes(b"table bytes")
    doc = {"table": str(tmp_path / "gone" / "build" / "merge" / "rerank_t2.parquet"), "table_md5": hashlib.md5(b"table bytes").hexdigest(),
           "molecules": 2, "folds": {"0": ["a"], "1": ["b"]}}
    (tmp_path / "folds_t2.json").write_text(json.dumps(doc))
    monkeypatch.setattr(FO, "FOLDS_FILE", tmp_path / "folds_t2.json")
    monkeypatch.setattr(FO, "MERGE_BUILD", merge)
    FO.folds.cache_clear()
    try:
        assert FO.folds() == {0: ["a"], 1: ["b"]}
        (merge / "rerank_t2.parquet").write_bytes(b"another table")
        FO.folds.cache_clear()
        with pytest.raises(ValueError, match="was drawn on another"):
            FO.folds()
    finally:
        FO.folds.cache_clear()
