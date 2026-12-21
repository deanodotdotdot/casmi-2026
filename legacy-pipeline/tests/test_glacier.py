"""predict/scorers/glacier, the vendored GLACIER inference: the torch replacement of DGL's random-walk encoding against
hand-computed landing probabilities, the membership decoder against an explicit tagged memory (MIST's own test), the
padding helpers, the per-atom table and the Graphormer input of ethanol, the SMILES filter, the spectrum merge, and,
when the release checkpoint is on disk, strict loading and a deterministic aspirin simulation."""
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from predict.scorers import glacier as G
from predict.scorers.glacier import _chem, _nn
from predict.scorers.glacier._decoder import _MembershipDecoderLayer
from predict.scorers.glacier._features import TreeProcessor

CKPT = Path(__file__).resolve().parent.parent / "build" / "rankers" / "glacier" / "downloads" / "zenodo_23303289" / "glacier_msg.ckpt"


def test_random_walk_pe_path():
    # path 0-1-2, unit weights: P = [[0,1,0],[.5,0,.5],[0,1,0]]; diag(P) = 0, diag(P^2) = (.5, 1, .5), diag(P^3) = 0
    row, col = torch.tensor([0, 1, 1, 2]), torch.tensor([1, 0, 2, 1])
    pe = _nn.random_walk_pe(row, col, torch.ones(4), num_nodes=3, k=3)
    torch.testing.assert_close(pe, torch.tensor([[0.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.5, 0.0]]))


def test_random_walk_pe_weighted():
    # edge 0-1 weight 2, 1-2 weight 1: P[1] = (2/3, 0, 1/3); diag(P^2) = (2/3, 1, 1/3)
    row, col = torch.tensor([0, 1, 1, 2]), torch.tensor([1, 0, 2, 1])
    pe = _nn.random_walk_pe(row, col, torch.tensor([2.0, 2.0, 1.0, 1.0]), num_nodes=3, k=2)
    torch.testing.assert_close(pe[:, 1], torch.tensor([2 / 3, 1.0, 1 / 3]))
    single = _nn.random_walk_pe(torch.zeros(0, dtype=torch.int64), torch.zeros(0, dtype=torch.int64), torch.zeros(0), num_nodes=1, k=3)
    assert single.shape == (1, 3) and float(single.abs().sum()) == 0.0


def test_membership_attention_matches_explicit_tagged_memory():
    # MIST's tests/test_glacier_decoder.py, unchanged
    torch.manual_seed(51)
    layer = _MembershipDecoderLayer(8, 2, 16, 0., self_attn_mode="diagonal").eval()
    target = torch.randn(2, 3, 8)
    memory = torch.randn(2, 4, 8)
    groups = torch.randn(5, 8)
    membership = torch.randint(0, 5, (2, 3, 4))
    atom_pad = torch.tensor([[False, False, True, True], [False, False, False, False]])
    fragment_pad = torch.zeros(2, 3, dtype=torch.bool)
    actual = layer(target, memory, groups, membership, atom_pad, fragment_pad)
    x = layer.norm1(target + layer.self_transform(target))
    tagged = memory[:, None] + groups[membership]
    q = layer.q_proj(x).reshape(2, 3, 2, 4).permute(0, 2, 1, 3)
    k = layer.k_proj(tagged).reshape(2, 3, 4, 2, 4).permute(0, 3, 1, 2, 4)
    v = layer.v_proj(tagged).reshape(2, 3, 4, 2, 4).permute(0, 3, 1, 2, 4)
    scores = torch.einsum('bhfd,bhfnd->bhfn', q, k) * layer.scale
    scores = scores.masked_fill(atom_pad[:, None, None, :], float('-inf'))
    context = torch.einsum('bhfn,bhfnd->bhfd', scores.softmax(-1), v)
    context = context.permute(0, 2, 1, 3).reshape(2, 3, 8)
    x = layer.norm2(x + layer.out_proj(context))
    expected = layer.norm3(x + layer.linear2(F.relu(layer.linear1(x))))
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_pad_and_pack():
    packed = torch.arange(10).reshape(5, 2)
    lengths = torch.tensor([2, 3])
    padded = _nn.pad_packed_tensor(packed, lengths, -1)
    assert padded.shape == (2, 3, 2)
    assert padded[0, 2].tolist() == [-1, -1] and padded[1, 0].tolist() == [4, 5]
    assert torch.equal(_nn.pack_padded_tensor(padded, lengths), packed)


def test_atom_table_and_formula():
    t = _chem.AtomTable("CCO")
    assert t.atom_symbols == ["C", "C", "O"] and t.atom_hs.tolist() == [3, 2, 1] and t.total_hs == 6
    H = _chem.ELEMENT_TO_MASS["H"]
    np.testing.assert_allclose(t.atom_weights_h, [12 + 3 * H, 12 + 2 * H, 15.99491461957 + H], atol=1e-6)
    assert _chem.form_from_smi("CC(=O)[O-]") == "C2H3O2"
    v = _chem.formula_to_dense("C2H6O")
    assert v[_chem.VALID_ELEMENTS.index("C")] == 2 and v[_chem.VALID_ELEMENTS.index("H")] == 6 and v.sum() == 9


def test_normalize_smiles():
    assert _chem.normalize_smiles("OCC") == "CCO"
    assert _chem.normalize_smiles("not a smiles") is None
    assert _chem.normalize_smiles("[Li]C") is None  # lithium: outside the model's elements
    assert _chem.normalize_smiles("C" * 101) is None


def test_graphormer_input_of_ethanol():
    tp = TreeProcessor(pe_embed_k=14, root_encode="graphormer", embed_elem_group=True, multi_hop_max_dist=10)
    g = tp.create_graphormer_input(_chem.Chem.MolFromSmiles("CCO"), multi_hop_max_dist=10)
    assert g["num_atoms"] == 3 and g["x"].shape == (3, tp.get_node_feats()) == (3, 89)
    assert g["degree"].tolist() == [1, 2, 1]
    assert g["spatial_pos"].tolist() == [[0, 1, 2], [1, 0, 1], [2, 1, 0]]
    assert g["attn_edge_type"].shape == (3, 3, tp.get_edge_feats()) == (3, 3, 30)
    assert g["edge_input"].shape == (3, 3, 10, 30) and g["attn_bias"].shape == (4, 4) and float(g["attn_bias"].abs().sum()) == 0
    # the C0-O2 path holds the two bonds C0-C1 and C1-O2 in its first two slots
    assert torch.equal(g["edge_input"][0, 2, 0], g["attn_edge_type"][0, 1].long()) and torch.equal(g["edge_input"][0, 2, 1], g["attn_edge_type"][1, 2].long())
    # the last 14 columns are the random-walk encoding; on the path C-C-O, P = [[0,1,0],[.5,0,.5],[0,1,0]] and diag(P^2) = (.5, 1, .5)
    torch.testing.assert_close(g["x"][:, -14 + 1], torch.tensor([0.5, 1.0, 0.5]))


def test_merge_rows():
    # bins of 1500 / 149999 Da: 100.001 and 100.005 fall in bin 10001, 100.02 in 10002; 50.0 has no intensity
    mz = np.array([100.001, 100.005, 100.02, 50.0, 60.0])
    it = np.array([0.2, 0.5, 0.1, 0.0, 0.3])
    m, i = G.merge_rows(mz, it, upper_limit=1500, num_bins=150000)
    assert m.tolist() == [60.0, 100.005, 100.02] and i.tolist() == [0.3, 0.5, 0.1]


@pytest.mark.skipif(not CKPT.exists(), reason="the GLACIER release checkpoint is not downloaded")
def test_checkpoint_end_to_end():
    from predict.scorers.glacier._model import CheckpointGLACIER
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    res = CheckpointGLACIER(**ck["hyper_parameters"]).load_state_dict(ck["state_dict"], strict=False)
    assert not res.missing_keys and not res.unexpected_keys
    model = G.load(CKPT, threads=2)
    a, b = G.simulate(model, ["OC(=O)c1ccccc1OC(C)=O", "not a smiles"], 20.0)
    assert b is None and a.smiles == "CC(=O)Oc1ccccc1C(=O)O"
    top = a.mz[np.argsort(-a.intensity)[:3]]
    assert np.isclose(top, 121.0284, atol=1e-3).any() and np.isclose(top, 163.0390, atol=1e-3).any()  # C7H5O3+, [M+H-H2O]+
    again = G.simulate(model, ["CC(=O)Oc1ccccc1C(=O)O"], 20.0)[0]
    assert np.array_equal(again.mz, a.mz) and np.array_equal(again.intensity, a.intensity)
    with pytest.raises(ValueError):
        G.simulate(model, ["CCO"], 20.0, adduct="[M-H]-")


# ------------------------------------------------------------------------------------------------- the glacier scorer

from predict.scorers.glacier import _scorer as GS  # noqa: E402


def test_measured_spectrum_and_cosine():
    m = GS.measured_of([50.0, 80.0, 99.0, 120.0], [1.0, 0.5, 0.2, 0.9], 120.5, "[M+H]+", [30.0])
    assert m.adduct == "[M+H]+" and m.energy == GS.FIXED_ENERGY and m.mz.tolist() == [50.0, 80.0, 99.0]  # 120 is in the precursor region
    assert abs(np.linalg.norm(m.w) - 1) < 1e-12
    assert GS.measured_of([50.0], [1.0], 120.5, "[M+K]+", None) is None and GS.measured_of([50.0], [1.0], 120.5, "[M-H]-", None) is None
    nh4 = GS.measured_of([50.0, 110.0], [1.0, 1.0], 120.5, "[M+NH4]+", [20.0, 40.0])
    assert nh4.adduct == "[M+H]+" and nh4.energy == GS.FIXED_ENERGY and nh4.mz.tolist() == [50.0]  # cut at the [M+H]+ ion - 1.5
    assert abs(GS.cosine(m, m.mz.copy(), m.w.copy() ** 2) - 1.0) < 1e-12  # the same peaks: cosine 1
    assert GS.cosine(m, np.array([60.0]), np.array([1.0])) == 0.0
    # one-to-one: two simulated peaks within tolerance of one measured peak count once
    one = GS.measured_of([50.0], [1.0], 120.5, "[M+H]+", None)
    assert abs(GS.cosine(one, np.array([50.0, 50.005]), np.array([1.0, 1.0])) - 1 / np.sqrt(2)) < 1e-12


def test_energy_policies(monkeypatch):
    assert GS.energy_of([20.0, 40.0]) == GS.FIXED_ENERGY == 35.0
    monkeypatch.setattr(GS, "ENERGY_POLICY", "spectrum")
    assert GS.energy_of([30.04]) == 30.0 and np.isnan(GS.energy_of([20.0, 40.0])) and np.isnan(GS.energy_of(None))
    monkeypatch.setattr(GS, "ENERGY_POLICY", "nan")
    assert np.isnan(GS.energy_of([30.0]))


def test_chosen_candidates_are_multi_member_groups_in_the_first_40():
    from predict.scorers import MoleculeInput
    s = GS.GlacierScorer()
    smiles = ["CCO", "COC", "CCC"] + ["CCCC"] * 0 + ["C" * 4 + "O"] * 1 + ["CCCCN"]
    m = MoleculeInput("m", None, [f"K{i}" for i in range(len(smiles))], smiles)
    assert s.chosen(m) == [0, 1]  # C2O1 twice; C3, C4O1 and C4N1 once each
    many = MoleculeInput("m", None, [f"K{i}" for i in range(45)], ["CCO"] * 39 + ["CCC"] + ["COC"] * 5)
    assert s.chosen(many) == list(range(39))  # CCC alone among the first 40; the last five beyond them


@pytest.mark.skipif(not GS.LOCAL_CHECKPOINT.exists(), reason="build/rankers/glacier/kaggle_dataset/glacier_msg.ckpt is absent")
def test_scorer_contract(tmp_path, monkeypatch):
    import pandas as pd
    from predict.scorers import Context, MoleculeInput, check_output, load
    monkeypatch.setattr(GS, "SIM_CACHE", tmp_path / "sims")
    s = load("glacier")
    s.sims, s.cos = {}, {}
    rows = pd.DataFrame({"ms2_mzs": [[65.0388, 77.0386, 91.0542, 105.0335], [91.0542]], "ms2_normalized_intensities": [[0.2, 0.5, 1.0, 0.3], [1.0]],
                         "precursor_mz": [137.0597, 137.0597], "adduct": ["[M+H]+", "[M-H]-"], "collision_energy_ev": [[20.0], None]})
    smiles = ["CC(=O)Oc1ccccc1", "COC(=O)c1ccccc1", "Cc1ccc(O)cc1C=O", "CCCCCCCC"]  # three C8O2 isomers and an octane
    m = MoleculeInput("m", rows, ["A", "B", "C", "D"], smiles)
    ctx = Context("benchmark", processes=2)
    s.prepare(ctx)
    out = check_output(s, [m], s.score([m], ctx))["m"]
    col = {c: i for i, c in enumerate(s.columns)}
    assert np.isnan(out[3]).all()  # octane: alone in its composition, not simulated
    assert not np.isnan(out[:3, col["glacier_cos"]]).any() and (out[:3, col["glacier_n"]] == 1).all()  # the negative spectrum is not comparable
    assert np.isnan(out[:, col["glacier_na_cos"]]).all()  # no [M+Na]+ spectrum
    assert sorted(out[:3, col["glacier_cos_rank"]].tolist())[0] == 1 and not np.isinf(out).any()
    assert len(list((tmp_path / "sims").glob("part-*.parquet"))) == 1
    s2 = GS.GlacierScorer()  # a fresh scorer reads the disk cache and gives the same values
    s2.prepare(ctx)
    np.testing.assert_array_equal(np.nan_to_num(check_output(s2, [m], s2.score([m], ctx))["m"], nan=-9), np.nan_to_num(out, nan=-9))
    assert s2.timing["simulations"] == 0


def test_rows_are_not_cleaned_again():
    m = GS.measured_of([100.0, 100.001, 150.0], [1.0, 0.9, 0.5], 300.0, "[M+H]+", None)
    assert m.mz.tolist() == [100.0, 100.001, 150.0]
