"""The opt-in retrieval strategy must share selection with serving and preserve defaults."""
import numpy as np
import pytest

from predict.class3.channel import Channel, relatives_of
from predict.class3.generate import Generator, Relative
from tests.test_class3 import _toy_model
from tests.test_analogue import library, query_rows  # fixtures
from predict.scorers import Context, MoleculeInput
from predict.scorers.analogue import AnalogueScorer


def test_explicit_depth_preserves_standard_cache_and_visible_prefix(library):
    scorer = AnalogueScorer()
    ctx = Context("benchmark", library=library, visible=np.array([True, True, False, True, True]), key="masked", log=lambda *_: None)
    mols = [MoleculeInput("q", query_rows(), [], [])]
    ordinary = scorer.find(mols, ctx)
    deep = scorer.find(mols, ctx, depth=1000)
    assert list(deep["q"].items())[:100] == list(ordinary["q"].items())
    assert scorer.found[(ctx.key, "q")] == ordinary["q"]
    assert scorer.found_depth[(ctx.key, 1000, "q")] == deep["q"]
    assert "ANB" not in deep["q"]  # its only spectrum was hidden
    with pytest.raises(ValueError):
        scorer.find(mols, ctx, depth=0)


def test_mass_feasible_selects_deep_reference_without_inventing_rank(tmp_path):
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from rankers.class3_round10.generators import feasible_relatives
    cfg = {"model": str(_toy_model(tmp_path / "model.json")), "slots": [2, 5, 10], "threshold": .02, "gate_library": False,
           "relative_selection": "mass_feasible", "analogue_depth": 1000}
    channel = Channel(cfg)
    smi = {f"bad{i}": "[Na+]" for i in range(100)} | {"good": "c1ccccc1", "unused": "[K+]"}
    analogues = {k: (.7, .6, .7, 0.) for k in smi}
    mass = Descriptors.ExactMolWt(Chem.MolFromSmiles("Cc1ccccc1"))
    refs = relatives_of(analogues, smi.get, len(analogues))
    old = feasible_relatives(Generator(), mass, refs)
    new = channel.generator.compatible_relatives(mass, refs)
    assert old == new and new[0].rank == 101
    cands = channel.candidates(analogues, smi.get, mass)
    assert any(c.smiles == "Cc1ccccc1" for c in cands)
    evidence = channel.feature_analogues(analogues, cands)
    assert "good" in evidence and "unused" not in evidence and len(evidence) == 101
    default = Channel({k: v for k, v in cfg.items() if k not in {"relative_selection", "analogue_depth"}})
    assert default.candidates(dict(list(analogues.items())[:100]), smi.get, mass) == []


def test_compatible_relatives_respects_pairs_flag():
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    g = Generator()
    ref = Relative("benzene", "c1ccccc1", 37)
    # Two oxygen additions, absent from the table's single-edit masses.
    target = Descriptors.ExactMolWt(Chem.MolFromSmiles("Oc1ccccc1O"))
    assert g.compatible_relatives(target, [ref], pairs=True) == [ref]
    assert g.compatible_relatives(target, [ref], pairs=False) == []
