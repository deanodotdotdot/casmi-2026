"""predict/scorers/glacier2 (results/rankers/glacier2/README.md): the energy policies, the adduct families and their
fragment cuts, simulations at the vocabulary's other adducts (equal to glacier's own for [M+H]+ and [M+Na]+), the
column contract, the store shared with the glacier scorer (whose values stay the same), and, opt-in on real data, the
submitted variant's served lists unchanged."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from clean.adducts import CL, HCOOH, NH4, PROTON
from predict.scorers.glacier import _scorer as GS
from predict.scorers.glacier2 import _scorer as S

HAVE_CKPT = GS.LOCAL_CHECKPOINT.exists()


def test_energy_list_and_rounding():
    assert S.energy_list(None) == () and S.energy_list([20.0, np.nan, -1.0, 40.0]) == (20.0, 40.0)
    assert S.energy_list(np.array([35.0])) == (35.0,) and S.energy_list(["x", 10]) == (10.0,)
    assert S.round_ev(27.4) == 25.0 and S.round_ev(27.5) == 30.0 and S.round_ev(0.0) == 0.0


def test_policy_energies():
    lists = [(20.0, 40.0, 60.0), (40.0,), (), (28.4,)]
    assert S.policy_energies("fixed35", lists) == [(35.0,)] * 4
    assert S.policy_energies("fixed60", lists) == [(60.0,)] * 4
    # mol_mean: the mean of the listed spectra's means (40, 40, 28.4) = 36.13 -> 35, for every spectrum (also the one listing none)
    assert S.policy_energies("mol_mean", lists) == [(35.0,)] * 4
    assert S.policy_energies("mol_mean", [(), ()]) == [(S.FALLBACK_EV,)] * 2
    assert S.policy_energies("spec_mean", lists) == [(40.0,), (40.0,), (S.FALLBACK_EV,), (30.0,)]
    assert S.policy_energies("each_sum", lists) == [(20.0, 40.0, 60.0), (40.0,), (S.FALLBACK_EV,), (30.0,)]
    assert S.aggregation("each_max") == "max" and S.aggregation("fixed35") == "one" and S.aggregation("mol_mean") == "one"
    with pytest.raises(ValueError):
        S.policy_energies("nope", lists)


def rows_of(adducts, precursors, energies=None, peaks=None):
    n = len(adducts)
    return pd.DataFrame({"ms2_mzs": peaks or [[50.0, 80.0, 99.0, 150.0, 199.0, 260.0]] * n,
                         "ms2_normalized_intensities": [[1.0, 0.5, 0.2, 0.9, 0.4, 0.3]] * n,
                         "precursor_mz": precursors, "adduct": adducts, "collision_energy_ev": energies or [[20.0, 40.0]] * n})


def test_families_cuts_and_modes():
    M = 250.0
    r = rows_of(["[M+H]+", "[M+NH4]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-", "[2M+H]+"],
                [M + PROTON, M + NH4, M + 22.989, M + 38.963, M - PROTON, M + HCOOH - PROTON, M + CL, M - PROTON - 18.0106, 2 * M + PROTON])
    sp = S.spectra_of(r, "fixed35", "direct", "direct")
    fam = {x.row: x for x in sp}
    assert [x.family for x in sp] == ["H", "H", "Na", "K", "N", "N", "N", "N"] and 8 not in fam  # [2M+H]+ is not comparable
    assert fam[0].label == "[M+H]+" and fam[1].label == "[M+H]+" and fam[2].label == "[M+Na]+" and fam[3].label == "[M+K]+"
    assert all(fam[i].label == "[M-H]-" and fam[i].shift == 0.0 for i in (4, 5, 6, 7))
    for i in (1, 5, 6):  # NH4, formate, chloride: cut below the compared ion ([M+H]+ / [M-H]-)
        ion = M + PROTON if i == 1 else M - PROTON
        assert abs(fam[i].cut - (ion - S.BELOW_PRECURSOR)) < 1e-9
    assert abs(fam[7].cut - (r["precursor_mz"][7] - S.BELOW_PRECURSOR)) < 1e-9
    assert fam[5].mz.max() <= fam[5].cut and 260.0 not in fam[5].mz.tolist()
    shift = S.spectra_of(r, "fixed35", "na", "shift")
    assert {x.label for x in shift if x.family == "N"} == {"[M+H]+"} and all(abs(x.shift + 2 * PROTON) < 1e-12 for x in shift if x.family == "N")
    assert {x.label for x in shift if x.family == "K"} == {"[M+K]+@[M+Na]+"}
    off = S.spectra_of(r, "fixed35", "off", "off")
    assert [x.family for x in off] == ["H", "H", "Na"]
    each = S.spectra_of(r, "each_mean", "off", "off", families={"H"})
    assert [x.energies for x in each] == [(20.0, 40.0), (20.0, 40.0)]


def test_summed_and_spectrum_cosine():
    a = (np.array([100.002, 200.0]), np.array([2.0, 1.0]))
    b = (np.array([100.006, 300.0]), np.array([1.0, 1.0]))
    mz, it = S.summed([a, b, None])
    assert mz.tolist() == [100.002, 200.0, 300.0] and it.tolist() == [2.0, 0.5, 1.0]  # each scaled to its own base peak; 100.002 and 100.006 share a bin
    sp = S.Spectrum("H", "[M+H]+", (20.0, 40.0), 400.0, np.array([100.0, 200.0]), np.array([1.0, 1.0]) / np.sqrt(2))
    c1, c2 = GS.cosine(sp, *a), GS.cosine(sp, *b)
    assert abs(S.spectrum_cosine(sp, [a, b], "each_mean") - (c1 + c2) / 2) < 1e-12
    assert abs(S.spectrum_cosine(sp, [a, b], "each_max") - max(c1, c2)) < 1e-12
    assert abs(S.spectrum_cosine(sp, [a, b], "each_sum") - GS.cosine(sp, *S.summed([a, b]))) < 1e-12
    assert np.isnan(S.spectrum_cosine(sp, [None, None], "each_mean"))
    neg = S.Spectrum("N", "[M+H]+", (35.0,), 400.0, np.array([100.0 - 2 * PROTON]), np.array([1.0]), shift=-2 * PROTON)
    assert abs(S.spectrum_cosine(neg, [(np.array([100.0]), np.array([1.0]))], "fixed35") - 1.0) < 1e-12  # the [M+H]+ peak moved by -2 protons


def test_group_stats():
    v = np.array([0.5, 0.2, np.nan, 0.9, 0.1])
    comps = np.array(["A", "A", "A", "B", "B"], dtype=object)
    rank, gap, z = S.group_stats(v, comps)
    assert rank.tolist()[:2] == [1.0, 2.0] and np.isnan(rank[2]) and rank[3] == 1.0 and rank[4] == 2.0
    assert np.allclose(gap[[0, 1, 3, 4]], [0.3, -0.3, 0.8, -0.8]) and np.allclose(z[[0, 1]], [1.0, -1.0])


def test_column_contract():
    from predict.scorers import load
    s = load("glacier2")
    assert s.name == "glacier2" and all(c.startswith("glacier2_") for c in s.columns) and len(set(s.columns)) == len(s.columns)
    assert s.columns[:7] == tuple(c.replace("glacier_", "glacier2_") for c in GS.COLUMNS)  # glacier's seven, then the new ones
    assert S.ENERGY_POLICY in S.POLICIES and S.K_MODE in ("direct", "na", "off") and S.N_MODE in ("direct", "shift", "off")


@pytest.mark.skipif(not HAVE_CKPT, reason="build/rankers/glacier/kaggle_dataset/glacier_msg.ckpt is absent")
def test_simulate_as_equals_glacier_and_moves_masses():
    from predict.scorers import glacier as G
    from predict.scorers.glacier import _chem as C
    from predict.scorers.glacier2._sim import mode_shifts, simulate_as
    model = G.load(GS.LOCAL_CHECKPOINT, threads=2)
    smi = "CC(=O)Oc1ccccc1C(=O)O"
    for a in ("[M+H]+", "[M+Na]+"):
        ref = G.simulate(model, [smi], [30.0], a, "QTOF", batch_size=1)[0]
        got = simulate_as(model, smi, 30.0, a)
        assert np.array_equal(ref.mz, got.mz) and np.array_equal(ref.intensity, got.intensity) and np.array_equal(ref.rows_mz, got.rows_mz)
    na = simulate_as(model, smi, 30.0, "[M+Na]+")
    k = simulate_as(model, smi, 30.0, "[M+Na]+", "[M+K]+")
    assert np.array_equal(na.rows_intensity, k.rows_intensity)  # the same model run; only the masses move
    d = np.round(k.rows_mz - na.rows_mz, 6)
    assert set(d.tolist()) <= {0.0, round(C.ion2mass["[M+K]+"] - C.ion2mass["[M+Na]+"], 6)} and (d != 0).any()
    neg = simulate_as(model, smi, 30.0, "[M-H]-")
    m = 180.04225873  # aspirin's monoisotopic mass: the intact molecule's row in mode 0 is [M-H]- (M - H + e)
    assert np.isclose(neg.rows_mz, m + mode_shifts("[M-H]-")[0], atol=1e-4).any() and not np.isclose(neg.rows_mz, m + C.ion2mass["[M+H]+"], atol=1e-4).any()
    with pytest.raises(ValueError):
        simulate_as(model, smi, 30.0, "[M+H]+", "[M-H]-")  # polarities differ
    with pytest.raises(ValueError):
        simulate_as(model, smi, 30.0, "[M+Li]+")  # not in the vocabulary


@pytest.mark.skipif(not HAVE_CKPT, reason="build/rankers/glacier/kaggle_dataset/glacier_msg.ckpt is absent")
def test_scorer_contract_and_shared_store(tmp_path, monkeypatch):
    from predict.scorers import Context, MoleculeInput, check_output
    monkeypatch.setenv(GS.SIM_CACHE_ENV, str(tmp_path / "sims"))
    rows = pd.DataFrame({"ms2_mzs": [[65.0388, 77.0386, 91.0542, 105.0335], [91.0542, 93.0346], [77.0, 91.0542]],
                         "ms2_normalized_intensities": [[0.2, 0.5, 1.0, 0.3], [1.0, 0.4], [0.3, 1.0]],
                         "precursor_mz": [137.0597, 135.0452, 175.0156], "adduct": ["[M+H]+", "[M-H]-", "[M+K]+"],
                         "collision_energy_ev": [[20.0], None, [40.0]]})
    smiles = ["CC(=O)Oc1ccccc1", "COC(=O)c1ccccc1", "Cc1ccc(O)cc1C=O", "CCCCCCCC"]  # three C8O2 isomers and an octane
    m = MoleculeInput("m", rows, ["A", "B", "C", "D"], smiles)
    ctx = Context("benchmark", processes=2, extra={GS.TOP_POSITIONS_KEY: 40})
    g_alone = GS.GlacierScorer()
    g_alone.prepare(ctx)
    ref = check_output(g_alone, [m], g_alone.score([m], ctx))["m"]
    monkeypatch.setattr(S, "N_MODE", "direct")  # the direct negative simulation and the direct [M+K]+ one
    monkeypatch.setattr(S, "K_MODE", "direct")
    base = GS.GlacierScorer()  # a fresh store: glacier2 first, then glacier on the same store
    s = S.Glacier2Scorer(base=base)
    s.prepare(ctx)
    out = check_output(s, [m], s.score([m], ctx))["m"]
    col = {c: i for i, c in enumerate(s.columns)}
    assert np.isnan(out[3]).all() and not np.isinf(out).any()  # octane: alone in its composition
    np.testing.assert_array_equal(out[:, :6], np.where(np.isnan(ref[:, :6]), np.nan, ref[:, :6]))  # fixed35: glacier's columns exactly
    assert not np.isnan(out[:3, col["glacier2_neg_cos"]]).any() and (out[:3, col["glacier2_neg_n"]] == 1).all()
    assert not np.isnan(out[:3, col["glacier2_k_cos"]]).any() and (out[:3, col["glacier2_all_n"]] == 3).all()
    assert any(k[1] == "[M-H]-" for k in base.sims) and any(k[1] == "[M+K]+" for k in base.sims)
    after = check_output(base, [m], base.score([m], ctx))["m"]  # glacier on the store glacier2 filled: the same values
    np.testing.assert_array_equal(np.nan_to_num(after, nan=-9), np.nan_to_num(ref, nan=-9))
    fresh = S.Glacier2Scorer(base=GS.GlacierScorer())  # the disk cache holds glacier2's simulations: nothing simulated again
    fresh.prepare(ctx)
    np.testing.assert_array_equal(np.nan_to_num(check_output(fresh, [m], fresh.score([m], ctx))["m"], nan=-9), np.nan_to_num(out, nan=-9))
    assert fresh.timing["simulations"] == 0
    monkeypatch.setattr(S, "N_MODE", "shift")  # the shipped mode: the [M+H]+ simulations moved by -2 protons, no [M-H]- simulation
    shifted = S.Glacier2Scorer(base=GS.GlacierScorer())
    shifted.prepare(ctx)
    sh = check_output(shifted, [m], shifted.score([m], ctx))["m"]
    assert not np.isnan(sh[:3, col["glacier2_neg_cos"]]).any() and shifted.timing["simulations"] == 0  # every [M+H]+ simulation is cached
    np.testing.assert_array_equal(sh[:, :8], out[:, :8])  # the positive columns do not depend on the negative mode
    monkeypatch.setattr(S, "N_MODE", "off")
    monkeypatch.setattr(S, "K_MODE", "off")
    off = check_output(fresh, [m], fresh.score([m], ctx))["m"]
    assert np.isnan(off[:, col["glacier2_neg_cos"]]).all() and np.isnan(off[:, col["glacier2_k_cos"]]).all() and (off[:3, col["glacier2_all_n"]] == 1).all()


REAL = os.environ.get("GLACIER2_REAL_DATA") == "1"


@pytest.mark.skipif(not REAL, reason="opt-in (GLACIER2_REAL_DATA=1; loads the library, the ranker and the scorers, about 25 GB)")
def test_submitted_lists_unchanged_on_a_sample():
    """merge_rerank_combined3_regroup_top300's served lists on a seeded sample of dev molecules, by this branch's code
    with GLACIER's cache extended by glacier2's parts, equal the pre-push end-to-end run's lists (rankers/scope.py
    check-unchanged; the record results/rankers/glacier2/unchanged_s1.json)."""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    out = root / "build" / "rankers" / "glacier2" / "unchanged_s1_test.json"
    subprocess.run([sys.executable, "-I", str(root / "rankers" / "glacier2" / "unchanged.py"), "--n", "8", "--out", str(out)], check=True, cwd=root)
    import json
    doc = json.loads(out.read_text())
    assert doc["pass"], doc["conditions"]


E2E = Path(__file__).resolve().parent.parent / "build" / "benchmark" / "submissions"
S1 = "merge_rerank_combined3_regroup_top300"


@pytest.mark.skipif(not (E2E / f"{S1}@poolAB_g2_t1_class2.csv").exists(), reason="needs this branch's end-to-end run (@poolAB_g2) beside S1's pre-push one")
def test_submitted_lists_unchanged_end_to_end():
    """S1's served lists over all of tier 1, under every condition, from this branch's end-to-end run (its code, GLACIER's
    cache with glacier2's parts) equal the pre-push run's (results/rankers/glacier2/unchanged_s1.json)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from rankers.glacier2.unchanged import from_e2e
    doc = from_e2e(S1, "@poolAB_g2")
    assert doc["pass"], {c: v if isinstance(v, str) else v["differing"] for c, v in doc["conditions"].items()}


def test_registered_variant_is_marked_not_a_candidate(tmp_path, monkeypatch):
    """The glacier2 variant stays registered (its rule adopted it) but its submission string says first that it is not
    a submission candidate, and rankers/glacier2/register.py writes exactly that block again from S1's (the review of 3
    November 2026), so a re-registration cannot drop the warning."""
    import json
    import shutil
    import sys
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    from rankers.glacier2 import register as RG
    label = "combined3_regroup_top300_glacier2"
    params = json.loads((root / "predict" / "merge_params.json").read_text())
    block = params["variants"][f"merge_rerank_{label}"]
    assert block["submission"].startswith("NOT A SUBMISSION CANDIDATE: do not submit")
    assert block["submission"].startswith(RG.NOT_A_CANDIDATE[label])
    without = {**params, "variants": {k: v for k, v in params["variants"].items() if k != f"merge_rerank_{label}"}}
    (tmp_path / "predict").mkdir()
    (tmp_path / "predict" / "merge_params.json").write_text(json.dumps(without, indent=2) + "\n")
    shutil.copy(root / "predict" / f"rerank_model_{label}.json", tmp_path / "predict")
    monkeypatch.setattr(RG, "ROOT", tmp_path)
    assert RG.register(label) == block
    assert (tmp_path / "predict" / "merge_params.json").read_text() == (root / "predict" / "merge_params.json").read_text()
    assert not params["variants"][S1]["submission"].startswith("NOT")  # S1's string is untouched
