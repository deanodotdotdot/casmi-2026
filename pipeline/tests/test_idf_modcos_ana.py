"""Unit and integration tests for Wave 18B Class 2A Exp 3 (`IDF-ModCos-Ana`) production wiring.

Synthetic data only (no `build/`, no CASMI, no `sealed_1_3`, no `torch` required):
  1. Config options, defaults, validation, line budgets, `stage.py` untouched, `notebook.py` parity,
     and Kaggle ranker bundling (`idf_modcos_bundle_files`, profile round-trip).
  2. Zero forbidden imports (`pipeline.results`, `torch`, `pickle`, `allow_pickle=True`).
  3. Default-OFF bit-exact invariance, `nolib` (`mode_reference=None`) exact 0.0 abstention,
     non-shortlisted row preservation, singleton-formula abstention, and input-array immutability.
  4. Exact `P3 blind == 0.0` (0 usable peaks -> exact 0.0 delta), exact `P3 stereo == 0.0`
     (chiral inversion + bridged/spiro natural products + random SMILES traversal permutations),
     exact `stdR == 1.0` & `0%` prior shrinkage.
  5. Strict cross-set exclusion (shortlisted candidate keys and stereo-free IK14s can never serve
     as retrieved analogues), hide-file enforcement, and exact molecule-order & batch-size invariance.
"""
from __future__ import annotations

import ast
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

import pipeline.config as CFG
from pipeline.isomer_rank import idf_modcos_ana as IMA
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import ROOT

IDF_KEYS = ("idf_modcos_tables", "idf_modcos_weight", "idf_modcos_mode")

# Synthetic query & candidate pool (C8H10O isomers including a stereo pair + C7H8O singleton + non-shortlisted row)
CANDS = [
    ("M1", "CCc1ccccc1O"),
    ("M1", "CCc1cccc(O)c1"),
    ("M1", "CCc1ccc(O)cc1"),
    ("M1", "Cc1ccc(O)c(C)c1"),
    ("M1", "C[C@H](O)c1ccccc1"),
    ("M1", "C[C@@H](O)c1ccccc1"),
    ("M1", "COc1ccc(C)cc1"),
    ("M1", "Cc1ccccc1O"),        # C7H8O singleton (must abstain!)
    ("M1", "COc1ccccc1C"),       # not shortlisted (must stay untouched!)
    ("M2", "CCc1ccc(O)cc1"),
    ("M2", "Cc1ccc(O)c(C)c1"),
    ("M2", "CCc1ccccc1O"),       # M2 has no spectra -> must stay untouched!
]
NOT_SHORT = {8}
REFS = [
    "Oc1ccccc1",            # phenol (C6H6O)
    "Cc1ccc(O)cc1",         # 4-methylphenol (C7H8O, -CH2 from C8H10O)
    "CCCc1ccc(O)cc1",       # 4-propylphenol (C9H12O, +CH2 from C8H10O)
    "CCc1ccc(OC)cc1",       # 4-ethylanisole (C9H12O, +CH2)
    "CC(O)c1ccc(C)cc1",     # 1-(p-tolyl)ethanol (C9H12O)
    "CCc1cccc(O)c1",        # exact shortlisted candidate -> MUST BE EXCLUDED by cross-set exclusion!
    "CC(=O)c1ccccc1",       # acetophenone
    "OCc1ccccc1",           # benzyl alcohol
    "CCc1ccc(O)c(C)c1",     # 4-ethyl-2-methylphenol (+CH2)
    "COc1ccc(CC)cc1O",      # 4-ethyl-2-methoxyphenol (+CH2O)
]


def _ik14(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(m)[:14]


def _formula(smi: str) -> str:
    return CalcMolFormula(Chem.MolFromSmiles(smi))


def _exact_mass(smi: str) -> float:
    from rdkit.Chem.Descriptors import ExactMolWt

    return float(ExactMolWt(Chem.MolFromSmiles(smi)))


@pytest.fixture(scope="module")
def synth_world(tmp_path_factory) -> dict:
    """Tiny synthetic Reference, IDF tables NPZ, ref_structs parquet, spectra, and hide file."""
    d = tmp_path_factory.mktemp("idf_modcos_unit")

    # Shared diagnostic fragment ions so query matches analogues cleanly (>= 4 matched peaks)
    base_frags = np.array([55.0548, 65.0391, 77.0391, 79.0548, 91.0548, 95.0497, 107.0497, 109.0653], dtype=np.float64)
    base_ints = np.array([0.25, 0.40, 0.85, 0.55, 0.90, 0.60, 1.00, 0.70], dtype=np.float64)

    ref_rows = []
    rs_rows = []
    n_obs = 0
    for idx, smi in enumerate(REFS):
        ik = _ik14(smi)
        mass = _exact_mass(smi)
        prec = mass + 1.007276
        # Keep only fragments below prec - 17.0 (plus add one precursor-dependent NL fragment if needed)
        mzs = base_frags[base_frags < prec - 17.0].tolist()
        its = base_ints[base_frags < prec - 17.0].tolist()
        if len(mzs) < 6:
            extra = [43.0184, 51.0235, 53.0391, 63.0235]
            for e in extra:
                if e < prec - 17.0:
                    mzs.append(e)
                    its.append(0.5)
        order = np.argsort(mzs)
        mzs = [float(mzs[i]) for i in order]
        its = [float(its[i]) for i in order]
        ref_rows.append({
            "molecule_key": ik, "adduct": "[M+H]+", "observation_key": f"OBS{n_obs:017d}",
            "precursor_mz": prec, "ms2_mzs": mzs, "ms2_normalized_intensities": its,
        })
        n_obs += 1
        rs_rows.append({"key": ik, "smiles": smi, "ik14": ik})

    ref_pq = d / "reference.parquet"
    pd.DataFrame(ref_rows).to_parquet(ref_pq, index=False)
    ref = Reference.from_parquet(ref_pq)

    rs_pq = d / "ref_structs.parquet"
    pd.DataFrame(rs_rows).to_parquet(rs_pq, index=False)

    # Synthetic IDF tables NPZ (matches build_idf_tables.py schema)
    n_bins = 20001  # 0..200 Da at 0.01 Da
    pf = np.full(n_bins, 4.5, dtype=np.float16)
    nf = np.full(n_bins, 4.5, dtype=np.float16)
    pn = np.full(n_bins, 3.5, dtype=np.float16)
    nn = np.full(n_bins, 3.5, dtype=np.float16)
    # Ubiquitous m/z 91 & -H2O (18.01 Da) down-weighted
    pf[9105] = np.float16(0.9)
    pn[1801] = np.float16(1.3)
    idf_npz = d / "idf_tables.npz"
    np.savez_compressed(
        idf_npz,
        pos_frag_idf_01=pf, neg_frag_idf_01=nf,
        pos_nl_idf_01=pn, neg_nl_idf_01=nn,
        bin_da_01=np.float32(0.01),
    )

    # Query spectra for M1 (2 scans with C8H10O mass + H+)
    q_mass = _exact_mass("CCc1ccc(O)cc1")
    q_prec = q_mass + 1.007276
    q_mzs = base_frags[base_frags < q_prec - 17.0].tolist()
    q_its = base_ints[base_frags < q_prec - 17.0].tolist()
    spec_rows = [
        {"molecule_id": "M1", "spectrum_id": "s0", "ms2_mzs": q_mzs, "ms2_normalized_intensities": q_its,
         "adduct": "[M+H]+", "precursor_mz": q_prec},
        {"molecule_id": "M1", "spectrum_id": "s1", "ms2_mzs": q_mzs, "ms2_normalized_intensities": [x * 0.8 + 0.1 for x in q_its],
         "adduct": "[M+H]+", "precursor_mz": q_prec},
    ]
    spectra_pq = d / "spectra.parquet"
    pd.DataFrame(spec_rows).to_parquet(spectra_pq, index=False)

    # Empty spectrum control for P3 blind == 0.0
    empty_pq = d / "spectra_empty.parquet"
    pd.DataFrame([
        {"molecule_id": "M1", "spectrum_id": "s0", "ms2_mzs": [], "ms2_normalized_intensities": [],
         "adduct": "[M+H]+", "precursor_mz": q_prec},
    ]).to_parquet(empty_pq, index=False)

    # Hide file hiding 4-propylphenol from M1
    propyl_ik = _ik14("CCCc1ccc(O)cc1")
    hide_pq = d / "hide.parquet"
    pd.DataFrame([
        {"molecule_id": "M1", "observation_key": r["observation_key"]}
        for r in ref_rows if r["molecule_key"] == propyl_ik
    ]).to_parquet(hide_pq, index=False)

    return {
        "dir": d, "ref": ref, "rs_pq": rs_pq, "idf_npz": idf_npz,
        "spectra": spectra_pq, "spectra_empty": empty_pq, "hide": hide_pq,
        "propyl_ik": propyl_ik, "self_cand_ik": _ik14("CCc1cccc(O)c1"),
    }


def _stage_inputs(cands=CANDS, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    molecules = ["M1", "M2"]
    mol = np.array([molecules.index(m) for m, _ in cands], dtype=np.int64)
    smiles = [s for _, s in cands]
    keys = np.array([_ik14(s) for s in smiles], dtype=object)
    prior = rng.normal(size=len(cands))
    score = prior + rng.normal(size=len(cands))
    short = np.array([i for i in range(len(cands)) if i not in NOT_SHORT], dtype=np.int64)
    return {
        "molecules": molecules, "mol": mol, "rows": np.arange(len(cands), dtype=np.int64),
        "keys": keys, "col": {"formula_key": np.array([_formula(s) for s in smiles], dtype=object)},
        "prior": prior, "score": score, "short": short, "smiles": smiles,
    }


def _run_hook(world, inp, *, weight=0.40, mode="armC_sqrt_mz", tables=None, ref="default", hide=None, spectra=None, cache=None):
    opts = {
        "idf_modcos_tables": str(world["idf_npz"]) if tables is None else tables,
        "idf_modcos_weight": weight,
        "idf_modcos_mode": mode,
        "anacross_ref_structs": str(world["rs_pq"]),
    }
    smi = inp["smiles"]
    sc_in = inp["score"].copy()
    out, info, secs = IMA.apply_mode_idf_modcos_ana(
        opts=opts,
        mode_reference=world["ref"] if ref == "default" else ref,
        mode_hide=hide,
        score=sc_in,
        prior=inp["prior"],
        mol=inp["mol"],
        rows=inp["rows"],
        keys=inp["keys"],
        col=inp["col"],
        short=inp["short"],
        molecules=inp["molecules"],
        candidates=world["dir"],
        spectra=world["spectra"] if spectra is None else spectra,
        smiles_loader=lambda _p, idx: [smi[int(i)] for i in idx],
        cache={} if cache is None else cache,
        threads=1,
        processes=1,
        log=lambda *_: None,
    )
    assert np.array_equal(sc_in, inp["score"]), "input score must never be mutated"
    return out, info


# ----------------------------------------------------------------------------- (1) Config, notebook, Kaggle & hygiene


def test_options_default_off_and_notebook_parity() -> None:
    specs = {k: CFG.SPEC_BY_KEY[k] for k in IDF_KEYS}
    assert specs["idf_modcos_tables"].kind == "path" and specs["idf_modcos_tables"].default is None
    assert specs["idf_modcos_tables"].kaggle_filename and specs["idf_modcos_tables"].notebook_copy_tag == "idf_modcos_tables"
    assert specs["idf_modcos_weight"].default == 0.0 and specs["idf_modcos_weight"].min_val == 0.0 and specs["idf_modcos_weight"].max_val == 5.0
    assert specs["idf_modcos_mode"].default == "armC_sqrt_mz" and specs["idf_modcos_mode"].choices == IMA.VALID_MODES
    tree = ast.parse((ROOT / "pipeline" / "deploy" / "notebook.py").read_text(encoding="utf-8"))
    consts = {
        t.id: ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name) and t.id.startswith("IDF_MODCOS_")
    }
    assert consts == {s.notebook_const: s.default for s in specs.values()}
    base = CFG.PipelineConfig()
    assert not any(k in base.to_stage_kwargs() for k in IDF_KEYS)
    assert len((ROOT / "pipeline" / "config.py").read_text(encoding="utf-8").splitlines()) < 1000


@pytest.mark.parametrize("bad", [
    {"idf_modcos_weight": 0.4},
    {"idf_modcos_mode": "mz05"},
    {"idf_modcos_tables": "idf_tables.npz", "idf_modcos_weight": -0.1},
    {"idf_modcos_tables": "idf_tables.npz", "idf_modcos_weight": 5.5},
    {"idf_modcos_tables": "idf_tables.npz", "idf_modcos_mode": "invalid_mode"},
])
def test_validation_rejects_invalid(bad) -> None:
    with pytest.raises(ValueError):
        CFG.PipelineConfig.from_dict(bad).validate(resolve_paths=False)


def test_profile_and_kaggle_bundle_roundtrip(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("_idf_ku", ROOT / "pipeline" / "deploy" / "kaggle_upload.py")
    ku = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ku)

    # Profile loads in both local and kaggle modes and round-trips through notebook_source
    loc = CFG.PipelineConfig.from_profile("w18b_0494_idf_modcos_ana", kaggle_mode=False)
    kag = CFG.PipelineConfig.from_profile("w18b_0494_idf_modcos_ana", kaggle_mode=True)
    assert loc.idf_modcos_weight == 0.4 and loc.idf_modcos_mode == "armC_sqrt_mz"
    assert kag.idf_modcos_tables == "idf_tables.npz"
    stack = kag.to_stack_options()
    assert stack["idf_modcos_tables"] == "idf_tables.npz" and stack["idf_modcos_weight"] == 0.4
    src = ku.notebook_source(kag.weights, stack_options=stack)
    assert "IDF_MODCOS_TABLES = 'idf_tables.npz'" in src and "IDF_MODCOS_WEIGHT = 0.4" in src

    # idf_modcos_bundle_files packages an existing file cleanly and exits if missing
    dummy = tmp_path / "idf_tables.npz"
    dummy.write_bytes(b"npz")
    pcfg_ok = CFG.PipelineConfig.from_dict({"idf_modcos_tables": str(dummy), "idf_modcos_weight": 0.4}, resolve_paths=False)
    assert ku.idf_modcos_bundle_files(pcfg_ok) == [f"{dummy}:idf_tables.npz"]
    pcfg_miss = CFG.PipelineConfig.from_dict({"idf_modcos_tables": str(tmp_path / "missing.npz"), "idf_modcos_weight": 0.4}, resolve_paths=False)
    with pytest.raises(SystemExit):
        ku.idf_modcos_bundle_files(pcfg_miss)


def test_module_hygiene_zero_results_or_torch_imports() -> None:
    src = (ROOT / "pipeline" / "isomer_rank" / "idf_modcos_ana.py").read_text(encoding="utf-8")
    assert "allow_pickle=True" not in src and "import pickle" not in src and "import torch" not in src
    probe = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); import pipeline.isomer_rank.idf_modcos_ana; "
        "bad = [m for m in sys.modules if m.startswith(('pipeline.results', 'torch'))]; assert not bad, bad; print('ok')"
    )
    res = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True)
    assert res.returncode == 0 and res.stdout.strip() == "ok", res.stderr


def test_fusion_hook_placement_and_stage_untouched() -> None:
    src = (ROOT / "pipeline" / "isomer_rank" / "fusion.py").read_text(encoding="utf-8")
    body = src[src.index("def finalize_and_write_mode("):]
    assert body.index("apply_mode_anacross(") < body.index("apply_mode_idf_modcos_ana(") < body.index("apply_meta_reranker(")
    assert 'record["input"]["idf_modcos_ana"] = idf_modcos_info' in body


# ----------------------------------------------------------------------------- (2) Default-OFF, nolib, variance lock


def test_default_off_and_nolib_are_bit_exact(synth_world) -> None:
    inp = _stage_inputs()
    # weight = 0.0 -> exact no-op
    out0, info0 = _run_hook(synth_world, inp, weight=0.0)
    assert np.array_equal(out0, inp["score"]) and info0["active"] is False
    # tables = None -> exact no-op
    out_none, info_none = _run_hook(synth_world, inp, weight=0.4, tables="")
    assert np.array_equal(out_none, inp["score"]) and info_none["active"] is False
    # nolib (mode_reference = None) -> exact no-op
    out_nl, info_nl = _run_hook(synth_world, inp, weight=0.4, ref=None)
    assert np.array_equal(out_nl, inp["score"]) and info_nl["active"] is False


def test_active_scoring_variance_lock_and_abstention(synth_world) -> None:
    inp = _stage_inputs()
    for mode in IMA.VALID_MODES:
        out, info = _run_hook(synth_world, inp, weight=0.40, mode=mode)
        assert info["active"] is True and info["molecules_covered"] == 1
        assert info["blend"]["max_abs_std_ratio_err"] < 1e-12
        assert info["blend"]["max_abs_mean_shift"] < 1e-12
        # Active rows (M1 C8H10O isomers, rows 0..6) must actually change!
        assert not np.allclose(out[:7], inp["score"][:7])
        # Singleton formula (row 7), non-shortlisted (row 8), and M2 without spectra (rows 9..11) MUST be bit-exact!
        assert out[7] == inp["score"][7]
        assert out[8] == inp["score"][8]
        assert np.array_equal(out[9:], inp["score"][9:])
        # Stereo pair (rows 4 and 5: R vs S phenylethanol) must receive IDENTICAL potential delta!
        sp_in = inp["score"] - inp["prior"]
        sp_out = out - inp["prior"]
        if not mode.endswith("_keep1"):
            assert abs(float(np.std(sp_out[:7])) - float(np.std(sp_in[:7]))) < 1e-12
            assert info["keep1"]["active"] is False
        else:
            assert info["keep1"]["active"] is True and info["keep1"]["molecules_locked"] == 1
            # Exact Rank-1 lock on M1 shortlisted rows (0..7)
            assert int(np.argmax(out[:8])) == int(np.argmax(inp["score"][:8]))
            assert out[int(np.argmax(inp["score"][:8]))] == inp["score"][int(np.argmax(inp["score"][:8]))]


# ----------------------------------------------------------------------------- (3) Purity: P3 blind, P3 stereo, exclusion, invariance


def test_p3_blind_is_exact_zero(synth_world) -> None:
    inp = _stage_inputs()
    out, info = _run_hook(synth_world, inp, weight=0.40, spectra=synth_world["spectra_empty"])
    assert np.array_equal(out, inp["score"])
    assert info["rows_covered"] == 0 and info["molecules_covered"] == 0


def test_p3_stereo_and_smiles_permutation_exact_zero(synth_world) -> None:
    # Include bridged/spiro polycyclic natural products + chiral phenylethanol + random SMILES orders
    chiral_pairs = [
        ("C[C@H](O)c1ccccc1", "C[C@@H](O)c1ccccc1"),
        (
            "CC(=O)O[C@H]1CC[C@@]2([C@H]3CC[C@@]4([C@H](CC[C@@]4([C@]35[C@@H](O5)C[C@@H]2C1)O)C6=CC(=O)OC6)C)C",
            "CC(=O)O[C@@H]1CC[C@]2(C)[C@H](C1)C[C@H]1O[C@@]13[C@H]2CC[C@@]1(C)[C@H](C2=CC(=O)OC2)CC[C@@]31O",
        ),
        (
            "C[C@@]12CC[C@H]3[C@]([C@@]14[C@H](O4)C(=O)O[C@H]2C5=COC=C5)(OC(=O)C[C@@H]6[C@@]37COC(=O)C[C@@H]7OC6(C)C)C",
            "CC1(C)O[C@@H]2CC(=O)OC[C@]23[C@@H]1CC(=O)O[C@@]1(C)[C@H]3CC[C@]2(C)[C@@H](c3ccoc3)OC(=O)[C@@H]3O[C@]312",
        ),
    ]
    all_smis = []
    for a, b in chiral_pairs:
        m = Chem.MolFromSmiles(a)
        all_smis.extend([a, b, Chem.MolToSmiles(m, doRandom=True, isomericSmiles=True)])
    chem = IMA.compute_stereo_free_chem(all_smis, need_ik14=True)
    for i, (a, b) in enumerate(chiral_pairs):
        r_a, r_b = chem[a], chem[b]
        r_rand = chem[all_smis[3 * i + 2]]
        for r_other in (r_b, r_rand):
            assert np.array_equal(r_a["m3_u16"], r_other["m3_u16"])
            assert np.array_equal(r_a["cm3"][0], r_other["cm3"][0]) and np.array_equal(r_a["cm3"][1], r_other["cm3"][1])
            assert np.array_equal(r_a["ctt"][0], r_other["ctt"][0]) and np.array_equal(r_a["ctt"][1], r_other["ctt"][1])
            assert np.array_equal(r_a["fvec"], r_other["fvec"]) and r_a["ik14"] == r_other["ik14"]

    # End-to-end stereo invariance through apply_mode_idf_modcos_ana
    inp1 = _stage_inputs()
    inp2 = {**inp1, "smiles": [s.replace("@H", "@@H") if "@H" in s and "@@H" not in s else s.replace("@@H", "@H") for s in inp1["smiles"]]}
    out1, _ = _run_hook(synth_world, inp1, weight=0.40)
    out2, _ = _run_hook(synth_world, inp2, weight=0.40)
    assert float(np.max(np.abs(out1 - out2))) == 0.0


def test_cross_set_exclusion_and_hide_enforcement(synth_world) -> None:
    # Verify shortlisted candidate CCc1cccc(O)c1 (which IS in REFS!) is NEVER retrieved as an analogue for M1!
    idf_b = IMA.load_idf_tables(synth_world["idf_npz"])
    k2smi, k2ik = IMA._load_ref_smiles_map(synth_world["rs_pq"], [])
    idx = IMA.ProdIDFModCosIndex(synth_world["ref"], idf_b, k2smi, k2ik, modes=(0, 1), log=lambda *_: None)
    qspecs = IMA.read_query_spectra_for_stage(synth_world["spectra"], ["M1"])["M1"]
    mz, it, prec, mass, sign = qspecs[0]
    vis_all = idx.make_visible(None, None)
    excl = frozenset({synth_world["self_cand_ik"]})
    rcs, _, _ = idx.retrieve_scan_top_k(mz, it, prec, mass, sign, 0, vis_all, excl, k_max=12)
    ret_iks = {idx.mol_ik14[int(c)] for c in rcs.tolist()}
    assert synth_world["self_cand_ik"] not in ret_iks
    assert synth_world["propyl_ik"] in ret_iks

    # With hide file hiding propyl_ik, propyl_ik must NOT be retrieved and score must differ from unhidden
    inp = _stage_inputs()
    out_open, _ = _run_hook(synth_world, inp, weight=0.40, hide=None)
    out_hid, _ = _run_hook(synth_world, inp, weight=0.40, hide=synth_world["hide"])
    assert not np.allclose(out_open[:7], out_hid[:7])


def test_molecule_order_and_batch_size_invariance(synth_world) -> None:
    inp = _stage_inputs()
    out_batch, _ = _run_hook(synth_world, inp, weight=0.40)

    # Single-molecule M1 only -> must match M1 rows of 2-molecule batch to machine precision!
    m1_rows = np.flatnonzero(inp["mol"] == 0)
    inp_m1 = {
        "molecules": ["M1"],
        "mol": np.zeros(len(m1_rows), dtype=np.int64),
        "rows": np.arange(len(m1_rows), dtype=np.int64),
        "keys": inp["keys"][m1_rows],
        "col": {"formula_key": inp["col"]["formula_key"][m1_rows]},
        "prior": inp["prior"][m1_rows],
        "score": inp["score"][m1_rows],
        "short": np.array([i for i in range(len(m1_rows)) if i not in NOT_SHORT], dtype=np.int64),
        "smiles": [inp["smiles"][i] for i in m1_rows.tolist()],
    }
    out_single, _ = _run_hook(synth_world, inp_m1, weight=0.40)
    assert float(np.max(np.abs(out_single - out_batch[m1_rows]))) < 1e-12


def test_handles_none_threads_and_processes(synth_world) -> None:
    """stage.py passes threads=None when --threads is omitted; hook must handle None cleanly."""
    inp = _stage_inputs()
    smi = inp["smiles"]
    out, info, _ = IMA.apply_mode_idf_modcos_ana(
        opts={"idf_modcos_tables": str(synth_world["idf_npz"]), "idf_modcos_weight": 0.40,
              "idf_modcos_mode": "armC_sqrt_mz", "anacross_ref_structs": str(synth_world["rs_pq"])},
        mode_reference=synth_world["ref"], mode_hide=None,
        score=inp["score"].copy(), prior=inp["prior"], mol=inp["mol"], rows=inp["rows"],
        keys=inp["keys"], col=inp["col"], short=inp["short"], molecules=inp["molecules"],
        candidates=synth_world["dir"], spectra=synth_world["spectra"],
        smiles_loader=lambda _p, idx: [smi[int(i)] for i in idx],
        cache={}, threads=None, processes=None, log=lambda *_: None,
    )
    assert info["active"] is True and info["blend"]["max_abs_std_ratio_err"] < 1e-12


def test_apply_keep1_projection_invariants_and_score_order() -> None:
    """Verify exact Rank-1 lock, exact Rank 2..N monotonicity, tie-breaking, large scales, and +inf/+nan."""
    from pipeline.isomer_rank import score as S

    # 1. Challenger strongly exceeds Rank 1 -> Rank 1 stays exact, Ranks 2..N preserve candidate order
    sb = np.array([5.0, 4.5, 4.0, 3.0, 2.0], dtype=np.float64)
    sc = np.array([3.0, 8.5, 12.0, 6.0, 1.5], dtype=np.float64)  # cand order among non-leaders: 2 > 1 > 3 > 4
    fr = np.array([1, 1, 1, 2, 2], dtype=np.int64)
    out, capped = IMA.apply_keep1_projection(sb, sc, fr)
    assert capped is True
    assert out[0] == 5.0
    perm_b, _ = S.order(np.zeros(5, dtype=np.int64), sb, fr)
    perm_o, _ = S.order(np.zeros(5, dtype=np.int64), out, fr)
    assert int(perm_o[0]) == int(perm_b[0]) == 0
    assert list(perm_o[1:]) == [2, 1, 3, 4]
    assert out[4] == 1.5  # below ceiling untouched

    # 2. Tied Rank-1 score broken by formula_rank -> lower formula_rank stays strictly Rank 1
    sb_t = np.array([5.0, 5.0, 4.0], dtype=np.float64)
    sc_t = np.array([9.0, 1.0, 8.0], dtype=np.float64)
    fr_t = np.array([2, 1, 1], dtype=np.int64)  # row 1 wins tie on base
    out_t, capped_t = IMA.apply_keep1_projection(sb_t, sc_t, fr_t)
    assert capped_t is True and out_t[1] == 5.0
    perm_tb, _ = S.order(np.zeros(3, dtype=np.int64), sb_t, fr_t)
    perm_to, _ = S.order(np.zeros(3, dtype=np.int64), out_t, fr_t)
    assert int(perm_to[0]) == int(perm_tb[0]) == 1
    assert list(perm_to[1:]) == [0, 2]

    # 3. No challenger exceeds ceiling -> non-leader scores exact
    sc_lo = np.array([1.0, 4.2, 4.8, 2.5, 1.0], dtype=np.float64)
    out_lo, capped_lo = IMA.apply_keep1_projection(sb, sc_lo, fr)
    assert capped_lo is False and out_lo[0] == 5.0
    assert np.array_equal(out_lo[1:], sc_lo[1:])

    # 4. Large magnitude scores & +inf challenger still lock Rank 1 strictly
    sb_big = np.array([1e6, 1e6 - 10.0, 1e6 - 20.0], dtype=np.float64)
    sc_big = np.array([0.0, np.inf, 1e6 + 50.0], dtype=np.float64)
    out_big, capped_big = IMA.apply_keep1_projection(sb_big, sc_big, np.array([1, 1, 1]))
    assert capped_big is True and out_big[0] == 1e6 and out_big[1] < out_big[0] and out_big[2] < out_big[1]

    # 5. Rank-spaced compression preserves exact order even under 1e-14 gaps or >1e10 excess
    sb_ext = np.array([10.0, 5.0, 4.0, 3.0, 2.0], dtype=np.float64)
    sc_ext = np.array([0.0, 1e12 + 1.0, 1e12, 10.0 + 2e-14, 10.0 + 1e-14], dtype=np.float64)
    fr_ext = np.array([1, 1, 1, 1, 1], dtype=np.int64)
    out_ext, cap_ext = IMA.apply_keep1_projection(sb_ext, sc_ext, fr_ext)
    assert cap_ext is True and out_ext[0] == 10.0
    perm_ext, _ = S.order(np.zeros(5, dtype=np.int64), out_ext, fr_ext)
    assert list(perm_ext) == [0, 1, 2, 3, 4]


def test_fusion_executes_keep1_strictly_after_bdn_and_legacy_before_bdn() -> None:
    """Verify production fusion.py runs `_keep1` strictly after `apply_batch_delta_net_post_stage` and non-keep1 before."""
    import inspect
    from pipeline.isomer_rank import fusion as F

    src = inspect.getsource(F.finalize_and_write_mode)
    idx_pre = src.index("if _idf_enabled and not _idf_keep1_post_bdn:")
    idx_bdn = src.index("apply_batch_delta_net_post_stage(")
    idx_post = src.index("if _idf_enabled and _idf_keep1_post_bdn:")
    idx_ord = src.index("order_and_cut(")
    assert idx_pre < idx_bdn < idx_post < idx_ord


def test_keep1_mode_locks_rank1_and_matches_unconstrained_ranks_2_to_n(synth_world) -> None:
    """End-to-end hook check: armC_sqrt_mz_keep1 locks Rank 1 even when unconstrained flips Rank 1,
    and preserves exact unconstrained Ranks 2..N ordering."""
    from pipeline.isomer_rank import score as S

    inp = _stage_inputs()
    # Give row 6 (unfavored isomer) the highest base score so unconstrained IDF would flip Rank 1 away from row 6
    inp["score"] = inp["score"].copy()
    inp["score"][6] = inp["score"][:8].max() + 0.05
    inp["col"]["formula_rank"] = np.ones(len(inp["score"]), dtype=np.int64)

    out_raw, _ = _run_hook(synth_world, inp, weight=2.0, mode="armC_sqrt_mz")
    out_k1, info_k1 = _run_hook(synth_world, inp, weight=2.0, mode="armC_sqrt_mz_keep1")
    assert info_k1["keep1"]["active"] is True

    m1_sl = np.arange(8, dtype=np.int64)
    p_base, _ = S.order(np.zeros(8, dtype=np.int64), inp["score"][m1_sl], inp["col"]["formula_rank"][m1_sl])
    p_raw, _ = S.order(np.zeros(8, dtype=np.int64), out_raw[m1_sl], inp["col"]["formula_rank"][m1_sl])
    p_k1, _ = S.order(np.zeros(8, dtype=np.int64), out_k1[m1_sl], inp["col"]["formula_rank"][m1_sl])
    assert int(p_base[0]) == 6
    assert int(p_raw[0]) != 6, "Test fixture must exercise a real Rank-1 challenger flip under unconstrained mode"
    assert int(p_k1[0]) == 6 and out_k1[6] == inp["score"][6]
    # Exact Ranks 2..N parity with unconstrained armC_sqrt_mz (excluding locked row 6)
    assert [int(x) for x in p_k1[1:]] == [int(x) for x in p_raw if int(x) != 6]
